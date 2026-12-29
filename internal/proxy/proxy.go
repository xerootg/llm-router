// SPDX-License-Identifier: AGPL-3.0-only

// Package proxy is the HTTP reverse proxy: it reads the request, asks the
// balancer for a backend, forwards the request and streams the answer back
// without buffering.
package proxy

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/xerootg/llm-router/internal/balancer"
	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/estimate"
	"github.com/xerootg/llm-router/internal/fwesignals"
	"github.com/xerootg/llm-router/internal/metrics"
)

// Proxy implements http.Handler.
type Proxy struct {
	cfg       *config.Config
	bal       *balancer.Balancer
	log       *slog.Logger
	transport http.RoundTripper
	clients   map[string]config.Client
	params    estimate.Params
	// chain marks that an fwe signal source is in the fleet: slot requests
	// get their prefix chain computed from the raw body once, here, and the
	// chain rides on the ask. chainSalt is the fleet salt ("" for an unsalted
	// fleet).
	chain     bool
	chainSalt string

	mResponses     *metrics.Vec
	mUpstream      *metrics.Vec
	mRetries       *metrics.Vec
	mSlotConflicts *metrics.Vec
	mOvercount     *metrics.Vec
	mTtft          *metrics.Histogram
	mDecode        *metrics.Histogram
}

// ttftBuckets cover the range from a warm cache hit to a deep-context prefill
// on a slow backend.
var ttftBuckets = []float64{0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256}

const (
	// framingEvents is how many more events than tokens a llama-server stream
	// carries: the chunk with the finish reason and the closing "[DONE]" of the
	// OpenAI formats. The Anthropic format frames with about five, so three of
	// its events count as tokens: its shortest measured answers read about 10
	// percent high, and longer ones less.
	framingEvents = 2
	// minDecodeTokens leaves short answers out: with few tokens, one event
	// arriving late moves the speed by a large factor.
	minDecodeTokens = 32
	// minDecodeSpan leaves out a stream whose events reached the proxy within
	// less than a millisecond: there is no time in it to measure.
	minDecodeSpan = time.Millisecond
)

// decodeSpeed is the tokens per second of a stream of events data events whose
// first and last one reached the proxy at first and last. ok is false for a
// stream too short to measure, or whose events came within less than minDecodeSpan.
func decodeSpeed(events int, first, last time.Time) (tokPerSec float64, ok bool) {
	tokens := events - framingEvents
	span := last.Sub(first)
	if tokens < minDecodeTokens || span < minDecodeSpan {
		return 0, false
	}
	return float64(tokens) / span.Seconds(), true
}

// New builds the proxy. clients maps hex SHA-256 of API keys to clients.
func New(cfg *config.Config, bal *balancer.Balancer, clients map[string]config.Client, log *slog.Logger, reg *metrics.Registry) *Proxy {
	dialer := &net.Dialer{Timeout: cfg.Timeouts.Connect.D(), KeepAlive: 30 * time.Second}
	chain := false
	for i := range cfg.Backends {
		if cfg.Backends[i].Signals == "fwe" {
			chain = len(cfg.Placement.Scorers) > 0
			break
		}
	}
	return &Proxy{
		cfg:       cfg,
		bal:       bal,
		log:       log,
		chain:     chain,
		chainSalt: cfg.Placement.SignalsSalt,
		transport: &http.Transport{
			Proxy:               nil,
			DialContext:         dialer.DialContext,
			MaxIdleConnsPerHost: 64,
			IdleConnTimeout:     90 * time.Second,
			// Pass the client's Accept-Encoding through untouched.
			DisableCompression: true,
		},
		clients: clients,
		params: estimate.Params{
			BytesPerToken:       cfg.Estimate.BytesPerToken,
			ImageTokens:         cfg.Estimate.ImageTokens,
			DefaultMaxTokens:    cfg.Estimate.DefaultMaxTokens,
			AffinityMessages:    cfg.Affinity.Messages,
			AffinityPromptBytes: cfg.Affinity.PromptBytes,
		},
		mResponses:     reg.Counter("llm_router_responses_total", "Responses by backend and status code.", "backend", "code"),
		mUpstream:      reg.Counter("llm_router_upstream_errors_total", "Upstream failures by kind (connect, request, stream, idle_timeout).", "backend", "kind"),
		mRetries:       reg.Counter("llm_router_connect_retries_total", "Requests moved to another backend after a refused connection.", "backend"),
		mSlotConflicts: reg.Counter("llm_router_fwe_slot_conflicts_total", "Slot conflicts: 409 answers that name a slot the pin wanted, by backend and the engine's error code.", "backend", "code"),
		mOvercount:     reg.Counter("llm_router_fwe_credit_overcount_total", "Finished streamed pinned requests whose chunks report timings.cache_n below the prompt tokens the router credited (non-streamed answers are not parsed). Any positive count means the router counted on a slot that did not pay out.", "backend"),
		mTtft: reg.Histogram("llm_router_ttft_seconds",
			"Time from request arrival to the first response body byte, for responses that began with a successful status, by backend. llama-server sends no body before the first token (streams) or the whole answer (non-streaming), so this is the time to first token, queue wait included.", ttftBuckets, "backend"),
		mDecode: reg.Histogram("llm_router_decode_tokens_per_second",
			"Speed of one streamed answer by backend, in tokens per second: the stream's data events less the framing ones, divided by the time from the first event to the last. Only successful text/event-stream responses with enough events over at least a millisecond are counted. Non-streaming answers are not measured.",
			// From a busy small host to a large accelerator serving one stream.
			[]float64{0.5, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512}, "backend"),
	}
}

var errIdle = errors.New("upstream idle timeout")

// hop-by-hop headers (RFC 9110 section 7.6.1) are not forwarded.
var hopHeaders = []string{
	"Connection", "Proxy-Connection", "Keep-Alive", "Proxy-Authenticate",
	"Proxy-Authorization", "Te", "Trailer", "Transfer-Encoding", "Upgrade",
}

func removeHop(h http.Header) {
	for _, f := range h.Values("Connection") {
		for _, k := range strings.Split(f, ",") {
			if k = strings.TrimSpace(k); k != "" {
				h.Del(k)
			}
		}
	}
	for _, k := range hopHeaders {
		h.Del(k)
	}
}

func apiKey(r *http.Request) string {
	k := r.Header.Get("Authorization")
	if k == "" {
		return r.Header.Get("X-Api-Key")
	}
	if len(k) > 7 && strings.EqualFold(k[:7], "Bearer ") {
		return k[7:]
	}
	return k
}

func newID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func writeError(w http.ResponseWriter, status int, typ, code, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"message": msg, "type": typ, "code": code},
	})
}

// requestLog accumulates the fields of the one log line per request.
type requestLog struct {
	attrs []any
	// status is the response status for the log line. forward sets it as soon
	// as the upstream status is sent, so a stream that breaks later still logs it.
	status int
}

func (l *requestLog) add(kv ...any) { l.attrs = append(l.attrs, kv...) }

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	id := r.Header.Get("X-Request-Id")
	if id == "" || len(id) > 128 {
		id = newID()
	}
	rl := &requestLog{}
	defer func() {
		rl.add("status", rl.status, "duration_ms", time.Since(start).Milliseconds())
		p.log.Info("request", append([]any{"id", id, "method", r.Method, "path", r.URL.Path}, rl.attrs...)...)
	}()

	key := apiKey(r)
	keyHash := ""
	client := config.Client{}
	if key != "" {
		keyHash = config.HashKey(key)
		client = p.clients[keyHash]
	}
	clientName := client.Name
	if clientName == "" {
		clientName = "default"
	}
	rl.add("client", clientName, "priority", client.Priority)

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, p.cfg.MaxBodyBytes))
	if err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			rl.status = http.StatusRequestEntityTooLarge
			writeError(w, rl.status, "invalid_request_error", "body_too_large", "request body exceeds max_body_bytes")
			return
		}
		rl.status = 499
		rl.add("error", "reading request body: "+err.Error())
		return
	}

	ask := balancer.Ask{Priority: client.Priority, Exclude: map[string]bool{}, Unpinned: map[string]bool{}}
	conflicts := map[string]int{}
	if r.Method == http.MethodPost && p.cfg.IsSlotPath(r.URL.Path) {
		// fwe_slot is the router's member: a client sending one is either
		// guessing at the contract or trying to pin another client's slot,
		// and the router refuses it before anything reaches a backend.
		if has, err := hasTopLevelKey(body, "fwe_slot"); err == nil && has {
			rl.status = http.StatusBadRequest
			writeError(w, rl.status, "invalid_request_error", "fwe_slot_reserved", "fwe_slot is set by the router; remove it from the request")
			return
		}
		noOutput := strings.Contains(r.URL.Path, "embedding") || strings.Contains(r.URL.Path, "rerank")
		info := estimate.Analyze(body, noOutput, keyHash, p.params)
		ask.PromptTokens = info.PromptTokens
		ask.NeedTokens = info.PromptTokens + info.OutputTokens
		ask.ConversationKey = info.ConversationKey
		ask.Pinnable = isPinnablePath(r.URL.Path)
		if p.chain {
			// The chain hashes the body exactly as the client sent it, once
			// per request; a queued request keeps the chain of the body it
			// arrived with. A body without a chain yields nil and earns no
			// fwe cache credit.
			ask.Chain = fwesignals.Chain(body, p.chainSalt)
		}
		rl.add("prompt_tokens_est", info.PromptTokens, "output_tokens", info.OutputTokens, "stream", info.Stream)
		if info.Images > 0 {
			rl.add("images", info.Images)
		}
	} else {
		ask.Passthrough = true
	}

	for attempt := 1; ; attempt++ {
		lease, dec, err := p.bal.Acquire(r.Context(), ask)
		if err != nil {
			rl.status = p.acquireError(w, err, dec, rl)
			return
		}
		rl.add("backend", lease.Backend, "reason", lease.Reason, "attempt", attempt)
		if lease.Queued > 0 {
			rl.add("queued_ms", lease.Queued.Milliseconds())
		}
		var retry retryKind
		var conflictNCtx int
		rl.status, retry, conflictNCtx = p.forward(w, r, body, id, lease, ask.MinSlotCtx, rl, start)
		switch retry {
		case retryNone:
			return
		case retryConnect:
			p.mRetries.Inc(lease.Backend)
			ask.Exclude[lease.Backend] = true
		case retrySlotConflict:
			// The engine refused the pin: when slot_ctx reports the refused
			// slot's n_ctx, raise ask.MinSlotCtx past it so the next Acquire
			// skips every slot up to that size (and spills or queues if no
			// larger slot is free on that backend). Once repeated conflicts say
			// the poll's picture is stale, the request goes unpinned and
			// uncredited so the engine places it directly.
			if conflictNCtx > 0 {
				ask.MinSlotCtx = max(ask.MinSlotCtx, conflictNCtx+1)
			}
			conflicts[lease.Backend]++
			if conflicts[lease.Backend] >= maxSlotConflicts {
				ask.Unpinned[lease.Backend] = true
			}
		}
	}
}

func (p *Proxy) acquireError(w http.ResponseWriter, err error, dec balancer.Decision, rl *requestLog) int {
	rl.add("reason", dec.Reason, "error", err.Error())
	switch {
	case errors.Is(err, balancer.ErrTooLarge):
		writeError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "context_length_exceeded",
			"the request is larger than the context of every backend")
		return http.StatusRequestEntityTooLarge
	case errors.Is(err, balancer.ErrUnreachable):
		writeError(w, http.StatusBadGateway, "server_error", "upstream_unreachable", "no backend accepted the connection")
		return http.StatusBadGateway
	case errors.Is(err, balancer.ErrQueueFull):
		w.Header().Set("Retry-After", "30")
		writeError(w, http.StatusServiceUnavailable, "server_error", "queue_full", "all backends are busy and the queue is full")
		return http.StatusServiceUnavailable
	case errors.Is(err, balancer.ErrQueueTimeout):
		w.Header().Set("Retry-After", "60")
		writeError(w, http.StatusServiceUnavailable, "server_error", "queue_timeout", "timed out waiting for a free backend slot")
		return http.StatusServiceUnavailable
	}
	// The client went away while queued.
	return 499
}

// sseEvents counts the "data:" lines of a server-sent events stream across the
// boundaries of the chunks it arrives in. llama-server sends one per token. The
// zero value starts at the first line of the stream. Lines end with a newline:
// a stream that ends them with a bare carriage return (valid, and never sent
// by llama-server) is not counted.
type sseEvents struct {
	// matched is how many bytes of dataPrefix the current line has matched so
	// far: len(dataPrefix) once the line's first bytes ruled it out, or it was
	// counted, and the rest of the line cannot count.
	matched int
	n       int
}

// dataPrefix opens a data event. The other server-sent events fields (event,
// id, retry, a comment) are framing.
const dataPrefix = "data:"

// feed counts the data events in one chunk of the stream.
func (s *sseEvents) feed(p []byte) int {
	before := s.n
	for len(p) > 0 {
		if s.matched < len(dataPrefix) {
			// The line's first bytes, which may have begun in an earlier chunk.
			end := len(p)
			k := 0
			for k < end && s.matched+k < len(dataPrefix) && p[k] == dataPrefix[s.matched+k] {
				k++
			}
			switch {
			case s.matched+k == len(dataPrefix):
				s.n++
				s.matched = len(dataPrefix)
				p = p[k:]
			case k == end:
				// The chunk ends inside the word being matched.
				s.matched += k
			default:
				s.matched = len(dataPrefix)
			}
			if k == end {
				break
			}
		}
		i := bytes.IndexByte(p, '\n')
		if i < 0 {
			break
		}
		p = p[i+1:]
		s.matched = 0
	}
	return s.n - before
}

func isDialError(err error) bool {
	var op *net.OpError
	return errors.As(err, &op) && op.Op == "dial"
}

// retryKind says what the caller should do after forward.
type retryKind int

// Retry kinds.
const (
	// retryNone: the response was relayed, whatever its status.
	retryNone retryKind = iota
	// retryConnect: the connection was refused before any response; the
	// caller excludes the backend and tries elsewhere.
	retryConnect
	// retrySlotConflict: the engine refused the request's pin with a 409
	// that names a slot conflict; the caller retries the same backend.
	retrySlotConflict
)

// maxConflictBody bounds the 409 body the proxy reads to tell a slot
// conflict from an ordinary one: an error body is small.
const maxConflictBody = 64 << 10

// setRelayHeaders copies the engine's headers onto the client response,
// minus hop-by-hop fields, and adds the router's own.
func (p *Proxy) setRelayHeaders(h http.Header, resp *http.Response, lease *balancer.Lease, id string) {
	for k, vs := range resp.Header {
		h[k] = append([]string(nil), vs...)
	}
	removeHop(h)
	if *p.cfg.ResponseHeaders {
		h.Set("X-LLM-Router-Backend", lease.Backend)
		h.Set("X-LLM-Router-Reason", lease.Reason)
	}
	h.Set("X-Request-Id", id)
}

// forward sends the request to the leased backend and streams the answer. It
// returns the status written and what the caller should do next: nothing
// (the response was relayed), retry elsewhere after a refused connection, or
// retry this backend after the engine refused the pin. A retry happens only
// before anything was sent to the client. start is when the client's request
// arrived: the first byte of the answer measures queue wait, tokenization
// and prefill together.
func (p *Proxy) forward(w http.ResponseWriter, r *http.Request, body []byte, id string, lease *balancer.Lease, minSlotCtx int, rl *requestLog, start time.Time) (int, retryKind, int) {
	served := false
	defer func() { lease.Release(served) }()

	ctx, cancel := context.WithCancelCause(r.Context())
	defer cancel(nil)
	idle := p.cfg.Timeouts.Idle.D()
	timer := time.AfterFunc(idle, func() { cancel(errIdle) })
	defer timer.Stop()

	send := body
	if lease.Pinned {
		pinned, err := withSlotPin(body, lease.Pin)
		if err != nil {
			// The request dies here, before the engine could admit it: the
			// pin is given back, or the slot would sit spent for nothing.
			lease.NotAdmitted()
			writeError(w, http.StatusBadRequest, "invalid_request_error", "bad_request", err.Error())
			return http.StatusBadRequest, retryNone, 0
		}
		send = pinned
	}

	target := *lease.URL
	target.Path = lease.URL.Path + r.URL.Path
	target.RawPath = ""
	target.RawQuery = r.URL.RawQuery
	out, err := http.NewRequestWithContext(ctx, r.Method, target.String(), bytes.NewReader(send))
	if err != nil {
		if lease.Pinned {
			lease.NotAdmitted()
		}
		writeError(w, http.StatusBadRequest, "invalid_request_error", "bad_request", err.Error())
		return http.StatusBadRequest, retryNone, 0
	}
	out.Header = r.Header.Clone()
	removeHop(out.Header)
	out.Header.Set("X-Request-Id", id)
	if host, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
		if prior := out.Header.Get("X-Forwarded-For"); prior != "" {
			host = prior + ", " + host
		}
		out.Header.Set("X-Forwarded-For", host)
	}
	if out.Header.Get("X-Forwarded-Host") == "" {
		out.Header.Set("X-Forwarded-Host", r.Host)
	}
	if out.Header.Get("X-Forwarded-Proto") == "" {
		proto := "http"
		if r.TLS != nil {
			proto = "https"
		}
		out.Header.Set("X-Forwarded-Proto", proto)
	}

	resp, err := p.transport.RoundTrip(out)
	if err != nil {
		switch {
		case r.Context().Err() != nil:
			rl.add("error", "client disconnected before the response")
			return 499, retryNone, 0
		case context.Cause(ctx) == errIdle:
			p.mUpstream.Inc(lease.Backend, "idle_timeout")
			rl.add("error", "upstream idle timeout before response headers")
			writeError(w, http.StatusGatewayTimeout, "server_error", "upstream_timeout", "the backend did not answer in time")
			return http.StatusGatewayTimeout, retryNone, 0
		case isDialError(err):
			// The request never reached the engine, so the pin it was
			// granted cannot take effect.
			lease.NotAdmitted()
			p.mUpstream.Inc(lease.Backend, "connect")
			p.bal.ConnectFailed(lease.Backend)
			p.log.Warn("connect failed, trying the next backend", "id", id, "backend", lease.Backend, "error", err)
			return 0, retryConnect, 0
		default:
			p.mUpstream.Inc(lease.Backend, "request")
			rl.add("error", err.Error())
			writeError(w, http.StatusBadGateway, "server_error", "upstream_error", "the backend failed: "+err.Error())
			return http.StatusBadGateway, retryNone, 0
		}
	}
	defer func() { _ = resp.Body.Close() }()

	// A 409 for a pinned request is read before any header is written. A
	// slot conflict means the pin was refused: for epoch, busy and instance
	// mismatches the pair stays spent so re-decide picks a different slot;
	// for slot_ctx with a reported n_ctx that raises this request's floor,
	// the engine left the slot untouched at its epoch so the pin is returned
	// for smaller requests while ask.MinSlotCtx excludes <= n_ctx slots here.
	// Any other 409 is relayed as the engine answered it and unspends the pin.
	if lease.Pinned && resp.StatusCode == http.StatusConflict {
		// A read error before a complete conflict object arrives makes
		// readSlotConflict return false so the body falls to the relay loop
		// below; if a complete conflict object was already read, retrying is
		// still right.
		conflict, _ := io.ReadAll(io.LimitReader(resp.Body, maxConflictBody))
		if code, slotNCtx, ok := readSlotConflict(conflict); ok {
			p.mSlotConflicts.Inc(lease.Backend, conflictCode(code))
			rl.add("slot_conflict", code)
			reportedNCtx := 0
			if code == "slot_ctx" && slotNCtx > 0 {
				reportedNCtx = slotNCtx
				if slotNCtx+1 > minSlotCtx {
					lease.NotAdmitted()
				}
			}
			return 0, retrySlotConflict, reportedNCtx
		}
		resp.Body = struct {
			io.Reader
			io.Closer
		}{io.MultiReader(bytes.NewReader(conflict), resp.Body), resp.Body}
	}

	// Every 4xx (an ordinary 409 included) and every 503 the engine sends,
	// it sends before it would run the request, so the request was never
	// admitted and the pin is given back. After admission the engine fails
	// only with a 500.
	if lease.Pinned && ((resp.StatusCode >= 400 && resp.StatusCode < 500) || resp.StatusCode == http.StatusServiceUnavailable) {
		lease.NotAdmitted()
	}

	p.setRelayHeaders(w.Header(), resp, lease, id)
	w.WriteHeader(resp.StatusCode)
	rl.status = resp.StatusCode
	p.mResponses.Inc(lease.Backend, strconv.Itoa(resp.StatusCode))

	rc := http.NewResponseController(w)
	_ = rc.Flush()
	buf := make([]byte, 32<<10)
	var n int64
	var ttftDone bool
	var firstByteTTFT time.Duration
	// A successful event stream is measured for its prefill and decode
	// speeds: engine-reported timings on the final chunk when present,
	// otherwise uncached prompt tokens over post-queue TTFT and SSE event
	// span. Non-streamed responses arrive whole (first byte includes the
	// entire decode phase) and never feed prefill throughput.
	var events sseEvents
	var answer answerTokens
	streamed := resp.StatusCode < 400 && strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream")
	var firstEvent, lastEvent time.Time
	defer func() {
		if !streamed {
			return
		}
		if rate, ok := answer.prefillRate(); ok {
			lease.RecordRates(rate, 0)
		} else if ttftDone && !answer.smallUncachedPrompt() {
			lease.RecordTiming(firstByteTTFT, 0)
		}
	}()
	for {
		k, rerr := resp.Body.Read(buf)
		if k > 0 {
			if !ttftDone && resp.StatusCode < 400 {
				ttftDone = true
				firstByteTTFT = time.Since(start)
				p.mTtft.Observe(firstByteTTFT.Seconds(), lease.Backend)
				rl.add("ttft_ms", firstByteTTFT.Milliseconds())
			}
			if streamed {
				answer.feed(buf[:k])
			}
			if streamed && events.feed(buf[:k]) > 0 {
				now := time.Now()
				if firstEvent.IsZero() {
					firstEvent = now
				}
				lastEvent = now
			}
			timer.Reset(idle)
			if _, werr := w.Write(buf[:k]); werr != nil {
				rl.add("bytes", n, "error", "client disconnected during the response")
				return 499, retryNone, 0
			}
			n += int64(k)
			if ferr := rc.Flush(); ferr != nil {
				rl.add("bytes", n, "error", "client disconnected during the response")
				return 499, retryNone, 0
			}
		}
		if rerr == io.EOF {
			if streamed {
				// The whole answer arrived: its length in tokens, when the
				// backend reported one, feeds the answer length the latency
				// scorer expects. Events are no stand-in: an engine that
				// holds a tool call back sends it as one event.
				if tokens, ok := answer.count(); ok {
					lease.RecordAnswer(tokens)
				}
				// A pinned request that reused fewer prompt tokens than the
				// router credited means the slot it counted on did not pay
				// out; the metric is the alarm, the log the evidence.
				if lease.Pinned {
					if reused, ok := answer.cache(); ok && lease.Credit > reused {
						p.mOvercount.Inc(lease.Backend)
						p.log.Warn("credited cache reuse did not pay out", "id", id, "backend", lease.Backend, "slot", lease.Pin.ID, "credit", lease.Credit, "cache_n", reused)
					}
				}
				if tokPerSec, ok := answer.decodeRate(); ok {
					p.mDecode.Observe(tokPerSec, lease.Backend)
					lease.RecordRates(0, tokPerSec)
					rl.add("decode_events", events.n, "decode_tok_s", int64(tokPerSec+0.5))
				} else if tokPerSec, ok := decodeSpeed(events.n, firstEvent, lastEvent); ok {
					p.mDecode.Observe(tokPerSec, lease.Backend)
					lease.RecordRates(0, tokPerSec)
					rl.add("decode_events", events.n, "decode_tok_s", int64(tokPerSec+0.5))
				}
			}
			break
		}
		if rerr != nil {
			rl.add("bytes", n)
			if r.Context().Err() != nil {
				rl.add("error", "client disconnected during the response")
				return 499, retryNone, 0
			}
			kind := "stream"
			if context.Cause(ctx) == errIdle {
				kind = "idle_timeout"
			}
			p.mUpstream.Inc(lease.Backend, kind)
			rl.add("error", "upstream "+kind+": "+rerr.Error())
			lease.Release(false)
			// Abort the client connection so it sees a broken response, not a clean end.
			panic(http.ErrAbortHandler)
		}
	}
	rl.add("bytes", n)
	served = resp.StatusCode < 400
	return resp.StatusCode, retryNone, 0
}
