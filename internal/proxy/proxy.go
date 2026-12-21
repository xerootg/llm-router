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

	mResponses *metrics.Vec
	mUpstream  *metrics.Vec
	mRetries   *metrics.Vec
	mTtft      *metrics.Histogram
}

// ttftBuckets cover the range from a warm cache hit to a deep-context prefill
// on a slow backend.
var ttftBuckets = []float64{0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256}

// New builds the proxy. clients maps hex SHA-256 of API keys to clients.
func New(cfg *config.Config, bal *balancer.Balancer, clients map[string]config.Client, log *slog.Logger, reg *metrics.Registry) *Proxy {
	dialer := &net.Dialer{Timeout: cfg.Timeouts.Connect.D(), KeepAlive: 30 * time.Second}
	return &Proxy{
		cfg: cfg,
		bal: bal,
		log: log,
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
		mResponses: reg.Counter("llm_router_responses_total", "Responses by backend and status code.", "backend", "code"),
		mUpstream:  reg.Counter("llm_router_upstream_errors_total", "Upstream failures by kind (connect, request, stream, idle_timeout).", "backend", "kind"),
		mRetries:   reg.Counter("llm_router_connect_retries_total", "Requests moved to another backend after a refused connection.", "backend"),
		mTtft: reg.Histogram("llm_router_ttft_seconds",
			"Time from request arrival to the first response body byte, for responses that began with a successful status, by backend. llama-server sends no body before the first token (streams) or the whole answer (non-streaming), so this is the time to first token, queue wait included.", ttftBuckets, "backend"),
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

	ask := balancer.Ask{Priority: client.Priority, Exclude: map[string]bool{}}
	if r.Method == http.MethodPost && p.cfg.IsSlotPath(r.URL.Path) {
		noOutput := strings.Contains(r.URL.Path, "embedding") || strings.Contains(r.URL.Path, "rerank")
		info := estimate.Analyze(body, noOutput, keyHash, p.params)
		ask.PromptTokens = info.PromptTokens
		ask.NeedTokens = info.PromptTokens + info.OutputTokens
		ask.ConversationKey = info.ConversationKey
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
		var retry bool
		rl.status, retry = p.forward(w, r, body, id, lease, rl, start)
		if !retry {
			return
		}
		p.mRetries.Inc(lease.Backend)
		ask.Exclude[lease.Backend] = true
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

func isDialError(err error) bool {
	var op *net.OpError
	return errors.As(err, &op) && op.Op == "dial"
}

// forward sends the request to the leased backend and streams the answer. It
// returns the status written and whether the caller should retry on another
// backend (only when the connection was refused, before anything was sent to
// the client). start is when the client's request arrived: the first byte of
// the answer measures queue wait, tokenization and prefill together.
func (p *Proxy) forward(w http.ResponseWriter, r *http.Request, body []byte, id string, lease *balancer.Lease, rl *requestLog, start time.Time) (int, bool) {
	served := false
	defer func() { lease.Release(served) }()

	ctx, cancel := context.WithCancelCause(r.Context())
	defer cancel(nil)
	idle := p.cfg.Timeouts.Idle.D()
	timer := time.AfterFunc(idle, func() { cancel(errIdle) })
	defer timer.Stop()

	target := *lease.URL
	target.Path = lease.URL.Path + r.URL.Path
	target.RawPath = ""
	target.RawQuery = r.URL.RawQuery
	out, err := http.NewRequestWithContext(ctx, r.Method, target.String(), bytes.NewReader(body))
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request_error", "bad_request", err.Error())
		return http.StatusBadRequest, false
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
			return 499, false
		case context.Cause(ctx) == errIdle:
			p.mUpstream.Inc(lease.Backend, "idle_timeout")
			rl.add("error", "upstream idle timeout before response headers")
			writeError(w, http.StatusGatewayTimeout, "server_error", "upstream_timeout", "the backend did not answer in time")
			return http.StatusGatewayTimeout, false
		case isDialError(err):
			p.mUpstream.Inc(lease.Backend, "connect")
			p.bal.ConnectFailed(lease.Backend)
			p.log.Warn("connect failed, trying the next backend", "id", id, "backend", lease.Backend, "error", err)
			return 0, true
		default:
			p.mUpstream.Inc(lease.Backend, "request")
			rl.add("error", err.Error())
			writeError(w, http.StatusBadGateway, "server_error", "upstream_error", "the backend failed: "+err.Error())
			return http.StatusBadGateway, false
		}
	}
	defer resp.Body.Close()

	h := w.Header()
	for k, vs := range resp.Header {
		h[k] = append([]string(nil), vs...)
	}
	removeHop(h)
	if *p.cfg.ResponseHeaders {
		h.Set("X-LLM-Router-Backend", lease.Backend)
		h.Set("X-LLM-Router-Reason", lease.Reason)
	}
	h.Set("X-Request-Id", id)
	w.WriteHeader(resp.StatusCode)
	rl.status = resp.StatusCode
	p.mResponses.Inc(lease.Backend, strconv.Itoa(resp.StatusCode))

	rc := http.NewResponseController(w)
	_ = rc.Flush()
	buf := make([]byte, 32<<10)
	var n int64
	var ttftDone bool
	for {
		k, rerr := resp.Body.Read(buf)
		if k > 0 {
			if !ttftDone && resp.StatusCode < 400 {
				ttftDone = true
				ttft := time.Since(start)
				p.mTtft.Observe(ttft.Seconds(), lease.Backend)
				rl.add("ttft_ms", ttft.Milliseconds())
			}
			timer.Reset(idle)
			if _, werr := w.Write(buf[:k]); werr != nil {
				rl.add("bytes", n, "error", "client disconnected during the response")
				return 499, false
			}
			n += int64(k)
			if ferr := rc.Flush(); ferr != nil {
				rl.add("bytes", n, "error", "client disconnected during the response")
				return 499, false
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			rl.add("bytes", n)
			if r.Context().Err() != nil {
				rl.add("error", "client disconnected during the response")
				return 499, false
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
	return resp.StatusCode, false
}
