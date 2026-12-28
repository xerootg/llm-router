// SPDX-License-Identifier: AGPL-3.0-only

package proxy_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/balancer"
	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/fwesignals"
	"github.com/xerootg/llm-router/internal/metrics"
	"github.com/xerootg/llm-router/internal/proxy"
)

// postBody sends a raw chat request body and returns the response.
func postBody(t *testing.T, url, key, body string) *http.Response {
	t.Helper()
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// backendOf reads the routing decision off the response headers.
func backendOf(t *testing.T, resp *http.Response) string {
	t.Helper()
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.Header.Get("X-LLM-Router-Backend") + "/" + resp.Header.Get("X-LLM-Router-Reason")
}

// The full fwe path: the proxy hashes the request body into a chain, the
// balancer matches it against the signals body an fwe backend publishes, and
// the request lands on that backend despite being the second preference. A
// request without a chain, one whose chain matches nothing, and a backend
// whose signals endpoint stopped answering all fall back to the preference
// order.
func TestFweSignalsEndToEnd(t *testing.T) {
	plain := newFake(t, "plain", 100000, 100000)
	fweb := newFake(t, "fwe", 100000, 100000)

	const user = "Name the moons of Mars."
	chatBody := fmt.Sprintf(`{"model":"m","stream":false,"max_tokens":16,"messages":[{"role":"user","content":%q}]}`, user)
	chain := fwesignals.Chain([]byte(chatBody), "")
	if len(chain) != 1 {
		t.Fatalf("chain = %v", chain)
	}
	hashes, _ := json.Marshal(chain)
	signals := fmt.Sprintf(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},`+
		`"slots":[{"id":0,"state":"idle","n_ctx":100000,"cached_tokens":140,"epoch":1,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[140]}}]}`, hashes)
	fweb.signalsBody.Store([]byte(signals))

	var b strings.Builder
	fmt.Fprintf(&b, "poll_api_key_env: POLL\nqueue: {max_size: 8, timeout: 3s}\n"+
		// Affinity off: the decision must come from the signals alone, not
		// from which backend served the conversation before.
		"affinity: {enabled: false}\n"+
		"placement:\n  scorers: {prefix_cache: 10, queue: 1}\nclients:\n  - {name: user, key_sha256: %s}\nbackends:\n",
		config.HashKey(userKey))
	for i, f := range []*fakeLlama{plain, fweb} {
		flag := ""
		if i == 1 {
			flag = "\n    signals: fwe"
		}
		fmt.Fprintf(&b, `  - name: b%d
    url: %s%s
    reserve_slots: 1
    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}
    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 2, fallback_slot_ctx: 100000}
`, i, f.srv.URL, flag)
	}
	cfg, err := config.Parse([]byte(b.String()), func(k string) string {
		if k == "POLL" {
			return pollKey
		}
		return ""
	}, os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	clients, err := cfg.ClientKeys(os.Getenv, os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.NewJSONHandler(io.Discard, nil))
	reg := metrics.New()
	bal := balancer.New(cfg, log, reg)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { bal.Run(ctx); close(done) }()
	t.Cleanup(func() { cancel(); <-done })
	srv := httptest.NewServer(proxy.New(cfg, bal, clients, log, reg))
	t.Cleanup(srv.Close)

	// Both /slots polled and the fwe signals body stored.
	eventually(t, func() bool {
		for _, be := range bal.Status().Backends {
			if be.CapacityMode != "slots" {
				return false
			}
		}
		return bal.Status().Backends[1].SignalsAgeMS != nil
	})

	// The chain the fwe slot holds: the request goes to the second preference.
	if got := backendOf(t, chat(context.Background(), t, srv.URL, userKey, false, user)); got != "b1/scored" {
		t.Errorf("request with a matching chain went to %s, want b1", got)
	}
	// No chain (preserve_thinking false): no fwe credit, first preference.
	noChain := fmt.Sprintf(`{"model":"m","stream":false,"max_tokens":16,"messages":[{"role":"user","content":%q}],"chat_template_kwargs":{"preserve_thinking":false}}`, user)
	if got := backendOf(t, postBody(t, srv.URL, userKey, noChain)); got != "b0/scored" {
		t.Errorf("request without a chain went to %s, want b0", got)
	}
	// A chain the slot does not hold: first preference.
	if got := backendOf(t, chat(context.Background(), t, srv.URL, userKey, false, "Different question entirely")); got != "b0/scored" {
		t.Errorf("request with an unmatched chain went to %s, want b0", got)
	}

	// The signals endpoint failing drops the backend's body: the same
	// conversation falls back to the first preference. The rig scores with
	// prefix_cache and queue only, so once the body is gone both backends
	// tie and the stable order picks b0.
	fweb.signalsFail.Store(true)
	eventually(t, func() bool {
		return bal.Status().Backends[1].SignalsAgeMS == nil
	})
	if got := backendOf(t, chat(context.Background(), t, srv.URL, userKey, false, user)); got != "b0/scored" {
		t.Errorf("request after the signals poll failed went to %s, want b0", got)
	}
}

// Non-streamed answers arrive whole and must not teach prefill rates; streamed
// answers feed engine-reported timings (skipping prefill rate updates when
// timings.prompt_n < 1024, such as llama-server's prompt_n = 1 on a full cache
// hit) and fall back to wall-clock TTFT + SSE event span when a stream carries
// no timings (such as /v1/messages), including partial streams cancelled after
// the first byte.
func TestStreamedTimingsFallbackAndDisconnectEndToEnd(t *testing.T) {
	makeBackend := func(handler http.HandlerFunc) *httptest.Server {
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/health":
				_, _ = w.Write([]byte(`{"status":"ok"}`))
			case "/slots":
				_, _ = w.Write([]byte(`[{"id":0,"n_ctx":100000,"is_processing":false},{"id":1,"n_ctx":100000,"is_processing":false}]`))
			default:
				handler(w, r)
			}
		}))
		t.Cleanup(s.Close)
		return s
	}

	// b0 starts completely unseeded (neither prefill nor decode rate known).
	var b0Mode atomic.Int32
	b0FirstChunk := make(chan struct{}, 4)
	b0HoldDisconnect := make(chan struct{})
	b0Srv := makeBackend(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if !body.Stream {
			if b0Mode.Load() == 5 {
				// Non-streamed response truncated mid-body (rerr == io.ErrUnexpectedEOF after ttftDone):
				// the defer's `if !streamed { return }` must block prefill recording!
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Content-Length", "4096")
				_, _ = w.Write([]byte(`{"choices":[`))
				if flusher, ok := w.(http.Flusher); ok {
					flusher.Flush()
				}
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"done"}}]}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		switch b0Mode.Load() {
		case 0:
			// llama-server full cache hit (prompt_n == 1 < 1024) with predicted_n >= 2:
			// teaches decode rate (100 tok/s) ONLY via answer.decodeRate() (only 3 SSE events,
			// below decodeSpeed's 34-event minimum!), and MUST NOT teach prefill rate!
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
				"data: {\"choices\":[],\"timings\":{\"cache_n\":4000,\"prompt_n\":1,\"prompt_per_second\":55,\"predicted_n\":10,\"predicted_per_second\":100}}\n\n" +
				"data: [DONE]\n\n"))
		case 1:
			// Partial stream with small prompt_n (< 1024) already reported before client disconnect:
			// recordStreamPrefill's smallUncachedPrompt guard must block wall-clock fallback!
			_, _ = w.Write([]byte("data: {\"choices\":[],\"timings\":{\"prompt_n\":1,\"prompt_per_second\":55}}\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
			b0FirstChunk <- struct{}{}
			<-r.Context().Done()
		case 2:
			// Partial stream without timings (like /v1/messages) cancelled after first byte:
			// recordStreamPrefill must fall back to RecordTiming on the >= 1024-token prompt!
			time.Sleep(5 * time.Millisecond)
			_, _ = w.Write([]byte("data: {\"type\":\"content_block_delta\"}\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
			b0FirstChunk <- struct{}{}
			select {
			case <-r.Context().Done():
			case <-b0HoldDisconnect:
			}
		case 3:
			// Complete stream without timings (like /v1/messages) and >= 34 events spaced > 1 ms:
			// exercises EOF wall-clock RecordTiming + decodeSpeed fallback!
			time.Sleep(5 * time.Millisecond)
			_, _ = w.Write([]byte("data: {\"delta\":0}\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
			time.Sleep(5 * time.Millisecond)
			var sb strings.Builder
			for i := 1; i < 36; i++ {
				fmt.Fprintf(&sb, "data: {\"delta\":%d}\n\n", i)
			}
			_, _ = w.Write([]byte(sb.String()))
		case 4:
			// Complete stream carrying engine timings with prompt_n >= 1024 and only 3 events:
			// teaches BOTH prefill (2000) and decode (100) strictly through answer.prefillRate/decodeRate!
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
				"data: {\"choices\":[],\"timings\":{\"cache_n\":0,\"prompt_n\":2048,\"prompt_per_second\":2000,\"predicted_n\":10,\"predicted_per_second\":100}}\n\n" +
				"data: [DONE]\n\n"))
		}
	})
	b1Srv := makeBackend(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
			"data: {\"choices\":[],\"timings\":{\"cache_n\":0,\"prompt_n\":2048,\"prompt_per_second\":400,\"predicted_n\":10,\"predicted_per_second\":20}}\n\n" +
			"data: [DONE]\n\n"))
	})

	prioKey := "prio-secret"
	newRig := func(t *testing.T) *httptest.Server {
		t.Helper()
		rawCfg := fmt.Sprintf(`
poll_api_key_env: POLL
affinity: {enabled: false}
placement:
  scorers: {latency: 2, queue: 1}
clients:
  - {name: prio, key_sha256: %s, priority: true}
  - {name: user, key_sha256: %s}
backends:
  - name: b0
    url: %s
    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}
    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 2, fallback_slot_ctx: 100000}
  - name: b1
    url: %s
    seed_prefill_tok_per_s: 400
    seed_decode_tok_per_s: 20
    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}
    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 2, fallback_slot_ctx: 100000}
`, config.HashKey(prioKey), config.HashKey(userKey), b0Srv.URL, b1Srv.URL)
		cfg, err := config.Parse([]byte(rawCfg), func(k string) string {
			if k == "POLL" {
				return pollKey
			}
			return ""
		}, os.ReadFile)
		if err != nil {
			t.Fatal(err)
		}
		clients, err := cfg.ClientKeys(os.Getenv, os.ReadFile)
		if err != nil {
			t.Fatal(err)
		}
		log := slog.New(slog.NewJSONHandler(io.Discard, nil))
		bal := balancer.New(cfg, log, metrics.New())
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan struct{})
		go func() { bal.Run(ctx); close(done) }()
		t.Cleanup(func() { cancel(); <-done })
		srv := httptest.NewServer(proxy.New(cfg, bal, clients, log, metrics.New()))
		t.Cleanup(srv.Close)
		return srv
	}

	bigPrompt := strings.Repeat("abcdef ", 600) // > 4200 bytes -> > 1400 estimated tokens (>= 1024)

	// Rig A: verify non-streamed skip, prompt_n==1 cache-hit skip (while learning decodeRate from timings),
	// smallUncachedPrompt disconnect skip, and partial-stream disconnect wall-clock prefill learning!
	srvA := newRig(t)
	if got := backendOf(t, chat(context.Background(), t, srvA.URL, prioKey, false, bigPrompt)); got != "b0/priority" {
		t.Fatalf("priority non-streamed went to %s, want b0/priority", got)
	}
	// Mode 0: teaches b0 its decodeRate (100 tok/s) ONLY via timings.predicted_per_second, while
	// skipping prefill because prompt_n == 1 < 1024. b0 still lacks prefill, so b1 still wins.
	b0Mode.Store(0)
	if got := backendOf(t, chat(context.Background(), t, srvA.URL, prioKey, true, bigPrompt)); got != "b0/priority" {
		t.Fatalf("priority mode-0 stream went to %s, want b0/priority", got)
	}
	if got := backendOf(t, chat(context.Background(), t, srvA.URL, userKey, true, "still unmeasured prefill")); got != "b1/scored" {
		t.Fatalf("after prompt_n==1 stream, normal request went to %s, want b1/scored", got)
	}

	// Mode 5: non-streamed response truncated mid-body after first byte (upstream rerr != nil,
	// panic(http.ErrAbortHandler)): `if !streamed { return }` in the defer must NOT record prefill!
	b0Mode.Store(5)
	brokenResp, brokenErr := http.DefaultClient.Do(func() *http.Request {
		body := fmt.Sprintf(`{"model":"m","stream":false,"max_tokens":64,"messages":[{"role":"user","content":%q}]}`, bigPrompt)
		req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, srvA.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+prioKey)
		return req
	}())
	if brokenErr == nil {
		_, _ = io.Copy(io.Discard, brokenResp.Body)
		_ = brokenResp.Body.Close()
	}
	if got := backendOf(t, chat(context.Background(), t, srvA.URL, userKey, true, "after truncated non-stream")); got != "b1/scored" {
		t.Fatalf("after truncated non-streamed response, normal request went to %s, want b1/scored", got)
	}

	// Mode 1: client disconnects after a prompt_n==1 chunk -> smallUncachedPrompt prevents fallback prefill learning!
	b0Mode.Store(1)
	cancelStreamAfterFirstChunk(t, srvA.URL, prioKey, bigPrompt, b0FirstChunk)
	eventually(t, func() bool {
		return backendOf(t, chat(context.Background(), t, srvA.URL, userKey, true, "check after mode-1 disconnect")) == "b1/scored"
	})
	if got := backendOf(t, chat(context.Background(), t, srvA.URL, userKey, true, "confirm still b1")); got != "b1/scored" {
		t.Fatalf("after mode-1 small-prompt disconnect, normal request went to %s, want b1/scored", got)
	}

	// Mode 2: client disconnects after first byte on a timeless >=1024-token stream ->
	// recordStreamPrefill teaches b0 its fast wall-clock prefill rate (> 100,000 -> clamped),
	// combining with the decodeRate learned in Mode 0 so b0 now beats b1!
	b0Mode.Store(2)
	cancelStreamAfterFirstChunk(t, srvA.URL, prioKey, bigPrompt, b0FirstChunk)
	eventually(t, func() bool {
		return backendOf(t, chat(context.Background(), t, srvA.URL, userKey, false, "check after mode-2 disconnect")) == "b0/scored"
	})
	close(b0HoldDisconnect)

	// Rig B: verify complete timeless stream (EOF fallback RecordTiming + decodeSpeed, e.g. /v1/messages)
	// makes completely unseeded b0 measured and beats b1!
	srvB := newRig(t)
	b0Mode.Store(3)
	if got := backendOf(t, chat(context.Background(), t, srvB.URL, prioKey, true, bigPrompt)); got != "b0/priority" {
		t.Fatalf("priority mode-3 timeless stream went to %s, want b0/priority", got)
	}
	if got := backendOf(t, chat(context.Background(), t, srvB.URL, userKey, false, "check after EOF fallback")); got != "b0/scored" {
		t.Fatalf("after timeless EOF stream, normal request went to %s, want b0/scored", got)
	}

	// Rig C: verify 3-event stream with timings (prompt_n >= 1024, predicted_n >= 2) makes completely
	// unseeded b0 measured strictly via answer.prefillRate() and answer.decodeRate()!
	srvC := newRig(t)
	b0Mode.Store(4)
	if got := backendOf(t, chat(context.Background(), t, srvC.URL, prioKey, true, "short")); got != "b0/priority" {
		t.Fatalf("priority mode-4 timings stream went to %s, want b0/priority", got)
	}
	if got := backendOf(t, chat(context.Background(), t, srvC.URL, userKey, false, "check after timings stream")); got != "b0/scored" {
		t.Fatalf("after 3-event timings stream, normal request went to %s, want b0/scored", got)
	}
}

func cancelStreamAfterFirstChunk(t *testing.T, baseURL, key, prompt string, firstChunk <-chan struct{}) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	body := fmt.Sprintf(`{"model":"m","stream":true,"max_tokens":64,"messages":[{"role":"user","content":%q}]}`, prompt)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	buf := make([]byte, 256)
	_, _ = resp.Body.Read(buf)
	<-firstChunk
	cancel()
	// Give the proxy handler a moment to observe the broken client write / context cancellation.
	_, _ = io.Copy(io.Discard, resp.Body)
}
