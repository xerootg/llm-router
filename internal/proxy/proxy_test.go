// SPDX-License-Identifier: AGPL-3.0-only

package proxy_test

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/balancer"
	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/metrics"
	"github.com/xerootg/llm-router/internal/proxy"
)

const (
	pollKey = "poll-key"
	vipKey  = "vip-key"
	userKey = "user-key"
)

// fakeLlama imitates llama-server: /health, /slots (with API key) and a chat
// endpoint that streams two SSE events with a gate between them.
type fakeLlama struct {
	name    string
	ctxs    []int
	srv     *httptest.Server
	healthy atomic.Bool
	// breakStream drops the connection after the first SSE event.
	breakStream atomic.Bool
	// failStatus, when non-zero, answers every chat request with that status.
	failStatus atomic.Int32
	active     atomic.Int32
	served     atomic.Int32
	// streamEvents, when positive, is how many data events a stream sends,
	// streamGap apart, instead of the two gated ones.
	streamEvents atomic.Int32
	streamGap    time.Duration
	// streamTail, when set, is written as is after the streamEvents events.
	streamTail atomic.Value
	// plainBody, when set, answers a non-streamed request instead of the
	// default body.
	plainBody atomic.Value
	// signalsBody, when set, is answered on the fwe scheduler-signals
	// endpoint; signalsFail answers that endpoint with a 500 instead.
	signalsBody atomic.Value
	signalsFail atomic.Bool

	mu       sync.Mutex
	gate     chan struct{}
	canceled chan struct{}
}

func newFake(t *testing.T, name string, ctxs ...int) *fakeLlama {
	f := &fakeLlama{name: name, ctxs: ctxs, gate: make(chan struct{}), canceled: make(chan struct{}, 16)}
	f.healthy.Store(true)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		if !f.healthy.Load() {
			http.Error(w, `{"error":"loading"}`, http.StatusServiceUnavailable)
			return
		}
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("GET /slots", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+pollKey {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		busy := int(f.active.Load())
		var out []map[string]any
		for i, c := range f.ctxs {
			out = append(out, map[string]any{"id": i, "n_ctx": c, "is_processing": i < busy})
		}
		_ = json.NewEncoder(w).Encode(out)
	})
	mux.HandleFunc("GET /fwe/v1/signals", func(w http.ResponseWriter, _ *http.Request) {
		if f.signalsFail.Load() {
			http.Error(w, `{"error":"signals unavailable"}`, http.StatusInternalServerError)
			return
		}
		body, _ := f.signalsBody.Load().([]byte)
		if body == nil {
			http.Error(w, `{"error":"no signals"}`, http.StatusNotFound)
			return
		}
		_, _ = w.Write(body)
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		f.active.Add(1)
		defer f.active.Add(-1)
		f.served.Add(1)
		var req struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("X-Fake", f.name)
		if st := int(f.failStatus.Load()); st != 0 {
			http.Error(w, `{"error":"refused"}`, st)
			return
		}
		if !req.Stream {
			w.Header().Set("Content-Type", "application/json")
			if body, ok := f.plainBody.Load().(string); ok {
				_, _ = io.WriteString(w, body)
				return
			}
			_, _ = fmt.Fprintf(w, `{"backend":%q}`, f.name)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if n := int(f.streamEvents.Load()); n > 0 {
			for i := range n {
				if i > 0 {
					time.Sleep(f.streamGap)
				}
				_, _ = fmt.Fprintf(w, "data: {\"n\":%d}\n\n", i)
				w.(http.Flusher).Flush()
			}
			if tail, ok := f.streamTail.Load().(string); ok {
				_, _ = io.WriteString(w, tail)
			}
			return
		}
		_, _ = io.WriteString(w, "data: {\"n\":1}\n\n")
		w.(http.Flusher).Flush()
		if f.breakStream.Load() {
			panic(http.ErrAbortHandler)
		}
		f.mu.Lock()
		gate := f.gate
		f.mu.Unlock()
		select {
		case <-gate:
		case <-r.Context().Done():
			f.canceled <- struct{}{}
			return
		}
		_, _ = io.WriteString(w, "data: {\"n\":2}\n\ndata: [DONE]\n\n")
	})
	f.srv = httptest.NewServer(mux)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeLlama) open() {
	f.mu.Lock()
	close(f.gate)
	f.mu.Unlock()
}

type rig struct {
	url  string
	bal  *balancer.Balancer
	reg  *metrics.Registry
	logs *syncBuf
}

// syncBuf collects log output from several goroutines.
type syncBuf struct {
	mu sync.Mutex
	b  strings.Builder
}

func (s *syncBuf) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuf) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

func newRig(t *testing.T, extra string, urls ...string) *rig {
	return newRigHealth(t, extra, "{interval: 20ms, timeout: 200ms, fall: 2, rise: 2}", urls...)
}

func newRigHealth(t *testing.T, extra, health string, urls ...string) *rig {
	t.Helper()
	var b strings.Builder
	fmt.Fprintf(&b, "poll_api_key_env: POLL\nqueue: {max_size: 8, timeout: 3s}\nclients:\n  - {name: vip, key_sha256: %s, priority: true}\n%s\nbackends:\n",
		config.HashKey(vipKey), extra)
	for i, u := range urls {
		fmt.Fprintf(&b, `  - name: b%d
    url: %s
    reserve_slots: 1
    health: %s
    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 2, fallback_slot_ctx: 100000}
`, i, u, health)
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
	logs := &syncBuf{}
	var lw io.Writer = logs
	if testing.Verbose() {
		lw = io.MultiWriter(logs, os.Stderr)
	}
	log := slog.New(slog.NewJSONHandler(lw, nil))
	reg := metrics.New()
	bal := balancer.New(cfg, log, reg)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { bal.Run(ctx); close(done) }()
	t.Cleanup(func() { cancel(); <-done })
	srv := httptest.NewServer(proxy.New(cfg, bal, clients, log, reg))
	t.Cleanup(srv.Close)
	r := &rig{url: srv.URL, bal: bal, reg: reg, logs: logs}
	// Wait for the first /slots poll of every reachable backend.
	eventually(t, func() bool {
		for _, be := range bal.Status().Backends {
			if be.CapacityMode != "slots" && be.PollError == "" {
				return false
			}
		}
		return true
	})
	return r
}

func eventually(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("condition not met in time")
}

func chat(ctx context.Context, t *testing.T, url, key string, stream bool, content string) *http.Response {
	t.Helper()
	body := fmt.Sprintf(`{"model":"m","stream":%v,"max_tokens":16,"messages":[{"role":"user","content":%q}]}`, stream, content)
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func readEvent(t *testing.T, br *bufio.Reader) string {
	t.Helper()
	type res struct {
		s   string
		err error
	}
	ch := make(chan res, 1)
	go func() {
		var sb strings.Builder
		for {
			line, err := br.ReadString('\n')
			if err != nil {
				ch <- res{sb.String(), err}
				return
			}
			if line == "\n" {
				ch <- res{sb.String(), nil}
				return
			}
			sb.WriteString(line)
		}
	}()
	select {
	case r := <-ch:
		if r.err != nil {
			t.Fatalf("read event: %v", r.err)
		}
		return r.s
	case <-time.After(2 * time.Second):
		t.Fatal("event not delivered: the proxy buffers")
	}
	return ""
}

func TestStreamingIsNotBuffered(t *testing.T) {
	a := newFake(t, "a", 100000, 100000, 100000)
	r := newRig(t, "", a.srv.URL)
	resp := chat(context.Background(), t, r.url, userKey, true, "hi")
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != 200 || resp.Header.Get("X-LLM-Router-Backend") != "b0" || resp.Header.Get("X-LLM-Router-Reason") != "preferred" {
		t.Fatalf("status %d headers %v", resp.StatusCode, resp.Header)
	}
	br := bufio.NewReader(resp.Body)
	// The first event must arrive while the backend still holds the second.
	if ev := readEvent(t, br); ev != "data: {\"n\":1}\n" {
		t.Fatalf("first event %q", ev)
	}
	a.open()
	if ev := readEvent(t, br); ev != "data: {\"n\":2}\n" {
		t.Fatalf("second event %q", ev)
	}
	if ev := readEvent(t, br); ev != "data: [DONE]\n" {
		t.Fatalf("last event %q", ev)
	}
}

// A stream that breaks after the upstream status was sent is logged with that
// status, not 0.
func TestBrokenStreamLogsUpstreamStatus(t *testing.T) {
	a := newFake(t, "a", 100000, 100000, 100000)
	a.breakStream.Store(true)
	r := newRig(t, "", a.srv.URL)
	resp := chat(context.Background(), t, r.url, userKey, true, "hi")
	_, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	var line map[string]any
	eventually(t, func() bool {
		for _, l := range strings.Split(r.logs.String(), "\n") {
			if strings.Contains(l, `"msg":"request"`) {
				return json.Unmarshal([]byte(l), &line) == nil
			}
		}
		return false
	})
	if line["status"] != float64(200) || !strings.Contains(fmt.Sprint(line["error"]), "upstream stream") {
		t.Fatalf("log line %v, want status 200 with an upstream stream error", line)
	}
}

func TestClientDisconnectCancelsUpstream(t *testing.T) {
	a := newFake(t, "a", 100000, 100000, 100000)
	r := newRig(t, "", a.srv.URL)
	ctx, cancel := context.WithCancel(context.Background())
	resp := chat(ctx, t, r.url, userKey, true, "hi")
	br := bufio.NewReader(resp.Body)
	readEvent(t, br)
	cancel()
	_ = resp.Body.Close()
	select {
	case <-a.canceled:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream request was not canceled")
	}
	eventually(t, func() bool { return r.bal.Status().Backends[0].RouterInflight == 0 })
}

func TestSpillPriorityAndQueue(t *testing.T) {
	// b0 has 2 slots, one reserved: one normal request fills it.
	a := newFake(t, "a", 100000, 100000)
	b := newFake(t, "b", 100000, 100000)
	r := newRig(t, "", a.srv.URL, b.srv.URL)

	first := chat(context.Background(), t, r.url, userKey, true, "one")
	defer func() { _ = first.Body.Close() }()
	readEvent(t, bufio.NewReader(first.Body))
	if got := first.Header.Get("X-LLM-Router-Backend"); got != "b0" {
		t.Fatalf("first went to %s", got)
	}
	second := chat(context.Background(), t, r.url, userKey, false, "two")
	_, _ = io.Copy(io.Discard, second.Body)
	_ = second.Body.Close()
	if got := second.Header.Get("X-LLM-Router-Backend") + "/" + second.Header.Get("X-LLM-Router-Reason"); got != "b1/spill" {
		t.Fatalf("second: %s, want b1/spill", got)
	}
	// A priority key is never spilled while b0 is healthy.
	vip := chat(context.Background(), t, r.url, vipKey, false, "vip")
	_, _ = io.Copy(io.Discard, vip.Body)
	_ = vip.Body.Close()
	if got := vip.Header.Get("X-LLM-Router-Backend") + "/" + vip.Header.Get("X-LLM-Router-Reason"); got != "b0/priority" {
		t.Fatalf("vip: %s, want b0/priority", got)
	}

	// Fill b1 as well, then a third normal request queues until b0's stream ends.
	hold := chat(context.Background(), t, r.url, userKey, true, "hold")
	defer func() { _ = hold.Body.Close() }()
	readEvent(t, bufio.NewReader(hold.Body))
	if got := hold.Header.Get("X-LLM-Router-Backend"); got != "b1" {
		t.Fatalf("hold went to %s", got)
	}
	got := make(chan *http.Response, 1)
	go func() { got <- chat(context.Background(), t, r.url, userKey, false, "queued") }()
	eventually(t, func() bool { return r.bal.Status().QueueNormal == 1 })
	a.open()
	_, _ = io.Copy(io.Discard, first.Body)
	select {
	case q := <-got:
		_, _ = io.Copy(io.Discard, q.Body)
		_ = q.Body.Close()
		if q.StatusCode != 200 || q.Header.Get("X-LLM-Router-Backend") != "b0" {
			t.Fatalf("queued request: %d via %s", q.StatusCode, q.Header.Get("X-LLM-Router-Backend"))
		}
		// The wait is a distribution, not only a total: one observation, and a positive one.
		text := renderMetrics(t, r.reg)
		waited := map[string]string{"reason": "all_busy"}
		if got := sample(t, text, "llm_router_queue_wait_seconds_count", waited); got != 1 {
			t.Fatalf("queue wait observations %v, want 1", got)
		}
		if got := sample(t, text, "llm_router_queue_wait_seconds_sum", waited); got <= 0 {
			t.Fatalf("queue wait sum %v, want > 0", got)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("queued request never served")
	}
	b.open()

	var m strings.Builder
	_ = r.reg.Write(&m)
	for _, want := range []string{
		`llm_router_routed_total{backend="b1",reason="spill"} `,
		`llm_router_routed_total{backend="b0",reason="priority"} 1`,
		`llm_router_queued_total{reason="all_busy"} 1`,
		`llm_router_backend_up{backend="b0"} 1`,
	} {
		if !strings.Contains(m.String(), want) {
			t.Errorf("metrics missing %q", want)
		}
	}
}

func TestConnectRefusedGoesToNextBackend(t *testing.T) {
	dead := httptest.NewServer(http.NotFoundHandler())
	deadURL := dead.URL
	dead.Close()
	b := newFake(t, "b", 100000, 100000)
	// Health checks are slow and need 3 failures, so b0 still counts as healthy
	// and only the connect retry can get the request to b1.
	r := newRigHealth(t, "", "{interval: 1h, timeout: 200ms, fall: 3, rise: 2}", deadURL, b.srv.URL)
	if !r.bal.Status().Backends[0].Healthy {
		t.Fatal("b0 should still count as healthy")
	}
	resp := chat(context.Background(), t, r.url, userKey, false, "x")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if got := resp.Header.Get("X-LLM-Router-Backend") + "/" + resp.Header.Get("X-LLM-Router-Reason"); resp.StatusCode != 200 || got != "b1/failover" {
		t.Fatalf("status %d via %s, want 200 via b1/failover", resp.StatusCode, got)
	}
	var m strings.Builder
	_ = r.reg.Write(&m)
	if !strings.Contains(m.String(), `llm_router_connect_retries_total{backend="b0"} 1`) {
		t.Fatal("retry not counted")
	}
}

func TestHealthFailoverAndTooLarge(t *testing.T) {
	a := newFake(t, "a", 100000, 100000, 100000)
	b := newFake(t, "b", 100000, 100000, 100000)
	r := newRig(t, "", a.srv.URL, b.srv.URL)
	a.healthy.Store(false)
	eventually(t, func() bool { return !r.bal.Status().Backends[0].Healthy })
	resp := chat(context.Background(), t, r.url, userKey, false, "x")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if got := resp.Header.Get("X-LLM-Router-Backend") + "/" + resp.Header.Get("X-LLM-Router-Reason"); got != "b1/failover" {
		t.Fatalf("got %s, want b1/failover", got)
	}
	a.healthy.Store(true)
	eventually(t, func() bool { return r.bal.Status().Backends[0].Healthy })

	big := chat(context.Background(), t, r.url, userKey, false, strings.Repeat("w", 600_000))
	defer func() { _ = big.Body.Close() }()
	var e struct {
		Error struct{ Code string } `json:"error"`
	}
	_ = json.NewDecoder(big.Body).Decode(&e)
	if big.StatusCode != http.StatusRequestEntityTooLarge || e.Error.Code != "context_length_exceeded" {
		t.Fatalf("too large: %d %q", big.StatusCode, e.Error.Code)
	}
}

func TestPassthroughAndAffinity(t *testing.T) {
	a := newFake(t, "a", 100000, 100000, 100000)
	r := newRig(t, "", a.srv.URL)
	req, _ := http.NewRequest(http.MethodGet, r.url+"/health", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != 200 || resp.Header.Get("X-LLM-Router-Reason") != "passthrough" {
		t.Fatalf("passthrough: %d %s", resp.StatusCode, resp.Header.Get("X-LLM-Router-Reason"))
	}
	c := chat(context.Background(), t, r.url, userKey, false, "remember me")
	_, _ = io.Copy(io.Discard, c.Body)
	_ = c.Body.Close()
	// The proxy releases the lease, and so records affinity, in a deferred
	// call after the answer is written: the client can finish reading first.
	// Wait for the release, then check the entry exactly.
	eventually(t, func() bool { return r.bal.Status().Backends[0].RouterInflight == 0 })
	if r.bal.Status().AffinityEntries != 1 {
		t.Fatal("affinity not recorded")
	}
}

// renderMetrics writes the registry in Prometheus text format.
func renderMetrics(t *testing.T, reg *metrics.Registry) string {
	t.Helper()
	var sb strings.Builder
	if err := reg.Write(&sb); err != nil {
		t.Fatal(err)
	}
	return sb.String()
}

// sample returns the value of the one series of family name whose label
// values match want (label -> value).
func sample(t *testing.T, text, name string, want map[string]string) float64 {
	t.Helper()
	for line := range strings.SplitSeq(text, "\n") {
		if !strings.HasPrefix(line, name) {
			continue
		}
		vals, rest, ok := strings.Cut(line, "{")
		if !ok || vals != name {
			continue
		}
		labels, value, ok := strings.Cut(rest, "}")
		if !ok {
			continue
		}
		got := map[string]string{}
		for _, l := range strings.Split(labels, ",") {
			k, v, ok := strings.Cut(l, "=")
			if ok {
				got[k] = strings.Trim(v, `"`)
			}
		}
		matched := true
		for k, v := range want {
			if got[k] != v {
				matched = false
				break
			}
		}
		if !matched {
			continue
		}
		var v float64
		if _, err := fmt.Sscanf(strings.TrimSpace(value), "%g", &v); err != nil {
			t.Fatalf("parse %q: %v", value, err)
		}
		return v
	}
	t.Fatalf("series %s not found in:\n%s", name, text)
	return 0
}

func TestTTFTRecorded(t *testing.T) {
	a := newFake(t, "a", 100000, 100000)
	r := newRig(t, "", a.srv.URL)
	c := chat(context.Background(), t, r.url, userKey, true, "hi")
	buf := make([]byte, 64)
	if _, err := c.Body.Read(buf); err != nil {
		t.Fatal(err)
	}
	_ = c.Body.Close()
	text := renderMetrics(t, r.reg)
	if got := sample(t, text, "llm_router_ttft_seconds_count", map[string]string{"backend": "b0"}); got != 1 {
		t.Fatalf("ttft count %v, want 1", got)
	}
	if got := sample(t, text, "llm_router_ttft_seconds_sum", map[string]string{"backend": "b0"}); got <= 0 {
		t.Fatalf("ttft sum %v, want > 0", got)
	}
}

func TestTTFTNotRecordedOnFailure(t *testing.T) {
	// The backend refuses the connection: the router answers 502 itself, so no
	// first byte was produced and the TTFT counters stay at zero. Health checks
	// are off (1h interval): if they marked the backend down before the request,
	// the request would queue to a timeout (503) instead of testing the dial.
	r := newRigHealth(t, "", "{interval: 1h, timeout: 200ms, fall: 3, rise: 2}", "http://127.0.0.1:1")
	c := chat(context.Background(), t, r.url, userKey, false, "hi")
	_, _ = io.Copy(io.Discard, c.Body)
	_ = c.Body.Close()
	if c.StatusCode != http.StatusBadGateway {
		t.Fatalf("status %d, want 502", c.StatusCode)
	}
	// The registry emits a series only once it has a value: no first byte ever
	// happened, so the TTFT families carry no data line at all.
	text := renderMetrics(t, r.reg)
	for line := range strings.SplitSeq(text, "\n") {
		if strings.HasPrefix(line, "llm_router_ttft_seconds_count{") {
			t.Fatalf("unexpected TTFT series: %s", line)
		}
	}
}

// An upstream error response still has body bytes, but only successful
// responses count toward TTFT.
func TestTTFTNotRecordedOnErrorStatus(t *testing.T) {
	a := newFake(t, "a", 100000, 100000, 100000)
	a.failStatus.Store(http.StatusInternalServerError)
	r := newRig(t, "", a.srv.URL)
	// The backend answers 500 with a body: the router forwards it, and the
	// body bytes must not count as a first token.
	resp := chat(context.Background(), t, r.url, userKey, false, "hi")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("status %d, want the backend's 500", resp.StatusCode)
	}
	text := renderMetrics(t, r.reg)
	for line := range strings.SplitSeq(text, "\n") {
		if strings.HasPrefix(line, "llm_router_ttft_seconds_count{") {
			t.Fatalf("unexpected TTFT series: %s", line)
		}
	}
}

// Long-prompt routing end to end: a big uncached prompt goes to the
// fast_prefill backend even though it is the second choice, a small
// continuation stays with the affinity backend, and the metrics and logs carry
// the new reason and the time to first byte.
func TestLongPromptRouting(t *testing.T) {
	slow := newFake(t, "slow", 100000, 100000, 100000)
	fast := newFake(t, "fast", 100000, 100000, 100000)
	var b strings.Builder
	fmt.Fprintf(&b, "poll_api_key_env: POLL\nqueue: {max_size: 8, timeout: 3s}\nlong_prompt: {tokens: 1000}\nclients:\n  - {name: user, key_sha256: %s}\nbackends:\n", config.HashKey(userKey))
	for i, f := range []*fakeLlama{slow, fast} {
		flag := ""
		if i == 1 {
			flag = "\n    fast_prefill: true"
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
	logs := &syncBuf{}
	log := slog.New(slog.NewJSONHandler(logs, nil))
	reg := metrics.New()
	bal := balancer.New(cfg, log, reg)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { bal.Run(ctx); close(done) }()
	t.Cleanup(func() { cancel(); <-done })
	srv := httptest.NewServer(proxy.New(cfg, bal, clients, log, reg))
	t.Cleanup(srv.Close)
	eventually(t, func() bool {
		for _, be := range bal.Status().Backends {
			if be.CapacityMode != "slots" {
				return false
			}
		}
		return true
	})

	// 6 kB body: ~2000 estimated prompt tokens, above the 1000-token threshold,
	// no affinity yet: fast backend (the second choice) with reason long_prompt.
	big := strings.Repeat("w", 6000)
	resp := chat(context.Background(), t, srv.URL, userKey, false, big)
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if got := resp.Header.Get("X-LLM-Router-Backend") + "/" + resp.Header.Get("X-LLM-Router-Reason"); got != "b1/long_prompt" {
		t.Fatalf("big prompt: %s, want b1/long_prompt", got)
	}

	// Same conversation again (the key is the first message, and the estimate
	// did not grow): below the threshold, stays on the fast backend by affinity.
	resp = chat(context.Background(), t, srv.URL, userKey, false, big)
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if got := resp.Header.Get("X-LLM-Router-Backend") + "/" + resp.Header.Get("X-LLM-Router-Reason"); got != "b1/affinity" {
		t.Fatalf("continuation: %s, want b1/affinity", got)
	}

	// A different conversation with a tiny prompt: normal order (b0).
	resp = chat(context.Background(), t, srv.URL, userKey, false, "hi")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if got := resp.Header.Get("X-LLM-Router-Backend") + "/" + resp.Header.Get("X-LLM-Router-Reason"); got != "b0/preferred" {
		t.Fatalf("small prompt: %s, want b0/preferred", got)
	}

	text := renderMetrics(t, reg)
	if got := sample(t, text, "llm_router_ttft_seconds_count", map[string]string{"backend": "b1"}); got != 2 {
		t.Fatalf("ttft count for b1 %v, want 2", got)
	}
	for _, want := range []string{
		`llm_router_routed_total{backend="b1",reason="long_prompt"} 1`,
		`llm_router_routed_total{backend="b1",reason="affinity"} 1`,
	} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %q in:\n%s", want, text)
		}
	}
	eventually(t, func() bool {
		return strings.Count(logs.String(), `"ttft_ms"`) >= 3
	})
}

// A long enough stream is measured: one observation per backend with the
// tokens per second between its first and its last event.
func TestDecodeSpeedRecorded(t *testing.T) {
	a := newFake(t, "a", 100000, 100000)
	a.streamEvents.Store(48)
	a.streamGap = 2 * time.Millisecond
	r := newRig(t, "", a.srv.URL)
	resp := chat(context.Background(), t, r.url, userKey, true, "hi")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	b := map[string]string{"backend": "b0"}
	text := renderMetrics(t, r.reg)
	if got := sample(t, text, "llm_router_decode_tokens_per_second_count", b); got != 1 {
		t.Fatalf("decode observations %v, want 1", got)
	}
	// 46 tokens over about 47 gaps of 2 ms: near 500. A loaded test machine
	// sleeps longer, never shorter.
	if got := sample(t, text, "llm_router_decode_tokens_per_second_sum", b); got < 30 || got > 700 {
		t.Fatalf("decode speed %v tokens/s, want between 30 and 700", got)
	}
	if !strings.Contains(r.logs.b.String(), `"decode_events":48`) {
		t.Fatalf("request log has no decode_events 48: %s", r.logs.b.String())
	}
	// The stream reports no token count (no usage, no timings), so it
	// teaches the expected answer length nothing: events are not counted.
	eventually(t, func() bool { return r.bal.Status().Backends[0].RouterInflight == 0 })
	if got := r.bal.Status().ExpectedOutputTokens; got != 512 {
		t.Fatalf("expected answer length %d after an answer without a count, want 512", got)
	}
}

// A streamed answer teaches the expected answer length the token count its
// backend reports, not its events: a tool call held back and sent as a few
// events still counts every token. The client gets the stream byte for byte.
func TestAnswerLengthLearnedInTokens(t *testing.T) {
	for _, tc := range []struct {
		name string
		tail string
		want int
	}{
		{
			// fwe with stream_options.include_usage: a usage chunk after the
			// final one. 512 + (206-512)/10 = 481.4.
			name: "usage chunk",
			tail: "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n" +
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":206,\"total_tokens\":215},\"timings\":{\"predicted_n\":206}}\n\n" +
				"data: [DONE]\n\n",
			want: 481,
		},
		{
			// llama-server by default: timings on the final chunk only.
			name: "timings on the final chunk",
			tail: "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"predicted_n\":206,\"predicted_ms\":2000}}\n\n" +
				"data: [DONE]\n\n",
			want: 481,
		},
		{
			// Both in one chunk: usage wins.
			name: "usage over timings",
			tail: "data: {\"choices\":[],\"usage\":{\"completion_tokens\":2012},\"timings\":{\"predicted_n\":7}}\n\n" +
				"data: [DONE]\n\n",
			want: 662,
		},
		{
			name: "malformed final chunk",
			tail: "data: {\"choices\":[],\"usage\":{\"completion_tokens\":206}\n\ndata: [DONE]\n\n",
			want: 512,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newFake(t, "a", 100000, 100000)
			a.streamEvents.Store(3)
			a.streamTail.Store(tc.tail)
			r := newRig(t, "", a.srv.URL)
			resp := chat(context.Background(), t, r.url, userKey, true, "hi")
			got, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if err != nil {
				t.Fatal(err)
			}
			if want := "data: {\"n\":0}\n\ndata: {\"n\":1}\n\ndata: {\"n\":2}\n\n" + tc.tail; string(got) != want {
				t.Fatalf("client got %q, want %q", got, want)
			}
			eventually(t, func() bool { return r.bal.Status().Backends[0].RouterInflight == 0 })
			if got := r.bal.Status().ExpectedOutputTokens; got != tc.want {
				t.Fatalf("expected answer length %d, want %d", got, tc.want)
			}
		})
	}
}

// A non-streamed answer teaches the expected answer length nothing, even when
// its body carries usage: the proxy does not read answer bodies.
func TestAnswerLengthNotLearnedFromPlainAnswer(t *testing.T) {
	a := newFake(t, "a", 100000, 100000)
	a.plainBody.Store(`{"choices":[{"index":0,"message":{"role":"assistant","content":"x"}}],"usage":{"completion_tokens":206}}`)
	r := newRig(t, "", a.srv.URL)
	resp := chat(context.Background(), t, r.url, userKey, false, "hi")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	eventually(t, func() bool { return r.bal.Status().Backends[0].RouterInflight == 0 })
	if got := r.bal.Status().ExpectedOutputTokens; got != 512 {
		t.Fatalf("expected answer length %d after a non-streamed answer, want 512", got)
	}
}

// Short streams and answers that do not stream carry no speed: too few
// events make it a matter of one late arrival, and a JSON body has none.
func TestDecodeSpeedNotRecorded(t *testing.T) {
	a := newFake(t, "a", 100000, 100000)
	r := newRig(t, "", a.srv.URL)
	c := chat(context.Background(), t, r.url, userKey, true, "hi")
	readEvent(t, bufio.NewReader(c.Body))
	a.open()
	_, _ = io.Copy(io.Discard, c.Body)
	_ = c.Body.Close()
	plain := chat(context.Background(), t, r.url, userKey, false, "hi")
	_, _ = io.Copy(io.Discard, plain.Body)
	_ = plain.Body.Close()
	for line := range strings.SplitSeq(renderMetrics(t, r.reg), "\n") {
		if strings.HasPrefix(line, "llm_router_decode_tokens_per_second_count{") {
			t.Fatalf("unexpected decode speed series: %s", line)
		}
	}
}
