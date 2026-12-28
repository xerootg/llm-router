// SPDX-License-Identifier: AGPL-3.0-only

package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/config"
)

const leaseTestKey = "lease-test-key"

// fakeBox imitates a llama-server box that an agent can scale down: /health
// is toggleable, /slots is disabled (the router falls back to counting its own
// requests), and the chat endpoint streams one event and then waits on a gate.
type fakeBox struct {
	srv     *httptest.Server
	healthy atomic.Bool
	active  atomic.Int32
	gate    chan struct{}
}

func newFakeBox(t *testing.T) *fakeBox {
	t.Helper()
	f := &fakeBox{gate: make(chan struct{})}
	f.healthy.Store(true)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		if !f.healthy.Load() {
			http.Error(w, `{"error":"down"}`, http.StatusServiceUnavailable)
			return
		}
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("GET /slots", func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "disabled", http.StatusNotImplemented)
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		f.active.Add(1)
		defer f.active.Add(-1)
		var req struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if !req.Stream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"done":true}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: 1\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-f.gate:
		case <-r.Context().Done():
			return
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	})
	f.srv = httptest.NewServer(mux)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeBox) open() { close(f.gate) }

// leaseConfig builds the raw YAML for a rig over the given backends.
func leaseConfig(t *testing.T, leasePath string, adminKey bool, boxes ...*fakeBox) string {
	t.Helper()
	var b strings.Builder
	if adminKey {
		b.WriteString("admin_key_env: ADMIN_KEY\n")
	}
	fmt.Fprintf(&b, "maintenance: {path: %q, max_ttl: 1h, min_free_slots: 1}\nbackends:\n", leasePath)
	for i, f := range boxes {
		fmt.Fprintf(&b, `  - name: b%d
    url: %s
    reserve_slots: 1
    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}
    capacity: {fallback_slots: 2, fallback_slot_ctx: 100000}
`, i, f.srv.URL)
	}
	return b.String()
}

// leaseRig starts a full router (run) and returns the proxy and admin URLs.
func leaseRig(t *testing.T, yaml string) (proxyURL, adminURL string) {
	t.Helper()
	cfg, err := config.Parse([]byte(yaml), func(k string) string {
		if k == "ADMIN_KEY" {
			return leaseTestKey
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
	pl, _ := net.Listen("tcp", "127.0.0.1:0")
	al, _ := net.Listen("tcp", "127.0.0.1:0")
	stopCtx, cancel := context.WithCancel(context.Background())
	// done only signals that run has stopped; its error is uninteresting
	// here (the stop is the assertion), so the goroutine drops it.
	done := make(chan struct{}, 1)
	logw := io.Discard
	if testing.Verbose() {
		logw = os.Stderr
	}
	go func() {
		_ = run(stopCtx, pl, al, cfg, clients, slog.New(slog.NewTextHandler(logw, nil)))
		close(done)
	}()
	t.Cleanup(func() {
		cancel()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Error("run did not stop")
		}
	})
	return "http://" + pl.Addr().String(), "http://" + al.Addr().String()
}

// streamChat starts a streaming request and returns after the first event.
func streamChat(t *testing.T, proxyURL, content string) (*http.Response, *bufio.Reader) {
	t.Helper()
	body := fmt.Sprintf(`{"stream":true,"messages":[{"role":"user","content":%q}]}`, content)
	resp, err := http.Post(proxyURL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = resp.Body.Close() })
	br := bufio.NewReader(resp.Body)
	if line, _ := br.ReadString('\n'); line != "data: 1\n" {
		t.Fatalf("first line %q", line)
	}
	return resp, br
}

func chat(t *testing.T, proxyURL, content string) *http.Response {
	t.Helper()
	body := fmt.Sprintf(`{"messages":[{"role":"user","content":%q}]}`, content)
	resp, err := http.Post(proxyURL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	return resp
}

func leasePost(t *testing.T, adminURL, path, body, key string) (int, map[string]any) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, adminURL+path, strings.NewReader(body))
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	var out map[string]any
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	_ = json.Unmarshal(raw, &out)
	return resp.StatusCode, out
}

func leaseStatus(t *testing.T, adminURL, key string) map[string]any {
	t.Helper()
	req, _ := http.NewRequest(http.MethodGet, adminURL+"/status", nil)
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d", resp.StatusCode)
	}
	var out map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	return out
}

// leaseState returns the lease state of a backend from /status ("" = none).
func leaseState(t *testing.T, adminURL, key, backend string) string {
	t.Helper()
	st := leaseStatus(t, adminURL, key)
	for _, b := range st["backends"].([]any) {
		bm := b.(map[string]any)
		if bm["name"] == backend {
			le, _ := bm["lease"].(map[string]any)
			if le == nil {
				return ""
			}
			s, _ := le["state"].(string)
			return s
		}
	}
	t.Fatalf("backend %q not in status", backend)
	return ""
}

func waitLeaseGone(t *testing.T, adminURL, key, backend string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for leaseState(t, adminURL, key, backend) != "" {
		if time.Now().After(deadline) {
			t.Fatalf("lease on %s never cleared", backend)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// Draining a backend with a stream in flight: the stream finishes, new
// requests (affinity included) go to the other backend, wait reports drained,
// and after release plus a passing health check the backend serves again.
func TestLeaseDrainEndToEnd(t *testing.T) {
	tdir := t.TempDir()
	a, b := newFakeBox(t), newFakeBox(t)
	proxyURL, adminURL := leaseRig(t, leaseConfig(t, filepath.Join(tdir, "leases.json"), true, a, b))

	_, br := streamChat(t, proxyURL, "x")
	code, out := leasePost(t, adminURL, "/lease/take",
		`{"backend":"b0","holder":"agent","reason":"upgrade","ttl":"1h"}`, leaseTestKey)
	if code != http.StatusOK || out["drained"] != false {
		t.Fatalf("take: %d %v", code, out)
	}
	// A new request lands on b1 while b0 drains.
	if got := chat(t, proxyURL, "y").Header.Get("X-LLM-Router-Backend"); got != "b1" {
		t.Fatalf("new request on %s, want b1", got)
	}
	// wait reports drained once the stream finishes.
	a.open()
	if _, err := io.ReadAll(br); err != nil {
		t.Fatal(err)
	}
	code, out = leasePost(t, adminURL, "/lease/wait", `{"backend":"b0","timeout":"5s"}`, leaseTestKey)
	if code != http.StatusOK || out["drained"] != true {
		t.Fatalf("wait: %d %v", code, out)
	}
	if st := leaseState(t, adminURL, leaseTestKey, "b0"); st != "drained" {
		t.Fatalf("state %q, want drained", st)
	}
	// Release: returning, then back in the pool after health passes.
	code, out = leasePost(t, adminURL, "/lease/release", `{"backend":"b0","holder":"agent"}`, leaseTestKey)
	if code != http.StatusOK {
		t.Fatalf("release: %d %v", code, out)
	}
	// While returning the wait ends but is not drained.
	code, out = leasePost(t, adminURL, "/lease/wait", `{"backend":"b0","timeout":"1s"}`, leaseTestKey)
	if code != http.StatusOK || out["drained"] != false {
		t.Fatalf("wait while returning: %d %v, want drained=false", code, out)
	}
	waitLeaseGone(t, adminURL, leaseTestKey, "b0")
	if got := chat(t, proxyURL, "z").Header.Get("X-LLM-Router-Backend"); got != "b0" {
		t.Fatalf("after return: on %s, want b0", got)
	}
	b.open()
}

// The capacity check refuses a lease the fleet cannot carry, unless forced.
func TestLeaseRefusedAndForced(t *testing.T) {
	tdir := t.TempDir()
	a, b := newFakeBox(t), newFakeBox(t)
	proxyURL, adminURL := leaseRig(t, leaseConfig(t, filepath.Join(tdir, "leases.json"), true, a, b))

	// Hold both boxes: the first stream goes to b0, the second fills b1's last
	// usable slot (one of its two slots is the priority reserve).
	r0, _ := streamChat(t, proxyURL, "hold0")
	r1, _ := streamChat(t, proxyURL, "hold1")
	if got := r0.Header.Get("X-LLM-Router-Backend"); got != "b0" {
		t.Fatalf("hold0 on %s, want b0", got)
	}
	if got := r1.Header.Get("X-LLM-Router-Backend"); got != "b1" {
		t.Fatalf("hold1 on %s, want b1", got)
	}

	code, out := leasePost(t, adminURL, "/lease/take",
		`{"backend":"b0","holder":"agent","reason":"upgrade","ttl":"1h"}`, leaseTestKey)
	if code != http.StatusConflict {
		t.Fatalf("take: %d %v, want 409", code, out)
	}
	if msg, _ := out["error"].(string); !strings.Contains(msg, "min_free_slots") {
		t.Fatalf("reason %q", msg)
	}
	code, _ = leasePost(t, adminURL, "/lease/take",
		`{"backend":"b0","holder":"agent","reason":"upgrade","ttl":"1h","force":true}`, leaseTestKey)
	if code != http.StatusOK {
		t.Fatalf("forced take: %d", code)
	}
	a.open()
	b.open()
}

// One backend alone: no other healthy backend, refused; force works.
func TestLeaseRefusedSingleBackend(t *testing.T) {
	tdir := t.TempDir()
	a := newFakeBox(t)
	yaml := fmt.Sprintf(`admin_key_env: ADMIN_KEY
maintenance: {path: %q, max_ttl: 1h, min_free_slots: 1}
backends:
  - name: only
    url: %s
    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}
    capacity: {fallback_slots: 2}
`, filepath.Join(tdir, "leases.json"), a.srv.URL)
	_, adminURL := leaseRig(t, yaml)
	code, out := leasePost(t, adminURL, "/lease/take",
		`{"backend":"only","holder":"agent","reason":"upgrade","ttl":"1h"}`, leaseTestKey)
	if code != http.StatusConflict || !strings.Contains(out["error"].(string), "no other healthy backend") {
		t.Fatalf("take: %d %v", code, out)
	}
}

// Expiry returns the backend only once its health check passes: while the box
// is down the lease stays returning and the router keeps traffic away.
func TestLeaseExpiryWaitsForHealth(t *testing.T) {
	tdir := t.TempDir()
	a, b := newFakeBox(t), newFakeBox(t)
	proxyURL, adminURL := leaseRig(t, leaseConfig(t, filepath.Join(tdir, "leases.json"), true, a, b))

	code, _ := leasePost(t, adminURL, "/lease/take",
		`{"backend":"b0","holder":"agent","reason":"upgrade","ttl":"300ms"}`, leaseTestKey)
	if code != http.StatusOK {
		t.Fatalf("take: %d", code)
	}
	a.healthy.Store(false) // the agent scales the box down
	deadline := time.Now().Add(3 * time.Second)
	for leaseState(t, adminURL, leaseTestKey, "b0") != "returning" {
		if time.Now().After(deadline) {
			t.Fatalf("lease state %q, want returning after expiry", leaseState(t, adminURL, leaseTestKey, "b0"))
		}
		time.Sleep(10 * time.Millisecond)
	}
	for range 5 {
		if got := chat(t, proxyURL, "x").Header.Get("X-LLM-Router-Backend"); got != "b1" {
			t.Fatalf("request on %s while returning, want b1", got)
		}
	}
	// The box comes back: the health check passes and the lease clears.
	a.healthy.Store(true)
	waitLeaseGone(t, adminURL, leaseTestKey, "b0")
	// A fresh conversation (the old one keeps its b1 affinity on purpose)
	// goes back to the returned backend.
	if got := chat(t, proxyURL, "fresh conversation").Header.Get("X-LLM-Router-Backend"); got != "b0" {
		t.Fatalf("after return: on %s, want b0", got)
	}
}

// Leases survive a router restart via the lease file.
func TestLeaseSurvivesRestart(t *testing.T) {
	tdir := t.TempDir()
	a, b := newFakeBox(t), newFakeBox(t)
	yaml := leaseConfig(t, filepath.Join(tdir, "leases.json"), true, a, b)

	_, adminURL := leaseRig(t, yaml)
	code, _ := leasePost(t, adminURL, "/lease/take",
		`{"backend":"b0","holder":"agent","reason":"upgrade","ttl":"1h"}`, leaseTestKey)
	if code != http.StatusOK {
		t.Fatalf("take: %d", code)
	}

	// A second router over the same lease file restores the lease and keeps
	// b0 out of rotation (the rigs run concurrently; their listeners differ).
	proxyURL2, adminURL2 := leaseRig(t, yaml)
	if st := leaseState(t, adminURL2, leaseTestKey, "b0"); st != "drained" {
		t.Fatalf("after restart: state %q, want drained", st)
	}
	if got := chat(t, proxyURL2, "x").Header.Get("X-LLM-Router-Backend"); got != "b1" {
		t.Fatalf("after restart: on %s, want b1", got)
	}
}

// The admin port auth: without a key configured the lease API is disabled;
// with one, everything but the probes needs the bearer key.
func TestLeaseAuth(t *testing.T) {
	tdir := t.TempDir()
	a := newFakeBox(t)
	// No key configured: /status is open, the lease API refuses everything.
	_, adminURL := leaseRig(t, leaseConfig(t, filepath.Join(tdir, "leases-none.json"), false, a))
	code, out := leasePost(t, adminURL, "/lease/take",
		`{"backend":"b0","holder":"h","reason":"r","ttl":"1h"}`, "")
	if code != http.StatusForbidden {
		t.Fatalf("no key: take %d %v, want 403", code, out)
	}
	resp, err := http.Get(adminURL + "/status")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("no key: status %d, want 200", resp.StatusCode)
	}

	// Key configured: probes stay open, everything else needs the key.
	_, adminURL = leaseRig(t, leaseConfig(t, filepath.Join(tdir, "leases-key.json"), true, a))
	resp, err = http.Get(adminURL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("probe blocked: %d", resp.StatusCode)
	}
	for _, path := range []string{"/status", "/lease/list"} {
		resp, err := http.Get(adminURL + path)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("%s without key: %d, want 401", path, resp.StatusCode)
		}
	}
	req, _ := http.NewRequest(http.MethodGet, adminURL+"/lease/list", nil)
	req.Header.Set("Authorization", "Bearer "+leaseTestKey)
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("list with key: %d", resp.StatusCode)
	}
}

// The lease CLI drives the API end to end.
func TestLeaseCLI(t *testing.T) {
	tdir := t.TempDir()
	a, b := newFakeBox(t), newFakeBox(t)
	_, adminURL := leaseRig(t, leaseConfig(t, filepath.Join(tdir, "leases.json"), true, a, b))
	getenv := func(k string) string {
		if k == "LLM_ROUTER_ADMIN_KEY" {
			return leaseTestKey
		}
		return ""
	}
	addr := []string{"-addr", adminURL}
	var out, errBuf bytes.Buffer

	if code := runLease([]string{"take", "-addr", adminURL, "-backend", "b0", "-holder", "agent", "-reason", "upgrade", "-ttl", "1h"}, getenv, &out, &errBuf); code != 0 {
		t.Fatalf("take: code %d stderr %q", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "state=drained") || !strings.Contains(out.String(), "holder=agent") {
		t.Fatalf("take output %q", out.String())
	}
	out.Reset()
	if code := runLease(append([]string{"list"}, addr...), getenv, &out, &errBuf); code != 0 || !strings.Contains(out.String(), `"backend": "b0"`) {
		t.Fatalf("list: code %d out %q err %q", code, out.String(), errBuf.String())
	}
	out.Reset()
	if code := runLease(append([]string{"wait", "-backend", "b0", "-timeout", "2s"}, addr...), getenv, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "drained") {
		t.Fatalf("wait: code %d out %q err %q", code, out.String(), errBuf.String())
	}
	// The box is down for its maintenance, so after the release b0 stays
	// returning (its health checks fail) for as long as the checks below
	// need: a healthy box returns after Rise checks, within milliseconds here.
	a.healthy.Store(false)
	out.Reset()
	if code := runLease(append([]string{"release", "-backend", "b0", "-holder", "agent"}, addr...), getenv, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "returning") {
		t.Fatalf("release: code %d out %q err %q", code, out.String(), errBuf.String())
	}
	// Waiting on a returning backend is not drained: exit 1 with a plain
	// message.
	out.Reset()
	errBuf.Reset()
	if code := runLease(append([]string{"wait", "-addr", adminURL, "-backend", "b0", "-timeout", "1s"}, addr...), getenv, &out, &errBuf); code != 1 || !strings.Contains(out.String(), "returning") {
		t.Fatalf("wait returning: code %d out %q err %q", code, out.String(), errBuf.String())
	}
	// Waiting on a backend with no lease is also not drained: exit 1.
	out.Reset()
	if code := runLease([]string{"wait", "-addr", adminURL, "-backend", "b1", "-timeout", "1s"}, getenv, &out, &errBuf); code != 1 || !strings.Contains(out.String(), "no maintenance lease") {
		t.Fatalf("wait no lease: code %d out %q err %q", code, out.String(), errBuf.String())
	}
	// A second release finds nothing left to release (the record is returning
	// or already gone): exit 1 either way.
	out.Reset()
	errBuf.Reset()
	if code := runLease(append([]string{"release", "-backend", "b0"}, addr...), getenv, &out, &errBuf); code != 1 || !strings.Contains(errBuf.String(), "lease") {
		t.Fatalf("second release: code %d stderr %q", code, errBuf.String())
	}
	// A wrong key fails with the server's message.
	badEnv := func(string) string { return "wrong" }
	errBuf.Reset()
	if code := runLease(append([]string{"list"}, addr...), badEnv, &out, &errBuf); code != 1 || !strings.Contains(errBuf.String(), "admin key required") {
		t.Fatalf("bad key: code %d stderr %q", code, errBuf.String())
	}
	// Missing flags are usage errors.
	if code := runLease([]string{"take", "-backend", "b0"}, getenv, &out, &errBuf); code != 2 {
		t.Fatalf("missing holder: code %d, want 2", code)
	}
}

// The HTTP client timeout grows with the wait so a long server-side wait is
// not cut off by the client.
func TestLeaseClientTimeout(t *testing.T) {
	tests := []struct {
		http time.Duration
		wait string
		want time.Duration
	}{
		{30 * time.Second, "", 30 * time.Second},
		{30 * time.Second, "bogus", 30 * time.Second},
		{30 * time.Second, "10s", 40 * time.Second},
		{30 * time.Second, "5m", 5*time.Minute + 30*time.Second},
		{2 * time.Minute, "10s", 2 * time.Minute},
	}
	for _, tt := range tests {
		if got := leaseClientTimeout(tt.http, tt.wait); got != tt.want {
			t.Errorf("leaseClientTimeout(%v, %q) = %v, want %v", tt.http, tt.wait, got, tt.want)
		}
	}
}

// A bad wait value in /lease/take is a 400 with no side effects.
func TestLeaseTakeWaitValidation(t *testing.T) {
	tdir := t.TempDir()
	a, b := newFakeBox(t), newFakeBox(t)
	_, adminURL := leaseRig(t, leaseConfig(t, filepath.Join(tdir, "leases.json"), true, a, b))
	code, out := leasePost(t, adminURL, "/lease/take",
		`{"backend":"b0","holder":"h","reason":"r","ttl":"1h","wait":"abc"}`, leaseTestKey)
	if code != http.StatusBadRequest {
		t.Fatalf("bad wait: %d %v, want 400", code, out)
	}
	if st := leaseState(t, adminURL, leaseTestKey, "b0"); st != "" {
		t.Fatalf("a rejected take still holds a lease: %q", st)
	}
}
