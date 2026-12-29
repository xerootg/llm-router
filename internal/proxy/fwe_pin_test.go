// SPDX-License-Identifier: AGPL-3.0-only

package proxy_test

import (
	"bytes"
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

	"github.com/xerootg/llm-router/internal/balancer"
	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/fwesignals"
	"github.com/xerootg/llm-router/internal/metrics"
	"github.com/xerootg/llm-router/internal/proxy"
)

// fweInstance is the instance id the fake fwe engine publishes.
const fweInstance = "a1b2c3d4e5f60718"

// fakeFwe imitates an fwe engine: schema-5 signals for four slots and a chat
// endpoint that enforces the pin the way the engine does. A pinned request
// whose pin names the slot's current epoch is accepted and moves the slot to
// the next epoch; one that does not is refused with a slot conflict. freeze
// pins the signals body at its current picture while the engine moves on,
// the way a poll lags a slot that advanced.
type fakeFwe struct {
	srv *httptest.Server

	mu               sync.Mutex
	epochs           map[int64]int
	bodies           []string
	others           []string
	prefix           []string
	cacheN           int
	refuse409        bool
	failStatus       int
	conflictCode     string
	conflictSlotNCtx int

	frozen atomic.Value
}

func newFakeFwe(t *testing.T) *fakeFwe {
	f := &fakeFwe{epochs: map[int64]int{0: 4, 1: 4, 2: 3, 3: 3}, cacheN: -1, conflictCode: "slot_epoch"}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("GET /slots", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+pollKey {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		var out []map[string]any
		for i := 0; i < 4; i++ {
			out = append(out, map[string]any{"id": i, "n_ctx": 100000, "is_processing": false})
		}
		_ = json.NewEncoder(w).Encode(out)
	})
	mux.HandleFunc("GET /fwe/v1/signals", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(f.currentSignals())
	})
	handleCompletion := func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		f.bodies = append(f.bodies, string(raw))
		f.mu.Unlock()

		var body struct {
			Stream  bool            `json:"stream"`
			FweSlot *fwesignals.Pin `json:"fwe_slot"`
		}
		_ = json.Unmarshal(raw, &body)

		f.mu.Lock()
		if f.failStatus != 0 {
			// The engine answers with failStatus without advancing the slot.
			st := f.failStatus
			f.mu.Unlock()
			f.writeStatus(w, st, `{"error":{"type":"bad_request","code":"nope"}}`)
			return
		}
		if body.FweSlot != nil {
			if f.refuse409 {
				f.mu.Unlock()
				f.writeStatus(w, http.StatusConflict, `{"error":{"type":"bad_request","code":"nope"}}`)
				return
			}
			if got, ok := f.epochs[body.FweSlot.ID]; !ok || got != int(body.FweSlot.Epoch) {
				f.mu.Unlock()
				f.writeStatus(w, http.StatusConflict, f.conflictBody())
				return
			}
			// The request is admitted: the slot moves to the next epoch.
			f.epochs[body.FweSlot.ID]++
		}
		f.mu.Unlock()

		if body.FweSlot == nil && f.refuse409 {
			f.writeStatus(w, http.StatusConflict, `{"error":{"type":"bad_request","code":"nope"}}`)
			return
		}
		if !body.Stream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"backend":"b0"}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"n\":1}\n\ndata: {\"n\":2}\n\n")
		_, _ = fmt.Fprintf(w, "data: {\"timings\":{\"predicted_n\":16,\"cache_n\":%d}}\n\n", f.cacheNValue())
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}
	mux.HandleFunc("POST /v1/chat/completions", handleCompletion)
	mux.HandleFunc("POST /v1/completions", handleCompletion)
	// The engine serves no embeddings endpoint: whatever arrives there is
	// refused with a plain 404, the way an engine that only generates does.
	mux.HandleFunc("POST /v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		f.others = append(f.others, string(raw))
		f.mu.Unlock()
		f.writeStatus(w, http.StatusNotFound, `{"error":{"type":"not_found","code":"path"}}`)
	})
	f.srv = httptest.NewServer(mux)
	t.Cleanup(f.srv.Close)
	return f
}

// writeStatus answers with a status and a JSON body.
func (f *fakeFwe) writeStatus(w http.ResponseWriter, status int, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = io.WriteString(w, body)
}

// conflictBody is the slot-conflict answer, with the code a test has set.
func (f *fakeFwe) conflictBody() string {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.conflictSlotNCtx > 0 {
		return fmt.Sprintf(`{"error":{"type":"slot_conflict","code":%q,"slot":{"id":2,"epoch":3,"busy":false,"n_ctx":%d}}}`,
			f.conflictCode, f.conflictSlotNCtx)
	}
	if f.conflictCode == "slot_instance" {
		return `{"error":{"type":"slot_conflict","code":"slot_instance"}}`
	}
	return fmt.Sprintf(`{"error":{"type":"slot_conflict","code":%q,"slot":{"id":2,"epoch":3,"busy":false}}}`,
		f.conflictCode)
}

// cacheNValue reads the cache_n the final chunk reports.
func (f *fakeFwe) cacheNValue() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.cacheN
}

// currentSignals is the frozen body once freeze ran, the live one before.
func (f *fakeFwe) currentSignals() []byte {
	if b, ok := f.frozen.Load().([]byte); ok {
		return b
	}
	return f.signals()
}

// freeze pins the signals body at its current picture.
func (f *fakeFwe) freeze() {
	f.frozen.Store(f.signals())
}

// advanceEpoch moves a slot past its pinned epoch on the engine, before the
// next poll would report it.
func (f *fakeFwe) advanceEpoch(id int64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.epochs[id]++
}

// signals renders the schema-5 signals body from the engine's current state.
func (f *fakeFwe) signals() []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	cached := [4]int{500, 300, 0, 0}
	slots := make([]string, 0, 4)
	for i := range cached {
		s := fmt.Sprintf(`{"id":%d,"state":"idle","n_ctx":100000,"cached_tokens":%d,"epoch":%d,"reuse":"full_resident_prefix"}`, i, cached[i], f.epochs[int64(i)])
		if i == 0 && len(f.prefix) > 0 {
			hashes, _ := json.Marshal(f.prefix)
			s = fmt.Sprintf(`{"id":0,"state":"idle","n_ctx":100000,"cached_tokens":500,"epoch":%d,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[500]}}`, f.epochs[0], hashes)
		}
		slots = append(slots, s)
	}
	return []byte(fmt.Sprintf(`{"schema_version":5,"instance":%q,"draining":false,"queue_depth":0,`+
		`"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[%s]}`, fweInstance, strings.Join(slots, ",")))
}

// received returns the raw chat bodies the engine has seen so far.
func (f *fakeFwe) received() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.bodies...)
}

// receivedOthers returns the raw bodies the engine has seen on its other
// slot paths.
func (f *fakeFwe) receivedOthers() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.others...)
}

// newFweRig runs one fwe backend behind the proxy, scorers on so the chain
// is computed and credit can be granted.
func newFweRig(t *testing.T, f *fakeFwe) *rig {
	t.Helper()
	var b strings.Builder
	fmt.Fprintf(&b, "poll_api_key_env: POLL\nqueue: {max_size: 8, timeout: 3s}\n"+
		// Affinity off: the pin must come from the signals alone.
		"affinity: {enabled: false}\n"+
		"placement:\n  scorers: {prefix_cache: 10, queue: 1}\nclients:\n  - {name: vip, key_sha256: %s}\nbackends:\n"+
		`  - name: b0
    url: %s
    signals: fwe
    reserve_slots: 1
    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}
    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 4, fallback_slot_ctx: 100000}
`, config.HashKey(vipKey), f.srv.URL)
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
	r := &rig{url: srv.URL, bal: bal, reg: reg, logs: logs}
	eventually(t, func() bool {
		be := bal.Status().Backends[0]
		return be.CapacityMode == "slots" && be.SignalsAgeMS != nil
	})
	return r
}

// chatBody is the exact body chat sends for one user message.
func chatBody(stream bool, content string) []byte {
	return []byte(fmt.Sprintf(`{"model":"m","stream":%v,"max_tokens":16,"messages":[{"role":"user","content":%q}]}`, stream, content))
}

// postPath sends a raw body to any path on the proxy.
func postPath(t *testing.T, url, key, path string, body []byte) *http.Response {
	t.Helper()
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, url+path, bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// publishChain puts the request's chain on slot 0 so the engine's signals
// credit it.
func publishChain(t *testing.T, f *fakeFwe, stream bool, content string) {
	t.Helper()
	chain := fwesignals.Chain(chatBody(stream, content), "")
	if len(chain) == 0 {
		t.Fatal("chain is empty")
	}
	f.mu.Lock()
	f.prefix = chain
	f.mu.Unlock()
}

// waitBodies waits for the engine to have seen n chat requests.
func waitBodies(t *testing.T, f *fakeFwe, n int) []string {
	t.Helper()
	var got []string
	eventually(t, func() bool {
		got = f.received()
		return len(got) >= n
	})
	return got
}

// The pin rides on the request as one spliced member: everything the client
// sent is byte-for-byte intact behind it.
func TestPinIsSpliced(t *testing.T) {
	f := newFakeFwe(t)
	const content = "Name the moons of Mars."
	publishChain(t, f, false, content)
	r := newFweRig(t, f)

	resp := chat(context.Background(), t, r.url, vipKey, false, content)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	_, _ = io.Copy(io.Discard, resp.Body)

	bodies := waitBodies(t, f, 1)
	pin := fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}
	want := `{"fwe_slot":` + string(pin.JSON()) + `,` + string(chatBody(false, content))[1:]
	if bodies[0] != want {
		t.Fatalf("body =\n%s\nwant\n%s", bodies[0], want)
	}
}

// A stale pin is refused with a slot conflict before any header is written;
// the refused pair stays spent, so the retry re-decides and pins a different
// slot instead of sending the same dead pin twice.
func TestSlotConflictRetries(t *testing.T) {
	f := newFakeFwe(t)
	const content = "What is the tallest mountain?"
	publishChain(t, f, false, content)
	r := newFweRig(t, f)
	// The engine's slot 0 moves before the poll reports it: the pin the
	// frozen picture grants is already stale.
	f.freeze()
	f.advanceEpoch(0)

	resp := chat(context.Background(), t, r.url, vipKey, false, content)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	_, _ = io.Copy(io.Discard, resp.Body)

	// Two requests at the engine: the refused one and the retry.
	bodies := waitBodies(t, f, 2)
	if len(bodies) != 2 {
		t.Fatalf("engine saw %d requests, want 2", len(bodies))
	}
	stale := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
	fresh := string(fwesignals.Pin{Instance: fweInstance, ID: 2, Epoch: 3}.JSON())
	if !strings.Contains(bodies[0], `"fwe_slot":`+stale) {
		t.Errorf("first request does not pin slot 0 epoch 4: %s", bodies[0])
	}
	if !strings.Contains(bodies[1], `"fwe_slot":`+fresh) {
		t.Errorf("retry does not pin slot 2 epoch 3: %s", bodies[1])
	}
	// The refused pin took nothing: slot 0 stays where it moved to, and
	// only the accepted retry advanced the slot it named.
	f.mu.Lock()
	epoch0, epoch2 := f.epochs[0], f.epochs[2]
	f.mu.Unlock()
	if epoch0 != 5 || epoch2 != 4 {
		t.Errorf("epochs after retry = slot 0: %d, slot 2: %d, want 5 and 4", epoch0, epoch2)
	}
	if n := sample(t, renderMetrics(t, r.reg), "llm_router_fwe_slot_conflicts_total", map[string]string{"backend": "b0", "code": "slot_epoch"}); n != 1 {
		t.Errorf("slot conflict metric = %g, want 1", n)
	}
}

// Once the conflicts say the poll's picture is stale, the next request goes
// to the backend unpinned: no fwe_slot, no credit.
func TestTwoConflictsSendUnpinned(t *testing.T) {
	f := newFakeFwe(t)
	const content = "Who wrote the Odyssey?"
	publishChain(t, f, false, content)
	r := newFweRig(t, f)
	// Both slots the router could pin are ahead of the frozen picture.
	f.freeze()
	f.advanceEpoch(0)
	f.advanceEpoch(2)

	resp := chat(context.Background(), t, r.url, vipKey, false, content)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	_, _ = io.Copy(io.Discard, resp.Body)

	bodies := waitBodies(t, f, 3)
	if len(bodies) != 3 {
		t.Fatalf("engine saw %d requests, want 3", len(bodies))
	}
	first := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
	second := string(fwesignals.Pin{Instance: fweInstance, ID: 2, Epoch: 3}.JSON())
	if !strings.Contains(bodies[0], `"fwe_slot":`+first) {
		t.Errorf("first request does not pin slot 0 epoch 4: %s", bodies[0])
	}
	if !strings.Contains(bodies[1], `"fwe_slot":`+second) {
		t.Errorf("second request does not pin slot 2 epoch 3: %s", bodies[1])
	}
	if strings.Contains(bodies[2], `"fwe_slot":`) {
		t.Errorf("third request still pinned: %s", bodies[2])
	}
	if n := sample(t, renderMetrics(t, r.reg), "llm_router_fwe_slot_conflicts_total", map[string]string{"backend": "b0", "code": "slot_epoch"}); n != 2 {
		t.Errorf("slot conflict metric = %g, want 2", n)
	}
}

// A request the proxy cannot splice dies before the engine sees it, and the
// pin it was granted is given back: the next requests can still have every
// slot.
func TestPinNotSpentWhenSpliceFails(t *testing.T) {
	f := newFakeFwe(t)
	const content = "Name the moons of Mars."
	publishChain(t, f, false, content)
	r := newFweRig(t, f)

	// A body that is not a JSON object passes the client-key check and is
	// granted a pin, but cannot carry one: the proxy refuses it locally.
	resp := postBody(t, r.url, vipKey, `[]`)
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
	if bodies := f.received(); len(bodies) != 0 {
		t.Fatalf("engine saw %d requests, want 0", len(bodies))
	}

	// The first valid request is credited against slot 0 as always.
	resp1 := chat(context.Background(), t, r.url, vipKey, false, content)
	_, _ = io.Copy(io.Discard, resp1.Body)
	_ = resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("valid request status = %d", resp1.StatusCode)
	}
	// A second request whose chain matches nothing pins the uncredited
	// choice, slot 2 at epoch 3 — unless the failed splice left it spent.
	resp2 := chat(context.Background(), t, r.url, vipKey, false, "Different question entirely")
	_, _ = io.Copy(io.Discard, resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("follow-up status = %d", resp2.StatusCode)
	}

	bodies := waitBodies(t, f, 2)
	credited := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
	uncredited := string(fwesignals.Pin{Instance: fweInstance, ID: 2, Epoch: 3}.JSON())
	if !strings.Contains(bodies[0], `"fwe_slot":`+credited) {
		t.Errorf("valid request does not pin slot 0 epoch 4: %s", bodies[0])
	}
	if !strings.Contains(bodies[1], `"fwe_slot":`+uncredited) {
		t.Errorf("follow-up does not pin slot 2 epoch 3: %s", bodies[1])
	}
}

// A client that sends fwe_slot itself is refused before anything reaches a
// backend.
func TestClientFweSlotRefused(t *testing.T) {
	f := newFakeFwe(t)
	r := newFweRig(t, f)

	body := `{"model":"m","fwe_slot":{"instance":"` + fweInstance + `","id":0,"epoch":4},"stream":false,"max_tokens":16,"messages":[]}`
	resp := postBody(t, r.url, vipKey, body)
	defer func() { _ = resp.Body.Close() }()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, body %s", resp.StatusCode, raw)
	}
	var got struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	if got.Error.Code != "fwe_slot_reserved" {
		t.Errorf("error code = %q, want fwe_slot_reserved", got.Error.Code)
	}
	if bodies := f.received(); len(bodies) != 0 {
		t.Errorf("engine saw %d requests, want 0", len(bodies))
	}
}

// A 409 that does not name a slot conflict is not the router's to retry: it
// is relayed to the client as the engine answered it.
func TestOrdinary409Relayed(t *testing.T) {
	f := newFakeFwe(t)
	const content = "How deep is the ocean?"
	publishChain(t, f, false, content)
	f.mu.Lock()
	f.refuse409 = true
	f.mu.Unlock()
	r := newFweRig(t, f)

	resp := chat(context.Background(), t, r.url, vipKey, false, content)
	defer func() { _ = resp.Body.Close() }()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("status = %d, body %s", resp.StatusCode, raw)
	}
	if want := `{"error":{"type":"bad_request","code":"nope"}}`; string(raw) != want {
		t.Errorf("body = %s, want %s", raw, want)
	}

	// An ordinary 409 was never admitted either: the pin comes back and the
	// next request takes slot 0 at epoch 4 again.
	f.mu.Lock()
	f.refuse409 = false
	f.mu.Unlock()
	resp2 := chat(context.Background(), t, r.url, vipKey, false, content)
	_, _ = io.Copy(io.Discard, resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("follow-up status = %d", resp2.StatusCode)
	}
	bodies := waitBodies(t, f, 2)
	pin := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
	if !strings.Contains(bodies[1], `"fwe_slot":`+pin) {
		t.Errorf("follow-up after ordinary 409 does not pin slot 0 epoch 4: %s", bodies[1])
	}
}

// A pinned request the engine served for fewer prompt tokens than the router
// credited is counted: the metric is the alarm that a slot did not pay out.
func TestOvercountMetric(t *testing.T) {
	f := newFakeFwe(t)
	const content = "Why is the sky blue?"
	publishChain(t, f, true, content)
	f.mu.Lock()
	f.cacheN = 10
	f.mu.Unlock()
	r := newFweRig(t, f)

	resp := chat(context.Background(), t, r.url, vipKey, true, content)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	_, _ = io.ReadAll(resp.Body)

	// The credit was 500; the engine reused 10. The final chunk carries the
	// engine's number once the stream is done.
	eventually(t, func() bool {
		return sample(t, renderMetrics(t, r.reg), "llm_router_fwe_credit_overcount_total", map[string]string{"backend": "b0"}) == 1
	})
	if !strings.Contains(r.logs.String(), "credited cache reuse did not pay out") {
		t.Error("overcount not logged")
	}
}

// An endpoint the contract defines no fwe_slot for rides with no pin and
// leaves none spent: the engine places it from its rates alone, answers it
// however it does, and the next chat can still have every slot.
func TestNotPinnablePathSendsNoPin(t *testing.T) {
	f := newFakeFwe(t)
	const content = "Name the moons of Mars."
	publishChain(t, f, false, content)
	r := newFweRig(t, f)

	resp := postPath(t, r.url, vipKey, "/v1/embeddings", chatBody(false, content))
	raw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d, body %s, want 404", resp.StatusCode, raw)
	}
	eventually(t, func() bool { return len(f.receivedOthers()) == 1 })
	if body := f.receivedOthers()[0]; strings.Contains(body, `"fwe_slot"`) {
		t.Errorf("embeddings request carried a pin: %s", body)
	}

	// Nothing was spent: the next chat is still credited against slot 0.
	resp2 := chat(context.Background(), t, r.url, vipKey, false, content)
	defer func() { _ = resp2.Body.Close() }()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("follow-up status = %d", resp2.StatusCode)
	}
	bodies := waitBodies(t, f, 1)
	pin := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
	if !strings.Contains(bodies[0], `"fwe_slot":`+pin) {
		t.Errorf("follow-up does not pin slot 0 epoch 4: %s", bodies[0])
	}
}

// A pinned request the engine refuses before it would run it — a 401, a 404,
// a 503 — gives the pin back: the answer is relayed as it is, and the same
// slot at the same epoch is granted again on the next request.
func TestStatusRefusalGivesPinBack(t *testing.T) {
	for _, status := range []int{http.StatusUnauthorized, http.StatusNotFound, http.StatusServiceUnavailable} {
		t.Run(fmt.Sprintf("%d", status), func(t *testing.T) {
			f := newFakeFwe(t)
			const content = "How deep is the ocean?"
			publishChain(t, f, false, content)
			r := newFweRig(t, f)
			f.mu.Lock()
			f.failStatus = status
			f.mu.Unlock()

			resp := chat(context.Background(), t, r.url, vipKey, false, content)
			raw, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != status {
				t.Fatalf("status = %d, body %s, want %d", resp.StatusCode, raw, status)
			}
			bodies := waitBodies(t, f, 1)
			pin := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
			if !strings.Contains(bodies[0], `"fwe_slot":`+pin) {
				t.Errorf("refused request does not pin slot 0 epoch 4: %s", bodies[0])
			}

			f.mu.Lock()
			f.failStatus = 0
			f.mu.Unlock()
			resp2 := chat(context.Background(), t, r.url, vipKey, false, content)
			_, _ = io.Copy(io.Discard, resp2.Body)
			_ = resp2.Body.Close()
			if resp2.StatusCode != http.StatusOK {
				t.Fatalf("follow-up status = %d", resp2.StatusCode)
			}
			bodies = waitBodies(t, f, 2)
			if !strings.Contains(bodies[1], `"fwe_slot":`+pin) {
				t.Errorf("follow-up does not pin slot 0 epoch 4 again: %s", bodies[1])
			}
		})
	}
}

// A slot conflict whose code the router does not know is still a slot
// conflict: it counts under the other code, and under no other.
func TestUnknownConflictCodeCounted(t *testing.T) {
	f := newFakeFwe(t)
	const content = "Who wrote the Odyssey?"
	publishChain(t, f, false, content)
	r := newFweRig(t, f)
	// Slot 0 moves before the poll reports it, and the engine names the
	// conflict with a code no version of the contract defines.
	f.freeze()
	f.advanceEpoch(0)
	f.mu.Lock()
	f.conflictCode = "surprise"
	f.mu.Unlock()

	resp := chat(context.Background(), t, r.url, vipKey, false, content)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	_, _ = io.Copy(io.Discard, resp.Body)

	bodies := waitBodies(t, f, 2)
	stale := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
	if !strings.Contains(bodies[0], `"fwe_slot":`+stale) {
		t.Errorf("first request does not pin slot 0 epoch 4: %s", bodies[0])
	}
	text := renderMetrics(t, r.reg)
	if n := sample(t, text, "llm_router_fwe_slot_conflicts_total", map[string]string{"backend": "b0", "code": "other"}); n != 1 {
		t.Errorf("conflict metric under other = %g, want 1", n)
	}
	if strings.Contains(text, `code="slot_epoch"`) {
		t.Error("the unknown code was also counted under slot_epoch")
	}
}

// A pinned stream that reports exactly the cache reuse the router credited
// is no overcount: the metric stays unrendered.
func TestNoOvercountWhenCacheExact(t *testing.T) {
	f := newFakeFwe(t)
	const content = "Why is the sky blue?"
	publishChain(t, f, true, content)
	f.mu.Lock()
	f.cacheN = 500
	f.mu.Unlock()
	r := newFweRig(t, f)

	resp := chat(context.Background(), t, r.url, vipKey, true, content)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	_, _ = io.ReadAll(resp.Body)

	if text := renderMetrics(t, r.reg); strings.Contains(text, "llm_router_fwe_credit_overcount_total{") {
		t.Error("exact cache reuse counted as an overcount")
	}
}

// POST /v1/completions is the other endpoint §Slot pinning defines fwe_slot
// on: a chainless text completion is pinned to the uncredited fallback slot.
func TestTextCompletionsIsPinned(t *testing.T) {
	f := newFakeFwe(t)
	r := newFweRig(t, f)

	rawBody := []byte(`{"model":"m","prompt":"Once upon a time","stream":false,"max_tokens":16}`)
	resp := postPath(t, r.url, vipKey, "/v1/completions", rawBody)
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	bodies := waitBodies(t, f, 1)
	pin := string(fwesignals.Pin{Instance: fweInstance, ID: 2, Epoch: 3}.JSON())
	want := `{"fwe_slot":` + pin + `,` + string(rawBody)[1:]
	if bodies[0] != want {
		t.Fatalf("body =\n%s\nwant\n%s", bodies[0], want)
	}
}

// A 200 or a 500 may follow an engine admission, so neither unspends its pin:
// while the poll picture has not moved on, the next request skips that pair.
func TestStatusesAfterPossibleAdmissionKeepPinSpent(t *testing.T) {
	for _, status := range []int{http.StatusOK, http.StatusInternalServerError} {
		t.Run(fmt.Sprintf("%d", status), func(t *testing.T) {
			f := newFakeFwe(t)
			const content = "Name the planets."
			publishChain(t, f, false, content)
			r := newFweRig(t, f)
			f.freeze()
			if status != http.StatusOK {
				f.mu.Lock()
				f.failStatus = status
				f.mu.Unlock()
			}

			resp := chat(context.Background(), t, r.url, vipKey, false, content)
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != status {
				t.Fatalf("first status = %d, want %d", resp.StatusCode, status)
			}

			f.mu.Lock()
			f.failStatus = 0
			f.mu.Unlock()
			resp2 := chat(context.Background(), t, r.url, vipKey, false, content)
			_, _ = io.Copy(io.Discard, resp2.Body)
			_ = resp2.Body.Close()
			if resp2.StatusCode != http.StatusOK {
				t.Fatalf("second status = %d, want 200", resp2.StatusCode)
			}

			bodies := waitBodies(t, f, 2)
			first := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
			second := string(fwesignals.Pin{Instance: fweInstance, ID: 2, Epoch: 3}.JSON())
			if !strings.Contains(bodies[0], `"fwe_slot":`+first) {
				t.Errorf("first request does not pin slot 0 epoch 4: %s", bodies[0])
			}
			if !strings.Contains(bodies[1], `"fwe_slot":`+second) {
				t.Errorf("second request did not skip spent slot 0 epoch 4: %s", bodies[1])
			}
		})
	}
}

// On a heterogeneous [1048576, 204800, 204800, 204800, 204800] fwe backend:
//   - a cold small request pins slot 1 (204800), keeping slot 0 (1048576) open;
//   - a prompt whose byte estimate fits 204800 but whose real tokenized length
//     exceeds 204800 receives 409 slot_ctx (error.slot.n_ctx = 204800) without
//     advancing slot 1's epoch, skips every remaining 204800 slot (2, 3, 4) in
//     one retry to pin slot 0 (1048576), records code="slot_ctx", and returns
//     slot 1's un-admitted pin so the next small request still uses slot 1.
func TestHeterogeneousSlotCtxRetrySkipsSmallTierAndReturnsPin(t *testing.T) {
	slotCtxs := [5]int{1048576, 204800, 204800, 204800, 204800}
	var mu sync.Mutex
	epochs := map[int64]int{0: 4, 1: 4, 2: 4, 3: 4, 4: 4}
	var seen []string
	var frozen atomic.Value

	buildSignals := func() []byte {
		mu.Lock()
		defer mu.Unlock()
		parts := make([]string, 0, len(slotCtxs))
		for i, c := range slotCtxs {
			parts = append(parts, fmt.Sprintf(`{"id":%d,"state":"idle","n_ctx":%d,"cached_tokens":0,"epoch":%d,"reuse":"full_resident_prefix","prefix":null}`,
				i, c, epochs[int64(i)]))
		}
		return []byte(fmt.Sprintf(`{"schema_version":5,"instance":%q,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[%s]}`,
			fweInstance, strings.Join(parts, ",")))
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("GET /slots", func(w http.ResponseWriter, _ *http.Request) {
		var out []map[string]any
		for i, c := range slotCtxs {
			out = append(out, map[string]any{"id": i, "n_ctx": c, "is_processing": false})
		}
		_ = json.NewEncoder(w).Encode(out)
	})
	mux.HandleFunc("GET /fwe/v1/signals", func(w http.ResponseWriter, _ *http.Request) {
		if b, ok := frozen.Load().([]byte); ok {
			_, _ = w.Write(b)
			return
		}
		_, _ = w.Write(buildSignals())
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var req struct {
			FweSlot  *fwesignals.Pin `json:"fwe_slot"`
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.Unmarshal(raw, &req)
		dense := len(req.Messages) > 0 && strings.HasPrefix(req.Messages[0].Content, "DENSE:")

		mu.Lock()
		seen = append(seen, string(raw))
		if req.FweSlot != nil {
			id := req.FweSlot.ID
			if epochs[id] != int(req.FweSlot.Epoch) {
				ep := epochs[id]
				mu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusConflict)
				_, _ = fmt.Fprintf(w, `{"error":{"type":"slot_conflict","code":"slot_epoch","slot":{"id":%d,"epoch":%d,"busy":false}}}`, id, ep)
				return
			}
			if dense && slotCtxs[id] <= 204800 {
				// Refused at admission without advancing the slot's epoch.
				ep := epochs[id]
				c := slotCtxs[id]
				mu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusConflict)
				_, _ = fmt.Fprintf(w, `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"id":%d,"epoch":%d,"busy":false,"n_ctx":%d}}}`, id, ep, c)
				return
			}
			epochs[id]++
		}
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true}`)
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	var cfgYAML strings.Builder
	fmt.Fprintf(&cfgYAML, "poll_api_key_env: POLL\nqueue: {max_size: 8, timeout: 3s}\naffinity: {enabled: false}\n"+
		"placement:\n  scorers: {prefix_cache: 10, queue: 1}\nclients:\n  - {name: vip, key_sha256: %s}\nbackends:\n"+
		"  - name: b0\n    url: %s\n    signals: fwe\n    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}\n"+
		"    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 5, fallback_slot_ctx: 1048576}\n",
		config.HashKey(vipKey), srv.URL)
	cfg, err := config.Parse([]byte(cfgYAML.String()), func(k string) string {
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
	proxySrv := httptest.NewServer(proxy.New(cfg, bal, clients, log, reg))
	t.Cleanup(proxySrv.Close)
	eventually(t, func() bool {
		be := bal.Status().Backends[0]
		return be.CapacityMode == "slots" && be.SignalsAgeMS != nil
	})

	// Freeze signals so no background poll retires spent pins during the assertions.
	frozen.Store(buildSignals())

	// 1. Underestimated dense request: Attempt 1 pins slot 1 (204800, epoch 4) -> 409 slot_ctx (n_ctx: 204800);
	// Attempt 2 skips slots 2, 3, and 4 (all 204800) and pins slot 0 (1048576, epoch 4) -> 200 OK.
	resp := chat(context.Background(), t, proxySrv.URL, vipKey, false, "DENSE: underestimated BPE payload")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("dense status = %d, want 200", resp.StatusCode)
	}

	mu.Lock()
	gotBodies := append([]string(nil), seen...)
	ep0, ep1 := epochs[0], epochs[1]
	mu.Unlock()
	if len(gotBodies) != 2 {
		t.Fatalf("engine saw %d requests for dense retry, want 2 (1 slot_ctx + 1 direct 1M pin)", len(gotBodies))
	}
	pinSlot1 := string(fwesignals.Pin{Instance: fweInstance, ID: 1, Epoch: 4}.JSON())
	pinSlot0 := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
	if !strings.Contains(gotBodies[0], `"fwe_slot":`+pinSlot1) {
		t.Fatalf("attempt 1 body = %s, want pin on slot 1 (204800)", gotBodies[0])
	}
	if !strings.Contains(gotBodies[1], `"fwe_slot":`+pinSlot0) {
		t.Fatalf("attempt 2 body = %s, want pin on slot 0 (1048576)", gotBodies[1])
	}
	if ep0 != 5 || ep1 != 4 {
		t.Fatalf("epochs after dense retry: slot0=%d slot1=%d, want 5 and 4", ep0, ep1)
	}
	if n := sample(t, renderMetrics(t, reg), "llm_router_fwe_slot_conflicts_total", map[string]string{"backend": "b0", "code": "slot_ctx"}); n != 1 {
		t.Fatalf("slot_ctx conflict metric = %g, want 1", n)
	}

	// 2. With signals STILL frozen, a short request still pins slot 1 (204800, epoch 4),
	// proving the un-admitted 409 slot_ctx returned slot 1's pin to the pool.
	resp2 := chat(context.Background(), t, proxySrv.URL, vipKey, false, "short follow-up")
	_, _ = io.Copy(io.Discard, resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("short status = %d, want 200", resp2.StatusCode)
	}
	mu.Lock()
	thirdBody := seen[2]
	mu.Unlock()
	if !strings.Contains(thirdBody, `"fwe_slot":`+pinSlot1) {
		t.Fatalf("short request after slot_ctx unspend = %s, want slot 1 epoch 4 reused", thirdBody)
	}
}

// A misbehaving upstream that repeatedly answers 409 slot_ctx with the same
// n_ctx (smaller than the n_ctx its signals body advertised) cannot trap the
// proxy in an unspend loop: the second identical n_ctx does not raise
// ask.MinSlotCtx, keeps the pin spent, and after two conflicts sends Attempt 3
// unpinned.
func TestRepeatedSameSlotCtxConflictFallsBackUnpinned(t *testing.T) {
	f := newFakeFwe(t)
	r := newFweRig(t, f)
	f.freeze()
	f.mu.Lock()
	f.conflictCode = "slot_ctx"
	f.conflictSlotNCtx = 32768
	f.mu.Unlock()
	// Advance all epochs on the fake engine so every pinned attempt hits conflictBody()
	// (returning code="slot_ctx" with unchanging n_ctx=32768 while signals advertise 100000).
	f.advanceEpoch(0)
	f.advanceEpoch(1)
	f.advanceEpoch(2)
	f.advanceEpoch(3)

	resp := chat(context.Background(), t, r.url, vipKey, false, "probe unchanging slot_ctx")
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	bodies := waitBodies(t, f, 3)
	if len(bodies) != 3 {
		t.Fatalf("engine saw %d requests, want 3", len(bodies))
	}
	if strings.Contains(bodies[2], `"fwe_slot":`) {
		t.Fatalf("third request still carried fwe_slot: %s", bodies[2])
	}
	if n := sample(t, renderMetrics(t, r.reg), "llm_router_fwe_slot_conflicts_total", map[string]string{"backend": "b0", "code": "slot_ctx"}); n != 2 {
		t.Fatalf("slot_ctx conflict metric = %g, want 2", n)
	}

	// Attempt 2 did NOT unspend slot 2 (because 32768+1 <= minSlotCtx=32769), so a
	// subsequent request while signals remain frozen must skip spent slot 2 and pin slot 3.
	f.mu.Lock()
	f.epochs[3] = 3
	f.mu.Unlock()
	respNext := chat(context.Background(), t, r.url, vipKey, false, "next request checks slot 2 stayed spent")
	_, _ = io.Copy(io.Discard, respNext.Body)
	_ = respNext.Body.Close()
	if respNext.StatusCode != http.StatusOK {
		t.Fatalf("follow-up status = %d, want 200", respNext.StatusCode)
	}
	allBodies := waitBodies(t, f, 4)
	pinSlot3 := string(fwesignals.Pin{Instance: fweInstance, ID: 3, Epoch: 3}.JSON())
	if !strings.Contains(allBodies[3], `"fwe_slot":`+pinSlot3) {
		t.Fatalf("follow-up body = %s, want pin on slot 3 (slot 2 must stay spent after non-advancing slot_ctx)", allBodies[3])
	}
}

// Covers the three conflict-code and floor-monotonicity edge invariants:
//  1. A non-slot_ctx conflict (slot_epoch) carrying slot.n_ctx neither unspends
//     the dead pin nor raises ask.MinSlotCtx (retry pins the next small slot).
//  2. A slot_ctx conflict without slot.n_ctx keeps the refused pin spent so
//     retry pins a different slot instead of re-sending the same pin.
//  3. ask.MinSlotCtx is monotonically non-decreasing across retries: a later
//     smaller slot_ctx n_ctx on another backend never lowers the learned floor.
func TestSlotConflictEdgesNonCtxCodeMissingNCtxAndMonotonicFloor(t *testing.T) {
	t.Run("non-slot_ctx ignores n_ctx and keeps pin spent", func(t *testing.T) {
		slotCtxs := [3]int{1048576, 204800, 204800}
		var mu sync.Mutex
		epochs := map[int64]int{0: 4, 1: 5, 2: 4} // slot 1 already moved past frozen epoch 4
		var seen []string

		mux := http.NewServeMux()
		mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = io.WriteString(w, `{"status":"ok"}`)
		})
		mux.HandleFunc("GET /slots", func(w http.ResponseWriter, _ *http.Request) {
			var out []map[string]any
			for i, c := range slotCtxs {
				out = append(out, map[string]any{"id": i, "n_ctx": c, "is_processing": false})
			}
			_ = json.NewEncoder(w).Encode(out)
		})
		mux.HandleFunc("GET /fwe/v1/signals", func(w http.ResponseWriter, _ *http.Request) {
			// Frozen view still shows slot 1 at epoch 4.
			_, _ = fmt.Fprintf(w, `{"schema_version":5,"instance":%q,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[`+
				`{"id":0,"state":"idle","n_ctx":1048576,"cached_tokens":0,"epoch":4,"reuse":"full_resident_prefix","prefix":null},`+
				`{"id":1,"state":"idle","n_ctx":204800,"cached_tokens":0,"epoch":4,"reuse":"full_resident_prefix","prefix":null},`+
				`{"id":2,"state":"idle","n_ctx":204800,"cached_tokens":0,"epoch":4,"reuse":"full_resident_prefix","prefix":null}]}`, fweInstance)
		})
		mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			var req struct {
				FweSlot *fwesignals.Pin `json:"fwe_slot"`
			}
			_ = json.Unmarshal(raw, &req)
			mu.Lock()
			seen = append(seen, string(raw))
			if req.FweSlot != nil {
				id := req.FweSlot.ID
				if epochs[id] != int(req.FweSlot.Epoch) {
					ep := epochs[id]
					c := slotCtxs[id]
					mu.Unlock()
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusConflict)
					// Include n_ctx on a slot_epoch body: proxy must ignore n_ctx when code != "slot_ctx".
					_, _ = fmt.Fprintf(w, `{"error":{"type":"slot_conflict","code":"slot_epoch","slot":{"id":%d,"epoch":%d,"busy":false,"n_ctx":%d}}}`, id, ep, c)
					return
				}
				epochs[id]++
			}
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		})
		srv := httptest.NewServer(mux)
		t.Cleanup(srv.Close)

		var cfgYAML strings.Builder
		fmt.Fprintf(&cfgYAML, "queue: {max_size: 4, timeout: 2s}\naffinity: {enabled: false}\n"+
			"placement:\n  scorers: {prefix_cache: 10, queue: 1}\nclients:\n  - {name: vip, key_sha256: %s}\nbackends:\n"+
			"  - name: b0\n    url: %s\n    signals: fwe\n    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}\n"+
			"    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 3, fallback_slot_ctx: 1048576}\n",
			config.HashKey(vipKey), srv.URL)
		cfg, err := config.Parse([]byte(cfgYAML.String()), func(string) string { return "" }, os.ReadFile)
		if err != nil {
			t.Fatal(err)
		}
		clients, _ := cfg.ClientKeys(os.Getenv, os.ReadFile)
		log := slog.New(slog.NewJSONHandler(io.Discard, nil))
		reg := metrics.New()
		bal := balancer.New(cfg, log, reg)
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan struct{})
		go func() { bal.Run(ctx); close(done) }()
		t.Cleanup(func() { cancel(); <-done })
		proxySrv := httptest.NewServer(proxy.New(cfg, bal, clients, log, reg))
		t.Cleanup(proxySrv.Close)
		eventually(t, func() bool {
			be := bal.Status().Backends[0]
			return be.CapacityMode == "slots" && be.SignalsAgeMS != nil
		})

		resp := chat(context.Background(), t, proxySrv.URL, vipKey, false, "short prompt")
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		mu.Lock()
		bodies := append([]string(nil), seen...)
		mu.Unlock()
		if len(bodies) != 2 {
			t.Fatalf("engine saw %d requests, want 2", len(bodies))
		}
		pinSlot1 := string(fwesignals.Pin{Instance: fweInstance, ID: 1, Epoch: 4}.JSON())
		pinSlot2 := string(fwesignals.Pin{Instance: fweInstance, ID: 2, Epoch: 4}.JSON())
		if !strings.Contains(bodies[0], `"fwe_slot":`+pinSlot1) {
			t.Fatalf("attempt 1 = %s, want slot 1", bodies[0])
		}
		// Must retry on slot 2 (204800), NOT escalate to slot 0 (1048576) or re-pin slot 1!
		if !strings.Contains(bodies[1], `"fwe_slot":`+pinSlot2) {
			t.Fatalf("attempt 2 = %s, want slot 2 (204800) when slot_epoch carried n_ctx", bodies[1])
		}
	})

	t.Run("slot_ctx without n_ctx keeps pin spent", func(t *testing.T) {
		f := newFakeFwe(t)
		r := newFweRig(t, f)
		f.freeze()
		f.mu.Lock()
		f.conflictCode = "slot_ctx"
		f.conflictSlotNCtx = 0 // slot object carries id/epoch/busy without n_ctx
		f.mu.Unlock()
		// Only slot 2 moved on; slot 3 at epoch 3 is still valid.
		f.advanceEpoch(2)

		resp := chat(context.Background(), t, r.url, vipKey, false, "no n_ctx in slot_ctx")
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		bodies := waitBodies(t, f, 2)
		if len(bodies) != 2 {
			t.Fatalf("engine saw %d requests, want 2", len(bodies))
		}
		pinSlot2 := string(fwesignals.Pin{Instance: fweInstance, ID: 2, Epoch: 3}.JSON())
		pinSlot3 := string(fwesignals.Pin{Instance: fweInstance, ID: 3, Epoch: 3}.JSON())
		if !strings.Contains(bodies[0], `"fwe_slot":`+pinSlot2) {
			t.Fatalf("attempt 1 = %s, want slot 2", bodies[0])
		}
		// Without n_ctx, slot 2 must stay spent so attempt 2 moves to slot 3 in 1 retry.
		if !strings.Contains(bodies[1], `"fwe_slot":`+pinSlot3) {
			t.Fatalf("attempt 2 = %s, want slot 3 (slot 2 must stay spent when slot_ctx omits n_ctx)", bodies[1])
		}
	})

	t.Run("MinSlotCtx floor never decreases across smaller slot_ctx conflict", func(t *testing.T) {
		// Backend A holds a matching prefix on its idle 204800 slot 1 (while its 1048576 slot 0 is busy),
		// so Attempt 1 routes to Backend A, receives 409 slot_ctx (n_ctx: 204800), and sets ask.MinSlotCtx=204801.
		// Attempt 2 spills to Backend B ([1048576, 131072, 65536]) and pins slot 0 (1048576), which answers with a
		// synthetic smaller 409 slot_ctx (n_ctx: 65536) to exercise max(ask.MinSlotCtx, n_ctx+1). Because
		// ask.MinSlotCtx stays 204801 (rather than dropping to 65537), Attempt 3 on Backend B skips its idle
		// 131072 slot 1 and goes unpinned immediately -> 200 OK.
		const prompt = "monotonic floor check"
		hashes, err := json.Marshal(fwesignals.Chain(chatBody(false, prompt), ""))
		if err != nil {
			t.Fatal(err)
		}
		var muA, muB sync.Mutex
		var seenA, seenB []string

		muxA := http.NewServeMux()
		muxA.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = io.WriteString(w, `{"status":"ok"}`)
		})
		muxA.HandleFunc("GET /slots", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = io.WriteString(w, `[{"id":0,"n_ctx":1048576,"is_processing":true},{"id":1,"n_ctx":204800,"is_processing":false}]`)
		})
		muxA.HandleFunc("GET /fwe/v1/signals", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = fmt.Fprintf(w, `{"schema_version":5,"instance":%q,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[`+
				`{"id":0,"state":"decode","n_ctx":1048576,"cached_tokens":0,"epoch":4,"reuse":"full_resident_prefix","prefix":null},`+
				`{"id":1,"state":"idle","n_ctx":204800,"cached_tokens":500,"epoch":4,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[500]}}]}`, fweInstance, hashes)
		})
		muxA.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			muA.Lock()
			seenA = append(seenA, string(raw))
			muA.Unlock()
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusConflict)
			_, _ = io.WriteString(w, `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"id":1,"epoch":4,"busy":false,"n_ctx":204800}}}`)
		})
		srvA := httptest.NewServer(muxA)
		t.Cleanup(srvA.Close)

		muxB := http.NewServeMux()
		muxB.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = io.WriteString(w, `{"status":"ok"}`)
		})
		muxB.HandleFunc("GET /slots", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = io.WriteString(w, `[{"id":0,"n_ctx":1048576,"is_processing":false},{"id":1,"n_ctx":131072,"is_processing":false},{"id":2,"n_ctx":65536,"is_processing":false}]`)
		})
		muxB.HandleFunc("GET /fwe/v1/signals", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = fmt.Fprintf(w, `{"schema_version":5,"instance":%q,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":500,"decode_tok_s":[30]},"slots":[`+
				`{"id":0,"state":"idle","n_ctx":1048576,"cached_tokens":0,"epoch":4,"reuse":"full_resident_prefix","prefix":null},`+
				`{"id":1,"state":"idle","n_ctx":131072,"cached_tokens":0,"epoch":4,"reuse":"full_resident_prefix","prefix":null},`+
				`{"id":2,"state":"idle","n_ctx":65536,"cached_tokens":0,"epoch":4,"reuse":"full_resident_prefix","prefix":null}]}`, fweInstance)
		})
		muxB.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			var req struct {
				FweSlot *fwesignals.Pin `json:"fwe_slot"`
			}
			_ = json.Unmarshal(raw, &req)
			muB.Lock()
			seenB = append(seenB, string(raw))
			muB.Unlock()
			if req.FweSlot != nil {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusConflict)
				_, _ = io.WriteString(w, `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"id":0,"epoch":4,"busy":false,"n_ctx":65536}}}`)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		})
		srvB := httptest.NewServer(muxB)
		t.Cleanup(srvB.Close)

		var cfgYAML strings.Builder
		fmt.Fprintf(&cfgYAML, "queue: {max_size: 4, timeout: 2s}\naffinity: {enabled: false}\n"+
			"placement:\n  scorers: {prefix_cache: 10, queue: 1}\nclients:\n  - {name: user, key_sha256: %s}\nbackends:\n"+
			"  - name: b0\n    url: %s\n    signals: fwe\n    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}\n"+
			"    capacity: {poll_interval: 500ms, poll_timeout: 200ms, fallback_slots: 2, fallback_slot_ctx: 1048576}\n"+
			"  - name: b1\n    url: %s\n    signals: fwe\n    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}\n"+
			"    capacity: {poll_interval: 500ms, poll_timeout: 200ms, fallback_slots: 3, fallback_slot_ctx: 1048576}\n",
			config.HashKey(userKey), srvA.URL, srvB.URL)
		cfg, err := config.Parse([]byte(cfgYAML.String()), func(string) string { return "" }, os.ReadFile)
		if err != nil {
			t.Fatal(err)
		}
		clients, _ := cfg.ClientKeys(os.Getenv, os.ReadFile)
		log := slog.New(slog.NewJSONHandler(io.Discard, nil))
		reg := metrics.New()
		bal := balancer.New(cfg, log, reg)
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan struct{})
		go func() { bal.Run(ctx); close(done) }()
		t.Cleanup(func() { cancel(); <-done })
		proxySrv := httptest.NewServer(proxy.New(cfg, bal, clients, log, reg))
		t.Cleanup(proxySrv.Close)
		eventually(t, func() bool {
			st := bal.Status().Backends
			return st[0].CapacityMode == "slots" && st[0].SignalsAgeMS != nil &&
				st[1].CapacityMode == "slots" && st[1].SignalsAgeMS != nil
		})

		resp := chat(context.Background(), t, proxySrv.URL, userKey, false, prompt)
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		muA.Lock()
		gotA := append([]string(nil), seenA...)
		muA.Unlock()
		muB.Lock()
		gotB := append([]string(nil), seenB...)
		muB.Unlock()
		if len(gotA) != 1 {
			t.Fatalf("backend A saw %d requests, want 1", len(gotA))
		}
		if len(gotB) != 2 {
			t.Fatalf("backend B saw %d requests, want 2 (slot 0 pin then unpinned)", len(gotB))
		}
		pinB0 := string(fwesignals.Pin{Instance: fweInstance, ID: 0, Epoch: 4}.JSON())
		if !strings.Contains(gotB[0], `"fwe_slot":`+pinB0) {
			t.Fatalf("backend B attempt 1 = %s, want pin on slot 0 (1048576)", gotB[0])
		}
		// Because ask.MinSlotCtx stayed 204801 (and did NOT drop to 65537), Backend B's 131072 slot 1 is skipped
		// and Backend B's second request goes unpinned immediately after 1 conflict on B!
		if strings.Contains(gotB[1], `"fwe_slot":`) {
			t.Fatalf("backend B attempt 2 = %s, want unpinned (floor must stay 204801, not drop to 65537 and pin 131072)", gotB[1])
		}
	})
}
