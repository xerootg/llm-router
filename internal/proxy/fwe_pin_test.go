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

	mu        sync.Mutex
	epochs    map[int64]int
	bodies    []string
	prefix    []string
	cacheN    int
	refuse409 bool

	frozen atomic.Value
}

func newFakeFwe(t *testing.T) *fakeFwe {
	f := &fakeFwe{epochs: map[int64]int{0: 4, 1: 4, 2: 3, 3: 3}, cacheN: -1}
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
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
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
		if body.FweSlot != nil {
			if f.refuse409 {
				f.mu.Unlock()
				f.writeStatus(w, http.StatusConflict, `{"error":{"type":"bad_request","code":"nope"}}`)
				return
			}
			if got, ok := f.epochs[body.FweSlot.ID]; !ok || got != int(body.FweSlot.Epoch) {
				f.mu.Unlock()
				f.writeStatus(w, http.StatusConflict, `{"error":{"type":"slot_conflict","code":"slot_epoch"}}`)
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
