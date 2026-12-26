// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

// fweSignalsBody builds the signals body of a backend whose slot holds the
// chain of chatBody (as if the slot's last request was this one), with
// cachedTokens reported as resident.
func fweSignalsBody(t *testing.T, chatBody []byte, cachedTokens int) []byte {
	t.Helper()
	hashes := fwesignals.Chain(chatBody, "")
	prefix := "null"
	if hashes != nil {
		h, _ := json.Marshal(hashes)
		prefix = fmt.Sprintf(`{"hashes":%s,"tokens":[%d]}`, h, cachedTokens)
	}
	return []byte(fmt.Sprintf(`{"schema_version":3,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[{"id":0,"state":"idle","n_ctx":100000,"cached_tokens":%d,"reuse":"full_resident_prefix","prefix":%s}]}`, cachedTokens, prefix))
}

const fweScorerYAML = `
queue: {max_size: 3, timeout: 200ms}
placement:
  scorers: {prefix_cache: 10, queue: 1, latency: 1}
backends:
  - name: plain
    url: http://backend-a.example:8080
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
  - name: fweone
    url: http://backend-b.example:8080
    signals: fwe
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
`

// A request whose chain matches an fwe backend's reported prefix is placed
// there even though it is the second preference; the same request without a
// chain (and so without credit) goes to the first preference.
func TestFweSignalsRouteByCredit(t *testing.T) {
	b, _ := newTestBalancer(t, fweScorerYAML)
	chat := []byte(`{"messages":[{"role":"user","content":"hi"}]}`)
	chain := fwesignals.Chain(chat, "")
	if len(chain) != 1 {
		t.Fatalf("chain = %v", chain)
	}
	b.fwe.store("fweone", fweSignalsBody(t, chat, 140))

	l := acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chain})
	if l.Backend != "fweone" {
		t.Errorf("request with a matching chain went to %s, want fweone", l.Backend)
	}
	l.Release(false)

	l = acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300})
	if l.Backend != "plain" {
		t.Errorf("request without a chain went to %s, want plain (no fwe credit to place on)", l.Backend)
	}
	l.Release(false)

	// A chain the slot does not hold earns nothing either.
	other := fwesignals.Chain([]byte(`{"messages":[{"role":"user","content":"different"}]}`), "")
	l = acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: other})
	if l.Backend != "plain" {
		t.Errorf("request with an unmatched chain went to %s, want plain", l.Backend)
	}
	l.Release(false)
}

// The rates of the signals body reach the scorer signals, bucketed by the
// view's busy slots; a backend without a fresh body reads as unknown.
func TestFweSignalsRates(t *testing.T) {
	b, _ := newTestBalancer(t, fweScorerYAML)
	if got := b.signals.Signals(b.views(b.now()), Request{}); got["fweone"].PrefillTokS != 0 {
		t.Errorf("prefill rate without a stored body = %v, want unknown (0)", got["fweone"].PrefillTokS)
	}
	chat := []byte(`{"messages":[{"role":"user","content":"hi"}]}`)
	b.fwe.store("fweone", fweSignalsBody(t, chat, 0))
	b.fwe.store("plain", []byte(`{"schema_version":3}`))
	got := b.signals.Signals(b.views(b.now()), Request{})
	if got["fweone"].PrefillTokS != 900 || got["fweone"].DecodeTokS != 30 {
		t.Errorf("rates = %v/%v, want 900/30 for an idle view", got["fweone"].PrefillTokS, got["fweone"].DecodeTokS)
	}
	if got["plain"].PrefillTokS != 0 {
		// The plain backend delegates to the llama estimator; a signals body
		// stored under its name must not leak into it.
		t.Errorf("non-fwe backend read a signals rate: %v", got["plain"].PrefillTokS)
	}
	// One busy slot reads the decode rate of bucket 1, split over its streams.
	b.fwe.store("fweone", []byte(`{"schema_version":3,"rates":{"prefill_tok_s":900,"decode_tok_s":[30,19]},"slots":[]}`))
	views := b.views(b.now())
	for i := range views {
		if views[i].Name == "fweone" {
			views[i].BusySlots = 1
		}
	}
	if got := b.signals.Signals(views, Request{}); got["fweone"].DecodeTokS != 9.5 {
		t.Errorf("decode rate at one busy slot = %v, want 9.5 (19 over two streams)", got["fweone"].DecodeTokS)
	}
}

// Finished requests teach the estimator nothing about fwe backends: the
// engine publishes its own rates.
func TestFweSignalsRecordSkipsFwe(t *testing.T) {
	b, _ := newTestBalancer(t, fweScorerYAML)
	b.signals.Record("fweone", Sample{PrefillTokS: 50, DecodeTokS: 5})
	b.signals.Record("plain", Sample{PrefillTokS: 50, DecodeTokS: 5})
	got := b.signals.Signals(b.views(b.now()), Request{})
	if got["fweone"].PrefillTokS != 0 {
		t.Errorf("fwe backend learned a router-observed rate: %v", got["fweone"].PrefillTokS)
	}
	if got["plain"].PrefillTokS == 0 {
		t.Errorf("plain backend must keep learning from router observations")
	}
}

// The signals loop stores a good body, drops it when the endpoint fails, and
// counts the failures.
func TestFweSignalsLoopStoresAndDrops(t *testing.T) {
	chat := []byte(`{"messages":[{"role":"user","content":"hi"}]}`)
	var fail atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if fail.Load() {
			http.Error(w, `{"error":"down"}`, http.StatusInternalServerError)
			return
		}
		_, _ = w.Write(fweSignalsBody(t, chat, 140))
	}))
	t.Cleanup(srv.Close)

	yaml := fmt.Sprintf(`
queue: {max_size: 3, timeout: 200ms}
placement:
  scorers: {prefix_cache: 10, queue: 1, latency: 1}
backends:
  - name: fweone
    url: %s
    signals: fwe
    capacity: {poll_interval: 5ms, poll_timeout: 1s, fallback_slots: 3, fallback_slot_ctx: 1000000}
`, srv.URL)
	b, _, reg := newTestBalancerRegistry(t, yaml)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { b.signalsLoop(ctx, b.backends[0]); close(done) }()
	t.Cleanup(func() { cancel(); <-done })

	deadline := time.Now().Add(3 * time.Second)
	for {
		b.mu.Lock()
		stored := !b.backends[0].signalsAt.IsZero()
		b.mu.Unlock()
		if stored {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("signals body was never stored")
		}
		time.Sleep(time.Millisecond)
	}

	fail.Store(true)
	for {
		b.mu.Lock()
		dropped := b.backends[0].signalsAt.IsZero()
		b.mu.Unlock()
		if dropped {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("failing signals body was never dropped")
		}
		time.Sleep(time.Millisecond)
	}
	if n := series(t, reg, "llm_router_signals_poll_errors_total")[`backend="fweone"`]; n == 0 {
		t.Errorf("signals poll errors not counted (got %v)", n)
	}
}
