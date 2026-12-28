// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

// The tests in this file cover the pin: the router grants a pin per request,
// the spent set keeps a granted slot out of later choices until a body proves
// the pin took effect or is dead, and a body the router cannot act on leaves
// the backend on the llama-server estimator.

// engineSlot is one slot of a signals body built by engineBody.
type engineSlot struct {
	id    int
	epoch int
	// chat is the request whose chain an idle slot holds; nil for a slot
	// without a chain.
	chat   []byte
	cached int
	// busy is a slot serving a request: it publishes no chain.
	busy bool
}

// engineBody builds a signals body with the given slots, the shape the engine
// publishes: a busy slot reports state decode, no chain and no cached tokens.
func engineBody(t *testing.T, slots ...engineSlot) []byte {
	t.Helper()
	parts := make([]string, 0, len(slots))
	for _, s := range slots {
		state, cached, prefix := "idle", 0, "null"
		switch {
		case s.busy:
			state = "decode"
		case s.chat != nil:
			hashes := fwesignals.Chain(s.chat, "")
			if hashes == nil {
				t.Fatalf("slot %d: chat body has no chain", s.id)
			}
			h, err := json.Marshal(hashes)
			if err != nil {
				t.Fatal(err)
			}
			cached = s.cached
			prefix = fmt.Sprintf(`{"hashes":%s,"tokens":[%d]}`, h, s.cached)
		}
		parts = append(parts, fmt.Sprintf(`{"id":%d,"epoch":%d,"state":%q,"n_ctx":100000,"cached_tokens":%d,"reuse":"full_resident_prefix","prefix":%s}`,
			s.id, s.epoch, state, cached, prefix))
	}
	return []byte(fmt.Sprintf(`{"schema_version":5,"instance":%q,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[%s]}`,
		testInstance, strings.Join(parts, ",")))
}

// conversation is a one-message chat body and its chain.
func conversation(t *testing.T, text string) ([]byte, []string) {
	t.Helper()
	body := []byte(fmt.Sprintf(`{"messages":[{"role":"user","content":%q}]}`, text))
	chain := fwesignals.Chain(body, "")
	if len(chain) != 1 {
		t.Fatalf("chain of %q = %v", text, chain)
	}
	return body, chain
}

// fweOnlyYAML is a fleet of one fwe backend with room for every request of a
// sequence, so the credit and the pin alone are under test.
const fweOnlyYAML = `
queue: {max_size: 3, timeout: 200ms}
placement:
  scorers: {queue: 2, latency: 1}
backends:
  - name: fweone
    url: http://backend-b.example:8080
    signals: fwe
    capacity: {fallback_slots: 8, fallback_slot_ctx: 1000000}
`

// A client fans out four identical follow-ups of one finished conversation
// onto a backend with two slots holding it and two empty ones. The first two
// requests take the credited slots, the next two are pinned to the empty
// ones, and the fifth finds nothing left to pin: every idle slot is spent.
func TestFanOutPinsDistinctSlots(t *testing.T) {
	b, now := newTestBalancer(t, fweOnlyYAML)
	chatA, chainA := conversation(t, "conversation A")
	storeFwe(t, b, "fweone", engineBody(t,
		engineSlot{id: 0, epoch: 4, chat: chatA, cached: 500},
		engineSlot{id: 1, epoch: 4, chat: chatA, cached: 300},
		engineSlot{id: 2, epoch: 3},
		engineSlot{id: 3, epoch: 3},
	))

	type placed struct {
		credit int
		pin    fwesignals.Pin
		pinned bool
	}
	var got []placed
	for range 4 {
		l := acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainA, Pinnable: true})
		got = append(got, placed{l.Credit, l.Pin, l.Pinned})
	}
	want := []placed{
		{500, fwesignals.Pin{Instance: testInstance, ID: 0, Epoch: 4}, true},
		{300, fwesignals.Pin{Instance: testInstance, ID: 1, Epoch: 4}, true},
		{0, fwesignals.Pin{Instance: testInstance, ID: 2, Epoch: 3}, true},
		{0, fwesignals.Pin{Instance: testInstance, ID: 3, Epoch: 3}, true},
	}
	for i, w := range want {
		if got[i] != w {
			t.Errorf("request %d = credit %d pin %v pinned %v, want credit %d pin %v pinned %v",
				i+1, got[i].credit, got[i].pin, got[i].pinned, w.credit, w.pin, w.pinned)
		}
	}
	// The fifth identical follow-up finds every idle slot spent: no credit,
	// no pin, and the request still routes (the backend has room for it).
	b.mu.Lock()
	d := b.decideLocked(Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainA, Pinnable: true}, *now)
	b.mu.Unlock()
	if d.Action != Route {
		t.Fatalf("fifth follow-up action = %v, want route", d.Action)
	}
	if d.Pinned || d.Credit != 0 {
		t.Errorf("fifth follow-up = credit %d pinned %v, want credit 0 unpinned", d.Credit, d.Pinned)
	}
}

// A stored body retires exactly the spent pins it proves dead: a slot still
// at the pinned epoch keeps its pin spent, a slot the body shows at a later
// epoch is free again, and a body from another instance clears everything.
func TestStoreUnspendsMovedEpochs(t *testing.T) {
	b, _ := newTestBalancer(t, fweOnlyYAML)
	chat, chain := conversation(t, "conversation A")
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 1, epoch: 4, chat: chat, cached: 62}))
	b.fwe.spend("fweone", fwesignals.Pin{Instance: testInstance, ID: 1, Epoch: 4})

	// A newer body that still shows slot 1 at epoch 4 proves nothing: the
	// pin may still be taking effect, so the slot stays spent.
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 1, epoch: 4, chat: chat, cached: 62}))
	if _, pin, pinned := pinNow(t, b, chain); pinned {
		t.Errorf("slot 1 pinned at the same epoch: pin %v, want nothing pinned", pin)
	}

	// A body that shows the slot at a later epoch retires the pin.
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 1, epoch: 5, chat: chat, cached: 62}))
	if tokens, pin, pinned := pinNow(t, b, chain); !pinned || tokens != 62 || pin.Epoch != 5 {
		t.Errorf("after the epoch moved: credit %d pin %v pinned %v, want 62 on slot 1 at epoch 5", tokens, pin, pinned)
	}

	// A body from another instance means a restart: every spent pin is gone
	// with the old process.
	b.fwe.spend("fweone", fwesignals.Pin{Instance: testInstance, ID: 1, Epoch: 5})
	storeFwe(t, b, "fweone", []byte(`{"schema_version":5,"instance":"feddfeddfeddfedd","draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[{"id":1,"epoch":5,"state":"idle","n_ctx":100000,"cached_tokens":62,"reuse":"full_resident_prefix","prefix":null}]}`))
	b.mu.Lock()
	left := len(b.fwe.spent["fweone"])
	b.mu.Unlock()
	if left != 0 {
		t.Errorf("%d pins survived an instance change, want none", left)
	}
}

// A lease released without the engine ever admitting its request gives its
// pin back at once: the next decision may pin the same slot again.
func TestNotAdmittedUnspends(t *testing.T) {
	b, _ := newTestBalancer(t, fweOnlyYAML)
	chat, chain := conversation(t, "conversation A")
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 1, epoch: 4, chat: chat, cached: 62}))

	l := acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chain, Pinnable: true})
	if !l.Pinned || l.Pin.ID != 1 || l.Pin.Epoch != 4 {
		t.Fatalf("lease pin = %v pinned %v, want slot 1 at epoch 4", l.Pin, l.Pinned)
	}
	l.NotAdmitted()
	l.Release(false)

	// The pin is back: the next request takes the same slot again.
	l2 := acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chain, Pinnable: true})
	if !l2.Pinned || l2.Pin.ID != 1 || l2.Pin.Epoch != 4 || l2.Credit != 62 {
		t.Errorf("second lease = credit %d pin %v pinned %v, want 62 on slot 1 at epoch 4", l2.Credit, l2.Pin, l2.Pinned)
	}
	l2.Release(false)
}

// Giving a pin back takes back exactly the pin that was given: an unspend
// naming an older epoch than the one spent leaves the newer entry alone, so
// a release that arrives out of order cannot free a slot whose newer pin may
// still be taking effect.
func TestUnspendKeepsNewerEpoch(t *testing.T) {
	b, _ := newTestBalancer(t, fweOnlyYAML)
	chat, _ := conversation(t, "conversation A")
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 1, epoch: 5, chat: chat, cached: 62}))

	b.fwe.spend("fweone", fwesignals.Pin{Instance: testInstance, ID: 1, Epoch: 5})
	// A release that names the slot at its earlier epoch frees nothing.
	b.fwe.unspend("fweone", fwesignals.Pin{Instance: testInstance, ID: 1, Epoch: 4})
	b.mu.Lock()
	epoch, ok := b.fwe.spent["fweone"][1]
	b.mu.Unlock()
	if !ok || epoch != 5 {
		t.Errorf("spent entry after an older-epoch unspend = present %v epoch %d, want epoch 5 kept", ok, epoch)
	}

	// The exact pin still comes back.
	b.fwe.unspend("fweone", fwesignals.Pin{Instance: testInstance, ID: 1, Epoch: 5})
	b.mu.Lock()
	_, ok = b.fwe.spent["fweone"][1]
	b.mu.Unlock()
	if ok {
		t.Error("the exact pin did not come back")
	}
}

// Dropping a backend forgets its spent pins with its body: when the backend
// is stored again, a slot at the very epoch a dropped pin named can be
// pinned again, the way a process that stopped answering holds nothing the
// old pins named.
func TestDropClearsSpent(t *testing.T) {
	b, _ := newTestBalancer(t, fweOnlyYAML)
	chat, chain := conversation(t, "conversation A")
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 1, epoch: 4, chat: chat, cached: 62}))
	b.fwe.spend("fweone", fwesignals.Pin{Instance: testInstance, ID: 1, Epoch: 4})

	// While the pin is spent, the slot earns nothing.
	if _, _, pinned := pinNow(t, b, chain); pinned {
		t.Fatal("a spent slot was pinned")
	}

	// The backend stops answering; the drop forgets the body and the pins.
	b.fwe.drop("fweone")

	// It answers again with the same picture: the slot is pinnable again.
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 1, epoch: 4, chat: chat, cached: 62}))
	if tokens, pin, pinned := pinNow(t, b, chain); !pinned || tokens != 62 || pin.ID != 1 || pin.Epoch != 4 {
		t.Errorf("after drop and re-store: credit %d pin %v pinned %v, want 62 on slot 1 at epoch 4", tokens, pin, pinned)
	}
}

// A body from a schema version before pinning is not acted on: no decision
// is pinned, and the fwe backend's credit is the affinity estimate, exactly
// what a llama-server backend with the same history would show.
func TestNoPinWithoutVersion4(t *testing.T) {
	yaml := `
queue: {max_size: 3, timeout: 200ms}
placement:
  scorers: {queue: 2, latency: 1}
backends:
  - name: plain
    url: http://backend-a.example:8080
    capacity: {fallback_slots: 8, fallback_slot_ctx: 1000000}
  - name: fweone
    url: http://backend-b.example:8080
    signals: fwe
    capacity: {fallback_slots: 8, fallback_slot_ctx: 1000000}
`
	b, now := newTestBalancer(t, yaml)
	chat, chain := conversation(t, "conversation A")
	// A body the router cannot pin from: an old schema version.
	body := strings.Replace(string(engineBody(t, engineSlot{id: 0, epoch: 4, chat: chat, cached: 500})),
		`"schema_version":5`, `"schema_version":3`, 1)
	storeFwe(t, b, "fweone", []byte(body))

	// The conversation's history sits on fweone, so the affinity estimate
	// applies to it and to nothing else.
	b.aff.put("conv-1", "fweone", 137, *now)
	b.mu.Lock()
	d := b.decideLocked(Ask{PromptTokens: 200, NeedTokens: 300, Chain: chain, Pinnable: true, ConversationKey: "conv-1"}, *now)
	sig := b.signals.Signals(b.views(*now), Request{Chain: chain, Affinity: "fweone", CachedTokens: 137})
	b.mu.Unlock()
	if d.Action != Route || d.Backend != "fweone" {
		t.Fatalf("decision = %v on %s, want route on fweone", d.Action, d.Backend)
	}
	if d.Pinned {
		t.Errorf("decision pinned %v on a pre-pinning body, want no pin", d.Pin)
	}
	if d.Credit != 137 {
		t.Errorf("credit %d, want the affinity estimate 137", d.Credit)
	}
	if sig["fweone"].CachedPrefix != 137 || sig["fweone"].Pinned {
		t.Errorf("fwe signals entry = credit %d pinned %v, want the affinity estimate 137 unpinned", sig["fweone"].CachedPrefix, sig["fweone"].Pinned)
	}
	if sig["plain"].CachedPrefix != 0 {
		t.Errorf("non-affinity backend read credit %d, want 0", sig["plain"].CachedPrefix)
	}
}

// A backend the router has stopped pinning for this request gets no credit
// and no pin, but its rates still reach the scorers.
func TestUnpinnedAskSkipsBackend(t *testing.T) {
	b, _ := newTestBalancer(t, fweOnlyYAML)
	chat, chain := conversation(t, "conversation A")
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, epoch: 4, chat: chat, cached: 500}))

	b.mu.Lock()
	d := b.decideLocked(Ask{PromptTokens: 200, NeedTokens: 300, Chain: chain, Pinnable: true, Unpinned: map[string]bool{"fweone": true}}, b.now())
	b.mu.Unlock()
	if d.Action != Route {
		t.Fatalf("action = %v, want route", d.Action)
	}
	if d.Pinned || d.Credit != 0 {
		t.Errorf("unpinned ask = credit %d pinned %v, want credit 0 unpinned", d.Credit, d.Pinned)
	}
}

// A request on an endpoint the contract defines no fwe_slot for (embeddings,
// rerank) still scores from the engine's rates, but earns no credit, spends
// no pin and is sent no fwe_slot: a stream of such requests cannot pin the
// backend's slots shut.
func TestNotPinnableAskKeepsRatesEarnsNothing(t *testing.T) {
	b, _ := newTestBalancer(t, fweOnlyYAML)
	chat, chain := conversation(t, "conversation A")
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, epoch: 4, chat: chat, cached: 500}))

	sig := b.signals.Signals(b.views(b.now()), Request{Chain: chain})
	got := sig["fweone"]
	if got.CachedPrefix != 0 || got.Pinned {
		t.Errorf("not-pinnable request = credit %d pinned %v, want credit 0 unpinned", got.CachedPrefix, got.Pinned)
	}
	if got.PrefillTokS == 0 {
		t.Error("not-pinnable request lost the engine's rates")
	}
}
