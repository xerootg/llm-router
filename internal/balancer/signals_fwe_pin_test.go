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
	nCtx  int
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
	return engineBodyWithRates(t, 900, 30, slots...)
}

func engineBodyWithRates(t *testing.T, prefill, decode float64, slots ...engineSlot) []byte {
	t.Helper()
	parts := make([]string, 0, len(slots))
	for _, s := range slots {
		nCtx := s.nCtx
		if nCtx <= 0 {
			nCtx = 100000
		}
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
		parts = append(parts, fmt.Sprintf(`{"id":%d,"epoch":%d,"state":%q,"n_ctx":%d,"cached_tokens":%d,"reuse":"full_resident_prefix","prefix":%s}`,
			s.id, s.epoch, state, nCtx, cached, prefix))
	}
	return []byte(fmt.Sprintf(`{"schema_version":5,"instance":%q,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":%g,"decode_tok_s":[%g]},"slots":[%s]}`,
		testInstance, prefill, decode, strings.Join(parts, ",")))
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

func TestHeterogeneousSlotsKeepDeepSlotFreeAndSkipOutgrownCache(t *testing.T) {
	yaml := `
queue: {max_size: 3, timeout: 200ms}
affinity: {enabled: false}
placement:
  scorers: {latency: 2, queue: 1}
backends:
  - name: slowfwe
    url: http://backend-a.example:8080
    signals: fwe
    capacity: {fallback_slots: 5, fallback_slot_ctx: 1048576}
  - name: fastfwe
    url: http://backend-b.example:8080
    signals: fwe
    capacity: {fallback_slots: 5, fallback_slot_ctx: 1048576}
`
	b, now := newTestBalancer(t, yaml)
	chatA, chainA := conversation(t, "conversation A")
	_, chainCold := conversation(t, "fresh conversation")

	storeFwe(t, b, "slowfwe", engineBodyWithRates(t, 450, 55,
		engineSlot{id: 0, epoch: 1, nCtx: 1048576},
		engineSlot{id: 1, epoch: 2, nCtx: 204800, chat: chatA, cached: 180000},
		engineSlot{id: 2, epoch: 1, nCtx: 204800},
		engineSlot{id: 3, epoch: 1, nCtx: 204800},
		engineSlot{id: 4, epoch: 1, nCtx: 204800},
	))
	storeFwe(t, b, "fastfwe", engineBodyWithRates(t, 900, 60,
		engineSlot{id: 0, epoch: 1, nCtx: 1048576},
		engineSlot{id: 1, epoch: 1, nCtx: 204800},
		engineSlot{id: 2, epoch: 1, nCtx: 204800},
		engineSlot{id: 3, epoch: 1, nCtx: 204800},
		engineSlot{id: 4, epoch: 1, nCtx: 204800},
	))

	// 1. A cold small request routes to fastfwe and pins slot 1 (204800), leaving slot 0 (1048576) open.
	b.mu.Lock()
	dSmall := b.decideLocked(Ask{PromptTokens: 1000, NeedTokens: 9192, Chain: chainCold, Pinnable: true}, *now)
	b.mu.Unlock()
	if dSmall.Backend != "fastfwe" || !dSmall.Pinned || dSmall.Pin.ID != 1 {
		t.Fatalf("small cold decision = %+v, want fastfwe slot 1 (204800)", dSmall)
	}

	// 2. A cold 300k-token request routes to fastfwe and pins slot 0 (1048576).
	b.mu.Lock()
	dDeep := b.decideLocked(Ask{PromptTokens: 300000, NeedTokens: 308192, Chain: chainCold, Pinnable: true}, *now)
	b.mu.Unlock()
	if dDeep.Backend != "fastfwe" || !dDeep.Pinned || dDeep.Pin.ID != 0 {
		t.Fatalf("300k cold decision = %+v, want fastfwe slot 0 (1048576)", dDeep)
	}

	// 3. A follow-up of chatA that still fits 204800 (190k prompt) reuses 180k cached tokens on slowfwe slot 1.
	b.mu.Lock()
	dWarmFit := b.decideLocked(Ask{PromptTokens: 190000, NeedTokens: 198192, Chain: chainA, Pinnable: true}, *now)
	b.mu.Unlock()
	if dWarmFit.Backend != "slowfwe" || !dWarmFit.Pinned || dWarmFit.Pin.ID != 1 || dWarmFit.Credit != 180000 {
		t.Fatalf("190k warm decision = %+v, want slowfwe slot 1 with credit 180000", dWarmFit)
	}

	// 4. Once chatA outgrows 204800 (250k prompt), slowfwe's 204800 slot cannot admit it:
	// with 180k phantom credit slowfwe (70k/450 = 155s) would beat fastfwe (250k/900 = 278s),
	// whereas skipping the 204800 slot gives slowfwe 0 credit on slot 0 and routes to fastfwe.
	b.mu.Lock()
	viewsNow := b.views(*now)
	sigPromptOnly := b.signals.Signals(viewsNow, Request{
		PromptTokens: 250000,
		NeedTokens:   0,
		Chain:        chainA,
		Pinnable:     true,
	})
	sigNeedOnly := b.signals.Signals(viewsNow, Request{
		PromptTokens: 1000,
		NeedTokens:   250000,
		Chain:        chainCold,
		Pinnable:     true,
	})
	dOutgrown := b.decideLocked(Ask{PromptTokens: 250000, NeedTokens: 250100, Chain: chainA, Pinnable: true}, *now)
	b.mu.Unlock()
	if sigPromptOnly["slowfwe"].CachedPrefix != 0 || !sigPromptOnly["slowfwe"].Pinned || sigPromptOnly["slowfwe"].Pin.ID != 0 {
		t.Fatalf("PromptTokens-only signal on slowfwe = %+v, want credit 0 pinned on slot 0 (1048576)", sigPromptOnly["slowfwe"])
	}
	if !sigNeedOnly["fastfwe"].Pinned || sigNeedOnly["fastfwe"].Pin.ID != 0 {
		t.Fatalf("NeedTokens-only signal on fastfwe = %+v, want pin on slot 0 (1048576)", sigNeedOnly["fastfwe"])
	}
	if dOutgrown.Backend != "fastfwe" || !dOutgrown.Pinned || dOutgrown.Pin.ID != 0 || dOutgrown.Credit != 0 {
		t.Fatalf("250k outgrown decision = %+v, want fastfwe slot 0 with credit 0", dOutgrown)
	}
}

func TestMinSlotCtxGuidesDecidePriorityPickAndUnseenView(t *testing.T) {
	yaml := `
queue: {max_size: 3, timeout: 200ms}
affinity: {enabled: false}
placement:
  scorers: {latency: 2, queue: 1}
backends:
  - name: first
    url: http://backend-a.example:8080
    signals: fwe
    capacity: {fallback_slots: 2, fallback_slot_ctx: 204800}
  - name: second
    url: http://backend-b.example:8080
    signals: fwe
    capacity: {fallback_slots: 2, fallback_slot_ctx: 1048576}
`
	b, now := newTestBalancer(t, yaml)
	_, chain := conversation(t, "underestimated prompt")

	// Backend "first" has its 1048576 slot busy and only a 204800 slot free; "second" has a free 1048576 slot.
	b.mu.Lock()
	b.backends[0].observe(&snapshot{sentAt: *now, gotAt: *now, slots: []slotInfo{
		{ID: 0, NCtx: 1048576, IsProcessing: true},
		{ID: 1, NCtx: 204800, IsProcessing: false},
	}})
	b.backends[1].observe(&snapshot{sentAt: *now, gotAt: *now, slots: []slotInfo{
		{ID: 0, NCtx: 1048576, IsProcessing: false},
		{ID: 1, NCtx: 204800, IsProcessing: false},
	}})
	b.mu.Unlock()
	storeFwe(t, b, "first", engineBodyWithRates(t, 900, 60,
		engineSlot{id: 0, epoch: 3, nCtx: 1048576, busy: true},
		engineSlot{id: 1, epoch: 2, nCtx: 204800},
	))
	storeFwe(t, b, "second", engineBodyWithRates(t, 500, 40,
		engineSlot{id: 0, epoch: 1, nCtx: 1048576},
		engineSlot{id: 1, epoch: 1, nCtx: 204800},
	))

	// With an underestimated PromptTokens=50000 and MinSlotCtx=204801 (from a 409 slot_ctx on 204800):
	// Decide sees that "first" has no >=204801 slot free and grants "second" pinned to slot 0 (1048576).
	l1 := acquire(t, b, Ask{
		PromptTokens: 50000,
		NeedTokens:   58192,
		MinSlotCtx:   204801,
		Chain:        chain,
		Pinnable:     true,
	})
	if l1.Backend != "second" || !l1.Pinned || l1.Pin.ID != 0 {
		t.Fatalf("MinSlotCtx grant = backend %s pin %v/%v, want second slot 0", l1.Backend, l1.Pin, l1.Pinned)
	}

	// While l1 is still unseen by /slots, l1.need >= 204801 reserves second's 1048576 slot in view.Free
	// (leaving only second's 204800 slot free), so a concurrent 300k request sees no free 1048576 slot anywhere and queues.
	b.mu.Lock()
	dSecondDeep := b.decideLocked(Ask{PromptTokens: 300000, NeedTokens: 308192, Chain: chain, Pinnable: true}, *now)
	b.mu.Unlock()
	if dSecondDeep.Action != Queue {
		t.Fatalf("concurrent 300k request action = %v on %s, want Queue while unseen MinSlotCtx lease holds 1048576 slot", dSecondDeep.Action, dSecondDeep.Backend)
	}
	l1.Release(false)

	// Priority request with MinSlotCtx=204801 skips backend "first" (MaxCtx 204800) for "second" (MaxCtx 1048576):
	// while second's 1048576 slot 0 remains spent from l1, PinFor refuses second's undersized 204800 slot 1 (unpinned);
	// once a poll shows second's slot 0 at epoch 2, it pins slot 0.
	b.mu.Lock()
	b.backends[0].observe(&snapshot{sentAt: *now, gotAt: *now, slots: []slotInfo{
		{ID: 0, NCtx: 204800, IsProcessing: false},
	}})
	dPrioSpent := b.decideLocked(Ask{
		PromptTokens: 50000,
		NeedTokens:   58192,
		MinSlotCtx:   204801,
		Priority:     true,
		Chain:        chain,
		Pinnable:     true,
	}, *now)
	b.mu.Unlock()
	if dPrioSpent.Action != Route || dPrioSpent.Backend != "second" || dPrioSpent.Pinned {
		t.Fatalf("priority MinSlotCtx with slot 0 spent = %+v, want second unpinned (slot 1 204800 must not be pinned)", dPrioSpent)
	}
	storeFwe(t, b, "second", engineBodyWithRates(t, 500, 40,
		engineSlot{id: 0, epoch: 2, nCtx: 1048576},
		engineSlot{id: 1, epoch: 1, nCtx: 204800},
	))
	b.mu.Lock()
	dPrio := b.decideLocked(Ask{
		PromptTokens: 50000,
		NeedTokens:   58192,
		MinSlotCtx:   204801,
		Priority:     true,
		Chain:        chain,
		Pinnable:     true,
	}, *now)
	b.mu.Unlock()
	if dPrio.Action != Route || dPrio.Backend != "second" || !dPrio.Pinned || dPrio.Pin.ID != 0 || dPrio.Pin.Epoch != 2 {
		t.Fatalf("priority MinSlotCtx decision = %+v, want second slot 0 epoch 2", dPrio)
	}

	// Pick latency & prefix_cache scoring use max(PromptTokens, MinSlotCtx-1) while keeping NeedTokens-PromptTokens output cap.
	views := []View{
		{Name: "slow-idle", Healthy: true, Free: []int{1048576, 204800, 204800, 204800}, MaxCtx: 1048576},
		{Name: "fast-busy", Healthy: true, Free: []int{1048576}, BusySlots: 3, MaxCtx: 1048576},
	}
	sig := map[string]BackendSignals{
		"slow-idle": {FreeSlots: 4, PrefillTokS: 70, DecodeTokS: 50},
		"fast-busy": {FreeSlots: 1, BusySlots: 3, PrefillTokS: 1000, DecodeTokS: 50},
	}
	// At underestimated PromptTokens=100 (NeedTokens=600, ExpectedOutputTokens=500), decode dominates so slow-idle wins on queue depth;
	// once MinSlotCtx=204801 proves >=204800 prompt tokens, fast-busy wins decisively on prefill latency.
	dWithoutFloor := Decide(views, Request{PromptTokens: 100, NeedTokens: 600, ExpectedOutputTokens: 500}, Policy{
		Scorers: &ScorerWeights{Latency: 2, Queue: 1},
	}, sig)
	dWithFloor := Decide(views, Request{PromptTokens: 100, NeedTokens: 600, MinSlotCtx: 204801, ExpectedOutputTokens: 500}, Policy{
		Scorers: &ScorerWeights{Latency: 2, Queue: 1},
	}, sig)
	if dWithoutFloor.Backend != "slow-idle" || dWithFloor.Backend != "fast-busy" {
		t.Fatalf("Pick floor effect: without=%s with=%s, want slow-idle then fast-busy", dWithoutFloor.Backend, dWithFloor.Backend)
	}

	// PrefixCache scorer also divides by max(PromptTokens, MinSlotCtx-1) so a small cached prefix is not scored as 100% of a 204800-token prompt.
	sigCache := map[string]BackendSignals{
		"cached-small":  {FreeSlots: 1, BusySlots: 3, CachedPrefix: 100},
		"uncached-free": {FreeSlots: 4, BusySlots: 0, CachedPrefix: 0},
	}
	dCacheFloor := Decide(views, Request{PromptTokens: 100, NeedTokens: 200, MinSlotCtx: 204801}, Policy{
		Scorers: &ScorerWeights{PrefixCache: 1, Queue: 1},
	}, map[string]BackendSignals{
		"slow-idle": sigCache["uncached-free"],
		"fast-busy": sigCache["cached-small"],
	})
	if dCacheFloor.Backend != "slow-idle" {
		t.Fatalf("PrefixCache with MinSlotCtx=204801 picked %s, want slow-idle (100/204800 cache must not beat 4 free slots)", dCacheFloor.Backend)
	}

	// Exact MinSlotCtx-1 prompt floor boundary: a refusal on n_ctx=100 sets MinSlotCtx=101,
	// meaning prompt >= 100 (not 101). A slot with CachedPrefix=100 therefore has 0 uncached
	// prompt tokens in predictedSeconds and cache ratio 100/100 == 1.0 in score.
	exactView := View{Name: "cached-100", Healthy: true, Free: []int{1000}, MaxCtx: 1000}
	sec100, ok := predictedSeconds(
		Request{PromptTokens: 10, NeedTokens: 10, MinSlotCtx: 101, ExpectedOutputTokens: 0},
		BackendSignals{CachedPrefix: 100, PrefillTokS: 100, DecodeTokS: 100},
	)
	if !ok || sec100 != 0 {
		t.Fatalf("predictedSeconds at MinSlotCtx=101, CachedPrefix=100 = %v/%v, want 0/true (prompt floor is 100, not 101)", sec100, ok)
	}
	sc100 := score(
		exactView,
		Request{PromptTokens: 10, NeedTokens: 10, MinSlotCtx: 101},
		BackendSignals{FreeSlots: 1, CachedPrefix: 100},
		ScorerWeights{PrefixCache: 1},
		0,
	)
	if sc100 != 1.0 {
		t.Fatalf("PrefixCache score at MinSlotCtx=101, CachedPrefix=100 = %v, want 1.0 (100/100)", sc100)
	}
}
