// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

// The tests in this file replay timed event sequences the way the engine
// orders them: a poll starts, the router routes requests, the engine admits
// them a step later, leases end, and later polls are stored. Every expected
// credit is what the engine reuses for the request at that point, or less;
// never more.

// engineSlot is one slot of a signals body built by engineBody.
type engineSlot struct {
	id int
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
		parts = append(parts, fmt.Sprintf(`{"id":%d,"state":%q,"n_ctx":100000,"cached_tokens":%d,"reuse":"full_resident_prefix","prefix":%s}`,
			s.id, state, cached, prefix))
	}
	return []byte(fmt.Sprintf(`{"schema_version":3,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},"slots":[%s]}`,
		strings.Join(parts, ",")))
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
// sequence, so the credit alone is under test.
const fweOnlyYAML = `
queue: {max_size: 3, timeout: 200ms}
placement:
  scorers: {prefix_cache: 10, queue: 1, latency: 1}
backends:
  - name: fweone
    url: http://backend-b.example:8080
    signals: fwe
    capacity: {fallback_slots: 8, fallback_slot_ctx: 1000000}
`

// clock moves the test balancer's clock to start+d.
func clock(now *time.Time, start time.Time) func(time.Duration) {
	return func(d time.Duration) { *now = start.Add(d) }
}

// wantCredit checks the credit a chain earns right now.
func wantCredit(t *testing.T, b *Balancer, step string, chain []string, tokens int, slot int64) {
	t.Helper()
	gotTokens, gotSlot := creditNow(t, b, chain)
	if gotTokens != tokens || gotSlot != slot {
		t.Errorf("%s: credit %d on slot %d, want %d on slot %d", step, gotTokens, gotSlot, tokens, slot)
	}
}

// A client fans out four identical follow-ups of one finished conversation.
// The engine reuses the slot for one of them; the router credits exactly one.
// Once every copy has ended and a later poll is stored, the slot's new chain
// earns credit again.
func TestFweFanOutCreditsOneCopy(t *testing.T) {
	b, now := newTestBalancer(t, fweOnlyYAML)
	t0 := *now
	at := clock(now, t0)
	chatA, chainA := conversation(t, "conversation A")
	chatA2, chainA2 := conversation(t, "conversation A, next turn")

	at(0)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA, cached: 62}, engineSlot{id: 1}), *now)

	var leases []*Lease
	for i, want := range []int{62, 0, 0, 0} {
		at(time.Duration(i+1) * time.Millisecond)
		wantSlot := int64(-1)
		if want > 0 {
			wantSlot = 0
		}
		wantCredit(t, b, fmt.Sprintf("copy %d", i+1), chainA, want, wantSlot)
		leases = append(leases, acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainA}))
	}

	// The engine runs one copy on slot 0 and the others elsewhere; a poll
	// sees slot 0 busy, but the copies without credit are still running and
	// may evict any idle slot.
	at(400 * time.Millisecond)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, busy: true}, engineSlot{id: 1, busy: true}), *now)
	wantCredit(t, b, "while the copies run", chainA, 0, -1)

	at(500 * time.Millisecond)
	for _, l := range leases {
		l.Release(true)
	}
	at(600 * time.Millisecond)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA2, cached: 90}, engineSlot{id: 1, chat: chatA2, cached: 90}), *now)
	wantCredit(t, b, "after every copy ended and a later poll", chainA2, 90, 0)
}

// Two conversations on two slots: a grant on one slot leaves the other
// slot's credit alone, so both follow-ups earn their own slot's credit, as
// the engine reuses both.
func TestFweTwoSlotsTwoConversations(t *testing.T) {
	b, now := newTestBalancer(t, fweOnlyYAML)
	t0 := *now
	at := clock(now, t0)
	chatA, chainA := conversation(t, "conversation A")
	chatC, chainC := conversation(t, "conversation C")

	at(0)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA, cached: 62}, engineSlot{id: 1, chat: chatC, cached: 62}), *now)
	at(time.Millisecond)
	wantCredit(t, b, "A's follow-up", chainA, 62, 0)
	acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainA})
	at(2 * time.Millisecond)
	wantCredit(t, b, "C's follow-up after A's grant", chainC, 62, 1)
	acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainC})
}

// A poll that starts after a grant but before the engine admits the request
// (the worker is busy in a long step for another conversation) still shows
// the granted slot idle with the old chain. That body must not lift the
// grant: a second copy of the follow-up earns nothing. The grant settles
// once a body shows the slot busy, and the slot earns again once it holds
// the new chain after the request ended.
func TestFweGrantSurvivesPollBeforeAdmission(t *testing.T) {
	b, now := newTestBalancer(t, fweOnlyYAML)
	t0 := *now
	at := clock(now, t0)
	chatA, chainA := conversation(t, "conversation A")
	chatA2, chainA2 := conversation(t, "conversation A, next turn")
	chatC, chainC := conversation(t, "conversation C")

	at(0)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA, cached: 53}, engineSlot{id: 1, busy: true}), *now)
	at(time.Millisecond)
	wantCredit(t, b, "copy 1", chainA, 53, 0)
	l := acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainA})

	at(31 * time.Millisecond)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA, cached: 53}, engineSlot{id: 1, busy: true}), *now)
	at(32 * time.Millisecond)
	wantCredit(t, b, "copy 2 after a poll that ran before admission", chainA, 0, -1)

	// The engine admits copy 1 to slot 0; the other conversation finished
	// on slot 1. The grant settles: slot 1 earns, slot 0 has no chain.
	at(400 * time.Millisecond)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, busy: true}, engineSlot{id: 1, chat: chatC, cached: 59}), *now)
	wantCredit(t, b, "slot 1 once the grant settled", chainC, 59, 1)
	wantCredit(t, b, "slot 0 while busy", chainA, 0, -1)

	at(600 * time.Millisecond)
	l.Release(true)
	at(700 * time.Millisecond)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA2, cached: 80}, engineSlot{id: 1, chat: chatC, cached: 59}), *now)
	wantCredit(t, b, "slot 0 with the new chain", chainA2, 80, 0)
}

// A granted request that ends before the engine admits it (cancelled, or
// refused) never changes the slot. Its grant lasts until a body polled after
// the release is stored; a body polled before the release is not enough.
func TestFweGrantSettlesAfterReleaseAndLaterPoll(t *testing.T) {
	b, now := newTestBalancer(t, fweOnlyYAML)
	t0 := *now
	at := clock(now, t0)
	chatA, chainA := conversation(t, "conversation A")
	body := engineBody(t, engineSlot{id: 0, chat: chatA, cached: 53})

	at(0)
	storeFwe(t, b, "fweone", body, *now)
	at(time.Millisecond)
	l := acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainA})
	at(10 * time.Millisecond)
	l.Release(false)

	storeFwe(t, b, "fweone", body, t0.Add(5*time.Millisecond))
	wantCredit(t, b, "after a poll that started before the release", chainA, 0, -1)
	at(20 * time.Millisecond)
	storeFwe(t, b, "fweone", body, *now)
	wantCredit(t, b, "after a poll that started after the release", chainA, 53, 0)
}

// A brand-new conversation reaches a backend whose slots all hold cached
// conversations (and, in one case, also a slot without a chain). It earns no
// credit, and the engine admits it to the free slot admitted longest ago,
// which can be one the stored body credits. While it is pending no idle slot
// on that backend earns credit, until its lease ends and a body polled after
// the release is stored.
func TestFweUncreditedRouteSuspectsIdleSlots(t *testing.T) {
	cases := []struct {
		name  string
		extra []engineSlot
	}{
		{name: "every slot cached"},
		{name: "a slot without a chain too", extra: []engineSlot{{id: 2}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b, now := newTestBalancer(t, fweOnlyYAML)
			t0 := *now
			at := clock(now, t0)
			chatA, chainA := conversation(t, "conversation A")
			chatC, chainC := conversation(t, "conversation C")
			chatY, chainY := conversation(t, "conversation Y")

			at(0)
			storeFwe(t, b, "fweone", engineBody(t, append([]engineSlot{
				{id: 0, chat: chatA, cached: 62}, {id: 1, chat: chatC, cached: 59},
			}, tc.extra...)...), *now)
			at(time.Millisecond)
			wantCredit(t, b, "new conversation Y", chainY, 0, -1)
			y := acquire(t, b, Ask{PromptTokens: 200, NeedTokens: 300, Chain: chainY})

			at(2 * time.Millisecond)
			wantCredit(t, b, "A's follow-up while Y is pending", chainA, 0, -1)
			wantCredit(t, b, "C's follow-up while Y is pending", chainC, 0, -1)

			// The engine evicted A's slot for Y; a poll sees it busy. Y still
			// runs, so C's slot stays suspect.
			at(50 * time.Millisecond)
			storeFwe(t, b, "fweone", engineBody(t, append([]engineSlot{
				{id: 0, busy: true}, {id: 1, chat: chatC, cached: 59},
			}, tc.extra...)...), *now)
			wantCredit(t, b, "C's follow-up while Y runs", chainC, 0, -1)

			at(300 * time.Millisecond)
			y.Release(true)
			storeFwe(t, b, "fweone", engineBody(t, append([]engineSlot{
				{id: 0, chat: chatY, cached: 70}, {id: 1, chat: chatC, cached: 59},
			}, tc.extra...)...), t0.Add(250*time.Millisecond))
			wantCredit(t, b, "C's follow-up after a poll that started before Y ended", chainC, 0, -1)

			at(400 * time.Millisecond)
			storeFwe(t, b, "fweone", engineBody(t, append([]engineSlot{
				{id: 0, chat: chatY, cached: 70}, {id: 1, chat: chatC, cached: 59},
			}, tc.extra...)...), *now)
			wantCredit(t, b, "C's follow-up after Y ended and a later poll", chainC, 59, 1)
			wantCredit(t, b, "Y's follow-up on Y's slot", chainY, 70, 0)
			wantCredit(t, b, "A's follow-up after its slot was evicted", chainA, 0, -1)
		})
	}
}

// A priority request takes the slot its credit came from just as a scored
// one does: its decision names the slot, and a non-priority request of the
// same conversation within the poll interval earns nothing from it.
func TestFwePriorityRouteRecordsGrant(t *testing.T) {
	b, now := newTestBalancer(t, fweOnlyYAML)
	t0 := *now
	at := clock(now, t0)
	chatA, chainA := conversation(t, "conversation A")

	at(0)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA, cached: 62}), *now)
	at(time.Millisecond)
	l, d, err := b.Acquire(t.Context(), Ask{PromptTokens: 200, NeedTokens: 300, Priority: true, Chain: chainA})
	if err != nil {
		t.Fatal(err)
	}
	defer l.Release(false)
	if d.Reason != ReasonPriority || d.Slot != SlotAt(0) {
		t.Fatalf("priority decision = %s on slot %v, want %s on slot 0", d.Reason, d.Slot, ReasonPriority)
	}
	at(2 * time.Millisecond)
	wantCredit(t, b, "non-priority follow-up after the priority grant", chainA, 0, -1)
}

// A passthrough request names no slot (the zero value is no slot, never slot
// 0), and the router still counts it as pending on an fwe backend: it cannot
// tell what an unaccounted path does there.
func TestFwePassthroughNamesNoSlot(t *testing.T) {
	b, now := newTestBalancer(t, fweOnlyYAML)
	t0 := *now
	at := clock(now, t0)
	chatA, chainA := conversation(t, "conversation A")

	at(0)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA, cached: 62}), *now)
	at(time.Millisecond)
	l, d, err := b.Acquire(t.Context(), Ask{Passthrough: true})
	if err != nil {
		t.Fatal(err)
	}
	if d.Reason != ReasonPassthrough || d.Slot != (SlotRef{}) {
		t.Fatalf("passthrough decision = %s on slot %v, want %s on no slot", d.Reason, d.Slot, ReasonPassthrough)
	}
	wantCredit(t, b, "while the passthrough request runs", chainA, 0, -1)
	at(2 * time.Millisecond)
	l.Release(true)
	at(3 * time.Millisecond)
	storeFwe(t, b, "fweone", engineBody(t, engineSlot{id: 0, chat: chatA, cached: 62}), *now)
	wantCredit(t, b, "after the passthrough ended and a later poll", chainA, 62, 0)
}

// A drop fences the polls in flight: a body whose poll started before a
// health transition or a refused connection is not stored after the drop,
// and a body polled after the drop is.
func TestFweDropFencesPollInFlight(t *testing.T) {
	findBackend := func(t *testing.T, b *Balancer) *backend {
		t.Helper()
		for _, be := range b.backends {
			if be.cfg.Name == "fweone" {
				return be
			}
		}
		t.Fatal("fweone backend not found")
		return nil
	}
	drops := map[string]func(t *testing.T, b *Balancer){
		"health transition": func(t *testing.T, b *Balancer) {
			be := findBackend(t, b)
			b.mu.Lock()
			b.onHealthTransitionLocked(be, "down")
			b.mu.Unlock()
		},
		"refused connection": func(_ *testing.T, b *Balancer) { b.ConnectFailed("fweone") },
	}
	for name, drop := range drops {
		t.Run(name, func(t *testing.T) {
			b, now := newTestBalancer(t, fweOnlyYAML)
			t0 := *now
			at := clock(now, t0)
			chatA, chainA := conversation(t, "conversation A")
			body := engineBody(t, engineSlot{id: 0, chat: chatA, cached: 62})
			parsed, err := fwesignals.Parse(body)
			if err != nil {
				t.Fatal(err)
			}

			at(0)
			pollStart := *now // the poll starts and is in flight
			at(5 * time.Millisecond)
			drop(t, b)
			at(10 * time.Millisecond)
			if b.fwe.store("fweone", parsed, pollStart) {
				t.Error("a body polled before the drop was stored after it")
			}
			wantCredit(t, b, "after the in-flight body arrived", chainA, 0, -1)

			at(20 * time.Millisecond)
			if !b.fwe.store("fweone", parsed, *now) {
				t.Error("a body polled after the drop was refused")
			}
			wantCredit(t, b, "after a body polled after the drop", chainA, 62, 0)
		})
	}
}
