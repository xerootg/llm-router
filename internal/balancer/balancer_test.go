// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"sort"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/metrics"
)

func testConfig(t *testing.T, yaml string) *config.Config {
	t.Helper()
	cfg, err := config.Parse([]byte(yaml), func(string) string { return "" }, nil)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

const twoBackends = `
queue: {max_size: 3, timeout: 200ms}
backends:
  - name: big
    url: http://backend-a.example:8080
    reserve_slots: 1
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
  - name: small
    url: http://backend-b.example:8080
    reserve_slots: 1
    capacity: {fallback_slots: 2, fallback_slot_ctx: 200000}
`

func newTestBalancer(t *testing.T, yaml string) (*Balancer, *time.Time) {
	t.Helper()
	b := New(testConfig(t, yaml), slog.New(slog.NewTextHandler(io.Discard, nil)), metrics.New())
	now := time.Unix(1_000_000, 0)
	b.now = func() time.Time { return now }
	return b, &now
}

func acquire(t *testing.T, b *Balancer, a Ask) *Lease {
	t.Helper()
	l, _, err := b.Acquire(context.Background(), a)
	if err != nil {
		t.Fatalf("acquire: %v", err)
	}
	return l
}

// The fallback (no /slots) behaves like HAProxy "balance first" with
// maxconn = slots - reserve: big takes 2, then small takes 1, then the queue.
func TestFallbackSpillAndQueue(t *testing.T) {
	b, _ := newTestBalancer(t, twoBackends)
	ask := Ask{PromptTokens: 100, NeedTokens: 200}
	var got []string
	var leases []*Lease
	for range 3 {
		l := acquire(t, b, ask)
		got = append(got, l.Backend+"/"+l.Reason)
		leases = append(leases, l)
	}
	want := []string{"big/preferred", "big/preferred", "small/spill"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("routing %v, want %v", got, want)
		}
	}

	// The fourth waits; releasing a big lease hands it that slot.
	done := make(chan *Lease)
	go func() { done <- acquire(t, b, ask) }()
	waitQueue(t, b, 1)
	leases[0].Release(true)
	l := <-done
	if l.Backend != "big" {
		t.Fatalf("queued request went to %s, want big", l.Backend)
	}
}

func waitQueue(t *testing.T, b *Balancer, n int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		b.mu.Lock()
		got := len(b.waiters)
		b.mu.Unlock()
		if got == n {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("queue never reached %d", n)
}

func TestQueuePriorityFirstFIFO(t *testing.T) {
	b, _ := newTestBalancer(t, `
queue: {max_size: 10, timeout: 5s}
backends:
  - name: only
    url: http://backend-a.example:8080
    capacity: {fallback_slots: 1}
`)
	hold := acquire(t, b, Ask{PromptTokens: 1, NeedTokens: 1})
	// Mark down so even priority requests queue, then enqueue in a known order.
	b.mu.Lock()
	b.backends[0].hyst.Healthy = false
	b.mu.Unlock()
	hold.Release(true)

	type served struct {
		name string
		id   uint64
	}
	order := make(chan served, 4)
	enqueue := func(name string, prio bool, depth int) {
		go func() {
			l, _, err := b.Acquire(context.Background(), Ask{PromptTokens: 1, NeedTokens: 1, Priority: prio})
			if err != nil {
				order <- served{name: "err:" + err.Error()}
				return
			}
			order <- served{name, l.id}
			l.Release(true)
		}()
		waitQueue(t, b, depth)
	}
	enqueue("n1", false, 1)
	enqueue("n2", false, 2)
	enqueue("p1", true, 3)
	enqueue("p2", true, 4)

	b.mu.Lock()
	var names []bool
	for _, w := range b.waiters {
		names = append(names, w.ask.Priority)
	}
	b.backends[0].hyst.Healthy = true
	b.dispatchLocked()
	b.mu.Unlock()
	if want := []bool{true, true, false, false}; len(names) != 4 || names[0] != want[0] || names[1] != want[1] || names[2] != want[2] {
		t.Fatalf("queue order (priority flags) %v, want %v", names, want)
	}
	var all []served
	for range 4 {
		all = append(all, <-order)
	}
	// Grant order is the lease sequence, not the order goroutines report in.
	sort.Slice(all, func(i, j int) bool { return all[i].id < all[j].id })
	var got []string
	for _, s := range all {
		got = append(got, s.name)
	}
	want := []string{"p1", "p2", "n1", "n2"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("served %v, want %v", got, want)
		}
	}
}

func TestQueueLimits(t *testing.T) {
	b, _ := newTestBalancer(t, twoBackends)
	ask := Ask{PromptTokens: 100, NeedTokens: 200}
	for range 3 {
		acquire(t, b, ask)
	}
	// Queue timeout.
	if _, _, err := b.Acquire(context.Background(), ask); !errors.Is(err, ErrQueueTimeout) {
		t.Fatalf("got %v, want queue timeout", err)
	}
	// Client cancel removes the waiter.
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error)
	go func() { _, _, err := b.Acquire(ctx, ask); errc <- err }()
	waitQueue(t, b, 1)
	cancel()
	if err := <-errc; !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want canceled", err)
	}
	waitQueue(t, b, 0)
	// Queue full.
	b.cfg.Queue.Timeout = config.Duration(5 * time.Second)
	for i := range 3 {
		go func() { _, _, _ = b.Acquire(ctx2(t), ask) }()
		waitQueue(t, b, i+1)
	}
	if _, _, err := b.Acquire(context.Background(), ask); !errors.Is(err, ErrQueueFull) {
		t.Fatalf("got %v, want queue full", err)
	}
	// Too large for every backend.
	if _, _, err := b.Acquire(context.Background(), Ask{PromptTokens: 2_000_000, NeedTokens: 2_000_000}); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("got %v, want too large", err)
	}
}

func ctx2(t *testing.T) context.Context {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	return ctx
}

func TestSlotsViewCountsUnseenRequests(t *testing.T) {
	b, now := newTestBalancer(t, `
backends:
  - name: a
    url: http://backend-a.example:8080
    reserve_slots: 1
    capacity: {observe_grace: 500ms, stale_after: 10s}
`)
	be := b.backends[0]
	snap := func(at time.Time, busy ...bool) {
		ctxs := []int{1_000_000, 200_000, 200_000, 200_000, 200_000}
		s := &snapshot{sentAt: at, gotAt: at}
		for i, c := range ctxs {
			s.slots = append(s.slots, slotInfo{ID: i, NCtx: c, IsProcessing: i < len(busy) && busy[i]})
		}
		b.mu.Lock()
		be.snap = s
		b.mu.Unlock()
	}
	snap(*now)
	big := Ask{PromptTokens: 300_000, NeedTokens: 300_000}
	l := acquire(t, b, big)
	if l.Backend != "a" {
		t.Fatal("want a")
	}
	// Not yet visible in /slots: the 1M slot is assumed taken, so a second
	// large request must wait even though the snapshot shows it free.
	b.mu.Lock()
	v := be.view(*now)
	b.mu.Unlock()
	if len(v.Free) != 4 || v.Free[3] != 200_000 {
		t.Fatalf("free after unseen lease: %v", v.Free)
	}
	if d := Decide([]View{v}, Request{PromptTokens: 300_000, NeedTokens: 300_000}, b.policy); d.Action != Queue {
		t.Fatalf("second large request: %v, want queue", d.Action)
	}
	// A later poll shows the slot busy; the lease is no longer double counted.
	*now = now.Add(2 * time.Second)
	snap(*now, true)
	b.mu.Lock()
	v = be.view(*now)
	b.mu.Unlock()
	if len(v.Free) != 4 {
		t.Fatalf("free after visible lease: %v", v.Free)
	}
	// A stale snapshot falls back to configured slots minus in-flight.
	*now = now.Add(time.Minute)
	b.mu.Lock()
	v = be.view(*now)
	mode := be.mode(*now)
	b.mu.Unlock()
	if mode != "fallback" || len(v.Free) != 0 {
		t.Fatalf("stale: mode %s free %v, want fallback with 0 (1 slot, 1 lease)", mode, v.Free)
	}
	l.Release(true)
}

func TestAffinityRecordedOnSuccess(t *testing.T) {
	b, _ := newTestBalancer(t, twoBackends)
	ask := Ask{PromptTokens: 100, NeedTokens: 200, ConversationKey: "conv"}
	a := acquire(t, b, Ask{PromptTokens: 100, NeedTokens: 200})
	c := acquire(t, b, Ask{PromptTokens: 100, NeedTokens: 200})
	l := acquire(t, b, ask) // spills to small
	if l.Backend != "small" {
		t.Fatalf("want spill to small, got %s", l.Backend)
	}
	l.Release(true)
	a.Release(true)
	c.Release(true)
	// big is free again, but the conversation stays where its cache is.
	l = acquire(t, b, ask)
	if l.Backend != "small" || l.Reason != ReasonAffinity {
		t.Fatalf("got %s/%s, want small/affinity", l.Backend, l.Reason)
	}
	l.Release(false)
	// A failed response does not move the affinity.
	other := acquire(t, b, Ask{PromptTokens: 100, NeedTokens: 200, ConversationKey: "fresh"})
	other.Release(false)
	l = acquire(t, b, Ask{PromptTokens: 100, NeedTokens: 200, ConversationKey: "fresh"})
	if l.Reason != ReasonPreferred {
		t.Fatalf("failed response recorded affinity: %s", l.Reason)
	}
}
