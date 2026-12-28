// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"sort"
	"strings"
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
	b, now, _ := newTestBalancerRegistry(t, yaml)
	return b, now
}

// newTestBalancerRegistry also returns the registry the balancer writes to.
func newTestBalancerRegistry(t *testing.T, yaml string) (*Balancer, *time.Time, *metrics.Registry) {
	t.Helper()
	reg := metrics.New()
	b := New(testConfig(t, yaml), slog.New(slog.NewTextHandler(io.Discard, nil)), reg)
	now := time.Unix(1_000_000, 0)
	b.now = func() time.Time { return now }
	return b, &now, reg
}

// observations sums the _count series of the histogram family name, by label values.
func observations(t *testing.T, reg *metrics.Registry, name string) map[string]float64 {
	return series(t, reg, name+"_count")
}

// sums is the _sum series of the histogram family name, by label values.
func sums(t *testing.T, reg *metrics.Registry, name string) map[string]float64 {
	return series(t, reg, name+"_sum")
}

func series(t *testing.T, reg *metrics.Registry, family string) map[string]float64 {
	t.Helper()
	var sb strings.Builder
	if err := reg.Write(&sb); err != nil {
		t.Fatal(err)
	}
	out := map[string]float64{}
	for line := range strings.SplitSeq(sb.String(), "\n") {
		if !strings.HasPrefix(line, family+"{") {
			continue
		}
		_, labels, ok := strings.Cut(line, "{")
		if !ok {
			continue
		}
		labels, value, ok := strings.Cut(labels, "}")
		if !ok {
			continue
		}
		var v float64
		if _, err := fmt.Sscanf(strings.TrimSpace(value), "%g", &v); err != nil {
			t.Fatalf("parse %q: %v", line, err)
		}
		out[labels] += v
	}
	return out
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
	b, now, reg := newTestBalancerRegistry(t, twoBackends)
	ask := Ask{PromptTokens: 100, NeedTokens: 200}
	for range 3 {
		acquire(t, b, ask)
	}
	// Queue timeout.
	if _, _, err := b.Acquire(context.Background(), ask); !errors.Is(err, ErrQueueTimeout) {
		t.Fatalf("got %v, want queue timeout", err)
	}
	// Client cancel removes the waiter. The queue's real timeout is widened first:
	// the cancel has to land while the request still waits.
	b.cfg.Queue.Timeout = config.Duration(5 * time.Second)
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error)
	go func() { _, _, err := b.Acquire(ctx, ask); errc <- err }()
	waitQueue(t, b, 1)
	*now = now.Add(2 * time.Second)
	cancel()
	if err := <-errc; !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want canceled", err)
	}
	waitQueue(t, b, 0)
	// Each wait that ended without a slot is one observation of its duration:
	// the canceled one waited the two seconds the clock moved.
	if got := observations(t, reg, "llm_router_queue_wait_seconds"); got[`reason="all_busy"`] != 2 {
		t.Fatalf("queue wait observations after a timeout and a cancel: %v, want 2 for all_busy", got)
	}
	if got := sums(t, reg, "llm_router_queue_wait_seconds"); math.Abs(got[`reason="all_busy"`]-2) > 1e-9 {
		t.Fatalf("queue wait seconds after a timeout and a cancel: %v, want 2 for all_busy", got)
	}
	// Queue full.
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
	// A refused request never queued, so it is not observed.
	if got := observations(t, reg, "llm_router_queue_wait_seconds"); got[`reason="all_busy"`] != 2 {
		t.Fatalf("queue wait observations after refused requests: %v, want 2 for all_busy", got)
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
    capacity: {observe_timeout: 30s, stale_after: 10s}
`)
	be := b.backends[0]
	snap := func(at time.Time, busy ...bool) {
		ctxs := []int{1_000_000, 200_000, 200_000, 200_000, 200_000}
		s := &snapshot{sentAt: at, gotAt: at}
		for i, c := range ctxs {
			s.slots = append(s.slots, slotInfo{ID: i, NCtx: c, IsProcessing: i < len(busy) && busy[i]})
		}
		b.mu.Lock()
		be.observe(s)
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
	if d := Decide([]View{v}, Request{PromptTokens: 300_000, NeedTokens: 300_000}, b.policy, nil); d.Action != Queue {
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

// A large prompt can stay invisible in /slots for seconds while llama-server
// tokenizes it. The lease must keep its slot until /slots shows one more busy
// slot, however long that takes (up to observe_timeout).
func TestSlowToAppearLeaseKeepsItsSlot(t *testing.T) {
	b, now := newTestBalancer(t, `
backends:
  - name: a
    url: http://backend-a.example:8080
    reserve_slots: 1
    capacity: {observe_timeout: 30s, stale_after: 10s}
  - name: b
    url: http://backend-b.example:8080
    reserve_slots: 1
    capacity: {observe_timeout: 30s, stale_after: 10s}
`)
	snap := func(be *backend, busy int) {
		s := &snapshot{sentAt: *now, gotAt: *now}
		for i := range 5 {
			s.slots = append(s.slots, slotInfo{ID: i, NCtx: 1_000_000, IsProcessing: i < busy})
		}
		b.mu.Lock()
		be.observe(s)
		b.mu.Unlock()
	}
	a, bb := b.backends[0], b.backends[1]
	// a: 3 busy (other clients), 2 free; b: idle.
	snap(a, 3)
	snap(bb, 0)
	small := Ask{PromptTokens: 1000, NeedTokens: 2000}
	r1 := acquire(t, b, Ask{PromptTokens: 800_000, NeedTokens: 800_000})
	if r1.Backend != "a" {
		t.Fatalf("r1 on %s, want a", r1.Backend)
	}
	// Polls well after the request was sent still show 3 busy: R1 is tokenizing.
	for _, step := range []time.Duration{600 * time.Millisecond, 2 * time.Second, 5 * time.Second} {
		*now = now.Add(step)
		snap(a, 3)
		snap(bb, 0)
		r2 := acquire(t, b, small)
		if r2.Backend != "b" || r2.Reason != ReasonSpill {
			t.Fatalf("after %v: r2 on %s/%s, want b/spill (a's last free slot is the reserve)", step, r2.Backend, r2.Reason)
		}
		r2.Release(false)
	}
	// R1 now takes its slot: 4 busy. a has only the reserve left, still spill.
	*now = now.Add(time.Second)
	snap(a, 4)
	r2 := acquire(t, b, small)
	if r2.Backend != "b" {
		t.Fatalf("r1 visible: r2 on %s, want b", r2.Backend)
	}
	r2.Release(false)
	// One of the other clients finishes: 3 busy including R1, a has room again.
	*now = now.Add(time.Second)
	snap(a, 3)
	r3 := acquire(t, b, small)
	if r3.Backend != "a" || r3.Reason != ReasonPreferred {
		t.Fatalf("after another finished: r3 on %s/%s, want a/preferred", r3.Backend, r3.Reason)
	}
	r3.Release(false)
	r1.Release(false)
}

// A lease that never shows (e.g. the backend queued it) stops counting after
// observe_timeout, and a finished earlier lease lowers the expected busy count
// of later ones so they are recognised when they appear.
func TestUnseenLeaseTimeoutAndRelease(t *testing.T) {
	b, now := newTestBalancer(t, `
backends:
  - name: a
    url: http://backend-a.example:8080
    capacity: {observe_timeout: 30s, stale_after: 10s}
`)
	be := b.backends[0]
	snap := func(busy int) {
		s := &snapshot{sentAt: *now, gotAt: *now}
		for i := range 4 {
			s.slots = append(s.slots, slotInfo{ID: i, NCtx: 1000, IsProcessing: i < busy})
		}
		b.mu.Lock()
		be.observe(s)
		b.mu.Unlock()
	}
	free := func() int {
		b.mu.Lock()
		defer b.mu.Unlock()
		return len(be.view(*now).Free)
	}
	snap(0)
	l1 := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	*now = now.Add(time.Millisecond)
	l2 := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	*now = now.Add(time.Second)
	snap(1) // only l1 visible
	if got := free(); got != 2 {
		t.Fatalf("free = %d, want 2 (1 busy + l2 unseen)", got)
	}
	l1.Release(false)
	*now = now.Add(time.Second)
	snap(1) // l1 gone, l2 visible: same busy count
	if got := free(); got != 3 {
		t.Fatalf("free = %d, want 3 (l2 recognised after l1 ended)", got)
	}
	l2.Release(false)
	l3 := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	*now = now.Add(time.Second)
	snap(0)
	if got := free(); got != 3 {
		t.Fatalf("free = %d, want 3 (l3 unseen)", got)
	}
	*now = now.Add(31 * time.Second)
	snap(0)
	if got := free(); got != 4 {
		t.Fatalf("free = %d, want 4 (l3 past observe_timeout)", got)
	}
	l3.Release(false)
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

func TestContextGauges(t *testing.T) {
	reg := metrics.New()
	b := New(testConfig(t, twoBackends), slog.New(slog.NewTextHandler(io.Discard, nil)), reg)
	be := b.backends[0]
	now := time.Unix(1_000_000, 0)
	b.now = func() time.Time { return now }

	// write renders the registry and returns family -> backend -> value.
	write := func() map[string]map[string]float64 {
		out := map[string]map[string]float64{}
		var text strings.Builder
		if err := reg.Write(&text); err != nil {
			t.Fatal(err)
		}
		for line := range strings.SplitSeq(text.String(), "\n") {
			fam, rest, ok := strings.Cut(line, " ")
			if !ok || !strings.HasPrefix(fam, "llm_router_backend_ctx") {
				continue
			}
			fam, labels, found := strings.Cut(fam, "{")
			backend := ""
			if found {
				_, backend, _ = strings.Cut(strings.Trim(labels, `}"`), "=")
				backend = strings.Trim(backend, `"`)
			}
			var v float64
			_, _ = fmt.Sscanf(rest, "%g", &v)
			if out[fam] == nil {
				out[fam] = map[string]float64{}
			}
			out[fam][backend] = v
		}
		return out
	}

	// Fresh snapshot: the deepest slot prompt and the largest window.
	be.observe(&snapshot{sentAt: now, gotAt: now, slots: []slotInfo{
		{ID: 0, NCtx: 1000000, NPromptTokens: 5000},
		{ID: 1, NCtx: 200000, NPromptTokens: 120000, IsProcessing: true},
	}})
	got := write()
	if got["llm_router_backend_ctx_in_use"]["big"] != 120000 || got["llm_router_backend_ctx_capacity"]["big"] != 1000000 {
		t.Fatalf("big gauges %v", got)
	}
	if got["llm_router_backend_ctx_in_use"]["small"] != 0 {
		t.Fatalf("small has no snapshot: %v", got)
	}

	// A stale snapshot reports zero rather than a number the router no longer sees.
	now = now.Add(10 * time.Minute)
	got = write()
	if got["llm_router_backend_ctx_in_use"]["big"] != 0 || got["llm_router_backend_ctx_capacity"]["big"] != 0 {
		t.Fatalf("stale gauges %v", got)
	}
}

// The uncached prompt estimate is the whole prompt for a new conversation and
// the growth since the last request for an existing one; a served request
// records its prompt size with the affinity entry.
func TestUncachedPromptEstimate(t *testing.T) {
	b, _ := newTestBalancer(t, `
long_prompt: {tokens: 16000}
backends:
  - name: slow
    url: http://backend-a.example:8080
    reserve_slots: 1
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
  - name: fast
    url: http://backend-b.example:8080
    reserve_slots: 1
    fast_prefill: true
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
`)
	ask := func(prompt int) Ask {
		return Ask{PromptTokens: prompt, NeedTokens: prompt, ConversationKey: "conv"}
	}
	uncached := func(a Ask) int {
		b.mu.Lock()
		defer b.mu.Unlock()
		return b.request(a, b.now()).UncachedTokens
	}
	if got := uncached(ask(100_000)); got != 100_000 {
		t.Fatalf("new conversation: uncached %d, want 100000", got)
	}
	// First request is routed to the fast backend by the long-prompt rule.
	l := acquire(t, b, ask(100_000))
	if l.Backend != "fast" || l.Reason != ReasonLongPrompt {
		t.Fatalf("first request: %s/%s, want fast/long_prompt", l.Backend, l.Reason)
	}
	l.Release(true)
	if got := uncached(ask(110_000)); got != 10_000 {
		t.Fatalf("continuation: uncached %d, want 10000", got)
	}
	// A small continuation stays with the cache (affinity, not long_prompt).
	l = acquire(t, b, ask(110_000))
	if l.Backend != "fast" || l.Reason != ReasonAffinity {
		t.Fatalf("continuation: %s/%s, want fast/affinity", l.Backend, l.Reason)
	}
	l.Release(true)
	// A big jump moves the conversation back to the fast backend.
	l = acquire(t, b, ask(200_000))
	if l.Reason != ReasonLongPrompt {
		t.Fatalf("big growth: %s/%s, want fast/long_prompt", l.Backend, l.Reason)
	}
	// A failed response does not update the entry: it stays at the last served
	// prompt (110000), so the estimate is the growth from there.
	l.Release(false)
	if got := uncached(ask(210_000)); got != 100_000 {
		t.Fatalf("after failed response: uncached %d, want 100000", got)
	}
	// A shrinking prompt does not shrink the stored estimate (same backend:
	// keep the max), so a following request estimates no uncached work.
	l = acquire(t, b, ask(50_000))
	l.Release(true)
	if got := uncached(ask(60_000)); got != 0 {
		t.Fatalf("after shrink: uncached %d, want 0", got)
	}
}

// Parallel requests of one conversation release out of order; the stored
// prompt estimate must not go backwards (it would overstate the next
// request's uncached work and could move the conversation for nothing).
func TestOutOfOrderReleasesKeepMaxPrompt(t *testing.T) {
	b, _ := newTestBalancer(t, `
backends:
  - name: fast
    url: http://backend-a.example:8080
    reserve_slots: 1
    fast_prefill: true
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
`)
	ask := func(prompt int) Ask { return Ask{PromptTokens: prompt, NeedTokens: prompt, ConversationKey: "conv"} }
	l1 := acquire(t, b, ask(100_000))
	l2 := acquire(t, b, ask(120_000))
	l2.Release(true)
	l1.Release(true)
	b.mu.Lock()
	got := b.request(ask(130_000), b.now()).UncachedTokens
	b.mu.Unlock()
	if got != 10_000 {
		t.Fatalf("uncached after out-of-order releases %d, want 10000", got)
	}
}

// max_busy_slots: a backend with that many slots busy takes no new conversation
// while another backend has room; one slot busy on the snapshot and one
// request the snapshot cannot show yet both count.
func TestMaxBusySlotsSpills(t *testing.T) {
	b, now := newTestBalancer(t, `
backends:
  - name: a
    url: http://backend-a.example:8080
    max_busy_slots: 2
    capacity: {observe_timeout: 30s, stale_after: 10s}
  - name: b
    url: http://backend-b.example:8080
    capacity: {observe_timeout: 30s, stale_after: 10s}
`)
	observe := func(be *backend, busy int) {
		s := &snapshot{sentAt: *now, gotAt: *now}
		for i := range 4 {
			s.slots = append(s.slots, slotInfo{ID: i, NCtx: 1000, IsProcessing: i < busy})
		}
		b.mu.Lock()
		be.observe(s)
		b.mu.Unlock()
	}
	observe(b.backends[0], 1)
	observe(b.backends[1], 0)
	first := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	if first.Backend != "a" || first.Reason != ReasonPreferred {
		t.Fatalf("first: %s/%s, want a/preferred", first.Backend, first.Reason)
	}
	*now = now.Add(time.Millisecond)
	// One slot busy and one request in flight the snapshot cannot show yet: the cap of two is reached.
	second := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	if second.Backend != "b" || second.Reason != ReasonSpill {
		t.Fatalf("second: %s/%s, want b/spill", second.Backend, second.Reason)
	}
	second.Release(false)
	first.Release(false)
}

// Without a slots snapshot the router's own in-flight requests are the busy
// count: a cap of two sends the third request to the next backend.
func TestMaxBusySlotsWithoutSnapshot(t *testing.T) {
	b, _ := newTestBalancer(t, `
backends:
  - name: a
    url: http://backend-a.example:8080
    max_busy_slots: 2
    capacity: {disable_poll: true, fallback_slots: 4, fallback_slot_ctx: 1000}
  - name: b
    url: http://backend-b.example:8080
    capacity: {disable_poll: true, fallback_slots: 4, fallback_slot_ctx: 1000}
`)
	ask := Ask{PromptTokens: 10, NeedTokens: 10}
	for i := range 2 {
		l := acquire(t, b, ask)
		if l.Backend != "a" {
			t.Fatalf("request %d: %s/%s, want a", i+1, l.Backend, l.Reason)
		}
	}
	third := acquire(t, b, ask)
	if third.Backend != "b" || third.Reason != ReasonSpill {
		t.Fatalf("third: %s/%s, want b/spill", third.Backend, third.Reason)
	}
}

// A request the snapshot already shows as a busy slot is not counted twice:
// with a cap of three the third request still lands on the backend after two
// grants that the snapshot shows, and the fourth does not.
func TestMaxBusySlotsSeenLeasesCountedOnce(t *testing.T) {
	b, now := newTestBalancer(t, `
backends:
  - name: a
    url: http://backend-a.example:8080
    max_busy_slots: 3
    capacity: {observe_timeout: 30s, stale_after: 10s}
  - name: b
    url: http://backend-b.example:8080
    capacity: {observe_timeout: 30s, stale_after: 10s}
`)
	// the snapshot shows every grant so far as a processing slot of a
	show := func(busy int) {
		s := &snapshot{sentAt: *now, gotAt: *now}
		for i := range 4 {
			s.slots = append(s.slots, slotInfo{ID: i, NCtx: 1000, IsProcessing: i < busy})
		}
		b.mu.Lock()
		b.backends[0].observe(s)
		b.backends[1].observe(&snapshot{sentAt: *now, gotAt: *now, slots: []slotInfo{{ID: 0, NCtx: 1000}}})
		b.mu.Unlock()
	}
	ask := Ask{PromptTokens: 10, NeedTokens: 10}
	show(0)
	for i := range 3 {
		l := acquire(t, b, ask)
		if l.Backend != "a" {
			t.Fatalf("request %d: %s/%s, want a: a seen lease was counted twice", i+1, l.Backend, l.Reason)
		}
		*now = now.Add(time.Second)
		show(i + 1)
	}
	fourth := acquire(t, b, ask)
	if fourth.Backend != "b" || fourth.Reason != ReasonSpill {
		t.Fatalf("fourth: %s/%s, want b/spill with three busy", fourth.Backend, fourth.Reason)
	}
}

// scoredBackends: two equal backends, so the queue scorer's tie-break is the
// preference order and a single busy slot flips the score.
const scoredBackends = `
queue: {max_size: 3, timeout: 200ms}
placement: {scorers: {queue: 1}}
backends:
  - name: big
    url: http://backend-a.example:8080
    reserve_slots: 1
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
  - name: small
    url: http://backend-b.example:8080
    reserve_slots: 1
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
`

func TestPlacementDefaultsToFirstFit(t *testing.T) {
	// Without a placement section the router keeps its exact
	// preference-order behaviour: no scorers, no signal source.
	b, _ := newTestBalancer(t, twoBackends)
	if b.policy.Scorers != nil || b.signals != nil {
		t.Fatalf("no placement section: scorers=%v signals=%v, want both nil", b.policy.Scorers, b.signals)
	}
	ask := Ask{PromptTokens: 100, NeedTokens: 200}
	first := acquire(t, b, ask)
	second := acquire(t, b, ask)
	third := acquire(t, b, ask)
	if got := first.Backend + "/" + first.Reason; got != "big/preferred" {
		t.Fatalf("first: %s, want big/preferred", got)
	}
	if got := second.Backend + "/" + second.Reason; got != "big/preferred" {
		t.Fatalf("second: %s, want big/preferred", got)
	}
	if got := third.Backend + "/" + third.Reason; got != "small/spill" {
		t.Fatalf("third: %s, want small/spill", got)
	}
}

func TestPlacementScoredRouting(t *testing.T) {
	b, _ := newTestBalancer(t, scoredBackends)
	ask := Ask{PromptTokens: 100, NeedTokens: 200}

	// Both idle: the tie keeps the preference order, reported as scored.
	first := acquire(t, b, ask)
	if got := first.Backend + "/" + first.Reason; got != "big/scored" {
		t.Fatalf("first: %s, want big/scored", got)
	}
	// One busy slot at big: the idle backend scores better.
	second := acquire(t, b, ask)
	if got := second.Backend + "/" + second.Reason; got != "small/scored" {
		t.Fatalf("second: %s, want small/scored", got)
	}
	// One busy each: the tie keeps the preference order again.
	third := acquire(t, b, ask)
	if got := third.Backend + "/" + third.Reason; got != "big/scored" {
		t.Fatalf("third: %s, want big/scored", got)
	}
	// Two busy at big, one at small: small still scores better (0.5 vs 0.25)
	// and takes the request.
	fourth := acquire(t, b, ask)
	if got := fourth.Backend + "/" + fourth.Reason; got != "small/scored" {
		t.Fatalf("fourth: %s, want small/scored", got)
	}
	// Nothing fits a new conversation any more: the queue, as without scorers.
	done := make(chan *Lease)
	go func() { done <- acquire(t, b, ask) }()
	waitQueue(t, b, 1)
	first.Release(true)
	l := <-done
	if l.Backend != "big" {
		t.Fatalf("queued request went to %s, want big", l.Backend)
	}
}

func TestPlacementAffinityMargin(t *testing.T) {
	b, _ := newTestBalancer(t, scoredBackends)
	ask := Ask{PromptTokens: 100, NeedTokens: 200, ConversationKey: "conv"}

	// The first request settles the conversation on big.
	l := acquire(t, b, ask)
	l.Release(true)
	again := acquire(t, b, ask)
	if got := again.Backend + "/" + again.Reason; got != "big/affinity" {
		t.Fatalf("continuation: %s, want big/affinity", got)
	}
	again.Release(true)

	// Load big past the margin: two busy slots score 0.25 against an idle
	// small at 0.75, far beyond the default margin, so the request leaves
	// the cache behind and the decision is a scored one.
	hold := acquire(t, b, ask)
	moved := acquire(t, b, ask)
	if got := moved.Backend + "/" + moved.Reason; got != "small/scored" {
		t.Fatalf("loaded: %s, want small/scored", got)
	}
	hold.Release(false)
}

func TestLeaseRecordTimingFeedsSignals(t *testing.T) {
	b, _ := newTestBalancer(t, scoredBackends)
	l := acquire(t, b, Ask{PromptTokens: 2000, NeedTokens: 3000})
	l.Queued = 2 * time.Second
	l.RecordTiming(12*time.Second, 25)
	l.Release(true)

	views := b.views(b.now())
	sig := b.signals.Signals(views, Request{})
	want := 2000.0 / 10.0
	if math.Abs(sig["big"].PrefillTokS-want) > 1e-9 {
		t.Fatalf("prefill rate %v, want %v", sig["big"].PrefillTokS, want)
	}
	if sig["big"].DecodeTokS != 25 {
		t.Fatalf("decode rate %v, want 25", sig["big"].DecodeTokS)
	}

	// A passthrough lease takes no slot and teaches nothing.
	p := acquire(t, b, Ask{PromptTokens: 2000, NeedTokens: 3000, Passthrough: true})
	p.RecordTiming(5*time.Second, 5)
	p.Release(true)
	sig = b.signals.Signals(b.views(b.now()), Request{})
	if math.Abs(sig["big"].PrefillTokS-want) > 1e-9 || sig["big"].DecodeTokS != 25 {
		t.Fatalf("passthrough taught: %+v", sig["big"])
	}
}

// RecordTiming learns prefill throughput only on uncredited requests whose
// prompt is at least MinPrefillTokens (1024): smaller prompts and credited
// affinity continuations (where affinity cannot distinguish a warm hit from a
// slot eviction) leave PrefillTokS untouched.
func TestLeaseRecordTimingSkipsSmallAndCreditedPrompts(t *testing.T) {
	b, _ := newTestBalancer(t, scoredBackends)
	// Below MinPrefillTokens (1023): teaches decode only, prefill stays 0.
	small := acquire(t, b, Ask{PromptTokens: MinPrefillTokens - 1, NeedTokens: 2000})
	small.RecordTiming(time.Second, 20)
	small.Release(true)
	sig := b.signals.Signals(b.views(b.now()), Request{})
	if sig["big"].PrefillTokS != 0 {
		t.Fatalf("prompt below MinPrefillTokens taught prefill rate %v, want 0", sig["big"].PrefillTokS)
	}

	// ttft <= Queued (including ttft == 0): must not divide by zero or negative time.
	zeroTTFT := acquire(t, b, Ask{PromptTokens: 2000, NeedTokens: 3000})
	zeroTTFT.RecordTiming(0, 20)
	zeroTTFT.Queued = 5 * time.Second
	zeroTTFT.RecordTiming(5*time.Second, 20)
	zeroTTFT.Release(true)
	sig = b.signals.Signals(b.views(b.now()), Request{})
	if sig["big"].PrefillTokS != 0 {
		t.Fatalf("ttft <= Queued taught prefill rate %v, want 0", sig["big"].PrefillTokS)
	}

	// Exact MinPrefillTokens (1024) uncredited: teaches 1024 / 10.24s = 100 tok/s.
	first := acquire(t, b, Ask{PromptTokens: 20000, NeedTokens: 21000, ConversationKey: "conv-1"})
	first.RecordTiming(200*time.Second, 20)
	first.Release(true)
	sig = b.signals.Signals(b.views(b.now()), Request{})
	if math.Abs(sig["big"].PrefillTokS-100) > 1e-9 {
		t.Fatalf("prefill rate after 20k uncredited turn = %v, want 100", sig["big"].PrefillTokS)
	}

	// Credited affinity continuation (even with >1024 growth): Credit > 0 skips
	// fallback prefill learning so neither a cache hit nor an evicted slot skews EWMA.
	cont := acquire(t, b, Ask{PromptTokens: 25000, NeedTokens: 26000, ConversationKey: "conv-1"})
	if cont.Credit != 20000 {
		t.Fatalf("continuation credit = %d, want 20000", cont.Credit)
	}
	cont.RecordTiming(50*time.Millisecond, 20)
	cont.Release(true)
	sig = b.signals.Signals(b.views(b.now()), Request{})
	if math.Abs(sig["big"].PrefillTokS-100) > 1e-9 {
		t.Fatalf("credited continuation altered prefill rate to %v, want 100", sig["big"].PrefillTokS)
	}

	// RecordRates folds direct engine timings and ignores zero components and passthrough.
	direct := acquire(t, b, Ask{PromptTokens: 500, NeedTokens: 1000})
	direct.RecordRates(200, 0)
	direct.Release(true)
	sig = b.signals.Signals(b.views(b.now()), Request{})
	if math.Abs(sig["big"].PrefillTokS-125) > 1e-9 {
		t.Fatalf("prefill rate after RecordRates(200, 0) = %v, want 125", sig["big"].PrefillTokS)
	}
	pass := acquire(t, b, Ask{Passthrough: true})
	pass.RecordRates(5000, 500)
	pass.Release(true)
	sig = b.signals.Signals(b.views(b.now()), Request{})
	if math.Abs(sig["big"].PrefillTokS-125) > 1e-9 {
		t.Fatalf("passthrough RecordRates altered prefill rate to %v, want 125", sig["big"].PrefillTokS)
	}
}

func TestSeedRatesScoreFromColdStart(t *testing.T) {
	raw := `
placement:
  scorers:
    latency: 2
    queue: 1
backends:
  - name: fast
    url: http://fast.example
    reserve_slots: 1
    seed_prefill_tok_per_s: 935
    seed_decode_tok_per_s: 62
    capacity: {disable_poll: true, fallback_slots: 5, fallback_slot_ctx: 1048576}
  - name: slow
    url: http://slow.example
    reserve_slots: 1
    seed_prefill_tok_per_s: 73
    seed_decode_tok_per_s: 17.5
    capacity: {disable_poll: true, fallback_slots: 5, fallback_slot_ctx: 1048576}
`
	b, _ := newTestBalancer(t, raw)
	// Hold 3 slots on fast (leaving 1 non-reserved + 1 reserved = 2 free, 3 busy) while slow is idle.
	var held []*Lease
	for range 3 {
		held = append(held, acquire(t, b, Ask{PromptTokens: 1000, NeedTokens: 2000}))
	}
	defer func() {
		for _, h := range held {
			h.Release(false)
		}
	}()

	// Before any response has completed, seed rates let a 150k uncached prompt pick fast over idle slow.
	big := acquire(t, b, Ask{PromptTokens: 150000, NeedTokens: 158192})
	if big.Backend != "fast" {
		big.Release(false)
		t.Fatalf("150k prompt routed to %s with fast at 3/4 busy, want fast", big.Backend)
	}
	// A cache-blind wall-clock RecordTiming (e.g. a warm /v1/messages stream with Credit == 0
	// right after a router restart) must NOT overwrite seed_prefill_tok_per_s on a seeded backend;
	// only engine-reported RecordRates updates it.
	big.RecordTiming(10*time.Millisecond, 60)
	big.Release(true)
	sig := b.signals.Signals(b.views(b.now()), Request{})
	if math.Abs(sig["fast"].PrefillTokS-935) > 1e-9 {
		t.Fatalf("wall-clock RecordTiming overwrote seeded prefill rate to %v, want 935", sig["fast"].PrefillTokS)
	}
}

// The expected answer length starts at placement.expected_output_tokens and
// follows the answers leases report; a passthrough lease teaches nothing.
// Requests carry the current figure for the latency scorer to cap.
func TestAnswerLengthAverage(t *testing.T) {
	b, _ := newTestBalancer(t, scoredBackends)
	if got := b.request(Ask{PromptTokens: 100, NeedTokens: 200}, b.now()).ExpectedOutputTokens; got != 512 {
		t.Fatalf("seeded expected length %d, want 512", got)
	}
	l := acquire(t, b, Ask{PromptTokens: 100, NeedTokens: 200})
	l.RecordAnswer(1512)
	l.Release(true)
	// One answer moves the average a tenth of the way: 512 + (1512-512)/10.
	if got := b.request(Ask{PromptTokens: 100, NeedTokens: 200}, b.now()).ExpectedOutputTokens; got != 612 {
		t.Fatalf("expected length after one answer %d, want 612", got)
	}
	p := acquire(t, b, Ask{Passthrough: true})
	p.RecordAnswer(100_000)
	p.Release(true)
	if got := b.Status().ExpectedOutputTokens; got != 612 {
		t.Fatalf("expected length after a passthrough answer %d, want 612 (unchanged)", got)
	}
}
