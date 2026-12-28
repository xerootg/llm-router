// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"testing"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

const (
	k200 = 200_000
	m1   = 1_000_000
)

func slots(n, ctx int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = ctx
	}
	return s
}

func TestDecide(t *testing.T) {
	// "big": five 1M slots, one reserved. "small": one 1M and four 200k slots, one reserved.
	big := func(free int) View {
		return View{Name: "big", Healthy: true, Free: slots(free, m1), Reserve: 1, MaxCtx: m1}
	}
	small := func(free ...int) View {
		return View{Name: "small", Healthy: true, Free: free, Reserve: 1, MaxCtx: m1}
	}
	down := func(v View) View { v.Healthy = false; return v }
	fast := func(v View) View { v.FastPrefill = true; return v }
	capped := func(v View, busy, max int) View { v.BusySlots = busy; v.MaxBusySlots = max; return v }
	pol := Policy{RejectSlack: 1.25, AllowDowngrade: true, LongPromptTokens: 16_000}

	tests := []struct {
		name   string
		views  []View
		req    Request
		pol    *Policy
		action Action
		pick   string
		reason string
	}{
		{"preferred has room", []View{big(5), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Route, "big", ReasonPreferred},
		{"preferred keeps last free slot for priority: spill", []View{big(1), small(k200, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Route, "small", ReasonSpill},
		{"two free on preferred: still room", []View{big(2), small(k200, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Route, "big", ReasonPreferred},
		{"max_busy_slots reached on preferred: spill", []View{capped(big(5), 1, 1), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Route, "small", ReasonSpill},
		{"max_busy_slots not reached: preferred", []View{capped(big(5), 1, 2), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Route, "big", ReasonPreferred},
		{"max_busy_slots 0: no cap", []View{capped(big(5), 9, 0), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Route, "big", ReasonPreferred},
		{"a conversation on the capped backend keeps its place", []View{capped(big(5), 1, 1), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "big"},
			nil, Route, "big", ReasonAffinity},
		{"max_busy_slots does not hold back priority clients", []View{capped(big(5), 1, 1), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Priority: true},
			nil, Route, "big", ReasonPriority},
		{"every backend at max_busy_slots: queue", []View{capped(big(5), 1, 1), capped(small(m1, k200), 2, 2)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Queue, "", ReasonAllBusy},
		{"every backend at max_busy_slots: a conversation still goes to its own backend", []View{capped(big(5), 1, 1), capped(small(m1, k200), 2, 2)}, Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "big"},
			&Policy{RejectSlack: 1.25}, Route, "big", ReasonAffinity},
		{"max_busy_slots keeps a long prompt off the capped fast backend", []View{small(m1, k200), capped(fast(big(5)), 1, 1)}, Request{PromptTokens: 100_000, NeedTokens: 110_000, UncachedTokens: 100_000},
			nil, Route, "small", ReasonPreferred},
		{"preferred down: failover", []View{down(big(5)), small(k200, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Route, "small", ReasonFailover},
		{"all full: queue", []View{big(1), small(k200)}, Request{PromptTokens: 1000, NeedTokens: 9000},
			nil, Queue, "", ReasonAllBusy},
		{"none healthy: queue", []View{down(big(5)), down(small(k200, k200))}, Request{PromptTokens: 10, NeedTokens: 20},
			nil, Queue, "", ReasonNoHealthy},
		{"size: only the 1M slot of small fits", []View{big(1), small(k200, k200, m1)}, Request{PromptTokens: 300_000, NeedTokens: 310_000},
			nil, Route, "small", ReasonSpill},
		{"size: small has only 200k slots free: queue", []View{big(1), small(k200, k200, k200)}, Request{PromptTokens: 300_000, NeedTokens: 310_000},
			nil, Queue, "", ReasonAllBusy},
		{"size: need clamped to the largest slot", []View{big(5), small(m1)}, Request{PromptTokens: 900_000, NeedTokens: 1_200_000},
			nil, Route, "big", ReasonPreferred},
		{"too large for every backend: reject", []View{big(5), small(m1)}, Request{PromptTokens: 1_300_000, NeedTokens: 1_300_000},
			nil, Reject, "", ReasonTooLarge},
		{"priority within reject slack: routed, not queued forever", []View{big(5), small(m1)}, Request{PromptTokens: 1_100_000, NeedTokens: 1_100_000, Priority: true},
			nil, Route, "big", ReasonPriority},
		{"priority within reject slack, only the largest backend can hold it", []View{{Name: "tiny", Healthy: true, Free: slots(2, k200), MaxCtx: k200}, big(5)}, Request{PromptTokens: 1_100_000, NeedTokens: 1_100_000, Priority: true},
			nil, Route, "big", ReasonPriority},
		{"within reject slack: queue-able, routed", []View{big(5), small(m1)}, Request{PromptTokens: 1_100_000, NeedTokens: 1_100_000},
			nil, Route, "big", ReasonPreferred},
		{"too large checked against down backends too", []View{down(big(5)), {Name: "s", Healthy: true, Free: slots(4, k200), Reserve: 1, MaxCtx: k200}},
			Request{PromptTokens: 500_000, NeedTokens: 500_000}, nil, Queue, "", ReasonAllBusy},
		{"unknown slot size never rejects", []View{{Name: "x", Healthy: true, Free: []int{0, 0}, MaxCtx: 0}}, Request{PromptTokens: 9_000_000, NeedTokens: 9_000_000},
			nil, Route, "x", ReasonPreferred},
		{"priority goes to preferred even when full", []View{big(0), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Priority: true},
			nil, Route, "big", ReasonPriority},
		{"priority never spills, ignores affinity", []View{big(1), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Priority: true, Affinity: "small"},
			nil, Route, "big", ReasonPriority},
		{"priority fails over when preferred is down", []View{down(big(5)), small()}, Request{PromptTokens: 1000, NeedTokens: 9000, Priority: true},
			nil, Route, "small", ReasonPriority},
		{"priority: skip a backend too small to hold the prompt", []View{{Name: "tiny", Healthy: true, Free: slots(4, 8000), MaxCtx: 8000}, big(0)},
			Request{PromptTokens: 50_000, NeedTokens: 60_000, Priority: true}, nil, Route, "big", ReasonPriority},
		{"affinity keeps a conversation on the less preferred backend", []View{big(5), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "small"},
			nil, Route, "small", ReasonAffinity},
		{"affinity without downgrade prefers the better backend", []View{big(5), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "small"},
			&Policy{RejectSlack: 1.25}, Route, "big", ReasonPreferred},
		{"affinity without downgrade still used when the better one is full", []View{big(1), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "small"},
			&Policy{RejectSlack: 1.25}, Route, "small", ReasonAffinity},
		{"affinity backend full: normal order", []View{big(5), small(k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "small"},
			nil, Route, "big", ReasonPreferred},
		{"affinity backend down: normal order", []View{big(5), down(small(m1, k200))}, Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "small"},
			nil, Route, "big", ReasonPreferred},
		{"affinity slot too small: normal order", []View{big(5), small(k200, k200)}, Request{PromptTokens: 300_000, NeedTokens: 300_000, Affinity: "small"},
			nil, Route, "big", ReasonPreferred},
		{"router max_inflight reached: spill", []View{{Name: "big", Healthy: true, Free: slots(5, m1), Reserve: 1, MaxCtx: m1, AtCap: true}, small(m1, k200)},
			Request{PromptTokens: 1000, NeedTokens: 9000}, nil, Route, "small", ReasonSpill},
		{"excluded after connect failure: next backend", []View{big(5), small(m1, k200)}, Request{PromptTokens: 1000, NeedTokens: 9000, Exclude: map[string]bool{"big": true}},
			nil, Route, "small", ReasonFailover},
		{"every healthy backend excluded: reject", []View{big(5), down(small(m1))}, Request{PromptTokens: 1000, NeedTokens: 9000, Exclude: map[string]bool{"big": true}},
			nil, Reject, "", ReasonUnreachable},
		{"zero reserve uses the last slot", []View{{Name: "a", Healthy: true, Free: []int{4096}, MaxCtx: 4096}}, Request{PromptTokens: 100, NeedTokens: 200},
			nil, Route, "a", ReasonPreferred},
		// Long-prompt routing: the fast-prefill backend is the second choice and the
		// conversation's cache sits on the first one.
		{"long prompt prefers the fast prefill backend over affinity", []View{small(m1, k200), fast(big(5))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 90_000},
			nil, Route, "big", ReasonLongPrompt},
		{"long prompt without affinity goes to the fast prefill backend", []View{small(m1, k200), fast(big(5))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, UncachedTokens: 100_000},
			nil, Route, "big", ReasonLongPrompt},
		{"small continuation keeps affinity", []View{small(m1, k200), fast(big(5))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 2_000},
			nil, Route, "small", ReasonAffinity},
		{"uncached below the threshold keeps affinity", []View{small(m1, k200), fast(big(5))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 15_999},
			nil, Route, "small", ReasonAffinity},
		{"fast prefill backend full: affinity wins", []View{small(m1, k200), fast(big(0))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 90_000},
			nil, Route, "small", ReasonAffinity},
		{"fast prefill slot too small for the request: normal order", []View{small(m1, k200), fast(big(0))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, UncachedTokens: 100_000},
			nil, Route, "small", ReasonPreferred},
		{"fast prefill backend down: normal order", []View{small(m1, k200), down(fast(big(5)))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 90_000},
			nil, Route, "small", ReasonAffinity},
		{"threshold 0: rule off", []View{small(m1, k200), fast(big(5))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 90_000},
			&Policy{RejectSlack: 1.25, AllowDowngrade: true}, Route, "small", ReasonAffinity},
		{"long prompt does not move priority clients", []View{small(m1, k200), fast(big(5))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Priority: true, Affinity: "small", UncachedTokens: 90_000},
			nil, Route, "small", ReasonPriority},
		{"long prompt respects the priority reserve on the fast backend", []View{small(m1, k200), fast(big(1))}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 90_000},
			nil, Route, "small", ReasonAffinity},
		{"long prompt with no fitting fast slot queues", []View{{Name: "s", Healthy: true, Free: slots(2, 100_000), Reserve: 1, MaxCtx: 100_000, FastPrefill: true}, {Name: "huge", Healthy: true, Free: nil, MaxCtx: m1}}, Request{PromptTokens: 500_000, NeedTokens: 500_000, UncachedTokens: 500_000},
			nil, Queue, "", ReasonAllBusy},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p := pol
			if tc.pol != nil {
				p = *tc.pol
			}
			d := Decide(tc.views, tc.req, p, nil)
			if d.Action != tc.action || d.Backend != tc.pick || d.Reason != tc.reason {
				t.Fatalf("got %v %q %q, want %v %q %q", d.Action, d.Backend, d.Reason, tc.action, tc.pick, tc.reason)
			}
			if d.Action == Route && tc.views[d.Index].Name != d.Backend {
				t.Fatalf("index %d does not match backend %q", d.Index, d.Backend)
			}
		})
	}
}

func TestHysteresis(t *testing.T) {
	tests := []struct {
		name    string
		start   bool
		fall    int
		rise    int
		seq     string // o = ok, x = fail
		healthy []bool // state after each step
	}{
		{"two failures do not flip", true, 3, 12, "xxo", []bool{true, true, true}},
		{"three failures flip", true, 3, 12, "xxx", []bool{true, true, false}},
		{"a success resets the fall count", true, 3, 2, "xxoxx", []bool{true, true, true, true, true}},
		{"rise needs consecutive successes", false, 3, 3, "ooxooo", []bool{false, false, false, false, false, true}},
		{"down then back", true, 2, 2, "xxoo", []bool{true, false, false, true}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := Hysteresis{Fall: tc.fall, Rise: tc.rise, Healthy: tc.start}
			for i, c := range tc.seq {
				prev := h.Healthy
				changed := h.Observe(c == 'o')
				if h.Healthy != tc.healthy[i] {
					t.Fatalf("step %d: healthy=%v, want %v", i, h.Healthy, tc.healthy[i])
				}
				if changed != (prev != h.Healthy) {
					t.Fatalf("step %d: changed=%v but state went %v -> %v", i, changed, prev, h.Healthy)
				}
			}
		})
	}
}

func TestDecideLongPromptPrefersAffinityFastBackend(t *testing.T) {
	// Two fast backends fit; the conversation's cache sits on the second one,
	// so moving to the first would re-read the prompt for nothing.
	first := View{Name: "big", Healthy: true, Free: slots(5, m1), Reserve: 1, MaxCtx: m1, FastPrefill: true}
	second := View{Name: "small", Healthy: true, Free: []int{m1, k200}, Reserve: 1, MaxCtx: m1, FastPrefill: true}
	d := Decide([]View{first, second}, Request{PromptTokens: 100_000, NeedTokens: 110_000, Affinity: "small", UncachedTokens: 90_000},
		Policy{RejectSlack: 1.25, LongPromptTokens: 16_000}, nil)
	if d.Action != Route || d.Backend != "small" || d.Reason != ReasonLongPrompt {
		t.Fatalf("got %v %q %q, want route small/long_prompt", d.Action, d.Backend, d.Reason)
	}
}

func TestDecideScored(t *testing.T) {
	// The weighted placement path: filter by capacity, score, pick. The
	// affinity safeguard reports its wins as affinity, everything else as
	// scored.
	big := func(free int) View {
		return View{Name: "big", Healthy: true, Free: slots(free, m1), Reserve: 1, MaxCtx: m1}
	}
	small := func(free ...int) View {
		return View{Name: "small", Healthy: true, Free: free, Reserve: 1, MaxCtx: m1}
	}
	down := func(v View) View { v.Healthy = false; return v }
	sc := &ScorerWeights{PrefixCache: 1, Queue: 1, Latency: 1}
	tests := []struct {
		name   string
		views  []View
		req    Request
		sig    map[string]BackendSignals
		action Action
		pick   string
		reason string
	}{
		{
			// The affinity backend holds the whole prompt in cache and still
			// has room: kept, and reported as an affinity win.
			name:   "affinity best: affinity reason",
			views:  []View{big(5), small(m1)},
			req:    Request{PromptTokens: 10_000, NeedTokens: 12_000, Affinity: "big", CachedTokens: 10_000},
			sig:    map[string]BackendSignals{"big": {CachedPrefix: 10_000, FreeSlots: 4, BusySlots: 1}, "small": {FreeSlots: 1, BusySlots: 1}},
			action: Route, pick: "big", reason: ReasonAffinity,
		},
		{
			// No affinity entry: the best score wins as a scored decision.
			name:   "no affinity: best score wins",
			views:  []View{big(5), small(m1)},
			req:    Request{PromptTokens: 10_000, NeedTokens: 12_000},
			sig:    map[string]BackendSignals{"big": {FreeSlots: 4, BusySlots: 1}, "small": {FreeSlots: 1, BusySlots: 1}},
			action: Route, pick: "big", reason: ReasonScored,
		},
		{
			// Both backends are at max_busy_slots: the scoring path has no
			// candidates and stands down, and the conversation still goes to
			// its own backend, which has a free slot, exactly as without
			// scorers.
			name: "nothing fits: affinity with room still wins",
			views: []View{
				{Name: "big", Healthy: true, Free: slots(5, m1), Reserve: 1, MaxCtx: m1, BusySlots: 1, MaxBusySlots: 1},
				{Name: "small", Healthy: true, Free: slots(2, m1), Reserve: 1, MaxCtx: m1, BusySlots: 2, MaxBusySlots: 2},
			},
			req:    Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "big", CachedTokens: 1000},
			sig:    map[string]BackendSignals{"big": {FreeSlots: 4, BusySlots: 1}, "small": {FreeSlots: 0, BusySlots: 2}},
			action: Route, pick: "big", reason: ReasonAffinity,
		},
		{
			// Nothing fits and no affinity: queue, as without scorers.
			name: "nothing fits: queue",
			views: []View{
				{Name: "big", Healthy: true, Free: slots(5, m1), Reserve: 1, MaxCtx: m1, BusySlots: 1, MaxBusySlots: 1},
				{Name: "small", Healthy: true, Free: slots(2, m1), Reserve: 1, MaxCtx: m1, BusySlots: 2, MaxBusySlots: 2},
			},
			req:    Request{PromptTokens: 1000, NeedTokens: 9000},
			sig:    map[string]BackendSignals{"big": {FreeSlots: 4, BusySlots: 1}, "small": {FreeSlots: 0, BusySlots: 2}},
			action: Queue, pick: "", reason: ReasonAllBusy,
		},
		{
			// A downed backend is filtered before scoring.
			name:   "down backend not scored",
			views:  []View{down(big(5)), small(m1, m1)},
			req:    Request{PromptTokens: 10_000, NeedTokens: 12_000},
			sig:    map[string]BackendSignals{"big": {FreeSlots: 4, BusySlots: 1}, "small": {FreeSlots: 1, BusySlots: 1}},
			action: Route, pick: "small", reason: ReasonScored,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p := Policy{RejectSlack: 1.25, AllowDowngrade: true, Scorers: sc, AffinityMargin: 0.05}
			d := Decide(tc.views, tc.req, p, tc.sig)
			if d.Action != tc.action || d.Backend != tc.pick || d.Reason != tc.reason {
				t.Fatalf("got %v %q %q, want %v %q %q", d.Action, d.Backend, d.Reason, tc.action, tc.pick, tc.reason)
			}
		})
	}
}

// Every route carries the chosen backend's pin, pinned flag and credit,
// whichever rule chose it, so the grant spends what the decision counted on;
// a decision that is not a route, or a backend with no pin, carries none.
func TestDecideEveryRouteCarriesPin(t *testing.T) {
	sc := &ScorerWeights{Queue: 1, Latency: 1}
	open := func(name string) View {
		return View{Name: name, Healthy: true, Free: slots(4, m1), Reserve: 1, MaxCtx: m1}
	}
	capped := func(name string) View {
		v := open(name)
		v.BusySlots, v.MaxBusySlots = 1, 1
		return v
	}
	pin := fwesignals.Pin{Instance: testInstance, ID: 3, Epoch: 7}
	sig := map[string]BackendSignals{
		"first":  {CachedPrefix: 500, Pin: pin, Pinned: true, FreeSlots: 3, BusySlots: 1},
		"second": {FreeSlots: 3, BusySlots: 1},
	}
	tests := []struct {
		name   string
		views  []View
		req    Request
		reason string
		pinned bool
		credit int
	}{
		{
			name:   "priority",
			views:  []View{open("first"), open("second")},
			req:    Request{PromptTokens: 1000, NeedTokens: 2000, Priority: true},
			reason: ReasonPriority, pinned: true, credit: 500,
		},
		{
			name:   "scored",
			views:  []View{open("first"), open("second")},
			req:    Request{PromptTokens: 1000, NeedTokens: 2000},
			reason: ReasonScored, pinned: true, credit: 500,
		},
		{
			// Nothing fits a new conversation; the affinity rule outside the
			// scored path still routes it to its own backend.
			name:   "affinity outside the scored path",
			views:  []View{capped("first"), capped("second")},
			req:    Request{PromptTokens: 1000, NeedTokens: 2000, Affinity: "first"},
			reason: ReasonAffinity, pinned: true, credit: 500,
		},
		{
			name:   "backend without a pin",
			views:  []View{open("second"), open("first")},
			req:    Request{PromptTokens: 1000, NeedTokens: 2000, Priority: true},
			reason: ReasonPriority,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p := Policy{RejectSlack: 1.25, AllowDowngrade: true, Scorers: sc, AffinityMargin: 0.05}
			d := Decide(tc.views, tc.req, p, sig)
			if d.Action != Route || d.Reason != tc.reason || d.Pinned != tc.pinned || d.Credit != tc.credit {
				t.Fatalf("got %v %q pinned %v credit %d, want route %q pinned %v credit %d", d.Action, d.Reason, d.Pinned, d.Credit, tc.reason, tc.pinned, tc.credit)
			}
			if tc.pinned && d.Pin != pin {
				t.Fatalf("pin %v, want %v", d.Pin, pin)
			}
		})
	}
	queued := Decide([]View{capped("first"), capped("second")}, Request{PromptTokens: 1000, NeedTokens: 2000},
		Policy{RejectSlack: 1.25, Scorers: sc}, sig)
	if queued.Action != Queue || queued.Pinned {
		t.Fatalf("queued decision = %v pinned %v, want queue on no pin", queued.Action, queued.Pinned)
	}
}

func TestDecideNilSignalsKeepsPreferenceOrder(t *testing.T) {
	// With scorers configured but no signals map (a source that returned
	// nothing), the decision is the plain preference-order pick.
	big := View{Name: "big", Healthy: true, Free: slots(5, m1), Reserve: 1, MaxCtx: m1}
	small := View{Name: "small", Healthy: true, Free: slots(2, m1), Reserve: 1, MaxCtx: m1}
	p := Policy{RejectSlack: 1.25, Scorers: &ScorerWeights{Queue: 1}}
	d := Decide([]View{big, small}, Request{PromptTokens: 1000, NeedTokens: 9000}, p, nil)
	if d.Action != Route || d.Backend != "big" || d.Reason != ReasonPreferred {
		t.Fatalf("got %v %q %q, want route big/preferred", d.Action, d.Backend, d.Reason)
	}
}

func TestDecideScorersSkipLongPromptRule(t *testing.T) {
	// In scoring mode the fast-prefill rule is replaced by the latency
	// scorer: a long prompt goes where the predicted time is shortest.
	big := View{Name: "big", Healthy: true, Free: slots(5, m1), Reserve: 1, MaxCtx: m1, FastPrefill: true}
	small := View{Name: "small", Healthy: true, Free: slots(2, m1), Reserve: 1, MaxCtx: m1}
	req := Request{PromptTokens: 100_000, NeedTokens: 110_000, UncachedTokens: 100_000}
	sig := map[string]BackendSignals{"big": {PrefillTokS: 100, DecodeTokS: 10}, "small": {PrefillTokS: 10_000, DecodeTokS: 5_000}}
	p := Policy{RejectSlack: 1.25, LongPromptTokens: 16_000, Scorers: &ScorerWeights{Latency: 1}}
	d := Decide([]View{big, small}, req, p, sig)
	if d.Action != Route || d.Backend != "small" || d.Reason != ReasonScored {
		t.Fatalf("got %v %q %q, want route small/scored", d.Action, d.Backend, d.Reason)
	}
}
