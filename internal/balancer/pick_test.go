// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import "testing"

// pickViews: two healthy backends, both with one free slot that fits anything.
func pickViews() []View {
	return []View{
		{Name: "big", Healthy: true, Free: slots(2, m1), Reserve: 1, MaxCtx: m1},
		{Name: "small", Healthy: true, Free: slots(2, k200), Reserve: 1, MaxCtx: k200},
	}
}

func TestPickEmptyCandidates(t *testing.T) {
	i, affWon := Pick(pickViews(), Request{}, 100, nil, nil, ScorerWeights{Queue: 1}, 0.05)
	if i != -1 || affWon {
		t.Fatalf("empty candidates: got (%d, %v), want (-1, false)", i, affWon)
	}
}

func TestPick(t *testing.T) {
	tests := []struct {
		name    string
		req     Request
		sig     map[string]BackendSignals
		w       ScorerWeights
		margin  float64
		want    string
		wantAff bool
	}{
		{
			// With only the queue scorer, the free-slot picture decides; on a
			// tie the lower index (preference order) wins.
			name: "queue scorer: busier backend loses, tie keeps preference order",
			req:  Request{PromptTokens: 1000, NeedTokens: 9000},
			sig:  map[string]BackendSignals{"big": {FreeSlots: 2, BusySlots: 0}, "small": {FreeSlots: 1, BusySlots: 3}},
			w:    ScorerWeights{Queue: 1},
			want: "big",
		},
		{
			name: "queue scorer: tie scores keep the earlier backend",
			req:  Request{PromptTokens: 1000, NeedTokens: 9000},
			sig:  map[string]BackendSignals{"big": {FreeSlots: 1, BusySlots: 1}, "small": {FreeSlots: 1, BusySlots: 1}},
			w:    ScorerWeights{Queue: 1},
			want: "big",
		},
		{
			// big holds 8000 of the 10000 prompt tokens in its cache, small
			// holds none: the cache scorer puts big far ahead.
			name:    "cache dominates when weighted highest",
			req:     Request{PromptTokens: 10_000, NeedTokens: 12_000, Affinity: "big", CachedTokens: 8000},
			sig:     map[string]BackendSignals{"big": {CachedPrefix: 8000}, "small": {}},
			w:       ScorerWeights{PrefixCache: 4, Queue: 1, Latency: 1},
			want:    "big",
			wantAff: true,
		},
		{
			// big's cache is worth 0.4 of its score; small's instant rates are
			// worth nearly the full latency term: the rival wins by more than
			// the margin, so the request moves.
			name:   "cache weight low: the rival wins on the other scorers",
			req:    Request{PromptTokens: 10_000, NeedTokens: 12_000, UncachedTokens: 2000, Affinity: "big", CachedTokens: 8000},
			sig:    map[string]BackendSignals{"big": {CachedPrefix: 8000, PrefillTokS: 100}, "small": {PrefillTokS: 1_000_000, DecodeTokS: 1_000_000}},
			w:      ScorerWeights{PrefixCache: 1, Latency: 1},
			margin: 0.05,
			want:   "small",
		},
		{
			// Both rates unknown: both latency terms are 0 (score 1 each), so
			// the cache decides and nothing is guessed.
			name:    "unknown rates score neutral",
			req:     Request{PromptTokens: 10_000, NeedTokens: 12_000, Affinity: "big", CachedTokens: 4000},
			sig:     map[string]BackendSignals{"big": {CachedPrefix: 4000}, "small": {}},
			w:       ScorerWeights{PrefixCache: 1, Latency: 1},
			want:    "big",
			wantAff: true,
		},
		{
			// Faster rates at small: its predicted answer comes sooner.
			name: "latency scorer prefers the faster rates",
			req:  Request{PromptTokens: 1000, NeedTokens: 9000, UncachedTokens: 1000},
			sig:  map[string]BackendSignals{"big": {PrefillTokS: 100, DecodeTokS: 10}, "small": {PrefillTokS: 2000, DecodeTokS: 100}},
			w:    ScorerWeights{Latency: 1},
			want: "small",
		},
		{
			// Affinity scores best on its own: it wins, reported as an
			// affinity win.
			name:    "affinity best: kept, affinity win",
			req:     Request{PromptTokens: 10_000, NeedTokens: 12_000, Affinity: "big", CachedTokens: 8000},
			sig:     map[string]BackendSignals{"big": {CachedPrefix: 8000}, "small": {}},
			w:       ScorerWeights{PrefixCache: 1},
			margin:  0.05,
			want:    "big",
			wantAff: true,
		},
		{
			// The rival is better but inside the margin: the conversation
			// stays where its cache is.
			name:    "rival inside margin: affinity kept",
			req:     Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "big"},
			sig:     map[string]BackendSignals{"big": {PrefillTokS: 1000}, "small": {PrefillTokS: 1200}},
			w:       ScorerWeights{Latency: 1},
			margin:  0.05,
			want:    "big",
			wantAff: true,
		},
		{
			// The rival is better by more than the margin: the request moves
			// and the decision is a scored one.
			name:   "rival beyond margin: affinity left",
			req:    Request{PromptTokens: 1000, NeedTokens: 9000, UncachedTokens: 1000, Affinity: "big"},
			sig:    map[string]BackendSignals{"big": {PrefillTokS: 100}, "small": {PrefillTokS: 10_000}},
			w:      ScorerWeights{Latency: 1},
			margin: 0.05,
			want:   "small",
		},
		{
			// A zero margin moves on any strictly better rival (an exact tie
			// still keeps the affinity backend, which is then the best score).
			name:   "zero margin: any better rival moves",
			req:    Request{PromptTokens: 1000, NeedTokens: 9000, UncachedTokens: 1000, Affinity: "big"},
			sig:    map[string]BackendSignals{"big": {PrefillTokS: 1000}, "small": {PrefillTokS: 1100}},
			w:      ScorerWeights{Latency: 1},
			margin: 0,
			want:   "small",
		},
		{
			// The affinity backend was filtered out (not in candidates): the
			// best remaining candidate wins without the safeguard.
			name:   "affinity not a candidate: best wins",
			req:    Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "gone"},
			sig:    map[string]BackendSignals{"big": {}, "small": {}},
			w:      ScorerWeights{Queue: 1},
			margin: 0.05,
			want:   "big",
		},
		{
			// A backend with no signals entry scores all-unknown and only
			// wins when nothing else has anything either.
			name:   "missing signals entry scores unknown",
			req:    Request{PromptTokens: 1000, NeedTokens: 9000},
			sig:    map[string]BackendSignals{"small": {FreeSlots: 2}},
			w:      ScorerWeights{Queue: 1},
			margin: 0.05,
			want:   "small",
		},
	}
	views := pickViews()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			candidates := []int{0, 1}
			i, affWon := Pick(views, tc.req, 9000, candidates, tc.sig, tc.w, tc.margin)
			if views[i].Name != tc.want || affWon != tc.wantAff {
				t.Fatalf("got (%s, %v), want (%s, %v)", views[i].Name, affWon, tc.want, tc.wantAff)
			}
		})
	}
}

func TestScoreZeroWeights(t *testing.T) {
	if s := score(pickViews()[0], Request{}, BackendSignals{}, ScorerWeights{}); s != 0 {
		t.Fatalf("no weights: score %v, want 0", s)
	}
}

func TestPredictedLatencyScore(t *testing.T) {
	tests := []struct {
		name string
		req  Request
		sig  BackendSignals
		want float64
	}{
		{"nothing known: instant baseline", Request{}, BackendSignals{}, 1},
		{"prefill only", Request{UncachedTokens: 100}, BackendSignals{PrefillTokS: 100}, 0.5},
		{"decode only", Request{PromptTokens: 100, NeedTokens: 300}, BackendSignals{DecodeTokS: 100}, 1.0 / 3.0},
		{"both", Request{UncachedTokens: 50, PromptTokens: 100, NeedTokens: 300}, BackendSignals{PrefillTokS: 50, DecodeTokS: 100}, 1.0 / 4.0},
		{"negative uncached clamped", Request{UncachedTokens: -5, PromptTokens: 100, NeedTokens: 300}, BackendSignals{DecodeTokS: 100}, 1.0 / 3.0},
		{"output clamped to zero", Request{PromptTokens: 300, NeedTokens: 100}, BackendSignals{DecodeTokS: 100}, 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := predictedLatencyScore(tc.req, tc.sig); got != tc.want {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}
