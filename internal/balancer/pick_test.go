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
	i, affWon := Pick(pickViews(), Request{}, nil, nil, ScorerWeights{Queue: 1}, 0.05)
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
			// big's cache is worth 0.4 of its score; small's instant rates
			// predict an answer a hundred times sooner: the rival wins by more
			// than the margin, so the request moves.
			name:   "cache weight low: the rival wins on the other scorers",
			req:    Request{PromptTokens: 10_000, NeedTokens: 12_000, UncachedTokens: 2000, Affinity: "big", CachedTokens: 8000},
			sig:    map[string]BackendSignals{"big": {CachedPrefix: 8000, PrefillTokS: 100, DecodeTokS: 10}, "small": {PrefillTokS: 1_000_000, DecodeTokS: 1_000_000}},
			w:      ScorerWeights{PrefixCache: 1, Latency: 1},
			margin: 0.05,
			want:   "small",
		},
		{
			// Both fully unknown: the latency term is 0 for both, so the
			// cache decides and nothing is guessed.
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
			// Neither backend has both rates: no latency term anywhere, the
			// scores tie and the conversation stays where its cache is.
			name:    "no known rates: affinity kept on the tie",
			req:     Request{PromptTokens: 1000, NeedTokens: 9000, Affinity: "big"},
			sig:     map[string]BackendSignals{"big": {PrefillTokS: 1000}, "small": {PrefillTokS: 1200}},
			w:       ScorerWeights{Latency: 1},
			margin:  0.05,
			want:    "big",
			wantAff: true,
		},
		{
			// The rival predicts the answer far sooner: the request moves and
			// the decision is a scored one.
			name:   "rival beyond margin: affinity left",
			req:    Request{PromptTokens: 1000, NeedTokens: 9000, UncachedTokens: 1000, Affinity: "big"},
			sig:    map[string]BackendSignals{"big": {PrefillTokS: 100, DecodeTokS: 10}, "small": {PrefillTokS: 10_000, DecodeTokS: 5000}},
			w:      ScorerWeights{Latency: 1},
			margin: 0.05,
			want:   "small",
		},
		{
			// A zero margin moves on any strictly better rival (an exact tie
			// still keeps the affinity backend, which is then the best score).
			name:   "zero margin: any better rival moves",
			req:    Request{PromptTokens: 1000, NeedTokens: 9000, UncachedTokens: 1000, Affinity: "big"},
			sig:    map[string]BackendSignals{"big": {PrefillTokS: 1000, DecodeTokS: 100}, "small": {PrefillTokS: 1100, DecodeTokS: 200}},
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
			i, affWon := Pick(views, tc.req, candidates, tc.sig, tc.w, tc.margin)
			if views[i].Name != tc.want || affWon != tc.wantAff {
				t.Fatalf("got (%s, %v), want (%s, %v)", views[i].Name, affWon, tc.want, tc.wantAff)
			}
		})
	}
}

func TestScoreZeroWeights(t *testing.T) {
	if s := score(pickViews()[0], Request{}, BackendSignals{}, ScorerWeights{}, 0); s != 0 {
		t.Fatalf("no weights: score %v, want 0", s)
	}
}

func TestPredictedSeconds(t *testing.T) {
	tests := []struct {
		name string
		req  Request
		sig  BackendSignals
		want float64
		ok   bool
	}{
		{"both rates known, own cache credited", Request{PromptTokens: 100, NeedTokens: 300}, BackendSignals{PrefillTokS: 50, DecodeTokS: 100, CachedPrefix: 50}, 3, true},
		{"cache larger than prompt clamped", Request{PromptTokens: 100, NeedTokens: 300}, BackendSignals{PrefillTokS: 50, DecodeTokS: 100, CachedPrefix: 150}, 2, true},
		{"output clamped to zero", Request{PromptTokens: 300, NeedTokens: 100}, BackendSignals{PrefillTokS: 50, DecodeTokS: 100}, 6, true},
		{"prefill unknown", Request{UncachedTokens: 100}, BackendSignals{DecodeTokS: 100}, 0, false},
		{"decode unknown", Request{UncachedTokens: 100}, BackendSignals{PrefillTokS: 100}, 0, false},
		{"nothing known", Request{}, BackendSignals{}, 0, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := predictedSeconds(tc.req, tc.sig)
			if got != tc.want || ok != tc.ok {
				t.Fatalf("got (%v, %v), want (%v, %v)", got, ok, tc.want, tc.ok)
			}
		})
	}
}

// The latency scores are relative to the candidate set: an unknown candidate
// scores exactly as the worst known one — never better — and when no
// candidate's rates are known the scorer contributes nothing anywhere.
func TestLatencyScores(t *testing.T) {
	views := pickViews()
	w := ScorerWeights{Latency: 1}
	// 40,000 uncached prompt tokens and a 100-token answer on the reviewer's
	// repro backend: 40,000/3,000 + 100/100 = 14.33 seconds.
	r := Request{PromptTokens: 40_000, NeedTokens: 40_100, UncachedTokens: 40_000}
	measured := BackendSignals{PrefillTokS: 3000, DecodeTokS: 100}

	t.Run("unknown candidate scores as the worst known", func(t *testing.T) {
		sig := map[string]BackendSignals{"big": {}, "small": measured}
		got := latencyScores(r, views, []int{0, 1}, sig, w)
		want := 1 / (1 + 40_000/3000.0 + 100/100.0)
		if got[0] != want || got[1] != want {
			t.Fatalf("got %v, want the measured score %v for both candidates", got, want)
		}
	})
	t.Run("no known candidate: nothing contributes", func(t *testing.T) {
		sig := map[string]BackendSignals{"big": {}, "small": {PrefillTokS: 100}}
		if got := latencyScores(r, views, []int{0, 1}, sig, w); got[0] != 0 || got[1] != 0 {
			t.Fatalf("got %v, want 0 for both", got)
		}
	})
	t.Run("latency weight off: nothing computed", func(t *testing.T) {
		sig := map[string]BackendSignals{"big": {}, "small": measured}
		if got := latencyScores(r, views, []int{0, 1}, sig, ScorerWeights{Latency: 0}); got[0] != 0 || got[1] != 0 {
			t.Fatalf("got %v, want 0 for both", got)
		}
	})
}

// The reviewer's repro: a backend's cache discount is its own. The affinity
// backend holds 50,000 cached tokens of a 51,000-token prompt; the rival
// holds nothing and must prefill all 51,000 — not the 1,000-token growth the
// shared affinity estimate would have lent it.
func TestLatencyPerBackendUncached(t *testing.T) {
	views := pickViews()
	r := Request{PromptTokens: 51_000, NeedTokens: 51_100, Affinity: "big", CachedTokens: 50_000, UncachedTokens: 1000}
	sig := map[string]BackendSignals{
		"big":   {CachedPrefix: 50_000, PrefillTokS: 5_000, DecodeTokS: 100},
		"small": {PrefillTokS: 300, DecodeTokS: 100},
	}
	got := latencyScores(r, views, []int{0, 1}, sig, ScorerWeights{Latency: 1})
	wantBig := 1 / (1 + 1000/5000.0 + 100/100.0)
	wantSmall := 1 / (1 + 51_000/300.0 + 100/100.0)
	if got[0] != wantBig {
		t.Errorf("affinity backend score %v, want %v (1,000 uncached on its own cache)", got[0], wantBig)
	}
	if got[1] != wantSmall {
		t.Errorf("rival score %v, want %v (the whole 51,000-token prompt to prefill)", got[1], wantSmall)
	}
}

// The reviewer's repro: with an unknown-rate backend scoring the full
// instant-latency term it beat the measured 3,000 tok/s backend 0.1111 to
// 0.0291 on identical everything else. Now an unknown candidate can only tie
// the measured one, and the tie keeps the earlier candidate.
func TestPickUnknownNeverBeatsMeasured(t *testing.T) {
	views := []View{
		{Name: "measured", Healthy: true, Free: slots(2, m1), Reserve: 1, MaxCtx: m1},
		{Name: "unmeasured", Healthy: true, Free: slots(2, m1), Reserve: 1, MaxCtx: m1},
	}
	r := Request{PromptTokens: 40_000, NeedTokens: 40_100, UncachedTokens: 40_000}
	sig := map[string]BackendSignals{"measured": {PrefillTokS: 3000, DecodeTokS: 100}}
	i, _ := Pick(views, r, []int{0, 1}, sig, ScorerWeights{PrefixCache: 10, Queue: 1, Latency: 1}, 0.05)
	if views[i].Name != "measured" {
		t.Errorf("winner %s, want measured: an unknown rate must never score better than a known one", views[i].Name)
	}
}
