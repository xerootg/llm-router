// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"math"
	"testing"
)

func TestEwma(t *testing.T) {
	tests := []struct {
		name string
		old  float64
		samp float64
		want float64
	}{
		{"fresh start", 0, 500, 500},
		{"fresh start clamps up", 0, 0.01, rateClampMin},
		{"fresh start clamps down", 0, 1e9, rateClampMax},
		{"blend", 1000, 2000, 1000*0.75 + 2000*0.25},
		{"blend clamps the sample", 1000, 1e9, 1000*0.75 + rateClampMax*0.25},
		{"blend clamps a stalled sample", 1000, 0.001, 1000*0.75 + rateClampMin*0.25},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := ewma(tc.old, tc.samp); math.Abs(got-tc.want) > 1e-9 {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func TestLlamaSignalsRecordIgnoresUnmeasuredRates(t *testing.T) {
	s := newLlamaSignals()
	s.Record("big", Sample{})
	if got := s.prefill["big"] + s.decode["big"]; got != 0 {
		t.Fatalf("empty sample recorded %v, want nothing", got)
	}
	s.Record("big", Sample{PrefillTokS: 800, DecodeTokS: 40})
	s.Record("big", Sample{PrefillTokS: 1200})
	if s.decode["big"] != 40 {
		t.Fatalf("decode %v, want the one decode sample", s.decode["big"])
	}
	want := 800*0.75 + 1200*0.25
	if math.Abs(s.prefill["big"]-want) > 1e-9 {
		t.Fatalf("prefill %v, want %v", s.prefill["big"], want)
	}
}

func TestLlamaSignalsViewsAndCache(t *testing.T) {
	views := []View{
		{Name: "big", Healthy: true, Free: []int{m1, m1}, BusySlots: 1},
		{Name: "small", Healthy: true, Free: []int{k200}, BusySlots: 3},
	}
	s := newLlamaSignals()
	s.Record("small", Sample{DecodeTokS: 55})

	sig := s.Signals(views, Request{Affinity: "big", CachedTokens: 9000})
	if got := sig["big"]; got != (BackendSignals{BusySlots: 1, FreeSlots: 2, CachedPrefix: 9000, MatchedSlot: -1}) {
		t.Fatalf("big: %+v", got)
	}
	if got := sig["small"]; got != (BackendSignals{BusySlots: 3, FreeSlots: 1, DecodeTokS: 55, MatchedSlot: -1}) {
		t.Fatalf("small: %+v", got)
	}

	// Without an affinity entry no backend is credited with cache.
	sig = s.Signals(views, Request{})
	for name, got := range sig {
		if got.CachedPrefix != 0 {
			t.Fatalf("%s: CachedPrefix %d without affinity", name, got.CachedPrefix)
		}
	}
}
