// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import "sync"

// llamaSignals estimates the per-backend signals for llama-server upstreams
// from what the router already sees: the live capacity picture from the /slots
// views, prompt-cache coverage from the router's affinity memory (llama-server
// publishes no prefix information), and prefill/decode throughput from an EWMA
// over the router's own observations of finished requests.
type llamaSignals struct {
	mu      sync.Mutex
	prefill map[string]float64
	decode  map[string]float64
}

func newLlamaSignals() *llamaSignals {
	return &llamaSignals{prefill: map[string]float64{}, decode: map[string]float64{}}
}

// rateAlpha is the EWMA factor toward each new sample (a quarter, like the
// engine-side signals contract), so one outlier cannot swing a rate.
const rateAlpha = 0.25

// rateClampMin and rateClampMax bound a recorded rate: a single request must
// not read as instant, and a stalled one must not zero the estimate.
const (
	rateClampMin = 0.1
	rateClampMax = 100_000
)

func ewma(old, sample float64) float64 {
	s := min(max(sample, rateClampMin), rateClampMax)
	if old <= 0 {
		return s
	}
	return old*(1-rateAlpha) + s*rateAlpha
}

// Record folds one finished request's rates into the per-backend history.
func (s *llamaSignals) Record(backend string, samp Sample) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if samp.PrefillTokS > 0 {
		s.prefill[backend] = ewma(s.prefill[backend], samp.PrefillTokS)
	}
	if samp.DecodeTokS > 0 {
		s.decode[backend] = ewma(s.decode[backend], samp.DecodeTokS)
	}
}

// Signals builds one entry per view. Cache coverage is the affinity entry's
// prompt estimate for the request's own backend and zero elsewhere: the
// router cannot see llama-server's cache, but the backend that served the
// conversation last plausibly still holds its prefix.
func (s *llamaSignals) Signals(views []View, r Request) map[string]BackendSignals {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]BackendSignals, len(views))
	for _, v := range views {
		sig := BackendSignals{BusySlots: v.BusySlots, FreeSlots: len(v.Free), MatchedSlot: -1}
		if v.Name == r.Affinity {
			sig.CachedPrefix = r.CachedTokens
		}
		sig.PrefillTokS = s.prefill[v.Name]
		sig.DecodeTokS = s.decode[v.Name]
		out[v.Name] = sig
	}
	return out
}
