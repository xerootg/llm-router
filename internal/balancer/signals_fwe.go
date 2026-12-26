// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"sync"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

// fweSignals is the placement signal source for a fleet that includes backends
// publishing the fwe scheduler-signals contract (schema version 3): each such
// backend is polled for its slot table, and the last good body answers two of
// the scorers' questions — how much of this request's prompt the engine still
// holds (the cache credit the request's chain earns, never more than the
// engine reports it will reuse) and what the engine measures for prefill and
// decode at the current load. Backends without the contract keep the
// llama-server estimator, so a fleet can mix both kinds.
type fweSignals struct {
	// fwe names the backends whose signals come from the contract.
	fwe   map[string]bool
	llama *llamaSignals

	mu     sync.Mutex
	bodies map[string][]byte
}

func newFweSignals(fwe []string) *fweSignals {
	names := make(map[string]bool, len(fwe))
	for _, n := range fwe {
		names[n] = true
	}
	return &fweSignals{fwe: names, llama: newLlamaSignals(), bodies: map[string][]byte{}}
}

// store keeps the last good signals body of a backend, replacing any earlier
// one; the bodies are immutable once stored.
func (s *fweSignals) store(name string, body []byte) {
	s.mu.Lock()
	s.bodies[name] = body
	s.mu.Unlock()
}

// drop forgets a backend's body. A backend that stops answering earns no
// credit rather than credit from a stale snapshot: the contract's cache state
// changes as slots turn over, and an old body can promise a prefix the engine
// no longer holds.
func (s *fweSignals) drop(name string) {
	s.mu.Lock()
	delete(s.bodies, name)
	s.mu.Unlock()
}

// Signals builds one entry per view. An fwe backend's credit comes only from
// its signals body: the affinity estimate is not mixed in, because the body is
// the engine's own account of what it will reuse, and a request without a
// chain (or a backend without a fresh body) reads as zero credit there. The
// rates are the engine's measurements for the bucket at the view's current
// load; a load past the measured buckets reads as unknown.
func (s *fweSignals) Signals(views []View, r Request) map[string]BackendSignals {
	out := s.llama.Signals(views, r)
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, v := range views {
		if !s.fwe[v.Name] {
			continue
		}
		sig := BackendSignals{BusySlots: v.BusySlots, FreeSlots: len(v.Free)}
		if body := s.bodies[v.Name]; body != nil {
			sig.CachedPrefix = fwesignals.Credit(body, r.Chain)
			sig.PrefillTokS, sig.DecodeTokS = fwesignals.Rates(body, v.BusySlots)
		}
		out[v.Name] = sig
	}
	return out
}

// Record folds a finished request's observed rates into the non-fwe backends'
// history. fwe backends publish their rates in the signals body; folding the
// router's own samples in would count the same requests twice.
func (s *fweSignals) Record(backend string, samp Sample) {
	if s.fwe[backend] {
		return
	}
	s.llama.Record(backend, samp)
}
