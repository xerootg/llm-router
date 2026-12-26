// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"sync"
	"time"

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
//
// A stored body describes the engine as the poll saw it. Between polls the
// router itself takes slots: once a request is granted on a backend with
// credit from a slot, that slot is busy with work the body still calls idle,
// so the slot earns no further credit until a body whose poll started after
// the grant is stored (§the grant-consumes-slot rule). A body is also dropped
// outright when the backend's health changes or a request to it fails: a
// restarted process holds no cache, and a failing one cannot be trusted.
type fweSignals struct {
	// fwe names the backends whose signals come from the contract.
	fwe   map[string]bool
	llama *llamaSignals

	mu        sync.Mutex
	bodies    map[string]*fwesignals.Signals
	pollStart map[string]time.Time
	grants    map[string]map[int64]time.Time
}

func newFweSignals(fwe []string) *fweSignals {
	names := make(map[string]bool, len(fwe))
	for _, n := range fwe {
		names[n] = true
	}
	return &fweSignals{
		fwe:       names,
		llama:     newLlamaSignals(),
		bodies:    map[string]*fwesignals.Signals{},
		pollStart: map[string]time.Time{},
		grants:    map[string]map[int64]time.Time{},
	}
}

// store keeps the last good parsed signals body of a backend, replacing any
// earlier one, together with the time the poll that produced it started. The
// body is parsed once by the poll loop before it gets here, so every later
// decision reads the parsed form instead of re-parsing under the balancer
// lock. Grants on slots made before that start are forgotten: the poll ran
// after them, so the body reflects the slots those grants took.
func (s *fweSignals) store(name string, parsed *fwesignals.Signals, pollStart time.Time) {
	s.mu.Lock()
	s.bodies[name] = parsed
	s.pollStart[name] = pollStart
	for slot, at := range s.grants[name] {
		if at.Before(pollStart) {
			delete(s.grants[name], slot)
		}
	}
	s.mu.Unlock()
}

// drop forgets a backend's body and grant history. A backend that stops
// answering, flaps health, or failed a request earns no credit rather than
// credit from a stale snapshot: the contract's cache state changes as slots
// turn over, an old body can promise a prefix the engine no longer holds, and
// a restarted process holds nothing at all.
func (s *fweSignals) drop(name string) {
	s.mu.Lock()
	delete(s.bodies, name)
	delete(s.pollStart, name)
	delete(s.grants, name)
	s.mu.Unlock()
}

// Grant records that a request was granted on a backend with credit from a
// slot at time at. The slot earns no credit for any later request until a
// body whose poll started after at is stored.
func (s *fweSignals) Grant(name string, slot int64, at time.Time) {
	s.mu.Lock()
	if s.grants[name] == nil {
		s.grants[name] = map[int64]time.Time{}
	}
	if prev, ok := s.grants[name][slot]; !ok || at.After(prev) {
		s.grants[name][slot] = at
	}
	s.mu.Unlock()
}

// Signals builds one entry per view. An fwe backend's credit comes only from
// its signals body: the affinity estimate is not mixed in, because the body is
// the engine's own account of what it will reuse, and a request without a
// chain (or a backend without a fresh body) reads as zero credit there. The
// rates are the engine's measurements for the bucket at the view's current
// load; a load past the measured buckets uses the last measured bucket. A
// slot the router has granted since the stored body's poll started earns no
// credit, and MatchedSlot then reports no slot.
func (s *fweSignals) Signals(views []View, r Request) map[string]BackendSignals {
	out := s.llama.Signals(views, r)
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, v := range views {
		if !s.fwe[v.Name] {
			continue
		}
		sig := BackendSignals{BusySlots: v.BusySlots, FreeSlots: len(v.Free), MatchedSlot: -1}
		if body := s.bodies[v.Name]; body != nil {
			start := s.pollStart[v.Name]
			tokens, slot := fwesignals.Credit(body, r.Chain)
			if slot >= 0 {
				if at, granted := s.grants[v.Name][slot]; granted && !at.Before(start) {
					// The grant happened at or after the poll started, so the
					// poll could not have seen the request taking the slot.
					tokens, slot = 0, -1
				}
			}
			sig.CachedPrefix, sig.MatchedSlot = tokens, slot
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
