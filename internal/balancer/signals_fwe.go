// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"slices"
	"sync"
	"time"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

// fweSignals is the placement signal source for a fleet that includes backends
// publishing the fwe scheduler-signals contract (schema version 3): each such
// backend is polled for its slot table, and the last good body answers two of
// the scorers' questions — how much of this request's prompt the engine still
// holds (the cache credit the request's chain earns, never more than the
// engine reuses) and what the engine measures for prefill and decode at the
// current load. Backends without the contract keep the llama-server
// estimator, so a fleet can mix both kinds.
//
// A stored body describes the engine as the poll saw it, and the router keeps
// sending requests between polls. Every request routed to an fwe backend is
// remembered as pending until a stored body can no longer be wrong about it:
//
//   - A request routed with credit from a slot (a grant) takes that slot: the
//     slot earns nothing more until a body polled after the grant shows the
//     slot busy or holding a different chain (the engine took the request),
//     or the request's lease has ended and a body polled after the release is
//     stored. A poll that merely started after the grant is not enough: the
//     engine may not have admitted the request yet.
//   - A request routed without credit can evict any idle cached slot: the
//     engine admits it to the free slot admitted longest ago, cached or not,
//     and the body does not say which slot that is. While such a request is
//     pending no slot on that backend earns credit, until its lease has ended
//     and a body polled after the release is stored. On a busy backend this
//     costs most of its cache credit while a request without credit streams
//     there; the rule never credits a slot the engine may evict.
//
// A body is also dropped outright when the backend's health changes or a
// request to it fails to connect: a restarted process holds no cache, and a
// failing one cannot be trusted. A drop fences the polls already in flight:
// a body whose poll started at or before the drop is never stored after it.
type fweSignals struct {
	// fwe names the backends whose signals come from the contract.
	fwe   map[string]bool
	llama *llamaSignals

	mu        sync.Mutex
	bodies    map[string]*fwesignals.Signals
	pollStart map[string]time.Time
	// fence is the time of a backend's last drop: a body whose poll started
	// at or before it is refused.
	fence map[string]time.Time
	// pending holds the requests routed to each backend that a stored body
	// may not reflect yet, by lease id.
	pending map[string]map[uint64]*pendingRoute
}

// pendingRoute is one request routed to an fwe backend.
type pendingRoute struct {
	at time.Time
	// slot is the slot whose credit the request was granted (no slot when it
	// had none); hashes is that slot's chain in the body the grant read.
	slot   SlotRef
	hashes []string
	// released is when the request's lease ended (zero while it runs).
	released time.Time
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
		fence:     map[string]time.Time{},
		pending:   map[string]map[uint64]*pendingRoute{},
	}
}

// store keeps the last good parsed signals body of a backend, replacing any
// earlier one, together with the time the poll that produced it started. The
// body is parsed once by the poll loop before it gets here, so every later
// decision reads the parsed form instead of re-parsing under the balancer
// lock. A body whose poll started at or before the backend's last drop is
// refused (it may describe the process the drop gave up on); store reports
// whether the body was kept. A kept body retires every pending request it can
// no longer be wrong about.
func (s *fweSignals) store(name string, parsed *fwesignals.Signals, pollStart time.Time) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if fence, ok := s.fence[name]; ok && !pollStart.After(fence) {
		return false
	}
	s.bodies[name] = parsed
	s.pollStart[name] = pollStart
	for lease, p := range s.pending[name] {
		if p.settledBy(parsed, pollStart) {
			delete(s.pending[name], lease)
		}
	}
	return true
}

// settledBy reports whether a body polled at pollStart reflects the request:
// its lease ended before the poll started, or it was granted a slot and the
// body, polled after the grant, shows that slot busy or holding a chain other
// than the one the grant read (a busy slot publishes no chain).
func (p *pendingRoute) settledBy(body *fwesignals.Signals, pollStart time.Time) bool {
	if !p.released.IsZero() && pollStart.After(p.released) {
		return true
	}
	id, ok := p.slot.ID()
	if !ok || !pollStart.After(p.at) {
		return false
	}
	hashes, found := slotHashes(body, id)
	return found && !slices.Equal(hashes, p.hashes)
}

// slotHashes returns the chain of the body's slot with the given id; found is
// false when the body has no such slot.
func slotHashes(body *fwesignals.Signals, id int64) (hashes []string, found bool) {
	if body == nil {
		return nil, false
	}
	for _, slot := range body.Slots {
		if slot.HasID && slot.ID == id {
			return slot.Hashes, true
		}
	}
	return nil, false
}

// drop forgets a backend's body and fences the polls in flight at at. A
// backend that stops answering, flaps health, or failed a request earns no
// credit rather than credit from a stale snapshot: the contract's cache state
// changes as slots turn over, an old body can promise a prefix the engine no
// longer holds, and a restarted process holds nothing at all. Pending
// requests that are still running stay pending (the engine may still admit
// them); ones whose lease has already ended are settled by the fence itself,
// because every body stored from now on was polled after their release.
func (s *fweSignals) drop(name string, at time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.bodies, name)
	delete(s.pollStart, name)
	if prev, ok := s.fence[name]; !ok || at.After(prev) {
		s.fence[name] = at
	}
	for lease, p := range s.pending[name] {
		if !p.released.IsZero() {
			delete(s.pending[name], lease)
		}
	}
}

// routed records that the request with lease id lease was sent to backend at
// at, granted the credit of slot (no slot when it earned none). Backends
// without the contract are ignored.
func (s *fweSignals) routed(name string, lease uint64, slot SlotRef, at time.Time) {
	if !s.fwe[name] {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p := &pendingRoute{at: at, slot: slot}
	if id, ok := slot.ID(); ok {
		hashes, _ := slotHashes(s.bodies[name], id)
		p.hashes = slices.Clone(hashes)
	}
	if s.pending[name] == nil {
		s.pending[name] = map[uint64]*pendingRoute{}
	}
	s.pending[name][lease] = p
}

// released records that the lease of a routed request ended at at.
func (s *fweSignals) released(name string, lease uint64, at time.Time) {
	if !s.fwe[name] {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if p := s.pending[name][lease]; p != nil {
		p.released = at
	}
}

// Signals builds one entry per view. An fwe backend's credit comes only from
// its signals body: the affinity estimate is not mixed in, because the body is
// the engine's own account of what it will reuse, and a request without a
// chain (or a backend without a fresh body) reads as zero credit there. The
// rates are the engine's measurements for the bucket at the view's current
// load; a load past the measured buckets uses the last measured bucket. A
// backend with a pending request that earned no credit gives no credit at
// all, and a slot with a pending grant gives none; MatchedSlot then reports
// no slot.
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
			tokens, id := fwesignals.Credit(body, r.Chain)
			if id >= 0 && s.creditable(v.Name, id) {
				sig.CachedPrefix, sig.MatchedSlot = tokens, SlotAt(id)
			}
			sig.PrefillTokS, sig.DecodeTokS = fwesignals.Rates(body, v.BusySlots)
		}
		out[v.Name] = sig
	}
	return out
}

// creditable reports whether slot id of a backend may earn credit given the
// requests pending there: none may while a request without credit is
// pending, and a granted slot may not while its grant is pending.
func (s *fweSignals) creditable(name string, id int64) bool {
	for _, p := range s.pending[name] {
		granted, ok := p.slot.ID()
		if !ok || granted == id {
			return false
		}
	}
	return true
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
