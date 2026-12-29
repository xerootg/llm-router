// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"sync"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

// fweSignals is the placement signal source for a fleet that includes backends
// publishing the fwe scheduler-signals contract (schema version 5): each such
// backend is polled for its slot table, and the last good body answers three
// of the scorers' questions — how much of this request's prompt the engine
// still holds (the cache credit the request's chain earns, never more than the
// engine reuses), which slot the request should be pinned to, and what the
// engine measures for prefill and decode at the current load. Backends without
// the contract keep the llama-server estimator, so a fleet can mix both kinds.
//
// A stored body describes the engine as the poll saw it, and the router keeps
// sending requests between polls. The router closes that gap with the engine's
// own admission contract: a request sent with a pin takes its slot at
// admission, so the pin is recorded as spent the moment it is granted, and a
// slot that is spent earns nothing until a body shows the pin took effect or
// is no longer possible:
//
//   - A body polled after the grant that still shows the slot idle at the
//     pinned epoch proves nothing (the engine may not have admitted the
//     request yet); the pin stays spent.
//   - A body that shows the slot at a different epoch, or gone, means the
//     engine moved that slot past the pin: the pin cannot take effect any
//     more, and the entry is dropped.
//   - A body from a different instance means the process restarted; every
//     spent pin of that backend is dropped with it.
//   - A lease released without the engine ever admitting its request (a
//     connection error, a refused slot) gives its pin back at once, so the
//     slot can be chosen again without waiting for a poll.
//
// A body is dropped outright when the backend's health changes, a request to
// it fails to connect, or a poll fails: a restarted process holds no cache,
// and a failing one cannot be trusted.
type fweSignals struct {
	// fwe names the backends whose signals come from the contract.
	fwe   map[string]bool
	llama *llamaSignals

	mu     sync.Mutex
	bodies map[string]*fwesignals.Signals
	// spent holds, per backend, the pins the router has granted that the
	// stored body cannot show the effect of yet: slot id to the epoch the
	// pin named. A nil map spends nothing.
	spent map[string]map[int64]uint64
}

func newFweSignals(fwe []string) *fweSignals {
	names := make(map[string]bool, len(fwe))
	for _, n := range fwe {
		names[n] = true
	}
	return &fweSignals{
		fwe:    names,
		llama:  newLlamaSignals(),
		bodies: map[string]*fwesignals.Signals{},
		spent:  map[string]map[int64]uint64{},
	}
}

// store keeps the last good parsed signals body of a backend, replacing any
// earlier one. The body is parsed once by the poll loop before it gets here,
// so every later decision reads the parsed form instead of re-parsing under
// the balancer lock.
//
// Storing a body also retires the spent pins it proves dead: a slot the new
// body shows at an epoch other than the pinned one, or does not list at all,
// can no longer be taken by the pin. A body from another instance retires
// them all — the process restarted, and its slots are not the ones the pins
// named.
func (s *fweSignals) store(name string, parsed *fwesignals.Signals) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if old := s.bodies[name]; old != nil && old.Instance != parsed.Instance {
		delete(s.spent, name)
	} else {
		for id, epoch := range s.spent[name] {
			if !slotAtEpoch(parsed, id, epoch) {
				delete(s.spent[name], id)
			}
		}
	}
	s.bodies[name] = parsed
}

// slotAtEpoch reports whether the body lists slot id at exactly the given
// epoch. A slot shown without an epoch, or gone, retires the pin: only a
// body that still shows the slot at the pinned epoch leaves the pin's fate
// open.
func slotAtEpoch(body *fwesignals.Signals, id int64, epoch uint64) bool {
	for i := range body.Slots {
		slot := &body.Slots[i]
		if slot.HasID && slot.ID == id {
			return slot.HasEpoch && slot.Epoch == epoch
		}
	}
	return false
}

// drop forgets a backend's body and its spent pins. A backend that stops
// answering, flaps health, or failed a request earns no contract credit or pin
// rather than credit from a stale snapshot: the contract's cache state changes
// as slots turn over, an old body can promise a prefix the engine no longer
// holds, and a restarted process holds nothing at all.
func (s *fweSignals) drop(name string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.bodies, name)
	delete(s.spent, name)
}

// spend records the pin of a granted request: from now until a body proves
// otherwise, the slot may be taken by the request and earns nothing.
func (s *fweSignals) spend(name string, p fwesignals.Pin) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.spent[name] == nil {
		s.spent[name] = map[int64]uint64{}
	}
	s.spent[name][p.ID] = p.Epoch
}

// unspend gives a pin back, but only the exact one: a pin whose epoch is not
// the one recorded is already stale, and the recorded entry stays.
func (s *fweSignals) unspend(name string, p fwesignals.Pin) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if epoch, ok := s.spent[name][p.ID]; ok && epoch == p.Epoch {
		delete(s.spent[name], p.ID)
	}
}

// Signals builds one entry per view. An fwe backend with a usable body speaks
// only from that body: for pinnable completion requests that have not given up
// pinning the backend, the credit and the pin come from the engine's own
// account of its slots (a completion request without a chain earns no credit
// and is pinned to the fallback choice), while any other slot path earns no
// credit and gets no pin; the rates are the engine's measurements
// for the bucket at the view's current load, a load past the measured buckets
// using the last measured bucket. Nothing the router estimates is mixed in.
// The pins the router has spent are removed from the choice as the spent set
// says. A backend whose body is missing or unusable keeps the entry the
// llama-server estimator built (affinity estimate and the router's own
// measured rates), with no pin.
func (s *fweSignals) Signals(views []View, r Request) map[string]BackendSignals {
	out := s.llama.Signals(views, r)
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, v := range views {
		if !s.fwe[v.Name] {
			continue
		}
		body := s.bodies[v.Name]
		if body == nil || !body.Usable() {
			continue
		}
		name := v.Name
		spentFn := func(id int64, epoch uint64) bool {
			epoch2, ok := s.spent[name][id]
			return ok && epoch2 == epoch
		}
		sig := BackendSignals{BusySlots: v.BusySlots, FreeSlots: len(v.Free)}
		// Credit and pins ride only on the endpoints the contract defines
		// fwe_slot for: any other slot path (embeddings, rerank) still
		// scores from the engine's rates, but earns no credit and spends no
		// slot, so a stream of them cannot pin the backend's slots shut.
		if r.Pinnable && !r.Unpinned[name] {
			fit := fwesignals.Fit{
				PromptTokens: r.PromptTokens,
				NeedTokens:   r.NeedTokens,
				MinSlotCtx:   r.MinSlotCtx,
			}
			if tokens, pin, ok := fwesignals.Credit(body, r.Chain, fit, spentFn); ok {
				sig.CachedPrefix, sig.Pin, sig.Pinned = tokens, pin, true
			} else if pin, ok := fwesignals.PinFor(body, fit, spentFn); ok {
				sig.Pin, sig.Pinned = pin, true
			}
		}
		sig.PrefillTokS, sig.DecodeTokS = fwesignals.Rates(body, v.BusySlots)
		out[name] = sig
	}
	return out
}

// Record folds a finished request's observed rates into every backend's
// history, fwe backends included: while a backend's body is usable its
// Signals entry reads only the body's rates, and when it is not (no body
// yet, a failing poll), the router's own measurements keep an estimate
// alive.
func (s *fweSignals) Record(backend string, samp Sample) {
	s.llama.Record(backend, samp)
}
