// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import "strconv"

// BackendSignals is one backend's measured or estimated state as the placement
// scorers see it. Every field says what the router knows or can estimate right
// now; a zero rate means "unknown", never "instant".
type BackendSignals struct {
	// CachedPrefix is how many tokens of this request's prompt the backend's
	// prompt cache plausibly holds already.
	CachedPrefix int
	// MatchedSlot is the slot that earned CachedPrefix, or no slot (the zero
	// value) when none did. The balancer records the route against it when
	// the request is placed here, so the slot cannot earn credit again until
	// a signals body shows the engine took the request or the request ended.
	MatchedSlot SlotRef
	// BusySlots and FreeSlots are the live capacity picture (the same numbers
	// the view carries, so a source that has nothing better can copy them).
	BusySlots int
	FreeSlots int
	// PrefillTokS is the estimated prefill throughput in uncached prompt
	// tokens per second of prefill wall time. 0 = unknown.
	PrefillTokS float64
	// DecodeTokS is the estimated per-stream decode throughput in tokens per
	// second at the backend's current load. 0 = unknown.
	DecodeTokS float64
}

// SignalSource provides the per-backend signals the placement scorers weigh.
// The balancer defines this interface at its consumer edge; a source estimates
// from the live views and the request, plus whatever history it keeps.
type SignalSource interface {
	// Signals returns one entry per view. A missing entry scores as all-unknown.
	Signals(views []View, r Request) map[string]BackendSignals
}

// Sample is one finished request's observed rates, recorded into a source's
// history. A zero rate means the observation was not measurable.
type Sample struct {
	PrefillTokS float64
	DecodeTokS  float64
}

// SlotRef names one signals slot by its id, or no slot. The zero value is no
// slot, so a decision or a signals entry that never sets it can never name
// slot 0 by accident; a slot is named only through SlotAt.
type SlotRef struct {
	id  int64
	set bool
}

// SlotAt names the slot with the given id.
func SlotAt(id int64) SlotRef { return SlotRef{id: id, set: true} }

// ID returns the slot's id; ok is false for no slot.
func (s SlotRef) ID() (id int64, ok bool) { return s.id, s.set }

// String renders the slot id, or "none".
func (s SlotRef) String() string {
	if !s.set {
		return "none"
	}
	return strconv.FormatInt(s.id, 10)
}

// Sampler is a SignalSource that learns from finished requests. The balancer
// records a sample for every measured response.
type Sampler interface {
	SignalSource
	Record(backend string, s Sample)
}
