// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import "time"

// BackendSignals is one backend's measured or estimated state as the placement
// scorers see it. Every field says what the router knows or can estimate right
// now; a zero rate means "unknown", never "instant".
type BackendSignals struct {
	// CachedPrefix is how many tokens of this request's prompt the backend's
	// prompt cache plausibly holds already.
	CachedPrefix int
	// MatchedSlot is the id of the slot that earned CachedPrefix, or -1 when
	// no slot did. The balancer records a grant against it when the request
	// is placed here, so the slot cannot earn credit again until a signals
	// body polled after the grant is stored.
	MatchedSlot int64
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

// GrantRecorder is the optional part of a signal source that tracks the slots
// the router itself takes: a request granted with credit from a slot consumes
// that slot until a signals body polled after the grant is stored.
type GrantRecorder interface {
	Grant(backend string, slot int64, at time.Time)
}

// Sampler is a SignalSource that learns from finished requests. The balancer
// records a sample for every measured response.
type Sampler interface {
	SignalSource
	Record(backend string, s Sample)
}
