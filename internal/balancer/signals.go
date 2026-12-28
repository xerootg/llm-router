// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import "github.com/xerootg/llm-router/internal/fwesignals"

// BackendSignals is one backend's measured or estimated state as the placement
// scorers see it. Every field says what the router knows or can estimate right
// now; a zero rate means "unknown", never "instant".
type BackendSignals struct {
	// CachedPrefix is how many tokens of this request's prompt the backend's
	// prompt cache plausibly holds already.
	CachedPrefix int
	// Pin names the fwe slot the credit or the fallback choice landed on, and
	// Pinned says there is one. No pin when Pinned is false.
	Pin    fwesignals.Pin
	Pinned bool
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

// Sampler is a SignalSource that learns from finished requests. The balancer
// records a sample for every measured response.
type Sampler interface {
	SignalSource
	Record(backend string, s Sample)
}
