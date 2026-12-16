// SPDX-License-Identifier: AGPL-3.0-only

package balancer

// Hysteresis turns a stream of check results into a stable up/down state: a
// healthy backend goes down after Fall failures in a row, a down backend comes
// back after Rise successes in a row.
type Hysteresis struct {
	Fall, Rise int
	Healthy    bool
	OKRun      int
	FailRun    int
}

// Observe records one check result and reports whether the state changed.
func (h *Hysteresis) Observe(ok bool) bool {
	if ok {
		h.OKRun++
		h.FailRun = 0
		if !h.Healthy && h.OKRun >= h.Rise {
			h.Healthy = true
			return true
		}
		return false
	}
	h.FailRun++
	h.OKRun = 0
	if h.Healthy && h.FailRun >= h.Fall {
		h.Healthy = false
		return true
	}
	return false
}
