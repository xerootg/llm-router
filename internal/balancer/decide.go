// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import "github.com/xerootg/llm-router/internal/fwesignals"

// Action is what to do with a request.
type Action int

// Actions.
const (
	Route Action = iota
	Queue
	Reject
)

func (a Action) String() string {
	switch a {
	case Route:
		return "route"
	case Queue:
		return "queue"
	default:
		return "reject"
	}
}

// Routing reasons, used in logs, response headers and metrics.
const (
	ReasonPriority    = "priority"      // priority client, most preferred healthy backend
	ReasonAffinity    = "affinity"      // same conversation prefix as an earlier request
	ReasonLongPrompt  = "long_prompt"   // large uncached prompt, fast-prefill backend preferred
	ReasonPreferred   = "preferred"     // the first configured backend had room
	ReasonSpill       = "spill"         // a more preferred healthy backend was full or at its cap
	ReasonFailover    = "failover"      // every more preferred backend is down
	ReasonPassthrough = "passthrough"   // a request that does not take a slot
	ReasonScored      = "scored"        // the placement scorers picked the best-scoring backend
	ReasonAllBusy     = "all_busy"      // queue: no healthy backend has room, or none is below its cap
	ReasonNoHealthy   = "no_healthy"    // queue: no backend is healthy
	ReasonTooLarge    = "too_large"     // reject: larger than any backend's slots
	ReasonUnreachable = "unreachable"   // reject: every candidate refused the connection
	ReasonPriorityFit = "priority_wait" // queue: priority request, no healthy backend can hold it
)

// View is one backend as the decision sees it.
type View struct {
	Name    string
	Healthy bool
	// Free lists the context size of every slot this router may use now. A size
	// of 0 means unknown and fits any request.
	Free []int
	// Reserve is how many free slots must stay free for priority clients.
	Reserve int
	// MaxCtx is the largest slot context of the backend (0 = unknown).
	MaxCtx int
	// AtCap is true when the router's own max_inflight for the backend is reached.
	AtCap bool
	// FastPrefill marks a backend that prefills much faster than the others
	// (fast storage, higher prompt throughput).
	FastPrefill bool
	// BusySlots is how many of the backend's slots are in use: prompts being
	// read and answers being generated, as far as the router can see. A stream
	// that just ended can leave it one high until the next /slots answer, at
	// most capacity.stale_after (where Free reads one low).
	BusySlots int
	// MaxBusySlots is the backend's max_busy_slots setting: at that many busy
	// slots it fits no new conversation. 0 leaves that to the free slots.
	MaxBusySlots int
}

// Request is what the decision needs to know about one request.
type Request struct {
	// PromptTokens is the estimated prompt size.
	PromptTokens int
	// NeedTokens is prompt plus output: the slot context the request wants.
	// Its output part is the request's output cap (max_tokens, or the
	// configured default), not the answer length to expect.
	NeedTokens int
	// ExpectedOutputTokens is the answer length the latency scorer expects
	// before the request's own cap applies: the router-wide average of the
	// answers it has streamed back, seeded from the configuration.
	ExpectedOutputTokens int
	Priority             bool
	// Affinity is the backend that last served this conversation ("" if none).
	Affinity string
	// UncachedTokens is the estimated prompt work that the affinity backend's
	// cache does not cover: the whole prompt with no affinity entry, else the
	// growth since the conversation's last request. Only the long-prompt rule
	// reads it; the latency scorer works per backend from CachedPrefix
	// instead, because every other backend must prefill the whole prompt.
	UncachedTokens int
	// Exclude lists backends that already refused this request's connection.
	Exclude map[string]bool
	// CachedTokens is how many prompt tokens the affinity backend's cache
	// plausibly holds (its last request's prompt estimate, 0 without a live
	// affinity entry). The prefix-cache scorer weighs it.
	CachedTokens int
	// Chain is the request's fwe prefix chain (§Prefix chain of the
	// scheduler-signals contract): one hash per chain element, nil when the
	// request has no chain. Only the fwe signal source reads it, to match the
	// prefixes the backends report; nil earns no fwe cache credit.
	Chain []string
	// Pinnable says the request is on an endpoint the contract defines
	// fwe_slot for (chat and text completions). False, an fwe backend is
	// still scored from its engine rates but earns no cache credit, spends
	// no pin and is sent no fwe_slot.
	Pinnable bool
	// Unpinned lists backends that get no fwe credit and no pin in this
	// decision: the router has given up pinning them for this request (their
	// slots kept conflicting with a pin it sent). The backends' rates still
	// reach the scorers.
	Unpinned map[string]bool
	// MinSlotCtx is a strict lower bound on slot n_ctx learned from a prior
	// 409 slot_ctx refusal (refused_n_ctx + 1); 0 before any refusal.
	MinSlotCtx int
}

// Decision is the routing outcome.
type Decision struct {
	Action Action
	// Index is the chosen backend's position in the view list (Route only).
	Index   int
	Backend string
	Reason  string
	// Pin names the fwe slot the decision counted on and Pinned says there is
	// one; Credit is the CachedPrefix the decision counted on the chosen
	// backend. Every route carries all three, whichever rule chose the
	// backend: the grant spends the pin, so the slot cannot be counted again
	// until a signals body proves the request took effect there.
	Pin    fwesignals.Pin
	Pinned bool
	Credit int
}

// Policy holds the tunables of Decide.
type Policy struct {
	// RejectSlack multiplies the largest slot before a request is refused as too large.
	RejectSlack float64
	// AllowDowngrade lets affinity pick a less preferred backend.
	AllowDowngrade bool
	// LongPromptTokens is the uncached prompt size at which a request prefers a
	// fast-prefill backend that has a free slot, even against affinity. 0
	// disables the rule (the config default is 16000, so a config can only turn
	// the rule off by removing the fast_prefill flags).
	LongPromptTokens int
	// Scorers enables the weighted placement path for non-priority requests
	// (filter, score, pick) when non-nil; nil keeps the preference-order pick.
	Scorers *ScorerWeights
	// AffinityMargin is how much better a non-affinity candidate must score
	// before a request leaves its affinity backend (only read with Scorers).
	AffinityMargin float64
}

// Decide picks a backend for r. Views are in preference order. It is a pure
// function: all state comes in through views and signals. A nil signals map
// scores nothing and keeps the preference-order pick.
func Decide(views []View, r Request, p Policy, sig map[string]BackendSignals) Decision {
	// The largest slot anywhere decides whether the request can ever run.
	maxAll, known := 0, true
	for _, v := range views {
		if v.MaxCtx == 0 {
			known = false
			break
		}
		maxAll = max(maxAll, v.MaxCtx)
	}
	slack := max(p.RejectSlack, 1)
	if known && float64(r.PromptTokens) > float64(maxAll)*slack {
		return Decision{Action: Reject, Index: -1, Reason: ReasonTooLarge}
	}
	need := max(r.NeedTokens, r.PromptTokens, r.MinSlotCtx)
	if known && need > maxAll {
		// The backend stops at its context; a slot as large as possible is the best fit.
		need = maxAll
	}

	usable := func(v View) bool { return v.Healthy && !r.Exclude[v.Name] }
	anyUsable, anyExcluded := false, false
	for _, v := range views {
		if usable(v) {
			anyUsable = true
		}
		if v.Healthy && r.Exclude[v.Name] {
			anyExcluded = true
		}
	}
	if !anyUsable {
		if anyExcluded {
			return Decision{Action: Reject, Index: -1, Reason: ReasonUnreachable}
		}
		return Decision{Action: Queue, Index: -1, Reason: ReasonNoHealthy}
	}

	// Every route carries the chosen backend's pin, pinned flag and credit,
	// whichever rule picked it: a priority request or a preference-order pick
	// takes the slot just as a scored one does.
	route := func(i int, reason string) Decision {
		s := sig[views[i].Name]
		return Decision{Action: Route, Index: i, Backend: views[i].Name, Reason: reason, Pin: s.Pin, Pinned: s.Pinned, Credit: s.CachedPrefix}
	}

	if r.Priority {
		// Never spilled: the first usable backend that can hold the prompt at all,
		// whatever its free slots (the backend keeps a reserve for priority clients).
		// The prompt is clamped like need above: an estimate within the reject
		// slack of the largest slot must route, since waiting cannot make it fit.
		prompt := max(r.PromptTokens, r.MinSlotCtx)
		if known {
			prompt = min(prompt, maxAll)
		}
		for i, v := range views {
			if usable(v) && (v.MaxCtx == 0 || prompt <= v.MaxCtx) {
				return route(i, ReasonPriority)
			}
		}
		return Decision{Action: Queue, Index: -1, Reason: ReasonPriorityFit}
	}

	// The weighted placement path: filter the backends that can hold the
	// request now, score them, and pick the best, keeping the conversation on
	// its affinity backend unless a rival beats it by more than the margin.
	// When nothing fits, the affinity and queue rules below decide, exactly as
	// in the preference-order path.
	if p.Scorers != nil && sig != nil {
		var candidates []int
		for i, v := range views {
			if usable(v) && fits(v, need) {
				candidates = append(candidates, i)
			}
		}
		if len(candidates) > 0 {
			i, affWon := Pick(views, r, candidates, sig, *p.Scorers, p.AffinityMargin)
			d := route(i, ReasonScored)
			if affWon {
				d.Reason = ReasonAffinity
			}
			return d
		}
	}

	// A large uncached prompt is worth reading at the fast backend's prefill
	// speed: prefer it while it has a fitting free slot, even when the
	// conversation's cache sits elsewhere (the move re-reads the prompt once and
	// then its cache is there). A request with little or no cached prefix keeps
	// the normal order, and so does everything when the fast backend is full.
	// When the affinity backend is itself fast and fits, it wins: its cache
	// already holds the prefix. The weighted placement path replaces this rule
	// with its latency scorer.
	if p.Scorers == nil && p.LongPromptTokens > 0 && r.UncachedTokens >= p.LongPromptTokens {
		pick := -1
		for i, v := range views {
			if v.FastPrefill && usable(v) && fits(v, need) {
				if v.Name == r.Affinity {
					pick = i
					break
				}
				if pick < 0 {
					pick = i
				}
			}
		}
		if pick >= 0 {
			return route(pick, ReasonLongPrompt)
		}
	}

	first := -1
	for i, v := range views {
		if usable(v) && fits(v, need) {
			first = i
			break
		}
	}
	if r.Affinity != "" {
		for i, v := range views {
			// The conversation's backend is taken at its cap too (moving it would
			// read its prompt again elsewhere); the preference order still applies.
			// When no backend fits a new conversation, its own, which has room, is
			// still where it goes rather than the queue.
			if v.Name != r.Affinity || !usable(v) || !hasRoom(v, need) {
				continue
			}
			if p.AllowDowngrade || first < 0 || i <= first {
				return route(i, ReasonAffinity)
			}
		}
	}
	if first < 0 {
		return Decision{Action: Queue, Index: -1, Reason: ReasonAllBusy}
	}
	if first == 0 {
		return route(0, ReasonPreferred)
	}
	for _, v := range views[:first] {
		if usable(v) {
			return route(first, ReasonSpill)
		}
	}
	return route(first, ReasonFailover)
}

// fits reports whether a non-priority request needing need tokens can start
// a new conversation on v now.
func fits(v View, need int) bool {
	return hasRoom(v, need) && (v.MaxBusySlots <= 0 || v.BusySlots < v.MaxBusySlots)
}

// hasRoom reports whether v has a free slot for a request needing need tokens
// that is not kept for priority clients.
func hasRoom(v View, need int) bool {
	if v.AtCap || len(v.Free) <= v.Reserve {
		return false
	}
	for _, c := range v.Free {
		if c == 0 || c >= need {
			return true
		}
	}
	return false
}
