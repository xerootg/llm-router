// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import "sort"

// ScorerWeights holds the configured scorer weights of the placement path.
type ScorerWeights struct {
	PrefixCache float64
	Queue       float64
	Latency     float64
}

// Total is the sum of the weights; the score is a weighted average over it.
func (w ScorerWeights) Total() float64 {
	return w.PrefixCache + w.Queue + w.Latency
}

// scoredCandidate is one candidate with its score. measured reports that
// the latency scorer is on and both of the candidate's rates are known.
type scoredCandidate struct {
	idx      int
	score    float64
	measured bool
}

// Pick runs the placement decision over the filtered candidate set: score each
// candidate with the weighted scorers, keep the conversation on its affinity
// backend unless a rival beats it by more than the margin, and return the
// winner's index in views. candidates carries the indexes into views; it has
// already been filtered on capacity, so every view in it fits the request.
//
// The returned bool reports whether the affinity safeguard chose the winner.
// Pick never returns an index that is not in candidates, and -1 only when
// candidates is empty.
func Pick(views []View, r Request, candidates []int, sig map[string]BackendSignals, w ScorerWeights, margin float64) (int, bool) {
	if len(candidates) == 0 {
		return -1, false
	}
	latency, measured := latencyScores(r, views, candidates, sig, w)
	scored := make([]scoredCandidate, len(candidates))
	for i, idx := range candidates {
		scored[i] = scoredCandidate{
			idx:      idx,
			score:    score(views[idx], r, sig[views[idx].Name], w, latency[i]),
			measured: measured[i],
		}
	}
	// On an exact tie a measured candidate goes first whatever the
	// preference order: its score rests on rates, the unmeasured one's on
	// their absence. Only then does the preference order decide.
	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
		}
		if scored[i].measured != scored[j].measured {
			return scored[i].measured
		}
		return scored[i].idx < scored[j].idx
	})
	if r.Affinity == "" {
		return scored[0].idx, false
	}
	if views[scored[0].idx].Name == r.Affinity {
		return scored[0].idx, true
	}
	for _, c := range scored {
		if views[c.idx].Name == r.Affinity {
			// The conversation's cache sits on the affinity backend: leave it
			// there unless the rival's score is better by more than the margin.
			if scored[0].score-c.score > margin {
				return scored[0].idx, false
			}
			return c.idx, true
		}
	}
	return scored[0].idx, false
}

// score weighs one backend from 0 (worst) to 1 (best). A scorer with no
// usable signal contributes 0, but its weight still divides: scores stay
// comparable across backends even when they know different amounts. latency
// is the candidate's latency score as computed across the whole candidate set
// (latencyScores), passed in because no candidate's latency can be scored on
// its own.
func score(v View, r Request, s BackendSignals, w ScorerWeights, latency float64) float64 {
	total := w.Total()
	if total <= 0 {
		return 0
	}
	var cache, queue float64
	if w.PrefixCache > 0 {
		prompt := max(r.PromptTokens, r.MinSlotCtx-1)
		cache = min(float64(s.CachedPrefix)/max(float64(prompt), 1), 1)
	}
	if w.Queue > 0 {
		queue = float64(s.FreeSlots) / float64(s.FreeSlots+s.BusySlots+1)
	}
	return (w.PrefixCache*cache + w.Queue*queue + w.Latency*latency) / total
}

// latencyScores scores the predicted latency of every candidate relative to
// the other candidates of the decision, from the rates they report. The
// fastest candidate scores 1 and a candidate predicted to take ten times
// longer scores 0.1: the ratio of two predictions keeps its weight at every
// scale, where an absolute mapping would saturate and let one free slot
// outweigh a tenfold slowdown. A backend whose prefill or decode rate is
// unknown can only be placed by guessing, and a guess must never beat a
// measurement: an unmeasured candidate scores 0 on latency, and when no
// candidate is measured every candidate scores 0, so the other scorers
// decide. A partly known backend is as unusable for prediction as a fully
// unknown one, because the missing rate is the one that dominates (a
// prefill-less estimate ignores the prompt, a decode-less one the answer).
// An unmeasured backend still gets traffic, and so its first measurements,
// through the queue scorer when it is idle enough to outweigh the latency
// term. The result is one score per candidates index, and whether that
// candidate is measured (always false with the latency scorer off).
func latencyScores(r Request, views []View, candidates []int, sig map[string]BackendSignals, w ScorerWeights) (scores []float64, measured []bool) {
	scores = make([]float64, len(candidates))
	measured = make([]bool, len(candidates))
	if w.Latency <= 0 {
		return scores, measured
	}
	seconds := make([]float64, len(candidates))
	fastest := 0.0
	anyKnown := false
	for i, idx := range candidates {
		seconds[i], measured[i] = predictedSeconds(r, sig[views[idx].Name])
		if measured[i] && (!anyKnown || seconds[i] < fastest) {
			fastest = seconds[i]
			anyKnown = true
		}
	}
	for i := range candidates {
		switch {
		case !measured[i]:
			// scores[i] stays 0.
		case seconds[i] <= 0:
			scores[i] = 1
		case fastest <= 0:
			// Another measured candidate predicted zero seconds; a positive
			// prediction scores 0 against it.
		default:
			scores[i] = fastest / seconds[i]
		}
	}
	return scores, measured
}

// predictedSeconds estimates the seconds until a finished answer on a backend
// with the given signals, from the rates it reports. The prefill work is the
// prompt the backend itself does not hold: its own reported cache credit for
// an fwe engine, the affinity estimate for the backend that served the
// conversation last, and the whole prompt for everyone else — never one
// backend's cache discount spread over the others. The decode work is the
// expected answer length capped by the request's output limit: the cap alone
// would let a generous max_tokens decide the placement by a length no answer
// reaches. ok reports whether both rates are known.
func predictedSeconds(r Request, s BackendSignals) (seconds float64, ok bool) {
	if s.PrefillTokS <= 0 || s.DecodeTokS <= 0 {
		return 0, false
	}
	prompt := max(r.PromptTokens, r.MinSlotCtx-1)
	uncached := max(float64(prompt-s.CachedPrefix), 0)
	output := max(min(r.ExpectedOutputTokens, r.NeedTokens-r.PromptTokens), 0)
	return uncached/s.PrefillTokS + float64(output)/s.DecodeTokS, true
}
