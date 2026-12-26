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

// scoredCandidate is one candidate with its score.
type scoredCandidate struct {
	idx   int
	score float64
}

// Pick runs the placement decision over the filtered candidate set: score each
// candidate with the weighted scorers, keep the conversation on its affinity
// backend unless a rival beats it by more than the margin, and return the
// winner's index in views. need is the context the request wants; it has
// already been filtered on, so every view in candidates fits — candidates
// carries the indexes into views.
//
// The returned bool reports whether the affinity safeguard chose the winner.
// Pick never returns an index that is not in candidates, and -1 only when
// candidates is empty.
func Pick(views []View, r Request, need int, candidates []int, sig map[string]BackendSignals, w ScorerWeights, margin float64) (int, bool) {
	if len(candidates) == 0 {
		return -1, false
	}
	scored := make([]scoredCandidate, len(candidates))
	for i, idx := range candidates {
		scored[i] = scoredCandidate{idx: idx, score: score(views[idx], r, sig[views[idx].Name], w)}
	}
	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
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
// comparable across backends even when they know different amounts.
func score(v View, r Request, s BackendSignals, w ScorerWeights) float64 {
	total := w.Total()
	if total <= 0 {
		return 0
	}
	var cache, queue, latency float64
	if w.PrefixCache > 0 {
		cache = min(float64(s.CachedPrefix)/max(float64(r.PromptTokens), 1), 1)
	}
	if w.Queue > 0 {
		queue = float64(s.FreeSlots) / float64(s.FreeSlots+s.BusySlots+1)
	}
	if w.Latency > 0 {
		latency = predictedLatencyScore(r, s)
	}
	return (w.PrefixCache*cache + w.Queue*queue + w.Latency*latency) / total
}

// predictedLatencyScore turns the estimated time to a finished answer into a
// 0..1 score (1 for instant). Only the rates the backend reports enter the
// estimate; unknown ones contribute nothing rather than a guess.
func predictedLatencyScore(r Request, s BackendSignals) float64 {
	seconds := 0.0
	if s.PrefillTokS > 0 {
		uncached := max(r.UncachedTokens, 0)
		seconds += float64(uncached) / s.PrefillTokS
	}
	if s.DecodeTokS > 0 {
		output := max(r.NeedTokens-r.PromptTokens, 0)
		seconds += float64(output) / s.DecodeTokS
	}
	return 1 / (1 + seconds)
}
