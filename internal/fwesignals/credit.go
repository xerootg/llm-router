// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

// reuseClaim is the only reuse level this contract version emits; anything
// else (unknown, null, omitted or a value reserved for a later version)
// counts as nothing reusable.
const reuseClaim = "full_resident_prefix"

// Credit returns the cached-token credit a spec-following router gives a
// request with the chain chain, taken from the parsed signals body signals
// (§Matching): the largest cached_tokens among the slots whose whole chain is
// a prefix of the request's, and the id of the slot that earned it (-1 when
// nothing matched). A partial prefix match counts as nothing: the engine can
// only reuse a slot's resident cache whole. Every deviation — a schema
// version other than 3, a draining server or one that does not say, a slot
// without the reuse claim or without a chain, a slot without a usable id, a
// token count that is missing or not a non-negative integer — contributes
// zero, so the router can only under-count.
func Credit(signals *Signals, chain []string) (int, int64) {
	if len(chain) == 0 || signals == nil || !signals.Usable() {
		return 0, -1
	}
	best, bestSlot := 0, int64(-1)
	for _, slot := range signals.Slots {
		if !slot.HasID || !slot.HasCached {
			continue
		}
		if slot.Reuse != reuseClaim || len(slot.Hashes) == 0 {
			continue
		}
		if len(slot.Hashes) > len(chain) {
			continue
		}
		match := true
		for i, hash := range slot.Hashes {
			if hash != chain[i] {
				match = false
				break
			}
		}
		if match && slot.CachedTokens > best {
			best, bestSlot = slot.CachedTokens, slot.ID
		}
	}
	return best, bestSlot
}

// Rates reads the measured throughputs a parsed signals body publishes (§Rate
// semantics): the prefill rate as it stands, and the per-stream decode rate
// for a backend the router sees as busy decoding. Bucket i of decode_tok_s
// holds the aggregate rate at i+1 concurrent streams, so the per-stream rate
// is the bucket's value divided by its stream count. A load at or past the
// deepest measured bucket reads that bucket: the engine has not measured
// deeper yet, and its deepest measurement is the best grounded estimate — an
// unknown rate here would make the backend look infinitely fast to the
// placement scorers. A body the router cannot act on — a schema version other
// than 3, a draining server or one that does not say — publishes no rates.
func Rates(signals *Signals, busy int) (prefill, decode float64) {
	if signals == nil || !signals.Usable() {
		return 0, 0
	}
	if signals.PrefillTokS != nil {
		prefill = *signals.PrefillTokS
	}
	bucket := busy
	if bucket < 0 {
		bucket = 0
	}
	if len(signals.DecodeTokS) > 0 {
		if bucket >= len(signals.DecodeTokS) {
			bucket = len(signals.DecodeTokS) - 1
		}
		for bucket >= 0 && signals.DecodeTokS[bucket] == nil {
			bucket--
		}
		if bucket >= 0 {
			decode = *signals.DecodeTokS[bucket] / float64(bucket+1)
		}
	}
	return prefill, decode
}
