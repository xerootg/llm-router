// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

// reuseClaim is the only reuse level this contract version emits; anything
// else (unknown, null, omitted or a value reserved for a later version)
// counts as nothing reusable.
const reuseClaim = "full_resident_prefix"

// Credit returns the cached-token credit a spec-following router gives a
// request with the chain chain, taken from the parsed signals body signals
// (§Matching): the largest cached_tokens among the idle slots whose whole
// chain is a prefix of the request's, the pin that holds the credit to that
// slot at the epoch the body showed, and ok (false when nothing matched or
// the body is not one the router can act on). A partial prefix match counts
// as nothing: the engine can only reuse a slot's resident cache whole. A
// slot the spent set names — the router has already sent a request pinned to
// that slot at that epoch and does not know the pair free again — is not
// eligible: its cache may be gone. Every deviation — a schema version other
// than 5, a draining server or one that does not say, a body without an
// instance, a slot without the reuse claim or without a chain, a slot that
// is not idle or without a usable id or epoch, a token count that is missing
// or not a non-negative integer — contributes zero, so the router can only
// under-count.
func Credit(signals *Signals, chain []string, spent Spent) (tokens int, pin Pin, ok bool) {
	if len(chain) == 0 || signals == nil || !signals.Usable() {
		return 0, Pin{}, false
	}
	best := 0
	var bestSlot *Slot
	for i := range signals.Slots {
		slot := &signals.Slots[i]
		if !slot.HasID || !slot.HasEpoch || !slot.HasCached {
			continue
		}
		if slot.State != "idle" || slot.Reuse != reuseClaim || len(slot.Hashes) == 0 {
			continue
		}
		if spent != nil && spent(slot.ID, slot.Epoch) {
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
			best, bestSlot = slot.CachedTokens, slot
		}
	}
	if bestSlot == nil {
		return 0, Pin{}, false
	}
	return best, Pin{Instance: signals.Instance, ID: bestSlot.ID, Epoch: bestSlot.Epoch}, true
}

// PinFor returns the pin a spec-following router gives a request it could not
// credit against any slot (§Slot pinning, the uncredited choice): the idle
// slot whose (id, epoch) pair the spent set does not name, chosen to lose the
// least — a slot with no prefix first (nothing resident to evict), then the
// fewest cached tokens, then the epoch admitted longest ago, then the lowest
// id. ok is false when every idle slot is already spent, in which
// case the request is sent unpinned with no credit: that can only cost
// someone else's pin a 409, never a reuse the router counted on.
func PinFor(signals *Signals, spent Spent) (pin Pin, ok bool) {
	if signals == nil || !signals.Usable() {
		return Pin{}, false
	}
	var choice *Slot
	for i := range signals.Slots {
		slot := &signals.Slots[i]
		if !slot.HasID || !slot.HasEpoch || slot.State != "idle" {
			continue
		}
		if spent != nil && spent(slot.ID, slot.Epoch) {
			continue
		}
		if choice == nil || pinForLess(slot, choice) {
			choice = slot
		}
	}
	if choice == nil {
		return Pin{}, false
	}
	return Pin{Instance: signals.Instance, ID: choice.ID, Epoch: choice.Epoch}, true
}

// pinForLess orders two uncredited-choice candidates the way §Slot pinning
// ranks them: no resident prefix first, then fewer cached tokens, then the
// older admission, then the lower id.
func pinForLess(a, b *Slot) bool {
	if (len(a.Hashes) == 0) != (len(b.Hashes) == 0) {
		return len(a.Hashes) == 0
	}
	aCached, bCached := 0, 0
	if a.HasCached {
		aCached = a.CachedTokens
	}
	if b.HasCached {
		bCached = b.CachedTokens
	}
	if aCached != bCached {
		return aCached < bCached
	}
	if a.Epoch != b.Epoch {
		return a.Epoch < b.Epoch
	}
	return a.ID < b.ID
}

// Rates reads the measured throughputs a parsed signals body publishes (§Rate
// semantics): the prefill rate as it stands, and the per-stream decode rate a
// new request should expect beside busy streams already decoding. Bucket i of
// decode_tok_s holds the aggregate rate at i+1 concurrent streams, so the
// request reads bucket busy and splits its aggregate over busy+1 streams.
// When that bucket is not measured (null, or past the deepest measurement),
// the deepest measured bucket below it is read instead, still split over
// busy+1 streams: the aggregate is assumed not to grow past what the engine
// has measured, which can only make the estimate slower than the truth,
// never faster. An unknown rate here would make the backend look infinitely
// fast to the placement scorers. A body the router cannot act on — a schema
// version other than 5, a draining server or one that does not say, a body
// without an instance — publishes no rates.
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
			decode = *signals.DecodeTokS[bucket] / float64(max(busy, 0)+1)
		}
	}
	return prefill, decode
}
