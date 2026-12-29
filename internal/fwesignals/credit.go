// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import "math"

// reuseClaim is the only reuse level this contract version emits; anything
// else (unknown, null, omitted or a value reserved for a later version)
// counts as nothing reusable.
const reuseClaim = "full_resident_prefix"

// Fit describes the slot context window a request needs when choosing a pin.
// Zero values place no size floor beyond what the signals body reports.
type Fit struct {
	// PromptTokens is the router's prompt token estimate. On a heterogeneous
	// backend (where at least one slot offers a larger n_ctx), a slot with
	// n_ctx <= PromptTokens cannot admit the prompt without a 409 slot_ctx
	// refusal, so neither Credit nor PinFor selects it.
	PromptTokens int
	// NeedTokens is the context window an uncredited request wants for prompt
	// plus output. PinFor considers only slots whose n_ctx satisfies NeedTokens
	// (or equals the backend's largest slot) and prefers smaller fitting n_ctx
	// first so short requests do not occupy deep-context slots.
	NeedTokens int
	// MinSlotCtx is a strict lower bound on slot.NCtx learned from a prior
	// 409 slot_ctx refusal (refused_n_ctx + 1). Any slot without a known
	// n_ctx >= MinSlotCtx is skipped even when it is the backend's largest slot.
	MinSlotCtx int
}

// Credit returns the cached-token credit a spec-following router gives a
// request with the chain chain and context requirement fit, taken from the
// parsed signals body signals (§Matching): the largest cached_tokens among the
// eligible idle slots whose whole chain is a prefix of the request's, the pin
// that holds the credit to that slot at the epoch the body showed, and ok
// (false when nothing matched or the body is not one the router can act on). A
// partial prefix match counts as nothing: the engine can only reuse a slot's
// resident cache whole. A slot the spent set names — the router has already
// sent a request pinned to that slot at that epoch and does not know the pair
// free again — is not eligible: its cache may be gone. A slot below
// fit.MinSlotCtx, or smaller than the backend's largest slot with
// n_ctx <= fit.PromptTokens, is skipped so the router never credits a cache in
// a slot whose context window cannot admit the prompt. Equal cached_tokens ties
// prefer a slot that satisfies the request's full context need, then smaller
// n_ctx, then body order. Every deviation — a schema version other than 5, a
// draining server or one that does not say, a body without an instance, a slot
// without the reuse claim or without a chain, a slot that is not idle or
// without a usable id or epoch, a token count that is missing or not a
// positive integer — contributes zero, so the router can only under-count.
func Credit(signals *Signals, chain []string, fit Fit, spent Spent) (tokens int, pin Pin, ok bool) {
	if len(chain) == 0 || signals == nil || !signals.Usable() {
		return 0, Pin{}, false
	}
	top := maxSlotNCtx(signals)
	need := fitNeed(fit)
	var bestSlot *Slot
	for i := range signals.Slots {
		slot := &signals.Slots[i]
		if !slot.HasID || !slot.HasEpoch || !slot.HasCached || slot.CachedTokens <= 0 {
			continue
		}
		if slot.State != "idle" || slot.Reuse != reuseClaim || len(slot.Hashes) == 0 {
			continue
		}
		if fit.MinSlotCtx > 0 && (!slot.HasNCtx || slot.NCtx < fit.MinSlotCtx) {
			continue
		}
		if fit.PromptTokens > 0 && slot.HasNCtx && slot.NCtx < top && fit.PromptTokens >= slot.NCtx {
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
		if match && (bestSlot == nil || creditBetter(slot, bestSlot, need, top)) {
			bestSlot = slot
		}
	}
	if bestSlot == nil {
		return 0, Pin{}, false
	}
	return bestSlot.CachedTokens, Pin{Instance: signals.Instance, ID: bestSlot.ID, Epoch: bestSlot.Epoch}, true
}

// PinFor returns the pin a spec-following router gives a request it could not
// credit against any slot (§Slot pinning, the uncredited choice): the fitting
// idle slot whose (id, epoch) pair the spent set does not name, chosen to keep
// larger context windows open and lose the least — smallest fitting n_ctx
// first, then a slot with no prefix (nothing resident to evict), then the
// fewest cached tokens, then the epoch admitted longest ago, then the lowest
// id. ok is false when every fitting idle slot is already spent (or no idle
// slot satisfies fit), in which case the request is sent unpinned with no
// credit: that can only cost someone else's pin a 409, never a reuse the
// router counted on.
func PinFor(signals *Signals, fit Fit, spent Spent) (pin Pin, ok bool) {
	if signals == nil || !signals.Usable() {
		return Pin{}, false
	}
	top := maxSlotNCtx(signals)
	need := fitNeed(fit)
	var choice *Slot
	for i := range signals.Slots {
		slot := &signals.Slots[i]
		if !slot.HasID || !slot.HasEpoch || slot.State != "idle" {
			continue
		}
		if fit.MinSlotCtx > 0 && (!slot.HasNCtx || slot.NCtx < fit.MinSlotCtx) {
			continue
		}
		if !slotFitsNeed(slot, need, top) {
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

// maxSlotNCtx returns the largest positive n_ctx reported across every slot of
// signals (busy slots included), or 0 when no slot reports one.
func maxSlotNCtx(signals *Signals) int {
	top := 0
	for i := range signals.Slots {
		if signals.Slots[i].HasNCtx && signals.Slots[i].NCtx > top {
			top = signals.Slots[i].NCtx
		}
	}
	return top
}

// fitNeed resolves the context window tokens an uncredited slot must offer:
// at least fit.NeedTokens and fit.PromptTokens+1 (one token of generation room)
// when either is positive. Callers check fit.MinSlotCtx separately against
// every slot, including the backend's largest slot.
func fitNeed(fit Fit) int {
	need := max(fit.NeedTokens, 0)
	if fit.PromptTokens > 0 {
		if fit.PromptTokens == math.MaxInt {
			need = math.MaxInt
		} else {
			need = max(need, fit.PromptTokens+1)
		}
	}
	return need
}

// slotFitsNeed reports whether slot can serve a request needing need context
// tokens on a backend whose largest slot window is top: either no positive need
// was given, the slot reports no n_ctx, the slot's n_ctx is at least need, or
// the slot is already as large as any slot on the backend.
func slotFitsNeed(slot *Slot, need, top int) bool {
	if need <= 0 || !slot.HasNCtx || slot.NCtx >= top {
		return true
	}
	return slot.NCtx >= need
}

// slotNCtxKey maps a slot's context window to a total-order sort key where
// smaller known windows sort first and unknown windows sort last.
func slotNCtxKey(slot *Slot) uint64 {
	if slot.HasNCtx {
		return uint64(slot.NCtx)
	}
	return math.MaxUint64
}

// creditBetter reports whether candidate slot a beats current best slot b:
// strictly more cached tokens first, then satisfying need, then smaller n_ctx.
// An exact tie returns false so the first matching slot in body order wins.
func creditBetter(a, b *Slot, need, top int) bool {
	if a.CachedTokens != b.CachedTokens {
		return a.CachedTokens > b.CachedTokens
	}
	aFits, bFits := slotFitsNeed(a, need, top), slotFitsNeed(b, need, top)
	if aFits != bFits {
		return aFits
	}
	return slotNCtxKey(a) < slotNCtxKey(b)
}

// pinForLess orders two fitting uncredited-choice candidates: smaller n_ctx
// first (keeping larger windows free for larger prompts), then no resident
// prefix, then fewer cached tokens, then the older admission, then the lower
// id.
func pinForLess(a, b *Slot) bool {
	if aCtx, bCtx := slotNCtxKey(a), slotNCtxKey(b); aCtx != bCtx {
		return aCtx < bCtx
	}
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
