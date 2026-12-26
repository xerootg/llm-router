// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"encoding/json"
)

// reuseClaim is the only reuse level this contract version emits; anything
// else (unknown, null, omitted or a value reserved for a later version)
// counts as nothing reusable.
const reuseClaim = "full_resident_prefix"

// Credit returns the cached-token credit a spec-following router gives a
// request with the chain chain, taken from the signals body signals (§Matching):
// the largest cached_tokens among the slots whose whole chain is a prefix of
// the request's, and the id of the slot that earned it (-1 when nothing
// matched). A partial prefix match counts as nothing: the engine can only
// reuse a slot's resident cache whole. Every deviation — a schema version
// other than 3, a draining server, a malformed body, a slot without the reuse
// claim or without a chain, a token count that is missing or not a
// non-negative integer — contributes zero, so the router can only under-count.
func Credit(signals []byte, chain []string) (int, int64) {
	if len(chain) == 0 {
		return 0, -1
	}
	var body struct {
		SchemaVersion *float64     `json:"schema_version"`
		Draining      bool         `json:"draining"`
		Slots         []signalSlot `json:"slots"`
	}
	if err := json.Unmarshal(signals, &body); err != nil {
		return 0, -1
	}
	// A draining server accepts no new work, so whatever it still reports
	// would be credit spent on a 503.
	if body.SchemaVersion == nil || *body.SchemaVersion != 3 || body.Draining {
		return 0, -1
	}
	best, bestSlot := 0, int64(-1)
	for _, slot := range body.Slots {
		if slot.Reuse != reuseClaim || len(slot.Prefix.Hashes) == 0 {
			continue
		}
		if len(slot.Prefix.Hashes) > len(chain) {
			continue
		}
		match := true
		for i, hash := range slot.Prefix.Hashes {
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

type signalSlot struct {
	// ID is the slot's conversation index, stable while the server runs.
	ID int64 `json:"id"`
	// CachedTokens is the prompt tokens a request reuses from this slot when
	// the slot's whole chain prefixes the request's. A negative number is
	// never a count; the max keeps it out.
	CachedTokens int    `json:"cached_tokens"`
	Reuse        string `json:"reuse"`
	Prefix       struct {
		Hashes []string `json:"hashes"`
	} `json:"prefix"`
}

// Rates reads the measured throughputs a signals body publishes (§Rate
// semantics): the prefill rate as it stands, and the per-stream decode rate
// for a backend the router sees as busy decoding. Bucket i of decode_tok_s
// holds the aggregate rate at i+1 concurrent streams, so the per-stream rate
// is the bucket's value divided by its stream count. A load at or past the
// deepest measured bucket reads that bucket: the engine has not measured
// deeper yet, and its deepest measurement is the best grounded estimate — an
// unknown rate here would make the backend look infinitely fast to the
// placement scorers.
func Rates(signals []byte, busy int) (prefill, decode float64) {
	var body struct {
		Rates struct {
			Prefill *float64   `json:"prefill_tok_s"`
			Decode  []*float64 `json:"decode_tok_s"`
		} `json:"rates"`
	}
	if err := json.Unmarshal(signals, &body); err != nil {
		return 0, 0
	}
	if body.Rates.Prefill != nil {
		prefill = *body.Rates.Prefill
	}
	bucket := busy
	if bucket < 0 {
		bucket = 0
	}
	if len(body.Rates.Decode) > 0 {
		if bucket >= len(body.Rates.Decode) {
			bucket = len(body.Rates.Decode) - 1
		}
		for bucket >= 0 && body.Rates.Decode[bucket] == nil {
			bucket--
		}
		if bucket >= 0 {
			decode = *body.Rates.Decode[bucket] / float64(bucket+1)
		}
	}
	return prefill, decode
}
