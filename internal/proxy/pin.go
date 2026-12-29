// SPDX-License-Identifier: AGPL-3.0-only

package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"strconv"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

// maxSlotConflicts bounds the 409 retries one request makes against one
// backend before it is sent there unpinned with no credit: each retry costs a
// round trip, and repeated conflicts mean another client is taking those
// slots faster than the signals poll shows it.
const maxSlotConflicts = 2

// isPinnablePath reports whether the router attaches fwe_slot on path. Only
// OpenAI chat and text completions are pinned by the router: POST /v1/messages
// reuses in-slot token prefixes at engine admission without publishing an
// OpenAI prefix chain in signals, and non-generation paths (embeddings, rerank)
// are not part of §Slot pinning and must not spend a conversation slot's epoch.
func isPinnablePath(path string) bool {
	return path == "/v1/chat/completions" || path == "/v1/completions"
}

// jsonSpace is the whitespace JSON allows around syntax.
func jsonSpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

// withSlotPin splices the pin into the request body as its first member, the
// way the engine reads it, and returns the new body: the original bytes are
// kept exactly, so the chain the router hashed stays the chain the engine
// sees. The pin goes right after the opening brace, with a comma unless the
// object is empty. A body whose first non-whitespace byte is not the opening
// brace of an object is an error: there is no honest place to put the pin.
func withSlotPin(body []byte, p fwesignals.Pin) ([]byte, error) {
	i := 0
	for i < len(body) && jsonSpace(body[i]) {
		i++
	}
	if i >= len(body) || body[i] != '{' {
		return nil, errors.New("fwe_slot: the request body is not a JSON object")
	}
	j := i + 1
	for j < len(body) && jsonSpace(body[j]) {
		j++
	}
	pin := p.JSON()
	sep := []byte(",")
	if j < len(body) && body[j] == '}' {
		sep = nil
	}
	out := make([]byte, 0, len(body)+len(`"fwe_slot":`)+len(pin)+len(sep))
	out = append(out, body[:i+1]...)
	out = append(out, `"fwe_slot":`...)
	out = append(out, pin...)
	out = append(out, sep...)
	out = append(out, body[i+1:]...)
	return out, nil
}

// hasTopLevelKey reports whether the JSON object in body carries the given
// key at its top level. A malformed body, or one that is not an object, is an
// error; the caller treats it as not carrying the key and lets the backend
// reject the body.
func hasTopLevelKey(body []byte, key string) (bool, error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	tok, err := dec.Token()
	if err != nil {
		return false, err
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return false, errors.New("fwe_slot: the request body is not a JSON object")
	}
	for dec.More() {
		t, err := dec.Token()
		if err != nil {
			return false, err
		}
		k, ok := t.(string)
		if !ok {
			return false, errors.New("fwe_slot: the request body's top level is not keyed")
		}
		var skip json.RawMessage
		if err := dec.Decode(&skip); err != nil {
			return false, err
		}
		if k == key {
			return true, nil
		}
	}
	return false, nil
}

// slotConflict is the part of a 409 body that says the engine refused the
// pin: the slot moved, was busy, or could not fit the tokenized prompt.
type slotConflict struct {
	Error struct {
		Type string          `json:"type"`
		Code string          `json:"code"`
		Slot json.RawMessage `json:"slot"`
	} `json:"error"`
}

// readSlotConflict parses the body of a 409 response, up to the size the
// caller read; ok is true when it names a slot conflict. When error.slot
// carries a positive integer n_ctx below math.MaxInt (as on slot_ctx refusals),
// slotNCtx reports that slot window; otherwise slotNCtx is 0.
func readSlotConflict(body []byte) (code string, slotNCtx int, ok bool) {
	var c slotConflict
	if json.Unmarshal(body, &c) != nil {
		return "", 0, false
	}
	if c.Error.Type != "slot_conflict" {
		return "", 0, false
	}
	if len(c.Error.Slot) > 0 {
		var slot struct {
			NCtx json.RawMessage `json:"n_ctx"`
		}
		if json.Unmarshal(c.Error.Slot, &slot) == nil {
			raw := bytes.TrimSpace(slot.NCtx)
			if len(raw) > 0 && raw[0] != '"' {
				if n, err := strconv.ParseInt(string(raw), 10, 64); err == nil && n > 0 && n < int64(math.MaxInt) {
					slotNCtx = int(n)
				}
			}
		}
	}
	return c.Error.Code, slotNCtx, true
}

// conflictCode bounds the metric's label set: the engine's slot-conflict
// codes pass through, anything else (including none) records as "other".
func conflictCode(code string) string {
	switch code {
	case "slot_instance", "slot_epoch", "slot_busy", "slot_ctx":
		return code
	default:
		return "other"
	}
}
