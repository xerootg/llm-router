// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"unicode/utf8"
)

// Signals is a parsed scheduler-signals body (schema version 5), the form
// Credit and Rates read. Parse accepts a body once, when the poll stores it;
// the readers then answer from the parsed form on every decision.
//
// Parse is strict where the contract is exact: the body must be valid UTF-8
// with no lone surrogate escape and one valid JSON object, no key may repeat
// at any object level (a repeated key would
// make the reader's view depend on which occurrence wins), and a known key
// must carry the type the schema gives it. Unknown keys — including ones
// that differ from a known key only in letter case — are skipped, so a
// future schema field or a mistyped one can never be read as a value the
// router acts on. Everything else about a body — an unknown schema version,
// a draining or silent server, slots without the reuse claim — is carried as
// state the readers refuse, so that refusal stays visible instead of
// becoming a parse error.
type Signals struct {
	// SchemaVersion is the body's schema_version number literal exactly as
	// written ("" when absent or null). Only the literal 5 is the version
	// the router speaks: 5.0, 5e0 and 50e-1 denote the same number but are
	// not the integer the contract specifies, and the reference router
	// refuses them. Older bodies (4 and below) predate pinning: their
	// cached_tokens means something a pin cannot make true.
	SchemaVersion string
	// Instance is the server instance the body names, and "" unless the
	// value is a string of exactly 16 lower-case hex characters — the shape
	// fwe_slot.instance must take for the engine to compare it at all. A
	// different value means a different process: nothing learned from an
	// earlier instance applies.
	Instance string
	// Draining reports the draining field: false only when the field is
	// present with the JSON value false. Missing and null read as absent —
	// a body that does not say whether the server drains earns nothing.
	Draining Draining
	// Slots is the body's slot table, in body order.
	Slots []Slot
	// PrefillTokS is the reported prefill rate: nil when absent, null or not
	// a number (the engine publishes null until its first request finishes).
	PrefillTokS *float64
	// DecodeTokS holds the decode-rate buckets: element i is the aggregate
	// rate at i+1 concurrent streams, and a nil element means no measurement
	// at that depth.
	DecodeTokS []*float64
}

// Draining is the state of a signals body's draining field.
type Draining uint8

const (
	// DrainingAbsent covers a missing field and a null one: the body does
	// not commit to accepting work, so it earns nothing.
	DrainingAbsent Draining = iota
	// DrainingFalse is the field present with the value false.
	DrainingFalse
	// DrainingTrue is the field present with the value true.
	DrainingTrue
)

// Usable reports whether a body may earn credit, pins and rates at all: the
// schema version the router speaks, a server that says it is not draining,
// and an instance a pin could name.
func (s *Signals) Usable() bool {
	return s.SchemaVersion == "5" && s.Draining == DrainingFalse && s.Instance != ""
}

// Slot is one engine slot of a parsed body.
type Slot struct {
	// ID is the slot's conversation index, stable while the server runs.
	// A non-number (including null) or a number that is not an int64
	// integer literal is a parse error. HasID is false when the field is
	// absent or negative; a slot without an id earns nothing, because a
	// grant could not be recorded against it.
	ID    int64
	HasID bool
	// NCtx is the slot's context window in tokens. A non-number (including
	// null) or a number that is not an int64 integer literal is a parse
	// error. HasNCtx is false when the field is absent or not positive.
	NCtx    int
	HasNCtx bool
	// CachedTokens is the token count the slot reports as resident. A
	// non-number other than null, or a number that is not an int64 integer
	// literal, is a parse error. HasCached is false when the field is
	// absent or null.
	CachedTokens int
	HasCached    bool
	// Reuse is the slot's reuse claim ("" when absent or null).
	Reuse string
	// Hashes is the slot's prefix chain, empty when absent or null.
	Hashes []string
	// State is the slot's work state ("" when absent or null): idle means no
	// request runs there, so the resident cache the body reports is the one
	// a request would find.
	State string
	// Epoch is the server-wide admission number of the request the slot
	// last admitted. A non-number (including null) is a parse error.
	// HasEpoch is false when the field is absent, or not an integer the
	// decoder takes (an Int64 of at least 0: negative, fractional, or
	// beyond int64 all leave HasEpoch false); a slot without an epoch is
	// one no pin can name, because the engine refuses a pin whose epoch
	// it cannot compare.
	Epoch    uint64
	HasEpoch bool
}

// Parse reads one signals body. It fails when the body is not valid UTF-8,
// when any string escapes half of a surrogate pair, when the body is not a
// single JSON object, when any object repeats a key, or when a known key
// carries the wrong type; the error names the reason. The first two are
// checked over the whole body before parsing, because encoding/json would
// replace either with U+FFFD and accept the body, while RFC 8259 text must
// be UTF-8 and the reference router refuses both.
func Parse(body []byte) (*Signals, error) {
	if !utf8.Valid(body) {
		return nil, errors.New("body is not valid UTF-8")
	}
	if hasLoneSurrogate(string(body)) {
		return nil, errors.New("body escapes a lone UTF-16 surrogate")
	}
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	tok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("read body: %w", err)
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return nil, fmt.Errorf("body is %s, want an object", tokenKind(tok))
	}
	s := &Signals{}
	if err := decodeBody(dec, s); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, fmt.Errorf("trailing data after the body")
	}
	return s, nil
}

// decodeBody walks the top-level object's members into s. The opening '{'
// has been consumed; the closing one is consumed here.
func decodeBody(dec *json.Decoder, s *Signals) error {
	seen := map[string]bool{}
	for dec.More() {
		key, err := objectKey(dec, seen)
		if err != nil {
			return err
		}
		switch key {
		case "schema_version":
			n, ok, err := numberOrNil(dec)
			if err != nil {
				return fmt.Errorf("schema_version: %w", err)
			}
			if ok {
				s.SchemaVersion = n.String()
			}
		case "instance":
			tok, err := dec.Token()
			if err != nil {
				return fmt.Errorf("instance: %w", err)
			}
			v, ok := tok.(string)
			if !ok {
				return fmt.Errorf("instance: %s, want a string", tokenKind(tok))
			}
			if len(v) == 16 && hexInstance(v) {
				s.Instance = v
			}
		case "draining":
			tok, err := dec.Token()
			if err != nil {
				return fmt.Errorf("draining: %w", err)
			}
			switch v := tok.(type) {
			case bool:
				if v {
					s.Draining = DrainingTrue
				} else {
					s.Draining = DrainingFalse
				}
			case nil:
				s.Draining = DrainingAbsent
			default:
				return fmt.Errorf("draining: %s, want true, false or null", tokenKind(tok))
			}
		case "slots":
			if err := decodeSlots(dec, s); err != nil {
				return err
			}
		case "rates":
			if err := decodeRates(dec, s); err != nil {
				return err
			}
		default:
			if err := skipValue(dec); err != nil {
				return fmt.Errorf("%s: %w", key, err)
			}
		}
	}
	_, err := dec.Token() // the closing '}'
	return err
}

// decodeSlots walks the slots array into s. A null array reads as no slots.
func decodeSlots(dec *json.Decoder, s *Signals) error {
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("slots: %w", err)
	}
	if tok == nil {
		return nil
	}
	if d, ok := tok.(json.Delim); !ok || d != '[' {
		return fmt.Errorf("slots: %s, want an array", tokenKind(tok))
	}
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return fmt.Errorf("slots: %w", err)
		}
		if d, ok := tok.(json.Delim); !ok || d != '{' {
			return fmt.Errorf("slots: %s, want an object", tokenKind(tok))
		}
		slot := Slot{}
		if err := decodeSlot(dec, &slot); err != nil {
			return err
		}
		s.Slots = append(s.Slots, slot)
	}
	_, err = dec.Token() // the closing ']'
	return err
}

// decodeSlot walks one slot object's members. The opening '{' has been
// consumed; the closing one is consumed here.
func decodeSlot(dec *json.Decoder, slot *Slot) error {
	seen := map[string]bool{}
	for dec.More() {
		key, err := objectKey(dec, seen)
		if err != nil {
			return err
		}
		switch key {
		case "id":
			n, err := jsonNumber(dec)
			if err != nil {
				return fmt.Errorf("slot id: %w", err)
			}
			id, err := n.Int64()
			if err != nil {
				return fmt.Errorf("slot id: %s is not an integer", n.String())
			}
			if id >= 0 {
				slot.ID, slot.HasID = id, true
			}
		case "n_ctx":
			n, err := jsonNumber(dec)
			if err != nil {
				return fmt.Errorf("slot n_ctx: %w", err)
			}
			ctx, err := n.Int64()
			if err != nil {
				return fmt.Errorf("slot n_ctx: %s is not an integer", n.String())
			}
			if ctx > 0 && ctx <= int64(math.MaxInt) {
				slot.NCtx, slot.HasNCtx = int(ctx), true
			}
		case "cached_tokens":
			n, ok, err := numberOrNil(dec)
			if err != nil {
				return fmt.Errorf("slot cached_tokens: %w", err)
			}
			if ok {
				tokens, err := n.Int64()
				if err != nil {
					return fmt.Errorf("slot cached_tokens: %s is not an integer", n.String())
				}
				slot.CachedTokens, slot.HasCached = int(tokens), true
			}
		case "reuse":
			tok, err := dec.Token()
			if err != nil {
				return fmt.Errorf("slot reuse: %w", err)
			}
			switch v := tok.(type) {
			case string:
				slot.Reuse = v
			case nil:
			default:
				return fmt.Errorf("slot reuse: %s, want a string or null", tokenKind(tok))
			}
		case "state":
			tok, err := dec.Token()
			if err != nil {
				return fmt.Errorf("slot state: %w", err)
			}
			switch v := tok.(type) {
			case string:
				slot.State = v
			case nil:
			default:
				return fmt.Errorf("slot state: %s, want a string or null", tokenKind(tok))
			}
		case "epoch":
			n, err := jsonNumber(dec)
			if err != nil {
				return fmt.Errorf("slot epoch: %w", err)
			}
			if v, err := n.Int64(); err == nil && v >= 0 {
				slot.Epoch, slot.HasEpoch = uint64(v), true
			}
		case "prefix":
			if err := decodePrefix(dec, slot); err != nil {
				return err
			}
		default:
			if err := skipValue(dec); err != nil {
				return fmt.Errorf("slot %s: %w", key, err)
			}
		}
	}
	_, err := dec.Token() // the closing '}'
	return err
}

// decodePrefix walks one slot's prefix object: the chain hashes; tokens is
// skipped (the count is the slot's cached_tokens). A null prefix reads as
// none.
func decodePrefix(dec *json.Decoder, slot *Slot) error {
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("slot prefix: %w", err)
	}
	if tok == nil {
		return nil
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return fmt.Errorf("slot prefix: %s, want an object", tokenKind(tok))
	}
	seen := map[string]bool{}
	for dec.More() {
		key, err := objectKey(dec, seen)
		if err != nil {
			return err
		}
		switch key {
		case "hashes":
			tok, err := dec.Token()
			if err != nil {
				return fmt.Errorf("slot prefix hashes: %w", err)
			}
			if d, ok := tok.(json.Delim); !ok || d != '[' {
				return fmt.Errorf("slot prefix hashes: %s, want an array", tokenKind(tok))
			}
			for dec.More() {
				tok, err := dec.Token()
				if err != nil {
					return fmt.Errorf("slot prefix hashes: %w", err)
				}
				h, ok := tok.(string)
				if !ok {
					return fmt.Errorf("slot prefix hashes: %s, want a string", tokenKind(tok))
				}
				slot.Hashes = append(slot.Hashes, h)
			}
			if _, err := dec.Token(); err != nil { // the closing ']'
				return fmt.Errorf("slot prefix hashes: %w", err)
			}
		default:
			if err := skipValue(dec); err != nil {
				return fmt.Errorf("slot prefix %s: %w", key, err)
			}
		}
	}
	_, err = dec.Token() // the closing '}'
	return err
}

// decodeRates walks the rates object into s. A null object reads as none.
func decodeRates(dec *json.Decoder, s *Signals) error {
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("rates: %w", err)
	}
	if tok == nil {
		return nil
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return fmt.Errorf("rates: %s, want an object", tokenKind(tok))
	}
	seen := map[string]bool{}
	for dec.More() {
		key, err := objectKey(dec, seen)
		if err != nil {
			return err
		}
		switch key {
		case "prefill_tok_s":
			n, ok, err := numberOrNil(dec)
			if err != nil {
				return fmt.Errorf("rates prefill_tok_s: %w", err)
			}
			if ok {
				v, err := n.Float64()
				if err != nil {
					return fmt.Errorf("rates prefill_tok_s: %s is not a float64", n.String())
				}
				s.PrefillTokS = &v
			}
		case "decode_tok_s":
			if err := decodeDecodeBuckets(dec, s); err != nil {
				return err
			}
		default:
			if err := skipValue(dec); err != nil {
				return fmt.Errorf("rates %s: %w", key, err)
			}
		}
	}
	_, err = dec.Token() // the closing '}'
	return err
}

// decodeDecodeBuckets walks the decode_tok_s array of rates-or-null. A null
// array reads as no buckets.
func decodeDecodeBuckets(dec *json.Decoder, s *Signals) error {
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("rates decode_tok_s: %w", err)
	}
	if tok == nil {
		return nil
	}
	if d, ok := tok.(json.Delim); !ok || d != '[' {
		return fmt.Errorf("rates decode_tok_s: %s, want an array", tokenKind(tok))
	}
	for dec.More() {
		n, ok, err := numberOrNil(dec)
		if err != nil {
			return fmt.Errorf("rates decode_tok_s: %w", err)
		}
		if ok {
			v, err := n.Float64()
			if err != nil {
				return fmt.Errorf("rates decode_tok_s: %s is not a float64", n.String())
			}
			s.DecodeTokS = append(s.DecodeTokS, &v)
		} else {
			s.DecodeTokS = append(s.DecodeTokS, nil)
		}
	}
	_, err = dec.Token() // the closing ']'
	return err
}

// objectKey reads the next member's key of an object being walked, refusing
// a key the object has already carried. dec.More must hold.
func objectKey(dec *json.Decoder, seen map[string]bool) (string, error) {
	tok, err := dec.Token()
	if err != nil {
		return "", err
	}
	key, ok := tok.(string)
	if !ok {
		return "", fmt.Errorf("object key %s, want a string", tokenKind(tok))
	}
	if seen[key] {
		return "", fmt.Errorf("duplicate key %q", key)
	}
	seen[key] = true
	return key, nil
}

// jsonNumber reads the next token as a number.
func jsonNumber(dec *json.Decoder) (json.Number, error) {
	tok, err := dec.Token()
	if err != nil {
		return "", err
	}
	n, ok := tok.(json.Number)
	if !ok {
		return "", fmt.Errorf("%s, want a number", tokenKind(tok))
	}
	return n, nil
}

// numberOrNil reads the next token as a number or null; ok reports number.
func numberOrNil(dec *json.Decoder) (json.Number, bool, error) {
	tok, err := dec.Token()
	if err != nil {
		return "", false, err
	}
	switch v := tok.(type) {
	case json.Number:
		return v, true, nil
	case nil:
		return "", false, nil
	default:
		return "", false, fmt.Errorf("%s, want a number or null", tokenKind(tok))
	}
}

// skipValue consumes one JSON value of any type, refusing duplicate keys in
// the objects it passes: a body that repeats a key anywhere is not one the
// router interprets the same way twice.
func skipValue(dec *json.Decoder) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	d, ok := tok.(json.Delim)
	if !ok {
		return nil // a scalar is already consumed
	}
	switch d {
	case '{':
		seen := map[string]bool{}
		for dec.More() {
			if _, err := objectKey(dec, seen); err != nil {
				return err
			}
			if err := skipValue(dec); err != nil {
				return err
			}
		}
		_, err = dec.Token() // the closing '}'
		return err
	case '[':
		for dec.More() {
			if err := skipValue(dec); err != nil {
				return err
			}
		}
		_, err = dec.Token() // the closing ']'
		return err
	default:
		return fmt.Errorf("unexpected %v", d)
	}
}

// hexInstance reports whether s is 16 lower-case hex characters, the shape
// fwe_slot.instance must take (§Slot pinning). The caller has checked the
// length.
func hexInstance(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// tokenKind names a token for an error message.
func tokenKind(tok json.Token) string {
	switch v := tok.(type) {
	case json.Delim:
		return string(v)
	case string:
		return "string"
	case json.Number:
		return "number " + strconv.Quote(v.String())
	case bool:
		return "boolean"
	case nil:
		return "null"
	default:
		return fmt.Sprintf("%T", tok)
	}
}
