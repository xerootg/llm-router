// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/zeebo/blake3"
)

// Chain computes, for a chat request body as the client sent it, the same
// prefix chain the server computes over that request's messages (§Prefix
// chain): one 16-lower-case-hex-character hash per chain element, or nil when
// the request has no chain. The request has no chain when preserve_thinking
// resolves false, when the resolved reasoning effort is one the template does
// not know, when a number literal inside messages or tools is not written in
// its canonical form, when a chain-read top-level field is repeated, when
// add_generation_prompt is neither a boolean nor null (the server refuses
// such a request), or when the body is not valid JSON. salt is the fleet salt
// (placement.signals_salt_env, already trimmed); the empty salt computes
// unkeyed hashes.
func Chain(body []byte, salt string) []string {
	seedText, elements, key, ok := chainInputs(body, salt)
	if !ok {
		return nil
	}
	hashes, _, ok := chainHashes(seedText, elements, key)
	if !ok {
		return nil
	}
	return hashes
}

// chainInputs parses a chat request body into the parts the chain hashes:
// the canonical seed record (§Seed record), one element per chain element
// (§Chain elements: the leading system and developer messages merged into the
// group that is element 0, then one element per remaining message), and the
// keying derived from the fleet salt. ok is false when the request has no
// chain or the body is not a chat request.
func chainInputs(body []byte, salt string) (seedText string, elements []any, key *[32]byte, ok bool) {
	if !utf8.Valid(body) {
		return "", nil, nil, false
	}
	if hasDuplicateTopLevelMember(body, "messages", "tools", "chat_template_kwargs",
		"reasoning_effort", "enable_thinking", "preserve_thinking", "add_generation_prompt",
		"fwe_slot") {
		return "", nil, nil, false
	}
	if salt != "" {
		k := blake3.Sum256([]byte(salt))
		key = &k
	}
	text := string(body)
	for _, member := range []string{"messages", "tools"} {
		value, found := topLevelMember(text, member)
		if !found {
			continue
		}
		if !literalsCanonical(value) || hasLoneSurrogate(value) {
			return "", nil, nil, false
		}
	}
	var req map[string]any
	if err := json.Unmarshal(body, &req); err != nil {
		return "", nil, nil, false
	}
	messages, ok := req["messages"].([]any)
	if !ok {
		return "", nil, nil, false
	}
	enable, preserve, effortValue, ok := thinkingControls(req)
	if !ok {
		return "", nil, nil, false
	}
	// §Seed record: everything but the messages that changes how the request
	// renders. tools is the request's tools value, or null without one.
	// add_generation_prompt resolves to the template's default (true) when
	// absent or null; the server refuses any other non-boolean with 400, and
	// a request that renders nowhere earns no chain. The raw text decides,
	// because an explicit null and an absent member must both read as the
	// default and a decoded map cannot tell them apart.
	genPrompt := true
	if value, found := topLevelMember(text, "add_generation_prompt"); found {
		switch strings.TrimSpace(value) {
		case "null", "true":
		case "false":
			genPrompt = false
		default:
			return "", nil, nil, false
		}
	}
	seed := map[string]any{
		"add_generation_prompt": genPrompt,
		"enable_thinking":       enable,
		"preserve_thinking":     preserve,
		"reasoning_effort":      effortValue,
		"template":              "chatml",
		"tools":                 req["tools"],
	}
	seedText, err := canonicalJSON(seed)
	if err != nil {
		return "", nil, nil, false
	}
	system := 0
	for _, m := range messages {
		obj, _ := m.(map[string]any)
		role, _ := obj["role"].(string)
		if role != "system" && role != "developer" {
			break
		}
		system++
	}
	elements = make([]any, 0, len(messages))
	if system > 0 {
		elements = append(elements, messages[:system])
	}
	elements = append(elements, messages[system:]...)
	return seedText, elements, key, true
}

// thinkingControls resolves the thinking controls the way §Thinking controls
// prescribes: the chat_template_kwargs field wins over the top-level one, a
// null or absent field counts as absent, preserve_thinking false or an
// effort the template does not know leaves the request without a chain.
func thinkingControls(req map[string]any) (enable, preserve bool, effortValue any, ok bool) {
	kwargs, _ := req["chat_template_kwargs"].(map[string]any)
	enable = true
	if v, found := boolField(kwargs, "enable_thinking"); found {
		enable = v
	} else if v, found := boolField(req, "enable_thinking"); found {
		enable = v
	}
	preserve = true
	if v, found := boolField(kwargs, "preserve_thinking"); found {
		preserve = v
	}
	if !preserve {
		return false, false, nil, false
	}
	effort := "xhigh"
	if v, found := stringField(kwargs, "reasoning_effort"); found {
		effort = v
	} else if v, found := stringField(req, "reasoning_effort"); found {
		effort = v
	}
	switch {
	case !enable:
		// With thinking off no effort renders, whatever the request sent.
		return enable, preserve, nil, true
	case effort == "xhigh" || effort == "high":
		// xhigh and high render identically.
		return enable, preserve, "xhigh", true
	case effort == "medium" || effort == "low":
		return enable, preserve, effort, true
	default:
		return false, false, nil, false
	}
}

// chainHashes runs the §Chain definition recurrence over the elements: each
// hash is BLAKE3 truncated to 8 bytes, little-endian, over the previous
// hash's 8 bytes and the element's canonical JSON, seeded by the seed
// record's canonical JSON. It returns one hex string per element and the
// running hash after the last element, which is what a chain is extended
// with.
func chainHashes(seedText string, elements []any, key *[32]byte) ([]string, uint64, bool) {
	h := blake3_64([]byte(seedText), key)
	out := make([]string, 0, len(elements))
	for _, element := range elements {
		text, err := canonicalJSON(element)
		if err != nil {
			return nil, 0, false
		}
		h = blake3_64(append(hashBytes(h), text...), key)
		out = append(out, hex16(h))
	}
	return out, h, true
}

// hashBytes renders a running hash as the 8 little-endian bytes the next
// element hashes after.
func hashBytes(h uint64) []byte {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], h)
	return buf[:]
}

// hex16 renders a chain hash: 16 lower-case hex characters.
func hex16(h uint64) string {
	const digits = "0123456789abcdef"
	var out [16]byte
	for i := 15; i >= 0; i-- {
		out[i] = digits[h&0xf]
		h >>= 4
	}
	return string(out[:])
}

// blake3_64 hashes data with BLAKE3 (keyed when key is set) and reads the
// first 8 bytes of the digest as a little-endian 64-bit integer (§Chain
// definition).
func blake3_64(data []byte, key *[32]byte) uint64 {
	if key == nil {
		s := blake3.Sum256(data)
		return binary.LittleEndian.Uint64(s[:8])
	}
	h, err := blake3.NewKeyed(key[:])
	if err != nil {
		// Unreachable: the caller's key is always 32 bytes.
		return 0
	}
	// zeebo/blake3 documents Write as never returning an error.
	_, _ = h.Write(data)
	s := h.Sum(nil)
	return binary.LittleEndian.Uint64(s[:8])
}

// boolField reads a boolean control field: absent, null or a non-boolean
// value counts as absent.
func boolField(obj map[string]any, field string) (bool, bool) {
	v, found := obj[field]
	if !found {
		return false, false
	}
	b, ok := v.(bool)
	return b, ok
}

// stringField reads a string control field: absent, null or a non-string
// value counts as absent.
func stringField(obj map[string]any, field string) (string, bool) {
	v, found := obj[field]
	if !found {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// topLevelMember returns the text of a top-level member's value in a JSON
// object body, as sent (the value's raw span, not a re-encoding).
func topLevelMember(body string, key string) (string, bool) {
	depth := 0
	valueStart := -1
	wantValue := false
	for i := 0; i < len(body); {
		switch c := body[i]; c {
		case '"':
			start := i
			i++
			for i < len(body) && body[i] != '"' {
				if body[i] == '\\' {
					i += 2
				} else {
					i++
				}
			}
			if i > len(body) {
				return "", false
			}
			i++
			if depth == 1 && valueStart < 0 {
				var name string
				if err := json.Unmarshal([]byte(body[start:min(i, len(body))]), &name); err == nil {
					wantValue = name == key
				} else {
					wantValue = false
				}
			}
			// i already sits past the closing quote; the loop's step would
			// skip the character after the string.
			continue
		case ':':
			if depth == 1 && wantValue {
				valueStart = i + 1
			}
		case '{', '[':
			depth++
		case '}', ']':
			if depth == 1 && valueStart >= 0 {
				return body[valueStart:i], true
			}
			if depth == 0 {
				return "", false
			}
			depth--
		case ',':
			if depth == 1 {
				if valueStart >= 0 {
					return body[valueStart:i], true
				}
				wantValue = false
			}
		}
		i++
	}
	return "", false
}

// hasDuplicateTopLevelMember reports whether any of fields appears more than
// once at the top level of a JSON object body. The raw-text reader
// (topLevelMember) takes the first occurrence of a member and encoding/json's
// decoder the last, so a duplicated chain-read field would give the two
// halves of the chain computation different views of one request; such a
// request earns no chain instead. A body that is not a JSON object, or whose
// walk fails for any reason, reports no duplicate — the caller's own parse
// rejects such bodies on its own.
func hasDuplicateTopLevelMember(body []byte, fields ...string) bool {
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	tok, err := dec.Token()
	if err != nil {
		return false
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return false
	}
	seen := map[string]bool{}
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return false
		}
		key, ok := tok.(string)
		if !ok {
			return false
		}
		if seen[key] {
			for _, f := range fields {
				if f == key {
					return true
				}
			}
		}
		seen[key] = true
		if err := skipValue(dec); err != nil {
			return false
		}
	}
	return false
}

// literalsCanonical reports whether every number literal in text (outside
// string literals) is written in its canonical form (§Numbers). The server
// renders the spelling the client sent, so a non-canonical spelling would
// share a chain with a request that renders to different tokens; the router
// refuses it and earns no credit for such a request.
func literalsCanonical(text string) bool {
	for _, literal := range numberLiterals(text) {
		x, err := strconv.ParseFloat(literal, 64)
		if err != nil {
			// Includes values beyond the float range, which the server's
			// parse refuses too.
			return false
		}
		if numberForm(x) != literal {
			return false
		}
	}
	return true
}

// numberLiterals collects the number tokens of text, skipping string
// literals.
func numberLiterals(text string) []string {
	var out []string
	for i := 0; i < len(text); {
		switch c := text[i]; {
		case c == '"':
			i++
			for i < len(text) && text[i] != '"' {
				if text[i] == '\\' {
					i += 2
				} else {
					i++
				}
			}
			i++
		case c == '-' || (c >= '0' && c <= '9'):
			start := i
			for i < len(text) && strings.ContainsRune("-+.eE0123456789", rune(text[i])) {
				i++
			}
			out = append(out, text[start:i])
		default:
			i++
		}
	}
	return out
}

// hasLoneSurrogate reports whether any string literal in text carries a JSON
// \u escape for an unpaired UTF-16 surrogate. Such escapes parse to U+FFFD
// here but not everywhere, so a request containing one earns no chain rather
// than a hash that depends on the parser.
func hasLoneSurrogate(text string) bool {
	for i := 0; i < len(text); {
		if text[i] != '"' {
			i++
			continue
		}
		i++
		pendingHigh := false
		for i < len(text) && text[i] != '"' {
			if text[i] == '\\' && i+1 < len(text) {
				if text[i+1] == 'u' && i+6 <= len(text) {
					if v, err := strconv.ParseUint(text[i+2:i+6], 16, 16); err == nil {
						switch {
						case v >= 0xD800 && v <= 0xDBFF:
							if pendingHigh {
								return true
							}
							pendingHigh = true
						case v >= 0xDC00 && v <= 0xDFFF:
							if !pendingHigh {
								return true
							}
							pendingHigh = false
						default:
							if pendingHigh {
								return true
							}
						}
						i += 6
						continue
					}
				}
				if pendingHigh {
					return true
				}
				i += 2
				continue
			}
			if pendingHigh {
				return true
			}
			i++
		}
		if pendingHigh {
			return true
		}
		i++
	}
	return false
}
