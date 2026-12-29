// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"
)

// good is a well-formed schema-5 body everything else in this file is derived
// from by single-edit substitution.
const good = `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"queue_depth":0,` +
	`"slots":[{"id":0,"epoch":1,"state":"idle","n_ctx":32768,"cached_tokens":140,` +
	`"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[1]}}],` +
	`"rates":{"prefill_tok_s":912.4,"decode_tok_s":[14.8,19.0,null]}}`

// Parse reads a spec-following body with every field the router reads.
func TestParseGood(t *testing.T) {
	s, err := Parse([]byte(good))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if s.SchemaVersion != "5" {
		t.Errorf("schema version = %q, want 5", s.SchemaVersion)
	}
	if s.Instance != "9c41e07a5b3d2f18" {
		t.Errorf("instance = %q", s.Instance)
	}
	if s.Draining != DrainingFalse {
		t.Errorf("draining = %d, want false", s.Draining)
	}
	if len(s.Slots) != 1 {
		t.Fatalf("slots = %d, want 1", len(s.Slots))
	}
	slot := s.Slots[0]
	if !slot.HasID || slot.ID != 0 {
		t.Errorf("slot id = %d/%v, want 0", slot.ID, slot.HasID)
	}
	if !slot.HasNCtx || slot.NCtx != 32768 {
		t.Errorf("slot n_ctx = %d/%v, want 32768/true", slot.NCtx, slot.HasNCtx)
	}
	if slot.State != "idle" {
		t.Errorf("slot state = %q, want idle", slot.State)
	}
	if !slot.HasEpoch || slot.Epoch != 1 {
		t.Errorf("slot epoch = %d/%v, want 1", slot.Epoch, slot.HasEpoch)
	}
	if !slot.HasCached || slot.CachedTokens != 140 {
		t.Errorf("cached_tokens = %d/%v, want 140", slot.CachedTokens, slot.HasCached)
	}
	if slot.Reuse != "full_resident_prefix" {
		t.Errorf("reuse = %q", slot.Reuse)
	}
	if len(slot.Hashes) != 1 || slot.Hashes[0] != "a1b2c3d4e5f60718" {
		t.Errorf("hashes = %v", slot.Hashes)
	}
	if s.PrefillTokS == nil || *s.PrefillTokS != 912.4 {
		t.Errorf("prefill = %v, want 912.4", s.PrefillTokS)
	}
	if len(s.DecodeTokS) != 3 || s.DecodeTokS[0] == nil || *s.DecodeTokS[0] != 14.8 ||
		s.DecodeTokS[1] == nil || *s.DecodeTokS[1] != 19.0 || s.DecodeTokS[2] != nil {
		t.Errorf("decode buckets = %v", s.DecodeTokS)
	}
	if !s.Usable() {
		t.Errorf("Usable() = false for a spec-following body")
	}
}

// Unknown keys — at any level, including ones that differ from a known key
// only in letter case — are skipped, never read as values the router acts on.
func TestParseSkipsUnknown(t *testing.T) {
	for _, patch := range []struct{ name, from, to string }{
		{"top level", `"queue_depth":0`, `"queue_depth":0,"future_field":{"nested":[1,2]}`},
		{"case differs", `"schema_version":5`, `"Schema_Version":5,"schema_version":5`},
		{"inside a slot", `"n_ctx":32768`, `"n_ctx":32768,"weight":null`},
		{"inside prefix", `"tokens":[1]`, `"tokens":[1],"note":"x"`},
		{"inside rates", `"prefill_tok_s":912.4`, `"prefill_tok_s":912.4,"future":true`},
	} {
		body := strings.Replace(good, patch.from, patch.to, 1)
		if body == good {
			t.Fatalf("%s: substitution did not apply", patch.name)
		}
		got, err := Parse([]byte(body))
		if err != nil {
			t.Errorf("%s: parse: %v", patch.name, err)
			continue
		}
		if got.SchemaVersion != "5" || got.Instance != "9c41e07a5b3d2f18" || got.Draining != DrainingFalse ||
			len(got.Slots) != 1 || got.Slots[0].CachedTokens != 140 ||
			got.PrefillTokS == nil || *got.PrefillTokS != 912.4 {
			t.Errorf("%s: parsed body lost known fields: %+v", patch.name, got)
		}
	}
}

// A repeated key at any object level — the body's own or one inside a value
// the router skips — is a parse failure: which occurrence wins must never
// decide what the router reads.
func TestParseRejectsDuplicateKeys(t *testing.T) {
	rows := []struct{ name, body string }{
		{"top level", `{"schema_version":5,"schema_version":5,"draining":false}`},
		{"instance", `{"schema_version":5,"instance":"9c41e07a5b3d2f18","instance":"9c41e07a5b3d2f18","draining":false}`},
		{"slot level", `{"schema_version":5,"draining":false,"slots":[{"id":0,"id":1,"state":"idle"}]}`},
		{"slot n_ctx", `{"schema_version":5,"draining":false,"slots":[{"id":0,"n_ctx":1024,"n_ctx":2048,"state":"idle"}]}`},
		{"epoch", `{"schema_version":5,"draining":false,"slots":[{"id":0,"epoch":1,"epoch":2,"state":"idle"}]}`},
		{"prefix level", `{"schema_version":5,"draining":false,"slots":[{"id":0,"prefix":{"hashes":[],"hashes":["x"]}}]}`},
		{"rates level", `{"schema_version":5,"draining":false,"rates":{"prefill_tok_s":1,"prefill_tok_s":2}}`},
		{"inside a skipped value", `{"schema_version":5,"draining":false,"extra":{"a":1,"a":2}}`},
		{"inside a skipped array element", `{"schema_version":5,"draining":false,"extra":[{"a":1},{"a":1,"a":2}]}`},
	}
	for _, r := range rows {
		if _, err := Parse([]byte(r.body)); err == nil {
			t.Errorf("%s: duplicate key accepted: %s", r.name, r.body)
		}
	}
}

// Everything the schema fixes the shape of, Parse refuses to guess at.
func TestParseRejectsMalformed(t *testing.T) {
	rows := []struct{ name, body string }{
		{"not an object", `[1,2]`},
		{"truncated", good[:len(good)-1]},
		{"trailing data", good + `{"schema_version":5}`},
		{"wrong draining type", strings.Replace(good, `"draining":false`, `"draining":"no"`, 1)},
		{"instance not a string", strings.Replace(good, `"instance":"9c41e07a5b3d2f18"`, `"instance":5`, 1)},
		{"null instance", strings.Replace(good, `"instance":"9c41e07a5b3d2f18"`, `"instance":null`, 1)},
		{"non-integer slot id", strings.Replace(good, `"id":0`, `"id":0.5`, 1)},
		{"null slot n_ctx", strings.Replace(good, `"n_ctx":32768`, `"n_ctx":null`, 1)},
		{"string slot n_ctx", strings.Replace(good, `"n_ctx":32768`, `"n_ctx":"32768"`, 1)},
		{"fractional slot n_ctx", strings.Replace(good, `"n_ctx":32768`, `"n_ctx":32768.5`, 1)},
		{"exponent slot n_ctx", strings.Replace(good, `"n_ctx":32768`, `"n_ctx":1e5`, 1)},
		{"overflow slot n_ctx", strings.Replace(good, `"n_ctx":32768`, `"n_ctx":99999999999999999999`, 1)},
		{"epoch not a number", strings.Replace(good, `"epoch":1`, `"epoch":"1"`, 1)},
		{"null epoch", strings.Replace(good, `"epoch":1`, `"epoch":null`, 1)},
		{"state not a string", strings.Replace(good, `"state":"idle"`, `"state":1`, 1)},
		{"non-integer cached tokens", strings.Replace(good, `"cached_tokens":140`, `"cached_tokens":"140"`, 1)},
		{"hashes not strings", strings.Replace(good, `"hashes":["a1b2c3d4e5f60718"]`, `"hashes":[17]`, 1)},
		{"slots not an array", strings.Replace(good, `"slots":[{`, `"slots":{`, 1)},
		{"rates not an object", strings.Replace(good, `"rates":{`, `"rates":[`, 1)},
		{"prefill not a number", strings.Replace(good, `"prefill_tok_s":912.4`, `"prefill_tok_s":"912.4"`, 1)},
		{"decode bucket not a number", strings.Replace(good, `"decode_tok_s":[14.8,19.0,null]`, `"decode_tok_s":[14.8,"19.0"]`, 1)},
	}
	for _, r := range rows {
		if _, err := Parse([]byte(r.body)); err == nil {
			t.Errorf("%s: accepted: %s", r.name, r.body)
		}
	}
}

// Missing and null fields read as absent, and the readers refuse the body
// rather than the parser failing: a body that merely says less than the
// router wants is not malformed. A body from a schema version before
// pinning, or one whose instance is not a nameable server, parses but earns
// nothing.
func TestParseAbsentFields(t *testing.T) {
	const withInstance = `"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false`
	rows := []struct {
		name   string
		body   string
		usable bool
	}{
		{"no schema version", `{"draining":false,"instance":"9c41e07a5b3d2f18"}`, false},
		{"null schema version", `{"schema_version":null,"instance":"9c41e07a5b3d2f18","draining":false}`, false},
		{"no instance", `{"schema_version":5,"draining":false}`, false},
		{"empty instance", `{"schema_version":5,"instance":"","draining":false}`, false},
		{"short instance", `{"schema_version":5,"instance":"9c41e07a5b3d2f","draining":false}`, false},
		{"upper-case instance", `{"schema_version":5,"instance":"9C41E07A5B3D2F18","draining":false}`, false},
		{"instance with a non-hex character", `{"schema_version":5,"instance":"9c41e07a5b3d2f1g","draining":false}`, false},
		{"schema 3", `{"schema_version":3,"instance":"9c41e07a5b3d2f18","draining":false}`, false},
		{"schema 4", `{"schema_version":4,"instance":"9c41e07a5b3d2f18","draining":false}`, false},
		{"schema 6", `{"schema_version":6,"instance":"9c41e07a5b3d2f18","draining":false}`, false},
		{"no draining", `{"schema_version":5,"instance":"9c41e07a5b3d2f18"}`, false},
		{"null draining", `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":null}`, false},
		{"draining true", `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":true}`, false},
		{"no slots", `{` + withInstance + `}`, true},
		{"null slots", `{` + withInstance + `,"slots":null}`, true},
		{"slot without prefix", `{` + withInstance + `,"slots":[{"id":0,"epoch":1,"cached_tokens":1,"reuse":"full_resident_prefix"}]}`, true},
		{"null prefix", `{` + withInstance + `,"slots":[{"id":0,"epoch":1,"prefix":null}]}`, true},
		{"slot without cached tokens", `{` + withInstance + `,"slots":[{"id":0,"epoch":1}]}`, true},
		{"slot without epoch", `{` + withInstance + `,"slots":[{"id":0,"state":"idle"}]}`, true},
		{"null state", `{` + withInstance + `,"slots":[{"id":0,"epoch":1,"state":null}]}`, true},
		{"no rates", `{` + withInstance + `}`, true},
		{"null rates", `{` + withInstance + `,"rates":null}`, true},
		{"null prefill", `{` + withInstance + `,"rates":{"prefill_tok_s":null}}`, true},
	}
	for _, r := range rows {
		s, err := Parse([]byte(r.body))
		if err != nil {
			t.Errorf("%s: parse: %v", r.name, err)
			continue
		}
		if s.Usable() != r.usable {
			t.Errorf("%s: Usable() = %v, want %v", r.name, s.Usable(), r.usable)
		}
	}
	// Draining state is exact: absent and null are the same refusal, and a
	// body without a known schema version or without an instance is unusable
	// however it drains.
	if s, _ := Parse([]byte(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":null}`)); s.Draining != DrainingAbsent {
		t.Errorf("null draining read as %d, want absent", s.Draining)
	}
	if s, _ := Parse([]byte(`{"draining":false,"instance":"9c41e07a5b3d2f18"}`)); s.Usable() {
		t.Errorf("a body without a schema version must not be usable")
	}
	if s, _ := Parse([]byte(`{"schema_version":5}`)); s.Usable() {
		t.Errorf("a body that does not say whether it drains must not be usable")
	}
	if s, _ := Parse([]byte(`{"schema_version":5,"draining":false}`)); s.Usable() {
		t.Errorf("a body without an instance must not be usable")
	}
	// An upper-case or otherwise misshapen instance reads as none: a pin to
	// it could not name the server.
	if s, _ := Parse([]byte(`{"schema_version":5,"instance":"9C41E07A5B3D2F18","draining":false}`)); s.Instance != "" {
		t.Errorf("upper-case instance read as %q, want none", s.Instance)
	}
	// The epoch is the slot's admission number: a negative count or one not
	// written as an integer literal is not an epoch a pin could repeat, but
	// it is not malformed either.
	for name, epoch := range map[string]string{
		"negative":  `-1`,
		"fraction":  `1.0`,
		"exponent":  `1e2`,
		"too large": `18446744073709551616`,
	} {
		s, err := Parse([]byte(strings.Replace(good, `"epoch":1`, `"epoch":`+epoch, 1)))
		if err != nil {
			t.Fatalf("epoch %s: parse: %v", name, err)
		}
		if s.Slots[0].HasEpoch {
			t.Errorf("epoch %s read as %d, want no epoch", name, s.Slots[0].Epoch)
		}
	}
	// A negative id is not an id a grant could be recorded against: it
	// reads as no id, the way a negative epoch reads as none.
	s, err := Parse([]byte(strings.Replace(good, `"id":0`, `"id":-1`, 1)))
	if err != nil {
		t.Fatalf("negative id: parse: %v", err)
	}
	if s.Slots[0].HasID {
		t.Errorf("negative id read as %d, want no id", s.Slots[0].ID)
	}
	for name, nctx := range map[string]string{"zero": "0", "negative": "-1"} {
		s, err := Parse([]byte(strings.Replace(good, `"n_ctx":32768`, `"n_ctx":`+nctx, 1)))
		if err != nil {
			t.Fatalf("n_ctx %s: parse: %v", name, err)
		}
		if s.Slots[0].HasNCtx || s.Slots[0].NCtx != 0 {
			t.Errorf("n_ctx %s read as %d/%v, want 0/false", name, s.Slots[0].NCtx, s.Slots[0].HasNCtx)
		}
	}
	for _, pos := range []int{1, math.MaxInt} {
		s, err := Parse([]byte(strings.Replace(good, `"n_ctx":32768`, `"n_ctx":`+strconv.Itoa(pos), 1)))
		if err != nil {
			t.Fatalf("n_ctx %d: parse: %v", pos, err)
		}
		if !s.Slots[0].HasNCtx || s.Slots[0].NCtx != pos {
			t.Errorf("n_ctx %d read as %d/%v, want %d/true", pos, s.Slots[0].NCtx, s.Slots[0].HasNCtx, pos)
		}
	}
	if s, err := Parse([]byte(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[{"id":0,"epoch":1}]}`)); err != nil {
		t.Fatalf("omitted n_ctx: parse: %v", err)
	} else if s.Slots[0].HasNCtx {
		t.Errorf("omitted n_ctx read as HasNCtx=true (%d)", s.Slots[0].NCtx)
	}
}

// The numbers Parse reads survive a JSON round trip exactly: the body is
// parsed with exact number preservation, so a rate the engine publishes is
// the rate the scorers see.
func TestParseNumberExactness(t *testing.T) {
	const body = `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"rates":{"prefill_tok_s":1234567890.1234567,"decode_tok_s":[1e-7]}}`
	s, err := Parse([]byte(body))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if s.PrefillTokS == nil || *s.PrefillTokS != 1234567890.1234567 {
		t.Errorf("prefill = %v, want 1234567890.1234567", s.PrefillTokS)
	}
	if len(s.DecodeTokS) != 1 || s.DecodeTokS[0] == nil || *s.DecodeTokS[0] != 1e-7 {
		t.Errorf("decode = %v, want [1e-7]", s.DecodeTokS)
	}
}

// A negative cached_tokens is not a count: Parse carries it, Credit's
// maximum keeps it out.
func TestNegativeCachedTokensEarnNothing(t *testing.T) {
	body := strings.Replace(good, `"cached_tokens":140`, `"cached_tokens":-5`, 1)
	s, err := Parse([]byte(body))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if !s.Slots[0].HasCached {
		t.Fatalf("a negative count must still parse as a count")
	}
	chain := []string{"a1b2c3d4e5f60718"}
	if credit, _, ok := Credit(s, chain, Fit{}, nil); ok || credit != 0 {
		t.Errorf("credit = %d, want none for a negative count", credit)
	}
}

// signalsFor and the acceptance rows build their bodies through map
// marshalling; guard that every generated body still parses, so a future
// edit to the builders cannot quietly produce a body Parse refuses.
func TestGeneratedBodiesParse(t *testing.T) {
	first := []byte(`{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}`)
	turn := map[string]any{"role": "assistant", "content": "Sunny."}
	for _, schema := range []int{5, 3, 2} {
		for _, draining := range []bool{false, true} {
			body := signalsFor(t, first, turn, 140, schema, draining)
			if !json.Valid(body) {
				t.Fatalf("schema %d draining %v: generated body is not valid JSON", schema, draining)
			}
			if _, err := Parse(body); err != nil {
				t.Errorf("schema %d draining %v: parse: %v", schema, draining, err)
			}
		}
	}
}

// The five body shapes the reference router refuses and an earlier parse
// credited. Each is good with one edit; good itself earns credit, so a
// mutation that slipped through would show up as credit. A schema version
// written as any number other than the literal 5 parses (it is a number) but
// makes the body unusable; invalid UTF-8 and a lone surrogate escape are
// parse failures wherever they sit, including in a field the router skips.
func TestParseRefusesWhatTheReferenceRefuses(t *testing.T) {
	chain := []string{"a1b2c3d4e5f60718"}
	base, err := Parse([]byte(good))
	if err != nil {
		t.Fatal(err)
	}
	if tokens, _, ok := Credit(base, chain, Fit{}, nil); !ok || tokens != 140 {
		t.Fatalf("good earns %d, want 140: the rows below would prove nothing", tokens)
	}
	for _, lit := range []string{"5.0", "5e0", "50e-1"} {
		t.Run("schema_version "+lit, func(t *testing.T) {
			body := strings.Replace(good, `"schema_version":5,`, `"schema_version":`+lit+`,`, 1)
			if body == good {
				t.Fatal("substitution did not apply")
			}
			s, err := Parse([]byte(body))
			if err != nil {
				t.Fatalf("parse: %v (a number literal is a number; it should parse and be unusable)", err)
			}
			if s.Usable() {
				t.Errorf("schema_version %s is usable, want only the literal 5", lit)
			}
			if tokens, _, _ := Credit(s, chain, Fit{}, nil); tokens != 0 {
				t.Errorf("schema_version %s earns %d, want 0", lit, tokens)
			}
		})
	}
	refused := []struct{ name, from, to string }{
		{"invalid UTF-8 byte in a skipped field", `"state":"idle"`, "\"state\":\"id\xffle\""},
		{"lone high surrogate escape in a skipped field", `"state":"idle"`, `"state":"id\ud800le"`},
		{"lone low surrogate escape in a skipped field", `"state":"idle"`, `"state":"id\udc00le"`},
		{"high surrogate followed by a plain character", `"state":"idle"`, `"state":"\ud800A"`},
		{"high surrogate followed by a non-surrogate escape", `"state":"idle"`, `"state":"\ud800\u00` + `41"`},
		{"lone surrogate escape in an unknown key", `"queue_depth":0`, `"queue_depth":0,"x\ud800":1`},
	}
	for _, r := range refused {
		t.Run(r.name, func(t *testing.T) {
			body := strings.Replace(good, r.from, r.to, 1)
			if body == good {
				t.Fatal("substitution did not apply")
			}
			if _, err := Parse([]byte(body)); err == nil {
				t.Errorf("parsed, want an error: %q", body)
			}
		})
	}
	// A proper surrogate pair escape, a literal non-BMP character and a literal
	// non-ASCII character are valid — here in a field the router skips, since a
	// known field's value would stop being the value the router reads.
	for _, ok := range []string{`"note":"\ud83d\u` + `de00"`, `"note":"😀"`, `"note":"idlé"`} {
		body := strings.Replace(good, `"queue_depth":0,`, `"queue_depth":0,`+ok+`,`, 1)
		s, err := Parse([]byte(body))
		if err != nil {
			t.Errorf("%s: %v", ok, err)
			continue
		}
		if tokens, _, _ := Credit(s, chain, Fit{}, nil); tokens != 140 {
			t.Errorf("%s: earns %d, want 140", ok, tokens)
		}
	}
}
