// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

// chainWithTurn extends a request's chain with one extra message object, the
// way the server extends a slot's chain with the assistant turn it generated
// (§Generated assistant turn). Test-only: the router itself always hashes a
// request's own messages, and slot chains come from the signals body.
func chainWithTurn(t *testing.T, body []byte, salt string, extra map[string]any) []string {
	t.Helper()
	seedText, elements, key, ok := chainInputs(body, salt)
	if !ok {
		return nil
	}
	hashes, last, ok := chainHashes(seedText, elements, key)
	if !ok {
		return nil
	}
	text, err := canonicalJSON(extra)
	if err != nil {
		return nil
	}
	return append(hashes, hex16(blake3_64(append(hashBytes(last), text...), key)))
}

// Cross-language check: the Go chain reproduces, element for element, the
// hashes the engine's Rust implementation holds in its golden fixture
// (fwe-engine crates/cli/src/serve/testdata/signals_golden.json, produced by
// the same request and the same generated turn). The fixture's tokens[] are
// lower bounds from the server's own tokenizer; the router never tokenizes
// and cannot check them.
func TestChainMatchesGoldenFixture(t *testing.T) {
	const body = `{"messages":[{"role":"system","content":"You are terse."},{"role":"user","content":"Name the moons of Mars."},{"role":"assistant","content":"Phobos and Deimos."},{"role":"user","content":"Which is larger?"}],"chat_template_kwargs":{"enable_thinking":false}}`
	raw, err := os.ReadFile("testdata/golden.json")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	var golden struct {
		Slots []struct {
			Prefix struct {
				Hashes []string `json:"hashes"`
			} `json:"prefix"`
		} `json:"slots"`
	}
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatalf("parse fixture: %v", err)
	}
	if len(golden.Slots) != 1 {
		t.Fatalf("fixture holds %d slots, want 1", len(golden.Slots))
	}
	want := golden.Slots[0].Prefix.Hashes
	turn := map[string]any{"role": "assistant", "content": "Phobos."}
	got := chainWithTurn(t, []byte(body), "", turn)
	if len(got) != len(want) {
		t.Fatalf("chain has %d hashes, fixture holds %d:\n got %v\nwant %v", len(got), len(want), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("hash %d = %s, fixture holds %s", i, got[i], want[i])
		}
	}
}

// §Thinking controls: the chat_template_kwargs field wins over the top-level
// one, a null field counts as absent, preserve_thinking false and an unknown
// effort leave no chain, high renders as xhigh, and with thinking off the
// effort is not read at all.
func TestThinkingControls(t *testing.T) {
	must := func(t *testing.T, body string) []string {
		t.Helper()
		chain := Chain([]byte(body), "")
		if chain == nil {
			t.Fatalf("no chain for %s", body)
		}
		return chain
	}
	same := func(a, b []string) bool {
		return strings.Join(a, ",") == strings.Join(b, ",")
	}
	base := `{"messages":[{"role":"user","content":"hi"}]`
	kw := func(v string) string { return base + "," + v + "}" }

	plain := must(t, base+"}")
	if got := must(t, kw(`"chat_template_kwargs":null`)); !same(got, plain) {
		t.Errorf("null kwargs must count as absent")
	}
	if got := must(t, kw(`"enable_thinking":null`)); !same(got, plain) {
		t.Errorf("null top-level enable_thinking must count as absent")
	}
	// kwargs wins over the top-level field.
	if got := must(t, kw(`"chat_template_kwargs":{"enable_thinking":true},"enable_thinking":false`)); !same(got, plain) {
		t.Errorf("chat_template_kwargs must win over the top-level field")
	}
	// With thinking off, the effort is not read: low and xhigh render alike.
	off := must(t, kw(`"chat_template_kwargs":{"enable_thinking":false}`))
	if got := must(t, kw(`"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low"}`)); !same(got, off) {
		t.Errorf("with thinking off the effort must not change the seed")
	}
	// With thinking on, high renders as xhigh but medium does not.
	xhigh := must(t, kw(`"chat_template_kwargs":{"reasoning_effort":"xhigh"}`))
	if got := must(t, kw(`"chat_template_kwargs":{"reasoning_effort":"high"}`)); !same(got, xhigh) {
		t.Errorf("high must render as xhigh")
	}
	if got := must(t, kw(`"chat_template_kwargs":{"reasoning_effort":"medium"}`)); same(got, xhigh) {
		t.Errorf("medium must render differently from xhigh")
	}
	// An effort the template does not know: no chain.
	for _, effort := range []string{"bogus", ""} {
		body := kw(`"chat_template_kwargs":{"reasoning_effort":"` + effort + `"}`)
		if chain := Chain([]byte(body), ""); chain != nil {
			t.Errorf("effort %q must leave no chain", effort)
		}
	}
	// preserve_thinking false in chat_template_kwargs: no chain, also with
	// thinking off. A top-level preserve_thinking is not one of the fields the
	// template reads, so it is ignored and the chain stays.
	for _, body := range []string{
		kw(`"chat_template_kwargs":{"preserve_thinking":false}`),
		kw(`"chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":false}`),
	} {
		if chain := Chain([]byte(body), ""); chain != nil {
			t.Errorf("preserve_thinking false must leave no chain: %s", body)
		}
	}
	if got := must(t, base+`,"preserve_thinking":false}`); !same(got, plain) {
		t.Errorf("a top-level preserve_thinking must be ignored")
	}
}

// add_generation_prompt is read from the body's raw text: absent, null and
// true seed the generated turn alike, false seeds a different one, and any
// other value leaves no chain at all. A repeated add_generation_prompt, or
// a repeated fwe_slot (the router's own member), is ambiguous raw text and
// leaves no chain either.
func TestChainGenerationPromptAndReservedMember(t *testing.T) {
	base := `{"messages":[{"role":"user","content":"hi"}]`
	kw := func(v string) string { return base + "," + v + "}" }
	same := func(a, b []string) bool {
		return strings.Join(a, ",") == strings.Join(b, ",")
	}

	plain := Chain([]byte(base+"}"), "")
	if plain == nil {
		t.Fatal("no chain for the plain body")
	}
	if got := Chain([]byte(kw(`"add_generation_prompt":null`)), ""); got == nil || !same(got, plain) {
		t.Error("null add_generation_prompt must count as absent")
	}
	if got := Chain([]byte(kw(`"add_generation_prompt":true`)), ""); got == nil || !same(got, plain) {
		t.Error("true add_generation_prompt must seed like absent")
	}
	off := Chain([]byte(kw(`"add_generation_prompt":false`)), "")
	if off == nil {
		t.Fatal("false add_generation_prompt must leave a chain")
	}
	if same(off, plain) {
		t.Error("false add_generation_prompt must seed differently from absent or true")
	}
	for _, v := range []string{`"add_generation_prompt":"yes"`, `"add_generation_prompt":1`} {
		if chain := Chain([]byte(kw(v)), ""); chain != nil {
			t.Errorf("%s must leave no chain", v)
		}
	}
	for _, body := range []string{
		`{"messages":[{"role":"user","content":"hi"}],"add_generation_prompt":true,"add_generation_prompt":false}`,
		`{"fwe_slot":{"id":0},"fwe_slot":{"id":1},"messages":[{"role":"user","content":"hi"}]}`,
	} {
		if chain := Chain([]byte(body), ""); chain != nil {
			t.Errorf("duplicate member must leave no chain: %s", body)
		}
	}
}

// §Numbers: a request whose messages or tools carry a non-canonical number
// literal has no chain; the same literal in canonical spelling does, and
// number literals outside messages and tools do not matter.
func TestChainNumberRule(t *testing.T) {
	messages := `[{"role":"user","content":"hi"}]`
	for _, tc := range []struct {
		name string
		body string
		want bool
	}{
		{"tools 0.0", `{"messages":` + messages + `,"tools":[{"minimum":0.0}]}`, false},
		{"tools 1e2", `{"messages":` + messages + `,"tools":[{"minimum":1e2}]}`, false},
		{"tools -0", `{"messages":` + messages + `,"tools":[{"minimum":-0}]}`, false},
		{"tools 0", `{"messages":` + messages + `,"tools":[{"minimum":0}]}`, true},
		{"tools 0.5", `{"messages":` + messages + `,"tools":[{"minimum":0.5}]}`, true},
		{"message 0.0", `{"messages":[{"role":"user","content":"hi","meta":{"x":0.0}}]}`, false},
		{"temperature 1.0 does not matter", `{"messages":` + messages + `,"temperature":1.0}`, true},
	} {
		if got := Chain([]byte(tc.body), "") != nil; got != tc.want {
			t.Errorf("%s: chain = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// §Chain elements: leading system and developer messages merge into one
// element (the group hashes as one array), a request without them hashes its
// first message directly, and every later message is its own element.
func TestChainElements(t *testing.T) {
	single := `{"messages":[{"role":"system","content":"s"},{"role":"user","content":"a"}]}`
	if got := Chain([]byte(single), ""); len(got) != 2 {
		t.Errorf("system group plus one message must give 2 hashes, got %d", len(got))
	}
	pair := `{"messages":[{"role":"system","content":"s"},{"role":"system","content":"s2"},{"role":"user","content":"a"}]}`
	if got := Chain([]byte(pair), ""); len(got) != 2 {
		t.Errorf("two system messages plus one must give 2 hashes (group plus user), got %d", len(got))
	}
	noSystem := `{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}`
	if got := Chain([]byte(noSystem), ""); len(got) != 2 {
		t.Errorf("a request without a system group hashes every message, got %d", len(got))
	}
	// developer leads join the same group: two of them plus a user are still
	// one group element plus the user.
	devPair := `{"messages":[{"role":"developer","content":"s"},{"role":"developer","content":"s2"},{"role":"user","content":"a"}]}`
	if got := Chain([]byte(devPair), ""); len(got) != 2 {
		t.Errorf("developer leads must join the system group, got %d hashes", len(got))
	}
	// The group hashes as one array, not as its members: a request whose two
	// system messages are one element hashes differently from the same two
	// messages as two elements with the roles folded.
	folded := `{"messages":[{"role":"system","content":"ss"},{"role":"user","content":"a"}]}`
	if got := Chain([]byte(pair), ""); strings.Join(got, "") == strings.Join(Chain([]byte(folded), ""), "") {
		t.Errorf("the system group must hash as an array of its members")
	}
}

// A message object is the whole object the client sent, as parsed: key order
// does not matter, but an explicit null content and an absent content hash
// differently, and so does an extra key.
func TestChainMessageIdentity(t *testing.T) {
	a := `{"messages":[{"content":"hi","role":"user"}]}`
	b := `{"messages":[{"role":"user","content":"hi"}]}`
	if got, want := Chain([]byte(a), ""), Chain([]byte(b), ""); strings.Join(got, "") != strings.Join(want, "") {
		t.Errorf("key order must not matter")
	}
	null := `{"messages":[{"role":"user","content":null}]}`
	absent := `{"messages":[{"role":"user"}]}`
	if got, want := Chain([]byte(null), ""), Chain([]byte(absent), ""); strings.Join(got, "") == strings.Join(want, "") {
		t.Errorf("explicit null content must hash differently from absent content")
	}
	extra := `{"messages":[{"role":"user","content":"hi","tool_call_id":"t"}]}`
	if got, want := Chain([]byte(extra), ""), Chain([]byte(b), ""); strings.Join(got, "") == strings.Join(want, "") {
		t.Errorf("an extra key must hash differently")
	}
	// Duplicate keys of an untyped field: the last occurrence wins, so the
	// parsed value is the same as if only it had been sent.
	dup := `{"messages":[{"role":"user","content":"hi","tool_call_id":"a","tool_call_id":"t"}]}`
	if got, want := Chain([]byte(dup), ""), Chain([]byte(extra), ""); strings.Join(got, "") != strings.Join(want, "") {
		t.Errorf("a duplicate untyped key must parse with the last occurrence winning")
	}
}

// §Fleet salt: a salted chain differs from the unsalted one and from another
// salt's, and the same salt computes the same hashes.
func TestChainSalt(t *testing.T) {
	body := []byte(`{"messages":[{"role":"user","content":"hi"}]}`)
	plain := Chain(body, "")
	salted := Chain(body, "fleet-a")
	if strings.Join(plain, "") == strings.Join(salted, "") {
		t.Errorf("a salted chain must differ from the unsalted one")
	}
	if strings.Join(Chain(body, "fleet-a"), "") != strings.Join(salted, "") {
		t.Errorf("the same salt must compute the same hashes")
	}
	if strings.Join(Chain(body, "fleet-b"), "") == strings.Join(salted, "") {
		t.Errorf("a different salt must compute different hashes")
	}
}

// Bodies without a chain or without a chat structure: nil, never a guess.
func TestChainRefusals(t *testing.T) {
	for name, body := range map[string]string{
		"not json":          `{"messages":`,
		"no messages":       `{"prompt":"hi"}`,
		"messages string":   `{"messages":"hi"}`,
		"invalid utf-8":     "{\"messages\":[{\"role\":\"user\",\"content\":\"\xff\"}]}",
		"lone surrogate":    `{"messages":[{"role":"user","content":"\ud800"}]}`,
		"surrogate pair ok": `{"messages":[{"role":"user","content":"\ud83d\ude00"}]}`,
		// A repeated top-level field would leave the raw-text reader and the
		// decoder reading different occurrences of the same member.
		"duplicate messages":         `{"messages":[{"role":"user","content":"hi"}],"messages":[{"role":"user","content":"ho"}]}`,
		"duplicate tools":            `{"messages":[{"role":"user","content":"hi"}],"tools":null,"tools":null}`,
		"duplicate thinking kwarg":   `{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false},"chat_template_kwargs":{"enable_thinking":false}}`,
		"duplicate effort":           `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","reasoning_effort":"high"}`,
		"duplicate enable":           `{"messages":[{"role":"user","content":"hi"}],"enable_thinking":true,"enable_thinking":true}`,
		"duplicate preserve":         `{"messages":[{"role":"user","content":"hi"}],"preserve_thinking":true,"preserve_thinking":true}`,
		"duplicate untyped field ok": `{"messages":[{"role":"user","content":"hi"}],"max_tokens":16,"max_tokens":16}`,
	} {
		switch name {
		case "surrogate pair ok", "duplicate untyped field ok":
			if chain := Chain([]byte(body), ""); chain == nil {
				t.Errorf("%s: must keep its chain", name)
			}
		default:
			if chain := Chain([]byte(body), ""); chain != nil {
				t.Errorf("%s: must leave no chain", name)
			}
		}
	}
}
