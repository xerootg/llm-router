// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
)

// signalsFor builds the signals body a spec-following server publishes for a
// slot whose cached prefix is the request chain of firstBody extended by the
// assistant turn turn. A nil turn means the slot holds no chain for this
// conversation (a cancelled turn, a raw completion, another conversation, or
// a first request that had no chain at all), so the prefix is null whatever
// the first body would hash to. cached_tokens is the token count the engine's
// acceptance fixture reports.
func signalsFor(t *testing.T, firstBody []byte, turn map[string]any, cachedTokens int, schema int, draining bool) []byte {
	t.Helper()
	var hashes []string
	if turn != nil {
		hashes = chainWithTurn(t, firstBody, "", turn)
		if len(hashes) == 0 {
			// The first request had no chain, so the slot has no prefix.
			hashes = nil
		}
	}
	slot := map[string]any{
		"id":            0,
		"epoch":         1,
		"state":         "idle",
		"n_ctx":         32768,
		"cached_tokens": cachedTokens,
		"reuse":         "full_resident_prefix",
		"prefix":        nil,
	}
	if hashes != nil {
		slot["prefix"] = map[string]any{"hashes": hashes, "tokens": []int{1}}
	}
	body := map[string]any{
		"schema_version": schema,
		"instance":       "9c41e07a5b3d2f18",
		"draining":       draining,
		"queue_depth":    0,
		"slots":          []any{slot},
	}
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal signals: %v", err)
	}
	return raw
}

// The acceptance rows of the engine's signals test, ported to the router
// side. The Rust test runs each row against the live engine and checks that
// the router's credit never exceeds what the engine reuses; without an
// engine here, each row carries the spec's own account of what the server
// publishes (a chain only for a request that has one and a turn it could
// derive) and of what it then reuses (the reported cached_tokens when the
// follow-up keeps the conversation, nothing otherwise). The assertions are
// the same two: credit is positive exactly when reuse is, and credit never
// exceeds reuse.
func TestRouterCreditNeverOvercounts(t *testing.T) {
	const userNext = `{"role":"user","content":"And tomorrow?"}`
	weatherTool := func(minimum string) string {
		return `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"number","minimum":` + minimum + `}}}}}]`
	}
	noThink := `"chat_template_kwargs":{"enable_thinking":false}`
	toolCall := map[string]any{
		"role":    "assistant",
		"content": nil,
		"tool_calls": []any{map[string]any{
			"id":   "c0",
			"type": "function",
			"function": map[string]any{
				"name":      "get_weather",
				"arguments": "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
			},
		}},
	}
	assistant := func(content string) map[string]any {
		return map[string]any{"role": "assistant", "content": content}
	}
	// The first turn's body, the assistant turn the client echoes back (nil
	// when the slot holds no chain for it), the follow-up's body, and whether
	// the row must earn a positive credit.
	type row struct {
		name         string
		first        string
		turn         map[string]any
		followUp     string
		expectCredit bool
	}
	rows := []row{
		{
			name:  "thinking off, preserve on, plain answer, temperature 1.0",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"temperature":1.0,` + noThink + `}`,
			turn:  assistant("Sunny and mild."),
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny and mild."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
			expectCredit: true,
		},
		{
			name:  "thinking on, preserve on",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16}`,
			turn:  map[string]any{"role": "assistant", "content": "Sunny.", "reasoning_content": "Check the forecast."},
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny.","reasoning_content":"Check the forecast."},` + userNext + `],"max_tokens":16}`,
			expectCredit: true,
		},
		{
			name:  "thinking off, preserve off",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":false}}`,
			turn:  nil, // the server publishes no chain for a request without one
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":false}}`,
		},
		{
			name:  "thinking on, preserve off",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"chat_template_kwargs":{"preserve_thinking":false}}`,
			turn:  nil,
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,"chat_template_kwargs":{"preserve_thinking":false}}`,
		},
		{
			name:  "tool call with null content, integer schema",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":64,"tools":` + weatherTool("1") + `,` + noThink + `}`,
			turn:  toolCall,
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":null,"tool_calls":[{"id":"c0","type":"function","function":{"name":"get_weather","arguments":"<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"}}]},` +
				`{"role":"tool","tool_call_id":"x","content":"Sunny, 21 C"}],"max_tokens":64,"tools":` + weatherTool("1") + `,` + noThink + `}`,
			expectCredit: true,
		},
		{
			name:  "tool schema with a float literal (0.0)",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"tools":` + weatherTool("0.0") + `,` + noThink + `}`,
			turn:  nil, // the first request has no chain, so the slot publishes none
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name:  "schema 0 in the first turn, 0.0 in the second",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"tools":` + weatherTool("0") + `,` + noThink + `}`,
			turn:  assistant("Sunny."),
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,"tools":` + weatherTool("0.0") + `,` + noThink + `}`,
		},
		{
			name:  "tool schema with a canonical float (0.5)",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"tools":` + weatherTool("0.5") + `,` + noThink + `}`,
			turn:  assistant("Sunny."),
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,"tools":` + weatherTool("0.5") + `,` + noThink + `}`,
			expectCredit: true,
		},
		{
			name:  "cancelled first turn",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"stream":true,` + noThink + `}`,
			turn:  nil, // a cancelled turn fails the derivation, so the slot has no chain
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny and mild all day long."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name:  "stop string cuts the answer",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"stop":["END"],` + noThink + `}`,
			turn:  assistant("Sunny and mild"),
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny and mild"},` + userNext + `],"max_tokens":16,` + noThink + `}`,
			expectCredit: true,
		},
		{
			name:  "max_tokens cuts the answer",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":2,` + noThink + `}`,
			turn:  assistant("Sunny and"),
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny and"},` + userNext + `],"max_tokens":2,` + noThink + `}`,
			expectCredit: true,
		},
		{
			name:  "generated control text the render escapes",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,` + noThink + `}`,
			turn:  nil, // the raw <think> in the answer renders differently on the echo
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Use <think> tags."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name:  "raw completion in between",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,` + noThink + `}`,
			turn:  nil, // a raw completion leaves the slot without a chat prefix
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name:  "slot taken by another conversation",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,` + noThink + `}`,
			turn:  nil, // another conversation replaced the cache
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name:  "tool schema 0.0 in the first turn, 0 in the second",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"tools":` + weatherTool("0.0") + `,` + noThink + `}`,
			turn:  nil,
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name:  "tool schema 1e2 in the first turn, 100 in the second",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"tools":` + weatherTool("1e2") + `,` + noThink + `}`,
			turn:  nil,
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name:  "tool schema -0 in the first turn, 0 in the second",
			first: `{"messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"tools":` + weatherTool("-0") + `,` + noThink + `}`,
			turn:  nil,
			followUp: `{"messages":[{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
		{
			name: "history tool arguments 1.0 in the first turn, 1 in the second",
			first: `{"messages":[{"role":"user","content":"Look something up."},` +
				`{"role":"assistant","content":null,"tool_calls":[{"id":"c0","type":"function","function":{"name":"lookup","arguments":"{\"x\":1.0}"}}]},` +
				`{"role":"tool","tool_call_id":"c0","content":"ok"},{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,` + noThink + `}`,
			turn: assistant("Sunny."),
			followUp: `{"messages":[{"role":"user","content":"Look something up."},` +
				`{"role":"assistant","content":null,"tool_calls":[{"id":"c0","type":"function","function":{"name":"lookup","arguments":"{\"x\":1}"}}]},` +
				`{"role":"tool","tool_call_id":"c0","content":"ok"},{"role":"user","content":"What is the weather in Paris?"},` +
				`{"role":"assistant","content":"Sunny."},` + userNext + `],"max_tokens":16,` + noThink + `}`,
		},
	}
	for _, r := range rows {
		t.Run(r.name, func(t *testing.T) {
			const cachedTokens = 140
			signals := signalsFor(t, []byte(r.first), r.turn, cachedTokens, 5, false)
			parsed, err := Parse(signals)
			if err != nil {
				t.Fatalf("parse signals: %v", err)
			}
			chain := Chain([]byte(r.followUp), "")
			credit, _, _ := Credit(parsed, chain, Fit{}, nil)
			// What the server reuses for the follow-up: the reported count
			// when the row says the conversation continues on the slot,
			// nothing when the spec takes the prefix away.
			reused := 0
			if r.expectCredit {
				reused = cachedTokens
			}
			if r.expectCredit && credit == 0 {
				t.Errorf("expected a positive credit, got 0")
			}
			if !r.expectCredit && credit != 0 {
				t.Errorf("credit %d > reuse 0: the router credited a slot the spec leaves without a chain", credit)
			}
			if credit > reused {
				t.Errorf("credit %d > reuse %d", credit, reused)
			}
		})
	}
}

// creditOf parses a signals body and reads the credit a request with chain
// would earn from it. A body that does not parse earns nothing, the same way
// the poll loop drops one: the router only ever under-counts.
func creditOf(body []byte, chain []string) (int, Pin, bool) {
	parsed, err := Parse(body)
	if err != nil {
		return 0, Pin{}, false
	}
	return Credit(parsed, chain, Fit{}, nil)
}

// ratesOf parses a signals body and reads its rates. A body that does not
// parse publishes no rates.
func ratesOf(body []byte, busy int) (float64, float64) {
	parsed, err := Parse(body)
	if err != nil {
		return 0, 0
	}
	return Rates(parsed, busy)
}

// Credit reads only what the spec lets it: a schema version the router does
// not know, a draining server or one that does not say, a slot without an id,
// a partial prefix match, an unknown reuse claim and a missing token count
// all count as nothing.
func TestCreditRefusals(t *testing.T) {
	chain := Chain([]byte(`{"messages":[{"role":"user","content":"hi"}]}`), "")
	if len(chain) != 1 {
		t.Fatalf("chain = %v", chain)
	}
	slot := func(hashes []string, cached any, reuse string) string {
		h, _ := json.Marshal(hashes)
		c, _ := json.Marshal(cached)
		r, _ := json.Marshal(reuse)
		return fmt.Sprintf(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[{"id":0,"epoch":1,"state":"idle","n_ctx":8,"cached_tokens":%s,"reuse":%s,"prefix":{"hashes":%s,"tokens":[1]}}]}`, c, r, h)
	}
	full := slot(chain, 140, "full_resident_prefix")
	if got, pin, _ := creditOf([]byte(full), chain); got != 140 || pin.ID != 0 {
		t.Errorf("credit = %d on slot %d, want 140 on slot 0", got, pin.ID)
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"schema_version":5`, `"schema_version":2`, 1)), chain); got != 0 {
		t.Errorf("schema version 2 must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"schema_version":5`, `"schema_version":4`, 1)), chain); got != 0 {
		t.Errorf("a body from before pinning must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"schema_version":5`, `"schema_version":6`, 1)), chain); got != 0 {
		t.Errorf("schema version above the highest known must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"draining":false`, `"draining":true`, 1)), chain); got != 0 {
		t.Errorf("a draining server must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"draining":false`, `"draining":null`, 1)), chain); got != 0 {
		t.Errorf("a null draining field must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"draining":false,`, ``, 1)), chain); got != 0 {
		t.Errorf("a body that does not say whether it drains must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"instance"`, `"Instance"`, 1)), chain); got != 0 {
		t.Errorf("a differently-cased instance key must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"instance":"9c41e07a5b3d2f18"`, `"instance":"9C41E07A5B3D2F18"`, 1)), chain); got != 0 {
		t.Errorf("an upper-case instance must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"schema_version"`, `"Schema_Version"`, 1)), chain); got != 0 {
		t.Errorf("a differently-cased schema_version key must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"draining"`, `"DRAINING"`, 1)), chain); got != 0 {
		t.Errorf("a differently-cased draining key must earn no credit")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"id":0,`, ``, 1)), chain); got != 0 {
		t.Errorf("a slot without an id must earn no credit: a grant could not be recorded against it")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"epoch":1,`, ``, 1)), chain); got != 0 {
		t.Errorf("a slot without an epoch must earn no credit: no pin could name it")
	}
	if got, _, _ := creditOf([]byte(strings.Replace(full, `"state":"idle"`, `"state":"decode"`, 1)), chain); got != 0 {
		t.Errorf("a busy slot must earn no credit")
	}
	if got, _, _ := creditOf([]byte(slot(chain[:0], 140, "full_resident_prefix")), chain); got != 0 {
		t.Errorf("a slot without a chain must earn no credit")
	}
	// A partial prefix is never credited: the slot's cache continues past the
	// agreed elements.
	longer := Chain([]byte(`{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"x"}]}`), "")
	if got, _, _ := creditOf([]byte(slot(longer, 140, "full_resident_prefix")), chain); got != 0 {
		t.Errorf("a slot chain longer than the request's must earn no credit")
	}
	if got, _, _ := creditOf([]byte(slot(chain, 140, "longest_common_prefix")), chain); got != 0 {
		t.Errorf("an unknown reuse claim must earn no credit")
	}
	if got, _, _ := creditOf([]byte(slot(chain, nil, "full_resident_prefix")), chain); got != 0 {
		t.Errorf("a missing token count must earn no credit")
	}
	if got, _, _ := creditOf([]byte(`not json`), chain); got != 0 {
		t.Errorf("a malformed body must earn no credit")
	}
	parsed, err := Parse([]byte(full))
	if err != nil {
		t.Fatalf("parse full: %v", err)
	}
	if got, _, _ := Credit(parsed, nil, Fit{}, nil); got != 0 {
		t.Errorf("a request without a chain must earn no credit")
	}
	// A spent slot earns nothing: the router has already sent a request
	// pinned there and does not know the pair free again.
	if got, _, _ := Credit(parsed, chain, Fit{}, func(id int64, epoch uint64) bool { return id == 0 && epoch == 1 }); got != 0 {
		t.Errorf("a spent slot must earn no credit")
	}
	// The largest matching slot wins.
	signals := fmt.Sprintf(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[{"id":0,"epoch":1,"state":"idle","n_ctx":8,"cached_tokens":9,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[1]}},{"id":1,"epoch":2,"state":"idle","n_ctx":8,"cached_tokens":140,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[1]}}]}`, mustJSON(chain), mustJSON(chain))
	if got, pin, _ := creditOf([]byte(signals), chain); got != 140 || pin.ID != 1 {
		t.Errorf("credit = %d on slot %d, want the largest match (140 on slot 1)", got, pin.ID)
	}
}

func mustJSON(v any) string {
	raw, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(raw)
}

// Rates reads the prefill figure and the per-stream decode rate of the bucket
// for the backend's current load — but only from a body the router can act
// on: a schema version it does not know, a draining server or one that does
// not say publishes no rates at all. A bucket without a measurement yields no
// decode rate; a load deeper than any measured bucket reads the deepest
// measured one, because an unknown rate would make the backend look
// infinitely fast to the placement scorers.
func TestRates(t *testing.T) {
	body := []byte(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"rates":{"prefill_tok_s":912.4,"decode_tok_s":[14.8,19.0,null]}}`)
	parsed, err := Parse(body)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if prefill, decode := Rates(parsed, 0); prefill != 912.4 || decode != 14.8 {
		t.Errorf("idle backend: prefill %v decode %v, want 912.4 and 14.8", prefill, decode)
	}
	if prefill, decode := Rates(parsed, 1); prefill != 912.4 || decode != 9.5 {
		t.Errorf("one busy slot: prefill %v decode %v, want 912.4 and 9.5 (19.0 over 2 streams)", prefill, decode)
	}
	// A null bucket falls back to the deepest measured one, whose aggregate
	// is split over the streams the request would really share it with:
	// the decode term must not vanish while any measurement exists, and it
	// must not read faster than the measured aggregate allows.
	if _, decode := Rates(parsed, 2); decode != 19.0/3 {
		t.Errorf("a null bucket: decode %v, want 19.0 over 3 streams", decode)
	}
	// Busy past the measured buckets: the deepest aggregate, split over every
	// stream that would be decoding.
	if _, decode := Rates(parsed, 9); decode != 19.0/10 {
		t.Errorf("beyond the measured buckets: decode %v, want 19.0 over 10 streams", decode)
	}
	rateBody := func(fields string) string {
		return `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"rates":` + fields + `}`
	}
	if prefill, _ := ratesOf([]byte(rateBody(`{"prefill_tok_s":null,"decode_tok_s":[]}`)), 0); prefill != 0 {
		t.Errorf("a null prefill figure must read as unknown, got %v", prefill)
	}
	if _, decode := ratesOf([]byte(rateBody(`{"prefill_tok_s":912.4,"decode_tok_s":[null,null]}`)), 1); decode != 0 {
		t.Errorf("no measured bucket at all must read as unknown, got %v", decode)
	}
	if prefill, decode := ratesOf([]byte(`not json`), 0); prefill != 0 || decode != 0 {
		t.Errorf("a malformed body must read as unknown, got %v and %v", prefill, decode)
	}
	// The same rates from a body the router cannot act on read as unknown.
	rates := `{"prefill_tok_s":912.4,"decode_tok_s":[14.8,19.0]}`
	for name, body := range map[string]string{
		"schema 2":        strings.Replace(rateBody(rates), `"schema_version":5`, `"schema_version":2`, 1),
		"schema 4":        strings.Replace(rateBody(rates), `"schema_version":5`, `"schema_version":4`, 1),
		"schema 6":        strings.Replace(rateBody(rates), `"schema_version":5`, `"schema_version":6`, 1),
		"draining true":   strings.Replace(rateBody(rates), `"draining":false`, `"draining":true`, 1),
		"draining null":   strings.Replace(rateBody(rates), `"draining":false`, `"draining":null`, 1),
		"draining absent": `{"schema_version":5,"instance":"9c41e07a5b3d2f18","rates":` + rates + `}`,
		"no instance":     strings.Replace(rateBody(rates), `"instance":"9c41e07a5b3d2f18",`, ``, 1),
	} {
		if prefill, decode := ratesOf([]byte(body), 0); prefill != 0 || decode != 0 {
			t.Errorf("%s: rates %v and %v, want unknown", name, prefill, decode)
		}
	}
}

// Credit skips the slots the spent set names and the ones a request already
// runs in: the largest matching idle unspent slot wins, a spent pair is out
// until a body shows it free again, and a slot with a full matching prefix
// that is mid-request never wins.
func TestCreditSkipsSpentAndBusy(t *testing.T) {
	chain := Chain([]byte(`{"messages":[{"role":"user","content":"hi"}]}`), "")
	slot := func(id int, epoch int, state string) string {
		return fmt.Sprintf(`{"id":%d,"epoch":%d,"state":%q,"n_ctx":8,"cached_tokens":%d,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[1]}}`,
			id, epoch, state, []int{100, 300, 200, 90}[id], mustJSON(chain))
	}
	signals := fmt.Sprintf(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[%s,%s,%s,%s]}`,
		slot(0, 11, "idle"), slot(1, 12, "idle"), slot(2, 13, "idle"), slot(3, 14, "decode"))
	parsed, err := Parse([]byte(signals))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	spent := map[[2]any]bool{}
	mark := func(id int64, epoch uint64) bool { return spent[[2]any{id, epoch}] }
	credit, pin, ok := Credit(parsed, chain, Fit{}, mark)
	if !ok || credit != 300 || pin.ID != 1 || pin.Epoch != 12 || pin.Instance != "9c41e07a5b3d2f18" {
		t.Errorf("credit = %d on %s, want 300 on slot 1 at epoch 12", credit, pin.JSON())
	}
	spent[[2]any{int64(1), uint64(12)}] = true
	credit, pin, ok = Credit(parsed, chain, Fit{}, mark)
	if !ok || credit != 200 || pin.ID != 2 {
		t.Errorf("with slot 1 spent: credit = %d on slot %d, want 200 on slot 2", credit, pin.ID)
	}
	spent[[2]any{int64(2), uint64(13)}] = true
	credit, pin, ok = Credit(parsed, chain, Fit{}, mark)
	if !ok || credit != 100 || pin.ID != 0 {
		t.Errorf("with slots 1 and 2 spent: credit = %d on slot %d, want 100 on slot 0", credit, pin.ID)
	}
	spent[[2]any{int64(0), uint64(11)}] = true
	if _, _, ok = Credit(parsed, chain, Fit{}, mark); ok {
		t.Errorf("with every idle slot spent, credit must find nothing")
	}
	// A matching slot a request already runs in (state prefill) never wins,
	// spent or not.
	busy := fmt.Sprintf(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[%s]}`,
		`{"id":0,"epoch":11,"state":"prefill","n_ctx":8,"cached_tokens":140,"reuse":"full_resident_prefix","prefix":{"hashes":`+mustJSON(chain)+`,"tokens":[1]}}`)
	parsedBusy, err := Parse([]byte(busy))
	if err != nil {
		t.Fatalf("parse busy: %v", err)
	}
	if _, _, ok = Credit(parsedBusy, chain, Fit{}, nil); ok {
		t.Errorf("a slot mid-request must earn no credit")
	}
}

// PinFor ranks the idle unspent slots the way §Slot pinning's uncredited
// choice does: nothing resident first, then fewer cached tokens, then the
// older admission, then the lower id — and finds nothing once every idle
// slot is spent.
func TestPinForOrder(t *testing.T) {
	signals := `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[` +
		`{"id":0,"epoch":9,"state":"idle","n_ctx":8,"cached_tokens":50,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[1]}},` +
		`{"id":1,"epoch":7,"state":"idle","n_ctx":8,"reuse":"full_resident_prefix","prefix":null},` +
		`{"id":2,"epoch":3,"state":"idle","n_ctx":8,"reuse":"full_resident_prefix","prefix":null},` +
		`{"id":3,"epoch":8,"state":"decode","n_ctx":8,"cached_tokens":10,"reuse":"full_resident_prefix","prefix":null}]}`
	parsed, err := Parse([]byte(signals))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	spent := map[[2]any]bool{}
	mark := func(id int64, epoch uint64) bool { return spent[[2]any{id, epoch}] }
	pin, ok := PinFor(parsed, Fit{}, mark)
	if !ok || pin.ID != 2 || pin.Epoch != 3 || pin.Instance != "9c41e07a5b3d2f18" {
		t.Errorf("pin = %s, want slot 2 at epoch 3", pin.JSON())
	}
	spent[[2]any{int64(2), uint64(3)}] = true
	pin, ok = PinFor(parsed, Fit{}, mark)
	if !ok || pin.ID != 1 || pin.Epoch != 7 {
		t.Errorf("with slot 2 spent: pin = %s, want slot 1 at epoch 7", pin.JSON())
	}
	spent[[2]any{int64(1), uint64(7)}] = true
	pin, ok = PinFor(parsed, Fit{}, mark)
	if !ok || pin.ID != 0 || pin.Epoch != 9 {
		t.Errorf("with slots 1 and 2 spent: pin = %s, want slot 0 at epoch 9", pin.JSON())
	}
	spent[[2]any{int64(0), uint64(9)}] = true
	if _, ok = PinFor(parsed, Fit{}, mark); ok {
		t.Errorf("with every idle slot spent, there is no uncredited choice")
	}
}

// Among slots that all hold a resident prefix, fewer cached tokens win
// before a lower epoch does: evicting the smaller cache loses less, however
// old the bigger one is.
func TestPinForPrefersSmallerCacheOverOlderEpoch(t *testing.T) {
	signals := `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[` +
		`{"id":0,"epoch":3,"state":"idle","n_ctx":8,"cached_tokens":90,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[1]}},` +
		`{"id":1,"epoch":9,"state":"idle","n_ctx":8,"cached_tokens":10,"reuse":"full_resident_prefix","prefix":{"hashes":["b2c3d4e5f60718a1"],"tokens":[1]}}]}`
	parsed, err := Parse([]byte(signals))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	pin, ok := PinFor(parsed, Fit{}, func(int64, uint64) bool { return false })
	if !ok || pin.ID != 1 || pin.Epoch != 9 {
		t.Errorf("pin = %s, want the 10-token slot 1 at epoch 9 over the older 90-token slot 0", pin.JSON())
	}
}

// Two slots whose whole chain matches the request and whose cached_tokens
// tie: credit goes to the first in body order, so a body's own order breaks
// the tie deterministically.
func TestCreditTieTakesFirstInBodyOrder(t *testing.T) {
	chain := []string{"a1b2c3d4e5f60718", "b2c3d4e5f60718a1"}
	signals := `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[` +
		`{"id":0,"epoch":1,"state":"idle","n_ctx":8,"cached_tokens":50,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718","b2c3d4e5f60718a1"],"tokens":[50,50]}},` +
		`{"id":1,"epoch":1,"state":"idle","n_ctx":8,"cached_tokens":50,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718","b2c3d4e5f60718a1"],"tokens":[50,50]}}]}`
	got, pin, ok := creditOf([]byte(signals), chain)
	if !ok || got != 50 || pin.ID != 0 || pin.Epoch != 1 {
		t.Errorf("credit = %d pin %s ok %v, want 50 on the first slot, id 0 epoch 1", got, pin.JSON(), ok)
	}
}

func TestCreditHeterogeneousSlotCtxAndBoundaries(t *testing.T) {
	chain := []string{"a1b2c3d4e5f60718"}
	// Heterogeneous pool: slot 0 is 1048576 (empty), slot 1 is 204800 holding 180000 cached tokens.
	hetero := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":1,"state":"idle","n_ctx":1048576,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null},`+
		`{"id":1,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":180000,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[180000]}}]}`)

	// PromptTokens == slot.NCtx - 1 (even with NeedTokens > slot.NCtx from a generous max_tokens)
	// still credits slot 1: the engine admits prompt_len < slot.n_ctx and can migrate on outgrow.
	if got, pin, ok := Credit(hetero, chain, Fit{PromptTokens: 204799, NeedTokens: 237567}, nil); !ok || got != 180000 || pin.ID != 1 {
		t.Fatalf("prompt 204799 need 237567: credit=%d pin=%v ok=%v, want 180000 on slot 1", got, pin, ok)
	}
	// PromptTokens == slot.NCtx cannot leave 1 token of generation room in slot 1: must skip slot 1.
	if got, _, ok := Credit(hetero, chain, Fit{PromptTokens: 204800, NeedTokens: 204816}, nil); ok || got != 0 {
		t.Fatalf("prompt 204800: credit=%d ok=%v, want 0/false (outgrew 204800 slot)", got, ok)
	}
	// Even when the 1048576 slot is busy ("decode"), maxSlotNCtx still sees 1048576 so the idle
	// 204800 slot is recognized as non-maximal and skipped for a 250000-token prompt.
	busyTop := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":5,"state":"decode","n_ctx":1048576,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null},`+
		`{"id":1,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":180000,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[180000]}}]}`)
	if got, _, ok := Credit(busyTop, chain, Fit{PromptTokens: 250000, NeedTokens: 258192}, nil); ok || got != 0 {
		t.Fatalf("busy largest slot: credit=%d ok=%v, want 0/false", got, ok)
	}

	// On a uniform backend (slot.NCtx == top), an overestimated PromptTokens within reject slack
	// does NOT discard cache credit (only MinSlotCtx from an actual 409 slot_ctx refusal does).
	uniform := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":180000,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[180000]}},`+
		`{"id":1,"epoch":3,"state":"idle","n_ctx":204800,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null}]}`)
	if got, pin, ok := Credit(uniform, chain, Fit{PromptTokens: 215000, NeedTokens: 223192}, nil); !ok || got != 180000 || pin.ID != 0 {
		t.Fatalf("uniform overestimate: credit=%d pin=%v ok=%v, want 180000 on slot 0", got, pin, ok)
	}
	if got, pin, ok := Credit(uniform, chain, Fit{MinSlotCtx: 204800}, nil); !ok || got != 180000 || pin.ID != 0 {
		t.Fatalf("MinSlotCtx == 204800: credit=%d pin=%v ok=%v, want 180000 on slot 0", got, pin, ok)
	}
	if got, _, ok := Credit(uniform, chain, Fit{MinSlotCtx: 204801}, nil); ok || got != 0 {
		t.Fatalf("MinSlotCtx == 204801: credit=%d ok=%v, want 0/false", got, ok)
	}
	noNCtx := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":2,"state":"idle","cached_tokens":180000,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[180000]}}]}`)
	if got, pin, ok := Credit(noNCtx, chain, Fit{}, nil); !ok || got != 180000 || pin.ID != 0 {
		t.Fatalf("absent n_ctx without floor: credit=%d pin=%v ok=%v, want 180000 on slot 0", got, pin, ok)
	}
	if got, pin, ok := Credit(noNCtx, chain, Fit{PromptTokens: 250000, NeedTokens: 258192}, nil); !ok || got != 180000 || pin.ID != 0 {
		t.Fatalf("absent n_ctx with prompt/need and no floor: credit=%d pin=%v ok=%v, want 180000 on slot 0", got, pin, ok)
	}
	if got, _, ok := Credit(noNCtx, chain, Fit{MinSlotCtx: 1}, nil); ok || got != 0 {
		t.Fatalf("MinSlotCtx without HasNCtx: credit=%d ok=%v, want 0/false", got, ok)
	}
}

func TestCreditTiePrefersFittingSmallerNCtx(t *testing.T) {
	chain := []string{"a1b2c3d4e5f60718"}
	for _, order := range []struct {
		name  string
		slots string
	}{
		{
			"big first",
			`{"id":0,"epoch":1,"state":"idle","n_ctx":1048576,"cached_tokens":500,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[500]}},` +
				`{"id":1,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":500,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[500]}}`,
		},
		{
			"small first",
			`{"id":1,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":500,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[500]}},` +
				`{"id":0,"epoch":1,"state":"idle","n_ctx":1048576,"cached_tokens":500,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[500]}}`,
		},
	} {
		t.Run(order.name, func(t *testing.T) {
			s := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+order.slots+`]}`)
			// Small request: both fit NeedTokens, so the smaller 204800 slot (id 1) wins the tie.
			if got, pin, ok := Credit(s, chain, Fit{PromptTokens: 2000, NeedTokens: 10000}, nil); !ok || got != 500 || pin.ID != 1 {
				t.Errorf("small request tie: credit=%d pin=%v ok=%v, want 500 on slot 1 (204800)", got, pin, ok)
			}
			// Large output need (220000 > 204800): only slot 0 (1048576) fits NeedTokens, so slot 0 wins the tie.
			if got, pin, ok := Credit(s, chain, Fit{PromptTokens: 180000, NeedTokens: 220000}, nil); !ok || got != 500 || pin.ID != 0 {
				t.Errorf("large need tie: credit=%d pin=%v ok=%v, want 500 on slot 0 (1048576)", got, pin, ok)
			}
			// NeedTokens above the largest slot (1200000 > 1048576): slot 0 still counts as fitting
			// because it equals the backend's largest window (slot.NCtx == top), so slot 0 still wins.
			if got, pin, ok := Credit(s, chain, Fit{PromptTokens: 180000, NeedTokens: 1200000}, nil); !ok || got != 500 || pin.ID != 0 {
				t.Errorf("need above top tie: credit=%d pin=%v ok=%v, want 500 on largest slot 0 (1048576)", got, pin, ok)
			}
		})
	}
	// Strictly higher cached_tokens always beats smaller n_ctx.
	higherBig := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":1,"state":"idle","n_ctx":1048576,"cached_tokens":600,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[600]}},`+
		`{"id":1,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":500,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[500]}}]}`)
	if got, pin, ok := Credit(higherBig, chain, Fit{PromptTokens: 2000, NeedTokens: 10000}, nil); !ok || got != 600 || pin.ID != 0 {
		t.Errorf("higher credit on larger slot: credit=%d pin=%v ok=%v, want 600 on slot 0", got, pin, ok)
	}
}

func TestPinForHeterogeneousSlotCtxAndTransitivity(t *testing.T) {
	// Slot 0 is 1048576 and completely empty; slots 1 and 2 are 204800 and hold cached prefixes.
	// A small uncredited request must still pick among the fitting 204800 slots (picking slot 2 with
	// fewer cached tokens) rather than occupying the empty 1048576 slot.
	s := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":1,"state":"idle","n_ctx":1048576,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null},`+
		`{"id":1,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":900,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[900]}},`+
		`{"id":2,"epoch":5,"state":"idle","n_ctx":204800,"cached_tokens":100,"reuse":"full_resident_prefix","prefix":{"hashes":["b2c3d4e5f60718a1"],"tokens":[100]}}]}`)

	if pin, ok := PinFor(s, Fit{PromptTokens: 1000, NeedTokens: 9192}, nil); !ok || pin.ID != 2 {
		t.Fatalf("small uncredited pin = %v/%v, want slot 2 (204800)", pin, ok)
	}
	// Exact boundary at NeedTokens == 204800 fits 204800; NeedTokens == 204801 escalates to 1048576.
	if pin, ok := PinFor(s, Fit{PromptTokens: 200000, NeedTokens: 204800}, nil); !ok || pin.ID != 2 {
		t.Fatalf("NeedTokens 204800 pin = %v/%v, want slot 2 (204800)", pin, ok)
	}
	if pin, ok := PinFor(s, Fit{PromptTokens: 200000, NeedTokens: 204801}, nil); !ok || pin.ID != 0 {
		t.Fatalf("NeedTokens 204801 pin = %v/%v, want slot 0 (1048576)", pin, ok)
	}
	// PromptTokens+1 floor when NeedTokens is 0: 204799 -> 204800 fits slot 2; 204800 -> 204801 escalates to slot 0.
	if pin, ok := PinFor(s, Fit{PromptTokens: 204799}, nil); !ok || pin.ID != 2 {
		t.Fatalf("PromptTokens 204799 pin = %v/%v, want slot 2 (204800)", pin, ok)
	}
	if pin, ok := PinFor(s, Fit{PromptTokens: 204800}, nil); !ok || pin.ID != 0 {
		t.Fatalf("PromptTokens 204800 pin = %v/%v, want slot 0 (1048576)", pin, ok)
	}
	// NeedTokens above the backend's largest window (1200000 > 1048576), and PromptTokens == math.MaxInt:
	// the largest slot (slot 0, 1048576 == top) still counts as fitting without integer overflow.
	if pin, ok := PinFor(s, Fit{PromptTokens: 1000000, NeedTokens: 1200000}, nil); !ok || pin.ID != 0 {
		t.Fatalf("NeedTokens > top pin = %v/%v, want largest slot 0 (1048576)", pin, ok)
	}
	if pin, ok := PinFor(s, Fit{PromptTokens: math.MaxInt}, nil); !ok || pin.ID != 0 {
		t.Fatalf("PromptTokens MaxInt pin = %v/%v, want largest slot 0 (1048576)", pin, ok)
	}
	// Absent n_ctx without MinSlotCtx stays eligible in PinFor, including on a mixed body with positive need.
	onlyAbsent := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":3,"state":"idle","cached_tokens":0,"reuse":"full_resident_prefix","prefix":null}]}`)
	if pin, ok := PinFor(onlyAbsent, Fit{}, nil); !ok || pin.ID != 0 {
		t.Fatalf("absent n_ctx PinFor(Fit{}) = %v/%v, want slot 0", pin, ok)
	}
	mixedNeed := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":1,"state":"idle","n_ctx":100,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null},`+
		`{"id":1,"epoch":2,"state":"idle","cached_tokens":0,"reuse":"full_resident_prefix","prefix":null},`+
		`{"id":2,"epoch":3,"state":"decode","n_ctx":500,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null}]}`)
	if pin, ok := PinFor(mixedNeed, Fit{NeedTokens: 150}, nil); !ok || pin.ID != 1 {
		t.Fatalf("mixed absent n_ctx with NeedTokens=150: pin = %v/%v, want slot 1 (slot 0 n_ctx=100 < 150, slot 2 busy)", pin, ok)
	}
	// When all 204800 slots are spent, a small request falls back to the 1048576 slot.
	spentSmall := func(id int64, _ uint64) bool { return id == 1 || id == 2 }
	if pin, ok := PinFor(s, Fit{PromptTokens: 1000, NeedTokens: 9192}, spentSmall); !ok || pin.ID != 0 {
		t.Fatalf("with 204800 slots spent, pin = %v/%v, want slot 0 (1048576)", pin, ok)
	}
	// When the 1048576 slot is busy ("decode"), a 250000-token request finds no fitting idle slot
	// and goes unpinned instead of pinning an undersized 204800 slot.
	busyBig := mustParseSignals(t, `{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[`+
		`{"id":0,"epoch":1,"state":"decode","n_ctx":1048576,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null},`+
		`{"id":1,"epoch":2,"state":"idle","n_ctx":204800,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null}]}`)
	if pin, ok := PinFor(busyBig, Fit{PromptTokens: 250000, NeedTokens: 258192}, nil); ok {
		t.Fatalf("busy largest slot: got pin %v, want unpinned", pin)
	}
	// MinSlotCtx boundary on PinFor (including missing n_ctx).
	if pin, ok := PinFor(s, Fit{MinSlotCtx: 204800}, nil); !ok || pin.ID != 2 {
		t.Fatalf("MinSlotCtx 204800: pin = %v/%v, want slot 2", pin, ok)
	}
	if pin, ok := PinFor(s, Fit{MinSlotCtx: 204801}, nil); !ok || pin.ID != 0 {
		t.Fatalf("MinSlotCtx 204801: pin = %v/%v, want slot 0", pin, ok)
	}
	if pin, ok := PinFor(s, Fit{MinSlotCtx: 1048577}, nil); ok {
		t.Fatalf("MinSlotCtx 1048577: got pin %v, want unpinned", pin)
	}

	// Mixed HasNCtx=true and HasNCtx=false slots: every permutation of 3 slots picks the same winner.
	entries := []string{
		`{"id":0,"epoch":9,"state":"idle","n_ctx":100,"cached_tokens":50,"reuse":"full_resident_prefix","prefix":{"hashes":["a1b2c3d4e5f60718"],"tokens":[50]}}`,
		`{"id":1,"epoch":1,"state":"idle","cached_tokens":0,"reuse":"full_resident_prefix","prefix":null}`,
		`{"id":2,"epoch":2,"state":"idle","n_ctx":200,"cached_tokens":0,"reuse":"full_resident_prefix","prefix":null}`,
	}
	perms := [][3]int{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}
	for _, p := range perms {
		mixed := mustParseSignals(t, fmt.Sprintf(`{"schema_version":5,"instance":"9c41e07a5b3d2f18","draining":false,"slots":[%s,%s,%s]}`,
			entries[p[0]], entries[p[1]], entries[p[2]]))
		if pin, ok := PinFor(mixed, Fit{}, nil); !ok || pin.ID != 0 {
			t.Fatalf("perm %v: pin = %v/%v, want slot 0 (smallest known n_ctx=100)", p, pin, ok)
		}
		if pin, ok := PinFor(mixed, Fit{MinSlotCtx: 1}, nil); !ok || pin.ID != 0 {
			t.Fatalf("perm %v with MinSlotCtx=1: pin = %v/%v, want slot 0", p, pin, ok)
		}
		if pin, ok := PinFor(mixed, Fit{MinSlotCtx: 150}, nil); !ok || pin.ID != 2 {
			t.Fatalf("perm %v with MinSlotCtx=150: pin = %v/%v, want slot 2 (slot without n_ctx must be skipped)", p, pin, ok)
		}
	}
}

func mustParseSignals(t *testing.T, raw string) *Signals {
	t.Helper()
	s, err := Parse([]byte(raw))
	if err != nil {
		t.Fatalf("parse signals: %v", err)
	}
	return s
}
