// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"encoding/json"
	"fmt"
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
			signals := signalsFor(t, []byte(r.first), r.turn, cachedTokens, 3, false)
			chain := Chain([]byte(r.followUp), "")
			credit, _ := Credit(signals, chain)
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

// Credit reads only what the spec lets it: a schema version the router does
// not know, a draining server, a partial prefix match, an unknown reuse
// claim and a missing token count all count as nothing.
func TestCreditRefusals(t *testing.T) {
	chain := Chain([]byte(`{"messages":[{"role":"user","content":"hi"}]}`), "")
	if len(chain) != 1 {
		t.Fatalf("chain = %v", chain)
	}
	slot := func(hashes []string, cached any, reuse string) string {
		h, _ := json.Marshal(hashes)
		c, _ := json.Marshal(cached)
		r, _ := json.Marshal(reuse)
		return fmt.Sprintf(`{"schema_version":3,"draining":false,"slots":[{"id":0,"state":"idle","n_ctx":8,"cached_tokens":%s,"reuse":%s,"prefix":{"hashes":%s,"tokens":[1]}}]}`, c, r, h)
	}
	full := slot(chain, 140, "full_resident_prefix")
	if got, slotID := Credit([]byte(full), chain); got != 140 || slotID != 0 {
		t.Errorf("credit = %d, slot %d, want 140 on slot 0", got, slotID)
	}
	if got, _ := Credit([]byte(strings.Replace(full, `"schema_version":3`, `"schema_version":2`, 1)), chain); got != 0 {
		t.Errorf("schema version 2 must earn no credit")
	}
	if got, _ := Credit([]byte(strings.Replace(full, `"schema_version":3`, `"schema_version":4`, 1)), chain); got != 0 {
		t.Errorf("schema version above the highest known must earn no credit")
	}
	if got, _ := Credit([]byte(strings.Replace(full, `"draining":false`, `"draining":true`, 1)), chain); got != 0 {
		t.Errorf("a draining server must earn no credit")
	}
	if got, _ := Credit([]byte(slot(chain[:0], 140, "full_resident_prefix")), chain); got != 0 {
		t.Errorf("a slot without a chain must earn no credit")
	}
	// A partial prefix is never credited: the slot's cache continues past the
	// agreed elements.
	longer := Chain([]byte(`{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"x"}]}`), "")
	if got, _ := Credit([]byte(slot(longer, 140, "full_resident_prefix")), chain); got != 0 {
		t.Errorf("a slot chain longer than the request's must earn no credit")
	}
	if got, _ := Credit([]byte(slot(chain, 140, "longest_common_prefix")), chain); got != 0 {
		t.Errorf("an unknown reuse claim must earn no credit")
	}
	if got, _ := Credit([]byte(slot(chain, nil, "full_resident_prefix")), chain); got != 0 {
		t.Errorf("a missing token count must earn no credit")
	}
	if got, _ := Credit([]byte(`not json`), chain); got != 0 {
		t.Errorf("a malformed body must earn no credit")
	}
	if got, _ := Credit([]byte(full), nil); got != 0 {
		t.Errorf("a request without a chain must earn no credit")
	}
	// The largest matching slot wins.
	signals := fmt.Sprintf(`{"schema_version":3,"draining":false,"slots":[{"id":0,"state":"idle","n_ctx":8,"cached_tokens":9,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[1]}},{"id":1,"state":"idle","n_ctx":8,"cached_tokens":140,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[1]}}]}`, mustJSON(chain), mustJSON(chain))
	if got, slotID := Credit([]byte(signals), chain); got != 140 || slotID != 1 {
		t.Errorf("credit = %d on slot %d, want the largest match (140 on slot 1)", got, slotID)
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
// for the backend's current load. A bucket without a measurement yields no
// decode rate; a load deeper than any measured bucket reads the deepest
// measured one, because an unknown rate would make the backend look
// infinitely fast to the placement scorers.
func TestRates(t *testing.T) {
	body := []byte(`{"schema_version":3,"rates":{"prefill_tok_s":912.4,"decode_tok_s":[14.8,19.0,null]}}`)
	if prefill, decode := Rates(body, 0); prefill != 912.4 || decode != 14.8 {
		t.Errorf("idle backend: prefill %v decode %v, want 912.4 and 14.8", prefill, decode)
	}
	if prefill, decode := Rates(body, 1); prefill != 912.4 || decode != 9.5 {
		t.Errorf("one busy slot: prefill %v decode %v, want 912.4 and 9.5 (19.0 over 2 streams)", prefill, decode)
	}
	// A null bucket falls back to the deepest measured one: the decode term
	// must not vanish while any measurement exists.
	if _, decode := Rates(body, 2); decode != 9.5 {
		t.Errorf("a null bucket: decode %v, want the deepest measured bucket's 9.5", decode)
	}
	// Busy past the measured buckets: the deepest measurement is the best
	// grounded estimate, so the decode term must not vanish.
	if _, decode := Rates(body, 9); decode != 9.5 {
		t.Errorf("beyond the measured buckets: decode %v, want the deepest measured bucket's 9.5", decode)
	}
	if prefill, _ := Rates([]byte(`{"rates":{"prefill_tok_s":null,"decode_tok_s":[]}}`), 0); prefill != 0 {
		t.Errorf("a null prefill figure must read as unknown, got %v", prefill)
	}
	if _, decode := Rates([]byte(`{"rates":{"prefill_tok_s":912.4,"decode_tok_s":[null,null]}}`), 1); decode != 0 {
		t.Errorf("no measured bucket at all must read as unknown, got %v", decode)
	}
	if prefill, decode := Rates([]byte(`not json`), 0); prefill != 0 || decode != 0 {
		t.Errorf("a malformed body must read as unknown, got %v and %v", prefill, decode)
	}
}
