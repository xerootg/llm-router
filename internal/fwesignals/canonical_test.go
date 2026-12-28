// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import (
	"encoding/json"
	"math"
	"testing"
)

// The canonicaliser agrees with RFC 8785's own examples: the Appendix B
// finite numbers whose shortest digits are unique, the section 3.2.2 string
// sample and the section 3.2.3 key order. Appendix B's `1424953923781206.2`
// is left out: two 17-digit forms round-trip there and ECMAScript picks the
// closer one, which this canonicaliser does not implement. A router that
// prints another form only refuses a literal the server accepts, which
// under-counts.
func TestCanonicalJSONMatchesRFC8785Examples(t *testing.T) {
	for _, tc := range []struct {
		bits uint64
		want string
	}{
		{0x0000_0000_0000_0000, "0"},
		{0x8000_0000_0000_0000, "0"},
		{0x0000_0000_0000_0001, "5e-324"},
		{0x8000_0000_0000_0001, "-5e-324"},
		{0x7fef_ffff_ffff_ffff, "1.7976931348623157e+308"},
		{0xffef_ffff_ffff_ffff, "-1.7976931348623157e+308"},
		{0x4340_0000_0000_0000, "9007199254740992"},
		{0xc340_0000_0000_0000, "-9007199254740992"},
		{0x4430_0000_0000_0000, "295147905179352830000"},
		{0x44b5_2d02_c7e1_4af5, "9.999999999999997e+22"},
		{0x44b5_2d02_c7e1_4af6, "1e+23"},
		{0x44b5_2d02_c7e1_4af7, "1.0000000000000001e+23"},
		{0x444b_1ae4_d6e2_ef4e, "999999999999999700000"},
		{0x444b_1ae4_d6e2_ef4f, "999999999999999900000"},
		{0x444b_1ae4_d6e2_ef50, "1e+21"},
		{0x3eb0_c6f7_a0b5_ed8c, "9.999999999999997e-7"},
		{0x3eb0_c6f7_a0b5_ed8d, "0.000001"},
		{0x41b3_de43_5555_5553, "333333333.3333332"},
		{0x41b3_de43_5555_5554, "333333333.33333325"},
		{0x41b3_de43_5555_5555, "333333333.3333333"},
		{0x41b3_de43_5555_5556, "333333333.3333334"},
		{0x41b3_de43_5555_5557, "333333333.33333343"},
		{0xbecb_f647_612f_3696, "-0.0000033333333333333333"},
	} {
		got := numberForm(math.Float64frombits(tc.bits))
		if got != tc.want {
			t.Errorf("numberForm(%016x) = %q, want %q", tc.bits, got, tc.want)
		}
	}

	// RFC 8785 section 3.2.2: minimal string escaping and literal order.
	sample := `{"string":"\u20ac$\u000F\u000aA'\u0042\u0022\u005c\\\"\/","literals":[null,true,false]}`
	wantSample := "{\"literals\":[null,true,false],\"string\":\"\u20ac$\\u000f\\nA'B\\\"\\\\\\\\\\\"/\"}"
	var parsed any
	if err := json.Unmarshal([]byte(sample), &parsed); err != nil {
		t.Fatalf("parse sample: %v", err)
	}
	got, err := canonicalJSON(parsed)
	if err != nil {
		t.Fatalf("canonicalise sample: %v", err)
	}
	if got != wantSample {
		t.Errorf("string sample:\n got %q\nwant %q", got, wantSample)
	}

	// RFC 8785 section 3.2.3: keys sorted by UTF-16 code units.
	order := `{"\u20ac":"Euro Sign","\r":"Carriage Return","\ufb33":"Hebrew Letter Dalet With Dagesh","1":"One","\ud83d\ude00":"Emoji: Grinning Face","\u0080":"Control","\u00f6":"Latin Small Letter O With Diaeresis"}`
	wantOrder := "{\"\\r\":\"Carriage Return\",\"1\":\"One\",\"\u0080\":\"Control\"," +
		"\"\u00f6\":\"Latin Small Letter O With Diaeresis\",\"\u20ac\":\"Euro Sign\"," +
		"\"\U0001f600\":\"Emoji: Grinning Face\",\"\ufb33\":\"Hebrew Letter Dalet With Dagesh\"}"
	if err := json.Unmarshal([]byte(order), &parsed); err != nil {
		t.Fatalf("parse order sample: %v", err)
	}
	got, err = canonicalJSON(parsed)
	if err != nil {
		t.Fatalf("canonicalise order sample: %v", err)
	}
	if got != wantOrder {
		t.Errorf("key order sample:\n got %q\nwant %q", got, wantOrder)
	}
}

// Number literals the number rule refuses: the server renders the spelling
// the client sent, so these cannot share a chain with the canonical spelling.
func TestLiteralsCanonical(t *testing.T) {
	for _, tc := range []struct {
		text string
		want bool
	}{
		{`{"a":0}`, true},
		{`{"a":1.5,"b":100,"c":1e-7}`, true},
		{`{"a":0.0}`, false},
		{`{"a":1.50}`, false},
		{`{"a":1e2}`, false},
		{`{"a":-0}`, false},
		{`{"a":"0.0"}`, true},                   // inside a string it is text, not a number
		{`{"a":1,"x":{"b":2.50}}`, false},       // nested values count too
		{`{"a":1e400}`, false},                  // beyond the float range
		{`{"minimum":9007199254740993}`, false}, // canonical text of the parsed value differs
		{`{"a":-1.5,"b":-0.5}`, true},           // negatives with canonical spellings
	} {
		if got := literalsCanonical(tc.text); got != tc.want {
			t.Errorf("literalsCanonical(%s) = %v, want %v", tc.text, got, tc.want)
		}
	}
}
