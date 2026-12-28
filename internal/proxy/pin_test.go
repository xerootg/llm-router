// SPDX-License-Identifier: AGPL-3.0-only

package proxy

import (
	"strings"
	"testing"

	"github.com/xerootg/llm-router/internal/fwesignals"
)

var splicePin = fwesignals.Pin{Instance: "9c41e07a5b3d2f18", ID: 2, Epoch: 7}

// splicePinJSON is the pin's member as the splice lays it in.
var splicePinJSON = string(splicePin.JSON())

func TestPinSplice(t *testing.T) {
	want := `{"fwe_slot":` + splicePinJSON
	for _, row := range []struct {
		name string
		body string
		out  string
		err  string
	}{
		{"empty object", `{}`, want + `}`, ""},
		{"one member", `{"messages":[]}`, want + `,"messages":[]}`, ""},
		{"leading space and newline", "  {\n \"a\":1}", "  " + want + ",\n \"a\":1}", ""},
		{"array", `[]`, "", "not a JSON object"},
		{"empty", ``, "", "not a JSON object"},
	} {
		t.Run(row.name, func(t *testing.T) {
			got, err := withSlotPin([]byte(row.body), splicePin)
			if row.err != "" {
				if err == nil || !strings.Contains(err.Error(), row.err) {
					t.Fatalf("withSlotPin(%q) error = %v, want %q", row.body, err, row.err)
				}
				return
			}
			if err != nil {
				t.Fatalf("withSlotPin(%q) error = %v", row.body, err)
			}
			if string(got) != row.out {
				t.Fatalf("withSlotPin(%q) = %q, want %q", row.body, got, row.out)
			}
		})
	}
}

func TestHasTopLevelKey(t *testing.T) {
	for _, row := range []struct {
		name string
		body string
		want bool
		ok   bool
	}{
		{"present", `{"fwe_slot":{"id":1},"messages":[]}`, true, true},
		{"absent", `{"messages":[]}`, false, true},
		{"nested", `{"outer":{"fwe_slot":{}}}`, false, true},
		{"in a string", `{"note":"fwe_slot"}`, false, true},
		{"empty object", `{}`, false, true},
		{"array", `[]`, false, false},
		{"malformed", `{"fwe_slot":`, false, false},
		{"empty", ``, false, false},
	} {
		t.Run(row.name, func(t *testing.T) {
			got, err := hasTopLevelKey([]byte(row.body), "fwe_slot")
			if got != row.want || (err == nil) != row.ok {
				t.Fatalf("hasTopLevelKey(%q) = %v, %v, want %v, ok %v", row.body, got, err, row.want, row.ok)
			}
		})
	}
}

func TestReadSlotConflict(t *testing.T) {
	for _, row := range []struct {
		name string
		body string
		code string
		want bool
	}{
		{"slot conflict", `{"error":{"type":"slot_conflict","code":"slot_epoch"}}`, "slot_epoch", true},
		{"slot conflict no code", `{"error":{"type":"slot_conflict"}}`, "", true},
		{"other error", `{"error":{"type":"bad_request","code":"x"}}`, "", false},
		{"no error member", `{"message":"gone"}`, "", false},
		{"empty", ``, "", false},
	} {
		t.Run(row.name, func(t *testing.T) {
			code, ok := readSlotConflict([]byte(row.body))
			if ok != row.want || code != row.code {
				t.Fatalf("readSlotConflict(%q) = %q, %v, want %q, %v", row.body, code, ok, row.code, row.want)
			}
		})
	}
}
