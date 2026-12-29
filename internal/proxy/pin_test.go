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
		nctx int
		want bool
	}{
		{"slot conflict", `{"error":{"type":"slot_conflict","code":"slot_epoch"}}`, "slot_epoch", 0, true},
		{"slot conflict engine epoch shape", `{"error":{"type":"slot_conflict","code":"slot_epoch","slot":{"id":1,"epoch":5,"busy":false}}}`, "slot_epoch", 0, true},
		{"slot conflict engine busy shape", `{"error":{"type":"slot_conflict","code":"slot_busy","slot":{"id":1,"epoch":5,"busy":true}}}`, "slot_busy", 0, true},
		{"slot conflict with n_ctx", `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"id":1,"epoch":4,"busy":false,"n_ctx":204800}}}`, "slot_ctx", 204800, true},
		{"slot conflict n_ctx 1", `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"id":1,"epoch":4,"busy":false,"n_ctx":1}}}`, "slot_ctx", 1, true},
		{"slot conflict zero n_ctx", `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"n_ctx":0}}}`, "slot_ctx", 0, true},
		{"slot conflict negative n_ctx", `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"n_ctx":-5}}}`, "slot_ctx", 0, true},
		{"slot conflict float n_ctx", `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"n_ctx":204800.5}}}`, "slot_ctx", 0, true},
		{"slot conflict quoted string n_ctx", `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"n_ctx":"204800"}}}`, "slot_ctx", 0, true},
		{"slot conflict maxint n_ctx", `{"error":{"type":"slot_conflict","code":"slot_ctx","slot":{"n_ctx":9223372036854775807}}}`, "slot_ctx", 0, true},
		{"slot conflict string slot", `{"error":{"type":"slot_conflict","code":"slot_epoch","slot":"unexpected"}}`, "slot_epoch", 0, true},
		{"slot conflict no code", `{"error":{"type":"slot_conflict"}}`, "", 0, true},
		{"other error", `{"error":{"type":"bad_request","code":"x"}}`, "", 0, false},
		{"no error member", `{"message":"gone"}`, "", 0, false},
		{"empty", ``, "", 0, false},
	} {
		t.Run(row.name, func(t *testing.T) {
			code, nctx, ok := readSlotConflict([]byte(row.body))
			if ok != row.want || code != row.code || nctx != row.nctx {
				t.Fatalf("readSlotConflict(%q) = %q, %d, %v, want %q, %d, %v", row.body, code, nctx, ok, row.code, row.nctx, row.want)
			}
		})
	}
	for _, known := range []string{"slot_instance", "slot_epoch", "slot_busy", "slot_ctx"} {
		if got := conflictCode(known); got != known {
			t.Fatalf("conflictCode(%q) = %q, want %q", known, got, known)
		}
	}
	if got := conflictCode("unknown_code"); got != "other" {
		t.Fatalf("conflictCode(unknown) = %q, want other", got)
	}
}
