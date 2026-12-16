// SPDX-License-Identifier: AGPL-3.0-only

package metrics

import (
	"strings"
	"testing"
)

// Label values use only the escapes the Prometheus text format knows; other
// characters, UTF-8 and tabs included, are written as they are.
func TestLabelEscaping(t *testing.T) {
	r := New()
	c := r.Counter("x_total", "help", "backend")
	c.Inc("café\tbox \"q\" a\\b\nc")
	var b strings.Builder
	if err := r.Write(&b); err != nil {
		t.Fatal(err)
	}
	want := "x_total{backend=\"café\tbox \\\"q\\\" a\\\\b\\nc\"} 1\n"
	if !strings.Contains(b.String(), want) {
		t.Fatalf("output:\n%s\nwant line:\n%s", b.String(), want)
	}
}
