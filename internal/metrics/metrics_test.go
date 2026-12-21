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

func TestHistogram(t *testing.T) {
	r := New()
	h := r.Histogram("t_seconds", "help", []float64{1, 2, 4}, "backend")
	h.Observe(0.5, "a")
	h.Observe(1, "a")
	h.Observe(1, "a")
	h.Observe(9, "a")
	h.Observe(3, "b")
	var b strings.Builder
	if err := r.Write(&b); err != nil {
		t.Fatal(err)
	}
	want := `# HELP t_seconds help
# TYPE t_seconds histogram
t_seconds_bucket{backend="a",le="1"} 3
t_seconds_bucket{backend="a",le="2"} 3
t_seconds_bucket{backend="a",le="4"} 4
t_seconds_bucket{backend="a",le="+Inf"} 4
t_seconds_sum{backend="a"} 11.5
t_seconds_count{backend="a"} 4
t_seconds_bucket{backend="b",le="1"} 0
t_seconds_bucket{backend="b",le="2"} 0
t_seconds_bucket{backend="b",le="4"} 1
t_seconds_bucket{backend="b",le="+Inf"} 1
t_seconds_sum{backend="b"} 3
t_seconds_count{backend="b"} 1
`
	if got := b.String(); got != want {
		t.Fatalf("output:\n%s\nwant:\n%s", got, want)
	}
}
