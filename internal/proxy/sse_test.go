// SPDX-License-Identifier: AGPL-3.0-only

package proxy

import (
	"math"
	"testing"
	"time"
)

func TestSSEEvents(t *testing.T) {
	// A stream is read in chunks whose borders fall anywhere; what counts is
	// the lines that open with "data:" once the chunks are joined again.
	chunks := [][]string{
		{"data: {\"n\":1}\n", "\n", "data: {\"n\":2}\n\ndata: [DONE]\n\n"},
		{"event: content_block_delta\n", "da", "ta: {\"delta\":1}\r\n\r\n", ": keep-alive\n\n"},
		{"data:{\"n\":3}\n\n", "xdata: {\"n\":4}\n\n"},
		{"data:", " {\"n\":5}\n\n"},
		{"data: {\"n\":7}", "\n", "\ndata: {\"n\":8}\n"},
		{"daxta: x\ndata:{\"n\":6}\n"},
		{"data: 12\n\n", "data: 3\n\n"},
	}
	want := []int{3, 1, 1, 1, 2, 1, 2}
	for i, c := range chunks {
		var e sseEvents
		total := 0
		for _, part := range c {
			total += e.feed([]byte(part))
		}
		if total != want[i] {
			t.Fatalf("chunks %d: %d data events, want %d", i, total, want[i])
		}
	}
}

func TestDecodeSpeed(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	tests := []struct {
		name   string
		events int
		span   time.Duration
		want   float64
		wantOK bool
	}{
		{"34 events over one second are 32 tokens", 34, time.Second, 32, true},
		{"one read carries no time", 48, 0, 0, false},
		{"under a millisecond is no measurement", 48, 999 * time.Microsecond, 0, false},
		{"too few events", 33, time.Second, 0, false},
		{"64 events over 200 ms", 64, 200 * time.Millisecond, 310, true},
		{"exactly a millisecond is a measurement", 48, time.Millisecond, 46000, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := decodeSpeed(tc.events, t0, t0.Add(tc.span))
			if ok != tc.wantOK || math.Abs(got-tc.want) > 1e-9 {
				t.Fatalf("decodeSpeed(%d, %v) = %v, %v; want %v, %v", tc.events, tc.span, got, ok, tc.want, tc.wantOK)
			}
		})
	}
}
