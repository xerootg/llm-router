// SPDX-License-Identifier: AGPL-3.0-only

package proxy

import (
	"strings"
	"testing"
)

func TestAnswerTokens(t *testing.T) {
	long := "data: {\"usage\":{\"completion_tokens\":5},\"pad\":\"" + strings.Repeat("x", maxCountLine) + "\"}\n\n"
	for _, tc := range []struct {
		name   string
		stream string
		want   int
		found  bool
	}{
		{"no stream", "", 0, false},
		{"text chunks only", "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n", 0, false},
		{"usage", "data: {\"choices\":[],\"usage\":{\"completion_tokens\":206}}\n\ndata: [DONE]\n\n", 206, true},
		{"timings", "data: {\"choices\":[],\"timings\":{\"predicted_n\":31}}\n\n", 31, true},
		{"usage wins in one chunk", "data: {\"usage\":{\"completion_tokens\":9},\"timings\":{\"predicted_n\":4}}\n\n", 9, true},
		{"timings when usage has no count", "data: {\"usage\":{\"prompt_tokens\":3},\"timings\":{\"predicted_n\":4}}\n\n", 4, true},
		{"null usage", "data: {\"usage\":null,\"timings\":{\"predicted_n\":4}}\n\n", 4, true},
		{"last chunk wins", "data: {\"timings\":{\"predicted_n\":1}}\n\ndata: {\"timings\":{\"predicted_n\":2}}\n\n", 2, true},
		{"later malformed keeps earlier", "data: {\"timings\":{\"predicted_n\":2}}\n\ndata: {\"usage\":{\"completion_tokens\":\n\n", 2, true},
		{"malformed", "data: {\"usage\":{\"completion_tokens\":7}\n\n", 0, false},
		{"wrong type", "data: {\"usage\":{\"completion_tokens\":\"7\"}}\n\n", 0, false},
		{"negative", "data: {\"usage\":{\"completion_tokens\":-1}}\n\n", 0, false},
		{"zero is a count", "data: {\"usage\":{\"completion_tokens\":0}}\n\n", 0, true},
		{"crlf", "data: {\"usage\":{\"completion_tokens\":8}}\r\n\r\n", 8, true},
		{"no space after colon", "data:{\"usage\":{\"completion_tokens\":8}}\n\n", 8, true},
		{"not a data line", "event: {\"usage\":{\"completion_tokens\":8}}\n\n", 0, false},
		{"unterminated last line", "data: {\"usage\":{\"completion_tokens\":8}}", 0, false},
		{"line over the bound", long, 0, false},
		{"line over the bound then a count", long + "data: {\"timings\":{\"predicted_n\":6}}\n\n", 6, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Every split into two reads gives the same count.
			for cut := 0; cut <= len(tc.stream); cut++ {
				if len(tc.stream) > 4096 && cut%997 != 0 && cut != len(tc.stream) {
					continue
				}
				var a answerTokens
				a.feed([]byte(tc.stream[:cut]))
				a.feed([]byte(tc.stream[cut:]))
				got, found := a.count()
				if got != tc.want || found != tc.found {
					t.Fatalf("cut %d: got %d %v, want %d %v", cut, got, found, tc.want, tc.found)
				}
			}
		})
	}
}

// One byte per read: the line buffer never holds more than the bound.
func TestAnswerTokensBytewise(t *testing.T) {
	stream := "data: {\"choices\":[]}\n\ndata: {\"choices\":[],\"usage\":{\"completion_tokens\":206}}\n\ndata: [DONE]\n\n"
	var a answerTokens
	for i := range len(stream) {
		a.feed([]byte{stream[i]})
		if len(a.line) > maxCountLine {
			t.Fatalf("line buffer %d bytes", len(a.line))
		}
	}
	if got, ok := a.count(); !ok || got != 206 {
		t.Fatalf("got %d %v, want 206 true", got, ok)
	}
}

func FuzzAnswerTokens(f *testing.F) {
	f.Add([]byte("data: {\"usage\":{\"completion_tokens\":206}}\n\n"), 3)
	f.Add([]byte("data: {\"timings\":{\"predicted_n\":1e400}}\n\n"), 0)
	f.Fuzz(func(t *testing.T, stream []byte, cut int) {
		if cut < 0 || cut > len(stream) {
			cut = len(stream) / 2
		}
		var a answerTokens
		a.feed(stream[:cut])
		a.feed(stream[cut:])
		if got, ok := a.count(); ok && got < 0 {
			t.Fatalf("negative count %d", got)
		}
		if len(a.line) > maxCountLine {
			t.Fatalf("line buffer %d bytes", len(a.line))
		}
	})
}

func TestAnswerTimingsRates(t *testing.T) {
	for _, tc := range []struct {
		name        string
		stream      string
		wantPrefill float64
		hasPrefill  bool
		smallPrompt bool
		wantDecode  float64
		hasDecode   bool
	}{
		{
			name:        "uncached prompt at threshold and multi-token decode",
			stream:      "data: {\"choices\":[],\"timings\":{\"cache_n\":100,\"prompt_n\":1024,\"prompt_per_second\":935.5,\"predicted_n\":12,\"predicted_per_second\":61.25}}\n\n",
			wantPrefill: 935.5,
			hasPrefill:  true,
			wantDecode:  61.25,
			hasDecode:   true,
		},
		{
			name:        "llama-server cache hit prompt_n 1 is smallUncachedPrompt",
			stream:      "data: {\"choices\":[],\"timings\":{\"cache_n\":5000,\"prompt_n\":1,\"prompt_per_second\":58.2,\"predicted_n\":4,\"predicted_per_second\":18}}\n\n",
			hasPrefill:  false,
			smallPrompt: true,
			wantDecode:  18,
			hasDecode:   true,
		},
		{
			name:        "below threshold 1023 is smallUncachedPrompt",
			stream:      "data: {\"choices\":[],\"timings\":{\"prompt_n\":1023,\"prompt_per_second\":800,\"predicted_n\":2,\"predicted_per_second\":40}}\n\n",
			hasPrefill:  false,
			smallPrompt: true,
			wantDecode:  40,
			hasDecode:   true,
		},
		{
			name:        "single predicted token does not report decode rate",
			stream:      "data: {\"choices\":[],\"timings\":{\"prompt_n\":2048,\"prompt_per_second\":400,\"predicted_n\":1,\"predicted_per_second\":10000}}\n\n",
			wantPrefill: 400,
			hasPrefill:  true,
			hasDecode:   false,
		},
		{
			name:        "later chunk below threshold resets earlier prefill and decode rates",
			stream:      "data: {\"timings\":{\"prompt_n\":2048,\"prompt_per_second\":900,\"predicted_n\":10,\"predicted_per_second\":50}}\n\ndata: {\"timings\":{\"prompt_n\":1,\"prompt_per_second\":45,\"predicted_n\":1,\"predicted_per_second\":999}}\n\n",
			hasPrefill:  false,
			smallPrompt: true,
			hasDecode:   false,
		},
		{
			name:       "non-positive rates ignored",
			stream:     "data: {\"choices\":[],\"timings\":{\"prompt_n\":2048,\"prompt_per_second\":0,\"predicted_n\":10,\"predicted_per_second\":-5}}\n\n",
			hasPrefill: false,
			hasDecode:  false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var a answerTokens
			a.feed([]byte(tc.stream))
			p, pok := a.prefillRate()
			if pok != tc.hasPrefill || (pok && p != tc.wantPrefill) {
				t.Fatalf("prefillRate = (%v, %v), want (%v, %v)", p, pok, tc.wantPrefill, tc.hasPrefill)
			}
			if got := a.smallUncachedPrompt(); got != tc.smallPrompt {
				t.Fatalf("smallUncachedPrompt = %v, want %v", got, tc.smallPrompt)
			}
			d, dok := a.decodeRate()
			if dok != tc.hasDecode || (dok && d != tc.wantDecode) {
				t.Fatalf("decodeRate = (%v, %v), want (%v, %v)", d, dok, tc.wantDecode, tc.hasDecode)
			}
		})
	}
}
