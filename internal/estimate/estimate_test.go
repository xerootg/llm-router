// SPDX-License-Identifier: AGPL-3.0-only

package estimate

import (
	"strings"
	"testing"
)

var p = Params{BytesPerToken: 3, ImageTokens: 2000, DefaultMaxTokens: 8192, AffinityMessages: 1, AffinityPromptBytes: 64}

func TestAnalyzeTokens(t *testing.T) {
	img := "data:image/png;base64," + strings.Repeat("A", 300_000)
	tests := []struct {
		name               string
		body               string
		noOutput           bool
		minPrompt, maxPrmt int
		output, images     int
	}{
		{"chat with max_tokens", `{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("x", 3000) + `"}],"max_tokens":100}`,
			false, 1000, 1100, 100, 0},
		{"no output limit uses default", `{"prompt":"hello"}`, false, 1, 10, 8192, 0},
		{"n_predict -1 uses default", `{"prompt":"hello","n_predict":-1}`, false, 1, 20, 8192, 0},
		{"max_completion_tokens wins", `{"prompt":"hi","max_completion_tokens":7,"max_tokens":9}`, false, 1, 20, 7, 0},
		{"embeddings have no output", `{"input":"hello"}`, true, 1, 10, 0, 0},
		{"inline image counted as image tokens, not bytes", `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"` + img + `"}},{"type":"text","text":"what"}]}]}`,
			false, 2000, 2100, 8192, 1},
		{"not JSON: bytes only", strings.Repeat("z", 30), false, 10, 10, 8192, 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			i := Analyze([]byte(tc.body), tc.noOutput, "", p)
			if i.PromptTokens < tc.minPrompt || i.PromptTokens > tc.maxPrmt {
				t.Errorf("prompt %d, want %d..%d", i.PromptTokens, tc.minPrompt, tc.maxPrmt)
			}
			if i.OutputTokens != tc.output {
				t.Errorf("output %d, want %d", i.OutputTokens, tc.output)
			}
			if i.Images != tc.images {
				t.Errorf("images %d, want %d", i.Images, tc.images)
			}
		})
	}
}

func TestConversationKey(t *testing.T) {
	turn1 := `{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"first"}]}`
	turn2 := `{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"first"},{"role":"assistant","content":"ok"},{"role":"user","content":"second"}]}`
	other := `{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"different"}]}`
	k1 := Analyze([]byte(turn1), false, "client", p).ConversationKey
	k2 := Analyze([]byte(turn2), false, "client", p).ConversationKey
	k3 := Analyze([]byte(other), false, "client", p).ConversationKey
	k4 := Analyze([]byte(turn1), false, "someone-else", p).ConversationKey
	if k1 == "" || k1 != k2 {
		t.Fatalf("turns of one conversation differ: %q %q", k1, k2)
	}
	if k1 == k3 || k1 == k4 {
		t.Fatal("different conversations or clients share a key")
	}
	pa := Analyze([]byte(`{"prompt":"`+strings.Repeat("p", 100)+`tail-a"}`), false, "", p).ConversationKey
	pb := Analyze([]byte(`{"prompt":"`+strings.Repeat("p", 100)+`tail-b"}`), false, "", p).ConversationKey
	if pa == "" || pa != pb {
		t.Fatal("raw prompts with the same prefix should share a key")
	}
	anth1 := Analyze([]byte(`{"system":"s","messages":[{"role":"user","content":"q"}]}`), false, "", p).ConversationKey
	anth2 := Analyze([]byte(`{"system":"t","messages":[{"role":"user","content":"q"}]}`), false, "", p).ConversationKey
	if anth1 == anth2 {
		t.Fatal("system prompt not part of the key")
	}
	if Analyze([]byte(`{"messages":[]}`), false, "", p).ConversationKey != "" {
		t.Fatal("empty conversation should have no key")
	}
}
