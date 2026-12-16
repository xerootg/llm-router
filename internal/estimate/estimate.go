// SPDX-License-Identifier: AGPL-3.0-only

// Package estimate derives a cheap token estimate and a conversation key from a
// request body without tokenizing it.
package estimate

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
)

// Params tune the estimate.
type Params struct {
	BytesPerToken    float64
	ImageTokens      int
	DefaultMaxTokens int
	// AffinityMessages is the number of non-system chat messages in the key.
	AffinityMessages int
	// AffinityPromptBytes is how much of a raw prompt goes into the key.
	AffinityPromptBytes int
}

// Info is what the router needs to know about a request body.
type Info struct {
	// PromptTokens is the estimated prompt size, images included.
	PromptTokens int
	// OutputTokens is the requested output limit (or the default).
	OutputTokens int
	// Images is the number of inline images found.
	Images int
	// Model is the "model" field, if any.
	Model string
	// Stream is the "stream" field.
	Stream bool
	// ConversationKey identifies the conversation prefix ("" if none).
	ConversationKey string
}

// imageKeys are object keys whose long string values are binary payloads.
var imageKeys = map[string]bool{
	"data": true, "image": true, "images": true, "image_url": true, "url": true,
	"b64_json": true, "multimodal_data": true, "input_image": true, "image_data": true, "file_data": true,
}

const longBlob = 1024

// Analyze estimates a request. noOutput is true for endpoints that do not
// generate (embeddings, rerank). clientID is mixed into the conversation key so
// different callers never share an entry.
func Analyze(body []byte, noOutput bool, clientID string, p Params) Info {
	var info Info
	bpt := p.BytesPerToken
	if bpt <= 0 {
		bpt = 3
	}
	var doc any
	if len(body) == 0 || json.Unmarshal(body, &doc) != nil {
		info.PromptTokens = ceilDiv(len(body), bpt)
		if !noOutput {
			info.OutputTokens = p.DefaultMaxTokens
		}
		return info
	}
	imgBytes := 0
	walk(doc, "", func(key, s string) {
		if isBlob(key, s) {
			info.Images++
			imgBytes += len(s)
		}
	})
	textBytes := max(len(body)-imgBytes, 0)
	info.PromptTokens = ceilDiv(textBytes, bpt) + info.Images*p.ImageTokens

	obj, _ := doc.(map[string]any)
	if obj != nil {
		if m, ok := obj["model"].(string); ok {
			info.Model = m
		}
		if s, ok := obj["stream"].(bool); ok {
			info.Stream = s
		}
	}
	if !noOutput {
		info.OutputTokens = p.DefaultMaxTokens
		for _, k := range []string{"max_completion_tokens", "max_tokens", "max_output_tokens", "n_predict"} {
			if v, ok := obj[k].(float64); ok {
				if v >= 0 {
					info.OutputTokens = int(v)
				}
				break
			}
		}
	}
	info.ConversationKey = conversationKey(obj, clientID, p)
	return info
}

func ceilDiv(n int, d float64) int {
	if n <= 0 {
		return 0
	}
	v := float64(n) / d
	i := int(v)
	if float64(i) < v {
		i++
	}
	return i
}

func isBlob(key, s string) bool {
	if strings.HasPrefix(s, "data:") && len(s) > 64 {
		return true
	}
	return len(s) >= longBlob && imageKeys[key] && !strings.ContainsAny(s[:longBlob], " \n")
}

// walk calls fn for every string value with the nearest object key.
func walk(v any, key string, fn func(key, s string)) {
	switch t := v.(type) {
	case string:
		fn(key, t)
	case []any:
		for _, e := range t {
			walk(e, key, fn)
		}
	case map[string]any:
		for k, e := range t {
			walk(e, k, fn)
		}
	}
}

func conversationKey(obj map[string]any, clientID string, p Params) string {
	if obj == nil {
		return ""
	}
	var parts []any
	if sys, ok := obj["system"]; ok { // Anthropic Messages API
		parts = append(parts, sys)
	}
	if ins, ok := obj["instructions"]; ok { // OpenAI Responses API
		parts = append(parts, ins)
	}
	msgs, _ := obj["messages"].([]any)
	if msgs == nil {
		msgs, _ = obj["input"].([]any)
	}
	switch {
	case msgs != nil:
		n := 0
		for _, m := range msgs {
			mo, _ := m.(map[string]any)
			role, _ := mo["role"].(string)
			if role == "system" || role == "developer" {
				parts = append(parts, m)
				continue
			}
			if n >= p.AffinityMessages {
				break
			}
			parts = append(parts, m)
			n++
		}
		if n == 0 {
			return ""
		}
	default:
		var prompt string
		switch v := obj["prompt"].(type) {
		case string:
			prompt = v
		default:
			if s, ok := obj["input"].(string); ok {
				prompt = s
			}
		}
		if prompt == "" {
			return ""
		}
		if len(prompt) > p.AffinityPromptBytes {
			prompt = prompt[:p.AffinityPromptBytes]
		}
		parts = append(parts, prompt)
	}
	h := sha256.New()
	h.Write([]byte(clientID))
	h.Write([]byte{0})
	if m, ok := obj["model"].(string); ok {
		h.Write([]byte(m))
	}
	h.Write([]byte{0})
	// encoding/json sorts map keys, so the encoding is canonical.
	enc, _ := json.Marshal(parts)
	h.Write(enc)
	return hex.EncodeToString(h.Sum(nil)[:16])
}
