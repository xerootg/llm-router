// SPDX-License-Identifier: AGPL-3.0-only

package proxy

import (
	"bytes"
	"encoding/json"
	"math"

	"github.com/xerootg/llm-router/internal/balancer"
)

// maxCountLine bounds the data line answerTokens will parse. The chunks that
// carry a token count (the final one, or the usage chunk after it) hold no
// answer text and stay far below it; a longer line is skipped unparsed.
const maxCountLine = 64 << 10

// minReportedDecodeTokens is the smallest timings.predicted_n for which
// timings.predicted_per_second reflects real decode steps (token 0 comes from
// prompt evaluation, so predicted_n == 1 can carry zero decode time).
const minReportedDecodeTokens = 2

// answerTokens reads the length and engine-measured throughput of a streamed
// answer from the counts the backend reports in its chunks:
// usage.completion_tokens (sent when the request asks for
// stream_options.include_usage) or timings.predicted_n (llama-server's final
// chunk; an fwe engine's on the final chunk by default), timings.cache_n (the
// prompt tokens reused from cache), timings.prompt_n and
// timings.prompt_per_second (uncached prefill throughput), and
// timings.predicted_per_second (engine-measured decode throughput). The last
// chunk with a count wins, and within one chunk usage wins over timings for
// the token count. It only reads: the bytes it is fed are the ones the proxy
// writes to the client, untouched. The zero value starts at the first line of
// the stream.
type answerTokens struct {
	line []byte
	// skip is set once the current line outgrows maxCountLine: the rest of
	// it is dropped unread.
	skip   bool
	tokens int
	found  bool
	cacheN int
	// cacheSet says a chunk carried timings.cache_n.
	cacheSet bool
	promptN  int
	// promptNSet says a chunk carried a non-negative timings.prompt_n.
	promptNSet  bool
	prefillTokS float64
	prefillSet  bool
	decodeTokS  float64
	decodeSet   bool
}

// feed reads one chunk of the stream.
func (a *answerTokens) feed(p []byte) {
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		part := p
		if i >= 0 {
			part = p[:i]
		}
		if !a.skip {
			if len(a.line)+len(part) > maxCountLine {
				a.skip = true
				a.line = a.line[:0]
			} else {
				a.line = append(a.line, part...)
			}
		}
		if i < 0 {
			return
		}
		if !a.skip {
			a.parse(a.line)
		}
		a.line = a.line[:0]
		a.skip = false
		p = p[i+1:]
	}
}

// count is the token count of the answer, ok false when no chunk carried one.
func (a *answerTokens) count() (int, bool) {
	return a.tokens, a.found
}

// cache is the prompt tokens the backend reused from the pinned slot, ok
// false when no chunk carried one.
func (a *answerTokens) cache() (int, bool) {
	return a.cacheN, a.cacheSet
}

// prefillRate is the engine-reported uncached prefill rate
// (timings.prompt_per_second), ok true only when timings.prompt_n is at least
// balancer.MinPrefillTokens and the rate is finite and positive.
func (a *answerTokens) prefillRate() (float64, bool) {
	return a.prefillTokS, a.prefillSet
}

// smallUncachedPrompt reports that a chunk carried a non-negative
// timings.prompt_n below balancer.MinPrefillTokens (for example llama-server's
// prompt_n = 1 on a full KV cache hit, or a short continuation): too few
// tokens were prefilled to measure batched prefill speed, so the proxy must
// not fall back to estimating prefill from wall-clock TTFT either.
func (a *answerTokens) smallUncachedPrompt() bool {
	return a.promptNSet && a.promptN < balancer.MinPrefillTokens
}

// decodeRate is the engine-reported decode rate
// (timings.predicted_per_second), ok true when timings.predicted_n >= 2 and
// the rate is finite and positive.
func (a *answerTokens) decodeRate() (float64, bool) {
	return a.decodeTokS, a.decodeSet
}

// chunkCounts is the part of a chunk that carries a token count or timings.
type chunkCounts struct {
	Usage *struct {
		CompletionTokens *int `json:"completion_tokens"`
	} `json:"usage"`
	Timings *struct {
		PromptN            *int     `json:"prompt_n"`
		PromptPerSecond    *float64 `json:"prompt_per_second"`
		PredictedN         *int     `json:"predicted_n"`
		PredictedPerSecond *float64 `json:"predicted_per_second"`
		CacheN             *int     `json:"cache_n"`
	} `json:"timings"`
}

func finitePositive(v *float64) bool {
	return v != nil && *v > 0 && !math.IsNaN(*v) && !math.IsInf(*v, 0)
}

// parse takes the count from one complete line, if it is a data line whose
// JSON carries one. Anything else (other fields, [DONE], malformed JSON, a
// negative count) is ignored.
func (a *answerTokens) parse(line []byte) {
	line = bytes.TrimSuffix(line, []byte("\r"))
	payload, ok := bytes.CutPrefix(line, []byte(dataPrefix))
	if !ok {
		return
	}
	if !bytes.Contains(payload, []byte(`"usage"`)) && !bytes.Contains(payload, []byte(`"timings"`)) {
		return
	}
	var c chunkCounts
	if json.Unmarshal(payload, &c) != nil {
		return
	}
	switch {
	case c.Usage != nil && c.Usage.CompletionTokens != nil && *c.Usage.CompletionTokens >= 0:
		a.tokens, a.found = *c.Usage.CompletionTokens, true
	case c.Timings != nil && c.Timings.PredictedN != nil && *c.Timings.PredictedN >= 0:
		a.tokens, a.found = *c.Timings.PredictedN, true
	}
	if c.Timings == nil {
		return
	}
	if c.Timings.CacheN != nil && *c.Timings.CacheN >= 0 {
		a.cacheN, a.cacheSet = *c.Timings.CacheN, true
	}
	if c.Timings.PromptN != nil && *c.Timings.PromptN >= 0 {
		a.promptN, a.promptNSet = *c.Timings.PromptN, true
		if *c.Timings.PromptN >= balancer.MinPrefillTokens && finitePositive(c.Timings.PromptPerSecond) {
			a.prefillTokS, a.prefillSet = *c.Timings.PromptPerSecond, true
		} else {
			a.prefillTokS, a.prefillSet = 0, false
		}
	}
	if c.Timings.PredictedN != nil && *c.Timings.PredictedN >= 0 {
		if *c.Timings.PredictedN >= minReportedDecodeTokens && finitePositive(c.Timings.PredictedPerSecond) {
			a.decodeTokS, a.decodeSet = *c.Timings.PredictedPerSecond, true
		} else {
			a.decodeTokS, a.decodeSet = 0, false
		}
	}
}
