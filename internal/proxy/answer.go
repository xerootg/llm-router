// SPDX-License-Identifier: AGPL-3.0-only

package proxy

import (
	"bytes"
	"encoding/json"
)

// maxCountLine bounds the data line answerTokens will parse. The chunks that
// carry a token count (the final one, or the usage chunk after it) hold no
// answer text and stay far below it; a longer line is skipped unparsed.
const maxCountLine = 64 << 10

// answerTokens reads the length of a streamed answer, in tokens, from the
// counts the backend reports in its chunks: usage.completion_tokens (sent
// when the request asks for stream_options.include_usage) or
// timings.predicted_n (llama-server's final chunk; an fwe engine's when the
// request sets timings_per_token). The last chunk with a count wins, and
// within one chunk usage wins over timings. It only reads: the bytes it is
// fed are the ones the proxy writes to the client, untouched. The zero value
// starts at the first line of the stream.
type answerTokens struct {
	line []byte
	// skip is set once the current line outgrows maxCountLine: the rest of
	// it is dropped unread.
	skip   bool
	tokens int
	found  bool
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

// chunkCounts is the part of a chunk that carries a token count.
type chunkCounts struct {
	Usage *struct {
		CompletionTokens *int `json:"completion_tokens"`
	} `json:"usage"`
	Timings *struct {
		PredictedN *int `json:"predicted_n"`
	} `json:"timings"`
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
}
