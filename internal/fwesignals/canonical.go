// SPDX-License-Identifier: AGPL-3.0-only

// Package fwesignals implements the router side of the fwe scheduler-signals
// contract (GET /fwe/v1/signals, schema version 5): the prefix chain a chat
// request hashes to, and the cached-token credit, pin and throughput rates a
// signals body earns it. The rules follow docs/spec/scheduler-signals.md in
// the fwe-engine repository. Wherever a value is unknown, malformed or
// refused the answer is zero or no chain, so a router using this package can
// under-count a backend's cache but never over-count it.
package fwesignals

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// canonicalJSON renders v in the RFC 8785 canonical JSON form: object keys
// sorted by UTF-16 code units, numbers in the ECMAScript
// Number.prototype.toString form, strings with minimal escaping, no
// whitespace. Values must come from encoding/json (map[string]any, []any,
// string, float64, bool, nil); anything else is an error.
func canonicalJSON(v any) (string, error) {
	var b strings.Builder
	if err := writeCanonical(&b, v); err != nil {
		return "", err
	}
	return b.String(), nil
}

func writeCanonical(b *strings.Builder, v any) error {
	switch x := v.(type) {
	case nil:
		b.WriteString("null")
	case bool:
		if x {
			b.WriteString("true")
		} else {
			b.WriteString("false")
		}
	case string:
		writeString(b, x)
	case float64:
		b.WriteString(numberForm(x))
	case []any:
		b.WriteByte('[')
		for i, item := range x {
			if i > 0 {
				b.WriteByte(',')
			}
			if err := writeCanonical(b, item); err != nil {
				return err
			}
		}
		b.WriteByte(']')
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Slice(keys, func(i, j int) bool { return lessUTF16(keys[i], keys[j]) })
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteByte(',')
			}
			writeString(b, k)
			b.WriteByte(':')
			if err := writeCanonical(b, x[k]); err != nil {
				return err
			}
		}
		b.WriteByte('}')
	default:
		return fmt.Errorf("canonical JSON: unsupported value of type %T", v)
	}
	return nil
}

// writeString writes s with RFC 8785's escaping: `"` and `\`, the five short
// control escapes, other C0 controls as lower-case `\u00xx`, everything else
// literal.
func writeString(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\b':
			b.WriteString(`\b`)
		case '\t':
			b.WriteString(`\t`)
		case '\n':
			b.WriteString(`\n`)
		case '\f':
			b.WriteString(`\f`)
		case '\r':
			b.WriteString(`\r`)
		default:
			if r < 0x20 {
				b.WriteString(`\u`)
				const hex = "0123456789abcdef"
				b.WriteByte(hex[r>>12&0xf])
				b.WriteByte(hex[r>>8&0xf])
				b.WriteByte(hex[r>>4&0xf])
				b.WriteByte(hex[r&0xf])
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}

// numberForm renders x the way ECMAScript's Number.prototype.toString does
// (RFC 8785 section 3.2.2.3): the shortest round-trip digits s (k of them)
// with the value s * 10^(n-k), laid out by the position of n. Go's shortest
// float formatting supplies the same digits as ECMAScript's wherever the
// shortest digits are unique; where two round-trip forms of one value exist
// and ECMAScript picks the closer one, this can print the other form. A
// router that prints another form only refuses a literal the server accepts,
// which under-counts.
func numberForm(x float64) string {
	if x == 0 {
		return "0"
	}
	if x < 0 {
		return "-" + numberForm(-x)
	}
	sci := strconv.FormatFloat(x, 'e', -1, 64)
	mantissa, expText, ok := strings.Cut(sci, "e")
	if !ok {
		// Unreachable for finite x: FormatFloat always writes an exponent here.
		return strconv.FormatFloat(x, 'g', -1, 64)
	}
	exp, err := strconv.Atoi(expText)
	if err != nil {
		return strconv.FormatFloat(x, 'g', -1, 64)
	}
	digits := strings.ReplaceAll(mantissa, ".", "")
	k := len(digits)
	n := exp + 1
	switch {
	case k <= n && n <= 21:
		return digits + strings.Repeat("0", n-k)
	case 0 < n && n <= 21:
		return digits[:n] + "." + digits[n:]
	case -6 < n && n <= 0:
		return "0." + strings.Repeat("0", -n) + digits
	default:
		e := n - 1
		sign := "+"
		if e < 0 {
			sign, e = "-", -e
		}
		body := digits[:1]
		if len(digits) > 1 {
			body += "." + digits[1:]
		}
		return body + "e" + sign + strconv.Itoa(e)
	}
}

// lessUTF16 orders a and b by their UTF-16 code units (RFC 8785 section
// 3.2.3), the order ECMAScript property sort uses.
func lessUTF16(a, b string) bool {
	var ua, ub [2]uint16
	for a != "" && b != "" {
		ra, sa := utf8.DecodeRuneInString(a)
		rb, sb := utf8.DecodeRuneInString(b)
		na, nb := utf16Units(ra, ua[:]), utf16Units(rb, ub[:])
		for i := range na {
			if i >= len(nb) {
				return false
			}
			if na[i] != nb[i] {
				return na[i] < nb[i]
			}
		}
		if len(nb) > len(na) {
			return true
		}
		a, b = a[sa:], b[sb:]
	}
	return b != ""
}

// utf16Units writes r's UTF-16 code units into out and returns that slice.
func utf16Units(r rune, out []uint16) []uint16 {
	if r >= 0x10000 && r <= 0x10FFFF {
		r -= 0x10000
		out[0] = uint16(0xD800 | (r >> 10))
		out[1] = uint16(0xDC00 | (r & 0x3FF))
		return out[:2]
	}
	out[0] = uint16(r)
	return out[:1]
}
