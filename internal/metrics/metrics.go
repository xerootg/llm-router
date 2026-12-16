// SPDX-License-Identifier: AGPL-3.0-only

// Package metrics is a minimal Prometheus text-format registry (counters,
// gauges and gauge callbacks with labels), enough for this service without the
// client_golang dependency tree.
package metrics

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
)

type kind int

const (
	counter kind = iota
	gauge
)

type family struct {
	name, help string
	kind       kind
	labels     []string
	mu         sync.Mutex
	values     map[string]float64 // key: joined label values
	collect    func(emit func(value float64, labelValues ...string))
}

// Registry holds metric families in registration order.
type Registry struct {
	mu       sync.Mutex
	families []*family
}

// New returns an empty registry.
func New() *Registry { return &Registry{} }

func (r *Registry) add(f *family) *family {
	f.values = map[string]float64{}
	r.mu.Lock()
	r.families = append(r.families, f)
	r.mu.Unlock()
	return f
}

// Vec is a counter or gauge with labels.
type Vec struct{ f *family }

// Counter registers a counter family.
func (r *Registry) Counter(name, help string, labels ...string) *Vec {
	return &Vec{r.add(&family{name: name, help: help, kind: counter, labels: labels})}
}

// Gauge registers a gauge family that is set explicitly.
func (r *Registry) Gauge(name, help string, labels ...string) *Vec {
	return &Vec{r.add(&family{name: name, help: help, kind: gauge, labels: labels})}
}

// GaugeFunc registers a gauge family whose values are produced at scrape time.
func (r *Registry) GaugeFunc(name, help string, labels []string, collect func(emit func(value float64, labelValues ...string))) {
	r.add(&family{name: name, help: help, kind: gauge, labels: labels, collect: collect})
}

const sep = "\xff"

// Add adds d to the series with the given label values.
func (v *Vec) Add(d float64, labelValues ...string) {
	v.check(labelValues)
	k := strings.Join(labelValues, sep)
	v.f.mu.Lock()
	v.f.values[k] += d
	v.f.mu.Unlock()
}

// Inc adds 1.
func (v *Vec) Inc(labelValues ...string) { v.Add(1, labelValues...) }

// Set sets the series value (gauges).
func (v *Vec) Set(x float64, labelValues ...string) {
	v.check(labelValues)
	k := strings.Join(labelValues, sep)
	v.f.mu.Lock()
	v.f.values[k] = x
	v.f.mu.Unlock()
}

// Value returns the current value of a series (for tests).
func (v *Vec) Value(labelValues ...string) float64 {
	k := strings.Join(labelValues, sep)
	v.f.mu.Lock()
	defer v.f.mu.Unlock()
	return v.f.values[k]
}

func (v *Vec) check(lv []string) {
	if len(lv) != len(v.f.labels) {
		panic(fmt.Sprintf("metric %s: got %d label values, want %d", v.f.name, len(lv), len(v.f.labels)))
	}
}

// Write renders all families in the Prometheus text exposition format.
func (r *Registry) Write(w io.Writer) error {
	r.mu.Lock()
	fams := append([]*family(nil), r.families...)
	r.mu.Unlock()
	var b strings.Builder
	for _, f := range fams {
		typ := "counter"
		if f.kind == gauge {
			typ = "gauge"
		}
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s %s\n", f.name, f.help, f.name, typ)
		type series struct {
			lv []string
			v  float64
		}
		var ss []series
		if f.collect != nil {
			f.collect(func(v float64, lv ...string) {
				if len(lv) == len(f.labels) {
					ss = append(ss, series{lv, v})
				}
			})
		} else {
			f.mu.Lock()
			for k, v := range f.values {
				var lv []string
				if len(f.labels) > 0 {
					lv = strings.Split(k, sep)
				}
				ss = append(ss, series{lv, v})
			}
			f.mu.Unlock()
			sort.Slice(ss, func(i, j int) bool { return strings.Join(ss[i].lv, sep) < strings.Join(ss[j].lv, sep) })
		}
		for _, s := range ss {
			b.WriteString(f.name)
			if len(f.labels) > 0 {
				b.WriteByte('{')
				for i, l := range f.labels {
					if i > 0 {
						b.WriteByte(',')
					}
					fmt.Fprintf(&b, "%s=\"%s\"", l, labelEscaper.Replace(s.lv[i]))
				}
				b.WriteByte('}')
			}
			b.WriteByte(' ')
			b.WriteString(formatFloat(s.v))
			b.WriteByte('\n')
		}
	}
	_, err := io.WriteString(w, b.String())
	return err
}

// labelEscaper escapes a label value for the Prometheus text format, which
// knows only \\, \" and \n. Other bytes, UTF-8 included, are written as is.
var labelEscaper = strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)

func formatFloat(v float64) string {
	switch {
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	case math.IsNaN(v):
		return "NaN"
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}
