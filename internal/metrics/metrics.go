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
	histogram
)

type family struct {
	name, help string
	kind       kind
	labels     []string
	mu         sync.Mutex
	values     map[string]float64 // key: joined label values
	// hists holds the per-series histogram state (kind histogram only).
	hists   map[string]*histValue
	buckets []float64
	collect func(emit func(value float64, labelValues ...string))
}

// histValue counts observations per bucket (absolute, not cumulative); the
// last bucket is implicit +Inf and not stored.
type histValue struct {
	counts []uint64
	sum    float64
	count  uint64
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

// Histogram registers a histogram family with the given upper bounds, which
// must be non-empty, positive and strictly increasing. An implicit +Inf bucket
// closes the series; Write renders _bucket, _sum and _count.
func (r *Registry) Histogram(name, help string, buckets []float64, labels ...string) *Histogram {
	if len(buckets) == 0 {
		panic(fmt.Sprintf("metric %s: histogram needs at least one bucket", name))
	}
	for i, b := range buckets {
		if i > 0 && b <= buckets[i-1] || b <= 0 {
			panic(fmt.Sprintf("metric %s: bucket bounds must be positive and strictly increasing", name))
		}
	}
	f := r.add(&family{name: name, help: help, kind: histogram, labels: labels, buckets: append([]float64(nil), buckets...)})
	f.hists = map[string]*histValue{}
	return &Histogram{f: f}
}

// Histogram is a histogram family.
type Histogram struct{ f *family }

// Observe records one value.
func (h *Histogram) Observe(v float64, labelValues ...string) {
	h.check(labelValues)
	k := strings.Join(labelValues, sep)
	h.f.mu.Lock()
	hv := h.f.hists[k]
	if hv == nil {
		hv = &histValue{counts: make([]uint64, len(h.f.buckets))}
		h.f.hists[k] = hv
	}
	// The smallest bucket whose bound is >= v; values above the last finite
	// bound count only in the implicit +Inf bucket, so every le= bucket stays a
	// true cumulative "at most" count for histogram_quantile.
	if idx := sort.SearchFloat64s(h.f.buckets, v); idx < len(h.f.buckets) {
		hv.counts[idx]++
	}
	hv.sum += v
	hv.count++
	h.f.mu.Unlock()
}

func (h *Histogram) check(lv []string) {
	if len(lv) != len(h.f.labels) {
		panic(fmt.Sprintf("metric %s: got %d label values, want %d", h.f.name, len(lv), len(h.f.labels)))
	}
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
		var typ string
		switch f.kind {
		case gauge:
			typ = "gauge"
		case histogram:
			typ = "histogram"
		default:
			typ = "counter"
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
		if f.kind == histogram {
			f.mu.Lock()
			keys := make([]string, 0, len(f.hists))
			for k := range f.hists {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				hv := f.hists[k]
				var lv []string
				if len(f.labels) > 0 {
					lv = strings.Split(k, sep)
				}
				cum := uint64(0)
				for i, bucket := range f.buckets {
					cum += hv.counts[i]
					writeMetric(&b, f.name+"_bucket", f.labels, lv, float64(cum), "le", formatFloat(bucket))
				}
				writeMetric(&b, f.name+"_bucket", f.labels, lv, float64(hv.count), "le", "+Inf")
				writeMetric(&b, f.name+"_sum", f.labels, lv, hv.sum)
				writeMetric(&b, f.name+"_count", f.labels, lv, float64(hv.count))
			}
			f.mu.Unlock()
			continue
		}
		for _, s := range ss {
			writeMetric(&b, f.name, f.labels, s.lv, s.v)
		}
	}
	_, err := io.WriteString(w, b.String())
	return err
}

// writeMetric renders one line; extra pairs are appended as additional labels
// (used for the "le" bucket label).
func writeMetric(b *strings.Builder, name string, labels, lv []string, v float64, extraName ...string) {
	b.WriteString(name)
	if len(labels)+len(extraName) > 0 {
		b.WriteByte('{')
		for i := 0; i < len(labels); i++ {
			if i > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(b, "%s=\"%s\"", labels[i], labelEscaper.Replace(lv[i]))
		}
		for i := 0; i < len(extraName); i += 2 {
			if len(labels) > 0 || i > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(b, "%s=\"%s\"", extraName[i], labelEscaper.Replace(extraName[i+1]))
		}
		b.WriteByte('}')
	}
	b.WriteByte(' ')
	b.WriteString(formatFloat(v))
	b.WriteByte('\n')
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
