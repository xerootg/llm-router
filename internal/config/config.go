// SPDX-License-Identifier: AGPL-3.0-only

// Package config loads and validates the router's YAML configuration.
package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"go.yaml.in/yaml/v3"
)

// Duration is a time.Duration that reads Go duration strings ("10s", "2h") from YAML.
type Duration time.Duration

// UnmarshalYAML implements yaml.Unmarshaler.
func (d *Duration) UnmarshalYAML(n *yaml.Node) error {
	var s string
	if err := n.Decode(&s); err != nil {
		return err
	}
	v, err := time.ParseDuration(s)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	if v < 0 {
		return fmt.Errorf("line %d: duration %q must not be negative", n.Line, s)
	}
	*d = Duration(v)
	return nil
}

// D returns the value as a time.Duration.
func (d Duration) D() time.Duration { return time.Duration(d) }

// Config is the whole router configuration.
type Config struct {
	// Listen is the proxy address, e.g. ":8080".
	Listen string `yaml:"listen"`
	// AdminListen serves /metrics, /status, /healthz and /readyz, e.g. ":9090".
	AdminListen string `yaml:"admin_listen"`
	// AdminKeyEnv names an environment variable holding the bearer key for the
	// admin port. When set, /metrics, /status and /lease/* require it
	// (/healthz and /readyz stay open for probes). The lease API needs a key
	// configured: without one it refuses every request.
	AdminKeyEnv string `yaml:"admin_key_env"`
	// PollAPIKeyEnv names an environment variable holding the bearer key used for
	// /slots polling when a backend does not set its own api_key_env.
	PollAPIKeyEnv string `yaml:"poll_api_key_env"`
	// MaxBodyBytes caps a request body; larger bodies get 413.
	MaxBodyBytes int64 `yaml:"max_body_bytes"`
	// SlotPaths are the request paths that occupy a backend slot (generation,
	// embeddings). Other paths are passed to the most preferred healthy backend
	// without capacity accounting.
	SlotPaths []string `yaml:"slot_paths"`
	// ResponseHeaders adds X-LLM-Router-Backend and X-LLM-Router-Reason to responses.
	ResponseHeaders *bool `yaml:"response_headers"`

	Estimate    Estimate    `yaml:"estimate"`
	Queue       Queue       `yaml:"queue"`
	Affinity    Affinity    `yaml:"affinity"`
	LongPrompt  LongPrompt  `yaml:"long_prompt"`
	Placement   Placement   `yaml:"placement"`
	Maintenance Maintenance `yaml:"maintenance"`
	Timeouts    Timeouts    `yaml:"timeouts"`
	Shutdown    Shutdown    `yaml:"shutdown"`
	Clients     []Client    `yaml:"clients"`
	Backends    []Backend   `yaml:"backends"`
	// BackendsFile names an optional separate YAML file holding the
	// `backends:` list instead of this config, so static router policy can
	// live in version control while an operator owns backend membership in
	// its own file (for example a separately rolled-out ConfigMap). It is
	// mutually exclusive with the inline `backends` key, and a relative path
	// resolves against the directory of the config file. Both files are read
	// once at startup; changing membership means restarting (or rolling) the
	// router.
	BackendsFile string `yaml:"backends_file"`

	// AdminKeyHash is the hex SHA-256 of the admin key, resolved from
	// AdminKeyEnv. Empty when no key is configured; the raw key is never kept.
	AdminKeyHash string `yaml:"-"`
}

// Estimate controls the cheap token estimate made from the request body.
type Estimate struct {
	// BytesPerToken converts body text bytes to tokens (3 is conservative for
	// English and code; lower means larger estimates).
	BytesPerToken float64 `yaml:"bytes_per_token"`
	// ImageTokens is counted for each inline image (data: URL or base64 blob).
	ImageTokens int `yaml:"image_tokens"`
	// DefaultMaxTokens is assumed when the request sets no output limit.
	DefaultMaxTokens int `yaml:"default_max_tokens"`
	// RejectSlack: a request is refused as too large only if its prompt estimate
	// exceeds the largest slot of every backend times this factor, because the
	// estimate errs on the large side.
	RejectSlack float64 `yaml:"reject_slack"`
}

// Queue configures waiting when no backend has room.
type Queue struct {
	// MaxSize is how many requests may wait. 0 turns the queue off: a request
	// that finds no room gets a 503 at once. Unset means 256.
	MaxSize *int     `yaml:"max_size"`
	Timeout Duration `yaml:"timeout"`
}

// Size returns the queue capacity after defaults.
func (q Queue) Size() int {
	if q.MaxSize == nil {
		return 0
	}
	return *q.MaxSize
}

// Affinity configures prompt-cache affinity.
type Affinity struct {
	Enabled *bool `yaml:"enabled"`
	// Messages is how many chat messages after the leading system messages
	// identify a conversation (the system prompt is always included).
	Messages int `yaml:"messages"`
	// PromptBytes is how many leading bytes of a raw prompt identify a conversation.
	PromptBytes int      `yaml:"prompt_bytes"`
	TTL         Duration `yaml:"ttl"`
	MaxEntries  int      `yaml:"max_entries"`
	// AllowDowngrade lets affinity keep a conversation on a less preferred backend
	// that still has room, instead of moving it to a more preferred one (which
	// would have to read the whole prompt again).
	AllowDowngrade *bool `yaml:"allow_downgrade"`
}

// LongPrompt configures routing by estimated uncached prompt work.
type LongPrompt struct {
	// Tokens is the estimated uncached prompt size (the part of the prompt that
	// cache affinity does not cover; see affinity) at which a non-priority
	// request prefers a fast_prefill backend that has a free slot. The default
	// is 16000. The rule only fires when some backend sets fast_prefill; remove
	// those flags (or raise this) to turn it off. With placement.scorers
	// configured the rule is off: the latency scorer replaces it.
	Tokens int `yaml:"tokens"`
}

// defaultExpectedOutputTokens seeds the expected answer length before the
// router has streamed any answer back. It is a judgement, not a measurement:
// a few paragraphs of prose or a short code edit, far below the output caps
// clients usually send, so the first predictions are dominated by the prompt
// work the backends differ in rather than by a cap no answer reaches. The
// average replaces it as answers are observed.
const defaultExpectedOutputTokens = 512

// Placement configures how a non-priority request is placed once the backends
// that can hold it are known: the candidate set is filtered by capacity, each
// candidate is scored with weighted scorers, and the best score wins. An empty
// Placement keeps the plain preference-order pick (the first backend with
// room), and with it the exact routing behaviour this router has always had.
type Placement struct {
	// Scorers maps scorer name to weight. All weights must be positive; the
	// score is the weighted average over the configured scorers. Known scorers:
	//
	//   prefix_cache — how much of this request's prompt the backend's prompt
	//     cache plausibly holds already (from prompt-cache affinity, or from
	//     the engine's own report on a backend with signals: fwe).
	//   queue — the backend's live capacity picture: free slots against busy
	//     ones.
	//   latency — the predicted seconds to a finished answer of the expected
	//     length (see ExpectedOutputTokens), from the prefill and decode rates
	//     the router has observed at that backend. Each backend is predicted
	//     to prefill only the prompt its own cache does not hold, so the
	//     latency scorer already counts the cache: prefix_cache and latency
	//     must not both be weighted. The score is relative to the decision's
	//     candidates: the fastest candidate scores 1 and one predicted to take
	//     ten times longer scores 0.1. A candidate without both rates
	//     measured scores 0 (with no measured candidate, every candidate
	//     scores 0), and on an exact tie of the total score a measured
	//     candidate beats an unmeasured one whatever the configured order.
	Scorers map[string]float64 `yaml:"scorers"`
	// AffinityMargin is how much better a non-affinity candidate's score must
	// be (as a fraction of the full score range) before a request leaves the
	// backend whose cache holds its conversation prefix. The default is 0.05;
	// 0 (or omitting the field) keeps that default, so use a small positive
	// value such as 0.001 to move on almost any better score. Only read when
	// scorers are configured.
	AffinityMargin float64 `yaml:"affinity_margin"`
	// ExpectedOutputTokens seeds the router-wide average answer length the
	// latency scorer predicts with (default 512; 0 or omitting the field keeps
	// that default). The average follows the
	// answers the router streams back, in tokens: each successful
	// text/event-stream answer counts the token count its backend reports
	// in its chunks, usage.completion_tokens or timings.predicted_n. An
	// answer that reports neither teaches it nothing, and so do non-streamed
	// answers. A request's expected length is this average capped by its own
	// output limit (max_tokens, or estimate.default_max_tokens when it sets
	// none). Only the latency scorer uses it.
	ExpectedOutputTokens int `yaml:"expected_output_tokens"`
	// SignalsSaltEnv names the environment variable holding the fleet salt for
	// the fwe signal source (§Fleet salt of the scheduler-signals contract).
	// If the field is set, the variable must resolve to a non-blank value
	// after trimming (the router refuses to start otherwise), because a router
	// that salts differently from the servers would match no cache ever.
	// Leave the field unset for unsalted fleets: a fleet with no salt is
	// valid, and its chains are computed unkeyed.
	SignalsSaltEnv string `yaml:"signals_salt_env"`
	// SignalsSalt is the trimmed fleet salt, resolved from SignalsSaltEnv.
	SignalsSalt string `yaml:"-"`
}

// Timeouts for the proxy.
type Timeouts struct {
	// Connect is the TCP connect timeout to a backend.
	Connect Duration `yaml:"connect"`
	// Idle cancels an upstream request when no response bytes arrive for this long
	// (including the wait for the response headers).
	Idle Duration `yaml:"idle"`
	// ReadHeader bounds how long a client may take to send its request headers.
	ReadHeader Duration `yaml:"read_header"`
	// ClientIdle closes idle keep-alive client connections.
	ClientIdle Duration `yaml:"client_idle"`
}

// Shutdown controls SIGTERM handling.
type Shutdown struct {
	// Delay keeps serving (while /readyz fails) before the listener closes.
	Delay Duration `yaml:"delay"`
	// DrainTimeout is how long running requests may take to finish.
	DrainTimeout Duration `yaml:"drain_timeout"`
}

// Maintenance configures maintenance leases: taking a backend out of the pool
// for a while (drain, not kill) without losing track of it.
type Maintenance struct {
	// Path persists the leases as a small JSON file so they survive a router
	// restart. The directory must exist and be writable; every state change is
	// written atomically (temp file + rename). Empty keeps leases in memory
	// only. Pick a path on a volume that outlives the process (a mounted
	// volume, or a plain local file); the file holds no secrets.
	Path string `yaml:"path"`
	// MaxTTL caps the ttl of every lease: a lease may be extended, but never
	// past now + MaxTTL.
	MaxTTL Duration `yaml:"max_ttl"`
	// MinFreeSlots is the capacity check on take: the healthy backends that
	// remain must have at least this many free non-reserved slots between
	// them, or the lease is refused (unless forced). A backend at its
	// max_busy_slots fits no new conversation, so its free slots do not count.
	// Explicit 0 keeps only the "another healthy backend must remain" part of
	// the check. The default is 1.
	MinFreeSlots *int `yaml:"min_free_slots"`
}

// FreeSlots returns the capacity-check minimum after defaults.
func (m Maintenance) FreeSlots() int {
	if m.MinFreeSlots == nil {
		return 1
	}
	return *m.MinFreeSlots
}

// Client identifies a caller by its API key.
type Client struct {
	Name string `yaml:"name"`
	// Exactly one of KeyEnv, KeyFile, KeySHA256 must be set.
	KeyEnv    string `yaml:"key_env"`
	KeyFile   string `yaml:"key_file"`
	KeySHA256 string `yaml:"key_sha256"`
	// Priority requests always go to the most preferred healthy backend that can
	// hold them, regardless of its free slots (the backend keeps reserved slots
	// for them), and are never spilled while that backend is healthy.
	Priority bool `yaml:"priority"`
}

// Backend is one llama-server (or compatible) upstream. List order is preference order.
type Backend struct {
	Name string `yaml:"name"`
	URL  string `yaml:"url"`
	// ReserveSlots is how many free slots the backend keeps for priority clients
	// (llama.cpp fork: LLAMA_SLOT_RESERVE). Non-priority requests are only sent
	// while more than this many slots are free.
	ReserveSlots int `yaml:"reserve_slots"`
	// APIKeyEnv names an environment variable with the key used for /slots.
	APIKeyEnv string `yaml:"api_key_env"`
	// FastPrefill marks a backend with a much higher prompt throughput than the
	// others: requests with a large uncached prompt prefer it while it has a
	// free slot (see long_prompt). It has no effect with placement.scorers
	// configured: the latency scorer then compares measured prefill rates.
	FastPrefill bool `yaml:"fast_prefill"`
	// MaxBusySlots is the number of busy slots (a prompt being read or an
	// answer being generated) at which the router stops starting new
	// conversations on the backend: the next one goes to a backend further
	// down the list that has room, or waits. 0, the default, leaves that to
	// the free slots. A conversation already there keeps its place, and
	// priority clients are never held back.
	MaxBusySlots int `yaml:"max_busy_slots"`
	// Signals selects the scheduler-signals source this backend publishes:
	// "fwe" polls GET /fwe/v1/signals (the fwe engine's contract, schema
	// version 5) for prompt-cache prefixes, slot pins and measured rates.
	// Empty, the default, means the backend publishes no signals and the
	// router estimates them as it does without the contract. A backend that
	// cannot answer the signals request earns no cache credit from it and is
	// never sent a pin: the router falls back to its own estimates for it.
	Signals string `yaml:"signals"`
	// SeedPrefillTokS and SeedDecodeTokS seed the backend's initial prefill
	// and decode throughput estimates, in tokens per second, before the router
	// has observed streamed traffic there (0, the default, leaves a rate
	// unknown until it is observed; the latency scorer requires both rates to
	// score a backend). Read only when placement.scorers is configured; each
	// positive value counts as the initial EWMA sample (clamped to
	// [0.1, 100000] and blended with later observations). When
	// seed_prefill_tok_per_s is set, only engine-reported timings
	// (timings.prompt_n >= 1024) update prefill throughput — cache-blind
	// wall-clock TTFT on streams without timings never overwrites the seed.
	// On a backend with signals: fwe they seed only the fallback estimator
	// used while no usable signals body is stored.
	SeedPrefillTokS float64  `yaml:"seed_prefill_tok_per_s"`
	SeedDecodeTokS  float64  `yaml:"seed_decode_tok_per_s"`
	Health          Health   `yaml:"health"`
	Capacity        Capacity `yaml:"capacity"`

	// APIKey is resolved from APIKeyEnv or the global PollAPIKeyEnv.
	APIKey string `yaml:"-"`
	// ParsedURL is URL parsed.
	ParsedURL *url.URL `yaml:"-"`
}

// Health configures active health checks with hysteresis.
type Health struct {
	Path     string   `yaml:"path"`
	Interval Duration `yaml:"interval"`
	Timeout  Duration `yaml:"timeout"`
	// Fall consecutive failures mark a healthy backend down.
	Fall int `yaml:"fall"`
	// Rise consecutive successes mark a down backend up.
	Rise int `yaml:"rise"`
	// Initial is "up" (default; still needs Fall failures to go down) or "down".
	Initial string `yaml:"initial"`
}

// Capacity configures how free slots are learned.
type Capacity struct {
	// SlotsPath is polled for per-slot state (llama-server /slots).
	SlotsPath    string   `yaml:"slots_path"`
	PollInterval Duration `yaml:"poll_interval"`
	PollTimeout  Duration `yaml:"poll_timeout"`
	// StaleAfter: a /slots answer older than this is ignored and the fallback is used.
	StaleAfter Duration `yaml:"stale_after"`
	// DisablePoll uses the fallback only.
	DisablePoll bool `yaml:"disable_poll"`
	// FallbackSlots and FallbackSlotCtx describe the backend when /slots is not
	// available; the router then counts only its own in-flight requests.
	FallbackSlots   int `yaml:"fallback_slots"`
	FallbackSlotCtx int `yaml:"fallback_slot_ctx"`
	// MaxInflight caps the router's own in-flight requests to this backend (0 = no cap).
	MaxInflight int `yaml:"max_inflight"`
	// ObserveTimeout: a request the router sent counts as an extra busy slot
	// until /slots shows one more busy slot for it, or until this long has
	// passed (llama-server tokenizes before a request takes a slot, which can
	// take seconds for a large prompt).
	ObserveTimeout Duration `yaml:"observe_timeout"`
}

// backendsFileDoc is the document a BackendsFile must hold: the same backend
// entries as the inline key, under a top-level `backends:`.
type backendsFileDoc struct {
	Backends []Backend `yaml:"backends"`
}

// loadBackendsFile reads and strictly decodes a backends_file: unknown fields
// are rejected and a second YAML document after the first is an error, so a
// concatenated or half-written file fails at startup instead of silently
// routing to a subset of the fleet. An empty file decodes to no backends and
// is reported by the usual validation.
func loadBackendsFile(path string, readFile func(string) ([]byte, error)) ([]Backend, error) {
	raw, err := readFile(path)
	if err != nil {
		return nil, fmt.Errorf("backends_file %q: %w", path, err)
	}
	var doc backendsFileDoc
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(&doc); err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("parse backends_file %q: %w", path, err)
	}
	var extra yaml.Node
	switch err := dec.Decode(&extra); {
	case errors.Is(err, io.EOF):
	case err != nil:
		return nil, fmt.Errorf("parse backends_file %q: %w", path, err)
	default:
		return nil, fmt.Errorf("parse backends_file %q: more than one YAML document", path)
	}
	return doc.Backends, nil
}

// Load reads, defaults and validates a config file. Environment variables named
// in the file are resolved here. A relative backends_file resolves against the
// config file's directory; client key_file paths are used as given.
func Load(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return parse(raw, os.Getenv, os.ReadFile, filepath.Dir(path))
}

// Parse is Load without the file system and environment, for tests.
func Parse(raw []byte, getenv func(string) string, readFile func(string) ([]byte, error)) (*Config, error) {
	return parse(raw, getenv, readFile, "")
}

// parse decodes, defaults and validates the config document; baseDir resolves
// a relative backends_file (empty for Parse, which takes the path as given).
func parse(raw []byte, getenv func(string) string, readFile func(string) ([]byte, error), baseDir string) (*Config, error) {
	var c Config
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if p := c.BackendsFile; p != "" {
		trimmed := strings.TrimSpace(p)
		if trimmed == "" {
			return nil, errors.New("backends_file must not be blank")
		}
		if trimmed != p {
			return nil, errors.New("backends_file must not have leading or trailing whitespace")
		}
		if c.Backends != nil {
			return nil, errors.New("config: set either backends or backends_file, not both")
		}
		if baseDir != "" && !filepath.IsAbs(p) {
			p = filepath.Join(baseDir, p)
		}
		if readFile == nil {
			return nil, fmt.Errorf("backends_file %q: set but no file reader configured", p)
		}
		backends, err := loadBackendsFile(p, readFile)
		if err != nil {
			return nil, err
		}
		// Loaded before defaults and validation so backends from the file
		// are treated exactly like inline ones.
		c.BackendsFile = p
		c.Backends = backends
	}
	c.applyDefaults()
	if err := c.validate(); err != nil {
		return nil, err
	}
	if err := c.resolve(getenv); err != nil {
		return nil, err
	}
	if _, err := c.ClientKeys(getenv, readFile); err != nil {
		return nil, err
	}
	return &c, nil
}

func boolPtr(b bool) *bool { return &b }

func (c *Config) applyDefaults() {
	if c.Listen == "" {
		c.Listen = ":8080"
	}
	if c.AdminListen == "" {
		c.AdminListen = ":9090"
	}
	if c.MaxBodyBytes == 0 {
		c.MaxBodyBytes = 64 << 20
	}
	if len(c.SlotPaths) == 0 {
		c.SlotPaths = []string{
			"/v1/chat/completions", "/chat/completions",
			"/v1/completions", "/completions", "/completion",
			"/v1/messages", "/v1/responses", "/infill",
			"/v1/embeddings", "/embeddings", "/embedding",
			"/v1/rerank", "/rerank", "/reranking",
		}
	}
	if c.ResponseHeaders == nil {
		c.ResponseHeaders = boolPtr(true)
	}
	if c.Estimate.BytesPerToken == 0 {
		c.Estimate.BytesPerToken = 3
	}
	if c.Estimate.ImageTokens == 0 {
		c.Estimate.ImageTokens = 2048
	}
	if c.Estimate.DefaultMaxTokens == 0 {
		c.Estimate.DefaultMaxTokens = 8192
	}
	if c.Estimate.RejectSlack == 0 {
		c.Estimate.RejectSlack = 1.25
	}
	if c.Queue.MaxSize == nil {
		n := 256
		c.Queue.MaxSize = &n
	}
	if c.Queue.Timeout == 0 {
		c.Queue.Timeout = Duration(time.Hour)
	}
	if c.Affinity.Enabled == nil {
		c.Affinity.Enabled = boolPtr(true)
	}
	if c.Affinity.Messages == 0 {
		c.Affinity.Messages = 1
	}
	if c.Affinity.PromptBytes == 0 {
		c.Affinity.PromptBytes = 4096
	}
	if c.Affinity.TTL == 0 {
		c.Affinity.TTL = Duration(2 * time.Hour)
	}
	if c.Affinity.MaxEntries == 0 {
		c.Affinity.MaxEntries = 10000
	}
	if c.Affinity.AllowDowngrade == nil {
		c.Affinity.AllowDowngrade = boolPtr(true)
	}
	if c.LongPrompt.Tokens == 0 {
		c.LongPrompt.Tokens = 16000
	}
	if c.Placement.Scorers != nil && len(c.Placement.Scorers) == 0 {
		// An explicitly empty scorers map means the same as an absent section.
		c.Placement.Scorers = nil
	}
	if c.Placement.Scorers != nil && c.Placement.AffinityMargin == 0 {
		c.Placement.AffinityMargin = 0.05
	}
	if c.Placement.ExpectedOutputTokens == 0 {
		c.Placement.ExpectedOutputTokens = defaultExpectedOutputTokens
	}
	if c.Maintenance.MaxTTL == 0 {
		c.Maintenance.MaxTTL = Duration(4 * time.Hour)
	}
	if c.Maintenance.MinFreeSlots == nil {
		n := 1
		c.Maintenance.MinFreeSlots = &n
	}
	if c.Timeouts.Connect == 0 {
		c.Timeouts.Connect = Duration(5 * time.Second)
	}
	if c.Timeouts.Idle == 0 {
		c.Timeouts.Idle = Duration(2 * time.Hour)
	}
	if c.Timeouts.ReadHeader == 0 {
		c.Timeouts.ReadHeader = Duration(60 * time.Second)
	}
	if c.Timeouts.ClientIdle == 0 {
		c.Timeouts.ClientIdle = Duration(60 * time.Second)
	}
	if c.Shutdown.DrainTimeout == 0 {
		c.Shutdown.DrainTimeout = Duration(2 * time.Hour)
	}
	for i := range c.Backends {
		b := &c.Backends[i]
		h := &b.Health
		if h.Path == "" {
			h.Path = "/health"
		}
		if h.Interval == 0 {
			h.Interval = Duration(10 * time.Second)
		}
		if h.Timeout == 0 {
			h.Timeout = Duration(15 * time.Second)
		}
		if h.Fall == 0 {
			h.Fall = 3
		}
		if h.Rise == 0 {
			h.Rise = 12
		}
		if h.Initial == "" {
			h.Initial = "up"
		}
		p := &b.Capacity
		if p.SlotsPath == "" {
			p.SlotsPath = "/slots"
		}
		if p.PollInterval == 0 {
			p.PollInterval = Duration(time.Second)
		}
		if p.PollTimeout == 0 {
			p.PollTimeout = Duration(5 * time.Second)
		}
		if p.StaleAfter == 0 {
			p.StaleAfter = Duration(10 * time.Second)
		}
		if p.FallbackSlots == 0 {
			p.FallbackSlots = 1
		}
		if p.ObserveTimeout == 0 {
			p.ObserveTimeout = Duration(30 * time.Second)
		}
	}
}

func (c *Config) validate() error {
	var errs []error
	if len(c.Backends) == 0 {
		errs = append(errs, errors.New("at least one backend is required"))
	}
	seen := map[string]bool{}
	for i := range c.Backends {
		b := &c.Backends[i]
		if b.Name == "" {
			errs = append(errs, fmt.Errorf("backends[%d]: name is required", i))
		}
		if seen[b.Name] {
			errs = append(errs, fmt.Errorf("backends[%d]: duplicate name %q", i, b.Name))
		}
		seen[b.Name] = true
		u, err := url.Parse(b.URL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			errs = append(errs, fmt.Errorf("backend %q: url must be http(s)://host[:port][/prefix], got %q", b.Name, b.URL))
		} else {
			u.Path = strings.TrimRight(u.Path, "/")
			b.ParsedURL = u
		}
		if b.ReserveSlots < 0 {
			errs = append(errs, fmt.Errorf("backend %q: reserve_slots must be >= 0", b.Name))
		}
		if b.MaxBusySlots < 0 {
			errs = append(errs, fmt.Errorf("backend %q: max_busy_slots must be >= 0", b.Name))
		}
		if math.IsNaN(b.SeedPrefillTokS) || math.IsInf(b.SeedPrefillTokS, 0) || b.SeedPrefillTokS < 0 {
			errs = append(errs, fmt.Errorf("backend %q: seed_prefill_tok_per_s must be finite and >= 0", b.Name))
		}
		if math.IsNaN(b.SeedDecodeTokS) || math.IsInf(b.SeedDecodeTokS, 0) || b.SeedDecodeTokS < 0 {
			errs = append(errs, fmt.Errorf("backend %q: seed_decode_tok_per_s must be finite and >= 0", b.Name))
		}
		if b.Health.Initial != "up" && b.Health.Initial != "down" {
			errs = append(errs, fmt.Errorf("backend %q: health.initial must be up or down", b.Name))
		}
		if b.Health.Fall < 1 || b.Health.Rise < 1 {
			errs = append(errs, fmt.Errorf("backend %q: health.fall and health.rise must be >= 1", b.Name))
		}
		if b.Capacity.FallbackSlots < 1 {
			errs = append(errs, fmt.Errorf("backend %q: capacity.fallback_slots must be >= 1", b.Name))
		}
		if b.Capacity.FallbackSlotCtx < 0 || b.Capacity.MaxInflight < 0 {
			errs = append(errs, fmt.Errorf("backend %q: capacity values must be >= 0", b.Name))
		}
	}
	for i, cl := range c.Clients {
		n := 0
		for _, s := range []string{cl.KeyEnv, cl.KeyFile, cl.KeySHA256} {
			if s != "" {
				n++
			}
		}
		if n != 1 {
			errs = append(errs, fmt.Errorf("clients[%d] %q: set exactly one of key_env, key_file, key_sha256", i, cl.Name))
		}
	}
	if c.Estimate.BytesPerToken <= 0 || c.Estimate.RejectSlack < 1 {
		errs = append(errs, errors.New("estimate.bytes_per_token must be > 0 and estimate.reject_slack >= 1"))
	}
	if c.Queue.Size() < 0 {
		errs = append(errs, errors.New("queue.max_size must be >= 0"))
	}
	if c.LongPrompt.Tokens < 0 {
		errs = append(errs, errors.New("long_prompt.tokens must be >= 0"))
	}
	known := map[string]bool{"prefix_cache": true, "queue": true, "latency": true}
	for name, w := range c.Placement.Scorers {
		if !known[name] {
			errs = append(errs, fmt.Errorf("placement.scorers: unknown scorer %q (known: prefix_cache, queue, latency)", name))
		}
		if w <= 0 {
			errs = append(errs, fmt.Errorf("placement.scorers: weight for %q must be > 0", name))
		}
	}
	if c.Placement.AffinityMargin < 0 || c.Placement.AffinityMargin > 1 {
		errs = append(errs, errors.New("placement.affinity_margin must be in [0, 1]"))
	}
	if c.Placement.Scorers["prefix_cache"] > 0 && c.Placement.Scorers["latency"] > 0 {
		errs = append(errs, errors.New("placement.scorers: prefix_cache and latency must not both be weighted: "+
			"the latency scorer already counts each backend's cached prefix as prefill time saved, "+
			"so weighting prefix_cache as well counts the same cache twice; drop prefix_cache, or drop latency"))
	}
	if c.Placement.ExpectedOutputTokens < 0 {
		errs = append(errs, errors.New("placement.expected_output_tokens must be >= 0"))
	}
	wantScorers := false
	for i := range c.Backends {
		switch c.Backends[i].Signals {
		case "":
		case "fwe":
			wantScorers = true
		default:
			errs = append(errs, fmt.Errorf("backends[%d] %q: signals must be \"fwe\" or empty", i, c.Backends[i].Name))
		}
	}
	if wantScorers && len(c.Placement.Scorers) == 0 {
		errs = append(errs, errors.New(`a backend with signals: fwe needs placement.scorers: the signals feed the scorers and nothing else`))
	}
	if c.Maintenance.MaxTTL < 0 {
		errs = append(errs, errors.New("maintenance.max_ttl must not be negative"))
	}
	if c.Maintenance.MinFreeSlots != nil && *c.Maintenance.MinFreeSlots < 0 {
		errs = append(errs, errors.New("maintenance.min_free_slots must be >= 0"))
	}
	return errors.Join(errs...)
}

func (c *Config) resolve(getenv func(string) string) error {
	if c.AdminKeyEnv != "" {
		k := getenv(c.AdminKeyEnv)
		if k == "" {
			return fmt.Errorf("admin_key_env: environment variable %s is empty", c.AdminKeyEnv)
		}
		c.AdminKeyHash = HashKey(k)
	}
	global := ""
	if c.PollAPIKeyEnv != "" {
		global = getenv(c.PollAPIKeyEnv)
		if global == "" {
			// Without the key every /slots poll gets a 401 and the router silently
			// falls back to counting only its own requests.
			return fmt.Errorf("poll_api_key_env: environment variable %s is empty", c.PollAPIKeyEnv)
		}
	}
	for i := range c.Backends {
		b := &c.Backends[i]
		b.APIKey = global
		if b.APIKeyEnv != "" {
			b.APIKey = getenv(b.APIKeyEnv)
			if b.APIKey == "" {
				return fmt.Errorf("backend %q: environment variable %s is empty", b.Name, b.APIKeyEnv)
			}
		}
	}
	if c.Placement.SignalsSaltEnv != "" {
		salt := strings.TrimSpace(getenv(c.Placement.SignalsSaltEnv))
		if salt == "" {
			return fmt.Errorf("signals_salt_env: environment variable %s is empty", c.Placement.SignalsSaltEnv)
		}
		c.Placement.SignalsSalt = salt
	}
	return nil
}

// ClientKeys maps the hex SHA-256 of each client key to its client entry.
func (c *Config) ClientKeys(getenv func(string) string, readFile func(string) ([]byte, error)) (map[string]Client, error) {
	out := make(map[string]Client, len(c.Clients))
	for _, cl := range c.Clients {
		var sum string
		switch {
		case cl.KeySHA256 != "":
			sum = strings.ToLower(strings.TrimSpace(cl.KeySHA256))
			if b, err := hex.DecodeString(sum); err != nil || len(b) != sha256.Size {
				return nil, fmt.Errorf("client %q: key_sha256 is not a hex SHA-256", cl.Name)
			}
		case cl.KeyEnv != "":
			k := getenv(cl.KeyEnv)
			if k == "" {
				return nil, fmt.Errorf("client %q: environment variable %s is empty", cl.Name, cl.KeyEnv)
			}
			sum = HashKey(k)
		default:
			raw, err := readFile(cl.KeyFile)
			if err != nil {
				return nil, fmt.Errorf("client %q: %w", cl.Name, err)
			}
			k := strings.TrimSpace(string(raw))
			if k == "" {
				return nil, fmt.Errorf("client %q: key file is empty", cl.Name)
			}
			sum = HashKey(k)
		}
		if _, dup := out[sum]; dup {
			return nil, fmt.Errorf("client %q: same key as another client", cl.Name)
		}
		out[sum] = cl
	}
	return out, nil
}

// HashKey returns the hex SHA-256 of an API key.
func HashKey(k string) string {
	s := sha256.Sum256([]byte(k))
	return hex.EncodeToString(s[:])
}

// IsSlotPath reports whether a request path occupies a backend slot.
func (c *Config) IsSlotPath(p string) bool {
	for _, s := range c.SlotPaths {
		if p == s {
			return true
		}
	}
	return false
}
