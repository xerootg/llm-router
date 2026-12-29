// SPDX-License-Identifier: AGPL-3.0-only

// Package balancer tracks backend health and capacity and decides where each
// request goes, queueing requests that do not fit anywhere yet.
package balancer

import (
	"context"
	"errors"
	"log/slog"
	"math"
	"net/http"
	"net/url"
	"sync"
	"time"

	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/fwesignals"
	"github.com/xerootg/llm-router/internal/metrics"
)

// Errors returned by Acquire.
var (
	ErrTooLarge     = errors.New("request is larger than the context of every backend")
	ErrUnreachable  = errors.New("no backend accepted the connection")
	ErrQueueFull    = errors.New("queue is full")
	ErrQueueTimeout = errors.New("timed out waiting for a free backend slot")
)

// Ask describes a request to Acquire.
type Ask struct {
	PromptTokens    int
	NeedTokens      int
	Priority        bool
	ConversationKey string
	// Passthrough requests take no slot: they go to the most preferred healthy backend.
	Passthrough bool
	Exclude     map[string]bool
	// Chain is the request's fwe prefix chain (one hash per chain element,
	// nil without a chain), computed once from the raw request body by the
	// caller when an fwe signal source is in the fleet. It rides along so a
	// queued request keeps the chain of the body it was admitted with.
	Chain []string
	// Pinnable says the request is on an endpoint the contract defines
	// fwe_slot for. Set by the proxy path from the request's path.
	Pinnable bool
	// Unpinned lists backends that get no fwe credit and no pin in this
	// request's decision (the router has stopped pinning them for it). Set
	// by the proxy path when a backend kept refusing the request's pin.
	Unpinned map[string]bool
	// MinSlotCtx is a strict lower bound on slot n_ctx learned from a 409
	// slot_ctx refusal (refused_n_ctx + 1); 0 before any refusal.
	MinSlotCtx int
}

// Lease is a granted backend for one request. Release it when the response ends.
type Lease struct {
	Backend string
	URL     *url.URL
	Reason  string
	// Queued is how long the request waited for this lease.
	Queued time.Duration
	// Pin is the fwe slot pin that was spent when the lease was granted,
	// Pinned says there is one, and Credit is the cached prefix the decision
	// counted on the backend. The proxy sends the pin with the request and
	// reports back, through NotAdmitted, when the engine never admitted it.
	Pin    fwesignals.Pin
	Pinned bool
	Credit int

	id          uint64
	b           *Balancer
	be          *backend
	start       time.Time
	need        int
	prompt      int
	convKey     string
	once        sync.Once
	tracked     bool
	priority    bool
	notAdmitted bool
	// seen and expectBusy track when /slots starts to show the lease
	// (backend.observe). Guarded by Balancer.mu.
	seen       bool
	expectBusy int
}

// NotAdmitted reports that the engine never admitted the request this lease
// was granted for: the backend refused it in a way that proves no admission
// took place (a connection error, or a refusal the engine sends before it
// would run the request). Release then gives the spent pin back at once, so
// the slot can be chosen again without waiting for a poll. Call it before
// Release, from the same request path.
func (l *Lease) NotAdmitted() {
	l.notAdmitted = true
}

// Release returns the slot. served reports a successful response, which
// records conversation affinity.
func (l *Lease) Release(served bool) {
	l.once.Do(func() { l.b.release(l, served) })
}

// MinPrefillTokens is the smallest prompt size from which the router learns a
// prefill throughput sample: compared against engine-reported timings.prompt_n
// when present, and against the router's prompt estimate
// (estimate.bytes_per_token) on the wall-clock fallback path. Smaller prompts
// (including llama-server's prompt_n = 1 re-evaluation on a full KV cache hit,
// and short chat continuations) run at single-token speed or are dominated by
// fixed tokenization and round-trip overhead rather than batched prefill
// throughput.
const MinPrefillTokens = 1024

// RecordTiming reports what a streamed response's wall clock showed when the
// stream carried no engine timings of its own: ttft is the time to the first
// response byte (queue wait included) and decodePerStream the streamed decode
// rate in tokens per second (0 when it was not measured). A wall-clock prefill
// sample is learned only on backends without seed_prefill_tok_per_s configured
// (a cache-blind TTFT ratio cannot distinguish cold prefill from server-side KV
// or RAM-cache reuse after a router restart, affinity expiry, or shared system
// prefix, so seeded backends update prefill throughput only from engine-reported
// timings), and only when l.Credit == 0, l.prompt >= MinPrefillTokens, and
// ttft > l.Queued. Passthrough requests take no slot and teach nothing; they
// are ignored.
func (l *Lease) RecordTiming(ttft time.Duration, decodePerStream float64) {
	if !l.tracked {
		return
	}
	var s Sample
	seededPrefill := l.be != nil && l.be.cfg.SeedPrefillTokS > 0
	if !seededPrefill && l.Credit == 0 && l.prompt >= MinPrefillTokens && ttft > l.Queued {
		s.PrefillTokS = float64(l.prompt) / (ttft - l.Queued).Seconds()
	}
	s.DecodeTokS = decodePerStream
	l.b.RecordSample(l.Backend, s)
}

// RecordRates folds backend-reported prefill and decode rates (for example
// timings.prompt_per_second and timings.predicted_per_second on the final SSE
// chunk) directly into the placement signal source's history. A zero or
// negative argument leaves that rate untouched. Passthrough requests are
// ignored.
func (l *Lease) RecordRates(prefillTokS, decodeTokS float64) {
	if !l.tracked {
		return
	}
	l.b.RecordSample(l.Backend, Sample{
		PrefillTokS: max(prefillTokS, 0),
		DecodeTokS:  max(decodeTokS, 0),
	})
}

// RecordAnswer reports the length in tokens of a successful streamed answer,
// as the backend counted it, so the latency scorer expects answers as long
// as the ones the router actually streams. Passthrough requests are ignored.
func (l *Lease) RecordAnswer(tokens int) {
	if !l.tracked || tokens < 0 {
		return
	}
	l.b.recordAnswer(tokens)
}

// answerAlpha is the weight of each new answer in the answer-length average.
// Answer lengths vary far more from one request to the next than rates do,
// so it moves slower than the rate averages.
const answerAlpha = 0.1

func (b *Balancer) recordAnswer(tokens int) {
	b.mu.Lock()
	b.answerTokens = b.answerTokens*(1-answerAlpha) + float64(tokens)*answerAlpha
	b.mu.Unlock()
}

type grant struct {
	lease *Lease
	dec   Decision
}

type waiter struct {
	seq  uint64
	ask  Ask
	enq  time.Time
	done chan grant
}

// Balancer owns all backend state.
type Balancer struct {
	cfg    *config.Config
	log    *slog.Logger
	client *http.Client
	now    func() time.Time
	policy Policy

	mu       sync.Mutex
	backends []*backend
	waiters  []*waiter
	seq      uint64
	aff      *affinityCache
	// signals is the placement signal source, nil without placement.scorers
	// (the preference-order pick needs no signals).
	signals Sampler
	// fwe is the signals source when any backend publishes the fwe
	// scheduler-signals contract; its poll loops run from Run. nil otherwise.
	fwe *fweSignals
	// answerTokens is the router-wide average length of the answers it has
	// streamed back, in tokens, seeded from
	// placement.expected_output_tokens. One average for the whole fleet:
	// answer length belongs to the workload, and an average per backend would
	// make the backend that happened to get the long answers look slower.
	answerTokens float64

	// Maintenance lease state (see lease.go). maintWake is replaced (closed
	// and remade) whenever any lease changes, so waiters can select on it.
	maintPath    string
	maintMaxTTL  time.Duration
	maintMinFree int
	maintWake    chan struct{}

	mRouted        *metrics.Vec
	mRejected      *metrics.Vec
	mWaitSeconds   *metrics.Histogram
	mQueued        *metrics.Vec
	mTransitions   *metrics.Vec
	mPollErrors    *metrics.Vec
	mSignalsErrors *metrics.Vec
	mCheckErrors   *metrics.Vec
}

// New builds a balancer. Call Run to start health checks and polling.
func New(cfg *config.Config, log *slog.Logger, reg *metrics.Registry) *Balancer {
	b := &Balancer{
		cfg: cfg,
		log: log,
		client: &http.Client{Transport: &http.Transport{
			Proxy:               nil,
			MaxIdleConnsPerHost: 4,
			IdleConnTimeout:     90 * time.Second,
		}},
		now: time.Now,
		policy: Policy{
			RejectSlack:      cfg.Estimate.RejectSlack,
			AllowDowngrade:   *cfg.Affinity.AllowDowngrade,
			LongPromptTokens: cfg.LongPrompt.Tokens,
		},
		aff:          newAffinityCache(cfg.Affinity.TTL.D(), cfg.Affinity.MaxEntries),
		maintPath:    cfg.Maintenance.Path,
		maintMaxTTL:  cfg.Maintenance.MaxTTL.D(),
		maintMinFree: cfg.Maintenance.FreeSlots(),
		maintWake:    make(chan struct{}),
		answerTokens: float64(cfg.Placement.ExpectedOutputTokens),
	}
	if !*cfg.Affinity.Enabled {
		b.aff = newAffinityCache(0, 0)
	}
	if w := cfg.Placement.Scorers; len(w) > 0 {
		b.policy.Scorers = &ScorerWeights{
			PrefixCache: w["prefix_cache"],
			Queue:       w["queue"],
			Latency:     w["latency"],
		}
		b.policy.AffinityMargin = cfg.Placement.AffinityMargin
		var fwe []string
		for _, bc := range cfg.Backends {
			if bc.Signals == "fwe" {
				fwe = append(fwe, bc.Name)
			}
		}
		if len(fwe) > 0 {
			b.fwe = newFweSignals(fwe)
			b.signals = b.fwe
		} else {
			b.signals = newLlamaSignals()
		}
		for _, bc := range cfg.Backends {
			if bc.SeedPrefillTokS > 0 || bc.SeedDecodeTokS > 0 {
				b.signals.Record(bc.Name, Sample{
					PrefillTokS: bc.SeedPrefillTokS,
					DecodeTokS:  bc.SeedDecodeTokS,
				})
			}
		}
	}
	for i, bc := range cfg.Backends {
		b.backends = append(b.backends, newBackend(bc, i))
	}
	b.loadMaint()
	b.registerMetrics(reg)
	return b
}

func (b *Balancer) registerMetrics(reg *metrics.Registry) {
	b.mRouted = reg.Counter("llm_router_routed_total", "Requests sent to a backend, by routing reason.", "backend", "reason")
	b.mRejected = reg.Counter("llm_router_rejected_total", "Requests refused by the router, by reason.", "reason")
	b.mQueued = reg.Counter("llm_router_queued_total", "Requests that had to wait in the queue, by queue reason.", "reason")
	b.mWaitSeconds = reg.Histogram("llm_router_queue_wait_seconds",
		"Time a request waited in the queue for a slot, by queue reason. Requests that never queued are not counted.",
		// From a short wait for a finishing stream to a long one behind a deep-context prompt.
		[]float64{0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600}, "reason")
	b.mTransitions = reg.Counter("llm_router_health_transitions_total", "Backend health state changes.", "backend", "state")
	b.mPollErrors = reg.Counter("llm_router_slots_poll_errors_total", "Failed /slots polls.", "backend")
	b.mSignalsErrors = reg.Counter("llm_router_signals_poll_errors_total", "Failed scheduler-signals polls.", "backend")
	b.mCheckErrors = reg.Counter("llm_router_health_check_failures_total", "Failed health checks.", "backend")

	each := func(fn func(be *backend, now time.Time, emit func(float64, ...string))) func(func(float64, ...string)) {
		return func(emit func(float64, ...string)) {
			b.mu.Lock()
			defer b.mu.Unlock()
			now := b.now()
			for _, be := range b.backends {
				fn(be, now, emit)
			}
		}
	}
	reg.GaugeFunc("llm_router_backend_up", "1 if the backend is healthy (after hysteresis).", []string{"backend"},
		each(func(be *backend, _ time.Time, emit func(float64, ...string)) {
			emit(boolFloat(be.hyst.Healthy), be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_free_slots", "Slots the router may use now (before the priority reserve).", []string{"backend"},
		each(func(be *backend, now time.Time, emit func(float64, ...string)) {
			emit(float64(len(be.view(now).Free)), be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_busy_slots", "Slots in use on the backend as far as the router can see (the slots snapshot plus requests it cannot show yet).", []string{"backend"},
		each(func(be *backend, now time.Time, emit func(float64, ...string)) {
			emit(float64(be.view(now).BusySlots), be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_max_busy_slots", "The backend's max_busy_slots setting: 0 leaves the free slots alone.", []string{"backend"},
		each(func(be *backend, _ time.Time, emit func(float64, ...string)) {
			emit(float64(be.cfg.MaxBusySlots), be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_slots", "Total slots reported by the backend (fallback_slots when /slots is not used).", []string{"backend"},
		each(func(be *backend, now time.Time, emit func(float64, ...string)) {
			n := be.cfg.Capacity.FallbackSlots
			if be.slotsFresh(now) {
				n = len(be.snap.slots)
			}
			emit(float64(n), be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_inflight", "Requests this router has in flight to the backend.", []string{"backend"},
		each(func(be *backend, _ time.Time, emit func(float64, ...string)) {
			emit(float64(len(be.leases)), be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_ctx_in_use", "Deepest prompt any polled slot currently holds, in tokens (generated tokens are not visible on /slots).", []string{"backend"},
		each(func(be *backend, now time.Time, emit func(float64, ...string)) {
			var n float64
			if be.slotsFresh(now) {
				n = float64(be.snap.ctxInUse())
			}
			emit(n, be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_ctx_capacity", "Largest context window any polled slot offers, in tokens.", []string{"backend"},
		each(func(be *backend, now time.Time, emit func(float64, ...string)) {
			var n float64
			if be.slotsFresh(now) {
				n = float64(be.snap.ctxCapacity())
			}
			emit(n, be.cfg.Name)
		}))
	reg.GaugeFunc("llm_router_backend_capacity_mode", "1 for the capacity source in use: slots (polled) or fallback (in-flight count).", []string{"backend", "mode"},
		each(func(be *backend, now time.Time, emit func(float64, ...string)) {
			m := be.mode(now)
			emit(boolFloat(m == "slots"), be.cfg.Name, "slots")
			emit(boolFloat(m == "fallback"), be.cfg.Name, "fallback")
		}))
	reg.GaugeFunc("llm_router_queue_depth", "Requests waiting for a slot.", []string{"class"},
		func(emit func(float64, ...string)) {
			b.mu.Lock()
			defer b.mu.Unlock()
			p := 0
			for _, w := range b.waiters {
				if w.ask.Priority {
					p++
				}
			}
			emit(float64(p), "priority")
			emit(float64(len(b.waiters)-p), "normal")
		})
	reg.GaugeFunc("llm_router_affinity_entries", "Conversations remembered for prompt-cache affinity.", nil,
		func(emit func(float64, ...string)) {
			b.mu.Lock()
			defer b.mu.Unlock()
			emit(float64(b.aff.len()))
		})
	reg.GaugeFunc("llm_router_lease_active", "1 while a maintenance lease keeps a backend out of the pool (draining, drained or returning).", []string{"backend", "holder"},
		each(func(be *backend, _ time.Time, emit func(float64, ...string)) {
			if be.maint != nil {
				emit(1, be.cfg.Name, be.maint.holder)
			}
		}))
	reg.GaugeFunc("llm_router_lease_expiry_timestamp", "Unix seconds when the backend's maintenance lease expires.", []string{"backend", "holder"},
		each(func(be *backend, _ time.Time, emit func(float64, ...string)) {
			if be.maint != nil {
				emit(float64(be.maint.expires.Unix()), be.cfg.Name, be.maint.holder)
			}
		}))
	reg.GaugeFunc("llm_router_lease_state", "1 for the backend's current maintenance lease state (label state): draining, drained or returning.", []string{"backend", "holder", "state"},
		each(func(be *backend, _ time.Time, emit func(float64, ...string)) {
			if be.maint != nil {
				emit(1, be.cfg.Name, be.maint.holder, be.maint.state.String())
			}
		}))
}

func boolFloat(v bool) float64 {
	if v {
		return 1
	}
	return 0
}

// Run starts health checks and /slots polling until ctx ends.
func (b *Balancer) Run(ctx context.Context) {
	var wg sync.WaitGroup
	for _, be := range b.backends {
		wg.Add(2)
		go func() { defer wg.Done(); b.healthLoop(ctx, be) }()
		go func() { defer wg.Done(); b.pollLoop(ctx, be) }()
		if be.cfg.Signals == "fwe" {
			wg.Add(1)
			go func() { defer wg.Done(); b.signalsLoop(ctx, be) }()
		}
	}
	// Staleness changes the capacity picture without an event; re-run the queue now and then.
	wg.Add(1)
	go func() {
		defer wg.Done()
		t := time.NewTicker(time.Second)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				b.mu.Lock()
				b.maintSweepLocked(b.now())
				b.dispatchLocked()
				b.mu.Unlock()
			}
		}
	}()
	wg.Wait()
}

func (b *Balancer) healthLoop(ctx context.Context, be *backend) {
	for {
		checkStarted := b.now()
		err := be.checkHealth(ctx, b.client)
		if ctx.Err() != nil {
			return
		}
		b.mu.Lock()
		be.lastCheck = b.now()
		if err != nil {
			be.lastCheckErr = err.Error()
			b.mCheckErrors.Inc(be.cfg.Name)
		} else {
			be.lastCheckErr = ""
		}
		if be.hyst.Observe(err == nil) {
			state := "down"
			if be.hyst.Healthy {
				state = "up"
			}
			b.onHealthTransitionLocked(be, state)
		}
		b.maintHealthLocked(be, checkStarted, err == nil)
		b.mu.Unlock()
		select {
		case <-ctx.Done():
			return
		case <-time.After(be.cfg.Health.Interval.D()):
		case <-be.healthPoke:
		}
	}
}

// onHealthTransitionLocked handles a backend health flip: count and log it,
// and forget everything the router believes the backend still holds — across
// a transition its cached prefixes may have been evicted or lost with a
// restart, so no stored signals body may earn credit until the next poll.
func (b *Balancer) onHealthTransitionLocked(be *backend, state string) {
	b.mTransitions.Inc(be.cfg.Name, state)
	b.log.Warn("backend health changed", "backend", be.cfg.Name, "state", state, "error", be.lastCheckErr)
	if b.fwe != nil {
		b.fwe.drop(be.cfg.Name)
	}
	be.signalsAt = time.Time{}
	b.dispatchLocked()
}

func (b *Balancer) pollLoop(ctx context.Context, be *backend) {
	if be.cfg.Capacity.DisablePoll {
		return
	}
	const minGap = 100 * time.Millisecond
	interval := be.cfg.Capacity.PollInterval.D()
	failures := 0
	for {
		sent := b.now()
		slots, err := be.pollSlots(ctx, b.client)
		if ctx.Err() != nil {
			return
		}
		b.mu.Lock()
		if err != nil {
			if be.pollErr == "" {
				b.log.Warn("slots poll failing, using in-flight fallback when stale", "backend", be.cfg.Name, "error", err)
			}
			be.pollErr = err.Error()
			b.mPollErrors.Inc(be.cfg.Name)
			failures++
		} else {
			if be.pollErr != "" {
				b.log.Info("slots poll recovered", "backend", be.cfg.Name)
			}
			be.pollErr = ""
			failures = 0
			be.observe(&snapshot{sentAt: sent, gotAt: b.now(), slots: slots})
			b.dispatchLocked()
		}
		b.mu.Unlock()

		wait := interval
		if failures > 0 {
			// Back off while /slots is unavailable (e.g. disabled on the backend).
			wait = min(interval<<min(failures, 5), 30*time.Second)
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		case <-be.poke:
			if failures == 0 {
				select {
				case <-ctx.Done():
					return
				case <-time.After(minGap):
				}
			} else {
				select {
				case <-ctx.Done():
					return
				case <-time.After(wait):
				}
			}
		}
	}
}

// signalsLoop polls one fwe backend's scheduler-signals endpoint. It runs
// beside the /slots poll with the same interval (the contract's cache state is
// its own freshness domain and does not depend on /slots being enabled): a
// poll that fails drops the backend's body, so the backend earns no cache
// credit while it does not answer, and a success wakes the queue in case a
// waiting request now fits on the credit the body reports.
func (b *Balancer) signalsLoop(ctx context.Context, be *backend) {
	interval := be.cfg.Capacity.PollInterval.D()
	failures := 0
	for {
		body, err := be.pollSignals(ctx, b.client)
		if ctx.Err() != nil {
			return
		}
		var parsed *fwesignals.Signals
		if err == nil {
			// The body is parsed once here, outside the balancer lock; a body
			// that does not parse is a failed poll.
			parsed, err = fwesignals.Parse(body)
		}
		b.mu.Lock()
		if err != nil {
			failures++
			b.fwe.drop(be.cfg.Name)
			be.signalsAt = time.Time{}
			b.mSignalsErrors.Inc(be.cfg.Name)
			if failures == 1 {
				b.log.Warn("signals poll failing, backend earns no fwe cache credit while it lasts",
					"backend", be.cfg.Name, "error", err)
			}
		} else {
			if failures > 0 {
				b.log.Info("signals poll recovered", "backend", be.cfg.Name)
			}
			failures = 0
			b.fwe.store(be.cfg.Name, parsed)
			be.signalsAt = b.now()
			b.dispatchLocked()
		}
		b.mu.Unlock()

		wait := interval
		if failures > 0 {
			wait = min(interval<<min(failures, 5), 30*time.Second)
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		case <-be.signalsPoke:
		}
	}
}

func (b *Balancer) views(now time.Time) []View {
	vs := make([]View, len(b.backends))
	for i, be := range b.backends {
		vs[i] = be.view(now)
	}
	return vs
}

// request builds the decision's view of the ask. The uncached prompt estimate
// is the whole prompt without an affinity entry, else its growth since the
// conversation's last request (the part the affinity backend's cache does not
// already cover).
func (b *Balancer) request(a Ask, now time.Time) Request {
	be, last := b.aff.lookup(a.ConversationKey, now)
	r := Request{
		PromptTokens: a.PromptTokens,
		NeedTokens:   a.NeedTokens,
		MinSlotCtx:   a.MinSlotCtx,
		Priority:     a.Priority,
		Affinity:     be,
		Exclude:      a.Exclude,
		Chain:        a.Chain,
		Pinnable:     a.Pinnable,
		Unpinned:     a.Unpinned,
		// The latency scorer caps this by the request's own output limit.
		ExpectedOutputTokens: int(math.Round(b.answerTokens)),
	}
	if last > 0 {
		r.UncachedTokens = max(a.PromptTokens-last, 0)
		r.CachedTokens = last
	} else {
		r.UncachedTokens = a.PromptTokens
	}
	return r
}

func (b *Balancer) passthroughLocked(a Ask) Decision {
	for i, be := range b.backends {
		if be.routable() && !a.Exclude[be.cfg.Name] {
			return Decision{Action: Route, Index: i, Backend: be.cfg.Name, Reason: ReasonPassthrough}
		}
	}
	for _, be := range b.backends {
		if be.routable() {
			return Decision{Action: Reject, Index: -1, Reason: ReasonUnreachable}
		}
	}
	return Decision{Action: Queue, Index: -1, Reason: ReasonNoHealthy}
}

func (b *Balancer) decideLocked(a Ask, now time.Time) Decision {
	if a.Passthrough {
		return b.passthroughLocked(a)
	}
	views := b.views(now)
	r := b.request(a, now)
	var sig map[string]BackendSignals
	if b.policy.Scorers != nil {
		sig = b.signals.Signals(views, r)
	}
	return Decide(views, r, b.policy, sig)
}

// RecordSample folds one finished request's measured rates into the signal
// source's per-backend history.
func (b *Balancer) RecordSample(backend string, s Sample) {
	if b.signals != nil {
		b.signals.Record(backend, s)
	}
}

func (b *Balancer) grantLocked(d Decision, a Ask, now time.Time) *Lease {
	be := b.backends[d.Index]
	b.seq++
	l := &Lease{
		Backend:  be.cfg.Name,
		URL:      be.cfg.ParsedURL,
		Reason:   d.Reason,
		id:       b.seq,
		b:        b,
		be:       be,
		start:    now,
		need:     max(a.NeedTokens, a.PromptTokens, a.MinSlotCtx),
		prompt:   max(a.PromptTokens, a.MinSlotCtx-1),
		convKey:  a.ConversationKey,
		tracked:  !a.Passthrough,
		priority: a.Priority,
		Pin:      d.Pin,
		Pinned:   d.Pinned,
		Credit:   d.Credit,
	}
	if l.tracked {
		l.expectBusy = be.expectedBusy(now)
		be.leases[l.id] = l
	} else {
		be.passthrough++
	}
	// A pinned grant spends its pin at once: from here until a signals body
	// proves otherwise, the pinned slot may be taken by this request and
	// earns nothing more.
	if b.fwe != nil && d.Pinned {
		b.fwe.spend(be.cfg.Name, d.Pin)
	}
	b.mRouted.Inc(be.cfg.Name, d.Reason)
	return l
}

// Acquire returns a lease on a backend for the request, waiting in the queue
// if no backend has room. It returns ErrTooLarge, ErrUnreachable,
// ErrQueueFull, ErrQueueTimeout or the context's error.
func (b *Balancer) Acquire(ctx context.Context, a Ask) (*Lease, Decision, error) {
	b.mu.Lock()
	now := b.now()
	b.dispatchLocked()
	d := b.decideLocked(a, now)
	switch d.Action {
	case Route:
		l := b.grantLocked(d, a, now)
		b.mu.Unlock()
		return l, d, nil
	case Reject:
		b.mu.Unlock()
		b.mRejected.Inc(d.Reason)
		if d.Reason == ReasonTooLarge {
			return nil, d, ErrTooLarge
		}
		return nil, d, ErrUnreachable
	}
	if len(b.waiters) >= b.cfg.Queue.Size() {
		b.mu.Unlock()
		b.mRejected.Inc("queue_full")
		return nil, d, ErrQueueFull
	}
	b.seq++
	w := &waiter{seq: b.seq, ask: a, enq: now, done: make(chan grant, 1)}
	b.insertLocked(w)
	b.mu.Unlock()
	b.mQueued.Inc(d.Reason)

	timer := time.NewTimer(b.cfg.Queue.Timeout.D())
	defer timer.Stop()
	var err error
	select {
	case g := <-w.done:
		g.lease.Queued = b.now().Sub(w.enq)
		b.mWaitSeconds.Observe(g.lease.Queued.Seconds(), d.Reason)
		return g.lease, g.dec, nil
	case <-ctx.Done():
		err = ctx.Err()
	case <-timer.C:
		err = ErrQueueTimeout
	}
	b.mu.Lock()
	removed := b.removeLocked(w)
	b.mu.Unlock()
	waited := b.now().Sub(w.enq)
	b.mWaitSeconds.Observe(waited.Seconds(), d.Reason)
	if !removed {
		// Granted while we gave up: hand the slot back.
		g := <-w.done
		g.lease.Release(false)
	}
	if err == ErrQueueTimeout {
		b.mRejected.Inc("queue_timeout")
	}
	return nil, d, err
}

// insertLocked keeps priority waiters ahead of the rest, FIFO within each class.
func (b *Balancer) insertLocked(w *waiter) {
	pos := len(b.waiters)
	if w.ask.Priority {
		pos = 0
		for pos < len(b.waiters) && b.waiters[pos].ask.Priority {
			pos++
		}
	}
	b.waiters = append(b.waiters, nil)
	copy(b.waiters[pos+1:], b.waiters[pos:])
	b.waiters[pos] = w
}

func (b *Balancer) removeLocked(w *waiter) bool {
	for i, x := range b.waiters {
		if x == w {
			b.waiters = append(b.waiters[:i], b.waiters[i+1:]...)
			return true
		}
	}
	return false
}

// dispatchLocked grants waiting requests in queue order. A request that does
// not fit yet does not block smaller ones behind it.
func (b *Balancer) dispatchLocked() {
	if len(b.waiters) == 0 {
		return
	}
	now := b.now()
	kept := b.waiters[:0]
	for _, w := range b.waiters {
		d := b.decideLocked(w.ask, now)
		if d.Action == Route {
			w.done <- grant{lease: b.grantLocked(d, w.ask, now), dec: d}
			continue
		}
		kept = append(kept, w)
	}
	for i := len(kept); i < len(b.waiters); i++ {
		b.waiters[i] = nil
	}
	b.waiters = kept
}

func (b *Balancer) release(l *Lease, served bool) {
	b.mu.Lock()
	if l.tracked {
		l.be.forget(l)
	} else {
		l.be.passthrough--
	}
	b.maintDrainedLocked(l.be)
	// A lease the engine never admitted gives its pin back: the slot it named
	// can be chosen again at once, without waiting for a body to prove the
	// request never took effect.
	if b.fwe != nil && l.Pinned && l.notAdmitted {
		b.fwe.unspend(l.Backend, l.Pin)
	}
	if served && l.convKey != "" {
		b.aff.put(l.convKey, l.Backend, l.prompt, b.now())
	}
	b.dispatchLocked()
	b.mu.Unlock()
	if l.tracked {
		select {
		case l.be.poke <- struct{}{}:
		default:
		}
	}
	// The release may have freed a pinned slot: wake the signals poll so the
	// next decision can pin it again without waiting out the interval.
	if l.be.cfg.Signals == "fwe" {
		select {
		case l.be.signalsPoke <- struct{}{}:
		default:
		}
	}
}

// ConnectFailed tells the balancer a backend refused a connection, so its next
// health check runs at once instead of at the next interval.
func (b *Balancer) ConnectFailed(name string) {
	b.mu.Lock()
	for _, be := range b.backends {
		if be.cfg.Name == name {
			// The backend just refused a connection: its cached state is not
			// reachable and may be gone. The stored body describes a backend
			// that is no longer answering, so nothing earns credit from it.
			if b.fwe != nil {
				b.fwe.drop(name)
			}
			be.signalsAt = time.Time{}
			select {
			case be.healthPoke <- struct{}{}:
			default:
			}
		}
	}
	b.mu.Unlock()
}

// BackendStatus is one backend in the /status page.
type BackendStatus struct {
	Name           string     `json:"name"`
	Healthy        bool       `json:"healthy"`
	OKRun          int        `json:"consecutive_ok"`
	FailRun        int        `json:"consecutive_fail"`
	LastCheck      time.Time  `json:"last_check"`
	LastCheckError string     `json:"last_check_error,omitempty"`
	CapacityMode   string     `json:"capacity_mode"`
	PollError      string     `json:"poll_error,omitempty"`
	SlotsAgeMS     int64      `json:"slots_age_ms,omitempty"`
	Slots          []slotInfo `json:"slots,omitempty"`
	FreeForRouter  []int      `json:"free_slot_ctx"`
	BusySlots      int        `json:"busy_slots"`
	MaxBusySlots   int        `json:"max_busy_slots"`
	Reserve        int        `json:"reserve_slots"`
	RouterInflight int        `json:"router_inflight"`
	// Lease is the backend's maintenance lease, nil (absent) when it has none.
	Lease *LeaseInfo `json:"lease,omitempty"`
	// SignalsAgeMS is how long ago the backend's scheduler-signals body was
	// last stored (null while none is held: not polled yet, or the poll is
	// failing and the stale body was dropped). A pointer rather than a plain
	// integer so a body younger than a millisecond still reads as 0 instead
	// of disappearing.
	SignalsAgeMS *int64 `json:"signals_age_ms"`
}

// Status is the /status page.
type Status struct {
	Backends        []BackendStatus `json:"backends"`
	QueuePriority   int             `json:"queue_priority"`
	QueueNormal     int             `json:"queue_normal"`
	AffinityEntries int             `json:"affinity_entries"`
	// ExpectedOutputTokens is the answer length the latency scorer currently
	// expects, in tokens, before a request's own cap applies.
	ExpectedOutputTokens int `json:"expected_output_tokens"`
}

// Status returns a snapshot of the router state.
func (b *Balancer) Status() Status {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.now()
	var s Status
	for _, be := range b.backends {
		v := be.view(now)
		bs := BackendStatus{
			Name:           be.cfg.Name,
			Healthy:        be.hyst.Healthy,
			OKRun:          be.hyst.OKRun,
			FailRun:        be.hyst.FailRun,
			LastCheck:      be.lastCheck,
			LastCheckError: be.lastCheckErr,
			CapacityMode:   be.mode(now),
			PollError:      be.pollErr,
			FreeForRouter:  v.Free,
			BusySlots:      v.BusySlots,
			MaxBusySlots:   be.cfg.MaxBusySlots,
			Reserve:        be.cfg.ReserveSlots,
			RouterInflight: len(be.leases),
		}
		if be.snap != nil {
			bs.SlotsAgeMS = now.Sub(be.snap.gotAt).Milliseconds()
			bs.Slots = append([]slotInfo(nil), be.snap.slots...)
		}
		if bs.FreeForRouter == nil {
			bs.FreeForRouter = []int{}
		}
		if be.maint != nil {
			li := be.leaseInfo()
			bs.Lease = &li
		}
		if !be.signalsAt.IsZero() {
			age := now.Sub(be.signalsAt).Milliseconds()
			bs.SignalsAgeMS = &age
		}
		s.Backends = append(s.Backends, bs)
	}
	for _, w := range b.waiters {
		if w.ask.Priority {
			s.QueuePriority++
		} else {
			s.QueueNormal++
		}
	}
	s.AffinityEntries = b.aff.len()
	s.ExpectedOutputTokens = int(math.Round(b.answerTokens))
	return s
}
