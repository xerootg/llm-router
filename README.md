# llm-router

A capacity-aware load balancer for [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`
backends (and other OpenAI-compatible servers). It sits in front of a few inference boxes of different
size and quality and sends each request to the best backend that can take it **now**:

- **Health first, with hysteresis.** A backend goes down after `fall` failed checks in a row and comes
  back after `rise` good ones, so one slow `/health` while the server decodes does not move traffic.
- **Real slot capacity.** It polls each backend's `/slots` about once a second for busy and free slots
  and each slot's context size, and counts the requests it sent until `/slots` shows them busy, so it never
  over-assigns. Without `/slots` it falls back to counting its own in-flight requests (like a
  `maxconn`).
- **Size fit.** It estimates the request size cheaply (body bytes / 3, a fixed cost per inline image,
  plus `max_tokens`) and only picks a backend with a free slot whose context holds it. A request larger
  than every backend gets a clear `413` (`context_length_exceeded`).
- **Preference order and spill.** Backends are listed best first. The first one with room gets the
  request; when it is full, or at its `max_busy_slots`, the next one does (`spill`); when it is down
  the next one takes over (`failover`).
- **Priority clients.** API keys can be marked priority. Their requests always go to the most preferred
  healthy backend that can hold them, whatever its load, and are never spilled while it is up. Pair this
  with a server-side slot reserve so a slot is free for them (`reserve_slots`).
- **Prompt-cache affinity.** A conversation (same client, model, system prompt and first message) goes
  back to the backend that served it last if that backend has room, so its KV cache is reused.
- **Spreading streams with `max_busy_slots` (optional, default off).** A backend decodes its streams in one
  batch, so each stream gets a share of its speed. `max_busy_slots: n` on a backend sends a new
  conversation to the next backend with room once `n` of its slots are busy (a prompt being read or an
  answer being generated), instead of adding a stream there. A conversation already on the backend
  continues there, and priority clients are never held back. Use it only when the later backends are
  at least as fast as a share of this one: two equal jobs then finish sooner apart. When every
  backend is at its cap a new conversation waits in the queue, although slots are free.
- **Long-prompt routing.** When a request's estimated uncached prompt work (the whole prompt with no
  affinity entry, else the growth since the conversation's last request) reaches `long_prompt.tokens`,
  it prefers a backend flagged `fast_prefill` while that one has a fitting free slot — even against
  affinity, because a big prompt read at a slow backend costs more than re-reading it once at the fast
  one. Small continuations keep their cache affinity. The `long_prompt` rule passes over a
  `fast_prefill` backend at its `max_busy_slots`, like one without a free slot (a long prompt whose
  conversation sits there still goes there, by affinity). With `placement.scorers` configured the
  latency scorer replaces this rule.
- **Queue instead of errors.** When nothing has room, or every backend is at its `max_busy_slots`, a
  new conversation waits (bounded, priority first, then FIFO, up to an hour by default) and is placed
  as soon as a slot frees or a stream ends. A conversation whose own backend has room goes there.
- **Maintenance leases.** Take a backend out of the pool on purpose (`llm-router lease take`): it
  drains instead of dying — no new requests, in-flight ones finish, and it returns only after the
  lease ends and a health check passes. Capacity is checked first, leases survive restarts, and
  their state is in `/status`, metrics and a small CLI. See the section below.
- **Streaming proxy.** SSE answers are passed through unbuffered and flushed per read; a client that
  disconnects cancels the upstream request, which makes `llama-server` stop generating. Long timeouts
  (2 h idle by default).
- **Connect retry.** A refused connection is retried on the next backend before anything is sent to the
  client. If that one is at its `max_busy_slots`, the request waits in the queue as `all_busy` (a `503`
  with the queue off), although its slots are free.
- **Graceful shutdown.** On SIGTERM, `/readyz` fails, the listener closes, and running streams finish
  (up to `shutdown.drain_timeout`). A second SIGTERM or SIGINT exits at once.

Traefik and similar proxies cannot do this: their plugins are middlewares, not balancers, and their
balancers know nothing about slots. Run llm-router as a normal service and point your ingress at it.

## Quick start

```sh
go build -o llm-router ./cmd/llm-router
# The example config reads two keys from the environment: the key the router
# sends to /slots, and the API key of the example priority client.
export LLM_ROUTER_POLL_KEY=... ASSISTANT_API_KEY=...
./llm-router -config examples/config.yaml -check   # validate only
./llm-router -config examples/config.yaml
```

Container image (linux/amd64 and linux/arm64): `ghcr.io/xerootg/llm-router`.

```sh
docker run --rm -p 8080:8080 -p 9090:9090 \
  -v "$PWD/config.yaml:/etc/llm-router/config.yaml:ro" \
  -e LLM_ROUTER_POLL_KEY=... -e ASSISTANT_API_KEY=... \
  ghcr.io/xerootg/llm-router:main
```

Clients talk to the router exactly as they would to a backend (`/v1/chat/completions`,
`/v1/completions`, `/completion`, `/v1/messages`, `/v1/embeddings`, `/v1/models`, ...). The
`Authorization` header is forwarded unchanged, so every backend must accept the same keys.

## Configuration

See [`examples/config.yaml`](examples/config.yaml) for every option with its default. The essentials:

```yaml
poll_api_key_env: LLM_ROUTER_POLL_KEY   # key for /slots (llama-server checks it there)
clients:
  - name: assistant
    key_env: ASSISTANT_API_KEY           # or key_file, or key_sha256
    priority: true
backends:                                 # preference order
  - name: large
    url: http://backend-a.example:8080
    reserve_slots: 1
    health: {interval: 10s, timeout: 15s, fall: 3, rise: 12}
    capacity: {fallback_slots: 5, fallback_slot_ctx: 1048576}
  - name: small
    url: http://backend-b.example:8080
    reserve_slots: 1
    health: {rise: 2}
    capacity: {fallback_slots: 5, fallback_slot_ctx: 200000}
```

Adding a machine is one more entry under `backends`.

### Backend membership in a separate file

`backends_file` names a separate YAML file that holds the `backends:` list
instead of the config itself, so static policy (scorers, clients, timeouts) can
live in version control while an operator owns backend membership in its own
file — for example a separately rolled-out ConfigMap.

```yaml
backends_file: backends.yaml   # mutually exclusive with the backends: key
```

The file must hold the same entries under a top-level `backends:` key; the
router applies the same defaults and validation to them as to inline backends.
Set either `backends` or `backends_file`, not both. A relative path resolves
against the directory of the config file. The file is decoded strictly (unknown
fields and a second YAML document are errors), so a bad rollout fails at
startup, and `-check` validates both files.

Config and `backends_file` are read at startup only. To change membership,
update the file and restart or roll the router — in Kubernetes, a pod-template
checksum annotation over both files swaps membership cleanly, while
`shutdown.delay` and `shutdown.drain_timeout` drain the active streams.

### llama-server requirements

- `/health` is public. `/slots` is enabled by default (`--no-slots` turns it off) and needs the API key
  when the server runs with `--api-key`, hence `poll_api_key_env`.
- The router reads `id`, `n_ctx` and `is_processing` from each slot. Servers whose slots differ in size
  should report each slot's own `n_ctx`.
- `reserve_slots` mirrors a server-side reserve for priority clients (for example a fork's
  `LLAMA_SLOT_RESERVE`). Upstream llama-server has no reserve; use `reserve_slots: 0` there and give
  priority clients their own backend or slot budget.

### How a request is placed

1. Paths in `slot_paths` (generation, embeddings, rerank) are sized and placed; anything else (for
   example `GET /v1/models`) goes to the most preferred healthy backend.
2. Prompt estimate > largest slot of every backend x `reject_slack`: `413`.
3. Priority key: the first healthy backend whose largest slot holds the prompt.
4. Uncached prompt estimate at/above `long_prompt.tokens`: a fitting `fast_prefill` backend wins
   (`long_prompt`), affinity included. With `placement.scorers` configured this rule is replaced by
   the latency scorer (see below), and the `fast_prefill` flags have no effect on scored placement.
5. With `placement.scorers` configured: every backend that "fits" (see 6) is scored with the
   weighted scorers and the best score wins (`scored`). The conversation's affinity backend is kept
   unless a rival scores better by more than `placement.affinity_margin` (an affinity win still
   reports `affinity`). When nothing fits, the rules below decide unchanged.
6. Otherwise a backend "fits" when it has more free slots than `reserve_slots`, one of them large enough,
   the router's own `max_inflight` (if set) is not reached, and it is not at its `max_busy_slots` (if
   set). Affinity backend first if it has room, at `max_busy_slots` or not (with `allow_downgrade:
   false` only if it is not worse than the best fit, or when nothing fits), then the first fitting
   backend in order.
7. Nothing fits and the request has no backend of its own: wait in the queue; `503` with
   `Retry-After` when the queue is full or the wait times out.

Every response carries `X-LLM-Router-Backend` and `X-LLM-Router-Reason` (`preferred`, `spill`,
`failover`, `priority`, `affinity`, `long_prompt`, `scored`, `passthrough`) unless `response_headers: false`.

### Placement scorers

Without a `placement` section the router keeps its plain preference-order pick. With
`placement.scorers` configured, a non-priority request is placed by scoring: each backend that can
hold the request now gets a 0..1 score per configured scorer, weighted by its configured weight and
averaged over the total weight. A scorer that has no signal for a backend contributes 0, but its
weight still divides, so scores stay comparable between backends the router knows different amounts
about. Known scorers:

- `prefix_cache` — how much of this request's prompt the backend's prompt cache plausibly holds
  already. llama-server publishes no cache state, so this comes from prompt-cache affinity: the
  backend that served the conversation last is credited with its last request's prompt estimate,
  everything else with 0. A backend with `signals: fwe` (below) is credited from the engine's own
  report instead.
- `queue` — the live capacity picture: free slots against busy ones.
- `latency` — the predicted seconds to a finished answer of the expected length, from the prefill
  and decode rates the router has observed at that backend (an EWMA over streamed responses served
  there, recorded when each stream ends or aborts after its first byte, and seeded optionally when
  `placement.scorers` is set from per-backend `seed_prefill_tok_per_s` and `seed_decode_tok_per_s`
  — each seed counts as the initial EWMA sample, clamped to `0.1..100000` and blended with later
  samples at `alpha = 0.25`, and setting only one seed still leaves the backend unmeasured until
  the other rate is observed: prefill from `timings.prompt_per_second` when
  `timings.prompt_n >= 1024`; on backends without `seed_prefill_tok_per_s`, streams that carry no
  `timings` fall back when `credit == 0` and the prompt estimate is at least `1024` to dividing
  the prompt estimate by post-queue time to the first streamed byte — a cache-blind fallback that
  can read high when the server reuses prefixes across restarts, expired affinity entries, or
  shared system prompts, which is why backends with `seed_prefill_tok_per_s` update prefill only
  from engine `timings`; smaller prompts, including llama-server's `prompt_n = 1` re-evaluation on
  a full cache hit, and credited streams without `timings` leave the prefill estimate unchanged;
  decode from `timings.predicted_per_second` when `timings.predicted_n >= 2`, else the span of at
  least 32 streamed token events; non-streamed responses arrive whole and do not feed either
  rate); a backend with
  `signals: fwe` reports engine-measured rates instead while its
  signals body is usable, and the router does not mix in its own samples there. Each backend is
  predicted to prefill only the
  prompt its own cache does not hold (the same cache `prefix_cache` would weigh), and to decode the
  expected answer length: a router-wide average of the answers it has streamed back, seeded from
  `placement.expected_output_tokens` (default 512) and capped by the request's own `max_tokens` (or
  `estimate.default_max_tokens`). The average is in tokens, the unit of both decode rates: each
  streamed answer adds the token count its backend reports in its stream, `usage.completion_tokens`
  (sent when the request asks for `stream_options.include_usage`) or else `timings.predicted_n`
  (llama-server's final chunk; an fwe engine's on the final chunk by default). A
  stream that reports neither teaches the average nothing, and so does an answer that does not
  stream. Event counts are not used: an engine that holds a tool call back streams it as a few
  events. The score is relative to the
  candidates of the decision: the fastest candidate scores 1 and one predicted to take ten times
  longer scores 0.1, so the ratio of two predictions keeps its weight at every scale (a small
  difference in seconds on a small request weighs as much as a large one on a large request). A
  backend without both rates measured — never measured, or a signals body that failed to arrive —
  scores 0 on latency, and on an exact tie of
  the total score a measured backend beats an unmeasured one whatever the configured order. An
  unmeasured backend can win only through the other scorers: the `queue` term is below 1, so it can
  outweigh a measured rival's latency score only when `queue` weighs more than `latency`. When no
  candidate is measured, the scorer contributes nothing and the other scorers decide.

`latency` already counts each backend's cache as prefill time saved, so `prefix_cache` and `latency`
must not both be weighted: the router refuses such a config at load time. Weighting `prefix_cache`
on top would count the same cache twice and keep a conversation on a much slower backend for a few
percent of cached prompt. When backends differ strongly in throughput, seed each backend's initial
rates (`seed_prefill_tok_per_s`, `seed_decode_tok_per_s`) or publish `signals: fwe` and weight
`latency` above `queue` (for example `latency: 2, queue: 1`, so a large uncached prompt still goes
to a fast prefill backend that has a free slot even when several of its other slots are busy); use
`queue` above `latency` (for example `queue: 2, latency: 1`) only for unseeded fleets where an
unmeasured backend must win its first requests through idle headroom. `prefix_cache` is for a fleet
that does not weight `latency`.

`placement.affinity_margin` (default 0.05) is how much better a rival must score before a request
leaves the backend whose cache holds its conversation prefix.

### fwe signals (`signals: fwe`)

A backend with `signals: fwe` polls `GET /fwe/v1/signals` (the fwe scheduler-signals contract,
schema version 5) every `capacity.poll_interval`. The engine publishes an instance id (a new value
every time its process restarts) and, per slot, an epoch (which advances each time the slot is
admitted to), the hash chain of the conversation it holds and how many of its prompt tokens are
cache-resident. The router hashes the request body the same way (BLAKE3 over the RFC 8785 canonical
JSON of the parsed messages and tools, seeded by the thinking-control and generation-prompt
settings), so a chain match is
the engine's own report that it still holds those tokens. Credit is only given when a slot's whole
published hash sequence is a prefix of the request's chain, the slot reports
`reuse: full_resident_prefix`, and the slot is idle and unspent, never more than the slot's
`cached_tokens`. A draining engine (or one that does not say whether it drains), a body without a
16-digit lower-case hex instance id, a `schema_version` other than the literal `5` (`5.0` and `5e0`
included), a body that is not valid UTF-8, escapes half of a surrogate pair, repeats a key, or
carries a known key with the wrong type (the last four are dropped like a failed poll), a request
with thinking preservation off, a non-boolean non-null `add_generation_prompt`, and a non-canonical
number in the request text (which leave the request without a chain) earn nothing; fields the
router does not know are skipped. The same body
supplies engine-measured prefill and decode rates for the `latency` scorer.

A body describes the engine as its poll saw it, and the router keeps sending requests in between.
The router closes that gap with the engine's own admission contract: a request sent with a pin
takes its slot at admission, so every pin is recorded as spent the moment it is granted, and a slot
that is spent earns nothing until a body shows the pin took effect or can no longer take effect:

- A body polled after the grant that still shows the slot idle at the pinned epoch proves nothing
  (the engine may not have admitted the request yet); the pin stays spent.
- A body that shows the slot at a different epoch, or gone, means the engine moved that slot past
  the pin: the pin cannot take effect any more, and the entry is dropped.
- A body from a different instance means the process restarted; every spent pin of that backend is
  dropped with it.
- A lease released without the engine ever admitting its request (a connection error, any `4xx`
  refusal other than a 409 `slot_instance`/`slot_epoch`/`slot_busy` conflict, a 409 `slot_ctx`
  refusal whose `error.slot.n_ctx` raises the request's slot-context floor, a 503, a body the
  proxy cannot attach the pin to) gives its pin back at once, so the slot can be chosen again
  without waiting for a poll.

On heterogeneous `--ctx-per-slot` backends, both credited matching and uncredited slot selection
read `slots[].n_ctx`: slots smaller than the backend's largest slot whose window cannot hold the
estimated prompt (`n_ctx <= prompt_tokens` for cache credit; `n_ctx < need_tokens` for uncredited
pins) are skipped, and equal-credit ties prefer a fitting slot with smaller `n_ctx` before body
order (a credited slot with `prompt_tokens < n_ctx < need_tokens` still reuses its resident cache,
relying on the engine's active outgrow migration or stopping at `slot.n_ctx` if no larger slot is
free when generation reaches the window boundary). A completion request sent without credit is
pinned to an unspent fitting idle slot chosen
to keep deep-context windows open and lose the least (smallest fitting `n_ctx` first, then nothing
resident, then the fewest cached tokens, then the oldest admission, then the lowest id), so short
requests do not occupy a deep-context slot while smaller slots fit. When every fitting idle slot
is already spent (or no idle slot fits), the request is sent unpinned with no credit. A request
the engine refuses with a 409 naming a slot conflict is re-acquired up to two conflicts: for
`slot_epoch`, `slot_busy`, and `slot_instance`, the refused pair stays spent so another unspent
idle slot is pinned; for `slot_ctx` reporting `error.slot.n_ctx`, the request's minimum slot
context floor rises above that `n_ctx` (skipping all slots up to that size on retry 1, or spilling
and queueing if no larger slot is free on that backend) while returning the un-admitted pin for
smaller requests. After two conflicts on a backend the request is sent there unpinned and
uncredited — it still takes a slot at the engine's own choice. `llm_router_fwe_slot_conflicts_total`
counts the conflicts, by backend and the engine's error code (`slot_instance`, `slot_epoch`,
`slot_busy`, `slot_ctx`; unknown codes record as `other`). A finished streamed pinned request
whose chunks report `timings.cache_n` below the prompt tokens the router credited is counted by
`llm_router_fwe_credit_overcount_total` (non-streamed answers are not parsed): any positive count
means the router counted on a slot that did not pay out.

Pins ride only on `POST /v1/chat/completions` and `POST /v1/completions`: other slot paths (such
as `POST /v1/messages`, whose turns reuse in-slot token prefixes at engine admission without
publishing an OpenAI prefix chain, or embeddings and rerank) are still placed by the engine's
rates, earn no signals cache credit, and send no `fwe_slot`, so a stream of such requests cannot
spend the backend's slots. Every `4xx` refusal other than a 409 slot conflict — a 401, a 404 for
a path the engine does not serve, a 413 — plus a 409 `slot_ctx` that raises the request's
slot-context floor, a 503, a connection error, and a body the proxy cannot attach the pin to,
give the pin back at once: each happens before the engine would run the request, so the slot the
pin named was never taken.

While the signals poll fails, the backend's stored signals body and spent pins are dropped until
the next successful poll; the same drop happens when the backend's health changes or a request to
it fails to connect, because a restarted process holds no cache and a failing one cannot be
trusted. An fwe backend without a usable schema 5 body (poll failing, not polled yet, or publishing
an older schema) is treated like a llama-server backend: the router falls back to its own affinity
estimate and observed rates for it and never sends it a pin. `signals_age_ms` in `/status` shows
how old the last successful poll is (fwe backends only).

`placement.signals_salt_env` optionally names an env var holding a fleet-wide salt shared with the
engines' signal publishing; with it set, request chains are hashed with that salt keyed, matching
engines configured with the same salt. If the field is set, the env var must resolve to a
non-blank value (the router refuses to start otherwise), because a router that salts differently
from the servers would match no cache ever; a fleet that leaves the field unset chains unsalted.
Every backend with `signals: fwe` requires `placement.scorers` to be configured — the signals
feed the scorers and nothing else.

## Admin port

Served on `admin_listen` (default `:9090`), separate from the proxy port; keep it internal.

| path | |
|---|---|
| `/metrics` | Prometheus metrics |
| `/status` | JSON: per-backend health, check counts, capacity mode, slots, free slots, busy slots and `max_busy_slots`, in-flight, maintenance lease, queue, affinity entries, `signals_age_ms` for `signals: fwe` backends, `expected_output_tokens` (the answer length, in tokens, the latency scorer expects now) |
| `/healthz` | liveness |
| `/readyz` | readiness; fails while draining |
| `POST /lease/take` | take (or extend) a maintenance lease: `{"backend","holder","reason","ttl","force","wait"}` |
| `POST /lease/release` | release it: `{"backend","holder"}` |
| `POST /lease/wait` | wait for drained: `{"backend","timeout"}` |
| `GET /lease/list` | every live lease |

With `admin_key_env` set, `/metrics`, `/status` and `/lease/*` need that bearer
key (`/healthz` and `/readyz` stay open for probes). Without one, the lease
API refuses every request — it changes routing and must not be open by
accident.

Metrics include `llm_router_backend_up`, `llm_router_backend_free_slots`, `llm_router_backend_busy_slots`,
`llm_router_backend_max_busy_slots`, `llm_router_backend_slots`,
`llm_router_backend_inflight`, `llm_router_backend_capacity_mode`, `llm_router_queue_depth`,
`llm_router_routed_total{backend,reason}`, `llm_router_queued_total{reason}`,
`llm_router_rejected_total{reason}`,
`llm_router_responses_total{backend,code}`, `llm_router_upstream_errors_total{backend,kind}`,
`llm_router_connect_retries_total`, `llm_router_health_transitions_total`,
`llm_router_fwe_slot_conflicts_total{backend,code}`,
`llm_router_fwe_credit_overcount_total{backend}`,
`llm_router_ttft_seconds` (histogram by backend; time to the first response byte — the time to first
token on llama-server, queue wait included), `llm_router_queue_wait_seconds` (histogram by queue reason;
the time a queued request waited for a slot), `llm_router_decode_tokens_per_second` (histogram by
backend; the speed of one streamed answer, from its first to its last event, for streams of at least 34
events over at least a millisecond: llama-server sends one event per token and two for framing), and the
maintenance lease gauges `llm_router_lease_active{backend,holder}`,
`llm_router_lease_expiry_timestamp{backend,holder}` and `llm_router_lease_state{backend,holder,state}`.

Logs are JSON lines on stdout, one per request, with the client name, estimate, backend, routing reason,
queue time, time to first byte, the streamed events and tokens per second, status, bytes and duration.

## Maintenance leases

Agents take an inference box out for upgrades or tests without cutting off
running requests: the router stops sending a leased backend new requests
(cache-affinity hits included — they move elsewhere), lets in-flight ones
finish, and returns the backend only after the lease ends **and** a health
check passes. The `llm-router lease` subcommand drives it:

```sh
export LLM_ROUTER_ADMIN_KEY=...
llm-router lease take -addr http://127.0.0.1:9090 -backend large \
  -holder upgrade-agent -reason "llama-server upgrade" -ttl 30m -wait 2m
# states: draining (in-flight finishing) -> drained (safe to reconfigure)
# ... do the work, restart the backend ...
llm-router lease release -addr http://127.0.0.1:9090 -backend large -holder upgrade-agent
llm-router lease list   -addr http://127.0.0.1:9090
llm-router lease wait   -addr http://127.0.0.1:9090 -backend large -timeout 2m
```

A `take` is refused with `409` and a plain reason when the backends that
remain cannot carry the traffic (no other healthy backend, or fewer free
non-reserved slots between them than `maintenance.min_free_slots`; a backend
at its `max_busy_slots` fits no new conversation, so its free slots do not
count); `force`
overrides and is logged. Every lease has a holder, a reason and a ttl (capped
by `maintenance.max_ttl`); the same holder may take again to extend it. An
expired or released backend reports `returning` until its health check
passes. Leases persist to `maintenance.path` (a small JSON file, written
atomically; pick a path on a volume that outlives the process) and survive a
router restart; an empty path keeps them in memory only. See
[`docs/leases.md`](docs/leases.md) for the agent-facing guide.

## Deployment notes

- **Run one replica.** The queue and the count of requests sent since the last `/slots` poll live in
  the process. Two replicas would each see the same free slot for up to a second.
- Give the pod a termination grace period as long as your longest stream (`drain_timeout`), and a short
  `shutdown.delay` (or a `preStop` sleep) so the ingress stops sending new requests first.
- Example Traefik `IngressRoute` service entry:

  ```yaml
  services:
    - name: llm-router
      port: 8080
  ```

## Development

```sh
go test -race ./...
go vet ./...
staticcheck ./...
```

The routing decision is a pure function (`internal/balancer/decide.go`) with table-driven tests; the
proxy is tested end to end against fake `llama-server` backends, including SSE streaming, client
disconnects, spill, priority, queueing, connect retries and drain on shutdown.

## License

[AGPL-3.0-only](LICENSE). If you run a modified version as a network service, you must offer its source
to its users (section 13).
