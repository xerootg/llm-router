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
  request; when it is full the next one does (`spill`); when it is down the next one takes over
  (`failover`).
- **Priority clients.** API keys can be marked priority. Their requests always go to the most preferred
  healthy backend that can hold them, whatever its load, and are never spilled while it is up. Pair this
  with a server-side slot reserve so a slot is free for them (`reserve_slots`).
- **Prompt-cache affinity.** A conversation (same client, model, system prompt and first message) goes
  back to the backend that served it last if that backend has room, so its KV cache is reused.
- **Long-prompt routing.** When a request's estimated uncached prompt work (the whole prompt with no
  affinity entry, else the growth since the conversation's last request) reaches `long_prompt.tokens`,
  it prefers a backend flagged `fast_prefill` while that one has a fitting free slot — even against
  affinity, because a big prompt read at a slow backend costs more than re-reading it once at the fast
  one. Small continuations keep their cache affinity.
- **Queue instead of errors.** When nothing has room, the request waits (bounded, priority first, then
  FIFO, up to an hour by default) and is placed as soon as a slot frees.
- **Streaming proxy.** SSE answers are passed through unbuffered and flushed per read; a client that
  disconnects cancels the upstream request, which makes `llama-server` stop generating. Long timeouts
  (2 h idle by default).
- **Connect retry.** A refused connection is retried on the next backend before anything is sent to the
  client.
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
   (`long_prompt`), affinity included.
5. Otherwise a backend "fits" when it has more free slots than `reserve_slots`, one of them large enough,
   and the router's own `max_inflight` (if set) is not reached. Affinity backend first if it fits
   (with `allow_downgrade: false` only if it is not worse than the best fit), then the first fitting
   backend in order.
6. Nothing fits: wait in the queue; `503` with `Retry-After` when the queue is full or the wait times
   out.

Every response carries `X-LLM-Router-Backend` and `X-LLM-Router-Reason` (`preferred`, `spill`,
`failover`, `priority`, `affinity`, `long_prompt`, `passthrough`) unless `response_headers: false`.

## Admin port

Served on `admin_listen` (default `:9090`), separate from the proxy port; keep it internal.

| path | |
|---|---|
| `/metrics` | Prometheus metrics |
| `/status` | JSON: per-backend health, check counts, capacity mode, slots, free slots, in-flight, queue, affinity entries |
| `/healthz` | liveness |
| `/readyz` | readiness; fails while draining |

Metrics include `llm_router_backend_up`, `llm_router_backend_free_slots`, `llm_router_backend_slots`,
`llm_router_backend_inflight`, `llm_router_backend_capacity_mode`, `llm_router_queue_depth`,
`llm_router_routed_total{backend,reason}`, `llm_router_queued_total{reason}`,
`llm_router_rejected_total{reason}`, `llm_router_queue_wait_seconds_total`,
`llm_router_responses_total{backend,code}`, `llm_router_upstream_errors_total{backend,kind}`,
`llm_router_connect_retries_total`, `llm_router_health_transitions_total`,
`llm_router_ttft_seconds` (histogram by backend; time to the first response byte — the time to first
token on llama-server, queue wait included), `llm_router_queue_wait_seconds` (histogram by queue reason;
the time a queued request waited for a slot) and `llm_router_decode_tokens_per_second` (histogram by
backend; the speed of one streamed answer, from its first to its last event, for streams of at least 34
events: llama-server sends one event per token and two for framing).

Logs are JSON lines on stdout, one per request, with the client name, estimate, backend, routing reason,
queue time, time to first byte, the streamed events and tokens per second, status, bytes and duration.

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
