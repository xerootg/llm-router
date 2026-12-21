# Maintenance leases: taking a backend out for a while (agent guide)

You are about to upgrade, benchmark or otherwise disturb an inference backend
that `llm-router` serves traffic from. Do **not** scale it to zero and do not
build your own lock files: ask the router for a **maintenance lease**. The
router then sends the backend no new requests (cache-affinity hits move to
other backends), lets the requests already running finish, and brings the
backend back only after the work is done and a health check passes.

## The states

| state | meaning | what you may do |
|---|---|---|
| `draining` | requests are still running on the backend | wait |
| `drained` | nothing in flight | reconfigure, restart or scale the backend now |
| `returning` | the lease ended; the router waits for a passing health check | nothing; the backend rejoins the pool by itself |
| *(none)* | the backend serves normally | — |

## Commands

The router's admin port serves the API; `llm-router lease` is a small client
for it. The admin bearer key comes from the environment (default
`LLM_ROUTER_ADMIN_KEY`); `-key-env` names another variable.

```sh
export LLM_ROUTER_ADMIN_KEY=...          # the admin key from the router's config
R=http://127.0.0.1:9090                  # the router's admin_listen address

# 1. Take the lease. holder and reason are required and show up in logs.
llm-router lease take -addr $R -backend large -holder my-name \
  -reason "llama-server upgrade" -ttl 30m

# 1b. Or take it AND wait until nothing is running on it (exit 1 on timeout):
llm-router lease take -addr $R -backend large -holder my-name \
  -reason "benchmark" -ttl 1h -wait 2m

# 2. Do the work on the backend now that the state is drained.

# 3. Release when done; the backend returns once its health check passes.
llm-router lease release -addr $R -backend large -holder my-name

# Extras: list every live lease, or wait for a backend to drain.
llm-router lease list -addr $R
llm-router lease wait -addr $R -backend large -timeout 2m
```

## Rules of etiquette

- **Always** set `-holder` (your name or the agent's) and a real `-reason`.
  They are what other agents and the human see in `/status`, logs and metrics
  when they wonder why a backend gets no traffic.
- **Take before you touch.** Drain first, then reconfigure. Never scale a
  serving backend down without a lease.
- **Release when done** (`-holder` must match). If you forget, the lease
  expires on its own at `-ttl` — pick a ttl that bounds the damage of a dead
  agent; the config caps it at `maintenance.max_ttl`.
- **Extend, don't hijack.** Taking the same backend again with the same
  holder extends the lease. Taking a backend someone else holds is refused.
- **`-force` is for incidents.** It overrides the capacity check that keeps
  enough free slots on the remaining backends, and it is logged. Prefer
  fixing the capacity problem instead (finish other work, free slots). A
  backend at its `max_busy_slots` fits no new conversation, so its free slots
  do not count toward that check.
- **Watch the states.** `-wait`/`lease wait` return when the backend is
  `drained`; that is your "safe to restart" signal. Do not eyeball it.
- The lease API is authenticated: export the admin key into your environment
  rather than pasting it into commands. Keys are never logged.

## What the router does while you hold the lease

- No new requests reach the backend, priority clients included; queued
  requests are placed on the remaining backends or wait.
- In-flight requests (streams included) run to completion; the lease reports
  `draining` until the last one finishes, then `drained`.
- After release or expiry the backend reports `returning` and is still kept
  out until a health check passes, so a half-configured box never rejoins.
- Leases persist across router restarts (small JSON file, see
  `maintenance.path` in the config), so a router restart does not drop your
  drain.
- Metrics: `llm_router_lease_active{backend,holder}`,
  `llm_router_lease_expiry_timestamp{backend,holder}`,
  `llm_router_lease_state{backend,holder,state}`.

## HTTP API

The CLI is a thin client; you can also call the admin port directly. All
endpoints need the admin bearer key when one is configured.

```
POST /lease/take    {"backend":"large","holder":"my-name","reason":"...","ttl":"30m","force":false,"wait":"2m"}
POST /lease/release {"backend":"large","holder":"my-name"}
POST /lease/wait    {"backend":"large","timeout":"2m"}
GET  /lease/list
```

Errors carry a plain `{"error": "..."}`: `400` bad request, `401` bad key,
`403` no admin key configured, `404` unknown backend or no lease, `409`
conflict (capacity check, another holder) with the reason spelled out.
