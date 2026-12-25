# 07 — Observability

OctoHub writes **structured logs** to stdout and serves **Prometheus** metrics
on a separate port. Each request has an ID that appears in its log lines and in
the `X-Request-Id` response header, so you can go from a client's error to the
logs.

Sources: [`src/logging.rs`](../src/logging.rs),
[`src/metrics.rs`](../src/metrics.rs),
[`src/main.rs`](../src/main.rs),
[`src/http_util.rs`](../src/http_util.rs).

## Logging

You set the level and format in `[logging]` (see
[03 — Configuration](./03-configuration.md#logging)).

### Log level resolution

Precedence (highest first):

1. `OCTOHUB_LOG_LEVEL` env var
2. `[logging].level` if set
3. `RUST_LOG` env var
4. `"info"` (default)

The level can also be a filter in `tracing_subscriber` syntax, such as
`"info,hyper=warn"` or `"octohub=debug"`.

### Log format

`[logging].format`:

| Value | Behavior |
|---|---|
| `"auto"` (default) | Pretty if stdout is a TTY, JSON otherwise. |
| `"pretty"` | Human-readable, one line per event. Colors only when stdout is a TTY; through a pipe you get plain text, even with `pretty` set. |
| `"json"` | One JSON object per line. The request's fields are in its `span` object. |

**The two env overrides:**

| Variable | Overrides | Allowed values |
|---|---|---|
| `OCTOHUB_LOG_FORMAT` | `[logging].format` | `auto`, `pretty`, `json` |
| `OCTOHUB_LOG_LEVEL` | `[logging].level` | `trace`, `debug`, `info`, `warn`, `error` |

### Sample pretty line (startup)

```
2024-01-15T10:30:01.234Z INFO octohub starting version="<version>" bind=127.0.0.1:8080 db="sqlite" admin_auth=true providers=ollama:4,openai:32 models=1 embed_models=1 media_models=0 metrics=true provider_queue_timeout_secs=60 owner_queue_timeout_secs=30 upstream_timeout_secs=360 shutdown_timeout_secs=900
```

Fields:

| Field | Source | Meaning |
|---|---|---|
| `version` | The build | OctoHub version |
| `bind` | `[server].host:port` after env and CLI overrides | Where the API is listening |
| `db` | `[server].db_url` | `sqlite`, `mysql`, or `postgres` |
| `admin_auth` | `[server].api_key` | Whether a master key is set |
| `providers` | `[providers]` | `name:limit,…` for each configured provider, `name:unlimited` without a `concurrency` limit; `none` if no `[providers]` section |
| `models` | `[models]` | Number of entries |
| `embed_models` | `[embedding_models]` | Number of entries |
| `media_models` | `[media_models]` | Number of entries |
| `metrics` | `[metrics].enabled` | Whether metrics are enabled |
| `…_timeout_secs` | `[server]` | The timeouts in force |

If metrics are enabled, a second startup line follows:

```
INFO metrics endpoint listening bind=127.0.0.1:9090
```

OctoHub prints this line even if it could not open the port. In that case you
also get `WARN metrics endpoint bind failed`.

If the master key is empty, you get this warning:

```
WARN Master API key is empty (server.api_key). Admin endpoints disabled.
```

### Sample JSON line (request)

```json
{"timestamp":"2024-01-15T10:30:01.234Z","level":"INFO","message":"request completed","target":"octohub","span":{"req_id":"01HMQGSB3R","method":"POST","route":"/v1/completions","path":"/v1/completions","remote":"10.0.0.1:52114","status":200,"dur_ms":1523,"api_key_id":1,"model":"minimax-m2.7","provider":"minimax","upstream_ms":1498,"store_ms":4,"tok_in":56,"tok_out":120,"name":"request"}}
```

### Request span fields

Every request has a set of log fields (a tracing span, opened in `src/main.rs`).
OctoHub fills them in as the request progresses; a field that doesn't apply is
absent:

| Field | Set | Type | Notes |
|---|---|---|---|
| `req_id` | at the start | string | HTTP `X-Request-Id` passthrough (1–64 chars, `[A-Za-z0-9._-]`) or fresh ULID; WebSocket completion messages always get a fresh ULID |
| `method` | at the start | string | `GET`, `POST`, … |
| `route` | at the start | string | One of a fixed set of names, so ids don't create new ones: `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/evaluations`, `/v1/images/generations`, `/v1/videos`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`, `/v1/media/models`, `/v1/media/{id}`, `/v1/admin/owners/{owner}`, `/v1/admin/keys`, `/v1/admin/usage`, `/v1/admin/completions`, `/v1/admin/embeddings`, `/v1/admin/evaluations`, `/v1/admin/media`, `/health`, or `other` |
| `path` | at the start | string | Full request path, ids included |
| `remote` | at the start | string | Peer address, or `Forwarded` / `X-Forwarded-For` if `trust_forwarded_for = true` |
| `status` | on response | u16 | HTTP status code |
| `dur_ms` | on response | u64 | Total request duration in ms |
| `api_key_id` | after client auth succeeds | i64 | The client key's id |
| `model` | after the body is parsed | string | The `model` field from the request; for `auto` in chat and completion calls, the alias it resolved to |
| `provider` | when a provider is chosen | string | The provider of the latest attempt, also when the call failed |
| `queued_ms` | before the provider call | u64 | Time spent waiting for a free provider slot; absent if there was no wait |
| `chain_ms` | with `previous_completion_id` | u64 | Time spent loading the earlier turns |
| `upstream_ms` | after the provider call | u64 | Time the provider call took |
| `store_ms` | after the row is stored | u64 | Time the database write took |
| `tok_in` | on completion success | u64 | Input tokens from the response usage |
| `tok_out` | on completion success | u64 | Output tokens from the response usage |

For embeddings, only `tok_in` is recorded — embeddings have no output
side.

### `X-Request-Id`

Every response has an `X-Request-Id` header:

- If the incoming request has a valid `X-Request-Id` (1–64 chars, only
  `[A-Za-z0-9._-]`), you get it back unchanged.
- Otherwise OctoHub generates a new **ULID**.
- The logs show the same value as `req_id`.

When a client reports a 500, take the `X-Request-Id` from the response and grep
your logs for it.

### WebSocket completions

The handshake is logged and counted as one `GET /v1/completions` request, with
status `101` on success or the HTTP error status when it is rejected. Its duration
covers the handshake only, not how long the socket stays open.

Each completion message is logged and counted as its own **`POST
/v1/completions`** request, in the same request counter, duration histogram, and
in-flight gauge. Each message gets a new ULID as `req_id`, which the client also
finds in `headers["x-request-id"]` of the reply. An `X-Request-Id` sent by the
client applies only to the handshake. The `status` in the reply is the result of
the request, not the handshake's `101`.

The log lines of a message have the `remote` address from the handshake, with the
same `trust_forwarded_for` rule, and an extra field `transport = "websocket"`.

Completion metrics, the optional `metrics.per_key` label, and errors are the same
as for `POST`. Ping/Pong frames and open sockets are not counted as requests.

### `X-Forwarded-For` and `Forwarded` (RFC 7239)

Where the `remote` field comes from depends on `trust_forwarded_for`:

- `trust_forwarded_for = false` (default) — always the peer address
- `trust_forwarded_for = true` — try `Forwarded` first (parse
  `for=…`), fall back to `X-Forwarded-For` (first comma-separated entry,
  must parse as `IpAddr`)

**Only enable this behind a reverse proxy that you control and that overwrites
these headers.** Otherwise clients can put any address they like into your logs.

## Metrics

Prometheus-format metrics on a separate HTTP endpoint, configurable via
`[metrics]` (see [03 — Configuration](./03-configuration.md#metrics)).
Source: [`src/metrics.rs`](../src/metrics.rs).

### Endpoint

`GET /metrics` on the bind address in `[metrics].bind` (default
`127.0.0.1:9090`). Any other path returns 404. Content-Type:
`text/plain; version=0.0.4`.

### Configuration

```toml
[metrics]
enabled = true             # default true
bind = "127.0.0.1:9090"    # default
per_key = false            # default false; add api_key_id label to the counters of model calls
```

Env overrides: `OCTOHUB_METRICS_ENABLED` (`true` or `1` turns metrics on, any
other value turns them off) and `OCTOHUB_METRICS_BIND`.

With `enabled = false`, OctoHub does not open the metrics port.

### Exposed metrics

All names start with `octohub_`. The histogram buckets are defined at the top of
`src/metrics.rs`. The media metrics are [listed separately](#media-metrics).

| Name | Type | Labels | Description |
|---|---|---|---|
| `octohub_build_info`                  | gauge     | `version` | Always 1; identifies the running version |
| `octohub_requests_total`              | counter   | `route`, `method`, `status` | HTTP requests and WebSocket completion messages (recorded as `POST`) |
| `octohub_request_duration_seconds`    | histogram | `route`, `method` | Request duration; WebSocket handshake and completion messages measured separately |
| `octohub_requests_in_flight`          | gauge     | `route` | In-flight requests right now |
| `octohub_completions_total`           | counter   | `model`, `provider`, `status`, `api_key_id`\* | Completion requests |
| `octohub_completion_duration_seconds` | histogram | `model`, `provider` | Upstream call duration |
| `octohub_completion_tokens_total`     | counter   | `model`, `provider`, `direction` (`in`/`out`) | Token counts |
| `octohub_embeddings_total`            | counter   | `model`, `provider`, `status`, `api_key_id`\* | Embedding requests |
| `octohub_embedding_duration_seconds`  | histogram | `model`, `provider` | Upstream call duration |
| `octohub_embedding_tokens_total`      | counter   | `model`, `provider`, `direction` (`in`) | Input tokens |
| `octohub_evaluations_total`           | counter   | `model`, `provider`, `status`, `api_key_id`\* | Evaluation requests |
| `octohub_evaluation_duration_seconds` | histogram | `model`, `provider` | Upstream call duration |
| `octohub_evaluation_tokens_total`     | counter   | `model`, `provider`, `direction` (`in`/`out`) | Token counts |
| `octohub_provider_queue_wait_seconds` | histogram | `provider` | Time waiting for a free provider slot |
| `octohub_provider_permits_available`  | gauge     | `provider` | Free provider slots (`concurrency` minus running requests) |
| `octohub_provider_in_flight`          | gauge     | `provider` | Active requests at the provider |
| `octohub_provider_rate_limited_total` | counter   | `provider` | Times OctoHub skipped a provider because its rate window was used up |
| `octohub_provider_failovers_total`    | counter   | `provider` | Requests moved to another provider; the label names the one that failed |

\* `api_key_id` label is **only present when `[metrics].per_key = true`**.
When false, the metric has 3 labels (`model`, `provider`, `status`).

**Status label values** on completions/embeddings/evaluations:
- `"ok"` — the call succeeded. For completions, `model` is the provider's name for
  the model; for embeddings and evaluations, the name the client sent
- `"error"` — the request failed, at the provider or in OctoHub (for example, a
  model the key may not use). `provider` is `"unknown"`, `model` is the name the
  client sent, and the duration is recorded as 0

### Provider gauges — how they work

OctoHub updates `octohub_provider_permits_available` and
`octohub_provider_in_flight` **every 5 seconds**, so they can be up to 5 seconds
old.

A provider without a `concurrency` limit in `[providers.<name>]` does not appear
in these two metrics at all.

### Prometheus scrape config

```yaml
scrape_configs:
  - job_name: octohub
    static_configs:
      - targets: ['127.0.0.1:9090']
```

### Useful PromQL

P95 request latency by route:

```promql
histogram_quantile(0.95,
  sum(rate(octohub_request_duration_seconds_bucket[5m])) by (route, le)
)
```

Error rate by route:

```promql
sum(rate(octohub_requests_total{status=~"5.."}[5m])) by (route)
  /
sum(rate(octohub_requests_total[5m])) by (route)
```

Provider queue-wait P99 (a leading indicator of saturation):

```promql
histogram_quantile(0.99,
  sum(rate(octohub_provider_queue_wait_seconds_bucket[5m])) by (provider, le)
)
```

Output tokens/sec by model:

```promql
sum(rate(octohub_completion_tokens_total{direction="out"}[5m])) by (model)
```

Completion error rate over all models (failed requests have
`provider="unknown"` and the name the client sent, so a split by model or provider
does not match up with the successful ones):

```promql
sum(rate(octohub_completions_total{status="error"}[5m]))
  /
sum(rate(octohub_completions_total[5m]))
```

## Log/metric correlation

Metrics don't have the `req_id`, because a label per request would create a new
time series each time. To go from a client error to the logs, use the
`X-Request-Id` response header. To go from a metric to the logs, filter the logs
by the same route and status. The model can differ: for successful completions the
metric has the provider's name for it, the log has the name the client sent.


---

## Media metrics

```
octohub_media_requests_total{task,model,provider,status}
octohub_media_duration_seconds{task,model,provider}
octohub_media_cost_microusd_total{task,model,provider,source}
octohub_media_cost_unknown_total{task,model,provider}
```

With `[metrics].per_key = true`, `octohub_media_requests_total` also has the
`api_key_id` label. `task` is `image`, `video`, `speech` or `transcription`.
`status` is one of:

| `status` | Meaning |
|---|---|
| `ok` | the job succeeded |
| `failed`, `expired`, `cancelled` | the job ended that way |
| `accepted` | 202 — the job is still running |
| `rejected` | refused because of the request itself, by OctoHub or the provider: bad parameters, a route the model does not serve, a content-policy refusal, a model the key may not use, or a used-up rate or owner limit |
| `error` | the provider failed, an upstream 4xx included, or no provider slot came free in time |

A job that runs in the background is counted twice: `accepted` when it is
submitted, then its outcome when a client's poll finishes it. Reading a finished
job again does not count. The outcome's `octohub_media_duration_seconds` is the
job's own run time. A job that OctoHub's background check finishes, because no
client polled it, stays counted as `accepted` only.

Per-model health on `GET /v1/admin/status` uses only results that say something
about the model: `ok` counts as a success; `failed`, `expired`, `cancelled` and `error` as
failures. `accepted` and `rejected` say nothing about the model and are left
out, so a model whose every job fails reads `down` instead of flapping back to
`up` on each accepted submit.

`source` on the cost counter is `provider` (the upstream reported a dollar
amount) or `estimate` (computed from octolib's reference rates). Every call
without a cost counts in `octohub_media_cost_unknown_total` instead, never as $0.
That includes calls that have no known price, failed calls, and jobs that are
still running.

Spend is counted in millionths of a USD, so divide by 1e6 for dollars. The counter
starts from zero when OctoHub restarts. For billing, use `GET /v1/admin/usage`,
which reads the database.

All media records share the route label `/v1/media/{id}`, so their ids don't
create new time series.
