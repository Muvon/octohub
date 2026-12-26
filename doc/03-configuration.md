# 03 — Configuration

You configure OctoHub with one TOML file and pass it with `-c octohub.toml`.
OctoHub does not look for the file on its own; without `-c` it uses defaults and
environment variables. Environment variables override single values in the file.

## The full config file

```toml
# ─── Server ───────────────────────────────────────────────────────────
[server]
host = "127.0.0.1"             # bind address
port = 8080                    # bind port
api_key = "your-master-secret" # master key for /v1/admin/* (empty = admin disabled)
db_url = "sqlite://octohub.db" # database DSN
trust_forwarded_for = false    # honor X-Forwarded-For (only behind a trusted proxy)

# ─── Logging ──────────────────────────────────────────────────────────
[logging]
format = "auto"                # "auto" (default) | "pretty" | "json"
level = "info"                 # overrides RUST_LOG; absent = RUST_LOG or "info"

# ─── Metrics ──────────────────────────────────────────────────────────
[metrics]
enabled = true                 # expose Prometheus endpoint
bind = "127.0.0.1:9090"        # scrape address (separate from main API)
per_key = false                # add api_key_id label to the counters of model calls

# ─── Model mappings ───────────────────────────────────────────────────
[models]
"minimax-m2.7" = ["minimax:minimax-m2.7"]
"my-fast"      = ["openai:gpt-5-nano", "groq:llama-3.1-8b-instant"]  # random pick

[embedding_models]
"voyage"        = ["voyage:voyage-4"]

# ─── Per-provider concurrency ────────────────────────────────────────
[providers.ollama]
concurrency = 5                # max in-flight requests to ollama (queued beyond this)

# [providers.openai]
# concurrency = 32             # uncomment to cap
```

A sample file is in the repo root: [`octohub.toml`](../octohub.toml).

## Top-level keys

| Key | Type | Default | Description |
|---|---|---|---|
| `[server]` | table | see below | Server bind, auth, database |
| `[logging]` | table | `format="auto"`, `level=null` | Log output and filter |
| `[metrics]` | table | `enabled=true`, `bind="127.0.0.1:9090"`, `per_key=false` | Prometheus endpoint |
| `[models]` | table | `{}` | Short model name → list of `provider:model` strings |
| `[embedding_models]` | table | `{}` | Same, for embedding calls |
| `[evaluation_models]` | table | `{}` | Same, for `POST /v1/evaluations` |
| `[media_models]` | table | `{}` | Same, for image, video, speech and transcription calls |
| `[auto]` | table | `{}` | Lets clients send `"model": "auto"`: maps the purpose in their `X-Model-Purpose` header to a `[models]` alias. Needs a `default` entry |
| `[routing]` | table | `default="rotate"` | Spread requests over an alias's providers, or try them in order (see [09 — Providers](./09-providers.md#ordered-aliases-routing)) |
| `[byok]` | table | `extend_models=true` | Which models owners' own provider keys may run (`[byok.models]`) |
| `[providers.<name>]` | table | none | Per-provider limits: `concurrency` + rate windows |
| `[media]` | table | see below | Size limits and timeouts for media requests |
| `[media_providers.<name>]` | table | none | Custom endpoint for a media provider |

## `[server]`

If the file has a `[server]` section, it must contain `api_key`. All other keys
are optional.

| Key | Default | Description |
|---|---|---|
| `host` | `"127.0.0.1"` | Bind address. Use `"0.0.0.0"` to accept on all interfaces. |
| `port` | `8080` | Bind port. |
| `api_key` | `""` | Master key for the admin API. Empty string = the admin API is disabled and the server logs a warning at startup. See [04 — Authentication](./04-authentication.md#admin-auth-in-detail). |
| `db_url` | `"sqlite://octohub.db"` | DSN. Accepts `sqlite://…`, `mysql://…`, `postgres://…`, or a bare path (treated as SQLite). |
| `trust_forwarded_for` | `false` | Honor `Forwarded` / `X-Forwarded-For` for the `remote` log field. **Only enable behind a trusted reverse proxy** — see [08 — Deployment](./08-deployment.md#x-forwarded-for). |
| `provider_queue_timeout_secs` | `60` | Longest a request waits for a free slot when the provider is at its `concurrency` limit. After that it fails with `503`. |
| `owner_queue_timeout_secs` | `30` | Longest a request waits when the key's owner already has `owner_concurrency` requests running. After that it fails with `429`. `0` = never wait. |
| `upstream_timeout_secs` | `360` | Longest one provider call may take, retries included. After that it fails with `504`. |
| `upstream_stream_timeout_secs` | `0` | Longest a streaming provider may send nothing: first until its headers, then between chunks. Any chunk restarts the clock. With this set, OctoHub gives up on a hung provider early instead of waiting the full `upstream_timeout_secs`, which still limits the whole call. `0` = off. Providers that don't stream ignore it. |
| `failover_on_error` | `false` | When a provider fails (timeout, connect, 401/403 key or billing rejection, 404, 429, 5xx), send the request to the alias's next provider. A 400 never fails over. |
| `provider_error_cooldown_secs` | `0` | After a provider fails 3 times in a row, it is the last choice for this many seconds: OctoHub uses it only when no healthy provider of the alias can take the request. `0` = off. |
| `expose_upstream_errors` | `true` | Send the provider's own error text to the client. `false`: on every endpoint, the client gets OctoHub's own sentence instead of an error that names the provider or quotes its answer. See [Hiding upstream errors](#hiding-upstream-errors). |
| `shutdown_timeout_secs` | `900` | On SIGTERM/SIGINT, running requests get this long to finish; then the process exits non-zero. Must be > 0. Set it to at least the longest request you allow (`owner_queue + attempts × (provider_queue + upstream)`), and give the container a longer stop timeout. See [08 — Deployment](08-deployment.md#shutdown-and-restarts). |

The old name `db_path` still works for `db_url`.

### Hiding upstream errors

By default a failed call returns the provider's own words, for example
`Provider 'anthropic' chat_completion failed: Anthropic API error 503: {...}`.
You need that text to debug, but it also tells every client which provider
serves a model and shows them the provider's request and account ids.

With `expose_upstream_errors = false`:

- `error.message` is OctoHub's own sentence, such as `the model call failed —
  retry shortly` or `the request exceeds the model's context length`.
- The HTTP status, `error.type` and `Retry-After` are unchanged, so client retry
  logic behaves the same.
- The full error is still written to the log, on the line that carries the
  `req_id` returned in the response's `X-Request-Id` header.
- Messages OctoHub writes about the request itself are unchanged: an unknown
  model, a model the key may not use, an exhausted rate window or owner budget.
- A failure of the caller's own provider key (BYOK) keeps the provider's text.
- A failed media job's `error` is reduced to its `category` and one sentence;
  the stored record and the admin API keep the original.

The `provider` field of a successful response is not affected.

### WebSocket completion lifecycle

WebSocket completions (HTTP/1.1 `GET /v1/completions`) have no settings of their
own; they use the same ones as `POST`. OctoHub reads the current configuration
and checks the client key again for every message, so a config reload, a revoked
key, or a model/owner edit applies from the next message, even on a connection
that has been open for hours. The purpose and attribution headers stay the ones
sent at the handshake.

These limits are fixed:

- A new connection has **10 seconds** to send its first request headers, and
  every HTTP/1 request has **10 seconds** to send its headers. This applies to
  all HTTP routes, not only WebSockets. Reading the body and running the request
  are not part of it.
- On a WebSocket, checking the key, completing the upgrade, and each send, flush
  or close may take **10 seconds** each. The owner queue, provider queue, and
  upstream timeouts still apply to the completion itself.
- An incoming frame or request message may be up to **16 MiB**, and one reply
  (status, headers, and body together) up to **64 MiB**. Anything larger closes
  the socket with `1009`.

The [client protocol](05-api-client.md#get-v1completions--websocket) lists the
close codes and the order of messages.

On SIGTERM/SIGINT, `server.shutdown_timeout_secs` applies to WebSockets too. Idle
sockets close with `1001`. A busy one finishes its request, sends the reply, and
then closes with `1001`; work still running at the deadline is aborted. OctoHub
accepts no new requests meanwhile. If a client closes its socket, OctoHub drops
the request and frees its slots, but it cannot undo a provider call already sent
or a database write already running.

## `[logging]`

| Key | Default | Description |
|---|---|---|
| `format` | `"auto"` | `auto` picks pretty when stdout is a TTY, JSON otherwise. `pretty` and `json` are explicit overrides. |
| `level` | unset | When set, takes precedence over `RUST_LOG`. Otherwise the level comes from `RUST_LOG`, falling back to `"info"`. |

See [07 — Observability](./07-observability.md#logging) for sample output
and the full list of request-span fields.

## `[metrics]`

| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | When false, the metrics endpoint is not started. |
| `bind` | `"127.0.0.1:9090"` | Address of the Prometheus scrape endpoint. |
| `per_key` | `false` | When true, `octohub_completions_total`, `octohub_embeddings_total`, `octohub_evaluations_total` and `octohub_media_requests_total` get an `api_key_id` label. That is one time series per key, so enable it only if your Prometheus storage can handle it. |

The full list of exposed metrics is in
[07 — Observability](./07-observability.md#metrics).

## `[models]` and `[embedding_models]`

Each entry maps a short name (an alias) to a list of `provider:model` strings.
We call each string a **lane**. For a new request OctoHub starts at a random lane
(unless the alias is [`ordered`](./09-providers.md#ordered-aliases-routing))
and takes the first one whose provider still has room in its
[rate windows](#providersname), so load spreads across the list. A request that
continues a conversation (`previous_completion_id`) goes back to the provider
that served the previous turn, because that provider may still have the prompt
cached. It moves to another lane when that provider's rate windows are used up,
when the provider is on an error cooldown, or when the call fails and failover is
on.

If a request's `model` field is *already* in `provider:model` form (it
contains a colon), OctoHub skips the config map and calls exactly that model.

### Lanes for users' own keys: `[byok]`

An owner (the customer or team your client keys belong to) can store their own
provider keys (see
[the credential admin API](./06-api-admin.md#owner-provider-credentials-byok)).
`[byok]` says which lanes those keys may take:

```toml
[models]
"grok-4.7" = ["openrouter:x-ai/grok-4.7"]

[byok]
extend_models = true         # default
request_cost_usd = 0.00005   # optional

[byok.models]
"grok-4.7"      = ["xai:grok-4.7"]
"claude-opus-5" = ["anthropic:claude-opus-5", "openrouter:anthropic/claude-opus-5"]
```

- `extend_models = true`: an owner's key takes the `[models]` lanes and the
  `[byok.models]` ones. `false`: only the `[byok.models]` ones.
- The platform's keys never take a `[byok.models]` lane. An alias listed only
  there (`claude-opus-5` above) answers **403** unless the owner stored a key
  for one of its providers.
- To stop paying for a model without taking it from owners who bring a key,
  move its line from `[models]` to `[byok.models]`.
- `request_cost_usd`: what you charge for one call on an owner's key. Responses report it
  as `usage.cost`; the stored row keeps the provider's cost. Unset, both have the
  provider's cost. OctoHub only reports this number and bills nothing.
- A model listed nowhere needs no entry: `anthropic:claude-opus-5` goes to that
  provider under that exact name.

Without a `[byok]` table, owners' keys use the `[models]` lanes. The file fails to
load when an entry is empty or malformed, names a provider that
[owners cannot bring](./06-api-admin.md#providers-and-access-methods), or reuses an embedding, media or evaluation alias.

### Examples

Single-provider mapping:

```toml
[models]
"minimax-m2.7" = ["minimax:minimax-m2.7"]
```

Multi-provider with random selection:

```toml
[models]
"fast" = ["openai:gpt-5-nano", "groq:llama-3.1-8b-instant", "anthropic:claude-haiku-4-5"]
```

Bypass the map entirely by calling the API with a `provider:model` model
field. The above config lets clients do either.

### Embedding models

The `[embedding_models]` table works the same way for
`POST /v1/embeddings`. An alias in `[embedding_models]` does not work
for `/v1/completions` and vice versa.

### Evaluation models

The `[evaluation_models]` table works the same way for
`POST /v1/evaluations`. Providers: `cloudflare`, `inception`, `octohub`,
`ollama`, `openai`, `openrouter`, `typesafe`. You can reach the Jev model as
`typesafe:jev-latest` (direct, with `TYPESAFE_API_KEY`) or as
`cloudflare:typesafe/jev` (billed through Cloudflare AI Gateway, with your
Cloudflare key and account ID). An alias must not repeat one from `[models]`,
`[embedding_models]` or `[media_models]`. As with `[media_models]`, the file
fails to load on an unknown provider, a malformed entry or an empty list.

```toml
[evaluation_models]
"jev" = ["typesafe:jev-latest", "cloudflare:typesafe/jev"]

[auto]
default = "glm"      # [auto] needs its chat default either way
evaluation = "jev"   # "model": "auto" on /v1/evaluations
```

`[auto].evaluation` is the one `[auto]` value that names an
`[evaluation_models]` alias instead of a `[models]` one. The file fails to load
if any of them points at the wrong table.

## `[providers.<name>]`

`<name>` is the provider prefix from `provider:model` (`ollama`, `openai`,
`anthropic`, `minimax`, `deepseek`, …). Upper and lower case don't matter.

All keys are optional; **unset or `0` = unlimited**.

| Key | Type | Default | Description |
|---|---|---|---|
| `concurrency` | `u32` | unlimited | Max in-flight requests to this provider. Beyond the limit, requests wait for a free slot, up to `provider_queue_timeout_secs`, and then fail with `503`. |
| `requests_per_minute` | `u64` | unlimited | Max requests per fixed 60s window (provider "RPM"). |
| `tokens_per_minute` | `u64` | unlimited | Max tokens per fixed 60s window (provider "TPM"). Counted from provider-reported usage (input + output) after each response. |
| `requests_per_day` | `u64` | unlimited | Max requests per UTC day (provider "RPD"). |
| `tokens_per_day` | `u64` | unlimited | Max tokens per UTC day (provider "TPD"). |

Unlike `concurrency` (which queues), an exhausted rate window **skips**
that provider when the model alias has other candidates, and returns
`429` with a `Retry-After` header when every candidate is exhausted —
you can't park a request until a day window resets. Windows are fixed,
not rolling, and counters live in memory (reset on restart; they do
survive SIGHUP reloads). Configure values below your real account
limits to leave headroom. [`octohub.toml`](../octohub.toml) has commented-out
starting values for several providers, with links to their rate-limit docs — see
also [09 — Providers](./09-providers.md#per-provider-tuning).

### When to set this

- **Local providers** (ollama, a Modal-hosted vLLM, a custom `local`
  provider) — you almost always want a cap. They're usually GPU-bound
  and a few concurrent requests can saturate the hardware.
- **Hosted APIs with rate limits** (Anthropic, OpenAI) — set this just
  below the published rate limit to smooth bursts.
- **Unlimited providers** — simply omit the section. The provider runs
  with no throttling.

Without a `concurrency` limit, the provider has no
`octohub_provider_permits_available` and `octohub_provider_in_flight` metrics.

## Database

OctoHub supports three databases. The start of the DSN tells it which one to use.

| Backend | DSN form | Example |
|---|---|---|
| SQLite (default) | `sqlite://path` or bare path | `sqlite://octohub.db` |
| MySQL | `mysql://user:pass@host:port/db` | `mysql://root:secret@localhost:3306/octohub` |
| PostgreSQL | `postgres://user:pass@host:port/db` (also `postgresql://`) | `postgres://postgres:secret@localhost:5432/octohub` |

OctoHub creates its tables on the first connection. The statements are in
`src/storage/sqlite.rs`, `mysql.rs` and `postgres.rs`.

For MySQL and PostgreSQL, the user needs `CREATE`, `ALTER`, `INSERT`,
`SELECT`, `UPDATE`, and `DELETE` on the target database. The proxy never
runs `DROP` or destructive migrations.

## Environment variables

These are OctoHub's own variables. Provider API keys (`OPENAI_API_KEY`, …) also
come from the environment; see [09 — Providers](./09-providers.md). Precedence is
**CLI flag > environment > config file > default**, with or without a config
file. OctoHub ignores a value it can't parse, except where the table says it is a
startup error.

| Variable | Overrides | Notes |
|---|---|---|
| `OCTOHUB_CREDENTIALS_KEY` | Startup only; no TOML field | Base64 of 32 bytes for owner credential encryption; see below. |
| `OCTOHUB_MASTER_KEY` | `[server].api_key` | Master admin key. |
| `OCTOHUB_DB_URL` | `[server].db_url` | Useful in containerized deployments. |
| `OCTOHUB_PROVIDER_QUEUE_TIMEOUT_SECS` | `[server].provider_queue_timeout_secs` | Longest wait for a provider slot. |
| `OCTOHUB_OWNER_QUEUE_TIMEOUT_SECS` | `[server].owner_queue_timeout_secs` | Longest wait for an owner slot. |
| `OCTOHUB_UPSTREAM_TIMEOUT_SECS` | `[server].upstream_timeout_secs` | Longest one provider call may take. |
| `OCTOHUB_UPSTREAM_STREAM_TIMEOUT_SECS` | `[server].upstream_stream_timeout_secs` | Longest silence on a streaming call. |
| `OCTOHUB_FAILOVER_ON_ERROR` | `[server].failover_on_error` | `true`/`1` enables provider failover; any other value disables it. |
| `OCTOHUB_PROVIDER_ERROR_COOLDOWN_SECS` | `[server].provider_error_cooldown_secs` | Length of the provider cooldown. |
| `OCTOHUB_EXPOSE_UPSTREAM_ERRORS` | `[server].expose_upstream_errors` | `true`/`1` shows upstream error text; any other value hides it. |
| `OCTOHUB_SHUTDOWN_TIMEOUT_SECS` | `[server].shutdown_timeout_secs` | Time running requests get to finish at shutdown. Anything but whole seconds above `0` is a startup error. |
| `OCTOHUB_HOST` | `[server].host` | Overrides the file too. Set but blank is a startup error. |
| `OCTOHUB_PORT` | `[server].port` | Overrides the file too. Not a port number (0-65535) is a startup error. |
| `OCTOHUB_LOG_FORMAT` | `[logging].format` | `auto`, `pretty`, or `json`. |
| `OCTOHUB_LOG_LEVEL` | `[logging].level` | `trace`, `debug`, `info`, `warn`, `error`, or a filter such as `info,hyper=warn`. Takes precedence over `RUST_LOG`. A filter that doesn't parse is a startup error. |
| `OCTOHUB_METRICS_ENABLED` | `[metrics].enabled` | `true`/`1` enables metrics; any other value disables them. |
| `OCTOHUB_METRICS_BIND` | `[metrics].bind` | `HOST:PORT`. |
| `RUST_LOG` | log filter (fallback) | Standard `tracing_subscriber::EnvFilter` syntax. A filter that doesn't parse is a startup error. |
| `OCTOHUB_URL` | Used by `octohub-admin.sh` | Base URL for the admin script. |
| `OCTOHUB_SERVER_HOST` | Used by `octohub-admin.sh` | Server host (default `127.0.0.1`). |
| `OCTOHUB_SERVER_PORT` | Used by `octohub-admin.sh` | Server port (default `8080`). |

The three `octohub-admin.sh` variables only affect that script; the server does
not read them.

## Full annotated example

```toml
# octohub.toml

[server]
host = "0.0.0.0"
port = 8080
api_key = "lkAbaTWoBs6HLVG2Kf46"   # generate something like: openssl rand -base64 24
db_url = "sqlite://octohub.db"     # default; see [Database] above for MySQL/Postgres
trust_forwarded_for = true         # only if behind nginx/Caddy/Envoy

[logging]
format = "json"      # pipe to journald / vector / fluentbit
level = "info"

[metrics]
enabled = true
bind = "127.0.0.1:9090"
per_key = false

[models]
# Single-provider
"minimax-m2.7" = ["minimax:minimax-m2.7"]

# Multi-provider (random pick; enable [server].failover_on_error to retry
# provider-side failures on the next candidate)
"my-fast" = ["openai:gpt-5-nano", "groq:llama-3.1-8b-instant"]

# Self-hosted with a local model
"local-llama" = ["ollama:llama3.3:70b-instruct-q5_K_M"]

# Primary + fallback instead of a random pick (see 09 — Providers, "Ordered aliases")
"my-primary" = ["anthropic:claude-opus-4-1", "openai:gpt-5"]

[routing.models]
"my-primary" = "ordered"

[embedding_models]
"voyage" = ["voyage:voyage-4"]

[providers.ollama]
concurrency = 4   # GPU is busy; queue the rest

[providers.openai]
concurrency = 30  # stay under the 60-rps published limit
```


---

## `[media_models]`

Each media alias maps to a list of `provider:model` lanes. OctoHub starts at a
random lane and skips the ones whose rate windows are used up. With
`[routing.models].<alias> = "ordered"` it takes the first available lane instead
and, if the provider fails when the job is submitted, tries the next one even with
`failover_on_error` off. `[routing].default` does not apply to media aliases: one
without its own `[routing.models]` entry keeps rotating. Once a provider has
accepted a job, OctoHub polls only that provider.

```toml
[media_models]
"flux" = ["fal:fal-ai/flux/dev", "replicate:black-forest-labs/flux-1.1-pro"]
"veo"  = ["openrouter:google/veo-3.1"]
"tts"  = ["elevenlabs:eleven_flash_v2_5"]
```

Providers: `cloudflare`, `elevenlabs`, `fal`, `higgsfield`, `minimax`,
`openrouter`, `replicate`, `runway`. The limits in `[providers.<name>]` apply to
media calls too. Media providers report no tokens, so media calls don't count
toward `tokens_per_minute` / `tokens_per_day`; but when chat calls to the same
provider have used up a token window, OctoHub skips that provider for media as
well.

You don't configure prices. The provider library, octolib, has its own price
table, and the response shows the cost; see
[11 — Media](./11-media.md#cost).

The server refuses to start on an unknown provider, a malformed
`provider:model`, an empty list, or an alias that is also in `[models]` or
`[embedding_models]`.

## `[media]`

Size limits and timeouts for media requests. All optional.

| Key | Default | Meaning |
|---|---|---|
| `max_source_bytes` | `20971520` (20 MiB) | Cap on a decoded inline upload, checked before anything reaches a provider. Media create routes accept a request body large enough for one source at this cap after base64 (+1 MiB), rounded up to a whole MiB |
| `max_response_bytes` | `104857600` (100 MiB) | Cap on a provider response body |
| `polling_interval_secs` | `2` | Delay between job polls |
| `submit_timeout_secs` | `120` | Longest the call that submits a job may take |

A request waits for a free provider slot at most
`server.provider_queue_timeout_secs`. With `wait: true` it then waits for its job
at most `server.upstream_timeout_secs`.

## `[media_providers]`

Send a media provider's calls to your own endpoint, for example a gateway:

```toml
[media_providers.fal]
api_base = "https://fal.internal.example"
```

This works for `fal`, `openrouter`, `replicate`, `elevenlabs` and `runway`. At
startup OctoHub copies the value into the environment variable that the
provider's client reads (`FAL_API_URL`, `OPENROUTER_MEDIA_API_URL`,
`REPLICATE_API_URL`, `ELEVENLABS_API_URL`, `RUNWAY_API_URL`), so you can have
**one custom endpoint per provider** in each deployment. If the variable is
already set, it wins over the config.

### Owner credential encryption

`OCTOHUB_CREDENTIALS_KEY` encrypts the provider keys that owners store. It is
exactly 32 random bytes in standard base64. Generate it once, for example with
`openssl rand -base64 32`, and keep it in your secret store. You can set it only
in the environment, and OctoHub reads it only at startup: there is no TOML field,
and SIGHUP does not reload it. All processes that share the database must use the
same key. Keep it together with your database backups; changing it does not
re-encrypt the stored keys.

- Unset or empty, and no owner keys stored: OctoHub starts with BYOK disabled.
  Credential admin routes return 503 `credentials_disabled`; requests on your own
  provider keys work as usual.
- Unset or empty while owner keys are stored: startup fails with an error naming
  `OCTOHUB_CREDENTIALS_KEY`.
- Invalid base64 or a decoded length other than 32 bytes: startup fails, even if
  the credential table is empty.
- A valid but incorrect encryption key cannot decrypt existing credentials;
  affected completion requests fail rather than using platform credentials.

SQLite, MySQL, and PostgreSQL initialize `owner_credentials` automatically on
startup. Each `(owner, provider)` row stores AES-256-GCM ciphertext as
`base64(nonce || ciphertext-and-tag)` with a fresh random 96-bit nonce. The owner
and provider are authenticated as associated data, so a ciphertext copied to
another owner or provider does not decrypt. You can't read a stored key back; only
its hint and usage details are returned by the [credential admin API](./06-api-admin.md#owner-provider-credentials-byok).
Each process caches an owner's decrypted credentials, including an empty set, for
up to 60 seconds. Credential admin edits on the same process take effect on the next
request; edits made by another process sharing the database can take up to 60 seconds.
`last_used_at` and `last_error` don't affect routing and don't clear the cache.
Decryption failures are not cached.
