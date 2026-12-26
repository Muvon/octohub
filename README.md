# OctoHub

> One OpenAI-style API in front of all your LLM providers — with multi-tenant keys, full request logging, and usage analytics.

[![CI](https://github.com/Muvon/octohub/actions/workflows/ci.yml/badge.svg)](https://github.com/Muvon/octohub/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Muvon/octohub)](https://github.com/Muvon/octohub/releases)
[![License](https://img.shields.io/github/license/Muvon/octohub)](LICENSE)

OctoHub is an LLM proxy written in Rust. Clients talk to one stable endpoint;
OctoHub talks to whichever providers you configure — OpenAI, Anthropic, Google,
DeepSeek, Ollama, OpenRouter, Modal-hosted vLLM, and more — and stores every
successful call in your own database.

```
            ┌──────────────────┐
 client  →  │  OctoHub proxy   │  →  provider A (openai)
            │  (Rust / hyper)  │  →  provider B (anthropic)
            │                  │  →  provider C (ollama, your GPU)
            └──────────────────┘  →  provider D (Modal-hosted vLLM)
                     │
                     └─→ your DB (SQLite / MySQL / PostgreSQL)
```

## Why OctoHub?

When your clients call provider APIs directly, you can't see usage per customer,
you have no audit log, and swapping a model means changing every client. With
OctoHub in between, clients keep one URL and one key, you change the model in a
config file, and each call is stored with the key that made it.

## Quick Start

```bash
# Build
cargo build --release

# Drop in a config
cat > octohub.toml <<'EOF'
[server]
host = "127.0.0.1"
port = 8080
api_key = "your-master-secret"
db_url = "sqlite://octohub.db"

[models]
"minimax-m2.7" = ["minimax:minimax-m2.7"]
EOF

# Run (provider keys come from the environment)
export MINIMAX_API_KEY="your-minimax-key"
./target/release/octohub -c octohub.toml
```

Create a client key and make your first call:

```bash
curl -sX POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer your-master-secret" \
  -H "Content-Type: application/json" \
  -d '{"name": "my-app"}'
# → {"id":1,"key":"nYwT8kQ2v…", ...}

curl -sX POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer nYwT8kQ2v…" \
  -H "Content-Type: application/json" \
  -d '{"model":"minimax-m2.7","input":"Say hi"}'
```

## Installation

**Prebuilt binaries** — every [release](https://github.com/Muvon/octohub/releases)
has binaries for 5 targets:

| OS | Targets |
|---|---|
| Linux (musl, static) | `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl` |
| macOS (Apple Silicon) | `aarch64-apple-darwin` |
| Windows | `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc` |

```bash
# Example: Linux x86_64
curl -fsSL https://github.com/Muvon/octohub/releases/download/<version>/octohub-<version>-x86_64-unknown-linux-musl.tar.gz | tar xz
./octohub -c octohub.toml
```

**From source**

```bash
cargo build --release
./target/release/octohub -c octohub.toml
```

## Features

- **One endpoint, many providers** — OpenAI-style `POST /v1/completions`,
  `/v1/chat/completions`, `/v1/embeddings`, and `/v1/evaluations` routed to 20+ upstream providers
- **WebSocket completions, one at a time** — open a WebSocket with an HTTP/1.1
  `GET /v1/completions` and your client key, send the same JSON you would `POST`,
  and get one complete JSON reply per request. Wait for each reply before you
  send the next request. This is not token streaming
  ([protocol and limits](doc/05-api-client.md#get-v1completions--websocket))
- **Buffered chat SSE** — with `stream: true`, `/v1/chat/completions` sends text
  and tool calls as SSE deltas, the format that streaming clients read. OctoHub
  waits for the whole upstream answer first, so the first token does not arrive
  sooner. Add `stream_options.include_usage` to get token counts
  ([docs](doc/05-api-client.md))
- **Media generation** — `/v1/images/generations`, `/v1/videos`,
  `/v1/audio/speech` and `/v1/audio/transcriptions` across ElevenLabs, fal,
  OpenRouter, Replicate and Runway. Jobs are stored, so you can pick one up again
  after a disconnect or a restart; each request reports its cost when a price is
  known ([docs](doc/11-media.md))
- **Completion chaining** — pass `previous_completion_id` and OctoHub replays the
  earlier turns for you, including the reasoning/thinking blocks DeepSeek requires
- **Model mapping & load balancing** — map short names to `provider:model`
  lists; OctoHub spreads requests across them at random, or tries them in the
  order you list ([`[routing]`](doc/09-providers.md#ordered-aliases-routing))
- **Multi-tenant API keys** — issue and revoke a key per client, limit which
  models it may call, and see its usage separately
- **Full request/response logging** — every successful call is stored in SQLite
  (default), MySQL, or PostgreSQL, so you can audit, replay, and analyze it
- **Usage analytics** — aggregated stats by key and time bucket (hour/day/week/month)
- **Per-provider concurrency limits** — cap how many requests each provider gets
  at once
- **Observability** — structured JSON/pretty logs, Prometheus metrics on a
  separate port, `X-Request-Id` correlation
- **Operations** — `GET /health`, config reload on SIGHUP without a restart
  (Unix), and the `octohub-admin.sh` script for daily admin tasks

## Configuration

Create `octohub.toml` and pass it with `-c octohub.toml`. OctoHub does not look
for the file on its own; without `-c` it runs on defaults and environment
variables, with no model aliases.

```toml
[server]
host = "127.0.0.1"
port = 8080
db_url = "sqlite://octohub.db"
api_key = "your-master-secret"   # master key for the admin API

[models]
# short name -> list of "provider:model" (random pick = simple load balancing)
"my-model" = ["minimax:minimax-m2.7", "ollama:minimax-m2.7"]

[embedding_models]
"voyage-3.5" = ["voyage:voyage-3.5"]

[evaluation_models]
"jev" = ["typesafe:jev-latest", "cloudflare:typesafe/jev"]
```

| Backend | DSN example |
|---|---|
| SQLite (default) | `sqlite://octohub.db` |
| MySQL | `mysql://user:pass@host:3306/octohub` |
| PostgreSQL | `postgres://user:pass@host:5432/octohub` |

OctoHub creates the tables on the first connection. `OCTOHUB_DB_URL` overrides
the config file. A `[server]` section must contain `api_key`; if it is empty, the
admin endpoints are disabled and OctoHub logs a warning at startup. Client
endpoints require a client key either way.

An owner (the customer or team your client keys belong to) can bring their own
provider keys, plan keys or ChatGPT sign-in (BYOK). You store them through the
[credential admin API](doc/06-api-admin.md#owner-provider-credentials-byok).
First set `OCTOHUB_CREDENTIALS_KEY` to base64 of 32 random bytes: it encrypts the
stored keys in all three databases. When an owner has a key for one of the
model's providers, the chat request runs only on the owner's keys and reports
`usage.byok: true` (`[byok].extend_models = false` limits this to the models in
`[byok.models]`). `[byok.models]` adds models and providers that only owners'
own keys may use. See the [startup rules](doc/03-configuration.md#owner-credential-encryption).

Full reference: [doc/03 — Configuration](doc/03-configuration.md).

## Authentication

OctoHub has two kinds of key and checks them separately:

| Access | Endpoints | Key source |
|---|---|---|
| **Client** | `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/evaluations`, `/v1/images/generations`, `/v1/videos`, `/v1/audio/*`, `/v1/media/*` | Keys from the `api_keys` DB table |
| **Admin** | `/v1/admin/*` | Master key from `octohub.toml` or `OCTOHUB_MASTER_KEY` |
| **Token count** | `POST /v1/tokens` (`{"model", "text"}` → `{"model", "input_tokens", "exact"}`; exact from the Anthropic, OpenAI and Google AI Studio counting endpoints, any other model gets a local cl100k_base estimate with `exact: false`; nothing stored or billed) | Master key only |
| **Discovery** | `GET /v1/models` (OpenAI list with `supported_parameters`, sorted by ID) | Client key for allowed models; master key for all configured chat models |

Details: [doc/04 — Authentication](doc/04-authentication.md).

## Documentation

- **[User docs](doc/README.md)** — installation, configuration, auth, deployment, troubleshooting
- **[API reference](API.md)** — full endpoint reference
- **[Providers](doc/09-providers.md)** — supported `provider:model` prefixes
- **[Media](doc/11-media.md)** — image, video, speech and transcription endpoints
- **[Changelog](CHANGELOG.md)**

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Credits

Developed by Muvon Un Limited.
