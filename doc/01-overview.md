# 01 — Overview

## What OctoHub solves

If you ship a product that calls LLM APIs, you eventually need:

- **One stable interface** even as you swap or A/B test providers
- **Cost and usage tracking** per customer, team, or feature
- **Audit logs** of every prompt and response (for compliance, debugging,
  or post-hoc evaluation)
- **A way to take a model offline** without breaking clients

Provider APIs don't give you any of that. Put OctoHub in between: clients
talk to it, it talks to the providers you configure, and it stores every
successful call.

## What it is, structurally

```
            ┌──────────────────┐
 client  →  │  OctoHub proxy   │  →  provider A (openai)
            │  (Rust / hyper)  │  →  provider B (anthropic)
            │                  │  →  provider C (ollama, your GPU)
            └──────────────────┘  →  provider D (Modal-hosted vLLM)
                     │
                     └─→ your DB (SQLite / MySQL / PostgreSQL)
                         (keys, completions, embeddings, evaluations, media)
```

Everything that has to survive a restart lives in two places. Rate-limit
counters, provider cooldowns, and model health are kept in memory and start
from zero after a restart.

- **Config** (`octohub.toml`) — model name → provider mappings, provider
  concurrency limits, master key, log/metrics settings
- **Database** — client API keys, owners' encrypted provider keys, and a row
  for every successful completion, embedding and evaluation and every media
  job. Usage reports are computed from these rows

The CLI is a single Rust binary (`octohub`). A companion shell script
(`octohub-admin.sh`) wraps the admin API for daily operations.

## What it is not

- **Not a chat UI.** It's a backend proxy. Point your application or
  framework at it.
- **Not a router that reads your prompts.** The caller names the model, or
  sends `auto` and OctoHub looks up the model you configured for that
  purpose. It does not pick a "best" model for a given prompt.
- **Not a vector store.** OctoHub returns the vectors to the client and does not
  store them; its record of the call has the input text and token usage.

## Feature list

| Feature | Where in the code |
|---|---|
| OpenAI-style `POST /v1/completions` (Responses API) and `POST /v1/embeddings` | `src/api/handler.rs` |
| Classic OpenAI `POST /v1/chat/completions` (Chat Completions API) | `src/api/handler.rs` |
| Multi-turn chain (`previous_completion_id`) | `src/proxy/engine.rs` |
| Reasoning/thinking replay (DeepSeek-compatible) | `src/proxy/engine.rs` |
| Structured output (`text.format` → JSON schema) | `src/api/types.rs`, `src/proxy/engine.rs` |
| Tool calling (function definitions) | `src/api/types.rs`, `src/proxy/engine.rs` |
| Image and video input parts | `src/api/types.rs` |
| Per-key model allow-lists | `src/api/admin.rs`, `src/storage/mod.rs` |
| `GET /health` | `src/api/handler.rs` |
| Admin: create/list/get/revoke keys | `src/api/admin.rs` |
| Admin: aggregated usage by time bucket | `src/api/admin.rs` |
| Admin: raw completion and embedding history | `src/api/admin.rs` |
| Per-provider concurrency throttling | `src/proxy/limiter.rs` |
| Prometheus metrics on a separate port | `src/metrics.rs` |
| Structured JSON / pretty logging | `src/logging.rs` |
| `X-Request-Id` passthrough + ULID generation | `src/main.rs` |
| `X-Forwarded-For` / `Forwarded` (RFC 7239) | `src/http_util.rs` |
| SQLite, MySQL, PostgreSQL backends | `src/storage/{sqlite,mysql,postgres}.rs` |
| 20+ upstream providers (openai, anthropic, ollama, deepseek, …) | octolib `ProviderFactory` |

## When to reach for OctoHub

Use it when **one application uses more than one model**, when **more than
one application uses the same model**, or when you need **stored logs of
every successful call**. If you call a single provider from a single script,
OctoHub is overkill.

The Modal scripts in `llm/modal/` each run a self-hosted vLLM instance for one
model. With OctoHub in front of it, the rest of the stack talks only to OctoHub;
see [09 — Providers](./09-providers.md#local--self-hosted-modal-vllm).

## Architecture in 30 seconds

| Layer | File |
|---|---|
| Startup, routing, request ID, request logging | `src/main.rs` |
| HTTP listener, graceful shutdown | `src/server.rs` |
| Client endpoint handlers | `src/api/handler.rs` |
| Admin endpoint handlers | `src/api/admin.rs` |
| Request and response shapes | `src/api/types.rs` |
| Authentication (client + admin) | `src/auth.rs` |
| Chain replay, provider call, storing the result | `src/proxy/engine.rs` |
| Per-provider concurrency and rate limits | `src/proxy/limiter.rs` |
| Storage trait + DSN factory | `src/storage/mod.rs` |
| Config loading + env overrides | `src/config.rs` |
| Metrics init, recording, scrape endpoint | `src/metrics.rs` |
| Logging init (auto/pretty/json) | `src/logging.rs` |
| Remote-IP detection | `src/http_util.rs` |

OctoHub returns the provider's answer in one response format, whichever
provider served it. It adds auth, logging, rate limits, and provider choice
around the call; it does not rewrite the model's text.
