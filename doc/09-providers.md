# 09 — Providers

OctoHub makes the provider calls through a library,
**[octolib](https://crates.io/crates/octolib)**. octolib decides which provider
names exist and which environment variables hold their API keys.

Chat models can use these provider names: `alibaba`, `amazon`, `anthropic`,
`byteplus`, `cerebras`, `chatgpt`, `cloudflare`, `deepseek`, `featherless`,
`fireworks`, `google-studio`, `google-vertex`, `groq`, `hetzner`, `inception`,
`isoquant`, `local`, `meta`, `minimax`, `moonshot` (or `kimi`), `nvidia`,
`octohub`, `ollama`, `openai`, `opencode-go`, `opencode-zen`, `openrouter`,
`reflection`, `tinker`, `together`, `webwright`, `xai`, `xiaomi`, `zai`. A newer
octolib may have more; the source of truth is `ProviderFactory` in its code. This
page has notes on the most used ones.

## The `provider:model` syntax

Every model that OctoHub dispatches is identified by a string of the
form `provider:model`. Examples:

```
openai:gpt-5
anthropic:claude-sonnet-4-5
ollama:llama3.3:70b-instruct-q5_K_M
minimax:minimax-m2.7
voyage:voyage-4
deepseek:deepseek-v4-pro
```

The provider prefix is the **lowercase** short name that octolib
recognizes. It must contain a literal colon. If the `model` field on an
incoming request has no colon, OctoHub looks it up in the `[models]`
(or `[embedding_models]`) table in `octohub.toml` and picks one of the
providers listed there — see [03 — Configuration](./03-configuration.md#models-and-embedding_models).

## Naming in the config and metrics

The provider name shows up as the `provider` label in metrics, the `provider`
field in stored rows, and the `provider` value in logs: `ollama:llama3.3` gives
you `provider="ollama"`. For completions, metrics and stored rows use octolib's
own name for the provider, so `kimi:…` appears there as `moonshot`.

Upper and lower case don't matter in the `[providers.<name>]` config keys:
`[providers.ollama]` also applies to `Ollama:…`. Use the name exactly as in your
model strings, though; limits under `[providers.moonshot]` don't apply to
`kimi:…`.

## Common providers

What to know about each of the most used providers:

### `openai`

OpenAI's hosted models: GPT-5 family, GPT-4o, o1 / o3 reasoning models,
embeddings (`text-embedding-3-*`), etc.

- API key: `OPENAI_API_KEY` env var.
- **Reasoning models** accept `reasoning_effort` (low/medium/high/xhigh/max).
  If a model doesn't support the level you ask for, it gets one that it does
  support, which can be lower or higher. OctoHub ignores values it doesn't know.

### `anthropic`

Anthropic's Claude models: claude-sonnet-4-5, claude-opus-4-1, etc.

- API key: `ANTHROPIC_API_KEY` env var.
- Anthropic requires a `max_tokens` parameter; if your request has no
  `max_output_tokens`, octolib sends the model's maximum, or 4096 for models that
  are not in its table, such as `claude-opus-4-1`. Set it yourself if you need
  longer answers from those.
- `reasoning_effort` turns on extended thinking for the models that support it;
  the other models ignore it.

### `google-studio` / `google-vertex`

Google's Gemini models. `google-studio` is the Gemini API from Google AI Studio,
with the key in `GOOGLE_STUDIO_API_KEY`. `google-vertex` is Google Cloud Vertex
AI, with a service account file in `GOOGLE_APPLICATION_CREDENTIALS`.

### `ollama`

Open-weight models on Ollama.

- By default this calls **Ollama Cloud** (`https://ollama.com`) with the key in
  `OLLAMA_API_KEY`. For your own Ollama server, set `OLLAMA_API_URL`, for example
  `http://localhost:11434/v1/chat/completions`, or use the `local` provider,
  which calls that address by default.
- The `model` portion can include colons (e.g.
  `ollama:llama3.3:70b-instruct-q5_K_M`) — these are **part of the
  model identifier**, not a `provider:model` separator. OctoHub splits
  on the **first** colon only, when separating the provider from the
  model.
- **Set a concurrency limit** for your own server. Its GPU handles only a few
  requests at a time; without `[providers.ollama].concurrency`, OctoHub passes on
  100 parallel requests just as they come. Set `concurrency = <gpu_parallel>`
  (often 1–8), and OctoHub makes the rest wait — see [03 — Configuration](./03-configuration.md#providersname).

### `voyage`

Voyage AI embedding models (`voyage-3.5`, `voyage-4`, …).

- Use in `[embedding_models]`, not `[models]`. The two tables are
  separate and aliases don't cross.

### `deepseek`

DeepSeek's hosted models, such as `deepseek-v4-pro`.

- Reasoning models: DeepSeek requires that prior chain-of-thought be
  replayed on every turn. Use `previous_completion_id` — see
  [05 — Client API](./05-api-client.md#multi-turn-chains-previous_completion_id).
  Without it, the model loses its thinking between turns.

### `minimax`

MiniMax's hosted models, with the key in `MINIMAX_API_KEY`. The repo's sample
`octohub.toml` uses it as its example; if you don't use MiniMax, replace that
alias with your own.

### `local` / self-hosted (Modal, vLLM)

Any server with an OpenAI-compatible API, such as vLLM on Modal. Set its address
in `LOCAL_API_URL` and, if it needs one, its key in `LOCAL_API_KEY`. Without
`LOCAL_API_URL`, `local` calls Ollama on `localhost:11434`. You set these in the
environment, not in `octohub.toml`.

`LOCAL_API_URL` holds one address. If you run one vLLM instance per model, put a
router in front of them.

### `openrouter` / `groq` / `together` / `fireworks`

Hosted aggregators and inference providers. Each has its own API key variable
(`OPENROUTER_API_KEY`, `GROQ_API_KEY`, `TOGETHER_API_KEY`, `FIREWORKS_API_KEY`)
and its own rate limits.

## Per-provider tuning

The `[providers.<name>]` table in `octohub.toml` has `concurrency` and four rate
windows. All keys optional; unset or `0` = unlimited.

```toml
[providers.ollama]
concurrency = 4     # max 4 in-flight requests to ollama

[providers.openai]
concurrency = 30           # cap below your rate limit
requests_per_minute = 500  # provider RPM
tokens_per_minute = 30000  # provider TPM (actual input+output tokens)
# requests_per_day = 10000 # provider RPD
# tokens_per_day = 2500000 # provider TPD
```

What it does:

- The provider gets at most `concurrency` requests at once from this OctoHub
  process.
- When the limit is reached, further requests **wait** with the client connection
  open until a slot is free. This is intentional: with a 429 instead, clients
  that don't retry would fail. After `provider_queue_timeout_secs` (60 by
  default) a waiting request fails with 503.
- The `octohub_provider_queue_wait_seconds` histogram records how long
  each request waited. The `octohub_provider_permits_available` and
  `octohub_provider_in_flight` gauges (5s poll) show saturation.

What it does **not** do:

- It does not limit single API keys. One client can still take every slot, unless
  you give its key an `owner` with an `owner_concurrency` limit.
- It is per-process, not cluster-wide. If you run multiple OctoHub
  instances, you get `concurrency × instances` total — see
  [08 — Deployment](./08-deployment.md#multiple-instances).
- It does not send a failed request to another provider. That happens only with
  `[server].failover_on_error` or an [ordered alias](#ordered-aliases-routing),
  when the alias has another provider (see below).

### Rate windows (`requests_per_minute`, `tokens_per_minute`, …)

Set these four to your provider's RPM/TPM/RPD/TPD quotas, and OctoHub stops
sending before the provider starts to answer with 429:

- A request counts when it is sent, its tokens after the response, as the
  provider reports them. Completions, embeddings, and evaluations share the same
  windows; media calls count as requests.
- A provider with an exhausted window is **skipped** during model
  resolution when the alias lists other candidates. When every
  candidate is exhausted, the client gets `429` with a `Retry-After`
  header pointing at the soonest window reset — unlike `concurrency`,
  the request is not queued (a day window may be hours away).
- Windows are **fixed** (60s / UTC day), while providers meter rolling
  windows — set values below your real quota for headroom. Counters
  are in-memory: they survive SIGHUP reloads but reset on restart.
- The `octohub_provider_rate_limited_total{provider}` counter tracks
  every skip/rejection.

[`octohub.toml`](../octohub.toml) has commented-out starting values for
Moonshot/Kimi, Z.ai, MiniMax, OpenAI, and Anthropic, with links to each
provider's rate-limit docs. Two provider
quirks worth knowing: Moonshot meters TPM as
`input + max_completion_tokens` (pre-charged, so leave extra headroom),
and Anthropic splits input/output limits (ITPM/OTPM) — set
`tokens_per_minute` to your ITPM.

### Failover and cooldown (`[server]` knobs, both off by default)

- `failover_on_error = true` — when an upstream call fails with a
  **provider-side** error (upstream timeout, connect failure, 401/403 key
  or billing rejection, 404 model gone, 429, 5xx), the request is re-sent
  to the alias's next available provider, and the client doesn't see the
  error. A 400 (context overflow, bad request) never fails over, because every
  provider would reject it the same way. Each
  failover re-sends the full request and is counted in
  `octohub_provider_failovers_total{provider}` (the label names the
  provider that failed).
- `provider_error_cooldown_secs = N` — after **3 consecutive**
  provider-side failures, the provider is the last choice for `N` seconds:
  OctoHub uses it only when no healthy provider of the alias can take the
  request. It is never blocked
  completely, so a model with a single provider keeps working. After the cooldown
  the provider takes requests again as usual, and any success resets the count. State is in-memory (survives SIGHUP, reset on restart).

The two are independent: cooldown works without failover (it shapes
*future* routing) and failover works without cooldown (it saves the
*current* request).

## Picking providers for a model alias

Each alias in `[models]` has a list of `provider:model` strings ("lanes").
For each request, OctoHub starts at a random lane and takes the first
whose provider still has room in its rate windows (see
[rate windows](#rate-windows-requests_per_minute-tokens_per_minute-)).
One exception to the random start: a request continuing a chain
(`previous_completion_id`) prefers the provider that served the
previous turn, so provider-side prompt caches survive multi-turn
sessions. It moves to another lane when that provider's rate windows are
used up, when the provider is on an error cooldown (see
[failover and cooldown](#failover-and-cooldown-server-knobs-both-off-by-default)),
or when the call fails and failover is on. Apart from that, requests don't stick
to a provider, and OctoHub doesn't go through the list in turns.

```toml
[models]
# One model, one provider — simplest case
"minimax-m2.7" = ["minimax:minimax-m2.7"]

# Cheap model: load-balanced across two providers
"fast" = ["openai:gpt-5-nano", "groq:llama-3.1-8b-instant"]

# Two different models under one name
"best" = ["anthropic:claude-opus-4-1", "openai:gpt-5"]
```

By default, if the chosen provider fails, the client gets the error;
OctoHub does not try the next lane. Enable `[server].failover_on_error` to send
the request to the remaining lanes, and `provider_error_cooldown_secs` to use a
provider that keeps failing only as a last resort — see
[failover and cooldown](#failover-and-cooldown-server-knobs-both-off-by-default).

### Ordered aliases (`[routing]`)

An alias can name a primary and its fallbacks instead of spreading load:

```toml
[models]
"mimo-v2.6-flash" = ["xiaomi:mimo-v2.6-flash", "openrouter:xiaomi/mimo-v2.6-flash"]

[routing]
default = "rotate"                 # completion aliases not listed below (the default)

[routing.models]
"mimo-v2.6-flash" = "ordered"
```

For an `ordered` alias:

- A **new** conversation takes the first lane, in list order, that can serve
  it now. Lanes with every `concurrency` slot in use, an exhausted rate
  window, or an error cooldown move behind the rest. When every lane is busy
  the first one still takes the request, and it queues there.
- A **continuing** conversation (`previous_completion_id`) stays on the
  provider that served its last turn, busy or not, because the prompt cache
  lives there. It moves only when that provider's rate windows are exhausted,
  the provider is on an error cooldown, or the call fails.
- A **provider-side** failure (the same set `failover_on_error` reacts to:
  timeout, connect, 401/403, 404, 429, 5xx) re-sends the request to the next
  lane even when `failover_on_error` is off. The conversation then continues
  on that lane. A 400 never fails over.

Every `[routing.models]` key must name a `[models]` or `[media_models]` alias;
with an unknown key or strategy the config fails to load. An ordered media alias
works the same way when it submits a job; once a provider has accepted the job,
OctoHub polls only that provider. `[routing].default` does not apply to media
aliases: one without its own entry keeps rotating.

## Adding a new provider

Providers live in **octolib**, not in OctoHub. Add yours there (in
`ProviderFactory::create_provider`), bump the octolib version in `Cargo.toml`,
and rebuild. OctoHub needs no other change. To let owners bring it as well, list it in
octolib's `src/llm/account.rs`.

Configuration that the new provider needs (API keys, base URLs, etc.)
comes from the environment, not from `octohub.toml`. The config file covers only
OctoHub's own settings, such as auth, logging, metrics, model aliases, and
per-provider limits.

## Quick reference

| Provider | Typical use | Watch out for |
|---|---|---|
| `openai`         | Hosted GPT, embeddings, reasoning | Rate limits — set `[providers.openai].concurrency` |
| `anthropic`      | Hosted Claude                  | `reasoning_effort` works only on models with extended thinking |
| `ollama`         | Open weights, cloud or self-hosted | Set `OLLAMA_API_URL` for your own server, and **always** give that server a `[providers.ollama].concurrency` limit |
| `voyage`         | Hosted embeddings              | Embeddings only — register under `[embedding_models]` |
| `deepseek`       | Reasoning / CoT                | **Use `previous_completion_id`** to preserve thinking across turns |
| `minimax`        | Hosted MiniMax; the example in the sample config | Replace the alias if you don't use MiniMax |
| `local`          | Self-hosted on Modal/your HW   | Set `LOCAL_API_URL` and `LOCAL_API_KEY` in the environment, not in `octohub.toml` |
| `openrouter`     | Multi-model aggregator         | Check octolib for the exact provider string |
| `groq`           | Fast Llama inference           | Watch the rate limits |
