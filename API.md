# OctoHub API Reference

Base URL: `http://127.0.0.1:8080` (configurable via `octohub.toml`)

## Authentication

OctoHub has two independent authentication layers. The master `api_key` setting in `octohub.toml` does not enable or disable client authentication.

All client endpoints, including the WebSocket handshake and every completion message, require an active client API key from the database even when no master key is configured.

### Client endpoints (`/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`)

Authenticated with a **client API key** issued via the admin API. Pass it as a Bearer token:

```
Authorization: Bearer <client-api-key>
```

### Admin endpoints (`/v1/admin/*`)

Authenticated with the **master key** set in `octohub.toml` (`api_key`):

```
Authorization: Bearer <master-key>
```

All requests to admin endpoints without a valid master key return `401 Unauthorized`. Admin endpoints are unavailable when no master key is configured.

---

## Error Format

All errors return JSON:

```json
{
  "error": {
    "message": "Description of what went wrong",
    "type": "invalid_request_error"
  }
}
```

---

## Client Endpoints

OctoHub exposes two completion APIs. Use whichever fits your client:

| Endpoint | Style | Best for |
|---|---|---|
| `POST /v1/completions` | **OctoHub Responses API** | Octomind and native OctoHub clients. Multi-turn chains, reasoning replay, richer output shape. |
| `GET /v1/completions` | **WebSocket upgrade (HTTP/1.1)** | Machine clients reusing a connection for sequential, buffered native completions. |
| `POST /v1/chat/completions` | **Classic OpenAI Chat Completions** | Any OpenAI-compatible SDK or tool (LangChain, LiteLLM, curl with `openai` libs, etc.). Drop-in replacement. |
| `POST /v1/embeddings` | OpenAI-compatible | Embedding clients. |

Native completions (HTTP or WebSocket) and classic chat share the **same proxy engine** and **`completions` table**, authorization, metrics, and logging; their wire formats and transports differ.

> **Note:** `POST /v1/chat/completions` supports `"stream": true` as buffered SSE: the upstream call completes before text and indexed tool-call deltas are emitted. This does not provide upstream token streaming or earlier first-token delivery. Set `"stream_options": {"include_usage": true}` to receive a final usage-only chunk with empty `choices` before `[DONE]`; other chunks have `usage: null` when requested.

---

### GET /v1/completions — WebSocket

An authenticated HTTP/1.1 WebSocket upgrade on the native completion route. `POST /v1/completions` is unchanged. Send `Authorization: Bearer <client-api-key>` in the handshake; this is a machine-to-machine endpoint, not a browser endpoint. Any `Origin` header is rejected with HTTP `403`. Invalid or malformed upgrade requests are checked before authentication and rejected with HTTP `400`; a valid handshake without a bearer token returns HTTP `401`.

Send each request as one JSON **text message** using the existing `CreateCompletionRequest` schema below, without an additional request envelope:

```json
{"model":"my-model","input":"Say hi"}
```

Each request receives one final text message with this envelope (shown as JSONC):

```jsonc
{
  "status": 200,
  "headers": {
    "content-type": "application/json",
    "x-request-id": "01JAZ6Y6D6YAW9W7G9NRJHY7GK"
  },
  "body": { /* existing completion response JSON object */ }
}
```

`status` is `200` on success or the existing HTTP error status on failure; `body` is the existing response or error JSON **object**, not an encoded JSON string. Header names are lowercase and their values are strings. Each reply gets a fresh ULID `x-request-id`; a valid client-supplied `X-Request-Id` is used only for the HTTP handshake, not completion messages. Existing errors and discriminators, including `error.type = "modality_not_supported"`, are preserved. A rate-window `429` carries the existing `Retry-After` as `headers["retry-after"]` when supplied by the shared handler.

- **One in-flight request per connection:** wait for the final reply before sending the next request. Pipelining closes the connection with `1008`; there is no application request backlog.
- **Transport limits:** incoming frames and complete request messages are capped at **16 MiB** (`1009` on overflow). Each single outgoing **serialized envelope**, including status, headers, and body, is capped at **64 MiB**; exceeding it closes with `1009`. Binary messages are rejected with `1003`; malformed protocol frames close with `1002`. Native WebSocket Ping/Pong remains supported while a completion is pending.
- **Buffered, not token-streaming:** the engine completes before the single reply is sent. WebSocket transport does not provide upstream token streaming or promise faster completion or first-token delivery.
- **Live authorization and routing:** the client key is authenticated at the handshake and again for every request message. Revocation and model/owner edits apply to subsequent messages. Each request takes a fresh configuration snapshot. Handshake `X-Model-Purpose`, `X-Title`, `HTTP-Referer`, and `X-OpenRouter-Categories` are carried into each request.
- **Bounds and shutdown:** Acceptance through first headers (including protocol detection), every HTTP/1 request's header reads, handshake authentication, HTTP upgrade completion (`OnUpgrade`), and transport send/flush/close operations each have fixed **10-second** bounds, not new configuration knobs. Listener/header bounds apply to ordinary HTTP routes too, not to bodies or handler duration. These are not completion deadlines. The existing `server.shutdown_timeout_secs` controls draining: idle sockets close with `1001`; busy requests may finish within the drain bound, then close with `1001`. No new requests are accepted during drain; overdue work is aborted.
- **Disconnect:** closing the socket cancels the local request future and releases its permits. It cannot roll back an already-issued provider call or a running blocking database write.

The upgrade is observed as a separate `GET` handshake. Each completion message uses the shared completion engine, error handling, metrics, and request tracing as `POST /v1/completions`; see [client transport details](doc/05-api-client.md#get-v1completions--websocket) and [observability](doc/07-observability.md#websocket-completions).

---

### POST /v1/completions

OctoHub's native Responses API. Supports multi-turn conversation chains, reasoning-block replay, and a richer output structure. Used by Octomind.

#### Request

```json
{
  "model": "string",
  "input": "string | InputItem[]",
  "instructions": "string | null",
  "previous_completion_id": "string | null",
  "max_output_tokens": 0,
  "tools": "ToolDefinition[] | null"
}
```

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | string | ✅ | — | Model identifier. Use `"provider:model"` format (e.g. `"openai:gpt-4o"`), a mapped name from config, or `"auto"` when the deployment configures the virtual auto model (see below). |
| `input` | string \| array | ✅ | — | Input content. A plain string becomes a user message. An array allows typed items (see below). |
| `instructions` | string | — | `null` | System instructions prepended to the conversation. |
| `previous_completion_id` | string | — | `null` | Chain to a previous completion for multi-turn conversations. OctoHub reconstructs the full history automatically. |
| `temperature`, `top_p` | float | — | — | deprecated: accepted and ignored; the model's default sampling applies. |
| `max_output_tokens` | integer | — | `0` | Maximum tokens in the response. `0` = provider default. |
| `cache_prewarm` | bool | — | `false` | Refresh the prompt cache of the lane serving this chain without generating output. Goes only to the provider that served `previous_completion_id` (no rotation, no failover). That provider makes a cache-only call when it has a keepalive policy for the model (Anthropic); the completion is stored and billed like any other. Any other lane gets an empty reply with zero usage and `cost: 0`, no upstream call, nothing stored. |
| `tools` | array | — | `null` | Function definitions for tool/function calling. |

#### The virtual `auto` model

When the server config has an `[auto]` section, `"model": "auto"` routes by **purpose** instead of naming a model. The client says *where the call comes from* via the `X-Model-Purpose` header — any string you like; purposes are yours to invent per deployment (Octomind sends `main`, `compression`, and `supervisor-gate` / `supervisor-condense` / `supervisor-distill` / `supervisor-recall`). The proxy rewrites `auto` to a real `[models]` alias before ordinary routing.

**Purposes are hierarchical, split on `-`.** Within a map, `supervisor-gate` is looked up as `supervisor-gate` → `supervisor` → `default`, most specific first. That means one `supervisor` entry covers every `supervisor-*` purpose until you pin a specific one — you define exactly as many rows as you have opinions:

```toml
[auto]
default = "workhorse"            # everything, unless something below says otherwise
compression = "cheap"            # exact purpose match
supervisor = "judge"             # covers supervisor-gate, supervisor-recall, supervisor-anything
# "supervisor-gate" = "strict"   # uncomment to carve just the gate out of the family
```

The full resolution order (first usable entry wins; an entry pointing at a model no longer in `[models]` is skipped):

1. the key owner's stored map (`PUT /v1/admin/owners/:owner/auto`), walked `purpose` → dash-stripped prefixes → `default`
2. the `[auto]` config floor, walked the same way

The owner's whole chain runs before the config's — an owner who stored only `default` gets it for every purpose, beating even an exact-purpose config entry, because "use this for everything" is what storing only a default means. A missing or unknown purpose header just falls to the defaults; a typo degrades, never fails.

Key `allowed_models` is enforced on **both** the as-sent `"auto"` and the resolved alias, so `auto` never grants access the key's roster doesn't. Stored completions keep `input_model = "auto"` with the real `resolved_model`, and metrics/health record the resolved model — `auto` is invisible downstream of resolution.

`POST /v1/evaluations` takes `"model": "auto"` too, through one reserved purpose: `evaluation`, whose value is an `[evaluation_models]` alias (checked at load). The chain is the owner's `evaluation` entry, then the config's — no header, no dash hierarchy and no `default`, since `default` names a chat model. No `evaluation` entry anywhere is a 400.

```bash
curl http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer sk-..." \
  -H "X-Model-Purpose: compression" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "input": "Summarize: ..."}'
```

Applies to `/v1/chat/completions` identically. Embeddings do not support `auto`.

#### Input Items

When `input` is an array, each element is a tagged object:

**Message:**
```json
{"type": "message", "role": "user", "content": "What is Rust?"}
```

**Function call output** (tool result, requires `previous_completion_id`):
```json
{"type": "function_call_output", "call_id": "call_abc123", "output": "72°F sunny"}
```

#### Tool Definition

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get weather for a location",
  "parameters": {
    "type": "object",
    "properties": {
      "location": {"type": "string"}
    }
  }
}
```

#### Response

```json
{
  "id": "cmpl_<uuid>",
  "object": "completion",
  "output": [OutputItem],
  "usage": Usage,
  "created_at": 1700000000
}
```

#### Output Items

**Message:**
```json
{
  "type": "message",
  "id": "msg_<uuid>",
  "role": "assistant",
  "content": [
    {"type": "output_text", "text": "Hello!"}
  ]
}
```

**Function call:**
```json
{
  "type": "function_call",
  "id": "fc_<uuid>",
  "call_id": "call_abc123",
  "name": "get_weather",
  "arguments": "{\"location\":\"NYC\"}"
}
```

#### Usage

```json
{
  "input_tokens": 10,
  "output_tokens": 5,
  "total_tokens": 15,
  "cache_read_tokens": null,
  "cache_write_tokens": null,
  "cost": 0.0001,
  "request_time_ms": 500
}
```

`cache_read_tokens`, `cache_write_tokens`, `cost`, and `request_time_ms` are omitted when `null`.

#### Examples

##### Simple text completion

```bash
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "input": "Explain Rust in one sentence."
  }'
```

##### With system instructions

```bash
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "input": "What should I learn first?",
    "instructions": "You are a programming tutor. Be concise."
  }'
```

##### Multi-turn conversation

```bash
# First turn
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "input": "What is the capital of France?"
  }'
# Response: {"id": "cmpl_abc123", ...}

# Second turn — chains automatically
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "input": "And what is its population?",
    "previous_completion_id": "cmpl_abc123"
  }'
```

##### Function calling

```bash
# Step 1: Ask with tools
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "input": "What is the weather in NYC?",
    "tools": [
      {
        "type": "function",
        "name": "get_weather",
        "description": "Get current weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          },
          "required": ["location"]
        }
      }
    ]
  }'
# Response includes: {"type": "function_call", "call_id": "call_xyz", "name": "get_weather", ...}

# Step 2: Send tool result back
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "input": [
      {"type": "function_call_output", "call_id": "call_xyz", "output": "72°F, sunny"}
    ],
    "previous_completion_id": "cmpl_from_step1"
  }'
```

##### Using a mapped model name

With this config:
```toml
[models]
"my-model" = ["openai:gpt-4o", "anthropic:claude-sonnet-4-20250514"]
```

```bash
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-model",
    "input": "Hello!"
  }'
```

OctoHub randomly picks one provider from the list for load balancing.

---

### POST /v1/chat/completions

Classic OpenAI Chat Completions API. Compatible with any OpenAI-compatible client or SDK. Internally converts to the same engine call as `/v1/completions` — all completions are stored in the DB with the same `id`, auth key, tokens, and provider metadata.

#### Request

```json
{
  "model": "string",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": null,
  "stream": false,
  "tools": null,
  "tool_choice": null
}
```

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | string | ✅ | — | Model identifier — same as `/v1/completions`. |
| `messages` | array | ✅ | — | Conversation history. Roles: `system`, `user`, `assistant`, `tool`. |
| `temperature`, `top_p` | float | — | — | deprecated: accepted and ignored; the model's default sampling applies. |
| `max_tokens` | integer | — | provider default | Maximum output tokens. |
| `stream` | bool | — | `false` | Emit buffered SSE text/tool-call deltas; upstream completes first. |
| `stream_options` | object | — | `null` | `include_usage: true` adds a final usage-only chunk before `[DONE]`; only applies with `stream: true`. |
| `tools` | array | — | `null` | Classic tool definitions (nested `function` object). |
| `tool_choice` | any | — | `null` | Accepted and ignored — provider decides. |

**Message conversion rules:**
- `role=system` messages → `instructions` (concatenated with newline if multiple)
- `role=tool` messages → `function_call_output` (keyed by `tool_call_id`)
- `role=assistant` with `tool_calls` → one `function_call` input item per call
- All other messages → `message` input items (content string or parts preserved)

#### Response

Standard OpenAI Chat Completions response shape:

```json
{
  "id": "cmpl_01JXXXXXXXXXX",
  "object": "chat.completion",
  "created": 1749300000,
  "model": "openai:gpt-4o",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I help?",
        "tool_calls": null
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 8,
    "total_tokens": 18
  }
}
```

- `id` is the same ULID-based completion ID stored in the DB — use it to look up the record via the admin API
- `finish_reason` is always a string; falls back to `"stop"` when the upstream doesn't report one
- Tool call responses: `choices[0].message.content` is `null`, `tool_calls` is populated
- Reasoning blocks from thinking models are **not** surfaced in the classic response (invisible to classic clients)

#### Examples

##### Using the Python openai SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="<client-api-key>",
)

response = client.chat.completions.create(
    model="openai:gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain Rust in one sentence."},
    ],
)
print(response.choices[0].message.content)
```

##### Using curl

```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "messages": [
      {"role": "system", "content": "Be concise."},
      {"role": "user", "content": "What is Rust?"}
    ]
  }'
```

##### Tool calling

```bash
# Step 1: ask with tools
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "messages": [{"role": "user", "content": "What is the weather in NYC?"}],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get current weather",
          "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"]
          }
        }
      }
    ]
  }'
# Response: choices[0].message.tool_calls[0] = {id, type, function: {name, arguments}}

# Step 2: send result back
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:gpt-4o",
    "messages": [
      {"role": "user", "content": "What is the weather in NYC?"},
      {"role": "assistant", "tool_calls": [{"id": "call_xyz", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\":\"NYC\"}"}}]},
      {"role": "tool", "tool_call_id": "call_xyz", "content": "72°F, sunny"}
    ]
  }'
```

---

### POST /v1/embeddings

Generate vector embeddings for text input.

#### Request

```json
{
  "model": "string",
  "input": "string | string[]"
}
```

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | string | ✅ | — | Model identifier. Use `"provider:model"` format (e.g. `"voyage:voyage-3.5"`) or a mapped name from config. |
| `input` | string \| string[] | ✅ | — | Text(s) to embed. A single string or an array of strings. |

#### Response

Returns the embedding vector(s) directly:

**Single input:**
```json
[0.0023, -0.0091, 0.0234, ...]
```

**Batch input:**
```json
[
  [0.0023, -0.0091, ...],
  [0.0156, 0.0089, ...],
  [0.0034, -0.0123, ...]
]
```

#### Examples

##### Single text

```bash
curl -X POST http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voyage:voyage-3.5",
    "input": "The quick brown fox jumps over the lazy dog."
  }'
```

##### Batch embedding

```bash
curl -X POST http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai:text-embedding-3-small",
    "input": [
      "First document to embed",
      "Second document to embed",
      "Third document to embed"
    ]
  }'
```

##### Using a mapped embedding model

With this config:
```toml
[embedding_models]
"my-embeddings" = ["voyage:voyage-3.5"]
```

```bash
curl -X POST http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-embeddings",
    "input": "Embed this text"
  }'
```

---

### POST /v1/evaluations

Evaluate typed questions against one state and get calibrated answers. This is octolib's evaluation surface (TypeSafe's Jev, directly or through Cloudflare AI Gateway): no generated text, one answer per question with probabilities your code can branch on.

#### Request

```json
{
  "model": "string",
  "state": "string | object | array",
  "questions": { "<id>": { "type": "noul | choice | score", "instructions": "string", "criteria": "..." } }
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | ✅ | Alias from `[evaluation_models]`, `"provider:model"` (`typesafe:jev-latest`, `cloudflare:typesafe/jev`), or `"auto"` (resolved through `[auto].evaluation`). |
| `state` | string \| object \| array | ✅ | What every question is evaluated against. Keep it within the model's 32k-token context. |
| `questions` | map | ✅ | Question ids you choose; answers come back under the same ids. |

Question types: `noul` (yes/no; optional `criteria: {"true": "...", "false": "..."}`), `choice` (`criteria` maps each option to a description or `null`; at least two), `score` (`criteria` is an ordered list of at least two level descriptions).

#### Response

```json
{
  "id": "eval_9f1c...",
  "model": "jev-1.13.0",
  "answers": {
    "is_urgent": { "type": "noul", "noul": 0.95 },
    "department": { "type": "choice", "choice": "billing", "probabilities": { "billing": 0.88, "technical": 0.12 }, "confidence": 0.82 },
    "frustration": { "type": "score", "score": 1.03, "legend": { "0": "Calm", "1": "Frustrated", "2": "Very angry" }, "probabilities": { "0": 0.0, "1": 0.97, "2": 0.03 }, "confidence": 0.95 }
  },
  "usage": { "input_tokens": 414, "output_tokens": 73, "cost": 0.000017388 }
}
```

`model` is the versioned model that answered. `usage.cost` is octolib's published rate for the provider ($0.042 per 1M input tokens, output free for Jev); it is absent when the rate is unknown.

#### Example

```bash
curl -X POST http://127.0.0.1:8080/v1/evaluations \
  -H "Authorization: Bearer <client-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "jev",
    "state": "Help! My payouts have been failing for 3 days.",
    "questions": {
      "is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
      "department": {"type": "choice", "instructions": "Which team should handle this?",
                     "criteria": {"billing": "Payments, refunds", "technical": "Bugs, outages"}},
      "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                      "criteria": ["Calm", "Frustrated", "Very angry"]}
    }
  }'
```

Errors follow the completion rules: a 403 means the model is not in the key's `allowed_models`; a 400 is a request the provider or octolib rejected; a 429 carries `Retry-After` when every candidate is rate-limited upstream or locally.

---

### GET /health

Health check endpoint. No authentication required.

#### Response

```json
{"status": "ok"}
```

```bash
curl http://127.0.0.1:8080/health
```

---

### Media

`POST /v1/images/generations`, `POST /v1/videos`, `POST /v1/audio/speech`,
`POST /v1/audio/transcriptions`, `GET /v1/media/{id}`,
`POST /v1/media/{id}/cancel`, `GET /v1/media/models`.

Client-key auth, `[media_models]` aliases, and the same `allowed_models`
allow-list and owner budget as the endpoints above. All bodies are JSON — never
`multipart/form-data`; binary inputs are `{"type":"url"|"base64", …}` objects.

```bash
curl -sX POST http://127.0.0.1:8080/v1/images/generations \
  -H "Authorization: Bearer <client-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"flux","prompt":"a red panda astronaut","count":2,"size":"1024x1024"}'
```

Long jobs answer `202 Accepted` with a job id; poll `GET /v1/media/{id}` until
`status` is terminal. A `202` is not an error — the work is live and resumable.

Every response carries `usage.cost` and `usage.cost_source`
(`provider` | `estimate` | `unavailable`). Unpriced requests record `null`,
never `0`.

Raw media records are readable from the admin API at `GET /v1/admin/media`,
with the same filters and envelope as `/v1/admin/completions`.

Full contract: [doc/11-media.md](doc/11-media.md).

## Admin Endpoints

All admin endpoints require the master key from `octohub.toml`:

```
Authorization: Bearer <master-key>
```

---

### POST /v1/admin/keys

Create a new client API key. A key with an expiry is returned once as an opaque bearer. The database clock governs expiry for each HTTP request, each message on open WebSockets, and paid calls that waited for admission. A provider request already submitted can finish after expiry.

#### Request

```json
{
  "name": "string",
  "allowed_models": ["string"],
  "owner": "string",
  "owner_concurrency": 10
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | ✅ | Human-readable label for this key (e.g. `"mobile-app"`, `"ci-pipeline"`). |
| `expires_at` | integer | — | Exclusive Unix timestamp in seconds, in the future at issuance. Omit for ordinary persistent keys. |
| `allowed_models` | string[] | — | Whitelist of `model` values this key may request. Match is exact against the `model` field as sent — either an alias from `[models]`/`[embedding_models]` or a raw `provider:model` string. Omit the field for an unrestricted key. Requests to a non-allowed model return `403 Forbidden`. |
| `owner` | string | — | Opaque grouping label (e.g. the tenant/account id in YOUR system). All keys sharing an owner share one in-flight request budget — see `owner_concurrency`. Omit for an ungrouped key. |
| `owner_concurrency` | int | — | Max in-flight requests (completions + embeddings together) shared by ALL keys with this `owner`. A saturated budget queues a request up to 30s, then returns `429 Too Many Requests`. Omit or `0` = unlimited. |

#### Response `201 Created`

```json
{
  "id": 1,
  "name": "mobile-app",
  "key": "abc123...xyz",
  "key_hint": "...xyz",
  "status": "active",
  "allowed_models": ["gpt", "openai:gpt-4o"],
  "owner": "acct-42",
  "owner_concurrency": 10,
  "created_at": 1700000000
}
```

> **Important**: The `key` field is only returned on creation. Store it securely — it cannot be retrieved again.

| Field | Description |
|---|---|
| `id` | Numeric key ID. Used in admin queries to filter by key. |
| `name` | Label as provided. |
| `key` | Full 43-character base64url key. Only shown once. |
| `key_hint` | Last 4 characters prefixed with `...` for identification. |
| `status` | `"active"` or `"revoked"`. |
| `allowed_models` | The model whitelist as configured. `null` means unrestricted. |
| `owner` | Grouping label for the shared concurrency budget. `null` means ungrouped. |
| `owner_concurrency` | Shared in-flight budget for all keys of this owner. `null`/`0` means unlimited. |
| `created_at` | Unix timestamp. |

#### Examples

```bash
# Unrestricted key — may call any model
curl -X POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer <master-key>" \
  -H "Content-Type: application/json" \
  -d '{"name": "mobile-app"}'

# Restricted key — limited to two models
curl -X POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer <master-key>" \
  -H "Content-Type: application/json" \
  -d '{"name": "ci-pipeline", "allowed_models": ["gpt", "anthropic:claude-haiku-4-5"]}'
```

---

### GET /v1/admin/status

Per-model health, **observed from real traffic**. The gateway sees every call and
every failure, so status is measured rather than probed — no synthetic requests
are ever sent, and nothing is billed to produce it.

A model appears only once it has actually been called. Models absent from
`models` have had no traffic: treat them as unknown rather than assuming health.

Health is held in memory, so a restart correctly resets every model to "no
observations yet" instead of serving a verdict from before the process (or the
upstream) changed.

| Status     | Meaning                                                    |
| ---------- | ---------------------------------------------------------- |
| `up`       | last call succeeded, within the latency budget              |
| `degraded` | last call succeeded but took >8s, **or** 1 failure in a row |
| `down`     | 2+ consecutive failures — one blip is never an outage       |

Any success clears the failure streak immediately.

#### Response `200 OK`

```json
{
  "observed_at": 1700002000,
  "models": [
    {
      "model": "deepseek-v4-flash",
      "provider": "ollama",
      "status": "up",
      "consecutive_failures": 0,
      "last_latency_ms": 412,
      "last_ok_at": 1700001990,
      "last_error_at": 0,
      "last_error": "",
      "ok_total": 1284,
      "error_total": 3
    },
    {
      "model": "kimi-k3",
      "provider": "moonshot",
      "status": "down",
      "consecutive_failures": 2,
      "last_latency_ms": 0,
      "last_ok_at": 1700000100,
      "last_error_at": 1700001980,
      "last_error": "error",
      "ok_total": 40,
      "error_total": 2
    }
  ]
}
```

#### Example

```bash
curl http://127.0.0.1:8080/v1/admin/status \
  -H "Authorization: Bearer <master-key>"
```

---

### GET /v1/admin/keys

List all API keys. The full key value is never returned — only the hint.

#### Response `200 OK`

```json
{
  "data": [
    {
      "id": 1,
      "name": "mobile-app",
      "key_hint": "...xyz",
      "status": "active",
      "allowed_models": null,
      "created_at": 1700000000
    },
    {
      "id": 2,
      "name": "ci-pipeline",
      "key_hint": "...abc",
      "status": "revoked",
      "allowed_models": ["gpt", "anthropic:claude-haiku-4-5"],
      "created_at": 1700001000
    }
  ]
}
```

#### Example

```bash
curl http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer <master-key>"
```

---

### GET /v1/admin/keys/:id

Get a single API key by its numeric ID.

#### Response `200 OK`

```json
{
  "id": 1,
  "name": "mobile-app",
  "key_hint": "...xyz",
  "status": "active",
  "allowed_models": null,
  "created_at": 1700000000
}
```

Returns `404` if the key does not exist.

#### Example

```bash
curl http://127.0.0.1:8080/v1/admin/keys/1 \
  -H "Authorization: Bearer <master-key>"
```

---

### POST /v1/admin/keys/:id/revoke

Revoke an API key. Revoked keys are rejected on all client endpoints immediately. Keys cannot be deleted — only revoked — because usage records are linked to the key ID.

#### Response `200 OK`

```json
{"status": "revoked"}
```

Returns `404` if the key does not exist.

#### Example

```bash
curl -X POST http://127.0.0.1:8080/v1/admin/keys/1/revoke \
  -H "Authorization: Bearer <master-key>"
```

---

### POST /v1/admin/keys/:id/models

Replace an active key's `allowed_models` list **in place** — the key value stays valid, so deployed credentials keep working while their model access changes. Absent/`null` = unrestricted.

```bash
curl -X POST http://127.0.0.1:8080/v1/admin/keys/1/models \
  -H "Authorization: Bearer <master-key>" \
  -H "Content-Type: application/json" \
  -d '{"allowed_models": ["gpt", "voyage-4"]}'
```

Returns `200 {"status": "updated"}`, or `404` if the key does not exist or is not active.

---

### POST /v1/admin/keys/:id/owner

Replace an active key's `owner` grouping and shared `owner_concurrency` budget **in place** (same contract as `/models`). Set this identically on every key of a tenant so all of them drain one budget — minting more keys never widens concurrency.

```bash
curl -X POST http://127.0.0.1:8080/v1/admin/keys/1/owner \
  -H "Authorization: Bearer <master-key>" \
  -H "Content-Type: application/json" \
  -d '{"owner": "acct-42", "owner_concurrency": 10}'
```

Returns `200 {"status": "updated"}`, or `404` if the key does not exist or is not active. Absent/`null` owner ungroups the key; absent/`null`/`0` concurrency means unlimited. A capacity change applies to new requests immediately (requests already in flight drain on the old budget).

---

### GET /v1/admin/owners/:owner/auto

The owner's stored purpose→alias override map for the virtual `auto` model. `"map": null` = no override; the `[auto]` config floor applies.

```bash
curl http://127.0.0.1:8080/v1/admin/owners/acct-42/auto \
  -H "Authorization: Bearer <master-key>"
# {"owner": "acct-42", "map": {"default": "glm", "compression": "cheap"}}
```

---

### PUT /v1/admin/owners/:owner/auto

Replace the owner's auto map. `"map": null` (or an empty object) clears the override. Values must be non-empty and must not be `"auto"`; they are **not** validated against the live `[models]` table — the operator's control plane owns that roster, and the resolver skips entries that have gone stale, falling through to the config floor.

```bash
curl -X PUT http://127.0.0.1:8080/v1/admin/owners/acct-42/auto \
  -H "Authorization: Bearer <master-key>" \
  -H "Content-Type: application/json" \
  -d '{"map": {"default": "glm", "compression": "cheap"}}'
```

Returns `200 {"status": "updated", "owner": "acct-42"}`.

---

### GET /v1/admin/usage

Aggregated usage statistics. Optionally grouped by time bucket and filtered by key.

#### Query Parameters

| Parameter | Type | Description |
|---|---|---|
| `key_id` | string | Comma-separated key IDs to filter by (e.g. `key_id=1,3`). Omit for all keys. |
| `bucket` | string | Time grouping: `hour`, `day`, `week`, `month`. Omit for a single total row per key. |
| `since` | integer | Unix timestamp — only include records after this time. |
| `until` | integer | Unix timestamp — only include records before this time. |

#### Response `200 OK`

```json
{
  "data": [
    {
      "period": 1700000000,
      "key_id": 1,
      "key_name": "mobile-app",
      "completions_count": 42,
      "embeddings_count": 10,
      "total_input_tokens": 8500,
      "total_output_tokens": 3200
    }
  ]
}
```

| Field | Description |
|---|---|
| `period` | Start of the time bucket as unix timestamp. `null` when no bucket is specified (total). |
| `key_id` | API key ID. |
| `key_name` | API key name at time of query. |
| `completions_count` | Number of completion requests in this period. |
| `embeddings_count` | Number of embedding requests in this period. |
| `total_input_tokens` | Sum of input tokens across all requests. |
| `total_output_tokens` | Sum of output tokens across completion requests. |

#### Examples

```bash
# Total usage across all keys
curl "http://127.0.0.1:8080/v1/admin/usage" \
  -H "Authorization: Bearer <master-key>"

# Daily breakdown for key 1 in the last week
curl "http://127.0.0.1:8080/v1/admin/usage?key_id=1&bucket=day&since=1699395200" \
  -H "Authorization: Bearer <master-key>"

# Hourly breakdown for keys 1 and 3
curl "http://127.0.0.1:8080/v1/admin/usage?key_id=1,3&bucket=hour" \
  -H "Authorization: Bearer <master-key>"
```

---

### GET /v1/admin/completions

List raw completion records with full input/output.

#### Query Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `key_id` | string | all | Comma-separated key IDs to filter by. |
| `since` | integer | — | Unix timestamp lower bound. |
| `until` | integer | — | Unix timestamp upper bound. |
| `limit` | integer | `100` | Max records to return. |
| `offset` | integer | `0` | Pagination offset. |

#### Response `200 OK`

```json
{
  "data": [
    {
      "id": "cmpl_<uuid>",
      "api_key_id": 1,
      "session_id": "<uuid>",
      "input_model": "my-model",
      "resolved_model": "gpt-4o",
      "provider": "openai",
      "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "cost": 0.0001,
        "request_time_ms": 320
      },
      "input": [...],
      "output": [...],
      "created_at": 1700000000
    }
  ]
}
```

#### Example

```bash
# Last 50 completions for key 2
curl "http://127.0.0.1:8080/v1/admin/completions?key_id=2&limit=50" \
  -H "Authorization: Bearer <master-key>"
```

---

### GET /v1/admin/embeddings

List raw embedding records.

#### Query Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `key_id` | string | all | Comma-separated key IDs to filter by. |
| `since` | integer | — | Unix timestamp lower bound. |
| `until` | integer | — | Unix timestamp upper bound. |
| `limit` | integer | `100` | Max records to return. |
| `offset` | integer | `0` | Pagination offset. |

#### Response `200 OK`

```json
{
  "data": [
    {
      "id": "emb_<uuid>",
      "api_key_id": 1,
      "input_model": "my-embeddings",
      "resolved_model": "voyage-3.5",
      "provider": "voyage",
      "usage": {
        "input_tokens": 8,
        "total_tokens": 8,
        "request_time_ms": 120
      },
      "input": ["text to embed"],
      "created_at": 1700000000
    }
  ]
}
```

#### Example

```bash
curl "http://127.0.0.1:8080/v1/admin/embeddings?key_id=1&limit=20&offset=40" \
  -H "Authorization: Bearer <master-key>"
```

---

## Per-Provider Concurrency

Each model alias resolves to a real upstream provider (`ollama`, `openai`, `anthropic`, ...). OctoHub can cap the number of in-flight requests it forwards to each provider. Configure in `octohub.toml`:

```toml
[providers.ollama]
concurrency = 4

[providers.openai]
concurrency = 32
```

Provider names are case-insensitive. Omit a provider to leave it unlimited.

When a provider is at its limit, additional requests **queue inside the OctoHub process** — the client's HTTP connection stays open and blocks until a slot frees up. This is intentional throttling, not an error; clients see it as a longer-than-usual response, never a `429`. The default HTTP/1 keep-alive is disabled at the server, so no stale pooled connection lingers across the wait.

The limiter is process-local. It tracks completions and embeddings together (both flow through the same provider connection).

---

## Supported Providers

### Completions (`/v1/completions`)

Use `"provider:model"` format. Available providers depend on octolib configuration and environment variables (API keys).

| Provider | Format Example |
|---|---|
| OpenAI | `openai:gpt-4o` |
| Anthropic | `anthropic:claude-sonnet-4-20250514` |
| Google | `google:gemini-2.0-flash` |
| DeepSeek | `deepseek:deepseek-chat` |
| MiniMax | `minimax:minimax-m2.7` |
| Ollama | `ollama:llama3` |
| OpenRouter | `openrouter:meta-llama/llama-3-70b` |

### Embeddings (`/v1/embeddings`)

| Provider | Format Example |
|---|---|
| Voyage | `voyage:voyage-3.5` |
| OpenAI | `openai:text-embedding-3-small` |
| Jina | `jina:jina-embeddings-v3` |
| Google | `google:gemini-embedding-001` |
| OpenRouter | `openrouter:openai/text-embedding-3-small` |

### Evaluations (`/v1/evaluations`)

| Provider | Format Example | Notes |
|---|---|---|
| TypeSafe | `typesafe:jev-latest` | `TYPESAFE_API_KEY`; also `jev-preview` and versioned ids such as `jev-1.13.0` |
| Cloudflare AI Gateway | `cloudflare:typesafe/jev` | `CLOUDFLARE_API_KEY` + `CLOUDFLARE_ACCOUNT_ID`; billed from prepaid gateway credits |

---

## Quick Start

```bash
# 1. Start the server (api_key must be set in octohub.toml)
./octohub

# 2. Create a client API key
curl -X POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer <master-key>" \
  -H "Content-Type: application/json" \
  -d '{"name": "my-app"}'
# → {"id": 1, "key": "abc...xyz", ...}  ← save this key!

# 3. Use the client key for completions
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer abc...xyz" \
  -H "Content-Type: application/json" \
  -d '{"model": "openai:gpt-4o", "input": "Hello!"}'

# 4. Check usage
curl "http://127.0.0.1:8080/v1/admin/usage?key_id=1&bucket=day" \
  -H "Authorization: Bearer <master-key>"
```

---

## Error Responses

All errors follow this format:

```json
{
  "error": {
    "message": "Description of what went wrong",
    "type": "invalid_request_error"
  }
}
```

| HTTP Status | Meaning |
|---|---|
| `400` | Bad request (missing/invalid fields, bad model name) |
| `401` | Missing or invalid API key |
| `403` | The API key is not permitted to use the requested model (see `allowed_models`) |
| `404` | Unknown endpoint |
| `413` | Request body over 16 MiB — rejected before any upstream call, since the stored completion could not hold it. Media create routes allow one source at `media.max_source_bytes` after base64 (+1 MiB): 28 MiB at the default |
| `429` | The key's shared `owner` concurrency budget stayed saturated for the 30s queue window — reduce parallelism and retry |
| `500` | Internal error (provider failure, storage error) |
