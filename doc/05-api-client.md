# 05 — Client API

These are the endpoints your applications call. Every one except `GET /health`
needs a **client** API key; [04 — Authentication](./04-authentication.md) shows
how to create one.

Sources: [`src/api/handler.rs`](../src/api/handler.rs),
[`src/api/types.rs`](../src/api/types.rs),
[`src/proxy/engine.rs`](../src/proxy/engine.rs).

## Endpoints

| Method | Path | Style | Handler | Auth |
|---|---|---|---|---|
| `POST` | `/v1/completions` | OctoHub Responses API | `handle_create_completion` in `src/api/handler.rs` | client key |
| `GET` | `/v1/completions` | WebSocket over HTTP/1.1; one complete reply per request | `handle_upgrade` in `src/api/websocket.rs` | client key |
| `POST` | `/v1/chat/completions` | Classic OpenAI Chat Completions | `handle_chat_completion` in `src/api/handler.rs` | client key |
| `POST` | `/v1/embeddings` | OpenAI-compatible | `handle_create_embedding` in `src/api/handler.rs` | client key |
| `POST` | `/v1/evaluations` | Typed questions about one text or JSON value | `handle_create_evaluation` in `src/api/handler.rs` | client key |
| `GET`  | `/health` | — | `handle_health` in `src/api/handler.rs` | none |

The image, video, speech and transcription endpoints are in
[11 — Media](./11-media.md).

## Which completion endpoint to use

**`/v1/completions`** — OctoHub's native Responses API. Used by Octomind.
Supports multi-turn chains via `previous_completion_id`, reasoning-block
replay for thinking models, and a richer output structure (`output[]` array
with typed items). Choose this when building against OctoHub directly.
Server-side clients can also open a WebSocket on the same path and send requests
one after another; see [WebSocket](#get-v1completions--websocket).

**`/v1/chat/completions`** — Classic OpenAI Chat Completions. Use this when
pointing an existing OpenAI-compatible client (Python `openai` SDK, LangChain,
LiteLLM, any third-party tool) at OctoHub: change the `base_url` and the API
key, and keep the rest of your code. OctoHub ignores `response_format`,
`reasoning_effort`, `tool_choice`, `temperature` and `top_p` here; for
structured output or reasoning effort, use `/v1/completions`.

Both endpoints use the **same auth, routing, storage, and metrics**, and the `id`
in the response is the id of the stored row either way. They differ in the
request and response format.

> **Streaming:** `/v1/chat/completions` accepts `"stream": true` and emits
> buffered SSE with text and indexed tool-call deltas. OctoHub waits for the whole
> upstream answer first, so this is not token streaming and the first token does
> not arrive sooner.
> Set `"stream_options": {"include_usage": true}` to receive a final usage-only
> chunk (`choices: []`) before `[DONE]`. Other chunks have `usage: null` when
> requested; without this option no usage chunk is emitted.

Every response has an `X-Request-Id` header. Use it to find the request in the
server logs.

## `GET /health`

No auth. Returns `200 OK` with `{"status":"ok"}` if the process is up.
It does **not** check that the database or the configured providers are
reachable, or that the master key is set. Use it as your `livenessProbe` in
Kubernetes. To check that the server is ready, call `/v1/admin/keys` with the
master key: a 200 means the key is right and the database answers. To test the
whole path including a provider, send a `/v1/embeddings` request with a 1-token
input to a cheap model.

## `POST /v1/completions`

OpenAI Responses API-compatible. The fields are defined in
`CreateCompletionRequest` in `src/api/types.rs`.

### Request schema

```jsonc
{
  "model": "minimax-m2.7",     // required — alias from [models] or "provider:model"
  "input": "Say hi",           // required — string OR array of input items
  "instructions": "Be brief.", // optional — system prompt; string or array of parts
  "previous_completion_id": "...",  // optional — for multi-turn chain replay
  "max_output_tokens": 0,      // optional, 0 = provider default
  "cache_prewarm": false,      // optional — cache-only ping of the chain's lane (see below)
  "reasoning_effort": "high",  // optional — "low"|"medium"|"high"|"xhigh"|"max"
  "text": {                    // optional — structured output
    "format": { "type": "json_object" }
    // OR
    "format": { "type": "json_schema", "schema": { ... }, "strict": true }
  },
  "tools": [                   // optional — function calling (flat shape)
    {
      "type": "function",
      "name": "get_weather",
      "description": "...",
      "parameters": { /* JSON schema */ }
    }
  ]
}
```

`temperature`, `top_p` — deprecated: accepted and ignored; the model's default sampling applies.

### `input` shapes

`input` is either a string or an array:

- **String** — `"input": "hello"` becomes a single user message.
- **Array of items** — `"input": [{"type": "message", "role": "user", "content": "..."}]`.
  Each item has a `type`, which is one of **four**:
  - `message` — a conversation turn; `content` is a string or an array
    of content parts (`input_text`, `input_image`, `input_video`).
    Images and videos are parts **inside** a message, not standalone
    input items.
  - `function_call_output` — a tool result (`call_id` + `output`).
  - `function_call` — a prior assistant tool call replayed by the client.
  - `reasoning` — a prior assistant thinking block replayed by the client.

The code defines them in the `InputItem` enum in `src/api/types.rs`.

### Multi-turn chains (`previous_completion_id`)

Set `"previous_completion_id": "<id from a prior response>"` to continue
a conversation. OctoHub loads the earlier turns from the database (user and
assistant messages, including any reasoning blocks), puts them before your new
input, and sends everything to the provider. You only send the new message.

What this means for you:

- **Reasoning models** (DeepSeek, o1, etc.) keep their chain-of-thought
  context across turns — without this, follow-up turns look like
  fresh-start questions and the model loses its train of thought.
- **The chain always replays from the database**, not from the
  client's memory. A client that lost the conversation history can
  recover it by passing the last `id`.
- **An unknown ID starts a fresh conversation** using only the inline
  input. The new completion is stored without a parent link.
- **A chain that cannot be loaded fails the request** before any upstream
  provider call, so the model never answers with stored history silently cut.
- **The chain is loaded once per request.**

### Upstream prompt-cache keys

You don't set OpenAI's `prompt_cache_key`; OctoHub does. All OpenAI requests made
with one client key get the same cache key, also across separate conversations and
chat requests. On OpenAI models before GPT-5.6 this can help route requests with
the same prefix to the same cache; on GPT-5.6 and later the key only separates
cache accounting, not routing.

`chatgpt` keeps state under this key, so there each conversation gets a key of its
own. OctoHub does not send a cache key to other providers. Your own cache markers
(`cache_control`) are passed on unchanged. A cache key does not guarantee a cache
hit.

### Cache pre-warm (`cache_prewarm`)

`"cache_prewarm": true` keeps a conversation's prompt cache alive while the
client waits, the way Anthropic's `max_tokens: 0` request does. Send the same
request the cached turn sent (same `previous_completion_id`, input, tools and
cache markers) with the flag set:

- It goes only to the provider that served the conversation, because the cache
  lives there. OctoHub never tries another provider for it.
- Anthropic, Ollama, another OctoHub, and Claude models on OpenRouter support
  this. OctoHub makes a cache-only call, stores and bills it like any other
  completion, and reports the `cache_read_tokens` it refreshed.
- With any other provider you get an empty reply with zero usage and `cost: 0`;
  OctoHub makes no upstream call and stores nothing. Treat the zero cache read as
  a miss and stop pinging.

### `text.format` — structured output

There are two formats:

- **`json_object`** — the model is told to emit a JSON object; no
  schema enforcement.
- **`json_schema`** — the model is told to emit JSON conforming to the
  provided schema; `strict: true` enables strict adherence when the
  upstream provider supports it.

A `json_schema` request goes only to providers that guarantee the schema.
OctoHub skips the alias's other providers, which could only imitate it with a
forced tool call or `json_object` mode. If no provider of the model qualifies,
the request fails with 400 before any upstream call. `json_object` requests can
go to any provider of the model.

### Response shape

The response has the same format whichever provider answered. Fields you can
rely on:

- `id` — pass this back as `previous_completion_id` for the next turn
- `model` — the provider's name for the model, without the provider prefix
- `provider` — the provider that answered
- `output` — the model's output (text, tool calls, reasoning, etc.)
- `usage.input_tokens`, `usage.output_tokens` — surfaced in metrics and
  logs
- `finish_reason` — why the model stopped (`stop`, `length`,
  `tool_calls`, …), when the provider reports it (omitted otherwise)
- `structured_output` — parsed JSON, present only when the request
  attached a `json_schema` and the provider returned conforming output
- `created_at` — Unix seconds

The response does **not** repeat `previous_completion_id`; OctoHub stores the
link but does not return it.

### Error responses

| Condition | Status | Message |
|---|---|---|
| The model is not on the key's `allowed_models` list | `403 Forbidden` | The model name + "is not permitted for this API key" |
| Unknown model, no provider that guarantees the `json_schema`, invalid request | `400 Bad Request` | The error text |
| The model can't read an attached image or video | `400 Bad Request` | The error text, with `error.type = "modality_not_supported"` |
| Every provider's rate window is used up, or the key's owner stayed at its `owner_concurrency` limit | `429 Too Many Requests` | The error text; a used-up rate window adds `Retry-After` |
| No provider slot came free within `provider_queue_timeout_secs` | `503 Service Unavailable` | The timeout |
| The provider call took longer than `upstream_timeout_secs` | `504 Gateway Timeout` | The timeout |
| The provider answered with a 4xx | The same 4xx | The full error, including the provider's text |
| Anything else (provider 5xx, internal error) | `500 Internal Server Error` | The full error, including the provider's text |
| Missing/invalid `Authorization` header | `401 Unauthorized` | `"Missing API key"` or `"Invalid, expired or revoked API key"` |
| The body is not valid JSON for this endpoint | `400 Bad Request` | `"Invalid request JSON: …"` |
| Request body over 16 MiB; on media create routes, over one base64 source at `media.max_source_bytes` + 1 MiB (28 MiB at the default) | `413 Payload Too Large` | `"Request body exceeds N MiB"` — rejected before any upstream call |

With `server.expose_upstream_errors = false`, OctoHub replaces the provider's
text with its own sentence; see
[03 — Configuration](./03-configuration.md#hiding-upstream-errors). Requests on
an owner's own provider key have their own rules; see
[06 — Admin API](./06-api-admin.md#routing-and-usage).

### A note on retries

When a provider answers with 429 or a 5xx, OctoHub retries the same provider: up
to 3 times for completions, 4 for embeddings, and 2 for evaluations, all within
`upstream_timeout_secs`. It does not retry calls on an owner's own provider key.

If the call still fails, OctoHub tries the alias's next provider when failover is
on (`failover_on_error`, or an
[ordered alias](./09-providers.md#ordered-aliases-routing)). A 400 never moves on,
because the request itself is wrong. Otherwise you get the error, and you decide
whether to retry.

To spread load across providers, list several under one alias in `[models]`; see
[03 — Configuration](./03-configuration.md#models-and-embedding_models).

## `GET /v1/completions` — WebSocket

### Handshake and authentication

Open a WebSocket on `/v1/completions` over **HTTP/1.1**, with `ws://` or, behind
TLS, `wss://`. Send `Authorization: Bearer <client-key>` in the upgrade request.
A successful handshake returns HTTP `101 Switching Protocols`. WebSocket over
HTTP/2 is not supported.

This endpoint is for server-side clients, not browsers. **Any `Origin` header is
rejected with HTTP `403`**, even on an otherwise valid upgrade. OctoHub checks
the upgrade before the key: a malformed upgrade returns HTTP `400`, and a valid
one with a missing, invalid, expired or revoked key returns the same `401` errors
as `POST`. The implementation is
[`src/api/websocket.rs`](../src/api/websocket.rs).

OctoHub checks the client key at the handshake and again **for every request
message**, so a revoked key, a changed model list, or a changed owner applies to
the next request without reconnecting. Each request also uses the current
configuration, not the one from the handshake. Send `X-Model-Purpose` and the
attribution headers (`X-Title`, `HTTP-Referer`, `X-OpenRouter-Categories`) with
the handshake; they apply to every request on the connection. They are not JSON
fields.

### Messages and final replies

Send a **text message** with the same JSON object you would `POST`, without a
wrapper:

```json
{"model":"minimax-m2.7","input":"Say hi"}
```

Routing, chain replay, limits, storage, response body, and errors are the same
as for `POST`. You get the whole answer at once: there are no token deltas or
partial responses, and the model does not answer any faster than with `POST`. Each request gets **one
final text message** (shown as JSONC):

```jsonc
{
  "status": 200,
  "headers": {
    "content-type": "application/json",
    "x-request-id": "01JAZ6Y6D6YAW9W7G9NRJHY7GK"
  },
  "body": { /* existing CreateCompletionResponse JSON object */ }
}
```

- `status` is the HTTP status `POST` would return: `200` on success, the error
  status otherwise.
- `body` is the response or error JSON **object**, not a JSON-encoded string.
  `error.type` has the same values as for `POST`, including
  `modality_not_supported`.
- Header names are **lowercase**, with **string** values. `content-type`
  is `application/json`; `x-request-id` is a **fresh ULID for each reply**,
  not the handshake's request ID. A valid client-supplied `X-Request-Id`
  is used only for the HTTP handshake. When a `429` comes with `Retry-After`,
  you find it in `headers["retry-after"]`, in seconds, as a string.

### Sequencing and transport limits

A connection handles **one request at a time**. Wait for the final reply before
you send the next request. OctoHub does not queue requests for you: sending one
early closes the socket with `1008` (policy violation). To check that the
connection is alive, use WebSocket **Ping/Pong**; it also works while a
completion is running.

| Condition | Result |
|---|---|
| Incoming frame or complete request message exceeds **16 MiB** | Close `1009` (message too big) |
| One reply (status, headers, and body together) exceeds **64 MiB** | Close `1009` (message too big) |
| Binary message | Close `1003` (unsupported data) |
| Malformed WebSocket protocol frame (for example, unmasked client text) | Close `1002` (protocol error) |
| Another request before the previous reply | Close `1008` (policy violation) |
| Malformed HTTP upgrade | HTTP `400`, before upgrade |
| Any `Origin` header | HTTP `403`, before upgrade |
| The server is shutting down | HTTP `503`, before upgrade |
| Checking the key took longer than **10 seconds** | HTTP `504`, before upgrade |

A new connection has **10 seconds** to send its first request headers, and every
HTTP/1 request, WebSocket or not, has 10 seconds to send its headers. Checking
the key, completing the upgrade, and each send, flush or close may take **10
seconds** each. None of this limits the completion itself: the owner queue,
provider queue and upstream timeouts do. You can't change these 10-second limits.

### Disconnect and shutdown

When you close the socket, OctoHub drops the request and frees its slots. It
**cannot undo** a provider call already sent or a database write already running.

When the server shuts down, idle sockets close with `1001` (going away). A busy
socket finishes its current request, sends the reply, and then closes with
`1001`. OctoHub accepts no new requests meanwhile, and aborts what is still
running after `server.shutdown_timeout_secs`.

In logs and metrics, the handshake counts as a `GET` request and each completion
message as `POST /v1/completions`; see
[07 — Observability](07-observability.md#websocket-completions).

## `POST /v1/chat/completions`

Classic OpenAI Chat Completions. Point any OpenAI-compatible client here
by setting `base_url = "http://127.0.0.1:8080/v1"`. Auth, routing, and storage
are the same as for `/v1/completions`.

### Request schema

```jsonc
{
  "model": "minimax-m2.7",
  "messages": [
    {"role": "system", "content": "Be concise."},
    {"role": "user",   "content": "What is Rust?"}
  ],
  "max_tokens": 512,       // optional, 0/null = provider default
  "stream": false,         // optional — true emits buffered SSE
  "stream_options": {"include_usage": true}, // optional — usage-only final chunk
  "tools": [...],          // optional — classic nested-function shape
  "tool_choice": "auto"    // optional — accepted and ignored
}
```

`temperature`, `top_p` — deprecated: accepted and ignored; the model's default sampling applies.

OctoHub converts the messages for you:

| Classic role | Becomes |
|---|---|
| `system` | `instructions` (multiple system messages joined with `\n`) |
| `user` / `assistant` (text) | `message` input item |
| `assistant` + `tool_calls` | one `function_call` input item per call |
| `tool` | `function_call_output` (matched by `tool_call_id`) |

### Response schema

```jsonc
{
  "id": "cmpl_3f0c…",           // id of the stored completion
  "object": "chat.completion",
  "created": 1749300000,
  "model": "minimax-m2.7",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Rust is a systems language…"
      // "tool_calls": [...]      // present only when the model calls a tool
    },
    "finish_reason": "stop"       // always a string; "stop" fallback
  }],
  "usage": {
    "prompt_tokens": 18,
    "completion_tokens": 9,
    "total_tokens": 27
  }
}
```

The response leaves out reasoning blocks from thinking models, because classic
clients don't expect them.

### Python SDK example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="<client-api-key>",
)
resp = client.chat.completions.create(
    model="minimax-m2.7",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

## `POST /v1/embeddings`

Schema: `CreateEmbeddingRequest` in `src/api/types.rs`.
Handler: `handle_create_embedding` in `src/api/handler.rs`.

```jsonc
{
  "model": "voyage",          // required — alias from [embedding_models] or "provider:model"
  "input": "Some text to embed"  // string OR array of strings
}
```

Or batched:

```jsonc
{
  "model": "voyage",
  "input": ["text 1", "text 2", "text 3"]
}
```

The model is resolved through `[embedding_models]` (not `[models]`).
Aliases defined in `[models]` are **not** available for embedding calls
and vice versa — they're separate maps.

### Response

The body is **just the raw embedding vector(s)**, with no `model`, `provider` or
`usage` fields around them. Its shape follows the input:

- **Single string input** → one flat array of floats:

  ```json
  [0.012, -0.044, 0.087, ...]
  ```

- **Array input** → an array of arrays, one per input string, in order:

  ```json
  [[0.012, -0.044, ...], [0.031, 0.057, ...], ...]
  ```

Token usage is **not** in the response body. OctoHub takes the count the provider
reports, or estimates it when the provider reports none. You find it in the
`octohub_embedding_tokens_total{direction="in"}` counter and, per request, in the
admin API. Embeddings have no output tokens.

### Errors

Same classification rules as completions. A 403 here means the
embedding model name is not in the key's `allowed_models` list.

## `POST /v1/evaluations`

Schema: `CreateEvaluationRequest` in `src/api/types.rs`.
Handler: `handle_create_evaluation` in `src/api/handler.rs`.

```jsonc
{
  "model": "jev",                       // required — alias from [evaluation_models] or "provider:model"
  "state": "Help! My payouts have been failing for 3 days.",  // string, object or array
  "questions": {
    "is_urgent":   {"type": "noul",   "instructions": "Does this convey urgency?"},
    "department":  {"type": "choice", "instructions": "Which team should handle this?",
                    "criteria": {"billing": "Payments, refunds", "technical": "Bugs, outages"}},
    "frustration": {"type": "score",  "instructions": "How frustrated is the customer?",
                    "criteria": ["Calm", "Frustrated", "Very angry"]}
  }
}
```

`"model": "auto"` first resolves to an `[evaluation_models]` alias: the key
owner's stored `evaluation` entry, then `[auto].evaluation` (never
`default`, which names a chat model); none is a 400. The resolved alias
must also be in the key's `allowed_models`. The stored row keeps `auto` as its
`input_model`.

The model is resolved through `[evaluation_models]`. Provider choice, rate
limits, and optional failover work as for embeddings. The answers come back in
the same response; there is no job to poll.

### Response

```jsonc
{
  "id": "eval_9f1c...",
  "model": "jev-1.13.0",               // the versioned model that answered
  "answers": {
    "is_urgent":   {"type": "noul", "noul": 0.95},
    "department":  {"type": "choice", "choice": "billing",
                    "probabilities": {"billing": 0.88, "technical": 0.12}, "confidence": 0.82},
    "frustration": {"type": "score", "score": 1.03,
                    "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"},
                    "probabilities": {"0": 0.0, "1": 0.97, "2": 0.03}, "confidence": 0.95}
  },
  "usage": {"input_tokens": 414, "output_tokens": 73, "cost": 0.000017388}
}
```

`usage.cost` is the provider's published rate applied to the tokens (Jev:
$0.042 per 1M input, output free); it is `null` when no rate is known. Input and
output tokens count toward the provider's token windows and appear in
`octohub_evaluation_tokens_total`.

### Errors

Same rules as for completions. An invalid request, model name, or provider name
returns 400, whether OctoHub or the provider refuses it. A provider rate limit returns 429, with `Retry-After` when the provider says
how long to wait. A provider authentication or permission failure returns
401/403, any other provider 4xx keeps its status, and the rest returns 500.

## Examples

### Plain text completion

```bash
curl -sX POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimax-m2.7",
    "input": "Explain vector databases in one sentence."
  }'
```

### Multi-turn with chain

```bash
# Turn 1 — capture the id from the response
RESP=$(curl -sX POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"minimax-m2.7","input":"My name is Alice."}')
ID=$(echo "$RESP" | jq -r .id)

# Turn 2 — pass the id back, OctoHub replays turn 1 automatically
curl -sX POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\":\"minimax-m2.7\",
    \"input\":\"What's my name?\",
    \"previous_completion_id\":\"$ID\"
  }"
```

### Batched embeddings

```bash
curl -sX POST http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voyage",
    "input": ["first document", "second document", "third document"]
  }'
```

### Structured output

```bash
curl -sX POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimax-m2.7",
    "input": "Extract: name, age from \"Jane is 29 years old\"",
    "text": {
      "format": {
        "type": "json_schema",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "name": { "type": "string" },
            "age":  { "type": "integer" }
          },
          "required": ["name", "age"]
        }
      }
    }
  }'
```

### Tool calling

Pass `tools` as a flat array of function definitions
(`{"type":"function","name":…,"description":…,"parameters":…}`). The
model's reply carries `function_call` items in `output`; execute them and
post each result back as an `input` item of type `function_call_output`
(`{"type":"function_call_output","call_id":…,"output":…}`), usually
alongside `previous_completion_id` to continue the chain.

## Request lifecycle at a glance

```
client request
  │
  ├─ HTTP/1 or HTTP/2 detected                                     src/server.rs
  ├─ route label chosen for logs and metrics                       src/main.rs
  ├─ X-Request-Id taken from the request, or a new ULID            src/main.rs
  ├─ log fields opened: req_id, method, route, path, remote, ...   src/main.rs
  ├─ in_flight gauge incremented                                   src/metrics.rs
  │
  ├─ client key checked → 401 or continue                          src/auth.rs
  ├─ body parsed as CreateCompletionRequest → 400 or continue      src/api/handler.rs
  ├─ model checked against the key's list → 403 or continue        src/proxy/engine.rs
  ├─ owner slot taken (waits if the owner is at its limit)         src/proxy/limiter.rs
  ├─ chain replay (if previous_completion_id)                      src/proxy/engine.rs
  ├─ provider chosen from the alias                                src/proxy/engine.rs
  ├─ provider slot taken (waits if at its concurrency limit)       src/proxy/limiter.rs
  ├─ upstream call (octolib)
  ├─ completion row stored (input, output, usage, provider, ...)   src/storage/
  ├─ metrics: octohub_completions_total, _tokens_total             src/metrics.rs
  └─ response + X-Request-Id; HTTP/1 connections close here
```


---

## Media endpoints

`POST /v1/images/generations`, `POST /v1/videos`, `POST /v1/audio/speech`,
`POST /v1/audio/transcriptions`, plus `GET /v1/media/{id}`,
`POST /v1/media/{id}/cancel` and `GET /v1/media/models`.

They take the same client keys. The four create endpoints also follow the key's
`allowed_models` list and the owner's concurrency limit. A long job answers
`202 Accepted` with a job id that you poll.

See [11 — Media](./11-media.md) for requests, responses, and errors.
