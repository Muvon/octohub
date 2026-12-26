# 06 — Admin API

Every endpoint here needs the **master** key: `[server].api_key` in
`octohub.toml`, or `OCTOHUB_MASTER_KEY`, which wins if both are set. Send it as
`Authorization: Bearer <master>`; see
[04 — Authentication](./04-authentication.md#admin-auth-in-detail).

Always set a master key. While it is empty, these endpoints return
`401 Unauthorized` to any request that sends a key, and the server logs a warning at
startup. But an
[empty token matches an empty master key](./04-authentication.md#admin-auth-in-detail),
so this does not lock the admin API safely.

Source: [`src/api/admin.rs`](../src/api/admin.rs).

## Endpoints

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `POST`   | `/v1/admin/keys`                  | `handle_create_key`      | Create a client API key |
| `GET`    | `/v1/admin/keys`                  | `handle_list_keys`       | List all client keys (masked) |
| `GET`    | `/v1/admin/keys/:id`              | `handle_get_key`         | Get one client key (masked) |
| `POST`   | `/v1/admin/keys/:id/revoke`       | `handle_revoke_key`      | Revoke a client key |
| `POST`   | `/v1/admin/keys/:id/models`       | `handle_update_key_models` | [Replace the key's model list](../API.md#post-v1adminkeysidmodels) |
| `POST`   | `/v1/admin/keys/:id/owner`        | `handle_update_key_owner` | [Set the key's owner and its concurrency limit](../API.md#post-v1adminkeysidowner) |
| `GET`, `PUT` | `/v1/admin/owners/:owner/auto` | `handle_get_owner_auto`, `handle_set_owner_auto` | [Which models `auto` picks for this owner](../API.md#get-v1adminownersownerauto) |
| `GET`, `PUT`, `DELETE` | `/v1/admin/owners/:owner/credentials` | `handle_credentials` | [Owners' own provider keys](#owner-provider-credentials-byok) |
| `POST`, `PUT` | `/v1/admin/owners/:owner/credentials/:provider/sign-in` | `handle_sign_in` | [Sign an owner in with ChatGPT](#sign-in-instead-of-a-key) |
| `GET`    | `/v1/admin/providers`             | `handle_account_providers` | [What owners can bring](#providers-and-access-methods) |
| `GET`    | `/v1/admin/status`                | `handle_status`          | [Health of each model, from real traffic](../API.md#get-v1adminstatus) |
| `GET`    | `/v1/admin/usage`                 | `handle_usage`           | Aggregated usage by time bucket |
| `GET`    | `/v1/admin/completions`           | `handle_list_completions`| Raw completion history |
| `GET`    | `/v1/admin/embeddings`            | `handle_list_embeddings` | Raw embedding history |
| `GET`    | `/v1/admin/evaluations`           | `handle_list_evaluations` | Raw evaluation history |
| `GET`    | `/v1/admin/media`                 | `handle_list_media`      | Raw media history |

In metrics, all `/v1/admin/keys/...` paths count under one route label, and so
do all `/v1/admin/owners/...` paths; see
[07 — Observability](./07-observability.md#request-span-fields).

## Conventions

- Record list endpoints return `{"data": [...]}`; owner credential lists use `{"owner":"…","credentials":[…]}`.
- All timestamps in responses are **Unix seconds (u64)**, not ISO-8601.
- Key IDs are integers (**i64**). Completion, embedding, evaluation and media IDs
  are strings that start with `cmpl_`, `embd_`, `eval_` and `med_`.
- Errors: `{"error":{"message":"…","type":"invalid_request_error"}}` —
  same shape as the client API; where `type` differs, this page says so. A 4xx
  means the request is wrong, a 5xx means the server failed.

## `POST /v1/admin/keys` — create

Request:

```json
{
  "name": "frontend-app",
  "allowed_models": ["minimax-m2.7", "voyage"]   // optional
}
```

- `name` (required) — human-readable label. Must not be empty or only spaces.
- `allowed_models` (optional, default `null`):
  - `null` or absent → **unrestricted** (every model allowed).
  - `[]` → **lockout** (every model request returns 403).
  - `["a", "b"]` → only those exact `model` strings allowed.
  - `"anthropic:*"` in the list → any `anthropic:<model>` on `/v1/completions`
    and `/v1/chat/completions`, on the owner's
    [stored key](#owner-provider-credentials-byok) only. Without that key the
    request returns 403; it never runs on the platform's key.
- `owner` (optional) — the customer or team the key belongs to, in your own
  naming. Keys with the same `owner` share one concurrency limit and the same
  stored provider keys.
- `owner_concurrency` (optional) — how many requests the keys of this owner may
  run at once, together. Set the same number on every key of the owner: a key
  without it, or with `0`, has no limit.
- `expires_at` (optional) — Unix timestamp in seconds after which the key stops
  working. Must be in the future, otherwise the request returns 400.

Response (`201 Created`):

```json
{
  "id": 1,
  "name": "frontend-app",
  "key": "9fK2mQxZ7rT4pL1nB6sH0jW3cY5gAuEoI2bTfQwRdYz",
  "key_hint": "...RdYz",
  "status": "active",
  "allowed_models": ["minimax-m2.7", "voyage"],
  "owner": null,
  "owner_concurrency": null,
  "created_at": 1717171717,
  "expires_at": null
}
```

**The `key` field is only returned here, at creation time.** Save it
now. Every later read returns only `key_hint` (the last 4 characters).

The key is 32 random bytes, URL-safe-base64 with no padding and **no
prefix** — a 43-character token. A key with `expires_at` looks different:
`ohl1.<id>.` followed by 64 hex characters.

## `GET /v1/admin/keys` — list

Returns all keys. The `key` field is **omitted**; only `key_hint` is
present:

```json
{
  "data": [
    {
      "id": 1,
      "name": "frontend-app",
      "key_hint": "...RdYz",
      "status": "active",
      "allowed_models": ["minimax-m2.7", "voyage"],
      "owner": null,
      "owner_concurrency": null,
      "created_at": 1717171717,
      "expires_at": null
    },
    {
      "id": 2,
      "name": "old-internal",
      "key_hint": "...xY9z",
      "status": "revoked",
      "allowed_models": null,
      "owner": null,
      "owner_concurrency": null,
      "created_at": 1717000000,
      "expires_at": null
    }
  ]
}
```

There is no pagination; the response has every key.

## `GET /v1/admin/keys/:id` — get one

Same masked shape. `404 Not Found` if the id doesn't exist.

## `POST /v1/admin/keys/:id/revoke` — revoke

No body. Sets `status = "revoked"`. The key immediately stops
authenticating. **There is no un-revoke endpoint.** To restore access,
create a new key.

Response on success:

```json
{ "status": "revoked" }
```

`404` if the id doesn't exist or the key is already revoked.

## `GET /v1/admin/usage` — aggregated usage

Adds up completions, embeddings, evaluations and media per key, optionally split
into time buckets and filtered by key.

Query parameters:

| Param | Type | Default | Description |
|---|---|---|---|
| `key_id` | comma-separated i64 | (all keys) | Filter to these key IDs only |
| `bucket` | `hour`\|`day`\|`week`\|`month` | (none) | Time bucket granularity. Omitted → a single total row per key with `period: null` |
| `since` | u64 (unix seconds) | (unbounded) | Inclusive (`>=`) lower bound on `created_at` |
| `until` | u64 (unix seconds) | (unbounded) | Inclusive (`<=`) upper bound on `created_at` |

Response:

```json
{
  "data": [
    {
      "period": 1717200000,
      "key_id": 1,
      "key_name": "frontend-app",
      "completions_count": 142,
      "embeddings_count": 8,
      "evaluations_count": 0,
      "media_count": 3,
      "total_input_tokens": 19230,
      "total_output_tokens": 88412,
      "total_cost": 0.42
    }
  ]
}
```

`period` is the bucket start in Unix seconds. With `bucket=hour`, you get one row
per key for each hour that has requests. With **no** `bucket`, you get one total
row per key and `period` is `null`.

Buckets have a fixed length and are counted from the Unix epoch in UTC. A `week`
is 7 days and starts on a Thursday. A `month` is 30 days, not a calendar month.

**An unknown bucket gives no error.** Any other value (`Hour`, `daily`, a typo)
works as if you left `bucket` out: one total row per key with `period: null`. So
check the query string when you see no periods.

### Use cases

```bash
# Tokens per key over the last 24 hours, hourly
curl -sG "http://127.0.0.1:8080/v1/admin/usage" \
  -H "Authorization: Bearer $MASTER" \
  --data-urlencode "bucket=hour" \
  --data-urlencode "since=$(( $(date +%s) - 86400 ))"

# Cost report for keys 1 and 3 over the last 30 days
curl -sG "http://127.0.0.1:8080/v1/admin/usage" \
  -H "Authorization: Bearer $MASTER" \
  --data-urlencode "key_id=1,3" \
  --data-urlencode "bucket=day" \
  --data-urlencode "since=$(( $(date +%s) - 2592000 ))"
```

## `GET /v1/admin/completions` — raw history

Returns the stored completions, newest first.

Query parameters:

| Param | Type | Default | Description |
|---|---|---|---|
| `key_id` | comma-separated i64 | (all keys) | Filter to these key IDs only |
| `since` | u64 | (unbounded) | Inclusive (`>=`) lower bound on `created_at` |
| `until` | u64 | (unbounded) | Inclusive (`<=`) upper bound on `created_at` |
| `limit`  | u32 | `100` | Max rows returned (hard-capped at 1000; `limit=0` ⇒ 50) |
| `offset` | u32 | `0`   | Pagination offset |

Unknown query keys are ignored.

Response:

```json
{
  "data": [
    {
      "id": "cmpl_3f0c...",
      "api_key_id": 1,
      "session_id": "sess_9a1b...",
      "input_model": "minimax-m2.7",
      "resolved_model": "minimax-m2.7",
      "provider": "minimax",
      "usage": { "input_tokens": 56, "output_tokens": 120 },
      "input": { /* original request input */ },
      "output": { /* provider response output */ },
      "created_at": 1717171717
    }
  ]
}
```

The `id` is the one the client got in its response, and the one it passes as
`previous_completion_id` to continue the chain. `input_model` is the name the
client sent, `resolved_model` the one the provider got.

Pagination is `limit`/`offset`. For large ranges, iterate `offset` in
steps of `limit` until you get fewer rows than `limit`.

## `GET /v1/admin/embeddings` — raw history

Same shape as completions, minus `session_id` and `output`.

## The `octohub-admin.sh` wrapper

For daily operations there's a shell script at
[`octohub-admin.sh`](../octohub-admin.sh) that wraps the most used of these endpoints.
It reads the master key and base URL from environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `OCTOHUB_URL`           | `http://<host>:<port>` | Base URL. If set, the script ignores host and port |
| `OCTOHUB_SERVER_HOST`   | `127.0.0.1` | Host |
| `OCTOHUB_SERVER_PORT`   | `8080` | Port |
| `OCTOHUB_MASTER_KEY`    | (none) | Master key — must be set |

The server itself reads only `OCTOHUB_MASTER_KEY` from this table; it overrides
`[server].api_key`.

Subcommands the script exposes:

```bash
./octohub-admin.sh keys create <name> [--allowed-models m1,m2]  # POST /v1/admin/keys
./octohub-admin.sh keys list                    # GET  /v1/admin/keys
./octohub-admin.sh keys get <id>                # GET  /v1/admin/keys/:id
./octohub-admin.sh keys revoke <id>             # POST /v1/admin/keys/:id/revoke
./octohub-admin.sh usage [--key 1,2] [--bucket day] [--since <ts>] [--until <ts>]  # GET /v1/admin/usage
./octohub-admin.sh completions [--key 1,2] [--since <ts>] [--until <ts>] [--limit <n>] [--offset <n>]  # GET /v1/admin/completions
./octohub-admin.sh embeddings [--key 1,2] [--since <ts>] [--until <ts>] [--limit <n>] [--offset <n>]   # GET /v1/admin/embeddings
./octohub-admin.sh help
```

For anything the script doesn't cover, call the API with curl or any HTTP
client; it is plain JSON.

## Error summary

| Status | When |
|---|---|
| `200` / `201` | Success |
| `400` | Body parse error, empty `name`, `expires_at` in the past, key id that is not a number, bad owner credential or `auto` map |
| `401` | Missing/invalid `Authorization` header, or empty master key in config |
| `404` | Key id not found (or already revoked, when you change a key), unknown path (`type` is `not_found`) |
| `500` | Database error (rare; check logs) |
| `503` | Owner credentials are disabled (`type` is `credentials_disabled`) |


---

## `GET /v1/admin/media`

Raw media records, same query parameters and envelope as
`/v1/admin/completions` and `/v1/admin/embeddings`:
`key_id=1,3`, `since`, `until`, `limit`, `offset`.

```bash
curl -s "http://127.0.0.1:8080/v1/admin/media?key_id=2&limit=50" \
  -H "Authorization: Bearer your-master-secret"
```

```jsonc
{ "data": [ {
    "id": "med_3f0c…",
    "api_key_id": 2,
    "task": "text_to_image",
    "status": "succeeded",
    "input_model": "flux",
    "resolved_model": "fal-ai/flux/dev",
    "provider": "fal",
    "usage": { "cost": 0.08, "cost_source": "provider", … },
    "request": { … },        // binary payloads already redacted at write time
    "result": { "artifacts": [ … ] },
    "warnings": [],
    "error": null,
    "created_at": 1767225000,
    "completed_at": 1767225042
} ] }
```

Rows are returned newest first. Running jobs are in the same list, with a `status`
such as `running` and `completed_at` set to `null`, so there is no separate queue
to look at.

---

## Usage: media and cost fields

`GET /v1/admin/usage` rows also have these fields:

| Field | Meaning |
|---|---|
| `media_count` | Media requests in the bucket |
| `evaluations_count` | Evaluation requests in the bucket |
| `total_cost` | Summed USD across completions, embeddings, media and evaluations |

`total_cost` covers only requests with a known price, so the real spend can be
higher. [11 — Media](./11-media.md#cost) explains which media requests have no
price, and the `octohub_media_cost_unknown_total` metric counts them.

## Owner provider credentials (BYOK)

With these routes an owner's chat requests run on the owner's own provider account
("bring your own key", BYOK) instead of yours: an API key, the key of a coding or
token plan, or a ChatGPT sign-in. The routes need the master key. A
stored key belongs to the `owner` name on client API keys, and all client keys
with that owner use it. OctoHub knows nothing about subscription plans: if only
paid accounts may bring keys, your own backend has to check that before it stores
a key, and delete the keys on a downgrade.

Set `OCTOHUB_CREDENTIALS_KEY` before using these routes (see
[configuration](./03-configuration.md#owner-credential-encryption)). When disabled,
all credential routes return **503** with `error.type = "credentials_disabled"`
after authentication. Invalid admin authentication returns **401**.

| Method | Path | Request | Success |
|---|---|---|---|
| `GET` | `/v1/admin/owners/:owner/credentials` | — | `200 {"owner":"…","credentials":[…]}` ordered by position |
| `PUT` | `/v1/admin/owners/:owner/credentials/:provider` | `{"key":"…"}`, optionally `"method"` and `"fields"` | `200` credential object below |
| `DELETE` | `/v1/admin/owners/:owner/credentials/:provider` | — | `200 {"owner":"…","status":"updated"}`; absent credential: `404` |
| `PUT` | `/v1/admin/owners/:owner/credentials` | `{"order":["zai","ollama"]}` | `200 {"owner":"…","status":"updated"}` |
| `DELETE` | `/v1/admin/owners/:owner/credentials` | — | `200 {"owner":"…","status":"updated"}`; idempotent |

Credential object (timestamps are Unix seconds):

```json
{
  "provider": "zai",
  "method": "coding-plan",
  "fields": {},
  "key_hint": "...xY9z",
  "position": 0,
  "created_at": 1792600000,
  "last_used_at": null,
  "last_error": null
}
```

On failure, `last_error` is `{"at":1792600010,"status":401,"message":"…"}`.
The message is redacted and limited to 300 characters. No response contains the
key or its ciphertext. For a key of four or fewer characters the hint is just
`...`, so it doesn't give the whole key away. For a ChatGPT sign-in or a Google
service account the hint is the account's email address.

A new provider goes to the end of the list. Replacing a key keeps its position
and creation time and clears `last_error`. A successful call updates
`last_used_at`; an old error stays until you replace the key or another call
fails. After a delete, positions are renumbered to `0..n-1`. A call that finishes
after you replaced or deleted its key changes neither the new key's record nor
brings the deleted one back.

A provider that is not in the list below returns **400** with
`error.type = "unsupported_provider"` on PUT. An empty or malformed key, an unknown
method, a missing or malformed field, malformed JSON, or an order that is not an
exact permutation of the current provider set returns **400** with
`error.type = "invalid_request_error"`. Other storage failures return **500**
in the same error envelope. PUT bodies reject unknown fields.

### Providers and access methods

`GET /v1/admin/providers` lists what an owner can bring. The list comes from octolib
(`src/llm/account.rs`), so a new provider or plan needs only a new octolib version:

```json
{
  "providers": [
    {
      "id": "zai",
      "label": "Z.ai",
      "methods": [
        { "id": "api", "label": "API key", "secret": "api_key", "fields": [], "coding_tools_only": false },
        { "id": "coding-plan", "label": "Coding Plan", "secret": "api_key", "fields": [], "coding_tools_only": false }
      ]
    }
  ]
}
```

- `method` in the PUT body is the `id` of one of these methods; without it the key
  is a plain API key (`api`). A plan's key works on the plan's own endpoint only, and
  octolib knows that endpoint. There is no way to pass a URL of your own.
- `secret` says what `key` holds: `api_key`, or `service_account` for the JSON key
  file of a Google Cloud service account. `chatgpt_login` takes no key: see the next
  section.
- `fields` lists what a method needs beside the key, such as Cloudflare's
  `account_id`. Send the values as `"fields": {"account_id": "…"}`.
- `coding_tools_only` marks a plan that its maker sells for coding tools and may
  restrict for other use.

A provider that runs on an owner's credential reads nothing from OctoHub's
environment. Your own `ZAI_API_URL`, for example, does not change where an owner's
Z.ai key goes.

### Sign-in instead of a key

ChatGPT plans have no key. The owner signs in on OpenAI's page, and OctoHub stores
the session in place of a key:

1. `POST /v1/admin/owners/:owner/credentials/chatgpt/sign-in` with
   `{"app_name":"your app"}` returns `{"url":"…","state":"…"}`. The name is what
   ChatGPT suggests for your app on its approval page. Keep `state` and send the
   owner to `url`.
2. After the approval the browser goes to an address that starts with
   `http://127.0.0.1:47811/callback`. OpenAI accepts only such an address, and nothing
   answers there, so the owner sees an error page and copies its address.
3. `PUT` the same path with `{"state":"…","callback_url":"<that address>"}` returns the
   stored credential. A wrong address, or a `state` that is older than 30 minutes or
   belongs to another owner, returns **400**.

`state` is encrypted and OctoHub keeps no copy, so any instance can finish the sign-in.

OctoHub renews the session before it ends, one renewal at a time per owner, also
across instances that share a MySQL or PostgreSQL database. When ChatGPT refuses to
renew it, requests fail with 401 and `last_error` says that the owner has to sign in
again.

### Routing and usage

BYOK applies to chat requests on `/v1/completions` and `/v1/chat/completions`,
including buffered chat SSE. `auto` is resolved first, and the key's
`allowed_models` still applies to both the requested name and the alias it
resolves to. For a direct `provider:model`, OctoHub uses the owner's key for that
provider if there is one, and your own ("platform") key otherwise. Embeddings,
media, and evaluations always run on the platform keys.

The lanes an owner's key may take come from
[`[byok]`](./03-configuration.md#lanes-for-users-own-keys-byok). An `auto` map
entry may name a `[byok.models]` alias or a `provider:model`; it is skipped while
the owner has no key for it.

A lane is one `provider:model` entry of an alias. If the owner has no key for any
lane of the model, the request runs on the platform keys as usual; but a model
that only owners' keys may run (listed only in `[byok.models]`, or allowed by a
`provider:*` entry) returns 403. If the owner has a key for at least one lane,
OctoHub uses only the lanes the owner has keys for, in the order of the keys'
`position`; lanes on the same key keep their order in the config file.

These requests don't count toward the provider's rate windows. Random rotation,
provider cooldowns, and the provider that served the previous turn don't change
their order. Owner and provider concurrency limits still apply.

After a 401, 403, 429, 5xx, upstream timeout, or transport failure, OctoHub tries
the owner's next lane, whatever `server.failover_on_error` says. It tries each
lane once, before the client gets any response, and never falls back to a platform
key. When every lane has failed, the response has the last upstream status and
says `Your <label> failed: <upstream message>`, for example `Your Z.ai Coding Plan key
failed` or `Your ChatGPT sign-in failed`. Transport errors use 502; upstream
timeouts use 504. A local provider queue timeout remains 503. Other upstream 4xx
errors stop the request. Credential decryption failures fail the request without
calling any lane.

A successful BYOK call has `"byok":true` in its `usage`, in the response and in the
stored row; platform calls don't have the field. A chat SSE stream shows it in the
usage chunk, so only with `stream_options.include_usage`; the stored row has it
either way. The provider's token cost is in `usage.cost` in the stored row and in
`/v1/completions` responses; chat responses have only the token counts and `byok`.
If you charge a fee for BYOK requests, bill it in your own backend; OctoHub does
not. Set the fee in
[`[byok].request_cost_usd`](./03-configuration.md#lanes-for-users-own-keys-byok) and
responses report it as `usage.cost`, so a client that adds up its costs sees what you
charge. The stored row keeps the provider's cost.
