# 04 — Authentication

OctoHub has **two kinds of key and checks them separately**: client keys open
the client API, and the master key opens the admin API. A client key never works
as a master key, or the other way round. Two routes outside `/v1/admin/` take the
master key as well: `POST /v1/tokens` accepts only the master key, and
`GET /v1/models` accepts either one.

Source: [`src/auth.rs`](../src/auth.rs).

## The two systems at a glance

| | **Client** | **Admin** |
|---|---|---|
| **Endpoints** | `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/evaluations`, `/v1/images/generations`, `/v1/videos`, `/v1/audio/*`, `/v1/media/*`, `/v1/models` | `/v1/admin/*`, `/v1/tokens`, `/v1/models` |
| **Where the key comes from** | `api_keys` table in the database | `server.api_key` in `octohub.toml`, or `OCTOHUB_MASTER_KEY` |
| **Checked by** | `authenticate_client()` | `authenticate_admin()` |
| **Header expected** | `Authorization: Bearer <token>` | `Authorization: Bearer <token>` |
| **If no key configured** | Always 401 — client endpoints never run unauthenticated | The admin API is disabled (401); the server logs a warning and keeps running |
| **Failure response** | `{"error":{"message":"Invalid, expired or revoked API key","type":"invalid_request_error"}}`, or `Missing API key` when there is no `Bearer` token | `{"error":{"message":"Invalid or missing admin API key","type":"invalid_request_error"}}` |
| **On success** | The request proceeds, and the key's `id` is stored with every completion, embedding, evaluation and media job | The request proceeds |

## The "no key configured" case

A common source of confusion: **leaving `api_key` empty in `octohub.toml`
does not disable authentication**. It only disables the **admin** layer.

- Client endpoints **always require a key** from the `api_keys` table. There is
  no bypass. While the table is empty, every client request returns 401.
- Admin endpoints return 401, apart from the
  [empty-token edge case](#admin-auth-in-detail) below.

The server tells you at startup that the master key is empty:

```
WARN Master API key is empty (server.api_key). Admin endpoints disabled.
```

If you see this line and want to use the admin API, set `api_key`.

## The bearer parsing rule

Both kinds of key are read from the header the same way:

- `Authorization: Bearer <token>` → the token is `<token>`
- `Authorization: <token>` (no `Bearer ` prefix) → no token, authentication
  fails
- Header missing → no token, authentication fails
- Empty `Bearer ` (token missing) → the token is an empty string, and **an empty
  token matches an empty master key**. Don't rely on this; set a master key.

So clients must send the literal `Bearer ` prefix, including the space. The
OpenAI SDKs do this by default.

## Client auth in detail

For each client request OctoHub does the following:

1. Extract the bearer token.
2. For an ordinary key, look up its stored secret. For an expiring key, look up its ID, verify its authentication code, and compare the expiry with the database clock.
3. If the key is found **and** its `status` is `active`, let the request
   through. Otherwise return 401.
4. A revoked or expired key gets the same 401 as a key that never existed.

The key's `id` appears in the request's log line as `api_key_id` and in every
row the request stores.

### Lifecycle of a client key

1. **Created** via `POST /v1/admin/keys` — see [06 — Admin API](./06-api-admin.md).
   The full key value is returned **once** in the `key` field; subsequent
   reads return only `key_hint` (the last four characters, e.g. `"...xY9z"`).
2. **Active** by default. Stored with `status = "active"` and
   `allowed_models` either `NULL` (unrestricted) or a list.
3. **Expired** when the database clock reaches the optional Unix timestamp `expires_at`. OctoHub checks an expiring key again after any queue wait, right before it makes the paid call. On a WebSocket, every message needs a key that is still valid.
4. **Revoked** via `POST /v1/admin/keys/:id/revoke`. Sets
   `status = "revoked"`. Revocation is **immediate and non-reversible**
   in the current schema — there is no "unrevoke" endpoint.

An ordinary key contains 32 random bytes encoded as unpadded base64url. An expiring key is an opaque bearer derived from a separate 32-byte random secret. The last four characters identify either kind in admin views.

## Per-key model allow-lists

Each client key can have an `allowed_models` list. There are three cases:

| `allowed_models` | Behavior |
|---|---|
| `None` (field absent at creation) | Unrestricted. Every model request is permitted. |
| `Some(["a", "b", "c"])` | Only these exact `model` strings are permitted. Match is **case-sensitive** and **exact** against the request's `model` field **as-sent** — i.e. whatever the client put in the JSON, before OctoHub resolves the alias. For `"model": "auto"`, both `auto` and the alias it resolves to must be on the list. |
| `Some([])` (empty list) | Lockout. **Every model request returns 403.** This is the right tool for disabling a key without revoking it. |

One entry is not matched exactly: `provider:*` allows that provider's models,
but only on the owner's own provider key. See
[06 — Admin API](./06-api-admin.md#post-v1adminkeys--create).

A model that is not on the list returns **`403 Forbidden`** with the model name
in the message:

```json
{
  "error": {
    "message": "model 'gpt-4o' is not permitted for this API key",
    "type": "invalid_request_error"
  }
}
```

### Matching against the request's `model` field

A common mistake: a key with `allowed_models = ["minimax-m2.7"]` does
**not** automatically allow `minimax:minimax-m2.7`, and vice versa. The
list must contain the exact string the client sends. If you want to
allow a mapped alias *and* a direct provider call, list both:

```bash
curl -sX POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer your-master-secret" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "internal",
    "allowed_models": ["minimax-m2.7", "minimax:minimax-m2.7"]
  }'
```

### Allow-list use cases

- **Isolate teams** — the `frontend` key can only hit the cheap/fast
  model; the `eval-pipeline` key is the only one allowed to call the
  expensive reasoning model.
- **Usage per model** — the usage report counts per key, not per model. Give
  each key a single model, and you see usage per model.
- **Kill switch without revocation** — `allowed_models: []` for a
  customer that disputed a charge. They can't be billed for new calls,
  the key record stays intact for audit.

## Admin auth in detail

The admin check compares the token with the master key:

```rust
extract_bearer(header) == Some(master_key)
```

There is no hashing and no database lookup. To change the master key, edit
`[server].api_key` and send the process a SIGHUP (Unix), or restart it. If you
set the key with `OCTOHUB_MASTER_KEY`, you have to restart.

**The empty-master-key edge case** — if `api_key = ""` and a client sends
`Authorization: Bearer ` (with a literal space and no token), the empty
strings compare equal and admin access is granted. Don't leave
`api_key` empty in production.

## Setting up auth end-to-end

```bash
# 1. Put a strong master key in octohub.toml
[server]
api_key = "lkAbaTWoBs6HLVG2Kf46"   # openssl rand -base64 24

# 2. Start the server — the startup line should show admin_auth=true
./target/release/octohub -c octohub.toml
# {"level":"INFO","message":"octohub starting","admin_auth":true,...}

# 3. Create your first client key
curl -sX POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer lkAbaTWoBs6HLVG2Kf46" \
  -H "Content-Type: application/json" \
  -d '{"name":"default"}'
# → {"id":1,"key":"nYwT8kQ2v…","key_hint":"...xY9z","status":"active",
#    "allowed_models":null,"created_at":1717171717}

# 4. Use the client key
curl -sX POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer nYwT8kQ2v…" \
  -H "Content-Type: application/json" \
  -d '{"model":"minimax-m2.7","input":"hello"}'
```

The `key` value is the **only** time the full token is shown. Store it
in your secret manager immediately. Re-issuing requires revoking the old
key and creating a new one (no rotation endpoint).

## Common auth mistakes

| Symptom | Cause |
|---|---|
| 401 with "Missing API key" | The `Authorization` header is missing, or it has no `Bearer ` prefix |
| 401 with "Invalid, expired or revoked API key" on a brand-new key | The key was typed wrong, its `expires_at` has passed, or you sent the master key to a client endpoint |
| 401 on **all** admin endpoints after editing config | `[server].api_key` is empty in the config the server actually loaded. Check the path passed to `-c`. The startup line shows `admin_auth=true|false`. |
| 403 with "model 'X' is not permitted for this API key" | The key's `allowed_models` is set and doesn't contain the literal `model` string you sent. See the matching section above. |
| 401 on admin endpoints when the master key is right | The header is `Authorization: Token …` instead of `Authorization: Bearer …`. OctoHub requires the `Bearer ` prefix. |
| Client request hangs, then returns 503 | Auth succeeded, but the provider is at its concurrency limit and no slot came free within `provider_queue_timeout_secs` (60 by default). See [03 — Configuration](./03-configuration.md#providersname). |
