# 10 — Troubleshooting

Find your symptom or error message below; each entry says what causes it and how to
fix it.

## Startup

### Server starts but logs `WARN Master API key is empty`

There is no master key. The server keeps running, but **every admin endpoint
returns 401**.

Fix: set `[server].api_key` in `octohub.toml` or the `OCTOHUB_MASTER_KEY`
environment variable, and restart. If the key is already in the file, the server
is reading another file or none: it loads a config only if you pass it with
`-c octohub.toml`. Also check the `OCTOHUB_*` env overrides documented in
[03 — Configuration](./03-configuration.md#environment-variables).

### Bind fails / "Address already in use"

Another process is on `host:port`. Common offenders: a second OctoHub
instance, a leftover dev server, or another tool on 8080/9090.

```bash
lsof -iTCP:8080 -sTCP:LISTEN
```

Either kill the other process or change `[server].port` /
`[metrics].bind`.

### SQLite "unable to open database file"

- The directory doesn't exist. SQLite needs a writable directory
  before it can create the file.
- Filesystem permissions. The user running the binary can't write to
  the configured path.
- SELinux / AppArmor. On RHEL/Fedora in enforcing mode, non-default
  paths need a custom policy.

Quick check:

```bash
touch octohub.db && ls -la octohub.db
```

If that fails, fix the directory before starting the server.

### MySQL / Postgres connection refused

- Wrong host/port: `mysql://root:secret@localhost:3306/octohub` —
  check the actual MySQL bind.
- Auth failure: the user `octohub` doesn't exist, or the password is
  wrong.
- The database `octohub` doesn't exist. OctoHub creates tables but
  assumes the database itself is there.
- TLS: OctoHub connects to PostgreSQL without TLS, whatever `sslmode` says. If
  your server requires TLS, use a local connection or open a tunnel.

The startup line includes `db="mysql"` or `db="postgres"` — if you see
`db="sqlite"` the server is not using the config you expect.

## Auth

### `401 Missing API key` on a client call

The `Authorization` header is missing or doesn't start with `Bearer ` (with the
space). Check that your code passes the client key to the SDK or HTTP client.

### `401 Invalid, expired or revoked API key`

Three common causes:

1. The key was revoked or has expired. List the keys to check:
   ```bash
   curl -s http://127.0.0.1:8080/v1/admin/keys \
     -H "Authorization: Bearer $MASTER" | jq '.data[] | {id, name, status, expires_at}'
   ```
2. You sent the master key. Client endpoints accept only client keys.
3. The key was typed wrong. If you no longer have it, revoke it and create a new
   one; OctoHub shows the full key only once, when you create it.

### `403 model 'X' is not permitted for this API key`

The key has an `allowed_models` list and the model name you sent isn't
in it. The match is **case-sensitive and exact** against the `model`
field as-sent.

Fix: send a model name that is in the list, or change the list. The key stays the
same. The new list replaces the old one, so include every name the client sends,
as an alias or as `provider:model`; `null` allows all models:

```bash
curl -sX POST http://127.0.0.1:8080/v1/admin/keys/$ID/models \
  -H "Authorization: Bearer $MASTER" \
  -d '{"allowed_models": ["minimax-m2.7", "voyage"]}'
```

### Admin endpoints all return 401

Either the server has no master key, or you're sending a different one. The startup
line tells you which: `admin_auth=false` means the server has none,
`admin_auth=true` means it has one. If `OCTOHUB_MASTER_KEY` is set, it replaces
the key in the config file.

## Models and resolution

### `400 Failed to resolve model 'X'`

The `model` in your request is not an alias in `[models]`, and it is not a
`provider:model` name either. For `/v1/embeddings` the message says
`Failed to resolve embedding model 'X'`, and the table is `[embedding_models]`.

Fix: add an alias in the right table, or change your client to send a
`provider:model` string directly.

### `400 Provider 'X' not available`

OctoHub doesn't know the provider name before the colon. Most often it is a typo.
Check the name against the list at
[09 — Providers](./09-providers.md).

## Upstream calls

### `Provider 'X' chat_completion failed: …`

The call to the provider failed. The provider's own error is at the end of the
message. A 4xx from the provider keeps its status; any other failure comes back as
500. Common cases:

- **`500`, `… API key not found in environment variable …`** — the server has no
  key for this provider. OctoHub reads provider keys from its own environment
  (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.), so set it where the server runs
  and restart.
- **`401`** — the provider rejected its key: it is wrong or revoked. Your OctoHub
  client key is fine.
- **`429`** — you hit the provider's rate limit.
  Add a `[providers.<name>].concurrency` cap to smooth bursts, or back
  off client-side.
- **`500` with a `5xx` from the provider in the text** — provider outage.

With `expose_upstream_errors = false`, clients get only a general sentence. The
provider's text is then in the server log; find it by the `X-Request-Id`.

### Client request hangs, then fails with 503 or 504

With 503, the provider's `concurrency` limit was reached and no slot came free
within `provider_queue_timeout_secs` (60 by default). With 504, the provider did
not answer within `upstream_timeout_secs` (360 by default).

What to check:

1. Is `[providers.<name>]` set with a `concurrency` cap? Check the
   startup line: `providers=ollama:4,openai:32` lists the caps.
2. Are upstream calls actually completing? Hit the provider directly
   and confirm.
3. Are long calls taking up all the slots? Check
   `octohub_provider_in_flight` on the metrics endpoint.

Fixes:

- Raise the cap (or remove the section entirely).
- Increase `provider_queue_timeout_secs` if queued requests should wait longer.
- Increase `upstream_timeout_secs` only when legitimate provider operations
  need more than the default six minutes.

### Metrics endpoint unreachable (connection refused)

If OctoHub can't open the metrics port, it logs `metrics endpoint bind failed` and
keeps serving the API without metrics.

Look for that warning, and check that nothing else uses the `[metrics].bind`
address. Don't rely on the line `metrics endpoint listening bind=…`: OctoHub
prints it even when opening the port failed. Also check `[metrics].enabled`; and
remember that the default `127.0.0.1:9090` can't be reached from another machine.

## Storage

### Schema drift after upgrade

A new version adds the tables and columns it needs when it first connects. You
don't have to run anything.

If you think a column is missing, restart the server and watch the startup logs
for database errors. The schema is in `src/storage/sqlite.rs`,
`src/storage/mysql.rs`, and `src/storage/postgres.rs`.

### Query is slow

Most likely the tables have grown large. OctoHub stores every successful call in
`completions`, `embeddings`, `evaluations`, and `media` and **never deletes old
rows**. Your options:

- A periodic `DELETE FROM completions WHERE created_at < ?` job
  (whatever cutoff you want).
- Partitioning (PostgreSQL) on `created_at`.
- A separate metrics-only store: copy the counts you need to a
  long-term store and prune the source.

Two things to know before you delete: usage reports no longer count the deleted
rows, and a conversation can't be continued from a deleted completion. OctoHub then
ignores the `previous_completion_id` and the model sees only the new input. If an
earlier turn is missing, the request fails.

### MySQL `Incorrect datetime value` on insert

The `created_at` column is a Unix timestamp (BIGINT). If you see
datetime errors, someone ran a manual `ALTER TABLE` and changed the
type. Revert it, or drop and re-init the schema (will lose data).

## Observability

### No `req_id` in the log line

Either:

- The line isn't about a request. Startup and background lines have no `req_id`.
- The log level is `warn` or above. The request fields belong to the `info` level,
  so they are missing on warnings and errors too. Use `RUST_LOG=info` or
  `[logging].level = "info"`.

### Metrics endpoint returns 404 for everything except `/metrics`

That is correct: the metrics port serves only `/metrics`. The API is on the main
port. If you want a single port for everything, put both behind the
same reverse proxy.

### `octohub_provider_permits_available` is missing for a provider

The provider isn't in `[providers.<name>]` with a positive
`concurrency`. OctoHub reports free slots only for providers with a limit. To get
the metric, set one:

```toml
[providers.openai]
concurrency = 30
```

### Prometheus scrape returns garbage / wrong format

The endpoint returns `text/plain; version=0.0.4` — the Prometheus
text format. A tool that expects JSON can't read it.

## Logs are unreadable in production

`format = "auto"` picks `pretty` only when stdout is a TTY. In a
container, stdout is **not** a TTY, so you'll get JSON, which log collectors
expect. If you want pretty output in a non-TTY
context (e.g. piped to `tee`, a log file, or journald), set
`format = "pretty"` or `OCTOHUB_LOG_FORMAT=pretty`. OctoHub writes ANSI color
codes only to a terminal, so files and container logs stay clean in either format.

## Something's broken and it's not in this list

1. Grab the `X-Request-Id` from the failing response.
2. Grep your server logs for that id. You'll get the lines for this request,
   errors included.
3. If there is no line, the request didn't reach the server: look at the network,
   the reverse proxy, or DNS.
4. For a 5xx, read the whole error message, in the response or in the log. The
   cause is at the end.
5. For a 4xx, the message says what is wrong: the request, a key, or a limit.

If many requests are affected, look at the metrics. `octohub_requests_total` by
`route` and `status` shows which calls fail, and
`octohub_request_duration_seconds` by `route` shows which ones are slow.
