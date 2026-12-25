# 02 — Installation

## Requirements

- **Rust** 1.95 or newer (the locked dependencies need it; see
  [`Cargo.toml`](../Cargo.toml))
- A C toolchain and `make`, for the bundled SQLite and the jemalloc allocator
  (to link your own SQLite, see [Disabling bundled SQLite](#disabling-bundled-sqlite))
- On Linux: `pkg-config` and the OpenSSL headers, for the MySQL driver
- ~50 MB of disk for the release build

## Build from source

```bash
git clone <your-octohub-fork> octohub
cd octohub
cargo build --release
```

You get the binary at `target/release/octohub`.

For development:

```bash
cargo build              # debug build, faster compile, slower runtime
cargo check              # type-check only, fastest
cargo test               # run the test suite
cargo clippy --all-targets -- -D warnings   # lint (the project uses -D warnings)
cargo fmt --all -- --check                 # format check
```

CI fails on any clippy warning or unformatted code. The contributor rules are
in [`AGENTS.md`](../AGENTS.md).

## First run

Without a config file OctoHub starts on defaults and environment variables and
has no model aliases. The minimum useful config is:

```toml
# octohub.toml
[server]
host = "127.0.0.1"
port = 8080
api_key = "your-master-secret"   # protects /v1/admin/*
db_url = "sqlite://octohub.db"   # SQLite, MySQL, or PostgreSQL DSN

[models]
"minimax-m2.7" = ["minimax:minimax-m2.7"]
```

Start the server:

```bash
export MINIMAX_API_KEY="your-minimax-key"      # provider keys come from the environment
./target/release/octohub -c octohub.toml
# or, to override [server] host/port
./target/release/octohub -c octohub.toml --bind 0.0.0.0:8080
```

OctoHub reads a config file only when you pass it with `-c`.

You should see a startup line: readable text in a terminal, JSON when the
output goes to a file or a pipe:

```json
{"timestamp":"...","level":"INFO","message":"octohub starting","version":"<version>","bind":"127.0.0.1:8080","db":"sqlite","admin_auth":true,"providers":"none","models":1,"embed_models":0,"media_models":0,"metrics":true,...}
```

(See [07 — Observability](./07-observability.md) for the full list of
startup fields.)

Hit the health endpoint to confirm the server is up:

```bash
curl http://127.0.0.1:8080/health
# → {"status":"ok"}
```

## CLI flags

The binary accepts:

| Flag | Effect |
|---|---|
| `-c`, `--config <PATH>` | Path to a TOML config file. If omitted, OctoHub uses only defaults and environment variables, even if `octohub.toml` is in the current directory. |
| `--bind <HOST:PORT>` | Override `[server].host` and `[server].port` from the config and `OCTOHUB_HOST` / `OCTOHUB_PORT`. |

If the value is not `HOST:PORT`, OctoHub prints an error and does not start.

## Database setup

OctoHub creates its tables the first time it connects. **You don't run any
migration yourself**; the `CREATE TABLE IF NOT EXISTS` statements are in
[`src/storage/sqlite.rs`](../src/storage/sqlite.rs). To choose between SQLite,
MySQL, and PostgreSQL, see [03 — Configuration](./03-configuration.md#database).

For MySQL or PostgreSQL, make sure the database exists and the user has
`CREATE TABLE` and `ALTER TABLE` privileges. SQLite needs no setup
beyond a writable directory.

## Disabling bundled SQLite

By default the build compiles SQLite into the binary, so the host doesn't need
it installed. To link against the SQLite library on your host instead, remove
`bundled` from the `rusqlite` line in `Cargo.toml`:

```toml
rusqlite = { version = "<version>", features = ["fallible_uint"] }   # `bundled` removed
```

## Verifying the install

A quick end-to-end check:

```bash
# 1. Health
curl -s http://127.0.0.1:8080/health

# 2. Create a client key (uses the master key from config)
KEY=$(curl -sX POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer your-master-secret" \
  -H "Content-Type: application/json" \
  -d '{"name":"smoke-test"}' | jq -r .key)

# 3. Make a completion
curl -sX POST http://127.0.0.1:8080/v1/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"minimax-m2.7","input":"hello"}'
```

If step 3 returns a 4xx, jump to [10 — Troubleshooting](./10-troubleshooting.md).

## Updating

```bash
git pull
cargo build --release
```

Restart the server. When it connects, it adds any missing tables and columns
itself (the `ensure_column` calls in `src/storage/sqlite.rs`). If you're
upgrading from a very old version, back up the DB first.
