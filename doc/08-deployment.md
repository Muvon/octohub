# 08 — Deployment

Your binary builds and your config loads. This page covers how to run OctoHub in
production: supervision, reverse proxy, shutdown, containers, and backups.

## Picking a host

OctoHub runs on:

- Linux x86_64 / aarch64 (glibc and musl)
- macOS (Apple Silicon, aarch64)
- Windows x86_64 / aarch64 (CI runs the tests on Windows; config reload with
  SIGHUP and port sharing work only on Unix)

It needs tens of MB of RAM. Almost all disk space goes to your database.

## Single-user / single-host (default)

The sample `octohub.toml` listens on `127.0.0.1:8080` and uses SQLite. That works
for:

- A laptop dev setup
- A single-box install where the proxy and its callers share a host
- Container side-cars that talk to localhost

```bash
./target/release/octohub -c octohub.toml
# {"level":"INFO","message":"octohub starting","bind":"127.0.0.1:8080",…}
```

Nothing further to do.

## Production / multi-host

You'll want:

1. **A real database** — Postgres or MySQL. SQLite is fine for
   single-process, low-write workloads, but the moment you have
   multiple OctoHub instances hitting the same DB, switch to a network
   DB. See [03 — Configuration](./03-configuration.md#database) for DSN
   formats.
2. **`host = "0.0.0.0"`** to listen on all interfaces, or whatever
   internal IP the reverse proxy talks to.
3. **A reverse proxy** in front (see below).
4. **Process supervision** — systemd unit, Kubernetes Deployment, or
   equivalent. OctoHub doesn't daemonize itself.
5. **Persistent disk for the SQLite file**, if you keep SQLite.

### systemd unit

```ini
# /etc/systemd/system/octohub.service
[Unit]
Description=OctoHub LLM proxy
After=network.target

[Service]
Type=simple
User=octohub
Group=octohub
WorkingDirectory=/var/lib/octohub
ExecStart=/usr/local/bin/octohub -c /etc/octohub/octohub.toml
# Provider API keys, OCTOHUB_CREDENTIALS_KEY
EnvironmentFile=/etc/octohub/octohub.env
Restart=always
RestartSec=5
# Longer than server.shutdown_timeout_secs (900 by default)
TimeoutStopSec=960
# Hardening
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths=/var/lib/octohub
AmbientCapabilities=
CapabilityBoundingSet=
# Open file limits
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

What to back up is listed under [Backup](#backup).

## Running behind a reverse proxy

OctoHub speaks plain HTTP/1.1 and HTTP/2 and detects which one the client uses.
Put it behind nginx, Caddy, Envoy, ALB, or whatever you already use.

### Caddy

```caddyfile
api.example.com {
    reverse_proxy 127.0.0.1:8080 {
        header_up X-Forwarded-For {remote_host}
    }
}
```

If you go this route, set `trust_forwarded_for = true` in
`octohub.toml` so the `remote` log field reflects the real client IP
rather than the proxy's loopback address. See
[X-Forwarded-For](#x-forwarded-for) below.

### nginx

```nginx
upstream octohub {
    server 127.0.0.1:8080;
    keepalive 16;
}

server {
    listen 443 ssl http2;
    server_name api.example.com;

    ssl_certificate     /etc/letsencrypt/live/api.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/api.example.com/privkey.pem;

    # Pass request and response bodies straight through.
    proxy_buffering off;
    proxy_request_buffering off;
    proxy_read_timeout 600s;
    proxy_send_timeout 600s;

    location / {
        proxy_pass http://octohub;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

Settings worth knowing:

- `proxy_read_timeout 600s` — OctoHub sends nothing until the whole answer is
  ready, and long outputs can take minutes. nginx's default of 60s would cut the
  request off.
- `proxy_buffering off`, `proxy_request_buffering off` — nginx passes bodies on as
  they arrive instead of collecting them first. This does not give you token
  streaming; OctoHub sends each answer in one go.
- `client_max_body_size` — nginx rejects bodies over 1 MB by default. Raise it to
  OctoHub's own limit: 16 MiB, or 28 MiB if clients upload media.
- `X-Forwarded-For` — `$proxy_add_x_forwarded_for` adds the client's address
  after whatever the client sent, and OctoHub reads the first entry. If clients
  must not be able to choose the address in your logs, use `$remote_addr`
  instead and clear the `Forwarded` header.
- WebSocket — to use `GET /v1/completions`, also set `proxy_http_version 1.1` and
  pass on the `Upgrade` and `Connection` headers.
- Clients can use HTTP/2 to nginx. nginx talks HTTP/1 to OctoHub, which works.

## TLS

OctoHub does not do TLS itself; let the reverse proxy handle it. Native TLS is
not planned.

## Health checks

Two endpoints useful to a load balancer / orchestrator:

- `GET /health` — process is alive. **No auth.** `200 OK` with
  `{"status":"ok"}`. Suitable for `livenessProbe` in Kubernetes.
- `GET /v1/admin/keys` with the master key — the key is right and the database
  answers. Suitable for `readinessProbe`.

There is no separate `/ready` endpoint. Don't use a real completion or embedding
as a readiness check: it costs money, and your server would count as not ready
whenever a provider has a bad minute.

## Shutdown and restarts

Source: `src/server.rs`. On `SIGTERM` or `SIGINT` (Ctrl-C on Windows)
OctoHub finishes the requests it is working on before it exits:

1. The listening socket closes at once — new connections are refused
   (or go to another process sharing the port, below).
2. Every connection serving a request finishes it and closes. HTTP/2
   connections get a `GOAWAY`; idle connections close immediately, idle
   WebSockets with code `1001`.
3. Once none are left the process exits `0`.

This takes at most `server.shutdown_timeout_secs`
(`OCTOHUB_SHUTDOWN_TIMEOUT_SECS`, default 900, must be > 0). OctoHub uses the
value in force when the signal arrives, so a SIGHUP reload counts. If connections
are still open after that, it logs `drain timed out with connections still open`
with their number in `connections` and exits non-zero.

Size it to the longest request OctoHub admits, not to
`upstream_timeout_secs`: a request can wait in its owner queue
(`owner_queue_timeout_secs`), then for each candidate wait for a provider
slot (`provider_queue_timeout_secs`) and spend a full upstream window
(`upstream_timeout_secs`) before failing over to the next, if failover is on or
the alias is `ordered`. Roughly
`owner_queue + attempts × (provider_queue + upstream)`. The default 900 s
covers two attempts at the default timeouts.

Give the supervisor a longer stop timeout, such as `docker stop -t 960` for the
default 900 s. Otherwise it kills OctoHub while requests are still finishing.

This also works when OctoHub is PID 1 in a container; you don't need an init
process.

Media jobs survive a shutdown: OctoHub stores the job before it waits for the
result, so a client that lost its connection picks it up with
`GET /v1/media/{id}`. Completion, embedding and evaluation calls, and clients
waiting for a media result, need this time to finish.

### Sharing the port

The client listener sets `SO_REUSEPORT` (Unix), so a second process —
a new OctoHub, or a load balancer that also sets it — can bind the same
address while the old one still serves. The kernel spreads new
connections across every socket on the port; when one closes, the
others keep taking them.

## `X-Forwarded-For`

Source: `src/http_util.rs`. How OctoHub picks the `remote` address:

| `trust_forwarded_for` | `Forwarded` header | `X-Forwarded-For` header | Resulting `remote` log field |
|---|---|---|---|
| `false` (default) | any | any | TCP peer address |
| `true` | present, parseable | (ignored) | First `for=…` value |
| `true` | absent | present, first entry parses as IP | First comma-separated entry |
| `true` | malformed / no IP | absent | Falls back to peer |

IPv4 and bracketed IPv6 addresses both work.

### Security warning

**Only enable `trust_forwarded_for` behind a proxy you control, and make that
proxy overwrite the headers.** With it enabled, anyone whose headers reach
OctoHub unchanged can put any IP they want in your logs. This affects
*only* the `remote` log field — it does not affect auth or
rate-limiting — but it does make log-based abuse detection useless.

If your reverse proxy is on the same host (e.g. `127.0.0.1:8080`), the
peer is the proxy and you can leave `trust_forwarded_for = false` and
still know which client connected (via the proxy's logs).

## HTTP/1 keep-alive is disabled

OctoHub closes every HTTP/1 connection after the response (`Connection: close`,
set in `src/server.rs`). Otherwise a client could reuse a pooled connection that
a NAT or firewall silently dropped during a long gap between LLM calls. WebSocket
and HTTP/2 connections stay open.

For you this means a new TCP connection per HTTP/1 request, even if your SDK pools
connections, so each request pays for the TCP+TLS handshake. Next to the time an
LLM call takes, that is small.

## Container deployment

There's no official image. The build is straightforward:

```dockerfile
# Rust 1.95 or newer
FROM rust:<version>-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/octohub /usr/local/bin/octohub
COPY octohub.toml /etc/octohub/octohub.toml
WORKDIR /var/lib/octohub
RUN chown 65534 /var/lib/octohub
EXPOSE 8080
USER 65534
ENTRYPOINT ["/usr/local/bin/octohub", "-c", "/etc/octohub/octohub.toml"]
```

Put a `Dockerfile` like this at the repo root. When you run the container:

- Set `OCTOHUB_HOST=0.0.0.0`, or `host = "0.0.0.0"` in the config. The sample
  `octohub.toml` listens on `127.0.0.1`, which you can't reach from outside the
  container. For metrics, set `OCTOHUB_METRICS_BIND=0.0.0.0:9090`.
- Pass the provider API keys as environment variables.
- If you use SQLite, mount a volume at `/var/lib/octohub`; otherwise the database
  is gone with the container.

## Multiple instances

You can run more than one OctoHub against the same database. They share nothing
else. Be aware:

- **Per-provider concurrency limits are per-process.** If you set
  `concurrency = 4` for `ollama` and run two OctoHub instances, you
  get 8 concurrent requests to Ollama from the cluster, not 4. The
  limit is local to the process. To get a cluster-wide limit, you
  need an external rate-limiter in front. Provider rate windows, owner
  concurrency limits, provider cooldowns, and model health are per process too.
- **No leader election.** All instances serve traffic.
- **Prometheus** has to scrape each instance's metrics endpoint, or you need to put
  a sidecar / pushgateway in front.

## Database maintenance

OctoHub creates its tables on the first connection (see
[03 — Configuration](./03-configuration.md#database)). A newer version adds
missing tables and columns when it connects. It never runs `DROP` or destructive
migrations.

Useful queries (SQLite syntax):

```sql
-- Completions per day, last 7 days
SELECT
  strftime('%Y-%m-%d', created_at, 'unixepoch') AS day,
  COUNT(*) AS total
FROM completions
WHERE created_at > strftime('%s', 'now', '-7 days')
GROUP BY day ORDER BY day DESC;

-- Top 10 keys by output tokens
SELECT api_key_id, SUM(json_extract(usage, '$.output_tokens')) AS output_tokens
FROM completions
GROUP BY api_key_id ORDER BY output_tokens DESC LIMIT 10;
```

The full schema is in `src/storage/sqlite.rs`. The other two backends have the
same tables with their own column types.

## Backup

What's worth backing up:

| Asset | Why |
|---|---|
| `octohub.toml` | All your model mappings, provider concurrency limits, log format settings |
| The database | All API keys and stored calls; usage reports are computed from them |
| `OCTOHUB_CREDENTIALS_KEY` | Without it you can't decrypt the provider keys your owners stored |
| Your own provider API keys | OctoHub reads them from the environment and does not store them |
| TLS certs and reverse-proxy config | Standard |

You don't need to back up anything else. Logs go to stdout; to keep them, use a
log shipper.


### Verify a PostgreSQL deployment

Point `OCTOHUB_TEST_POSTGRES_URL` at a disposable database. Run `cargo test --locked postgres_ -- --ignored` on Unix to exercise expiring keys, owner policies, stored usage, HTTP startup and graceful shutdown. The test creates keys and usage records in that database. Requests that use the synchronous database driver run on blocking workers. The server opens the pool before starting Tokio and drops its final reference after runtime shutdown.
