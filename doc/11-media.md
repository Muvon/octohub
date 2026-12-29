# 11 — Media

OctoHub also makes images, videos, and speech, and transcribes audio, with the same
API keys, limits, and usage records as `/v1/completions`. Providers: `cloudflare`,
`elevenlabs`, `fal`, `higgsfield`, `minimax`, `openrouter`, `replicate`, `runway`.

For the design rationale behind these choices, see
[SPEC-media.md](./SPEC-media.md).

---

## Configuration

Each media alias has a list of `provider:model` entries ("lanes"). OctoHub starts
at a random lane and skips the ones whose rate limit is used up. With
`[routing.models].<alias> = "ordered"` it takes the first available lane instead,
and if the provider fails when the job is submitted, it tries the next one, even with
`failover_on_error` off. `[routing].default` does not apply to media aliases. Once
a provider has accepted a job, the job stays there:

```toml
[media_models]
"flux" = ["fal:fal-ai/flux/dev", "replicate:black-forest-labs/flux-1.1-pro"]
"veo"  = ["openrouter:google/veo-3.1"]
"tts"  = ["elevenlabs:eleven_flash_v2_5"]
```

A literal `provider:model` in a request bypasses the map, as it does elsewhere.

Concurrency and rate limits come from the same `[providers.<name>]` tables as for
chat models:

```toml
[providers.fal]
concurrency = 8
requests_per_minute = 60
```

Media calls don't count toward `tokens_per_minute` / `tokens_per_day`, because
media providers report no tokens. But if chat calls to the same provider have used
up a token window, OctoHub skips that provider for media too.

Optional size limits and timeouts:

```toml
[media]
max_source_bytes = 20971520       # 20 MiB cap on decoded inline uploads
max_response_bytes = 104857600    # 100 MiB
polling_interval_secs = 2
submit_timeout_secs = 120
```

How long a request waits for the result is set by `server.upstream_timeout_secs`.

To send a provider's calls to your own endpoint, for example a gateway:

```toml
[media_providers.fal]
api_base = "https://fal.internal.example"
```

This works for `elevenlabs`, `fal`, `openrouter`, `replicate`, and `runway`, with
**one custom endpoint per provider** in each deployment. OctoHub sets the
provider's environment variable from it at startup; if that variable is already
set, it wins.

OctoHub refuses to start with a bad media configuration, so you don't find out on
the first paid request. It checks for an unknown provider, a malformed
`provider:model`, an empty list, and an alias that is also in `[models]` or
`[embedding_models]`.

---

## Provider credentials

Provider keys come from the server's environment, as for the chat providers.
Clients can't send them.

| Provider | Variable |
|---|---|
| `cloudflare` | `CLOUDFLARE_API_KEY` and `CLOUDFLARE_ACCOUNT_ID` |
| `elevenlabs` | `ELEVENLABS_API_KEY` |
| `fal` | `FAL_API_KEY` |
| `higgsfield` | `HIGGSFIELD_API_KEY`, as `<key_id>:<key_secret>` |
| `minimax` | `MINIMAX_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `replicate` | `REPLICATE_API_KEY` |
| `runway` | `RUNWAY_API_KEY` |

If a key is missing, OctoHub still starts, so you can configure a provider before
you have its key. Requests that go to that provider return
`500 configuration_error`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/images/generations` | generate / edit / inpaint / vary an image |
| POST | `/v1/videos` | text-to-video, image-to-video, extend, edit |
| POST | `/v1/audio/speech` | text to speech |
| POST | `/v1/audio/transcriptions` | speech to text |
| GET | `/v1/media/{id}` | get a job's status and result |
| POST | `/v1/media/{id}/cancel` | ask the provider to cancel a job; not every provider can |
| GET | `/v1/media/models` | capabilities, parameter schema, price |

All take a client key, exactly like `/v1/completions`:

```bash
curl -sX POST http://127.0.0.1:8080/v1/images/generations \
  -H "Authorization: Bearer <client-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"flux","prompt":"a red panda astronaut","count":2,"size":"1024x1024"}'
```

**Not OpenAI-identical:** every endpoint takes JSON, never
`multipart/form-data`. Binary inputs are objects (below). Image edit, inpaint
and variation are the `mode` field on `/v1/images/generations` rather than
separate paths.

### Request fields

Shared by all four:

```jsonc
{
  "model": "flux",                    // alias, or "provider:model"
  "wait": true,                       // false returns without waiting for the job
  "provider_options": { "fal": { … } },
  "unsupported_parameters": "error"   // "error" (default) | "warn_and_drop"
}
```

Fields for each task:

```jsonc
// /v1/images/generations
{ "prompt": "…", "mode": "generate|edit|inpaint|variation",
  "source_images": [Source], "mask": Source,
  "count": 2, "seed": 42, "size": "1024x1024",
  "negative_prompt": "…", "output_format": "png|jpeg|webp|svg" }

// /v1/videos
{ "prompt": "…", "mode": "text_to_video|image_to_video|reference_to_video|extend|edit",
  "first_frame": Source, "last_frame": Source,
  "reference_images": [Source], "source_video": Source,
  "count": 1, "seed": 42, "duration_secs": 8.0, "size": "16:9",
  "negative_prompt": "…", "output_format": "mp4|webm|mov" }

// /v1/audio/speech
{ "input": "…", "voice": "alloy", "language": "en", "instructions": "…",
  "speed": 1.0, "duration_secs": 30.0,
  "output": { "format": "mp3", "sample_rate_hz": 24000, "channels": 1 } }

// /v1/audio/transcriptions
{ "audio": Source, "language": "en", "prompt": "…",
  "timestamp_granularities": ["segment", "word"] }
```

`size` accepts `"1024x1024"` (exact dimensions) or `"16:9"` (aspect ratio).
Anything else is a 400.

`duration_secs` on `/v1/audio/speech` is the length of music and sound effects. A
speech model has no such setting: its clip is as long as the text.

### Binary inputs

```jsonc
{ "type": "url",    "url": "https://…", "media_type": "image/png" }
{ "type": "base64", "data": "iVBORw0…", "media_type": "image/png" }
```

`file`, `provider_file` and `object_storage` are rejected: a client-supplied
path would read the *server's* filesystem.

A base64 input may be up to `media.max_source_bytes` after decoding; OctoHub checks
this before it calls a provider. The whole request body may be larger than the
16 MiB allowed for completions: it has room for one input of that size in base64,
plus 1 MiB (28 MiB at the default). The database never gets the input's bytes, only
its type and size.

### Provider-native parameters

Portable fields (`prompt`, `count`, `seed`, `size`, `duration_secs`,
`negative_prompt`, `output_format`) mean the same for every provider. Put anything
else under the provider's name, and OctoHub passes it on as it is:

```jsonc
"provider_options": {
  "fal": {
    "input": { "num_inference_steps": 28, "guidance_scale": 3.5 },
    "field_map": { "prompt": "text" },
    "webhook": "https://my-app.example/hooks/fal"
  }
}
```

`field_map` is for endpoints that use other field names: here your `prompt` is sent
as `text`. It works for `fal`, `higgsfield`, and `replicate`.

If an alias has several providers, send the options for all of them. OctoHub
passes on only those of the provider it picked:

```jsonc
"provider_options": { "fal": {…}, "replicate": {…} }
```

`unsupported_parameters` decides what happens when the provider doesn't support a
parameter. `"error"` refuses the request before it costs anything; use it in
production. `"warn_and_drop"` leaves the parameter out and returns a warning; use it
when the providers of an alias support different parameters.

`provider_options.<provider>.cost_estimate` is rejected, because the server works
out the price.

---

## Responses

Every task returns the same object, whether the job is finished or still running:

```jsonc
{
  "id": "med_3f0c…",
  "object": "media",
  "task": "text_to_image",
  "status": "succeeded",
  "model": "fal-ai/flux/dev",
  "provider": "fal",
  "progress": 1.0,
  "artifacts": [
    { "kind": "image", "media_type": "image/png",
      "source": { "type": "url", "value": "https://…" },
      "size_bytes": 812345, "expires_at": 1767225600 }
  ],
  "usage": {
    "line_items": [ { "unit": "images", "quantity": 2, "cost": 0.08 } ],
    "provider_reported_cost": 0.08,
    "estimated_cost": null,
    "cost": 0.08,
    "cost_source": "provider",
    "currency": "USD"
  },
  "warnings": [],
  "safety": { "status": "passed", "filtered_count": 0, "reasons": [] },
  "error": null,
  "created_at": 1767225000,
  "completed_at": 1767225042
}
```

Inline artifacts arrive as `{"type": "inline_base64", "value": "…"}`.
Transcriptions add a `result` object with `text`, `language`, `segments` and
`words`.

**`202 Accepted`** means the job is still running — same body, `status` of
`queued` or `running`, empty `artifacts`. You get it with `wait: false`, or when
the job takes longer than `server.upstream_timeout_secs`. That is not a failure: the
job goes on, and you get the result with its id. Some providers, such as
ElevenLabs, answer in the same call; then you get `200` with the result even with
`wait: false`.

```bash
# submit without waiting
curl -sX POST http://127.0.0.1:8080/v1/videos \
  -H "Authorization: Bearer <client-key>" \
  -d '{"model":"veo","prompt":"a boat at dawn","duration_secs":8,"wait":false}'
# → 202 {"id":"med_3f0c…","status":"queued"}

# poll until the job is finished
curl -s http://127.0.0.1:8080/v1/media/med_3f0c… \
  -H "Authorization: Bearer <client-key>"
# → 200 {"status":"succeeded","artifacts":[…]}
```

Each time you poll, OctoHub asks the provider for the job's status. If you stop
polling, OctoHub does it for you: every 60 seconds it checks up to 50 open jobs that
are older than five minutes. A job still unfinished after 24 hours is marked
`failed`. Once a job is finished, its record comes from the database and never
changes, so its cost and `completed_at` stay the same.

If the provider's output is not what the endpoint makes, for example because you
sent a music model to the image route, the job ends as `failed`, with
`error.category` `invalid_response` and the raw output in
`error.provider_metadata`. For fal, OctoHub checks this in fal's model catalog
before it submits the job, and refuses the request with
`400 media_task_not_supported` before anything is billed.

A key can read only its own jobs; another key's id returns 404, not 403.

---

## Cost

`usage.cost` is the cost of the request, and `usage.cost_source` says where the
number comes from:

| `cost_source` | Meaning |
|---|---|
| `provider` | The upstream returned a dollar amount. OpenRouter and Replicate do this. |
| `estimate` | Computed from the reference prices that come with OctoHub (in the octolib library). |
| `unavailable` | The price is not known: `cost` is `null` and the response has a `cost_unavailable` warning. |

For the fal models with a known unit price, the estimate is the number of billing
units fal reports for the finished job (`usage.metadata.billable_units`) times the
list price of one unit. It covers what a request leaves open, such as a clip whose
length the model picks. If fal reports no units, OctoHub works the cost out from the
request and takes the dearest case for anything the request leaves open.

If you charge your own customers per second or per image, count what was produced:

- **Images:** the number of `artifacts`.
- **Video and sound:** `artifacts[].duration_secs` when the provider measures it.
  Otherwise use the first `video_seconds` or `audio_seconds` entry in
  `usage.line_items`, which holds the seconds the job is priced for.

Don't use the `duration_secs` of the request. The provider may drop it, and
`provider_options` can set another length.

`null` is not zero: the request did cost something, but OctoHub doesn't know how
much, and `total_cost` doesn't include it. Watch
`octohub_media_cost_unknown_total` to see how often this happens.

One known gap: transcription with ElevenLabs Scribe has no price, because Scribe bills
by the length of the audio and doesn't report that length.

`GET /v1/admin/usage` shows `media_count` and `total_cost` next to the token
counts. `total_cost` sums completions, embeddings, evaluations and media. Single
records, running jobs included, are at `GET /v1/admin/media`.

---

## Metrics

```
octohub_media_requests_total{task,model,provider,status}
octohub_media_duration_seconds{task,model,provider}
octohub_media_cost_microusd_total{task,model,provider,source}
octohub_media_cost_unknown_total{task,model,provider}
```

`status` is `ok`, `failed`, `expired`, `cancelled`, `accepted` (202, still
running), `rejected` (refused because of the request itself) or `error`
(the provider failed). [07 — Observability](./07-observability.md#media-metrics)
explains each status and which ones count for model health. With
`metrics.per_key`, the request counter also has a label for the key.

There is no metric for the number of open jobs. Look at `GET /v1/admin/media` for
those. `octohub_requests_in_flight{route}` counts the requests that are waiting for
a media result right now.

---

## Errors

Standard OpenAI envelope, `{"error": {"message", "type"}}`.

| Status | `type` | When |
|---|---|---|
| 400 | `invalid_request_error` | bad JSON, bad `size`/`mode`, oversized upload |
| 400 | `unsupported_parameter` | the provider doesn't support a parameter, and `unsupported_parameters` is `"error"` |
| 400 | `media_task_not_supported` | the provider does not serve that model or task — for fal, its catalog says the endpoint makes other media |
| 400 | `media_generation_failed` | the provider refused the content or the input |
| 401 | `invalid_request_error` | missing, expired or revoked key |
| 403 | `invalid_request_error` | the key's allow-list does not include this model |
| 404 | `not_found` | no such record for this key |
| 413 | `invalid_request_error` | the request body is too large |
| 429 | `invalid_request_error` | OctoHub's own limit: the rate windows of every provider are used up (`Retry-After` set), or the key owner's concurrency limit is reached |
| 429 | `rate_limit_error` | the provider's rate limit (`Retry-After` set if the provider sent one) |
| 4xx | `upstream_error` | another 4xx from the provider, with its status |
| 500 | `configuration_error` | the provider's API key is missing from the server environment |
| 502 | `upstream_auth_error`, `upstream_insufficient_credits`, `upstream_error`, `media_generation_failed` | the provider refused the server's key, the server's account there has no credits left, or the provider failed or did not answer within `submit_timeout_secs` |
| 503 | `invalid_request_error` | no provider slot came free in time |

---

## Discovery

`GET /v1/media/models` shows what each configured model accepts, with the JSON
Schema for its `provider_options` and the reference price:

```jsonc
{ "object": "list", "data": [ {
    "alias": "flux",
    "provider": "fal",
    "model": "fal-ai/flux/dev",
    "descriptor": { "tasks": ["text_to_image"], "execution": {…}, "parameters": {…},
                    "limits": {…}, "provider_options_schema": {…} },
    "price": { "unit": "compute_seconds", "usd_per_unit": 0.00056, "pattern": "fal-ai" }
} ] }
```

Many capability fields say `unknown`, because the providers don't publish what every
endpoint accepts. Look up the parameters in the provider's docs and send them in
`provider_options`.
