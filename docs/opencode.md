# Connecting OpenCode's voice

OpenCode (2.6.0 or newer) can use a custom realtime provider for its voice
sessions. Pointed at this server, a voice session runs on your own listening,
thinking and speaking models instead of OpenAI's. This page is the
`opencode.json` that does it and what each part means. For the protocol side
see [`webrtc.md`](webrtc.md); the sets that models select are in
[`sets.md`](sets.md).

The statements below were checked against OpenCode's source (v2.6.6) unless
marked *inferred*.

## How it works

OpenCode's server brokers every voice session; the app (phone or desktop) asks
OpenCode for a session and never talks to this server's API itself:

| Transport | What OpenCode's server sends here | Then |
|---|---|---|
| `webrtc`, protocol `openai-realtime` | `POST {baseURL}/realtime/calls`: multipart `sdp` (the app's offer) and `session` (the app's session plus `model`), `Authorization: Bearer <apiKey>` | the app gets the SDP answer and the media goes **directly from the app to this server** over UDP |
| `webrtc`, protocol `openai-live` | `POST {baseURL}/live/sessions` with `{session, transport:{type:"webrtc", sdp}}` | same; a [best-effort dialect](webrtc.md#gpt-live-dialect-best-effort) |
| `websocket`, `auth: "ephemeral"` (the default) | `POST {baseURL}/realtime/client_secrets` with `{expires_after:{anchor:"created_at",seconds:60}, session}` | the app opens `{baseURL}/realtime?model=…` (as `ws(s)://`) with the returned token |
| `websocket`, `auth: "direct"` | nothing | the app gets the configured key itself: **do not use this** here, the key is the instance token |

`baseURL` here ends in `/v1`. OpenCode only relays the offer and answer; it never
sees the media. With `auth: "ephemeral"` on a WebSocket the app only ever holds
a single-use token. On the WebRTC path the server still posts the key itself
(server to server), whatever `auth` says, except with `auth: "none"`.

## `opencode.json`

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "realtimevoice": {
      "name": "realtimevoice",
      "settings": {
        "baseURL": "https://<host>/v1",
        "apiKey": "{env:REALTIMEVOICE_TOKEN}"
      },
      "models": {
        "rtv": {
          "type": "realtime",
          "name": "Local voice",
          "realtime": {
            "protocol": "openai-realtime",
            "transports": ["webrtc", "websocket"],
            "auth": "ephemeral"
          }
        },
        "rtv-live": {
          "type": "realtime",
          "name": "Local voice (Live)",
          "realtime": {
            "protocol": "openai-live",
            "transports": ["webrtc"]
          }
        }
      }
    }
  }
}
```

- **`providers`** (plural) is the V2 key, keyed by the provider id used in
  model references; the models above are `realtimevoice/rtv` and
  `realtimevoice/rtv-live`.
- **`settings.baseURL`** is required for a custom provider: without it the
  model is listed as unavailable and a session fails with "requires
  settings.baseURL".
- **`settings.apiKey`** is the **instance token** of this server (the
  `auth_token` in `server.json`). A model is only available for voice when it has a
  key (or `auth: "none"`); this server refuses calls without the token, so
  never use `none`. Keep the token out of the file: OpenCode substitutes
  `{env:VAR}` (and `{file:path}`) in config text before it reads it, so the
  example reads it from the environment of the OpenCode server (an unset
  variable becomes an empty string, and the model is then unavailable).
  Alternatively write `"apiKey": "{file:~/.config/opencode/realtimevoice.token}"`
  with a file only you can read. Never put the token itself in a file that is
  committed.
- **`type: "realtime"`** marks the model as a voice model; `realtime.protocol`
  selects the dialect, `transports` limits what is offered (it can only narrow
  what the protocol supports: `openai-realtime` takes `webrtc` and `websocket`,
  `openai-live` only `webrtc`), and `auth` defaults to `ephemeral`.
- Prefer **`"auth": "ephemeral"`**: on a WebSocket the app then holds only a
  token that works once and for one call ([`client_secrets`](webrtc.md#post-v1realtimeclient_secrets)).

### Which set a voice model uses

The model id OpenCode sends upstream is the model's **`modelID`**
(`offer.model?.modelID ?? input.model`, `packages/core/src/voice.ts`). A model's
`modelID` always exists and defaults to the model key
(`packages/schema/src/model.ts:208`, `packages/core/src/model.ts:203`), so for
the example `rtv` it sends `rtv`. This server reads that value as the realtime
`model` ([`sets.md`](sets.md)): `rtv` is "anything else", so the call uses the
set chosen for other apps in the server's Settings. To bind a model to one set,
set its `modelID` to `profile:<set-id>` (or `voice-route:<name>`):

```json
{
  "providers": {
    "realtimevoice": {
      "models": {
        "rtv-anna": {
          "type": "realtime",
          "name": "Anna",
          "modelID": "profile:<set-id>",
          "realtime": { "protocol": "openai-realtime", "transports": ["webrtc", "websocket"], "auth": "ephemeral" }
        }
      }
    }
  }
}
```

Use one model entry per set (`profile:<set-id>` or `voice-route:<name>`); add
the `settings` block from the first example once, on the provider. *Inferred:* a
model inherits the provider's `settings` (the docs describe `settings.baseURL`
as the provider's override, and the voice code reads it from the model's merged
settings); if a model shows up as unavailable, put the same `settings` on the
model as well.

## Checking it

1. Start the OpenCode server (2.6.0 or newer; older versions ignore custom
   realtime models).
2. `GET /api/experimental/voice/models` on it lists `realtimevoice/rtv` with
   `transports` and `available: true`. `available: false` means a missing
   `baseURL`, a missing key (check the environment variable) or no usable
   transport.
3. Start a voice session from the app. On this server the log shows a call (ids
   and states only) and `GET /api/session-auth-check` counts it in
   `active_sessions`.

## Troubleshooting

- **The call never connects (20 s, then it is closed).** The media path is
  blocked: the phone is not on the server's network, UDP is filtered, or the
  server runs in a Docker bridge without published UDP. See
  [Networking](webrtc.md#networking): host networking on a LAN, TURN for
  anything else.
- **401 `invalid_token`.** The `apiKey` is not the instance token, or the
  environment variable was empty.
- **429 `concurrency_limit`.** `REALTIMEVOICE_WEBRTC_MAX_CALLS` calls are already
  running.
- **404 `no_set_selected`.** The model id is not a set and no set is chosen for
  other apps; add a `modelID` or choose one in Settings.
- **The mobile app.** Its own voice screens are not part of OpenCode's open
  source; which of the session fields it sends (and whether it uses a
  negotiated data channel with `?dcid=`) is not verified here. The server
  accepts both.
