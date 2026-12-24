# Connecting OpenCode's voice

The official OpenCode mobile app starts a voice call by asking an OpenCode
server to broker it. Pointed at this server, the call (Realtime or GPT-Live)
runs on your own listening, thinking and speaking models instead of OpenAI's.
This page is the setup that does it with the app unchanged. For the protocol
side see [`webrtc.md`](webrtc.md); the sets that calls select are in
[`sets.md`](sets.md).

The statements below were checked against OpenCode's source (v2.6.6) and a real
run of `opencode serve` 2.6.6 unless marked *inferred*.

## How it works

The app never talks to this server's API itself. For a call it:

1. asks its OpenCode server `GET /api/experimental/voice/models`, and uses the
   server only if that list has an `available` model whose id starts with
   `gpt-realtime` (Realtime) or `gpt-live` (GPT-Live);
2. sends `POST /api/experimental/voice/session` with the bare model id
   `gpt-realtime-2.1` or `gpt-live-1.1` (the app never sends another id), its
   SDP offer and a session;
3. gets the SDP answer back, and the media then goes **directly from the app to
   this server** over UDP.

OpenCode's server reads the model's `settings`; with the configuration below it
posts to this server:

| Model | What OpenCode's server sends here | Then |
|---|---|---|
| `gpt-realtime-2.1` | `POST {baseURL}/realtime/calls?dcid=4`: multipart `sdp` and `session` (the app's session plus `model`), `Authorization: Bearer <apiKey>` | the app gets the SDP answer; the data channel is negotiated with id 4 |
| `gpt-live-1.1` | `POST {baseURL}/live/sessions` with `{session, transport:{type:"webrtc", sdp, dcid:4}}` | same, in the [app's Live dialect](webrtc.md#gpt-live-dialect-the-opencode-apps) |

`baseURL` ends in `/v1`. OpenCode only relays the offer and answer; it never
sees the media. If the data channel does not open within 8 s the app falls back
to a WebSocket: OpenCode then posts `{baseURL}/realtime/client_secrets` and the
app opens `/v1/realtime` with the returned single-use token
([WebSocket fallback](webrtc.md#websocket-fallback)).

## Recommended setup: a voice-only OpenCode server

Run an OpenCode server (2.6.6 or newer) that is used for voice only: **no
OpenAI key connection and no OpenCode Console sign-in** (see
[the two caveats](#caveats)). Its `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "openai": {
      "models": {
        "gpt-realtime-2.1": {
          "settings": {
            "baseURL": "https://<rtv-host>/v1",
            "apiKey": "{env:RTV_TOKEN}"
          }
        },
        "gpt-live-1.1": {
          "settings": {
            "baseURL": "https://<rtv-host>/v1",
            "apiKey": "{env:RTV_TOKEN}"
          }
        }
      }
    }
  }
}
```

- **`providers`** (plural) is the V2 root key. The two model keys are the ids
  the app sends; they are OpenCode's built-in voice models, so no `type` or
  `realtime` block is needed.
- **`settings.baseURL`** is this server's address, ending in `/v1`.
- **`settings.apiKey`** is the **instance token** of this server (the
  `auth_token` in `server.json`). A model with its own key is `available`
  without any OpenAI connection. Keep the token out of the file: OpenCode
  substitutes `{env:VAR}` (and `{file:path}`) in config text before it reads
  it, so the example reads `RTV_TOKEN` from the environment of the OpenCode
  server (an unset variable becomes an empty string). Never put the token in a
  file that is committed.

Then:

1. Start the OpenCode server with `RTV_TOKEN` set.
2. In the app, pick that server in the **Voice Provider** row. Your sessions can
   stay on another OpenCode server; the tools the voice calls still act on the
   session server.
3. In this server's management UI, choose a set **for other apps**
   ([`sets.md`](sets.md)). The app's ids `gpt-realtime-2.1` and `gpt-live-1.1`
   are "anything else", so every app call uses that set. **The set's voice and
   language win**: the app's voice (`marin` by default) and its hard-coded
   `languages: ["en"]` are ignored.

### Checking it

`GET /api/experimental/voice/models` on the voice server must list both ids
with `available: true`:

```json
[
  { "model": "gpt-realtime-2.1", "available": true },
  { "model": "gpt-live-1.1", "available": true }
]
```

(Other fields are omitted here.) Wait for it: for about 8-10 s after OpenCode
starts, the built-in models list as `available: false`. Then start a call from
the app. This server's log shows a call (ids and states only), and
`GET /api/session-auth-check` counts it in `active_sessions`.

### Built-in and Session mode

- **Built-in** (the app's "Server Voice Built-in") is the supported mode. For
  GPT-Live the app delegates to a `responses` delegation with its own tools;
  this server runs them as the model's tools and the phone executes them. See
  [the delegation emulation](webrtc.md#delegation-emulation).
- **Session mode** (client delegation, `delegation: {type: "client"}`) is
  limited: the delegation is accepted and ignored, with no tools and no
  delegation events. The local language model answers by itself.

## Caveats

- **(a) An OpenAI key connection wins.** If that OpenCode server has an OpenAI
  key connection (stored, or `OPENAI_API_KEY` in its environment), OpenCode
  uses it instead of the model's `apiKey` and sends the real OpenAI key here.
  This server answers 401 `invalid_token`. Remove the connection or use a
  separate voice-only server.
- **(b) A Console sign-in reroutes GPT-Live.** With no OpenAI key, an OpenCode
  Console sign-in on that server sends GPT-Live to OpenCode's Console instead
  of this server. Sign out there, or use a separate voice-only server.

## Other options

### Which set a call uses

The model id this server receives is the model's `modelID`
(`offer.model?.modelID ?? input.model`, `packages/core/src/voice.ts`). With the
setup above that is the app's bare id, so the set chosen for other apps is used
for both calls.
Do not change `modelID` on the two built-in models to pick a set: OpenCode
matches them to its voice catalog by `modelID` (`voice.ts`, the `matched`
filter), so a changed id drops the model from the list and the app can no
longer use it. Choose the set for other apps instead.

### A custom realtime provider

Instead of overriding the built-in models, OpenCode (2.6.0 or newer) can list
extra voice models of its own. They are for OpenCode's own clients; the mobile
app only uses the two ids above.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "realtimevoice": {
      "name": "realtimevoice",
      "settings": {
        "baseURL": "https://<rtv-host>/v1",
        "apiKey": "{env:RTV_TOKEN}"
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

- `settings.baseURL` is required; without it the model is listed as unavailable
  and a session fails with "requires settings.baseURL".
- `type: "realtime"` marks a voice model; `realtime.protocol` selects the
  dialect, `transports` can only narrow what the protocol supports
  (`openai-realtime` takes `webrtc` and `websocket`, `openai-live` only
  `webrtc`), and `auth` defaults to `ephemeral`.
- Prefer `"auth": "ephemeral"`: on a WebSocket the app then holds only a token
  that works once ([`client_secrets`](webrtc.md#post-v1realtimeclient_secrets)).
  Never use `"auth": "direct"` here (the app would get the instance token) or
  `"none"` (this server refuses calls without the token).
- The model id sent upstream is the `modelID`, which defaults to the model key
  (`rtv`: the set chosen for other apps). Use `"modelID": "profile:<set-id>"`
  to bind a model to one set.

## Troubleshooting

- **The models are `available: false`, or a call gets 503 "needs an OpenAI API
  key".** OpenCode has just started: for about 8-10 s the built-ins are not
  ready. Wait for `available: true`, then call. If it stays `false`, the
  environment variable (`RTV_TOKEN`) is empty or `baseURL` is missing.
- **401 `invalid_token`.** Caveat (a): an OpenAI key connection is sending its
  key. Otherwise the `apiKey` is not the instance token, or the environment
  variable was empty.
- **GPT-Live is answered by OpenCode, not by this server.** Caveat (b): sign out
  of the Console on that server.
- **404 `no_set_selected`.** No set is chosen for other apps; choose one in
  Settings. The app's two built-in ids always use that set (a custom
  provider's model can bind its own with `modelID`).
- **The call never connects.** The data channel must open within 8 s (the
  app's limit; this server waits 20 s). The media path is blocked: the phone is
  not on the server's network, UDP is filtered, or the server runs in a Docker
  bridge without published UDP. See [Networking](webrtc.md#networking): host
  networking on a LAN, TURN for anything else. Without one, the app falls back
  to the WebSocket after 8 s.
- **429 `concurrency_limit`.** `REALTIMEVOICE_WEBRTC_MAX_CALLS` calls are
  already running.
