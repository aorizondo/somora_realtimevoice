# WebRTC

Besides the WebSocket (`/v1/realtime`), the server takes calls over **WebRTC**,
the way OpenAI's Realtime API does: the client sends an SDP offer over HTTP, the
microphone goes up and the answer comes down as RTP audio, and the same JSON
events as on the WebSocket travel over a data channel. It is for clients that
speak WebRTC, such as the Test page in the management UI and OpenCode's voice
([`opencode.md`](opencode.md)). The speech pipeline behind it (listening,
thinking and speaking models, sets, barge-in) is the same as for the WebSocket.

**Read this first: the media is UDP and goes straight between the client and the
server.** Out of the box that works on a LAN. A phone or browser that is not on
the server's network needs a TURN server, and without one the connection does
not come up: ICE fails silently and the call is closed after the connect
timeout (20 s). See [Networking](#networking).

## Endpoints

All of them answer errors as `{"error": {"type", "code", "message"}}`, like the
WebSocket's refusals, never as `detail`.

### `POST /v1/realtime/calls`

Opens a call. Authentication: `Authorization: Bearer <instance-token>`, or a
Bearer ephemeral token from `client_secrets` below. An ephemeral token is
bound to the model it was minted for: a posted `session.model` (or `?model=`)
that differs gets 403 `model_mismatch`.

Request, `multipart/form-data`:

| Part | |
|---|---|
| `sdp` | required, the offer (starts with `v=0`, at most 64 KiB) |
| `session` | optional JSON (at most 128 KiB); `model` names the set like the WebSocket's `?model=`, `instructions` and `tools` are honoured |

A raw `application/sdp` body with `?model=<model>` works too; any other content
type gets 415 and a body over 256 KiB gets 413. `?dcid=<n>` (0 to 65534) says
the client opened the data channel itself as *negotiated* with that id; without
it the first data channel the client opens is used. The model resolves exactly
as on the WebSocket ([`sets.md`](sets.md)): `session.model`, else `?model=`,
else the set chosen for other apps.

Answer: `201`, `Content-Type: application/sdp`, the SDP answer as body and
`Location: /v1/realtime/calls/rtc_<hex24>`. The answer is complete (no
trickle ICE), so the client only sets it as the remote description.

Fields of `session` the server owns are dropped: `type`, `model`,
`audio.input.format`, `audio.output.format`, `audio.output.speed` (audio is
Opus on the track). `turn_detection.type: "semantic_vad"` is mapped to
`server_vad` and a warning is returned in `session.x_realtimevoice`. An
unusable `session` gives 400 `invalid_session`.

| Status | `code` | |
|---|---|---|
| 400 | `invalid_sdp`, `invalid_dcid`, `invalid_session` | |
| 401 | `invalid_token` | `WWW-Authenticate: Bearer` |
| 403 | `model_mismatch` | an ephemeral token used for another model than it was minted for |
| 404 | `unknown_model`, `no_set_selected` | as on the WebSocket |
| 413 / 415 | | body too large / content type |
| 429 | `concurrency_limit` | `Retry-After: 5`; see `REALTIMEVOICE_WEBRTC_MAX_CALLS` |
| 503 | `settings_unavailable`, `webrtc_disabled` | |
| 500 | `internal_error` | |

### `POST /v1/realtime/calls/{id}/hangup`

Ends a call: `POST` with the `Location` value and `/hangup`, no body, instance
token only. `200 {}`, or 404 `call_not_found`. A call also ends when the peer
connection closes or fails, when the data channel closes, when no audio has
arrived for `REALTIMEVOICE_WEBRTC_IDLE_TIMEOUT_S`, and after
`REALTIMEVOICE_WEBRTC_MAX_CALL_S`.

### `POST /v1/realtime/client_secrets`

A short-lived token for a client that must not hold the instance token. It is
what OpenCode asks for before it opens a WebSocket with `auth: "ephemeral"`.
Instance token only.

```json
{ "expires_after": { "anchor": "created_at", "seconds": 60 },
  "session": { "model": "profile:<set-id>" } }
```

Answer `200`: `{"value": "ek_rtv_…", "expires_at": <unix seconds>, "session": {…}}`.
`seconds` is clamped to 10..600 (default 60). The token is **single use**, held
in memory only (a restart forgets it; at most 256 are kept) and works only for
opening a call: `POST /v1/realtime/calls` and the `/v1/realtime` WebSocket,
never for `/api/*` or hangup. The stored `session` becomes the call's initial
session. The token is bound to that model: a call whose posted `session.model`
(or `?model=`) differs, and a WebSocket whose `?model=` differs, are refused
with `model_mismatch` (403 on `/v1/realtime/calls`; 403, or close code 4403, on
the WebSocket).

On the WebSocket the token is sent like the instance token (`Authorization:
Bearer`, `?token=`, the `rtv.bearer.<token>` subprotocol) or, for browsers, as
OpenAI's subprotocol `openai-insecure-api-key.<token>`. That last form is
accepted for ephemeral `ek_rtv_` tokens only, never for the instance token.

### `POST /v1/live/sessions`

A **best-effort** imitation of OpenAI's GPT-Live API, for clients such as
OpenCode's `openai-live` protocol. See [GPT-Live dialect](#gpt-live-dialect-best-effort).

## Events over the data channel

The channel is called `oai-events`. The server sends `session.created` as soon
as it opens. Compared with the WebSocket:

- **No `response.output_audio.delta`.** The answer's audio is only on the RTP
  track. Transcripts (`response.output_audio_transcript.*`) and everything else
  stay.
- **`output_audio_buffer.*` report what is audible:** `started` when the first
  frame of an answer actually plays, `stopped` when it has finished playing,
  `cleared` (with `response_id`) when it was cut off, by barge-in or by the
  client's `output_audio_buffer.clear`. The `clear` also stops the answer.
- **Truncation is the server's job.** The server knows how much of an answer
  was played, so after an interruption the assistant item keeps only what was
  heard (`conversation.item.truncated`). The client does not send
  `conversation.item.truncate`.
- Text frames only (JSON). A binary frame gives the error
  `binary_frame_not_supported`. When a client reads too slowly and the
  session's event queue fills up, non-audio events are dropped; the log line
  `out_event_dropped` counts them.
- Input is the microphone track. `input_audio_buffer.append` is not needed (and
  base64 audio over the channel is not how it is meant to be used).

## GPT-Live dialect (best effort)

`POST /v1/live/sessions` takes `{"session": {…}, "transport": {"type":
"webrtc", "sdp": "<offer>", "dcid": <n>?}}` (JSON, at most 256 KiB; the
transport type must be `webrtc`) and answers `201`
`{"session": {"id": "sess_live_<hex24>", "model": "…"}, "transport": {"type":
"webrtc", "sdp": "<answer>"}}`. There is no `Location`. Same authentication,
limits and error shape as `/v1/realtime/calls`.

**What is not official.** OpenAI documents the request and the client events,
but not the names of the transcript events, and the GPT-Live service itself is
not available here. The event names marked *ours* below are our choice, picked
to look like the documented ones; a client that expects other names will not
show transcripts. Treat the whole dialect as best effort and check it with the
client you use.

`session` fields that are used: `model` (the set, as above), `instructions`,
`audio.output.voice`, `input` (text items become conversation items),
`idle_timeout_s` (the call's idle limit, clamped),
`client.data_channel.allowed_client_events` / `allowed_server_events` (filter
the channel; each must be `"all"` or a list of at most 256 event names, anything
else gives 400 `invalid_session`, so a filter never fails open), and `delegation` of type `responses` with its `tools` (they become
the session's tools). `delegation` of type `client` is ignored: the local
language model answers by itself. Other fields are accepted and ignored.

Server to client:

| Event | |
|---|---|
| `session.started {session}` | when the channel opens |
| `session.updated`, `error` | |
| `input_audio_buffer.speech_started/stopped`, `output_audio_buffer.*` | as above |
| `session.input_transcript.delta {item_id, delta}`, `…done {transcript}` | *ours* |
| `session.output_transcript.delta`, `…done` | *ours* |
| `response.event {event}` | wraps a function call (`response.output_item.done`) |
| `session.instructions.appended`, `…thinking.appended`, `…commentary.appended {start_ms, end_ms}` | |
| `session.closed {reason, session, usage}` | `usage` is `{}` |

Every other `response.*` and `conversation.*` event is not sent.

Client to server:

| Event | Effect |
|---|---|
| `session.update` | same mapping as the request's `session` |
| `session.instructions.append`, `session.thinking.append` | a system item in the conversation; never starts an answer. System-role items are folded into the leading system message, in order, so strict chat templates (Gemma or Mistral style) keep working |
| `session.commentary.append {content}` | spoken verbatim |
| `session.input_audio.mute` / `unmute` | inbound audio is dropped / used again |
| `response.item.create` | `conversation.item.create` |
| `response.create` | passed through (after a function call output) |
| `session.close` | `session.closed {reason: "close_requested"}`, then the call ends |
| `session.start` | answered with the error `not_supported` |

## Settings

Process settings, from the environment (they are not part of `settings.json`):

| Variable | Default | |
|---|---|---|
| `REALTIMEVOICE_WEBRTC_ENABLED` | `1` | `0` answers 503 `webrtc_disabled` |
| `REALTIMEVOICE_WEBRTC_ICE_SERVERS` | `[]` | JSON list of `{"urls", "username"?, "credential"?}`, STUN/TURN for the server's side; never logged |
| `REALTIMEVOICE_WEBRTC_ADVERTISED_IP` | unset | rewrites the IPv4 host candidates in the answer to this address and drops IPv6 host candidates; for a server behind NAT |
| `REALTIMEVOICE_WEBRTC_MAX_CALLS` | `4` | calls at once; more get 429 |
| `REALTIMEVOICE_WEBRTC_CONNECT_TIMEOUT_S` | `20` | a call that never connects is closed |
| `REALTIMEVOICE_WEBRTC_IDLE_TIMEOUT_S` | `60` | no inbound audio for this long ends the call |
| `REALTIMEVOICE_WEBRTC_MAX_CALL_S` | `3600` | longest call |

The server's own ICE servers default to none: it offers only its host
addresses and does not contact any STUN server by itself.

## Networking

The server's media ports are chosen by the operating system at random (the
library has no port-range setting). What that means for each setup:

- **Directly on a VM or laptop (LAN):** nothing to do. Allow UDP from your LAN in
  the host firewall. To narrow the range, set the host's
  `net.ipv4.ip_local_port_range` and open exactly that range.
- **Docker, recommended: host networking.** [`deploy/compose.webrtc-host.example.yaml`](../deploy/compose.webrtc-host.example.yaml)
  runs the container with `network_mode: host` and `--host ${RTV_BIND_ADDR}`;
  the answer carries the host's real addresses. The per-container sysctl is not
  available there, so the host firewall decides what is reachable.
- **Docker, alternative: bridge.** Publish a UDP range one-to-one, pin the
  container's ephemeral range to it with `sysctls: net.ipv4.ip_local_port_range`
  and set `REALTIMEVOICE_WEBRTC_ADVERTISED_IP` to the address clients reach (the
  commented lines in [`deploy/compose.yaml`](../deploy/compose.yaml)). Not yet
  tested behind Docker NAT; prefer host networking.
- **A phone or browser outside the LAN** (mobile data, another site) needs a TURN
  server: set `REALTIMEVOICE_WEBRTC_ICE_SERVERS`. A TURN server is its own
  piece of infrastructure (for example coturn); this project does not ship one.
  The *client* needs the TURN server in its own ICE configuration too; the Test
  page uses none, so it is LAN only.
- **TLS and reverse proxies carry only the HTTP signalling** (the offer and the
  answer, `client_secrets`, hangup). Media is DTLS-SRTP between the client and
  the server and needs no certificate; a proxy cannot carry it and does not
  need to. Browsers need HTTPS for the microphone, not for the media.
- With OpenCode, the media goes **phone to realtimevoice directly**; OpenCode's
  server only relays the SDP offer and answer.

## Test page

In the management UI's Test page, the **transport** selector next to the set
picker switches between WebSocket (the default) and WebRTC. With WebRTC the
page opens the microphone, sends its offer to `/v1/realtime/calls` with the
instance token, plays the answer from an audio element and ends the call with
`/hangup` on Stop. The page uses no ICE servers, so it needs a UDP path to the
server (same LAN, or host networking). If the call does not come up the page
says so after 20 s.

## Security notes

- A call needs the instance token (or a single-use ephemeral token). Ephemeral
  tokens cannot reach `/api/*`.
- Backend model entries are only checked for an `http`/`https` address.
  Pointing a model at a LAN address is the intended use, so the server connects
  to whatever address someone with the instance token enters. Treat the
  instance token as administrator access to the network the server can reach.
- With OpenCode's `auth: "direct"` on a WebSocket the app receives the
  instance token itself; prefer `ephemeral` ([`opencode.md`](opencode.md)).
- Logs name call ids, sizes and states; never SDP, ICE credentials or tokens.
