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
`server_vad` and a warning is returned in `session.x_realtimevoice`
([the app rules](#opencode-app-compatibility)). An unusable `session` gives
400 `invalid_session`.

The OpenCode mobile app gives the data channel 8 s to open
([timeouts](#opencode-app-compatibility)); this server's own connect timeout is
20 s.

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
what OpenCode asks for before it opens a WebSocket with `auth: "ephemeral"`,
including the OpenCode app's [WebSocket fallback](#websocket-fallback).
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

An imitation of OpenAI's GPT-Live API, shaped after what the OpenCode mobile
app's `openai-live` protocol sends and reads. See
[GPT-Live dialect](#gpt-live-dialect-the-opencode-apps).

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
  heard (`conversation.item.truncated`). A client need not send
  `conversation.item.truncate`; the OpenCode app does, and since it arrives
  after the server's own truncation it can only shorten the text further.
- Text frames only (JSON). A binary frame gives the error
  `binary_frame_not_supported`. When a client reads too slowly and the
  session's event queue fills up, non-audio events are dropped; the log line
  `out_event_dropped` counts them.
- Input is the microphone track. `input_audio_buffer.append` is not needed (and
  base64 audio over the channel is not how it is meant to be used).

## OpenCode app compatibility

The OpenCode mobile app reaches `POST /v1/realtime/calls` through its OpenCode
server ([`opencode.md`](opencode.md)). It always sends the bare model
`gpt-realtime-2.1` (Realtime) or `gpt-live-1.1` (GPT-Live), which resolve to the
set chosen for other apps ([`sets.md`](sets.md)). The rules below apply to
**every** `POST /v1/realtime/calls` call, whoever makes it (the Test page's
WebRTC mode included), and to every WebSocket connection made with an
[ephemeral token](#websocket-fallback), so upstream error text is reworded
there too. They are not tied to the app. The
instance-token WebSocket is not touched by any of them.

- **Turn detection.** The app sends `semantic_vad` with an `eagerness`. It is
  mapped to `server_vad`: `eagerness` is dropped and, if the client gave no
  `silence_duration_ms`, `low` becomes 800 and `high` 300 (`medium`, `auto` or
  none leave the set's value). `create_response` and `interrupt_response` are
  kept. The warning `semantic_vad_mapped_to_server_vad` appears once in
  `x_realtimevoice.warnings` of `session.created` / `session.updated`, never as
  an error event. This also holds for the app's mid-call `session.update`,
  which re-sends its whole session every time its instructions change.
- **Voice.** The set's voice always wins. The app's voice (`marin` by default) is
  dropped quietly at the start; a mid-call `session.update` that repeats the
  same voice has it removed, so it does not raise `voice_frozen` every time. A
  different voice gets the harmless `voice_frozen` error.
- **Language.** `audio.input.transcription {model, languages}` is accepted; the
  app's hard-coded `["en"]` does not override the set's language.
- **Ignored, never an error:** `output_modalities`, `tool_choice`, and `strict`
  on a tool (`parameters`, with `additionalProperties: false`, are kept).
- **Tools.** A function call arrives as `response.function_call_arguments.done
  {call_id, name, arguments}`. A `function_call_output` item longer than 12,000
  characters is cut to 12,000 and ends with `[output truncated: N more
  characters]`.
- **Busy code.** `response.create` while an answer is active gets the error code
  `conversation_already_has_active_response`; the app keeps its reply owed on
  exactly that code.
- **Fatal markers are scrubbed.** The app ends the call when an error's `type`,
  `code` or `message` contains `authentication`, `invalid_api_key`, `api key`,
  `permission`, `quota`, `billing`, `insufficient_quota` or `model_not_found`.
  Upstream error text can contain them, so in error events (and in Live's
  `response.failed`) they are rewritten, case-insensitively and in this order:

  | Matches | Becomes |
  |---|---|
  | `invalid_api_key` | `invalid_credential` |
  | `insufficient_quota` | `usage_limit` |
  | `model_not_found` | `unknown_model` |
  | `api[ _-]?key` | `credential` |
  | `authentication` | `auth` |
  | `permission` | `access` |
  | `quota`, `billing` | `usage limit` |

- **Timeouts.** The app waits 8 s for the data channel to open, then falls back
  to the WebSocket. This server's connect timeout is 20 s
  (`REALTIMEVOICE_WEBRTC_CONNECT_TIMEOUT_S`). On a phone without a UDP path (no
  TURN) the app is on the fallback after 8 s, and the WebRTC call is closed
  later by this server.

### WebSocket fallback

When the data channel does not open, the app's OpenCode server posts
[`/v1/realtime/client_secrets`](#post-v1realtimeclient_secrets) with the app's
session, and the app opens `/v1/realtime?model=…` with the returned `ek_rtv_…`
token. The stored session is accepted like the WebRTC one, including
`semantic_vad` (mapped as above; it no longer gives 400 / close 4400). Events in
and out on that WebSocket go through the same rules as the data channel (VAD
map, voice, tool cap, busy code, scrub). With the instance token the WebSocket
behaves exactly as before.

## GPT-Live dialect (the OpenCode app's)

`POST /v1/live/sessions` takes `{"session": {…}, "transport": {"type":
"webrtc", "sdp": "<offer>", "dcid": <n>?}}` (JSON, at most 256 KiB; the
transport type must be `webrtc`) and answers `201`
`{"session": {"id": "sess_live_<hex24>", "model": "…"}, "transport": {"type":
"webrtc", "sdp": "<answer>"}}`. There is no `Location`. Same authentication,
limits and error shape as `/v1/realtime/calls`.

**What is not official.** The GPT-Live service itself is not available here and
OpenAI does not document the transcript events. The event names and shapes
below are the ones the OpenCode app's source reads; a client that expects
others will not show transcripts. The app is the reference client; check any
other one.

`session` fields that are used: `model` (the set, as above), `instructions`
(the front voice prompt), `audio.output.voice` (honoured at the start only, and
the set's voice wins), `input` (text items become conversation items; role
`developer` becomes `system`), `idle_timeout_s` (the call's idle limit,
clamped), `client.data_channel.allowed_client_events` / `allowed_server_events`
(filter the channel; each must be `"all"` or a list of at most 256 event names,
anything else gives 400 `invalid_session`, so a filter never fails open), and
`delegation`. Other fields are accepted and ignored.

### System prompt

The first system message is built from three parts, joined by a blank line and
left out when empty: the session's `instructions` (front), then a short fixed
**"Acting for the user"** passage, then `delegation.responses.instructions`
(delegate: the app's delegator prompt with its screen context). The fixed
passage and the delegate are included only when `delegation.type` is
`responses`. The passage tells the model it is both the voice and the agent: it
calls its tools itself in the same turn, says at most one short sentence before
a call ("Let me check."), answers in one to three short spoken sentences, says
plainly when a tool failed, and, when the user spoke while the tools ran, gives
the result first and then answers what they said.

### Delegation

- **`responses`** (the app's Built-in mode): `delegation.responses.tools` become
  the session's tools; `responses.model` and `reasoning` are ignored.
- **`client`** (the app's Session mode): accepted and ignored, with no tools and
  no delegation events. This is limited; the app's own backstop still delegates
  claims about its sessions.

A `session.update` can carry `instructions` (front) and
`delegation.responses.instructions` (delegate) separately; the prompt is
re-composed when either changes, and the other part stays. A
`delegation.responses.tools` list replaces the tools; a missing key keeps them.

### Server to client

| Event | |
|---|---|
| `session.started {session:{id, model, expires_at, instructions, audio:{output:{voice}}}}` | the **first** frame; `expires_at` is epoch seconds (now plus `REALTIMEVOICE_WEBRTC_MAX_CALL_S`). The app drops microphone audio until it arrives |
| `session.input_transcript.delta {item_id, delta, start_ms, end_ms}` | the user's transcript; times are integer milliseconds since `session.started`, from the speech start and stop, with `end_ms >= start_ms` |
| `session.output_transcript.delta {item_id, delta, start_ms, end_ms}` | the assistant's speech; `start_ms == end_ms`, never going backwards |
| `…input_transcript.done {item_id, transcript}`, `…output_transcript.done` | the app ignores them |
| `session.delegation.created {delegation:{id, target:"responses"}, offset_ms}` | see below; `id` is `deleg_` plus 24 hex |
| `response.event {delegation_id, event}` | always carries the delegation's id |
| `session.closed {reason, session, usage:{seconds}}` | see below |
| `error {error:{type, code, message, client_event_id?}}` | `client_event_id` is the client's `event_id` when the error answers one |
| `session.input_audio.muted` / `unmuted {client_event_id}` | after the mute is applied |
| `session.instructions.appended`, `…thinking.appended`, `…commentary.appended {client_event_id, start_ms, end_ms}` | |
| `session.updated`, `input_audio_buffer.speech_started/stopped`, `output_audio_buffer.*` | passed through; the app ignores them |

Every other `response.*` and `conversation.*` event is not sent.

`session.closed` reasons: `close_requested` (the client asked), `remote_hangup`
(hangup or the peer left), `expired` (`REALTIMEVOICE_WEBRTC_MAX_CALL_S`), and
`connection_lost` for everything else, including the idle timeout. `content` is
never sent. It goes out **before** the peer connection closes, which follows
within about half a second; the app waits up to 600 ms for it.

### Delegation emulation

OpenAI's GPT-Live delegates work to another model and streams the rounds back.
Here the one local language model does both: it speaks and it calls the app's
tools. The server turns its function calls into the delegation the app expects.

1. When a round starts a function call and no delegation is open, the server
   sends `session.delegation.created` (a new id) and holds automatic answers to
   the user's speech while the delegation is open.
2. Each finished function call is sent as `response.event {delegation_id,
   event:{type:"response.output_item.done", item:{id, type:"function_call",
   status:"completed", call_id, name, arguments}}}`. The round ends with
   `response.event {event:{type:"response.completed", response:{id,
   status:"completed", output:[]}}}`. The delegation stays open.
3. The phone runs the tools and sends `response.item.create` (a
   `function_call_output`, capped at 12,000 characters) and `response.create`.
   `response.create` starts the next round; if it arrives while an answer (such
   as the filler sentence of the last round) is still playing, the round starts
   when that answer has finished.
4. A round with no function call is the final answer: its text goes out as an
   `output_item.done` message item (`output_text`), then `response.completed`,
   and the delegation closes. The app treats that text as already spoken.
5. A failed round sends `response.failed {response:{id, status:"failed",
   error:{code, message}}}` (the code of the last error, else `response_failed`)
   and closes the delegation. This includes a round that ends with no text and
   no function calls because the language model failed: it is reported as
   `response.failed` with that error, not as an empty `completed`. `response.cancelled` is never sent: the app would
   turn it into a failure.

A turn with no function call produces no delegation events.

**Barge-in.** A tool round cut while its filler plays still ends `completed`
with its calls, so the phone runs the tools. A round cut before any call ends
`completed` with nothing, and the app ends quietly. A cut final answer sends
the text of the response and `completed`. The user's speech while a delegation
is open is transcribed (so the app ends its waits) but answered only when the
phone continues or the delegation closes.

**Safety close.** A delegation that is open with no activity for 120 s while the
model is idle is closed quietly (log line `delegation_expired`). If the phone's
tool results for that delegation arrive later, they reopen it under the same
id; no new `session.delegation.created` is sent.

### Progress lines

About 5 s into a delegation the app sends a "still working" line as
`session.commentary.append`. In a Responses delegation the line normally
carries no `delegation_id` (the app sets one only for client delegations). The
app's rule is that a stale line may be lost but must never be spoken after the
result, so:

- if it carries an id that is not the open delegation, the line is dropped;
- while a delegation is open, it is also dropped if a response is active or a
  continuation is pending;
- otherwise it is spoken as a short side response: it runs without tools, sends
  no `response.event`, and leaves the delegation open.

Outside a delegation, commentary is relayed through the model as described in
the table below. `session.commentary.appended` is sent in every case.

### Limits

- While a delegation is open, the user's turns are held and answered with the
  next round: that one model call sees the tool results and what the user said,
  and answers both (no second call for the held turn). A long tool such as
  `wait_for_session` therefore keeps the assistant quiet until the phone sends
  its results, or until the 120 s close.
- A final answer cut by barge-in before any text ends as an empty
  `response.completed`, so the app may end the round quietly.
- A phone that keeps sending `response.create` is answered one continuation at a
  time.

### Client to server

| Event | Effect |
|---|---|
| `session.update {session}` | same mapping as the request's `session`, including the delegate-only form |
| `session.instructions.append`, `session.thinking.append` | a system item in the conversation; never starts an answer. System-role items are folded into the leading system message, in order, so strict chat templates (Gemma or Mistral style) keep working |
| `session.commentary.append {content, delegation_id}` | outside a delegation: a **user** item `[Relay this to the user now, briefly and in your own words; it was not said by the user] <content>`, then an answer is requested, so the model puts it in its own words. During a delegation: see [Progress lines](#progress-lines). `…commentary.appended` is always sent |
| `session.input_audio.mute` / `unmute` | inbound audio is dropped / used again |
| `response.item.create` | `conversation.item.create` (tool output capped) |
| `response.create` | continues after a tool round, once any active answer has finished |
| `session.close` | `session.closed {reason: "close_requested"}`, then the call ends |
| `session.start` | answered with the error `not_supported` (the app does not send it on WebRTC) |

An unknown event gets an `error` with a `code` and the `client_event_id`. A
harmless error without that id would make the app cut the assistant's audio.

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

### Testing with synthetic audio

The speech classifier rejects pure tones, so a test that feeds a generated sine
wave never sees speech. Patch it out so that only loudness decides, as
`tests/conftest.py` does: `_speech_classifier = lambda td: None`.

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
