"""GPT-Live dialect (`POST /v1/live/sessions`), as the OpenCode app speaks it.

Live speaks the same data channel as Realtime with other event names. The
event names and fields are the ones the app's client reads. The session behind
it is the same RealtimeSession; this module translates events and the session
object, and emulates what the app expects of `delegation: responses`: one model
here both speaks and calls the tools, the phone runs them and sends the
results back."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from .webrtc import cap_tool_output, scrub_fatal_markers

logger = logging.getLogger("realtimevoice.live")

IDLE_TIMEOUT_MIN_S = 5.0
IDLE_TIMEOUT_MAX_S = 3600.0
MAX_ALLOWED_EVENTS = 256
MAX_INPUT_ITEMS = 200
MAX_APPEND_CHARS = 8000
# a delegation the phone leaves alone this long (nothing running here) is closed
DELEGATION_IDLE_S = 120.0
# events the phone always gets, whatever allowed_server_events says
ALWAYS_SERVER_EVENTS = frozenset({"error", "session.started", "session.closed"})
PASSTHROUGH = frozenset(
    {
        "session.updated",
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "output_audio_buffer.started",
        "output_audio_buffer.stopped",
        "output_audio_buffer.cleared",
    }
)
# how our close reasons read in Live's vocabulary; anything else is a lost connection
CLOSE_REASONS = {
    "close_requested": "close_requested",
    "hangup": "remote_hangup",
    "remote_hangup": "remote_hangup",
    "max_duration": "expired",
}
# what the voice model is told when the same model also holds the tools
BRIDGE = (
    "# Acting for the user\n"
    "You are both the voice the user hears and the agent that acts. When a request needs one of your tools, "
    "call the tool yourself in this same turn; never say that you will hand the request to someone else. "
    "Before a tool call, say at most one short sentence, such as \"Let me check.\" When the tool results "
    "arrive, answer in one to three short spoken sentences. If a tool result says it failed, say so plainly. "
    "If the user said something new while the tools ran, give the result first, then answer what they said."
)
# a note from the phone is written for the model, not for the listener
COMMENTARY_PREFIX = "[Relay this to the user now, briefly and in your own words; it was not said by the user] "


def new_live_id() -> str:
    return f"sess_live_{uuid.uuid4().hex[:24]}"


def _allowed(raw: Any, name: str) -> frozenset[str] | None:
    """`"all"` (or absent) means no filter; a list names the allowed events.
    Anything else is refused: a filter that cannot be read never fails open."""
    if raw is None or raw == "all":
        return None
    if isinstance(raw, list) and len(raw) <= MAX_ALLOWED_EVENTS and all(isinstance(i, str) for i in raw):
        return frozenset(raw)
    raise ValueError(f"{name} must be \"all\" or a list of at most {MAX_ALLOWED_EVENTS} strings")


def parse_options(session: dict[str, Any]) -> dict[str, Any]:
    """What the Live session object says about the call itself. ValueError
    when an event filter is malformed."""
    client = session.get("client")
    if client is not None and not isinstance(client, dict):
        raise ValueError("client must be an object")
    channel = (client or {}).get("data_channel")
    if channel is not None and not isinstance(channel, dict):
        raise ValueError("client.data_channel must be an object")
    channel = channel or {}
    idle = session.get("idle_timeout_s")
    if isinstance(idle, bool) or not isinstance(idle, (int, float)):
        idle = None
    else:
        idle = max(IDLE_TIMEOUT_MIN_S, min(IDLE_TIMEOUT_MAX_S, float(idle)))
    return {
        "allowed_client": _allowed(channel.get("allowed_client_events"), "allowed_client_events"),
        "allowed_server": _allowed(channel.get("allowed_server_events"), "allowed_server_events"),
        "idle_timeout_s": idle,
    }


def input_items(raw: Any) -> list[dict[str, Any]]:
    """The text history of a Live session as conversation.item.create items."""
    items: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return items
    for entry in raw[:MAX_INPUT_ITEMS]:
        role = "user"
        content: Any = entry
        if isinstance(entry, dict):
            role = entry.get("role")
            if role == "developer":
                role = "system"
            if role not in ("user", "assistant", "system"):
                role = "user"
            content = entry.get("content", entry.get("text"))
        ptype = "output_text" if role == "assistant" else "input_text"
        parts: list[dict[str, str]] = []
        if isinstance(content, str):
            parts.append({"type": ptype, "text": content})
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    parts.append({"type": ptype, "text": part})
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append({"type": ptype, "text": part["text"]})
        parts = [p for p in parts if p["text"]]
        if parts:
            items.append({"type": "message", "role": role, "content": parts})
    return items


class _Round:
    """One response of an open delegation."""

    __slots__ = ("has_calls",)

    def __init__(self) -> None:
        self.has_calls = False


def _function_call_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "type": "function_call",
        "status": "completed",
        "call_id": item.get("call_id"),
        "name": item.get("name"),
        "arguments": item.get("arguments") or "{}",
    }


def _assistant_text(response: dict[str, Any]) -> str:
    """What the assistant message of a finished response said."""
    parts: list[str] = []
    for item in response.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict):
                text = part.get("transcript", part.get("text"))
                if isinstance(text, str):
                    parts.append(text)
    return "".join(parts).strip()


class LiveDialect:
    def __init__(
        self,
        live_id: str,
        model: str,
        *,
        allowed_client: frozenset[str] | None = None,
        allowed_server: frozenset[str] | None = None,
        max_call_s: float = 3600.0,
        clock: Any = time.monotonic,
    ):
        self.live_id = live_id
        self.model = model
        self.allowed_client = allowed_client
        self.allowed_server = allowed_server
        self.max_call_s = max_call_s
        self._clock = clock
        self._session: Any = None
        # the system prompt: what the app says itself, the bridge, and the
        # delegator's prompt (it carries the app's screen context)
        self._front = ""
        self._delegate = ""
        self._responses = False
        self._mapped_once = False
        # the clock of the call starts with session.started
        self._t0: float | None = None
        self._buffered: list[dict[str, Any]] = []
        self._speech_start_ms: int | None = None
        self._spans: dict[str, tuple[int, int]] = {}
        self._last_input_ms = 0
        self._last_output_ms = 0
        # the delegation emulation
        self.deleg_id: str | None = None
        self._rounds: dict[str, _Round] = {}
        self._last_error: dict[str, str] | None = None
        self.last_activity = 0.0
        # the delegation the 120 s close ended: late results for it re-open it
        self._expired_id: str | None = None
        # responses started for a note to relay: not rounds of the delegation
        self._side_ids: set[str] = set()

    def attach(self, session: Any) -> None:
        self._session = session

    # -- the session object

    @property
    def composed(self) -> str:
        parts = [self._front]
        if self._responses:
            parts += [BRIDGE, self._delegate]
        return "\n\n".join(part for part in parts if part)

    def map_session(self, live: dict[str, Any]) -> dict[str, Any]:
        """A Live session object (or the one of a session.update) as a Realtime
        session. `model` is not part of it (the model chain picks the set);
        client delegation and the delegator's own model and reasoning are
        ignored, the local model answers. The voice is the call's start only."""
        out: dict[str, Any] = {}
        before = self.composed
        if isinstance(live.get("instructions"), str):
            self._front = live["instructions"]
        delegation = live.get("delegation")
        if isinstance(delegation, dict):
            if isinstance(delegation.get("type"), str):
                self._responses = delegation["type"] == "responses"
            responses = delegation.get("responses")
            if self._responses and isinstance(responses, dict):
                if isinstance(responses.get("instructions"), str):
                    self._delegate = responses["instructions"]
                if isinstance(responses.get("tools"), list):
                    out["tools"] = responses["tools"]
        if self.composed != before:
            out["instructions"] = self.composed
        if not self._mapped_once:
            audio = live.get("audio")
            voice = ((audio or {}).get("output") or {}).get("voice") if isinstance(audio, dict) else None
            if isinstance(voice, str) and voice:
                out["audio"] = {"output": {"voice": voice}}
        self._mapped_once = True
        return out

    def session_object(self, public: dict[str, Any] | None) -> dict[str, Any]:
        public = public or {}
        return {
            "id": self.live_id,
            "model": self.model,
            "instructions": public.get("instructions", ""),
            "audio": {"output": {"voice": public.get("voice", "")}},
        }

    def closed_event(self, reason: str, session: Any) -> dict[str, Any]:
        public = None
        if session is not None:
            try:
                public = session.public_session()
            except Exception:  # noqa: BLE001 - a closing call still says goodbye
                public = None
        return {
            "type": "session.closed",
            "reason": CLOSE_REASONS.get(reason, "connection_lost"),
            "session": self.session_object(public),
            "usage": {"seconds": self._now_ms() // 1000},
        }

    # -- the clock

    def _now_ms(self) -> int:
        if self._t0 is None:
            return 0
        return max(0, int((self._clock() - self._t0) * 1000))

    def emit_direct(self, call: Any, obj: dict[str, Any]) -> None:
        """An event the dialect itself sends. Until session.started has gone
        out it waits: the phone gets that first."""
        if self._t0 is None:
            self._buffered.append(obj)
        elif self._server_allowed(obj["type"]):
            call.send_json(obj)

    # -- server -> client

    def outbound(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        etype = event.get("type")
        out: list[dict[str, Any]] = []
        if etype == "session.created":
            self._t0 = self._clock()
            session = self.session_object(event.get("session"))
            session["expires_at"] = time.time() + self.max_call_s
            out.append({"type": "session.started", "session": session})
            out.extend(self._buffered)
            self._buffered = []
        elif etype == "session.updated":
            out.append({"type": "session.updated", "session": self.session_object(event.get("session"))})
        elif etype == "error":
            out.append(self._error(event))
        elif etype in PASSTHROUGH:
            self._track_speech(event)
            out.append(event)
        elif etype == "conversation.item.input_audio_transcription.completed":
            out.extend(self._input_transcript(event))
        elif etype == "response.output_audio_transcript.delta":
            self._last_output_ms = ms = max(self._now_ms(), self._last_output_ms)
            out.append(
                {
                    "type": "session.output_transcript.delta",
                    "item_id": event.get("item_id"),
                    "delta": event.get("delta", ""),
                    "start_ms": ms,
                    "end_ms": ms,
                }
            )
        elif etype == "response.output_audio_transcript.done":
            out.append(
                {
                    "type": "session.output_transcript.done",
                    "item_id": event.get("item_id"),
                    "transcript": event.get("transcript", ""),
                }
            )
        elif etype == "response.created":
            self._last_error = None
            response_id = (event.get("response") or {}).get("id")
            if self.deleg_id is not None and isinstance(response_id, str) and response_id not in self._side_ids:
                self._rounds.setdefault(response_id, _Round())
        elif etype == "response.output_item.added" and (event.get("item") or {}).get("type") == "function_call":
            out.extend(self._call_added(event))
        elif etype == "response.output_item.done" and (event.get("item") or {}).get("type") == "function_call":
            out.extend(self._call_done(event))
        elif etype == "response.done":
            out.extend(self._round_done(event.get("response") or {}))
        return [e for e in out if self._server_allowed(e["type"])]

    def _server_allowed(self, etype: str) -> bool:
        return self.allowed_server is None or etype in ALWAYS_SERVER_EVENTS or etype in self.allowed_server

    def _error(self, event: dict[str, Any]) -> dict[str, Any]:
        raw = event.get("error") or {}
        error: dict[str, Any] = {
            "type": raw.get("type") or raw.get("code") or "error",
            "code": raw.get("code") or raw.get("type") or "error",
            "message": raw.get("message", ""),
        }
        if raw.get("event_id"):
            error["client_event_id"] = raw["event_id"]
        scrubbed = scrub_fatal_markers({"type": "error", "error": error})
        if self.deleg_id is not None:
            self._last_error = {"code": scrubbed["error"]["code"], "message": scrubbed["error"]["message"]}
        return scrubbed

    def _track_speech(self, event: dict[str, Any]) -> None:
        if event.get("type") == "input_audio_buffer.speech_started":
            self._speech_start_ms = self._now_ms()
        elif event.get("type") == "input_audio_buffer.speech_stopped":
            start = self._speech_start_ms if self._speech_start_ms is not None else self._now_ms()
            item_id = event.get("item_id")
            if isinstance(item_id, str):
                self._spans[item_id] = (start, max(start, self._now_ms()))
                while len(self._spans) > 16:
                    self._spans.pop(next(iter(self._spans)))
            self._speech_start_ms = None

    def _input_transcript(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        item_id = event.get("item_id")
        text = event.get("transcript", "")
        now = self._now_ms()
        start, end = self._spans.pop(item_id, (now, now)) if isinstance(item_id, str) else (now, now)
        start = max(start, self._last_input_ms)
        end = max(start, end)
        self._last_input_ms = end
        return [
            {"type": "session.input_transcript.delta", "item_id": item_id, "delta": text, "start_ms": start, "end_ms": end},
            {"type": "session.input_transcript.done", "item_id": item_id, "transcript": text},
        ]

    # -- the delegation emulation

    def _hold(self, on: bool) -> None:
        if self._session is not None:
            self._session.hold_auto_responses(on)

    def _open_delegation(self) -> dict[str, Any]:
        self.deleg_id = "deleg_" + uuid.uuid4().hex[:24]
        self._expired_id = None
        self.last_activity = self._clock()
        self._hold(True)
        logger.info("delegation_opened id=%s", self.live_id)
        return {
            "type": "session.delegation.created",
            "delegation": {"id": self.deleg_id, "target": "responses"},
            "offset_ms": self._now_ms(),
        }

    def _close_delegation(self) -> None:
        self.deleg_id = None
        self._rounds.clear()
        self._hold(False)

    def _response_event(self, inner: dict[str, Any]) -> dict[str, Any]:
        self.last_activity = self._clock()
        return {"type": "response.event", "delegation_id": self.deleg_id, "event": inner}

    def _reopen_expired(self) -> None:
        """Results for a delegation the 120 s close ended: the same id again,
        held again, with no new delegation.created (the phone still tracks it)."""
        if self._expired_id is None or self.deleg_id is not None:
            return
        self.deleg_id, self._expired_id = self._expired_id, None
        self.last_activity = self._clock()
        self._hold(True)
        logger.info("delegation_reopened id=%s", self.live_id)

    def _call_added(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        if event.get("response_id") in self._side_ids:
            return []
        out: list[dict[str, Any]] = []
        if self.deleg_id is None:
            out.append(self._open_delegation())
        response_id = event.get("response_id")
        if isinstance(response_id, str):
            self._rounds.setdefault(response_id, _Round())
        return out

    def _call_done(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        round_ = self._rounds.get(event.get("response_id"))
        if self.deleg_id is None or round_ is None:
            return []
        round_.has_calls = True
        return [
            self._response_event({"type": "response.output_item.done", "item": _function_call_item(event["item"])})
        ]

    def _round_done(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        response_id = response.get("id")
        if response_id in self._side_ids:
            self._side_ids.discard(response_id)
            return []
        round_ = self._rounds.pop(response_id, None) if isinstance(response_id, str) else None
        if round_ is None or self.deleg_id is None:
            return []
        out: list[dict[str, Any]] = []
        # an LLM error ends a response as `incomplete`: with nothing said and no
        # calls, the phone is told it failed, not that it completed with nothing.
        # A round cut by barge-in is not a failure, whatever error came along.
        errored = (
            response.get("status") != "cancelled"
            and not round_.has_calls
            and self._last_error is not None
            and not _assistant_text(response)
        )
        if response.get("status") == "failed" or errored:
            error = self._last_error or {}
            out.append(
                self._response_event(
                    {
                        "type": "response.failed",
                        "response": {
                            "id": response_id,
                            "status": "failed",
                            "error": {
                                "code": error.get("code") or "response_failed",
                                "message": error.get("message") or "the response failed",
                            },
                        },
                    }
                )
            )
            self._close_delegation()
            return out
        if not round_.has_calls:
            text = _assistant_text(response)
            if text:
                out.append(
                    self._response_event(
                        {
                            "type": "response.output_item.done",
                            "item": {
                                "type": "message",
                                "role": "assistant",
                                "status": "completed",
                                "content": [{"type": "output_text", "text": text}],
                            },
                        }
                    )
                )
        # a cancelled round is reported as completed: `cancelled` reads as a failure to the app
        out.append(
            self._response_event(
                {"type": "response.completed", "response": {"id": response_id, "status": "completed", "output": []}}
            )
        )
        if not round_.has_calls:
            self._close_delegation()
        return out

    def tick(self, now: float) -> None:
        """Called by the call's supervisor. A delegation the phone has left
        alone for DELEGATION_IDLE_S, with nothing running here, is closed so
        the conversation is never held for good."""
        if self.deleg_id is None or self._session is None:
            return
        if self._session._active_response is None and now - self.last_activity >= DELEGATION_IDLE_S:
            logger.info("delegation_expired id=%s", self.live_id)
            self._expired_id = self.deleg_id
            self._close_delegation()

    # -- client -> server

    def _commentary(self, call: Any, event: dict[str, Any], content: str, forward: Any) -> None:
        """The app's note is written for the model: the model says it to the
        listener. A user item keeps its place in the history (system items are
        merged into the prompt). While a delegation is open it is a side
        response without tools, and only when nothing else is going on: a stale
        line is fine to lose, never to speak after the result."""
        session = call.session
        note = {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": COMMENTARY_PREFIX + content}],
            },
        }
        delegation_id = event.get("delegation_id")
        reason = None
        if isinstance(delegation_id, str) and delegation_id != self.deleg_id:
            reason = "stale_delegation"
        elif self.deleg_id is not None:
            if session._active_response is not None:
                reason = "response_active"
            elif session._continuation_pending:
                reason = "continuation_pending"
        if reason is not None:
            logger.info("commentary_dropped id=%s reason=%s", self.live_id, reason)
            return
        if self.deleg_id is None:
            forward(note)
            session.request_continuation()
            return
        forward(note)
        if session.request_side_response():
            self._side_ids.add(session._active_response.id)

    def inbound(self, call: Any, event: dict[str, Any]) -> None:
        session = call.session
        etype = event.get("type")
        client_id = event.get("event_id") if isinstance(event.get("event_id"), str) else None

        def fail(message: str, code: str = "invalid_request_error") -> None:
            session._emit_error(message, code=code, client_event_id=client_id)

        def forward(forwarded: dict[str, Any]) -> None:
            if client_id:
                forwarded = {**forwarded, "event_id": client_id}
            session.handle_event(forwarded)

        def done(kind: str) -> None:
            now_ms = self._now_ms()
            self.emit_direct(call, {"type": kind, "client_event_id": client_id, "start_ms": now_ms, "end_ms": now_ms})

        if self.allowed_client is not None and etype not in self.allowed_client:
            fail(f"client event {etype!r} is not allowed on this session", "event_not_allowed")
            return
        if etype == "session.update":
            payload = event.get("session")
            if not isinstance(payload, dict):
                fail("session.update requires a 'session' object")
                return
            forward({"type": "session.update", "session": self.map_session(payload)})
        elif etype in ("session.instructions.append", "session.thinking.append", "session.commentary.append"):
            content = event.get("content")
            if not isinstance(content, str) or not content.strip() or len(content) > MAX_APPEND_CHARS:
                fail(f"{etype} requires a non-empty 'content' string", "invalid_value")
                return
            if etype == "session.commentary.append":
                self._commentary(call, event, content, forward)
            else:
                # context only: never starts a response
                forward(
                    {
                        "type": "conversation.item.create",
                        "item": {"type": "message", "role": "system", "content": [{"type": "input_text", "text": content}]},
                    }
                )
            done(etype.replace(".append", ".appended"))
        elif etype in ("session.input_audio.mute", "session.input_audio.unmute"):
            call.muted = etype.endswith(".mute")
            if call.muted:
                session.handle_event({"type": "input_audio_buffer.clear"})
            self.emit_direct(
                call,
                {"type": "session.input_audio.muted" if call.muted else "session.input_audio.unmuted", "client_event_id": client_id},
            )
        elif etype == "response.item.create":
            self._reopen_expired()
            self.last_activity = self._clock()
            item = event.get("item")
            forward({"type": "conversation.item.create", "item": cap_tool_output(item) if isinstance(item, dict) else item})
        elif etype == "response.create":
            self._reopen_expired()
            self.last_activity = self._clock()
            session.request_continuation()
        elif etype == "session.close":
            call.request_close("close_requested")
        elif etype == "session.start":
            fail("session.start is not supported: the session starts with the call", "not_supported")
        else:
            fail(f"unknown event type: {etype!r}", "unknown_event_type")
