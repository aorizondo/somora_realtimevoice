"""GPT-Live dialect (`POST /v1/live/sessions`), best effort.

Live speaks the same data channel as Realtime with other event names. The
parts OpenAI documents are mirrored; the transcript event names are not
documented and are OUR choice (`session.input_transcript.*`,
`session.output_transcript.*`). The session behind it is the same
RealtimeSession; this module only translates events and the session object."""

from __future__ import annotations

import time
import uuid
from typing import Any

IDLE_TIMEOUT_MIN_S = 5.0
IDLE_TIMEOUT_MAX_S = 3600.0
MAX_ALLOWED_EVENTS = 256
MAX_INPUT_ITEMS = 200
MAX_APPEND_CHARS = 8000
# events the phone always gets, whatever allowed_server_events says
ALWAYS_SERVER_EVENTS = frozenset({"error", "session.started", "session.closed"})
PASSTHROUGH = frozenset(
    {
        "error",
        "session.updated",
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "output_audio_buffer.started",
        "output_audio_buffer.stopped",
        "output_audio_buffer.cleared",
    }
)
# how our close reasons read in Live's vocabulary
CLOSE_REASONS = {
    "close_requested": "close_requested",
    "hangup": "remote_hangup",
    "remote_hangup": "remote_hangup",
    "idle_timeout": "expired",
    "max_duration": "expired",
}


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


def map_live_session(live: dict[str, Any]) -> dict[str, Any]:
    """A Live session object as a Realtime session (`initial_session` /
    session.update). `model` is not part of it (the model chain picks the
    set); client-side delegation is ignored, the local LLM answers."""
    out: dict[str, Any] = {}
    if isinstance(live.get("instructions"), str):
        out["instructions"] = live["instructions"]
    audio = live.get("audio")
    voice = ((audio or {}).get("output") or {}).get("voice") if isinstance(audio, dict) else None
    if isinstance(voice, str) and voice:
        out["audio"] = {"output": {"voice": voice}}
    delegation = live.get("delegation")
    if isinstance(delegation, dict) and delegation.get("type") == "responses":
        responses = delegation.get("responses")
        tools = responses.get("tools") if isinstance(responses, dict) else None
        if isinstance(tools, list):
            out["tools"] = tools
    return out


def input_items(raw: Any) -> list[dict[str, Any]]:
    """The text history of a Live session as conversation.item.create items."""
    items: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return items
    for entry in raw[:MAX_INPUT_ITEMS]:
        role = "user"
        content: Any = entry
        if isinstance(entry, dict):
            role = entry.get("role") if entry.get("role") in ("user", "assistant", "system") else "user"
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


class LiveDialect:
    def __init__(
        self,
        live_id: str,
        model: str,
        *,
        allowed_client: frozenset[str] | None = None,
        allowed_server: frozenset[str] | None = None,
    ):
        self.live_id = live_id
        self.model = model
        self.allowed_client = allowed_client
        self.allowed_server = allowed_server
        self._t0 = time.monotonic()

    # -- the session object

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
            "usage": {},
        }

    # -- server -> client

    def outbound(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        etype = event.get("type")
        out: list[dict[str, Any]] = []
        if etype == "session.created":
            out.append({"type": "session.started", "session": self.session_object(event.get("session"))})
        elif etype == "session.updated":
            out.append({"type": "session.updated", "session": self.session_object(event.get("session"))})
        elif etype in PASSTHROUGH:
            out.append(event)
        elif etype == "conversation.item.input_audio_transcription.completed":
            item_id = event.get("item_id")
            text = event.get("transcript", "")
            out.append({"type": "session.input_transcript.delta", "item_id": item_id, "delta": text})
            out.append({"type": "session.input_transcript.done", "item_id": item_id, "transcript": text})
        elif etype == "response.output_audio_transcript.delta":
            out.append(
                {"type": "session.output_transcript.delta", "item_id": event.get("item_id"), "delta": event.get("delta", "")}
            )
        elif etype == "response.output_audio_transcript.done":
            out.append(
                {
                    "type": "session.output_transcript.done",
                    "item_id": event.get("item_id"),
                    "transcript": event.get("transcript", ""),
                }
            )
        elif etype == "response.output_item.done" and (event.get("item") or {}).get("type") == "function_call":
            out.append({"type": "response.event", "event": event})
        return [e for e in out if self._server_allowed(e["type"])]

    def _server_allowed(self, etype: str) -> bool:
        return self.allowed_server is None or etype in ALWAYS_SERVER_EVENTS or etype in self.allowed_server

    # -- client -> server

    def inbound(self, call: Any, event: dict[str, Any]) -> None:
        session = call.session
        etype = event.get("type")
        if self.allowed_client is not None and etype not in self.allowed_client:
            session._emit_error(f"client event {etype!r} is not allowed on this session", code="event_not_allowed")
            return
        if etype == "session.update":
            payload = event.get("session")
            if not isinstance(payload, dict):
                session._emit_error("session.update requires a 'session' object")
                return
            session.handle_event({"type": "session.update", "session": map_live_session(payload)})
        elif etype in ("session.instructions.append", "session.thinking.append", "session.commentary.append"):
            content = event.get("content")
            if not isinstance(content, str) or not content.strip() or len(content) > MAX_APPEND_CHARS:
                session._emit_error(f"{etype} requires a non-empty 'content' string", code="invalid_value")
                return
            if etype == "session.commentary.append":
                # spoken verbatim, as a response of its own
                session.speak(content)
            else:
                # context only: never starts a response
                session.handle_event(
                    {
                        "type": "conversation.item.create",
                        "item": {"type": "message", "role": "system", "content": [{"type": "input_text", "text": content}]},
                    }
                )
            now_ms = int((time.monotonic() - self._t0) * 1000)
            appended = {"type": etype.replace(".append", ".appended"), "start_ms": now_ms, "end_ms": now_ms}
            if self._server_allowed(appended["type"]):
                call.send_json(appended)
        elif etype in ("session.input_audio.mute", "session.input_audio.unmute"):
            call.muted = etype.endswith(".mute")
            if call.muted:
                session.handle_event({"type": "input_audio_buffer.clear"})
        elif etype == "response.item.create":
            session.handle_event({"type": "conversation.item.create", "item": event.get("item")})
        elif etype == "response.create":
            session.handle_event(event)
        elif etype == "session.close":
            call.request_close("close_requested")
        elif etype == "session.start":
            session._emit_error("session.start is not supported: the session starts with the call", code="not_supported")
        else:
            session._emit_error(f"unknown event type: {etype!r}", code="unknown_event_type")
