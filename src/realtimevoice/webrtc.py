"""WebRTC transport (aiortc): one call = one peer connection carrying the
caller's microphone (RTP in), the assistant's speech (RTP out) and the realtime
events (data channel `oai-events`) of one RealtimeSession."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import copy
import fractions
import json
import logging
import re
import time
import uuid
from typing import Any, Callable

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.exceptions import InvalidStateError
from aiortc.mediastreams import MediaStreamError

from .config import WebRtcConfig
from .transport import Opened, close_opened, open_session, pump_events

logger = logging.getLogger("realtimevoice.webrtc")

__all__ = [
    "AppCompat",
    "CallLimitError",
    "CallRegistry",
    "InvalidOffer",
    "PacedPcmTrack",
    "WebRtcCall",
    "WebRtcConfig",
    "parse_dcid",
    "cap_tool_output",
    "rewrite_candidates",
    "sanitize_session",
    "scrub_fatal_markers",
]

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 480  # 20 ms at 24 kHz
FRAME_BYTES = FRAME_SAMPLES * 2
BYTES_PER_MS = SAMPLE_RATE * 2 / 1000.0
# what the track keeps queued at most; the session paces its writes, so this
# only bounds a misbehaving producer (the oldest audio gives way)
MAX_BUFFER_MS = 30_000
# microphone audio reaches the session in pieces of this size
INBOUND_BATCH_MS = 100
DCID_RE = re.compile(r"^\d{1,5}$")
DATA_CHANNEL_LABEL = "oai-events"


class CallLimitError(Exception):
    """Too many calls are open."""


class InvalidOffer(Exception):
    """aiortc did not accept the SDP offer."""


# ------------------------------------------------------------------ helpers


def parse_dcid(raw: str | None) -> int | None:
    """`?dcid=N` of a negotiated data channel; ValueError when unusable."""
    if raw is None:
        return None
    if not DCID_RE.fullmatch(raw) or int(raw) > 65534:
        raise ValueError("dcid must be an integer from 0 to 65534")
    return int(raw)


def sanitize_session(
    session: dict[str, Any], warnings: list[str] | None = None, *, transport_fields: bool = True
) -> dict[str, Any]:
    """The client's session as `initial_session`: what a WebRTC client sends
    for its own transport (type, model, audio formats, speed) is dropped, and
    `semantic_vad` becomes `server_vad` with a warning. Instructions, voice,
    tools and the rest are honoured exactly as on the WebSocket. With
    `transport_fields=False` (the WebSocket carries audio formats itself, they
    are validated as usual) only `type`, `model` and the VAD are touched."""
    out = copy.deepcopy(session) if isinstance(session, dict) else {}
    out.pop("type", None)
    out.pop("model", None)
    audio = out.get("audio")
    if transport_fields and isinstance(audio, dict):
        for side, keys in (("input", ("format",)), ("output", ("format", "speed"))):
            part = audio.get(side)
            if isinstance(part, dict):
                for key in keys:
                    part.pop(key, None)

    def fix_vad(td: Any) -> None:
        if isinstance(td, dict) and td.get("type") == "semantic_vad":
            td["type"] = "server_vad"
            eagerness = td.pop("eagerness", None)
            if "silence_duration_ms" not in td and eagerness in EAGERNESS_SILENCE_MS:
                td["silence_duration_ms"] = EAGERNESS_SILENCE_MS[eagerness]
            if warnings is not None and "semantic_vad_mapped_to_server_vad" not in warnings:
                warnings.append("semantic_vad_mapped_to_server_vad")
                logger.info("semantic_vad_mapped_to_server_vad")

    fix_vad(out.get("turn_detection"))
    if isinstance(audio, dict) and isinstance(audio.get("input"), dict):
        fix_vad(audio["input"].get("turn_detection"))
    return out


# ------------------------------------------------------------ app compatibility

# `semantic_vad` eagerness as the silence that ends a turn; medium, auto and a
# missing value keep the set's own
EAGERNESS_SILENCE_MS = {"low": 800, "high": 300}
MAX_TOOL_OUTPUT_CHARS = 12_000

# The app ends the call when an error's type, code or message holds one of
# these words, whatever the error is about. Upstream text can carry them
# ("Permission denied", "invalid_api_key"): they are reworded, in this order.
_FATAL_MARKERS = (
    (re.compile(r"invalid_api_key", re.I), "invalid_credential"),
    (re.compile(r"insufficient_quota", re.I), "usage_limit"),
    (re.compile(r"model_not_found", re.I), "unknown_model"),
    (re.compile(r"api[ _-]?key", re.I), "credential"),
    (re.compile(r"authentication", re.I), "auth"),
    (re.compile(r"permissions?", re.I), "access"),
    (re.compile(r"quota|billing", re.I), "usage limit"),
)


def _scrub_text(text: str) -> str:
    for pattern, replacement in _FATAL_MARKERS:
        text = pattern.sub(replacement, text)
    return text


def scrub_fatal_markers(event: dict[str, Any]) -> dict[str, Any]:
    """An error event without the words the app treats as fatal (in `type`,
    `code` and `message`). Returns a copy; other events pass unchanged."""
    error = event.get("error")
    if event.get("type") != "error" or not isinstance(error, dict):
        return event
    cleaned = dict(error)
    for key in ("type", "code", "message"):
        if isinstance(cleaned.get(key), str):
            cleaned[key] = _scrub_text(cleaned[key])
    return {**event, "error": cleaned}


def cap_tool_output(item: dict[str, Any]) -> dict[str, Any]:
    """A `function_call_output` item whose output is bounded, so one huge tool
    result cannot fill the model's context. Returns a copy when it cuts."""
    output = item.get("output")
    if item.get("type") != "function_call_output" or not isinstance(output, str):
        return item
    if len(output) <= MAX_TOOL_OUTPUT_CHARS:
        return item
    more = len(output) - MAX_TOOL_OUTPUT_CHARS
    return {**item, "output": output[:MAX_TOOL_OUTPUT_CHARS] + f"\n[output truncated: {more} more characters]"}


class AppCompat:
    """What the OpenCode app's Realtime client needs between it and the
    session: its `semantic_vad` and repeated voice in `session.update`, a bounded
    tool output, the busy code it waits for and errors without words it takes
    as fatal. `mode` is "webrtc" (data channel) or "websocket" (ephemeral token)."""

    def __init__(self, mode: str):
        self.mode = mode
        self.client_voice: str | None = None

    def _record_voice(self, session: dict[str, Any]) -> str | None:
        audio = session.get("audio")
        output = audio.get("output") if isinstance(audio, dict) else None
        voice = output.get("voice") if isinstance(output, dict) else None
        if not isinstance(voice, str):
            voice = session.get("voice")
        return voice if isinstance(voice, str) else None

    def initial(self, session: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
        out = sanitize_session(session, warnings, transport_fields=self.mode == "webrtc")
        self.client_voice = self._record_voice(out)
        return out

    def inbound(self, event: dict[str, Any]) -> dict[str, Any]:
        etype = event.get("type")
        if etype == "session.update" and isinstance(event.get("session"), dict):
            payload = sanitize_session(event["session"], None, transport_fields=self.mode == "webrtc")
            voice = self._record_voice(payload)
            if self.client_voice is None:
                self.client_voice = voice
            if voice is not None and voice == self.client_voice:
                # the app repeats its voice on every update: not a change
                payload.pop("voice", None)
                audio = payload.get("audio")
                if isinstance(audio, dict) and isinstance(audio.get("output"), dict):
                    audio["output"].pop("voice", None)
            return {**event, "session": payload}
        item = event.get("item")
        if etype == "conversation.item.create" and isinstance(item, dict) and item.get("type") == "function_call_output":
            return {**event, "item": cap_tool_output(item)}
        return event

    def outbound(self, event: dict[str, Any]) -> dict[str, Any]:
        if event.get("type") != "error" or not isinstance(event.get("error"), dict):
            return event
        error = event["error"]
        if error.get("code") == "already_active_response":
            # the code the app keeps an owed reply for
            event = {**event, "error": {**error, "code": "conversation_already_has_active_response",
                                        "type": "conversation_already_has_active_response"}}
        return scrub_fatal_markers(event)


_CANDIDATE_RE = re.compile(r"^(a=candidate:\S+ \d+ \S+ \d+ )(\S+)( \d+ typ host\b.*)$")


def rewrite_candidates(sdp: str, advertised_ip: str) -> str:
    """Behind NAT or a Docker bridge the host candidates carry addresses the
    phone cannot reach: IPv4 host candidates get `advertised_ip`, IPv6 host
    candidates are dropped (the phone would try them first)."""
    if not advertised_ip:
        return sdp
    lines: list[str] = []
    seen: set[str] = set()
    for line in sdp.split("\r\n"):
        match = _CANDIDATE_RE.match(line)
        if match:
            if ":" in match.group(2):
                continue
            line = match.group(1) + advertised_ip + match.group(3)
            # the same address and port reached through several interfaces
            # differs only in its foundation
            key = line.split(" ", 1)[1]
            if key in seen:
                continue
            seen.add(key)
        lines.append(line)
    return "\r\n".join(lines)


# -------------------------------------------------------------------- track


class _Ledger:
    __slots__ = ("item_id", "written_ms", "played_ms", "pending", "ended", "started")

    def __init__(self, item_id: str):
        self.item_id = item_id
        self.written_ms = 0.0
        self.played_ms = 0.0
        self.pending = 0  # bytes queued and not played
        self.ended = False
        self.started = False


class PacedPcmTrack(MediaStreamTrack):
    """The assistant's voice as an outgoing audio track (also the session's
    AudioSink). `recv()` paces itself against the monotonic clock, one 20 ms
    frame at a time, and returns silence when nothing is queued: the RTP
    sender does not pace anything. It counts what it really played, per
    response, so a barge-in truncates the transcript where the caller heard
    the speech stop."""

    kind = "audio"

    def __init__(self, *, max_buffer_ms: int = MAX_BUFFER_MS, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self.on_playout: Callable[[str, str, str, float], None] | None = None
        self._clock = clock
        self._max_bytes = int(max_buffer_ms * BYTES_PER_MS)
        self._queue: collections.deque[tuple[str, bytes]] = collections.deque()
        self._buffered = 0
        self._ledger: dict[str, _Ledger] = {}
        self._start: float | None = None
        self._count = 0
        self.overflow_dropped_ms = 0.0

    # -- AudioSink

    @property
    def playing(self) -> bool:
        return self._buffered > 0

    def write(self, response_id: str, item_id: str, pcm24k: bytes) -> None:
        pcm = pcm24k[: len(pcm24k) // 2 * 2]
        if not pcm:
            return
        ledger = self._ledger.get(response_id)
        if ledger is None:
            ledger = self._ledger[response_id] = _Ledger(item_id)
        ledger.written_ms += len(pcm) / BYTES_PER_MS
        ledger.pending += len(pcm)
        self._queue.append((response_id, pcm))
        self._buffered += len(pcm)
        while self._buffered > self._max_bytes and self._queue:
            old_id, old = self._queue.popleft()
            self._buffered -= len(old)
            self.overflow_dropped_ms += len(old) / BYTES_PER_MS
            old_ledger = self._ledger.get(old_id)
            if old_ledger is not None:
                old_ledger.pending -= len(old)
                self._settle(old_id, old_ledger)

    def end(self, response_id: str) -> None:
        ledger = self._ledger.get(response_id)
        if ledger is None:
            return
        ledger.ended = True
        self._settle(response_id, ledger)

    def flush(self) -> list[tuple[str, str, float, float]]:
        out = [
            (rid, led.item_id, led.played_ms, max(0.0, led.written_ms - led.played_ms))
            for rid, led in self._ledger.items()
            if led.pending > 0
        ]
        self._ledger.clear()
        self._queue.clear()
        self._buffered = 0
        return out

    # -- MediaStreamTrack

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        if self._start is None:
            self._start = self._clock()
        else:
            wait = self._start + self._count * 0.02 - self._clock()
            if wait > 0:
                await asyncio.sleep(wait)
            elif wait < -0.2:
                # the loop stalled: start over instead of sending a burst
                self._start = self._clock() - self._count * 0.02
        if self.readyState != "live":
            raise MediaStreamError
        data, parts = self._take(FRAME_BYTES)
        if len(data) < FRAME_BYTES:
            data = data + bytes(FRAME_BYTES - len(data))
        frame = av.AudioFrame.from_ndarray(
            np.frombuffer(data, dtype="<i2").reshape(1, -1), format="s16", layout="mono"
        )
        frame.sample_rate = SAMPLE_RATE
        frame.pts = self._count * FRAME_SAMPLES
        frame.time_base = fractions.Fraction(1, SAMPLE_RATE)
        self._count += 1
        self._played(parts)
        return frame

    # -- internals

    def _take(self, n: int) -> tuple[bytes, list[tuple[str, int]]]:
        out = bytearray()
        parts: list[tuple[str, int]] = []
        while len(out) < n and self._queue:
            rid, chunk = self._queue[0]
            need = n - len(out)
            if len(chunk) <= need:
                out += chunk
                parts.append((rid, len(chunk)))
                self._queue.popleft()
            else:
                out += chunk[:need]
                parts.append((rid, need))
                self._queue[0] = (rid, chunk[need:])
        self._buffered -= len(out)
        return bytes(out), parts

    def _played(self, parts: list[tuple[str, int]]) -> None:
        for rid, nbytes in parts:
            ledger = self._ledger.get(rid)
            if ledger is None:
                continue
            ledger.pending -= nbytes
            ledger.played_ms += nbytes / BYTES_PER_MS
            if not ledger.started:
                ledger.started = True
                self._fire("started", rid, ledger)
            self._settle(rid, ledger)

    def _settle(self, rid: str, ledger: _Ledger) -> None:
        """A finished response that has nothing left to play has stopped."""
        if ledger.ended and ledger.pending <= 0:
            self._ledger.pop(rid, None)
            self._fire("stopped", rid, ledger)

    def _fire(self, kind: str, rid: str, ledger: _Ledger) -> None:
        callback = self.on_playout
        if callback is None:
            return
        try:
            callback(kind, rid, ledger.item_id, ledger.played_ms)
        except Exception:  # noqa: BLE001 - a callback must not break the media clock
            logger.exception("playout callback failed")


# ---------------------------------------------------------------- registry


class CallRegistry:
    """The open calls of this process (`app.state.webrtc_calls`)."""

    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self._calls: dict[str, WebRtcCall] = {}

    def __len__(self) -> int:
        return len(self._calls)

    def add(self, call: "WebRtcCall") -> None:
        """Take a slot, synchronously: two requests racing for the last slot
        cannot both get it, whatever they await afterwards."""
        if len(self._calls) >= self.max_calls:
            raise CallLimitError
        self._calls[call.id] = call

    def get(self, call_id: str) -> "WebRtcCall | None":
        return self._calls.get(call_id)

    def remove(self, call_id: str) -> None:
        self._calls.pop(call_id, None)

    async def close_all(self, reason: str = "shutdown") -> None:
        calls = list(self._calls.values())
        if calls:
            await asyncio.gather(*(c.close(reason) for c in calls), return_exceptions=True)


# -------------------------------------------------------------------- call


class WebRtcCall:
    def __init__(
        self,
        app: Any,
        registry: CallRegistry,
        cfg: WebRtcConfig,
        *,
        call_id: str | None = None,
        live: Any = None,
        compat: AppCompat | None = None,
        idle_timeout_s: float | None = None,
    ):
        self.id = call_id or f"rtc_{uuid.uuid4().hex[:24]}"
        self.app = app
        self.registry = registry
        self.cfg = cfg
        self.live = live
        self.compat = compat
        self.idle_timeout_s = idle_timeout_s if idle_timeout_s is not None else cfg.idle_timeout_s
        self.track = PacedPcmTrack()
        self.pc: RTCPeerConnection | None = None
        self.dc: Any = None
        self.opened: Opened | None = None
        self.muted = False
        self.close_reason = ""
        self._loop = asyncio.get_running_loop()
        self._closing = False
        self._done = asyncio.Event()
        self._close_task: asyncio.Task | None = None
        self._connected = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._pump_started = False
        self._inbound_started = False
        self._last_inbound = time.monotonic()
        self._started_at = time.monotonic()
        self.inbound_frames = 0

    # -- setup

    @property
    def session(self):
        return self.opened.session if self.opened is not None else None

    async def open(
        self,
        model: str,
        *,
        initial_session: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
    ) -> Opened:
        """Create the session behind this call (TransportRefusal on refusal)."""
        self.opened = await open_session(
            self.app,
            model,
            initial_session=initial_session,
            audio_sink=self.track,
            warnings=warnings,
            on_closed=self._session_closed,
        )
        return self.opened

    async def start(self, offer_sdp: str, dcid: int | None) -> str:
        """Negotiate: the SDP answer (non-trickle: candidates included)."""
        ice = [RTCIceServer(**server) for server in self.cfg.ice_servers]
        # never None: aiortc would silently add a public STUN server
        pc = self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice))
        pc.on("connectionstatechange", self._on_state)
        pc.on("track", self._on_track)
        if dcid is not None:
            # negotiated channel: no datachannel event, created before the offer is read
            self._bind_dc(pc.createDataChannel(DATA_CHANNEL_LABEL, negotiated=True, id=dcid))
        else:
            pc.on("datachannel", self._on_datachannel)
        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type="offer"))
            pc.addTrack(self.track)
            await pc.setLocalDescription(await pc.createAnswer())
        except Exception as exc:  # noqa: BLE001 - aiortc raises assorted errors on a bad offer
            raise InvalidOffer(type(exc).__name__) from exc
        answer = pc.localDescription.sdp
        if self.cfg.advertised_ip:
            answer = rewrite_candidates(answer, self.cfg.advertised_ip)
        self._spawn(self._supervise())
        logger.info(
            "call_started id=%s offer_bytes=%d answer_bytes=%d dcid=%s",
            self.id, len(offer_sdp), len(answer), dcid,
        )
        return answer

    # -- events in and out

    def _bind_dc(self, dc: Any) -> None:
        if self.dc is not None:
            return
        self.dc = dc
        dc.on("open", self._on_dc_open)
        dc.on("message", self._on_dc_message)
        dc.on("close", self._on_dc_close)
        if dc.readyState == "open":
            self._on_dc_open()

    def _on_datachannel(self, channel: Any) -> None:
        self._bind_dc(channel)

    def _on_dc_open(self) -> None:
        if self._pump_started or self.opened is None:
            return
        self._pump_started = True

        async def send(event: dict[str, Any]) -> None:
            if self.live is not None:
                outs = self.live.outbound(event)
            else:
                outs = [self.compat.outbound(event) if self.compat is not None else event]
            for out in outs:
                self.send_json(out)

        task = self._spawn(pump_events(self.opened.session, send))
        self.opened.sender_task = task
        logger.info("dc_open id=%s", self.id)

    def send_json(self, obj: dict[str, Any]) -> None:
        dc = self.dc
        if dc is None or dc.readyState != "open":
            return
        try:
            dc.send(json.dumps(obj, separators=(",", ":")))
        except (ValueError, InvalidStateError) as exc:
            logger.warning("dc_send_dropped id=%s type=%s reason=%s", self.id, obj.get("type"), type(exc).__name__)

    def _on_dc_message(self, message: Any) -> None:
        session = self.session
        if session is None or self._closing:
            return
        if not isinstance(message, str):
            session._emit_error(
                "binary frames are not supported; send JSON events", code="binary_frame_not_supported"
            )
            return
        try:
            event = json.loads(message)
        except ValueError:
            session._emit_error("invalid JSON frame", code="invalid_json")
            return
        if not isinstance(event, dict):
            session._emit_error("event must be a JSON object", code="invalid_json")
            return
        if self.live is not None:
            self.live.inbound(self, event)
        else:
            session.handle_event(self.compat.inbound(event) if self.compat is not None else event)

    def request_close(self, reason: str) -> None:
        """Close the call from inside an event handler."""
        if not self._closing:
            self._spawn(self.close(reason))

    def _on_dc_close(self) -> None:
        if not self._closing:
            self._spawn(self.close("remote_hangup"))

    # -- audio in

    def _on_track(self, track: Any) -> None:
        if track.kind != "audio" or self._inbound_started:
            return
        self._inbound_started = True
        self._spawn(self._pump_inbound(track))

    async def _pump_inbound(self, track: Any) -> None:
        # ONE resampler per call: it carries filter state across frames
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        batch = bytearray()
        batch_bytes = int(INBOUND_BATCH_MS * BYTES_PER_MS)
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            self._last_inbound = time.monotonic()
            self.inbound_frames += 1
            session = self.session
            if session is None:
                continue
            for out in resampler.resample(frame):
                batch += out.to_ndarray().tobytes()
            while len(batch) >= batch_bytes:
                pcm = bytes(batch[:batch_bytes])
                del batch[:batch_bytes]
                if not self.muted:
                    session.push_pcm(pcm)

    # -- lifecycle

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = self._loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(self._log_failure)
        return task

    def _log_failure(self, task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error("call_task_failed id=%s reason=%s", self.id, type(task.exception()).__name__)

    async def _on_state(self) -> None:
        state = self.pc.connectionState if self.pc is not None else "closed"
        logger.info("connection_state id=%s state=%s", self.id, state)
        if state == "connected":
            self._connected.set()
        elif state in ("failed", "closed") and not self._closing:
            await self.close("connection_lost")

    def _session_closed(self) -> None:
        if not self._closing:
            self._spawn(self.close("session_closed"))

    async def _supervise(self) -> None:
        """Connect timeout, then idle (no inbound RTP) and maximum duration."""
        try:
            await asyncio.wait_for(self._connected.wait(), self.cfg.connect_timeout_s)
        except asyncio.TimeoutError:
            await self.close("connect_timeout")
            return
        connected_at = time.monotonic()
        self._last_inbound = connected_at
        tick = max(0.02, min(1.0, self.idle_timeout_s / 4, self.cfg.max_call_s / 4))
        while True:
            await asyncio.sleep(tick)
            now = time.monotonic()
            if self.live is not None:
                self.live.tick(now)
            if now - connected_at >= self.cfg.max_call_s:
                await self.close("max_duration")
                return
            if now - self._last_inbound >= self.idle_timeout_s:
                await self.close("idle_timeout")
                return

    async def close(self, reason: str) -> None:
        """Idempotent. The teardown runs in a task of its own and is awaited
        under shield: a caller that is cancelled (hangup handler, shutdown)
        cannot leave the session, backends or peer connection behind. A caller
        arriving while another close runs waits for it."""
        if not self._closing:
            self._closing = True
            self.close_reason = reason
            self._close_task = self._loop.create_task(self._teardown(reason))
        await asyncio.shield(self._close_task)

    async def _teardown(self, reason: str) -> None:
        try:
            logger.info("call_closing id=%s reason=%s", self.id, reason)
            if self.live is not None and self.dc is not None and self.dc.readyState == "open":
                self.send_json(self.live.closed_event(reason, self.session))
                await self._drain_dc()
            sender = self.opened.sender_task if self.opened else None
            for task in list(self._tasks):
                if task is not sender:
                    task.cancel()
            self.track.stop()
            if self.pc is not None:
                with contextlib.suppress(Exception):
                    await self.pc.close()
            if self.opened is not None:
                await close_opened(self.opened)
        finally:
            self.registry.remove(self.id)
            self._done.set()
            logger.info(
                "call_closed id=%s reason=%s duration_s=%d inbound_frames=%d",
                self.id, reason, int(time.monotonic() - self._started_at), self.inbound_frames,
            )

    async def _drain_dc(self) -> None:
        """Let a last message leave before the connection goes away."""
        dc = self.dc
        for _ in range(50):
            if getattr(dc, "bufferedAmount", 0) == 0:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
