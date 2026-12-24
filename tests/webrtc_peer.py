"""Test helper: an aiortc client playing the phone's part of a call."""

from __future__ import annotations

import asyncio
import fractions
import json
import time
from typing import Any

import av
import httpx
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError

from fake_backends import FakeLLM, FakeSTT, FakeTTS, make_backends
from realtimevoice.app import create_app
from realtimevoice.config import SettingsStore, WebRtcConfig
from set_helpers import settings_with_default_set

TOKEN = "rtc-token"


class ToneTrack(MediaStreamTrack):
    """48 kHz mono microphone: silence, with 440 Hz bursts on demand. The first
    burst starts when the first frame is requested (media flowing)."""

    kind = "audio"

    def __init__(self, tone_ms: int = 600, amplitude: float = 8000.0):
        super().__init__()
        self.rate = 48000
        self._pts = 0
        self._t0: float | None = None
        self.tone_left = int(self.rate * tone_ms / 1000)
        self.amplitude = amplitude

    def burst(self, ms: int) -> None:
        self.tone_left = int(self.rate * ms / 1000)

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        samples = self.rate // 50
        if self._t0 is None:
            self._t0 = time.monotonic()
        wait = self._t0 + self._pts / self.rate - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        n_tone = min(samples, self.tone_left)
        self.tone_left -= n_tone
        pcm = np.zeros(samples, dtype=np.int16)
        if n_tone:
            t = (np.arange(n_tone) + self._pts) / self.rate
            pcm[:n_tone] = (np.sin(2 * np.pi * 440 * t) * self.amplitude).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.rate
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, self.rate)
        self._pts += samples
        return frame


class Peer:
    def __init__(self, *, dcid: int | None = None, tone_ms: int = 600, with_channel: bool = True):
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # [] : no public STUN
        self.tone = ToneTrack(tone_ms)
        self.pc.addTrack(self.tone)
        self.channel = None
        if with_channel:
            self.channel = (
                self.pc.createDataChannel("oai-events", negotiated=True, id=dcid)
                if dcid is not None
                else self.pc.createDataChannel("oai-events")
            )
            self.channel.on("message", self._on_message)
        self.events: list[dict[str, Any]] = []
        self.frames = 0
        self.loud_frames = 0
        self.max_rms = 0.0
        self.remote_rms: list[float] = []
        self.pc.on("track", lambda track: asyncio.ensure_future(self._drain(track)))

    def _on_message(self, message: Any) -> None:
        self.events.append(json.loads(message))

    async def _drain(self, track) -> None:
        try:
            while True:
                frame = await track.recv()
                pcm = frame.to_ndarray().astype(np.float64)
                rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
                self.frames += 1
                self.max_rms = max(self.max_rms, rms)
                self.remote_rms.append(rms)
                if rms > 300:
                    self.loud_frames += 1
        except Exception:  # noqa: BLE001 - track ended
            pass

    async def offer(self) -> str:
        await self.pc.setLocalDescription(await self.pc.createOffer())
        return self.pc.localDescription.sdp

    async def accept(self, answer: str) -> None:
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=answer, type="answer"))

    def send(self, event: dict[str, Any]) -> None:
        self.channel.send(json.dumps(event))

    def of_type(self, etype: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") == etype]

    def types(self) -> list[str]:
        return [e.get("type") for e in self.events]

    async def wait_for(self, etype: str, timeout: float = 8.0, *, count: int = 1) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            found = self.of_type(etype)
            if len(found) >= count:
                return found[count - 1]
            await asyncio.sleep(0.01)
        raise AssertionError(f"timed out waiting for {etype}; got {self.types()}")

    async def close(self) -> None:
        await self.pc.close()


def make_app(
    tmp_path,
    *,
    stt=None,
    llm=None,
    tts=None,
    webrtc: WebRtcConfig | None = None,
    token: str = TOKEN,
):
    backends = {"stt": stt or FakeSTT(), "llm": llm or FakeLLM(), "tts": tts or FakeTTS()}
    app = create_app(
        settings_store=SettingsStore(data_dir=str(tmp_path), settings=settings_with_default_set()),
        backend_factory=lambda settings, client=None: make_backends(**backends),
        auth_token=token,
        webrtc=webrtc,
    )
    return app, backends


def api_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rtv.test")


def auth(token: str = TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def post_call(
    client: httpx.AsyncClient,
    sdp: str,
    session: dict[str, Any] | None = None,
    *,
    query: str = "",
    token: str = TOKEN,
) -> httpx.Response:
    files = {"sdp": (None, sdp)}
    if session is not None:
        files["session"] = (None, json.dumps(session))
    return await client.post(f"/v1/realtime/calls{query}", files=files, headers=auth(token))


async def wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")
