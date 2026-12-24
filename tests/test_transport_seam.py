"""The transport seam: session hooks (push_pcm, audio sink, initial session,
speak, playout events) and open_session()."""

import asyncio

import pytest

from fake_backends import FakeLLM, FakeTTS, make_backends, silence_pcm, tone_pcm
from realtimevoice.config import Settings
from realtimevoice.session import RealtimeSession, SessionConfigError
from realtimevoice.transport import TransportRefusal, close_opened, open_session
from webrtc_peer import make_app


class FakeSink:
    """An AudioSink that records writes; `played_ms` is what it claims was
    played when flushed."""

    def __init__(self, played_ms: float = 0.0):
        self.on_playout = None
        self.writes: list[tuple[str, str, int]] = []
        self.ended: list[str] = []
        self.flushes = 0
        self.played_ms = played_ms
        self.queued = False
        self._written: dict[str, list] = {}

    @property
    def playing(self) -> bool:
        return self.queued

    @property
    def written_ms(self) -> float:
        return sum(n for _r, _i, n in self.writes) / 48.0

    def write(self, response_id, item_id, pcm24k):
        self.writes.append((response_id, item_id, len(pcm24k)))
        self._written.setdefault(response_id, [item_id, 0.0])[1] += len(pcm24k) / 48.0
        self.queued = True

    def end(self, response_id):
        self.ended.append(response_id)

    def flush(self):
        self.flushes += 1
        out = [
            (rid, item, min(self.played_ms, ms), max(0.0, ms - self.played_ms))
            for rid, (item, ms) in self._written.items()
            if ms > self.played_ms
        ]
        self._written.clear()
        self.queued = False
        return out


async def test_push_pcm_is_the_append_path(make_session):
    session, driver = make_session()
    for t in range(0, 900, 100):
        session.push_pcm(tone_pcm(100) if t < 300 else silence_pcm(100))
        await asyncio.sleep(0.001)
    await driver.wait_for("input_audio_buffer.speech_started")
    await driver.wait_for("input_audio_buffer.speech_stopped")
    assert (await driver.wait_for("conversation.item.input_audio_transcription.completed"))["transcript"]


async def test_sink_replaces_audio_deltas_and_forces_pacing(make_session):
    sink = FakeSink()
    session, driver = make_session(audio_sink=sink)
    await asyncio.sleep(0.01)
    assert driver.events[0]["session"]["x_realtimevoice"]["output_pacing"] == "realtime"
    session.handle_event({"type": "response.create"})
    await driver.wait_for("response.done")
    assert driver.count("response.output_audio.delta") == 0
    assert sink.writes and sink.ended == [driver.of_type("response.created")[0]["response"]["id"]]
    assert driver.count("response.output_audio_transcript.delta") > 0


async def test_playout_events_come_from_the_sink(make_session):
    sink = FakeSink()
    session, driver = make_session(audio_sink=sink)
    sink.on_playout("started", "resp_x", "item_x", 0.0)
    sink.on_playout("stopped", "resp_x", "item_x", 100.0)
    await asyncio.sleep(0.01)
    assert driver.of_type("output_audio_buffer.started")[0]["response_id"] == "resp_x"
    assert driver.of_type("output_audio_buffer.stopped")[0]["response_id"] == "resp_x"


async def test_interrupt_truncates_at_audio_the_sink_played(make_session):
    sink = FakeSink(played_ms=200)
    session, driver = make_session(audio_sink=sink, backends=make_backends(tts=FakeTTS(chunks=10)))
    session.handle_event({"type": "response.create"})
    for _ in range(300):
        if sink.written_ms >= 600:
            break
        await asyncio.sleep(0.01)
    assert sink.written_ms >= 600
    session.handle_event({"type": "response.cancel"})
    truncated = await driver.wait_for("conversation.item.truncated")
    assert truncated["audio_end_ms"] == 200
    cleared = await driver.wait_for("output_audio_buffer.cleared")
    assert cleared["response_id"]


async def test_tail_of_a_finished_response_is_truncated_on_speech(make_session):
    sink = FakeSink(played_ms=100)
    session, driver = make_session(audio_sink=sink)
    session.handle_event({"type": "response.create"})
    await driver.wait_for("response.done")
    assert driver.count("conversation.item.truncated") == 0
    assert sink.playing
    await driver.append_speech_turn()
    truncated = await driver.wait_for("conversation.item.truncated")
    assert truncated["audio_end_ms"] == 100
    assert (await driver.wait_for("output_audio_buffer.cleared"))["response_id"]


async def test_output_clear_stops_the_response_and_reports_it(make_session):
    sink = FakeSink(played_ms=50)
    session, driver = make_session(audio_sink=sink, backends=make_backends(tts=FakeTTS(chunks=10)))
    session.handle_event({"type": "response.create"})
    for _ in range(300):
        if sink.written_ms >= 600:
            break
        await asyncio.sleep(0.01)
    session.handle_event({"type": "output_audio_buffer.clear"})
    await asyncio.sleep(0.02)
    cleared = driver.of_type("output_audio_buffer.cleared")
    assert len(cleared) == 1 and cleared[0]["response_id"]
    assert (await driver.wait_for("response.done"))["response"]["status"] == "cancelled"


async def test_output_clear_without_anything_playing_is_still_acknowledged(make_session):
    session, driver = make_session()
    session.handle_event({"type": "output_audio_buffer.clear"})
    await asyncio.sleep(0.02)
    assert driver.count("output_audio_buffer.cleared") == 1


async def test_initial_session_applies_before_session_created(make_session):
    session, driver = make_session(
        initial_session={"instructions": "Kurz.", "audio": {"output": {"voice": "anna"}}, "tools": [
            {"type": "function", "name": "lookup", "parameters": {"type": "object"}}]},
    )
    await asyncio.sleep(0.01)
    created = driver.events[0]
    assert created["type"] == "session.created"
    assert created["session"]["instructions"] == "Kurz."
    assert created["session"]["voice"] == "anna"
    assert created["session"]["tools"][0]["name"] == "lookup"
    assert driver.count("session.updated") == 0


async def test_initial_session_errors_raise_config_error():
    with pytest.raises(SessionConfigError) as caught:
        RealtimeSession(
            backends=make_backends(), settings=Settings(),
            initial_session={"modalities": ["text"], "tools": "nope"},
        )
    assert len(caught.value.errors) == 2 and "modalities" in caught.value.errors[0]


async def test_initial_voice_of_a_frozen_session_is_dropped_not_an_error(make_session):
    session, driver = make_session(voice_frozen=True, initial_session={"audio": {"output": {"voice": "other"}}, "instructions": "x"})
    await asyncio.sleep(0.01)
    assert driver.events[0]["session"]["instructions"] == "x"
    assert driver.events[0]["session"]["voice"] != "other"
    assert driver.count("error") == 0


async def test_speak_says_the_text_without_asking_the_llm(make_session):
    llm = FakeLLM()
    tts = FakeTTS()
    session, driver = make_session(backends=make_backends(llm=llm, tts=tts))
    session.speak("Ein kurzer Hinweis.")
    done = await driver.wait_for("response.done")
    assert done["response"]["status"] == "completed"
    assert llm.calls == []
    assert tts.calls[0]["text"] == "Ein kurzer Hinweis."
    assert (await driver.wait_for("response.output_audio_transcript.done"))["transcript"] == "Ein kurzer Hinweis."
    assert driver.count("response.output_audio.delta") > 0


async def test_speak_during_a_response_is_refused(make_session):
    gate = asyncio.Event()
    session, driver = make_session(backends=make_backends(llm=FakeLLM(gate=gate)))
    session.handle_event({"type": "response.create"})
    session.speak("Hallo?")
    err = await driver.wait_for("error")
    assert err["error"]["code"] == "already_active_response"
    gate.set()


async def test_open_session_refusals_and_teardown(tmp_path):
    app, _ = make_app(tmp_path)
    opened = await open_session(app, "")
    try:
        assert opened.session.id in app.state.sessions
    finally:
        await close_opened(opened)
    assert opened.session.closed and not app.state.sessions
    with pytest.raises(TransportRefusal) as refused:
        await open_session(app, "profile:nope")
    assert refused.value.status == 404
    with pytest.raises(TransportRefusal) as bad:
        await open_session(app, "", initial_session={"modalities": ["text"]})
    assert bad.value.status == 400 and bad.value.code == "invalid_session"
    assert not app.state.sessions


async def test_system_items_fold_into_the_leading_system_block_on_the_ws_path(tmp_path):
    from fastapi.testclient import TestClient

    from realtimevoice.session import SPEECH_OUTPUT_DIRECTIVE

    llm = FakeLLM()
    app, _ = make_app(tmp_path, llm=llm)

    def run():
        with TestClient(app) as tc:
            with tc.websocket_connect("/v1/realtime", subprotocols=["rtv.bearer", "rtv.bearer.rtc-token"]) as ws:
                ws.receive_json()
                ws.send_json({"type": "session.update", "session": {"instructions": "Basis."}})
                ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "Zusatz eins."}]}})
                ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hallo"}]}})
                ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "Zusatz zwei."}]}})
                ws.send_json({"type": "response.create"})
                while ws.receive_json()["type"] != "response.done":
                    pass

    await asyncio.get_running_loop().run_in_executor(None, run)
    assert llm.calls[0]["messages"] == [
        {"role": "system", "content": "Basis.\n\nZusatz eins.\n\nZusatz zwei."},
        {"role": "system", "content": SPEECH_OUTPUT_DIRECTIVE},
        {"role": "user", "content": "Hallo"},
    ]


async def test_a_failing_backend_after_audio_still_ends_the_playout(make_session):
    from realtimevoice.backends.base import Backends
    from realtimevoice.errors import BackendError
    from realtimevoice.webrtc import PacedPcmTrack

    class FailingTTS(FakeTTS):
        async def stream_speech(self, text, *, voice=None, language=None):
            async for pcm in FakeTTS(chunks=2).stream_speech(text):
                yield pcm
            raise BackendError("boom", code="tts_http_error")

    track = PacedPcmTrack()
    session, driver = make_session(audio_sink=track, backends=make_backends(tts=FailingTTS()))
    session.handle_event({"type": "response.create"})
    done = await driver.wait_for("response.done")
    assert done["response"]["status"] == "incomplete"
    assert track.playing
    for _ in range(40):
        await track.recv()
        if driver.count("output_audio_buffer.stopped"):
            break
    await asyncio.sleep(0.01)
    assert driver.count("output_audio_buffer.started") == 1
    assert driver.count("output_audio_buffer.stopped") == 1
    assert track._ledger == {} and not track.playing
