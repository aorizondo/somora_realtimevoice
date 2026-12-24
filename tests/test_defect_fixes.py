"""Defect fixes that came with the WebRTC work: D1 bounded upload read, D3
output_audio_buffer.clear, D4 ingest loop survives a bad chunk, D5 dropped
events are logged, D6 dead branch."""

import asyncio
import inspect
import json
import logging

from fastapi.testclient import TestClient

import realtimevoice.routes_profiles as routes_profiles
from realtimevoice.session import EventChannel, RealtimeSession
from fake_backends import silence_pcm, tone_pcm
from test_profiles_api import AUTH, env, sine_pcm, wav_bytes  # noqa: F401 (fixture)


def test_d1_oversized_upload_is_refused_with_413(env, monkeypatch):
    tc, _capture, _tmp = env
    monkeypatch.setattr(routes_profiles, "MAX_SAMPLE_BYTES", 100_000)
    assert tc.post("/api/voices", headers=AUTH, json={"id": "anna", "display_name": "Anna"}).status_code == 201
    big = wav_bytes(sine_pcm(ms=5000), rate=24000)  # ~240 kB
    assert len(big) > 100_000
    response = tc.post(
        "/api/voices/anna/samples", headers=AUTH,
        files={"file": ("big.wav", big, "audio/wav")}, data={"source": "upload"},
    )
    assert response.status_code == 413
    assert response.json()["code"] == "too_large"


def test_d1_upload_within_the_limit_still_works(env):
    tc, _capture, _tmp = env
    assert tc.post("/api/voices", headers=AUTH, json={"id": "anna", "display_name": "Anna"}).status_code == 201
    ok = tc.post(
        "/api/voices/anna/samples", headers=AUTH,
        files={"file": ("ok.wav", wav_bytes(sine_pcm(ms=1500), rate=24000), "audio/wav")}, data={"source": "upload"},
    )
    assert ok.status_code == 200


async def test_d3_output_clear_cancels_the_active_response(make_session):
    from fake_backends import FakeTTS, make_backends

    session, driver = make_session(backends=make_backends(tts=FakeTTS(chunks=20, inter_chunk_delay=0.01)))
    session.handle_event({"type": "response.create"})
    await driver.wait_for("response.output_audio.delta")
    session.handle_event({"type": "output_audio_buffer.clear"})
    done = await driver.wait_for("response.done")
    assert done["response"]["status"] == "cancelled"
    cleared = await driver.wait_for("output_audio_buffer.cleared")
    assert cleared["response_id"] == done["response"]["id"]


async def test_d4_a_failing_chunk_does_not_deafen_the_session(make_session, caplog):
    session, driver = make_session()
    original = session._detector.process
    state = {"calls": 0}

    def flaky(pcm):
        state["calls"] += 1
        if state["calls"] == 1:
            raise RuntimeError("boom")
        return original(pcm)

    session._detector.process = flaky
    with caplog.at_level(logging.ERROR, logger="realtimevoice.lifecycle"):
        session.push_pcm(silence_pcm(100))
        await asyncio.sleep(0.05)
        assert any('"action":"ingest_failed"' in r.getMessage() for r in caplog.records)
        await driver.append_speech_turn()
    await driver.wait_for("input_audio_buffer.speech_started")
    await driver.wait_for("input_audio_buffer.speech_stopped")


async def test_d5_dropped_control_events_are_logged(caplog):
    channel = EventChannel(capacity=2, owner="sess_x")
    with caplog.at_level(logging.WARNING, logger="realtimevoice.lifecycle"):
        for i in range(3):
            channel.emit({"type": "session.updated", "n": i})
    assert channel.dropped_events == 1
    logged = [json.loads(r.getMessage()) for r in caplog.records if "out_event_dropped" in r.getMessage()]
    assert logged == [{"action": "out_event_dropped", "count": 1, "session_id": "sess_x", "type": "session.updated"}]


def test_d6_interrupt_has_no_dead_branch():
    source = inspect.getsource(RealtimeSession.interrupt)
    assert "spoken nothing audible" not in source
