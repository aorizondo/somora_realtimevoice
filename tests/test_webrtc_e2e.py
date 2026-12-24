"""A real call over aiortc: the fake phone talks to the app in the same process."""

import pytest

from fake_backends import FakeSTT, FakeTTS
from webrtc_peer import Peer, api_client, auth, make_app, post_call, wait_until


async def _call(client, peer: Peer, session=None, query=""):
    response = await post_call(client, await peer.offer(), session, query=query)
    assert response.status_code == 201, response.text
    await peer.accept(response.text)
    return response


async def test_call_end_to_end(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer()
    async with api_client(app) as client:
        response = await _call(client, peer, {"instructions": "Antworte kurz.", "type": "realtime", "model": ""})
        assert response.headers["content-type"].startswith("application/sdp")
        location = response.headers["location"]
        assert location.startswith("/v1/realtime/calls/rtc_")
        try:
            created = await peer.wait_for("session.created")
            assert created["session"]["instructions"] == "Antworte kurz."
            await peer.wait_for("output_audio_buffer.stopped", timeout=12)
            types = peer.types()
            for expected in (
                "session.created",
                "input_audio_buffer.speech_started",
                "input_audio_buffer.speech_stopped",
                "conversation.item.input_audio_transcription.completed",
                "output_audio_buffer.started",
                "response.done",
                "output_audio_buffer.stopped",
            ):
                assert expected in types, types
            order = [types.index(t) for t in (
                "session.created", "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
                "conversation.item.input_audio_transcription.completed", "output_audio_buffer.started",
            )]
            assert order == sorted(order)
            assert types.index("response.done") < types.index("output_audio_buffer.stopped")
            assert peer.of_type("response.done")[-1]["response"]["status"] == "completed"
            # the speech travels as RTP, never as events
            assert "response.output_audio.delta" not in types
            assert peer.loud_frames > 5 and peer.max_rms > 300
            assert len(app.state.webrtc_calls) == 1
        finally:
            hangup = await client.post(f"{location}/hangup", headers=auth())
            assert hangup.status_code == 200 and hangup.json() == {}
            assert len(app.state.webrtc_calls) == 0
            await wait_until(lambda: not app.state.sessions)
            await peer.close()
        again = await client.post(f"{location}/hangup", headers=auth())
        assert again.status_code == 404
        assert again.json()["error"]["code"] == "call_not_found"


async def test_negotiated_data_channel_dcid(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(dcid=7)
    async with api_client(app) as client:
        await _call(client, peer, {}, query="?dcid=7")
        try:
            await peer.wait_for("session.created")
            peer.send({"type": "session.update", "session": {"instructions": "Hi"}})
            updated = await peer.wait_for("session.updated")
            assert updated["session"]["instructions"] == "Hi"
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_barge_in_during_playout_truncates_at_played_audio(tmp_path):
    # ~4 s of speech per sentence, so the caller is still listening when they cut in
    tts = FakeTTS(chunks=40)
    app, _ = make_app(tmp_path, tts=tts)
    peer = Peer()
    async with api_client(app) as client:
        await _call(client, peer, {})
        try:
            await peer.wait_for("output_audio_buffer.started", timeout=10)
            await wait_until(lambda: peer.loud_frames > 10)
            peer.tone.burst(900)
            cleared = await peer.wait_for("output_audio_buffer.cleared", timeout=6)
            assert cleared["response_id"]
            truncated = await peer.wait_for("conversation.item.truncated", timeout=6)
            # far less than one 4 s sentence was played when the caller cut in
            assert 0 < truncated["audio_end_ms"] < 4000
            await peer.wait_for("response.done")
            assert peer.of_type("response.done")[-1]["response"]["status"] == "cancelled"
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_peer_leaving_closes_the_call(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer()
    async with api_client(app) as client:
        await _call(client, peer, {})
        await peer.wait_for("session.created")
        await peer.close()
        await wait_until(lambda: len(app.state.webrtc_calls) == 0, timeout=10)
        await wait_until(lambda: not app.state.sessions)
