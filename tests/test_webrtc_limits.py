"""Call limits and lifecycle: max calls, connect/idle/max-duration timeouts,
shutdown."""

import asyncio

from realtimevoice.config import WebRtcConfig
from webrtc_peer import Peer, api_client, make_app, post_call, wait_until


async def test_max_calls_is_enforced_even_for_concurrent_requests(tmp_path):
    app, _ = make_app(tmp_path, webrtc=WebRtcConfig(max_calls=1))
    first, second = Peer(), Peer()
    async with api_client(app) as client:
        offers = [await first.offer(), await second.offer()]
        responses = await asyncio.gather(post_call(client, offers[0]), post_call(client, offers[1]))
        statuses = sorted(r.status_code for r in responses)
        assert statuses == [201, 429]
        refused = next(r for r in responses if r.status_code == 429)
        assert refused.headers["retry-after"] == "5"
        assert refused.json()["error"]["code"] == "concurrency_limit"
        assert len(app.state.webrtc_calls) == 1 and len(app.state.sessions) == 1
        # hanging up frees the slot
        accepted = next(r for r in responses if r.status_code == 201)
        from webrtc_peer import auth

        assert (await client.post(f"{accepted.headers['location']}/hangup", headers=auth())).status_code == 200
        assert len(app.state.webrtc_calls) == 0
        third = Peer()
        again = await post_call(client, await third.offer())
        assert again.status_code == 201
        await app.state.webrtc_calls.close_all()
    for peer in (first, second, third):
        await peer.close()


async def test_a_failed_setup_gives_its_slot_back(tmp_path):
    app, _ = make_app(tmp_path, webrtc=WebRtcConfig(max_calls=1))
    async with api_client(app) as client:
        bad = await post_call(client, "v=0\r\nnot sdp\r\n")
        assert bad.status_code == 400
        assert len(app.state.webrtc_calls) == 0
        peer = Peer()
        assert (await post_call(client, await peer.offer())).status_code == 201
        await app.state.webrtc_calls.close_all()
        await peer.close()


async def test_an_offer_that_never_connects_is_closed(tmp_path):
    app, _ = make_app(tmp_path, webrtc=WebRtcConfig(connect_timeout_s=1.0))
    peer = Peer()
    async with api_client(app) as client:
        r = await post_call(client, await peer.offer())
        assert r.status_code == 201  # the answer is never applied: ICE cannot start
        assert len(app.state.webrtc_calls) == 1
        await wait_until(lambda: len(app.state.webrtc_calls) == 0, timeout=5)
        await wait_until(lambda: not app.state.sessions)
    await peer.close()


async def test_a_call_without_microphone_audio_goes_idle(tmp_path):
    app, _ = make_app(tmp_path, webrtc=WebRtcConfig(idle_timeout_s=1.0))
    peer = Peer()
    async with api_client(app) as client:
        r = await post_call(client, await peer.offer())
        await peer.accept(r.text)
        await peer.wait_for("session.created")
        call = next(iter(app.state.webrtc_calls._calls.values()))
        await wait_until(lambda: call.inbound_frames > 0)
        peer.tone.stop()  # the phone stops sending
        await wait_until(lambda: len(app.state.webrtc_calls) == 0, timeout=8)
        assert call.close_reason == "idle_timeout"
        await wait_until(lambda: not app.state.sessions)
    await peer.close()


async def test_a_call_ends_at_its_maximum_duration(tmp_path):
    app, _ = make_app(tmp_path, webrtc=WebRtcConfig(max_call_s=1.5))
    peer = Peer()
    async with api_client(app) as client:
        r = await post_call(client, await peer.offer())
        await peer.accept(r.text)
        await peer.wait_for("session.created")
        call = next(iter(app.state.webrtc_calls._calls.values()))
        await wait_until(lambda: len(app.state.webrtc_calls) == 0, timeout=10)
        assert call.close_reason == "max_duration"
    await peer.close()


async def test_shutdown_closes_every_call(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer()
    async with app.router.lifespan_context(app):
        async with api_client(app) as client:
            r = await post_call(client, await peer.offer())
            await peer.accept(r.text)
            await peer.wait_for("session.created")
            assert len(app.state.webrtc_calls) == 1
    assert len(app.state.webrtc_calls) == 0 and not app.state.sessions
    await peer.close()


async def test_a_cancelled_close_still_tears_everything_down(tmp_path, monkeypatch):
    from realtimevoice.backends.base import Backends

    closed_backends = []
    real_aclose = Backends.aclose

    async def counting_aclose(self):
        closed_backends.append(self)
        await real_aclose(self)

    monkeypatch.setattr(Backends, "aclose", counting_aclose)
    app, _ = make_app(tmp_path)
    peer = Peer()
    async with api_client(app) as client:
        r = await post_call(client, await peer.offer())
        await peer.accept(r.text)
        await peer.wait_for("session.created")
        call = next(iter(app.state.webrtc_calls._calls.values()))
        session = call.session
        real_pc_close = call.pc.close

        async def slow_close():
            await asyncio.sleep(0.3)
            await real_pc_close()

        call.pc.close = slow_close
        waiter = asyncio.ensure_future(call.close("hangup"))
        await asyncio.sleep(0.05)
        waiter.cancel()  # the hangup handler / shutdown gives up waiting
        try:
            await waiter
        except asyncio.CancelledError:
            pass
        await wait_until(lambda: len(app.state.webrtc_calls) == 0, timeout=5)
        assert session.closed and not app.state.sessions
        assert len(closed_backends) == 1
    await peer.close()
