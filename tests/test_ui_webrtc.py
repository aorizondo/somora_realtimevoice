"""Node-based test of the Test page's WebRTC transport.

Runs tests/ui_webrtc_start.mjs with Node against the real shipped UI modules
(audio.js, api.js) with fetch, RTCPeerConnection and the microphone stubbed:
offer/answer through POST /v1/realtime/calls, the data channel ``oai-events``,
playback states from ``output_audio_buffer.*``, hangup on Stop and the error
paths.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tests" / "ui_webrtc_start.mjs"
UI = ROOT / "src" / "realtimevoice" / "web" / "ui"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_webrtc_transport_of_the_test_page():
    assert (UI / "audio.js").exists() and (UI / "api.js").exists()
    result = subprocess.run(
        ["node", str(SCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, f"webrtc UI test failed:\n{result.stdout}\n{result.stderr}"
    assert "WEBRTC-START TESTS PASSED" in result.stdout
