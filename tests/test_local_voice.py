from __future__ import annotations

import array
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from nanobot.jarvis.esp32_bridge import default_local_stt, pcm16_to_wav_bytes
from nanobot.jarvis.local_voice import mic_capture_command, pcm16_rms, play_pcm16_speaker


def test_pcm16_rms_and_mic_command() -> None:
    silent = b"\x00" * 3200
    assert pcm16_rms(silent) == 0.0

    loud_samples = array.array("h", [1200, -1200] * 400)
    assert pcm16_rms(loud_samples.tobytes()) == pytest.approx(1200.0, rel=1e-3)

    with patch("nanobot.jarvis.local_voice.platform.system", return_value="Darwin"):
        cmd = mic_capture_command(":0")
        assert "-f" in cmd and "avfoundation" in cmd and "s16le" in cmd


@pytest.mark.asyncio
async def test_default_local_stt_auto_discovers_workspace_whisper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JARVIS_STT_CMD", raising=False)
    monkeypatch.delenv("JARVIS_WHISPER_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    model_file = tmp_path / "workspace" / "models" / "ggml-base.bin"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(b"ggml")
    wav_file = tmp_path / "sample.wav"
    wav_file.write_bytes(pcm16_to_wav_bytes(b"\x01\x00" * 800))

    class _Proc:
        returncode = 0
        stdout = "youtube kholo\n"

    with (
        patch("nanobot.jarvis.esp32_bridge.shutil.which", return_value="/opt/homebrew/bin/whisper-cli"),
        patch("nanobot.jarvis.esp32_bridge.subprocess.run", return_value=_Proc()) as mock_run,
    ):
        text = await default_local_stt(wav_file)

    assert text == "youtube kholo"
    called_cmd = mock_run.call_args.args[0]
    assert str(model_file) in called_cmd


@pytest.mark.asyncio
async def test_play_pcm16_speaker_invokes_afplay_on_macos() -> None:
    assert await play_pcm16_speaker(b"") is False

    class _Proc:
        returncode = 0

    with (
        patch("nanobot.jarvis.local_voice.platform.system", return_value="Darwin"),
        patch("nanobot.jarvis.local_voice.subprocess.run", return_value=_Proc()) as mock_run,
    ):
        ok = await play_pcm16_speaker(b"\x10\x00" * 400)

    assert ok is True
    assert Path(mock_run.call_args.args[0][0]).name == "afplay"
    assert json.dumps({"ok": ok})
