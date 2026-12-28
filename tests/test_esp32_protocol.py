from __future__ import annotations

import struct

from nanobot.jarvis.esp32_bridge import pcm16_duration_ms, trim_leading_silence


def test_pcm16_duration_calculation() -> None:
    # 16kHz * 1 channel * 2 bytes/sample = 32,000 bytes/sec -> 16,000 bytes == 500ms
    assert pcm16_duration_ms(b"\x00" * 16000) == 500.0
    assert pcm16_duration_ms(b"") == 0.0


def test_trim_leading_silence_drops_quiet_prefix() -> None:
    quiet = struct.pack("<320h", *([10] * 320))
    speech = struct.pack("<160h", *([1500] * 160))
    trimmed = trim_leading_silence(quiet + speech, threshold=300, frame_samples=160)
    assert len(trimmed) == len(speech)
    assert trim_leading_silence(quiet, threshold=300, frame_samples=160) == b""

