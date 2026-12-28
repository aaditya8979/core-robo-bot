from __future__ import annotations

from nanobot.jarvis.esp32_bridge import pcm16_duration_ms


def test_pcm16_duration_calculation() -> None:
    # 16kHz * 1 channel * 2 bytes/sample = 32,000 bytes/sec -> 16,000 bytes == 500ms
    assert pcm16_duration_ms(b"\x00" * 16000) == 500.0
    assert pcm16_duration_ms(b"") == 0.0
