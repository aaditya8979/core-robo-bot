from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

from nanobot.bus.queue import MessageBus
from nanobot.jarvis.esp32_bridge import (
    ESP32VoiceBridge,
    pcm16_duration_ms,
    trim_leading_silence,
)
from nanobot.security.permission_gate import PermissionGate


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


def test_esp32_status_list_tickets_and_cancel_frames(tmp_path: Path) -> None:
    async def _run() -> None:
        bus = MessageBus()
        gate = PermissionGate(tmp_path / "gate.db")
        stt_called = False

        async def _stt(_wav: Path) -> str:
            nonlocal stt_called
            stt_called = True
            return "should not run"

        bridge = ESP32VoiceBridge(bus, permission_gate=gate, transcribe_fn=_stt)
        gate.evaluate(
            tool_name="desktop_control",
            args={"action": "type_text", "target": "secret", "press_enter": True},
        )

        await bridge.handle_text_frame("esp-1", json.dumps({"type": "listen", "state": "start"}))
        bridge._buffers["esp-1"].extend(b"\x01\x00" * 400)
        assert bridge.pending_buffer_bytes() == 800

        cancel_ack = await bridge.handle_text_frame("esp-1", json.dumps({"type": "listen", "state": "cancel"}))
        assert cancel_ack == {"type": "listen_ack", "state": "cancelled"}
        assert bridge.pending_buffer_bytes() == 0
        assert stt_called is False

        status = await bridge.handle_text_frame("esp-1", json.dumps({"type": "status"}))
        assert status["type"] == "status"
        assert status["pending_tickets"] == 1

        tickets = await bridge.handle_text_frame("esp-1", json.dumps({"type": "list_tickets"}))
        assert tickets["type"] == "tickets" and tickets["count"] == 1
        assert bridge.connected_device_ids() == []
        health = bridge.bridge_health()
        assert health["listening"] is False
        assert health["sample_rate"] == 16000

    asyncio.run(_run())



