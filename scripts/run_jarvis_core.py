"""Unified launcher for ESP32 Voice Bridge + Jarvis Core configuration & bus diagnostics."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from nanobot.bus.queue import MessageBus
from nanobot.jarvis.dual_llm_config import write_jarvis_config
from nanobot.jarvis.esp32_bridge import ESP32BridgeConfig, ESP32VoiceBridge
from nanobot.security.permission_gate import PermissionGate


async def _serve_bridge(host: str, port: int, workspace: Path) -> None:
    bus = MessageBus()
    gate = PermissionGate(workspace / "jarvis_state.db")

    async def _noop_transcribe(wav_path: Path) -> str:
        try:
            from nanobot.audio.transcription import (
                resolve_transcription_config,
                transcribe_audio_file,
            )
            from nanobot.config.loader import load_config

            return await transcribe_audio_file(wav_path, resolve_transcription_config(load_config()))
        except Exception:
            return ""

    bridge = ESP32VoiceBridge(
        bus,
        permission_gate=gate,
        transcribe_fn=_noop_transcribe,
        config=ESP32BridgeConfig(host=host, port=port),
    )
    await bridge.start()
    print(f"JarvisCore ESP32 Bridge live on ws://{host}:{port} (Ctrl+C to stop)")
    try:
        while True:
            msg = await bus.consume_inbound()
            fast = msg.metadata.get("fast_path")
            print(f"[INBOUND] {msg.sender_id}: {msg.content!r} fast_path={fast}")
    finally:
        await bridge.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JarvisCore utilities & ESP32 Voice Bridge")
    parser.add_argument("--init-config", help="Write starter config JSON to target path and exit")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--workspace", default="./workspace")
    args = parser.parse_args()

    if args.init_config:
        path = write_jarvis_config(args.init_config, workspace=args.workspace)
        print(f"Generated validated config at {path}")
        return

    try:
        asyncio.run(_serve_bridge(args.host, args.port, Path(args.workspace)))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
