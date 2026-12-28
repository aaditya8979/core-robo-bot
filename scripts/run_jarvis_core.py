"""Unified launcher for ESP32 Voice Bridge + Jarvis Core configuration & bus diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from nanobot.bus.queue import MessageBus
from nanobot.execution.verifier import PostConditionVerifier
from nanobot.jarvis.desktop_profile import write_default_desktop_profile
from nanobot.jarvis.dual_llm_config import write_jarvis_config
from nanobot.jarvis.esp32_bridge import ESP32BridgeConfig, ESP32VoiceBridge
from nanobot.jarvis.meeting_worker import MeetingWorkerQueue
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


def _print_workspace_stats(workspace: Path) -> None:
    db_path = workspace / "jarvis_state.db"
    gate = PermissionGate(db_path)
    verifier = PostConditionVerifier(db_path)
    queue = MeetingWorkerQueue(db_path)
    report = {
        "pending_tickets": len(gate.list_pending()),
        "recent_receipts": len(verifier.list_recent(limit=100)),
        "failed_receipts": len(verifier.list_failures(limit=100)),
        "meeting_jobs": queue.stats(),
    }
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JarvisCore utilities & ESP32 Voice Bridge")
    parser.add_argument("--init-config", help="Write starter config JSON to target path and exit")
    parser.add_argument("--init-profile", help="Write configurable Windows/macOS desktop_profile.json and exit")
    parser.add_argument("--stats", action="store_true", help="Print SQLite receipt, gate, and worker stats and exit")
    parser.add_argument("--pending", action="store_true", help="Print active pending Tier-2 tickets and exit")
    parser.add_argument("--show-audit", action="store_true", help="Print recent PermissionGate audit decisions and exit")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--workspace", default="./workspace")
    args = parser.parse_args()

    if args.init_config:
        path = write_jarvis_config(args.init_config, workspace=args.workspace)
        print(f"Generated validated config at {path}")
        return
    if args.init_profile:
        path = write_default_desktop_profile(args.init_profile)
        print(f"Generated configurable desktop profile at {path}")
        return

    ws = Path(args.workspace)
    if args.stats:
        _print_workspace_stats(ws)
        return
    if args.pending:
        print(json.dumps(PermissionGate(ws / "jarvis_state.db").list_pending(), indent=2))
        return
    if args.show_audit:
        print(json.dumps(PermissionGate(ws / "jarvis_state.db").list_audit(limit=25), indent=2))
        return

    try:
        asyncio.run(_serve_bridge(args.host, args.port, Path(args.workspace)))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
