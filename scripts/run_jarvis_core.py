"""Unified launcher for ESP32 Voice Bridge + live Jarvis Brain AgentLoop + diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from contextlib import suppress
from pathlib import Path

from loguru import logger

from nanobot.agent.context import ContextBuilder
from nanobot.agent.loop import AgentLoop
from nanobot.agent.model_runtime import ModelRuntimeResolver
from nanobot.agent.tool_assembly import register_default_tools
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.bus.queue import MessageBus
from nanobot.config.loader import load_config
from nanobot.execution.verifier import PostConditionVerifier
from nanobot.jarvis.desktop_profile import write_default_desktop_profile
from nanobot.jarvis.dual_llm_config import (
    build_jarvis_config_dict,
    context_budget_report,
    write_jarvis_config,
)
from nanobot.jarvis.esp32_bridge import ESP32BridgeConfig, ESP32VoiceBridge, default_local_stt
from nanobot.jarvis.fast_router import list_supported_fast_apps
from nanobot.jarvis.jane_hud import make_jane_hud_server
from nanobot.jarvis.local_voice import run_local_voice_client
from nanobot.jarvis.meeting_worker import MeetingWorkerQueue
from nanobot.providers.factory import load_provider_snapshot
from nanobot.security.permission_gate import PermissionGate
from nanobot.session.manager import SessionManager


async def _transcribe_with_local_fallback(wav_path: Path, *, config_path: Path | None = None) -> str:
    local_text = await default_local_stt(wav_path)
    if local_text:
        return local_text
    try:
        from nanobot.audio.transcription import (
            resolve_transcription_config,
            transcribe_audio_file,
        )

        cfg = load_config(config_path)
        eff = resolve_transcription_config(cfg)
        if eff.configured:
            return await transcribe_audio_file(wav_path, eff)
    except Exception as exc:
        logger.debug("Cloud STT fallback skipped: {}", exc)
    return ""


async def _serve_bridge(
    host: str,
    port: int,
    workspace: Path,
    *,
    config_path: Path | None = None,
    serve_brain: bool = False,
) -> None:
    bus = MessageBus()
    workspace.mkdir(parents=True, exist_ok=True)
    gate = PermissionGate(workspace / "jarvis_state.db")

    bridge = ESP32VoiceBridge(
        bus,
        permission_gate=gate,
        transcribe_fn=lambda wav: _transcribe_with_local_fallback(wav, config_path=config_path),
        config=ESP32BridgeConfig(host=host, port=port),
    )
    await bridge.start()

    loop: AgentLoop | None = None
    loop_task: asyncio.Task[None] | None = None
    outbound_task: asyncio.Task[None] | None = None

    if serve_brain:
        cfg = load_config(config_path)
        snap = load_provider_snapshot(config_path)
        defaults = cfg.agents.defaults.model_copy(update={"workspace": str(workspace)})
        resolver = ModelRuntimeResolver.from_provider(
            snap.provider,
            model=snap.model,
            context_window_tokens=snap.context_window_tokens,
        )
        loop = AgentLoop(
            bus=bus,
            runtime_resolver=resolver,
            settings=defaults,
            context_builder=ContextBuilder(workspace, timezone=defaults.timezone),
            session_manager=SessionManager(workspace),
            tool_registry=ToolRegistry(),
            restrict_to_workspace=cfg.tools.restrict_to_workspace,
        )
        register_default_tools(loop, tools_config=cfg.tools, network_config=cfg.network)

        def _extract_tts_payload(raw_text: str) -> tuple[str, str | None]:
            clean = raw_text.strip()
            ticket_id: str | None = None
            if clean.startswith("{"):
                try:
                    data = json.loads(clean)
                    if isinstance(data, dict):
                        ticket_id = str(data.get("ticket_id")) if data.get("ticket_id") else None
                        if ticket_id:
                            return f"Confirmation required. Approve ticket {ticket_id} to continue.", ticket_id
                        if data.get("ok") is True and data.get("action"):
                            return f"Completed {data['action']}.", None
                        if data.get("error_message"):
                            return str(data["error_message"]), None
                except Exception:
                    pass
            m_tid = re.search(r"\bticket\s+([A-Fa-f0-9]{6})\b", clean)
            if m_tid:
                return clean, m_tid.group(1).upper()
            return clean, None

        async def _forward_outbound() -> None:
            while True:
                out = await bus.consume_outbound()
                if getattr(out, "event", None) is not None:
                    continue
                if not str(out.content or "").strip():
                    continue
                if out.channel == "websocket" and str(out.chat_id).startswith("esp32:"):
                    dev_id = str(out.chat_id).split("esp32:", 1)[1]
                    spoken, ticket_id = _extract_tts_payload(out.content)
                    await bridge.send_reply(dev_id, spoken, ticket_id=ticket_id)

        loop_task = asyncio.create_task(loop.run())
        outbound_task = asyncio.create_task(_forward_outbound())
        print(f"JarvisCore Brain + ESP32 Bridge live on ws://{host}:{port} (model={snap.model})")
    else:
        print(f"JarvisCore ESP32 Bridge live on ws://{host}:{port} (bridge-only mode, Ctrl+C to stop)")

    try:
        if serve_brain and loop_task is not None:
            await loop_task
        else:
            while True:
                msg = await bus.consume_inbound()
                fast = msg.metadata.get("fast_path")
                print(f"[INBOUND] {msg.sender_id}: {msg.content!r} fast_path={fast}")
    finally:
        if loop is not None:
            loop.stop()
        for task in (loop_task, outbound_task):
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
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
        "last_receipt": verifier.get_last_receipt(),
        "meeting_jobs": queue.stats(),
        "fast_path_apps": list_supported_fast_apps(),
    }
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JarvisCore utilities & ESP32 Voice Brain Bridge")
    parser.add_argument("--init-config", help="Write starter config JSON to target path and exit")
    parser.add_argument("--init-local-config", help="Write local Ollama primary config JSON to target path and exit")
    parser.add_argument("--local-model", default="qwen2.5:3b", help="Model name used with --init-local-config")
    parser.add_argument("--init-profile", help="Write configurable Windows/macOS desktop_profile.json and exit")
    parser.add_argument("--stats", action="store_true", help="Print SQLite receipt, gate, and worker stats and exit")
    parser.add_argument("--pending", action="store_true", help="Print active pending Tier-2 tickets and exit")
    parser.add_argument("--show-audit", action="store_true", help="Print recent PermissionGate audit decisions and exit")
    parser.add_argument("--config", help="Path to nanobot/jarvis JSON config file")
    parser.add_argument("--serve-brain", action="store_true", help="Run full AgentLoop Brain + ESP32 bridge daemon")
    parser.add_argument("--local-voice", action="store_true", help="Use local computer microphone & speaker instead of ESP32")
    parser.add_argument("--jane-ui", action="store_true", help="Serve visible 'Hey Jane' Wake-Word Voice HUD web UI")
    parser.add_argument("--ui-port", type=int, default=8767, help="Port for --jane-ui HUD server")
    parser.add_argument("--hands-free", action="store_true", help="Continuous VAD listening when --local-voice is enabled")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8766", help="WebSocket URL for --local-voice client")
    parser.add_argument("--mic-device", default=":0", help="avfoundation/dshow mic device id for --local-voice")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--workspace", default="./workspace")
    args = parser.parse_args()

    if args.init_config:
        path = write_jarvis_config(args.init_config, workspace=args.workspace)
        budget = context_budget_report(build_jarvis_config_dict(workspace=args.workspace))
        print(f"Generated validated config at {path} (budget={json.dumps(budget)})")
        return
    if args.init_local_config:
        path = write_jarvis_config(
            args.init_local_config,
            workspace=args.workspace,
            local_primary=True,
            local_fallback_model=args.local_model,
        )
        budget = context_budget_report(
            build_jarvis_config_dict(
                workspace=args.workspace,
                local_primary=True,
                local_fallback_model=args.local_model,
            )
        )
        print(f"Generated local live Ollama config at {path} (budget={json.dumps(budget)})")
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

    cfg_path = Path(args.config) if args.config else None
    try:
        if args.jane_ui:
            srv = make_jane_hud_server(host="127.0.0.1", port=args.ui_port, ws_url=args.ws_url)
            print(f"Jane Voice HUD live on http://127.0.0.1:{args.ui_port} (ws={args.ws_url})", flush=True)
            srv.serve_forever()
            return
        if args.local_voice and not args.serve_brain:
            asyncio.run(
                run_local_voice_client(
                    ws_url=args.ws_url,
                    mic_device=args.mic_device,
                    hands_free=bool(args.hands_free),
                )
            )
        else:
            asyncio.run(
                _serve_bridge(
                    args.host,
                    args.port,
                    ws,
                    config_path=cfg_path,
                    serve_brain=bool(args.serve_brain),
                )
            )
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
