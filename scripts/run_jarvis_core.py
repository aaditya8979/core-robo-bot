"""Unified launcher for ESP32 Voice Bridge + live Jarvis Brain AgentLoop + diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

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
from nanobot.jarvis.local_voice import check_macos_tcc_readiness, run_local_voice_client
from nanobot.jarvis.meeting_worker import MeetingWorkerQueue
from nanobot.jarvis.openclaw_backend import (
    OpenClawGatewayClient,
    load_openclaw_gateway_settings,
    run_openclaw_voice_loop,
)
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


def _resolve_backend(backend: str | None) -> str:
    choice = (backend or "auto").strip().lower()
    if choice in {"openclaw", "nanobot"}:
        return choice
    return "openclaw" if load_openclaw_gateway_settings().configured else "nanobot"


async def _serve_bridge(
    host: str,
    port: int,
    workspace: Path,
    *,
    config_path: Path | None = None,
    serve_brain: bool = False,
    backend: str = "auto",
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
    oc_client: OpenClawGatewayClient | None = None
    loop_task: asyncio.Task[None] | None = None
    outbound_task: asyncio.Task[None] | None = None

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

    if serve_brain:
        selected_backend = _resolve_backend(backend)
        if selected_backend == "openclaw":
            oc_client = OpenClawGatewayClient()
            loop_task = asyncio.create_task(run_openclaw_voice_loop(bus, client=oc_client))
            outbound_task = asyncio.create_task(_forward_outbound())
            print(
                f"JarvisCore OpenClaw Voice Bridge live on ws://{host}:{port} "
                f"(gateway={oc_client.settings.gateway_url}, model={oc_client.settings.primary_model})"
            )
        else:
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
        if oc_client is not None:
            await oc_client.aclose()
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


def _http_health_ok(url: str, *, headers: dict[str, str] | None = None) -> bool:
    import urllib.request

    try:
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _config_primary_provider(cfg_path: Path | None) -> tuple[str, str]:
    if cfg_path is None or not cfg_path.is_file():
        return "vllm", ""
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        defaults = (raw.get("agents") or {}).get("defaults") or {}
        return str(defaults.get("provider") or "auto").lower(), str(defaults.get("model") or "")
    except Exception:
        return "vllm", ""


def _run_terminal_activator(
    *,
    ws: Path,
    cfg_path: Path | None,
    port: int,
    ui_port: int,
    mic_device: str,
    hands_free: bool,
    backend: str = "auto",
) -> None:
    """Activate configured brain + JarvisCore (8766) + Jane HUD (8767) and attach Terminal Voice HUD."""
    tcc = check_macos_tcc_readiness()
    selected_backend = _resolve_backend(backend)
    oc_cfg = load_openclaw_gateway_settings()
    if selected_backend == "openclaw":
        needs_local_8088 = False
        gw_headers = {"Authorization": f"Bearer {oc_cfg.token}"} if oc_cfg.token else None
        gw_ok = _http_health_ok(f"{oc_cfg.gateway_url}/v1/models", headers=gw_headers)
        print(
            f"[terminal] Host={tcc.get('host_app')} | Backend=openclaw ({'live' if gw_ok else 'unreachable'}) "
            f"| Model={oc_cfg.primary_model} | Peekaboo={bool(shutil.which('peekaboo'))} | TCC={json.dumps(tcc)}",
            flush=True,
        )
    else:
        primary_provider, primary_model = _config_primary_provider(cfg_path)
        needs_local_8088 = primary_provider in ("vllm", "dual_brain")
        print(
            f"[terminal] Host={tcc.get('host_app')} | Backend=nanobot | Provider={primary_provider}:{primary_model or '-'} | TCC={json.dumps(tcc)}",
            flush=True,
        )
    log_dir = ws / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    spawned: list[subprocess.Popen[bytes]] = []
    log_handles: list[Any] = []
    hud_srv: Any = None
    try:
        if needs_local_8088 and not _http_health_ok("http://127.0.0.1:8088/health"):
            print("[terminal] Starting DualBrain 7B MLX server on 127.0.0.1:8088...", flush=True)
            db_log = (log_dir / "dual_brain.log").open("ab")
            log_handles.append(db_log)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve().parent / "build_dual_brain.py"),
                    "--action",
                    "serve",
                    "--model-path",
                    str(ws / "models" / "qwen2.5-7b-4bit"),
                    "--out-dir",
                    str(ws / "dual_brain"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8088",
                ],
                stdout=db_log,
                stderr=subprocess.STDOUT,
            )
            spawned.append(proc)
            deadline = time.time() + 45.0
            while time.time() < deadline and not _http_health_ok("http://127.0.0.1:8088/health"):
                if proc.poll() is not None:
                    raise RuntimeError(f"DualBrain server exited early (code={proc.returncode}); check {log_dir / 'dual_brain.log'}")
                time.sleep(0.5)
        elif needs_local_8088:
            print("[terminal] DualBrain 7B (127.0.0.1:8088) already active — reusing.", flush=True)

        if not _http_health_ok(f"http://127.0.0.1:{port}/health"):
            print(f"[terminal] Starting JarvisCore Brain + Whisper STT on 127.0.0.1:{port}...", flush=True)
            jc_log = (log_dir / "jarvis_core.log").open("ab")
            log_handles.append(jc_log)
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--serve-brain",
                "--backend",
                selected_backend,
                "--port",
                str(port),
                "--workspace",
                str(ws),
            ]
            if cfg_path is not None:
                cmd.extend(["--config", str(cfg_path)])
            proc = subprocess.Popen(cmd, stdout=jc_log, stderr=subprocess.STDOUT)
            spawned.append(proc)
            deadline = time.time() + 20.0
            while time.time() < deadline and not _http_health_ok(f"http://127.0.0.1:{port}/health"):
                if proc.poll() is not None:
                    raise RuntimeError(f"JarvisCore bridge exited early (code={proc.returncode}); check {log_dir / 'jarvis_core.log'}")
                time.sleep(0.3)
        else:
            print(f"[terminal] JarvisCore Bridge (127.0.0.1:{port}) already active — reusing.", flush=True)

        if not _http_health_ok(f"http://127.0.0.1:{ui_port}/health"):
            hud_srv = make_jane_hud_server(host="127.0.0.1", port=ui_port, ws_url=f"ws://127.0.0.1:{port}")
            threading.Thread(target=hud_srv.serve_forever, daemon=True).start()
            print(f"[terminal] Jane Web HUD also live at http://127.0.0.1:{ui_port}", flush=True)

        asyncio.run(
            run_local_voice_client(
                ws_url=f"ws://127.0.0.1:{port}",
                mic_device=mic_device,
                hands_free=hands_free,
                wake_word="jane",
            )
        )
    finally:
        if hud_srv is not None:
            hud_srv.shutdown()
            hud_srv.server_close()
        for p in spawned:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    p.kill()
        for fh in log_handles:
            fh.close()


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
    parser.add_argument("--terminal", action="store_true", help="One-command terminal activator: ensures 8088/8766/8767 are live and opens Terminal Jane HUD")
    parser.add_argument("--doctor", action="store_true", help="Print macOS TCC permissions and local audio/model readiness diagnostics")
    parser.add_argument("--serve-brain", action="store_true", help="Run full Brain + ESP32 voice bridge daemon")
    parser.add_argument(
        "--backend",
        choices=["auto", "openclaw", "nanobot"],
        default="auto",
        help="Brain backend engine (auto uses OpenClaw Gateway when configured)",
    )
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
    if args.doctor:
        report = {
            **check_macos_tcc_readiness(),
            "openclaw": load_openclaw_gateway_settings().safe_summary(),
            "peekaboo": shutil.which("peekaboo"),
        }
        print(json.dumps(report, indent=2))
        return
    if args.stats:
        _print_workspace_stats(ws)
        return
    if args.pending:
        print(json.dumps(PermissionGate(ws / "jarvis_state.db").list_pending(), indent=2))
        return
    if args.show_audit:
        print(json.dumps(PermissionGate(ws / "jarvis_state.db").list_audit(limit=25), indent=2))
        return

    cfg_path = Path(args.config) if args.config else Path("config.jarvis.local.json")
    try:
        if args.terminal:
            _run_terminal_activator(
                ws=ws,
                cfg_path=cfg_path if cfg_path.is_file() else None,
                port=args.port,
                ui_port=args.ui_port,
                mic_device=args.mic_device,
                hands_free=bool(args.hands_free),
                backend=args.backend,
            )
            return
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
                    backend=args.backend,
                )
            )
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
