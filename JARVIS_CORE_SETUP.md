# JarvisCore (`core/`) — Production Integration Guide

Modular personal automation runtime integrating hardware voice ingress, deterministic non-LLM permissions, OS/protocol verification, Category 3 meeting worker scheduling, and dual Cloud `vLLM` + Local `Ollama` routing.

## 1. Integrated Architecture Inside `core/`

| Component | Path | Purpose |
| :--- | :--- | :--- |
| **Core Kernel, Mail, WhatsApp, Telegram, Memory, Cron** | `nanobot/` | Async agent loop, `EmailChannel`, `WhatsAppChannel`, `TelegramChannel`, SQLite memory & session state |
| **Permission Gate (Non-LLM)** | [`permission_gate.py`](./nanobot/security/permission_gate.py) | Deterministic `Tier 0-3` policy broker + SQLite 90s challenge tickets + `<UNTRUSTED_DATA>` tagger |
| **Post-Condition Verifier** | [`verifier.py`](./nanobot/execution/verifier.py) | Independent OS PID/window probes (`pgrep`/`osascript`/`tasklist`), exit receipts, and failure-trace logger |
| **Category 1 Fast-Path + Top-K Selector** | [`fast_router.py`](./nanobot/jarvis/fast_router.py) | Zero-LLM `<10ms` Hinglish/English app-launch matcher (`youtube kholo`, `open camera`, `mute`) + minimal prompt tool selector |
| **ESP32-S3 Voice Satellite Bridge** | [`esp32_bridge.py`](./nanobot/jarvis/esp32_bridge.py) | Unified WebSocket server (`ws://0.0.0.0:8766`) handling JSON voice control frames (`hello`, `listen`, `tts`), 16 kHz PCM binary stream, and hardware `confirm_ticket` button |
| **ESP32 Firmware Sketch** | [`esp32_s3_voice_node.ino`](./firmware/esp32_s3_voice_node/esp32_s3_voice_node.ino) | Flashable Arduino sketch for ESP32/ESP32-S3 + `INMP441` I2S mic + hardware Confirm GPIO |
| **OS Desktop Control Tool** | [`desktop_control.py`](./nanobot/agent/tools/desktop_control.py) | Auto-discovered `Tool` enforcing `PermissionGate` + `PostConditionVerifier` receipts |
| **Tier-2 Approval Tool** | [`permission_confirm.py`](./nanobot/agent/tools/permission_confirm.py) | Resolves pending tickets strictly from verified direct user turns (never system/background turns) |
| **Category 3 Meeting Worker Tool** | [`meeting_worker.py`](./nanobot/agent/tools/meeting_worker.py) | Asynchronous Google Meet / Zoom / Teams scheduler (`JARVIS_MEETING_BOT_CMD` hook) |
| **Cloud + Local Failover Config** | [`config.jarvis.example.json`](./config.jarvis.example.json) | Cloud `vLLM` primary (`Qwen/Qwen2.5-7B-Instruct`, 32K context) + Local `Ollama` fallback (`qwen3:4b`) |
| **Phase 2 Failure Exporter** | [`export_failure_traces.py`](./scripts/export_failure_traces.py) | Exports failed `jarvis_state.db` runs into JSONL trajectories for cloud fine-tuning |

## 2. Quick Verification & Run Commands

```bash
cd /Users/aadityaagarwal/Downloads/genesis/core

# Run Jarvis Core + upstream security/tool suites
.venv/bin/pytest tests/test_jarvis_core_integration.py tests/tools/test_tool_loader.py tests/security/ tests/bus/

# Generate a starter config file
.venv/bin/python scripts/run_jarvis_core.py --init-config ./config.jarvis.local.json

# Start the ESP32 Voice WebSocket Bridge (ws://0.0.0.0:8766)
.venv/bin/python scripts/run_jarvis_core.py --port 8766 --workspace ./workspace

# Start gateway / WebUI with your config
.venv/bin/nanobot gateway --config ./config.jarvis.local.json
```
