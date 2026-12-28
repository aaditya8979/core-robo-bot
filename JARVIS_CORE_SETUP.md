# JarvisCore (`core/`) — Production Integration Guide

Modular personal automation runtime integrating hardware voice ingress, deterministic non-LLM permissions, OS/protocol verification, Category 3 meeting worker scheduling, and dual Cloud `vLLM` + Local `Ollama` routing.

## 1. Integrated Architecture Inside `core/`

| Component | Path | Purpose |
| :--- | :--- | :--- |
| **Core Kernel, Mail, WhatsApp, Telegram, Memory, Cron** | `nanobot/` | Async agent loop, `EmailChannel`, `WhatsAppChannel`, `TelegramChannel`, SQLite memory & session state |
| **Permission Gate (Non-LLM)** | [`permission_gate.py`](./nanobot/security/permission_gate.py) | Deterministic `Tier 0-3` policy broker + SQLite 90s arg-bound challenge tickets + `<UNTRUSTED_DATA>` tagger + audit query |
| **Post-Condition Verifier** | [`verifier.py`](./nanobot/execution/verifier.py) | Independent OS PID/frontmost probes (`pgrep`/`osascript`/`tasklist`), truncated JSON receipts, summary stats, and failure-trace logger |
| **Category 1 Fast-Path + Top-K Selector** | [`fast_router.py`](./nanobot/jarvis/fast_router.py) | Zero-LLM `<10ms` Hinglish/English app & URL matcher + minimal prompt tool selector + intent classifier |
| **ESP32-S3 Voice Satellite Bridge** | [`esp32_bridge.py`](./nanobot/jarvis/esp32_bridge.py) | Unified WebSocket server (`ws://0.0.0.0:8766`) handling JSON voice control frames (`hello`, `listen`, `cancel`, `status`, `list_tickets`, `tts`), 16 kHz PCM stream, and hardware `confirm_ticket` button |
| **ESP32 Firmware Sketch** | [`esp32_s3_voice_node.ino`](./firmware/esp32_s3_voice_node/esp32_s3_voice_node.ino) | Flashable Arduino sketch for ESP32/ESP32-S3 + `INMP441` I2S mic + hardware Confirm GPIO + 30s status heartbeat |
| **OS Desktop Control Tool** | [`desktop_control.py`](./nanobot/agent/tools/desktop_control.py) | Auto-discovered `Tool` supporting verified launch/focus/read probes (`check_app_running`, `get_frontmost_app`) |
| **On-Demand Email Check Tool** | [`email_check.py`](./nanobot/agent/tools/email_check.py) | Read-only IMAP inbox search (`unread`, `important`, `search`) returning `<UNTRUSTED_DATA>` isolated blocks |
| **Tier-2 Approval Tool** | [`permission_confirm.py`](./nanobot/agent/tools/permission_confirm.py) | Inspects, lists, and resolves pending tickets strictly from verified direct user turns (never system/background turns) |
| **Category 3 Meeting Worker Tool** | [`meeting_worker.py`](./nanobot/agent/tools/meeting_worker.py) | Asynchronous Google Meet / Zoom / Teams scheduler (`schedule`, `status`, `list`, `stats`, `cancel`) |
| **Windows / macOS Desktop Profile** | [`desktop_profile.py`](./nanobot/jarvis/desktop_profile.py) | Workspace JSON ([`desktop_profile.example.json`](./desktop_profile.example.json)) configuring browser/app targets, process aliases, and custom fast-path rules across Windows & macOS |
| **Cloud + Local Failover Config** | [`config.jarvis.example.json`](./config.jarvis.example.json) | Cloud `vLLM` primary (`Qwen/Qwen2.5-7B-Instruct`, 32K context) + Local `Ollama` fallback (`qwen3:4b`) |
| **Phase 2 Failure Exporter** | [`export_failure_traces.py`](./scripts/export_failure_traces.py) | Exports failed `jarvis_state.db` runs into JSONL trajectories for cloud fine-tuning |

## 2. Quick Verification & Run Commands

```bash
cd /Users/aadityaagarwal/Downloads/genesis/core

# Run Jarvis Core + upstream security/tool suites
.venv/bin/pytest tests/test_jarvis_core_integration.py tests/tools/test_tool_loader.py tests/security/ tests/bus/

# Generate starter config and cross-platform Windows/macOS desktop profile
.venv/bin/python scripts/run_jarvis_core.py --init-config ./config.jarvis.local.json
.venv/bin/python scripts/run_jarvis_core.py --init-profile ./workspace/desktop_profile.json

# Start the ESP32 Voice WebSocket Bridge (bridge-only diagnostics)
.venv/bin/python scripts/run_jarvis_core.py --port 8766 --workspace ./workspace

# Start full live ESP32 + Brain AgentLoop + TTS voice daemon
.venv/bin/python scripts/run_jarvis_core.py --serve-brain --config ./config.jarvis.local.json --port 8766 --workspace ./workspace

# Build Phase 2 SFT/DPO/Eval dataset, preview cloud QLoRA plan, and run 200-case eval
.venv/bin/python scripts/generate_brain_dataset.py --out-dir ./workspace/datasets --db ./workspace/jarvis_state.db
.venv/bin/python scripts/train_jarvis_brain.py --data-dir ./workspace/datasets --dry-run
.venv/bin/python scripts/eval_jarvis_brain.py --eval-file ./workspace/datasets/eval_prompts.jsonl --smoke

# Inspect SQLite receipt stats, pending Tier-2 tickets, or gate audit log
.venv/bin/python scripts/run_jarvis_core.py --workspace ./workspace --stats
.venv/bin/python scripts/run_jarvis_core.py --workspace ./workspace --pending
.venv/bin/python scripts/run_jarvis_core.py --workspace ./workspace --show-audit

# Export deduplicated failed execution traces as DPO pairs or QLoRA conversations
.venv/bin/python scripts/export_failure_traces.py --db ./workspace/jarvis_state.db --out ./workspace/dpo_traces.jsonl --format dpo_pairs

# Run live AgentLoop + ESP32 WebSocket + macOS probe smoke harness
.venv/bin/python scripts/verify_jarvis_brain.py

# Start gateway / WebUI with your config
.venv/bin/nanobot gateway --config ./config.jarvis.local.json
```

## 3. ESP32 Voice WebSocket Protocol Frames

| Frame `type` | Direction | Behavior |
| :--- | :--- | :--- |
| `hello` | Device -> Server | Registers device ID and locks 16 kHz / mono PCM audio stream parameters |
| `listen` (`start` / `stop` / `cancel`) | Device -> Server | Starts audio capture, flushes PCM buffer to STT + fast-path, or discards buffered audio on `cancel` |
| `confirm_ticket` | Device -> Server | Resolves a pending `PermissionGate` Tier-2 challenge ticket from hardware button press |
| `status` / `list_tickets` | Device -> Server | Returns connected device count, buffer size, and currently pending Tier-2 confirmation tickets |
| `tts` + binary PCM | Server -> Device | Streams spoken response metadata and 16 kHz mono audio back to ESP32 DAC |

## 4. Intent Routing Categories (Hinglish & English)

| Category | Example Utterance | Route |
| :--- | :--- | :--- |
| **Cat 1 (`cat1_fast`)** | `"Jarvis please youtube kholo"`, `"awaaz tej karo"`, `"open https://github.com"` | Zero-LLM regex fast-path (`<10ms`) -> `desktop_control` |
| **Cat 2 (`cat2_multi_step`)** | `"Open Finder, check notes, and draft email reply"` | `AgentLoop` multi-step tool planner + Tier-2 `PermissionGate` |
| **Cat 3 (`cat3_autonomous_worker`)** | `"Attend my 4pm meet.google.com call and send summary"` | Asynchronous `meeting_worker` queue gated by confirmation ticket |
