# Core Robo Bot (`core/`)

A modular, self-hosted personal OS automation engine bridging physical **ESP32-S3 hardware voice satellites**, mobile chat channels (**Telegram, WhatsApp, Email, WebSocket**), and a **dual Cloud `vLLM` + Local `Ollama` LLM Brain** governed by non-LLM deterministic security gates and independent OS/protocol verification.

## Architecture Modules

- **Hardware Voice Ingress ([`esp32_bridge.py`](./nanobot/jarvis/esp32_bridge.py)):** Asynchronous WebSocket server (`ws://0.0.0.0:8766`) accepting 16 kHz PCM binary audio streams, structured device `hello`/`listen`/`tts` frames, and physical confirmation button events; includes Arduino firmware in [`esp32_s3_voice_node.ino`](./firmware/esp32_s3_voice_node/esp32_s3_voice_node.ino).
- **Sub-10ms Fast-Path Router ([`fast_router.py`](./nanobot/jarvis/fast_router.py)):** Zero-LLM router handling direct Category 1 launches (`open YouTube`, `youtube kholo`, `open camera`, `mute`) and Top-K schema selection to keep prompt context compact on 3B–7B models.
- **Deterministic Permission Gate ([`permission_gate.py`](./nanobot/security/permission_gate.py)):** Policy broker enforcing `Tier 0–3` rules, app/URL/shell allowlists, `<UNTRUSTED_DATA>` isolation, and 90-second SQLite challenge tickets approved strictly by phone or physical hardware triggers.
- **OS & Protocol Post-Condition Verifier ([`verifier.py`](./nanobot/execution/verifier.py)):** Verifies real execution receipts (`pgrep`/`osascript`/`tasklist`, exit codes) and logs failure traces for cloud fine-tuning ([`export_failure_traces.py`](./scripts/export_failure_traces.py)).
- **Desktop, Messaging & Async Category 3 Tools:** Auto-discovered tools ([`desktop_control.py`](./nanobot/agent/tools/desktop_control.py), [`permission_confirm.py`](./nanobot/agent/tools/permission_confirm.py), [`meeting_worker.py`](./nanobot/agent/tools/meeting_worker.py)) plus Email (`IMAP`/`SMTP`), WhatsApp, Telegram, WebSocket, and scheduled cron automation.
- **Dual LLM Deployment ([`config.jarvis.example.json`](./config.jarvis.example.json)):** Configured for self-hosted Cloud `vLLM` (`Qwen/Qwen2.5-7B-Instruct`, 32K context) with automatic fallback to Local `Ollama` (`qwen3:4b`) — see [providers guide](./docs/providers.md) and [Jarvis Core Setup](./JARVIS_CORE_SETUP.md).

## Quick Start

```bash
# Install dependencies into .venv (Python 3.11+)
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"

# Verify integration, tool loader, security, bus, and live brain smoke tests
.venv/bin/pytest -v tests/test_jarvis_core_integration.py tests/test_verifier_diagnostics.py tests/test_jarvis_router.py tests/test_esp32_protocol.py tests/test_jarvis_tools_extended.py tests/test_jarvis_scripts.py tests/test_jarvis_brain_smoke.py tests/tools/test_tool_loader.py tests/security/ tests/bus/

# Generate starter configuration, start ESP32 Voice Bridge, and run standalone smoke check
.venv/bin/python scripts/run_jarvis_core.py --init-config ./config.jarvis.local.json
.venv/bin/python scripts/run_jarvis_core.py --port 8766 --workspace ./workspace
.venv/bin/python scripts/verify_jarvis_brain.py
```

See [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for license terms.
