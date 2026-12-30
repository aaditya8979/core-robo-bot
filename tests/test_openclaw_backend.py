from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.jarvis.openclaw_backend import (
    OpenClawGatewayClient,
    format_reply_for_voice,
    load_openclaw_gateway_settings,
    run_openclaw_voice_loop,
)


def test_load_openclaw_gateway_settings_redacts_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "openclaw.json"
    secret_tok = "tok_test_should_never_leak_9988"
    cfg_path.write_text(
        json.dumps(
            {
                "gateway": {
                    "port": 18789,
                    "auth": {"mode": "token", "token": secret_tok},
                    "http": {"endpoints": {"chatCompletions": {"enabled": True}}},
                },
                "agents": {
                    "defaults": {
                        "model": {"primary": "google/gemini-3.5-flash-lite"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENCLAW_GATEWAY_TOKEN", raising=False)
    monkeypatch.delenv("OPENCLAW_GATEWAY_URL", raising=False)

    settings = load_openclaw_gateway_settings(cfg_path)
    assert settings.configured is True
    assert settings.chat_completions_enabled is True
    assert settings.gateway_url == "http://127.0.0.1:18789"
    assert settings.primary_model == "google/gemini-3.5-flash-lite"
    assert settings.token == secret_tok
    assert secret_tok not in repr(settings)
    summary = settings.safe_summary()
    assert summary["token_present"] is True
    assert secret_tok not in json.dumps(summary)


def test_format_reply_for_voice_strips_markdown() -> None:
    raw = "**Running Apps**:\n- `Safari`\n- [WhatsApp](https://whatsapp.com)\n```bash\necho hi\n```"
    spoken = format_reply_for_voice(raw)
    assert "**" not in spoken
    assert "`" not in spoken
    assert "https://whatsapp.com" not in spoken
    assert "Safari" in spoken and "WhatsApp" in spoken


@pytest.mark.asyncio
async def test_openclaw_client_chat_health_and_retry(tmp_path: Path) -> None:
    cfg_path = tmp_path / "openclaw.json"
    cfg_path.write_text(
        json.dumps(
            {
                "gateway": {
                    "auth": {"token": "gw_tok_123"},
                    "http": {"endpoints": {"chatCompletions": {"enabled": True}}},
                },
                "agents": {"defaults": {"model": {"primary": "google/gemini-3.5-flash-lite"}}},
            }
        ),
        encoding="utf-8",
    )
    settings = load_openclaw_gateway_settings(cfg_path)
    attempts = {"post": 0}
    seen_headers: dict[str, str] = {}
    seen_payload: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            assert request.headers.get("authorization") == "Bearer gw_tok_123"
            return httpx.Response(200, json={"object": "list", "data": [{"id": "openclaw/default"}]})
        if request.url.path == "/v1/chat/completions":
            attempts["post"] += 1
            if attempts["post"] == 1:
                return httpx.Response(503, headers={"Retry-After": "0"}, json={"error": {"message": "starting"}})
            seen_headers.update(dict(request.headers))
            seen_payload.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_1",
                    "model": "openclaw/default",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "**Safari** and **Finder** are open."}}],
                },
            )
        return httpx.Response(404)

    client = OpenClawGatewayClient(
        settings,
        transport=httpx.MockTransport(_handler),
        enable_fast_actions=False,
    )
    try:
        health = await client.health()
        assert health["ok"] is True
        assert health["available_targets"] == ["openclaw/default"]

        with patch(
            "nanobot.jarvis.openclaw_backend.build_structured_voice_packet",
            return_value="[SCREEN] app=Comet\n[USER] List running apps",
        ):
            reply = await client.chat("List running apps", session_user="jane:esp32:hud1")
        assert reply["ok"] is True
        assert reply["spoken"] == "Safari and Finder are open."
        assert attempts["post"] == 2
        assert seen_headers.get("authorization") == "Bearer gw_tok_123"
        assert seen_headers.get("x-openclaw-message-channel") == "webchat"
        assert str(seen_payload["user"]).startswith("jane:esp32:hud1")
        assert seen_payload["model"] == "openclaw/default"
        assert "[SCREEN]" in seen_payload["messages"][0]["content"]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_run_openclaw_voice_loop_publishes_outbound_tts(tmp_path: Path) -> None:
    cfg_path = tmp_path / "openclaw.json"
    cfg_path.write_text(
        json.dumps({"gateway": {"auth": {"token": "gw_tok_bus"}}}),
        encoding="utf-8",
    )
    settings = load_openclaw_gateway_settings(cfg_path)

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openclaw/default",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Opened YouTube in Safari."}}],
            },
        )

    client = OpenClawGatewayClient(
        settings,
        transport=httpx.MockTransport(_handler),
        inject_screen_context=False,
        enable_fast_actions=False,
    )
    bus = MessageBus()
    loop_task = asyncio.create_task(run_openclaw_voice_loop(bus, client=client))
    try:
        await bus.publish_inbound(
            InboundMessage(
                channel="websocket",
                sender_id="jane_hud",
                chat_id="esp32:jane_hud",
                content="Open YouTube",
            )
        )
        out = await asyncio.wait_for(bus.consume_outbound(), timeout=5.0)
        assert out.channel == "websocket"
        assert out.chat_id == "esp32:jane_hud"
        assert out.content == "Opened YouTube in Safari."
    finally:
        loop_task.cancel()
        with suppress(asyncio.CancelledError):
            await loop_task
        await client.aclose()
