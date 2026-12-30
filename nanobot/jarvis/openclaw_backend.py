"""OpenClaw Gateway HTTP backend adapter for Jane Voice HUD, Terminal, and ESP32 bridges."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from nanobot.bus.events import OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.jarvis.accessibility_helper import build_structured_voice_packet
from nanobot.jarvis.fast_voice_actions import (
    VoiceSessionMemory,
    _extract_urls,
    try_fast_voice_action,
)

DEFAULT_OPENCLAW_CONFIG_PATH = Path.home() / ".openclaw" / "openclaw.json"

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\n?|```")
_MARKDOWN_DECORATION_RE = re.compile(r"[`*_~]+")
_MULTISPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass(slots=True)
class OpenClawGatewaySettings:
    """Resolved non-secret and runtime connection metadata for the local OpenClaw Gateway."""

    config_path: Path
    gateway_url: str = "http://127.0.0.1:18789"
    token: str = field(default="", repr=False)
    model: str = "openclaw/default"
    primary_model: str = "google/gemini-3.5-flash-lite"
    configured: bool = False
    chat_completions_enabled: bool = False

    def safe_summary(self) -> dict[str, Any]:
        """Return diagnostic metadata without exposing Bearer tokens or API secrets."""
        return {
            "config_path": str(self.config_path),
            "gateway_url": self.gateway_url,
            "model": self.model,
            "primary_model": self.primary_model,
            "configured": self.configured,
            "token_present": bool(self.token),
            "chat_completions_enabled": self.chat_completions_enabled,
        }


def load_openclaw_gateway_settings(config_path: Path | None = None) -> OpenClawGatewaySettings:
    """Load OpenClaw Gateway URL, Bearer token, and configured Gemini model from disk/env."""
    env_cfg = os.environ.get("OPENCLAW_CONFIG_PATH", "").strip()
    resolved_path = config_path or (Path(env_cfg).expanduser() if env_cfg else DEFAULT_OPENCLAW_CONFIG_PATH)

    raw: dict[str, Any] = {}
    if resolved_path.exists():
        try:
            loaded = json.loads(resolved_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except Exception as exc:
            logger.warning("Failed to parse OpenClaw config {}: {}", resolved_path, exc)

    gw = raw.get("gateway") if isinstance(raw.get("gateway"), dict) else {}
    auth = gw.get("auth") if isinstance(gw.get("auth"), dict) else {}
    http_cfg = gw.get("http") if isinstance(gw.get("http"), dict) else {}
    endpoints = http_cfg.get("endpoints") if isinstance(http_cfg.get("endpoints"), dict) else {}
    chat_ep = endpoints.get("chatCompletions") if isinstance(endpoints.get("chatCompletions"), dict) else {}

    port_val = gw.get("port") or os.environ.get("OPENCLAW_GATEWAY_PORT") or 18789
    try:
        port = int(port_val)
    except (TypeError, ValueError):
        port = 18789

    gateway_url = os.environ.get("OPENCLAW_GATEWAY_URL", "").strip().rstrip("/") or f"http://127.0.0.1:{port}"
    token = os.environ.get("OPENCLAW_GATEWAY_TOKEN", "").strip() or str(auth.get("token") or "").strip()

    agents = raw.get("agents") if isinstance(raw.get("agents"), dict) else {}
    defaults = agents.get("defaults") if isinstance(agents.get("defaults"), dict) else {}
    model_cfg = defaults.get("model")
    if isinstance(model_cfg, dict):
        primary_model = str(model_cfg.get("primary") or "google/gemini-3.5-flash-lite")
    elif isinstance(model_cfg, str) and model_cfg.strip():
        primary_model = model_cfg.strip()
    else:
        primary_model = "google/gemini-3.5-flash-lite"

    chat_enabled = bool(chat_ep.get("enabled", False))
    configured = bool(token and (resolved_path.exists() or os.environ.get("OPENCLAW_GATEWAY_URL")))

    return OpenClawGatewaySettings(
        config_path=resolved_path,
        gateway_url=gateway_url,
        token=token,
        model=os.environ.get("OPENCLAW_AGENT_MODEL", "openclaw/default").strip() or "openclaw/default",
        primary_model=primary_model,
        configured=configured,
        chat_completions_enabled=chat_enabled,
    )


def format_reply_for_voice(text: str, *, max_chars: int = 1200) -> str:
    """Normalize assistant markdown into concise, TTS-friendly plain text."""
    clean = (text or "").strip()
    if not clean:
        return ""
    clean = _CODE_FENCE_RE.sub(" ", clean)
    clean = _MARKDOWN_LINK_RE.sub(r"\1", clean)
    clean = _MARKDOWN_DECORATION_RE.sub("", clean)
    lines = [re.sub(r"^\s*[-*•#>]+\s*", "", line).strip() for line in clean.splitlines()]
    joined = ". ".join(part.rstrip(".") for part in lines if part)
    if joined and not clean.endswith((".", "!", "?")) and len(lines) > 1:
        joined += "."
    elif lines and clean.endswith((".", "!", "?")) and len(lines) > 1:
        joined += clean[-1]
    single = _MULTISPACE_RE.sub(" ", joined if len(lines) > 1 else (lines[0] if lines else clean)).strip()
    if len(single) > max_chars:
        cutoff = single[:max_chars].rsplit(" ", 1)[0].strip()
        return f"{cutoff or single[:max_chars].strip()}..."
    return single


class OpenClawGatewayClient:
    """Async HTTP client talking to OpenClaw Gateway's OpenAI-compatible agent endpoint."""

    def __init__(
        self,
        settings: OpenClawGatewaySettings | None = None,
        *,
        timeout_seconds: float = 110.0,
        transport: httpx.AsyncBaseTransport | None = None,
        inject_screen_context: bool = True,
        enable_fast_actions: bool = True,
    ) -> None:
        self.settings = settings or load_openclaw_gateway_settings()
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.inject_screen_context = inject_screen_context
        self.enable_fast_actions = enable_fast_actions
        self._session_epoch = hex(int(time.time()))[2:]
        self._memories: dict[str, VoiceSessionMemory] = {}
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=10.0),
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "x-openclaw-message-channel": "webchat",
        }
        if self.settings.token:
            headers["Authorization"] = f"Bearer {self.settings.token}"
        return headers

    async def health(self) -> dict[str, Any]:
        """Check live OpenClaw Gateway reachability via /v1/models."""
        client = self._get_client()
        url = f"{self.settings.gateway_url}/v1/models"
        try:
            resp = await client.get(url, headers=self._headers(), timeout=10.0)
            ok = resp.status_code == 200
            models: list[str] = []
            if ok:
                payload = resp.json()
                data = payload.get("data") if isinstance(payload, dict) else []
                if isinstance(data, list):
                    models = [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")]
            return {
                "ok": ok,
                "status_code": resp.status_code,
                **self.settings.safe_summary(),
                "available_targets": models,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": str(exc),
                **self.settings.safe_summary(),
            }

    async def chat(
        self,
        prompt: str,
        *,
        session_user: str = "jane:default",
        inject_screen_context: bool | None = None,
    ) -> dict[str, Any]:
        """Execute deterministic actions locally (<1.5s, 0 tokens) or query OpenClaw with tiny structured context."""
        text_prompt = (prompt or "").strip()
        if not text_prompt:
            return {"ok": False, "reply": "", "spoken": "", "error": "empty prompt"}

        memory = self._memories.setdefault(session_user, VoiceSessionMemory())
        if self.enable_fast_actions:
            try:
                fast_res = await asyncio.to_thread(try_fast_voice_action, text_prompt, memory)
                if fast_res is not None:
                    return fast_res
            except Exception as exc:
                logger.warning("Fast voice action failed cleanly: {}", exc)

        should_inject = self.inject_screen_context if inject_screen_context is None else inject_screen_context
        wire_prompt = text_prompt
        if should_inject:
            try:
                wire_prompt = await asyncio.wait_for(
                    asyncio.to_thread(
                        build_structured_voice_packet,
                        text_prompt,
                        recent_turns=memory.recent_turns,
                        last_urls=memory.last_urls,
                    ),
                    timeout=3.5,
                )
            except Exception as exc:
                logger.debug("Structured screen context skipped: {}", exc)

        # Keep OpenClaw session windows small (4 turns per bucket) so TPM/latency stays low.
        bucket = memory.turn_count // 4
        scoped_user = f"{session_user}:{self._session_epoch}:b{bucket}"

        client = self._get_client()
        url = f"{self.settings.gateway_url}/v1/chat/completions"
        body = {
            "model": self.settings.model,
            "user": scoped_user,
            "messages": [{"role": "user", "content": wire_prompt}],
        }

        resp: httpx.Response | None = None
        for attempt in range(2):
            resp = await client.post(url, headers=self._headers(), json=body)
            if resp.status_code == 503 and attempt == 0:
                retry_after = min(3.0, max(0.5, float(resp.headers.get("Retry-After", "1") or 1)))
                await asyncio.sleep(retry_after)
                continue
            break

        assert resp is not None
        if resp.status_code >= 400:
            detail = ""
            try:
                err_obj = resp.json()
                err_inner = err_obj.get("error") if isinstance(err_obj, dict) else None
                if isinstance(err_inner, dict):
                    detail = str(err_inner.get("message") or "")
            except Exception:
                detail = resp.text[:200]
            if resp.status_code == 429 or "RESOURCE_EXHAUSTED" in detail or "rate" in detail.lower():
                msg = "Gemini API rate limit reached briefly; please try again in a few seconds."
            else:
                msg = detail or f"OpenClaw Gateway returned HTTP {resp.status_code}."
            return {"ok": False, "reply": msg, "spoken": msg, "error": msg, "status_code": resp.status_code}

        data = resp.json()
        choices = data.get("choices") if isinstance(data, dict) else None
        raw_reply = ""
        if isinstance(choices, list) and choices:
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(message, dict):
                raw_reply = str(message.get("content") or "").strip()

        if not raw_reply:
            err_msg = "OpenClaw did not return a valid response; check the page or try rephrasing."
            return {"ok": False, "reply": err_msg, "spoken": err_msg, "error": "empty_assistant_reply"}

        spoken = format_reply_for_voice(raw_reply) or raw_reply
        memory.record(text_prompt, spoken, urls=_extract_urls(raw_reply))
        return {
            "ok": True,
            "reply": raw_reply or spoken,
            "spoken": spoken,
            "model": data.get("model") or self.settings.primary_model,
            "usage": data.get("usage"),
        }


async def run_openclaw_voice_loop(
    bus: MessageBus,
    client: OpenClawGatewayClient | None = None,
) -> None:
    """Consume MessageBus voice utterances and route them through OpenClaw Gateway + Gemini."""
    owns_client = client is None
    gw = client or OpenClawGatewayClient()
    session_locks: dict[str, asyncio.Lock] = {}

    async def _handle_one(msg: Any) -> None:
        chat_id = str(getattr(msg, "chat_id", "") or "default")
        channel = str(getattr(msg, "channel", "") or "websocket")
        content = str(getattr(msg, "content", "") or "").strip()
        if not content:
            return
        lock = session_locks.setdefault(chat_id, asyncio.Lock())
        async with lock:
            session_user = f"jane:{chat_id}"
            try:
                res = await gw.chat(content, session_user=session_user)
                reply_text = str(res.get("spoken") or res.get("reply") or "Done.").strip()
            except httpx.ConnectError:
                reply_text = "OpenClaw Gateway is unreachable on localhost port 18789."
            except httpx.TimeoutException:
                reply_text = "OpenClaw timed out while finishing that task."
            except Exception as exc:
                logger.exception("OpenClaw voice turn failed: {}", exc)
                reply_text = f"OpenClaw hit an error: {exc}"
            await bus.publish_outbound(
                OutboundMessage(channel=channel, chat_id=chat_id, content=reply_text)
            )

    in_flight: set[asyncio.Task[None]] = set()
    try:
        while True:
            msg = await bus.consume_inbound()
            task = asyncio.create_task(_handle_one(msg))
            in_flight.add(task)
            task.add_done_callback(in_flight.discard)
    finally:
        for t in list(in_flight):
            t.cancel()
        if owns_client:
            await gw.aclose()
