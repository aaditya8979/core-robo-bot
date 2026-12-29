"""Dual Cloud vLLM + Local Ollama fallback configuration builder for core/."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def validate_endpoint_url(url: str) -> bool:
    """Return True when an inference endpoint uses HTTP/HTTPS with a hostname."""
    parsed = urlparse((url or "").strip())
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def build_jarvis_config_dict(
    *,
    workspace: str = "./workspace",
    cloud_vllm_api_base: str = "https://your-cloud-vllm-endpoint/v1",
    cloud_vllm_api_key: str = "CHANGE_ME_OWN_CLOUD_KEY",
    cloud_model: str = "Qwen/Qwen2.5-7B-Instruct",
    local_ollama_api_base: str = "http://127.0.0.1:11434/v1",
    local_fallback_model: str = "qwen3:4b",
    local_primary: bool = False,
    email_imap_host: str = "imap.gmail.com",
    email_smtp_host: str = "smtp.gmail.com",
    email_address: str = "",
) -> dict[str, Any]:
    """Generate a nanobot Config dictionary tuned for 3B-7B Cloud primary + Ollama local backup."""
    if not validate_endpoint_url(cloud_vllm_api_base):
        raise ValueError(f"Invalid cloud_vllm_api_base URL: {cloud_vllm_api_base!r}")
    if not validate_endpoint_url(local_ollama_api_base):
        raise ValueError(f"Invalid local_ollama_api_base URL: {local_ollama_api_base!r}")
    primary_provider = "ollama" if local_primary else "vllm"
    primary_model = local_fallback_model if local_primary else cloud_model
    primary_ctx = 8192 if local_primary else 32768
    primary_max = 1024 if local_primary else 2048
    fallbacks = (
        []
        if local_primary
        else [
            {
                "provider": "ollama",
                "model": local_fallback_model,
                "context_window_tokens": 8192,
                "max_tokens": 1024,
                "temperature": 0.1,
            }
        ]
    )
    return {
        "agents": {
            "defaults": {
                "workspace": workspace,
                "bot_name": "JarvisCore",
                "provider": primary_provider,
                "model": primary_model,
                "context_window_tokens": primary_ctx,
                "max_tokens": primary_max,
                "temperature": 0.1,
                "max_tool_iterations": 12,
                "max_tool_result_chars": 4000,
                "fast_path_desktop": True,
                "top_k_tool_filtering": True,
                "top_k_max_tools": 8,
                "compact_system_prompt": True,
                "cognitive_supervisor": True,
                "idleCompactAfterMinutes": 0,
                "fallback_models": fallbacks,
            }
        },
        "providers": {
            "vllm": {
                "api_base": cloud_vllm_api_base,
                "api_key": cloud_vllm_api_key,
                "extraBody": {"parallel_tool_calls": False},
            },
            "ollama": {
                "api_base": local_ollama_api_base,
                "api_key": "ollama",
                "extraBody": {"parallel_tool_calls": False},
            },
        },
        "channels": {
            "websocket": {
                "enabled": True,
            },
            "email": {
                "enabled": bool(email_address),
                "consentGranted": bool(email_address),
                "imapHost": email_imap_host,
                "imapPort": 993,
                "imapUsername": email_address,
                "smtpHost": email_smtp_host,
                "smtpPort": 587,
                "smtpUsername": email_address,
                "fromAddress": email_address,
                "autoReplyEnabled": False,
            },
        },
        "tools": {
            "restrict_to_workspace": False,
            "enforce_external_message_gate": True,
            "exec": {
                "enable": True,
                "max_runtime": 300,
            },
        },
    }


def context_budget_report(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Summarize context and token allocation across primary and fallback LLMs."""
    defaults = config_dict.get("agents", {}).get("defaults", {})
    fallbacks = defaults.get("fallback_models") or []
    return {
        "primary_provider": defaults.get("provider"),
        "primary_model": defaults.get("model"),
        "primary_context_tokens": defaults.get("context_window_tokens"),
        "primary_max_tokens": defaults.get("max_tokens"),
        "max_tool_result_chars": defaults.get("max_tool_result_chars"),
        "fallback_count": len(fallbacks),
        "fallback_models": [fb.get("model") for fb in fallbacks if isinstance(fb, dict)],
    }


def load_validated_jarvis_config(**kwargs: Any):
    """Validate built configuration against nanobot's strict Pydantic schema."""
    from nanobot.config.schema import Config

    raw = build_jarvis_config_dict(**kwargs)
    return Config.model_validate(raw)


def write_jarvis_config(output_path: str | Path, **kwargs: Any) -> Path:
    import json

    cfg_dict = build_jarvis_config_dict(**kwargs)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    return path
