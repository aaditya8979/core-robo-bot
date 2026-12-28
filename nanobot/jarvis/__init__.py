"""Unified Jarvis automation extensions (ESP32 Voice Bridge, Fast-Path Router, Meeting Worker, Dual-LLM Config)."""

from nanobot.jarvis.desktop_profile import (
    DEFAULT_APP_URLS,
    DEFAULT_DARWIN_APPS,
    DEFAULT_LINUX_APPS,
    DEFAULT_PROCESS_ALIASES,
    DEFAULT_WINDOWS_APPS,
    DesktopProfile,
    write_default_desktop_profile,
)
from nanobot.jarvis.dual_llm_config import (
    build_jarvis_config_dict,
    context_budget_report,
    load_validated_jarvis_config,
)
from nanobot.jarvis.esp32_bridge import ESP32BridgeConfig, ESP32VoiceBridge
from nanobot.jarvis.fast_router import (
    FastPathCommand,
    classify_intent_category,
    match_fast_path,
    select_top_k_tool_names,
)
from nanobot.jarvis.meeting_worker import MeetingJob, MeetingWorkerQueue

__all__ = [
    "DEFAULT_APP_URLS",
    "DEFAULT_DARWIN_APPS",
    "DEFAULT_LINUX_APPS",
    "DEFAULT_PROCESS_ALIASES",
    "DEFAULT_WINDOWS_APPS",
    "DesktopProfile",
    "ESP32BridgeConfig",
    "ESP32VoiceBridge",
    "FastPathCommand",
    "MeetingJob",
    "MeetingWorkerQueue",
    "build_jarvis_config_dict",
    "classify_intent_category",
    "context_budget_report",
    "load_validated_jarvis_config",
    "match_fast_path",
    "select_top_k_tool_names",
    "write_default_desktop_profile",
]
