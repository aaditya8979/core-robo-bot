"""Configurable cross-platform (Windows, macOS, Linux) desktop command & LLM profile."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_APP_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
}

DEFAULT_DARWIN_APPS: dict[str, str] = {
    "whatsapp": "WhatsApp",
    "camera": "Photo Booth",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "edge": "Microsoft Edge",
    "microsoft edge": "Microsoft Edge",
    "safari": "Safari",
    "finder": "Finder",
    "terminal": "Terminal",
    "notes": "Notes",
    "notepad": "Notes",
    "spotify": "Spotify",
    "code": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "calculator": "Calculator",
    "calendar": "Calendar",
    "messages": "Messages",
    "slack": "Slack",
    "discord": "Discord",
    "zoom": "zoom.us",
    "microsoft teams": "Microsoft Teams",
    "teams": "Microsoft Teams",
    "notion": "Notion",
    "obsidian": "Obsidian",
    "postman": "Postman",
    "iterm": "iTerm",
    "warp": "Warp",
    "vlc": "VLC",
}

DEFAULT_WINDOWS_APPS: dict[str, str] = {
    "whatsapp": "whatsapp:",
    "camera": "microsoft.windows.camera:",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "browser": "msedge.exe",
    "explorer": "explorer.exe",
    "finder": "explorer.exe",
    "files": "explorer.exe",
    "terminal": "wt.exe",
    "powershell": "powershell.exe",
    "cmd": "cmd.exe",
    "notes": "notepad.exe",
    "notepad": "notepad.exe",
    "spotify": "spotify:",
    "code": "code",
    "visual studio code": "code",
    "vscode": "code",
    "calculator": "calc.exe",
    "calendar": "outlookcal:",
    "messages": "ms-chat:",
    "slack": "slack:",
    "discord": "discord:",
    "zoom": "zoommtg:",
    "microsoft teams": "msteams:",
    "teams": "msteams:",
    "notion": "notion:",
    "obsidian": "obsidian:",
    "settings": "ms-settings:",
    "vlc": "vlc.exe",
}

DEFAULT_LINUX_APPS: dict[str, str] = {
    "chrome": "google-chrome",
    "google chrome": "google-chrome",
    "browser": "xdg-open",
    "camera": "cheese",
    "terminal": "x-terminal-emulator",
    "files": "xdg-open .",
    "finder": "xdg-open .",
    "calculator": "gnome-calculator",
    "code": "code",
    "visual studio code": "code",
    "vscode": "code",
    "spotify": "spotify",
    "slack": "slack",
    "discord": "discord",
    "vlc": "vlc",
}

DEFAULT_PROCESS_ALIASES: dict[str, tuple[str, ...]] = {
    "youtube": ("Google Chrome", "Microsoft Edge", "Safari", "Brave Browser", "Arc", "Firefox", "chrome.exe", "msedge.exe", "chrome"),
    "gmail": ("Google Chrome", "Microsoft Edge", "Safari", "Brave Browser", "Arc", "Firefox", "Mail", "chrome.exe", "msedge.exe", "chrome"),
    "whatsapp": ("WhatsApp", "WhatsApp.exe", "ApplicationFrameHost.exe", "Google Chrome", "msedge.exe"),
    "camera": ("Photo Booth", "FaceTime", "WindowsCamera.exe", "ApplicationFrameHost.exe", "cheese", "Snapshot"),
    "chrome": ("Google Chrome", "chrome.exe", "chrome", "chromium"),
    "google chrome": ("Google Chrome", "chrome.exe", "chrome", "chromium"),
    "edge": ("Microsoft Edge", "msedge.exe", "msedge"),
    "microsoft edge": ("Microsoft Edge", "msedge.exe", "msedge"),
    "safari": ("Safari",),
    "finder": ("Finder", "explorer.exe"),
    "explorer": ("explorer.exe", "Finder"),
    "files": ("explorer.exe", "Finder"),
    "terminal": ("Terminal", "iTerm2", "WindowsTerminal.exe", "wt.exe", "powershell.exe", "cmd.exe", "gnome-terminal", "konsole"),
    "powershell": ("powershell.exe", "pwsh.exe", "WindowsTerminal.exe"),
    "notes": ("Notes", "Notepad.exe", "notepad.exe"),
    "notepad": ("Notepad.exe", "notepad.exe", "Notes"),
    "spotify": ("Spotify", "Spotify.exe", "spotify"),
    "code": ("Code", "Code.exe", "Electron", "Visual Studio Code"),
    "visual studio code": ("Code", "Code.exe", "Electron", "Visual Studio Code"),
    "vscode": ("Code", "Code.exe", "Electron", "Visual Studio Code"),
    "calculator": ("Calculator", "CalculatorApp.exe", "calc.exe", "ApplicationFrameHost.exe", "gnome-calculator"),
    "calendar": ("Calendar", "HxCalendarAppImm.exe", "outlook.exe", "ApplicationFrameHost.exe"),
    "messages": ("Messages",),
    "slack": ("Slack", "slack.exe"),
    "discord": ("Discord", "Discord.exe"),
    "zoom": ("zoom.us", "Zoom", "Zoom.exe"),
    "microsoft teams": ("Microsoft Teams", "Teams", "ms-teams.exe", "Teams.exe"),
    "teams": ("Microsoft Teams", "Teams", "ms-teams.exe", "Teams.exe"),
    "notion": ("Notion", "Notion.exe"),
    "obsidian": ("Obsidian", "Obsidian.exe"),
    "postman": ("Postman", "Postman.exe"),
    "iterm": ("iTerm2",),
    "warp": ("Warp",),
    "vlc": ("VLC", "vlc.exe", "vlc"),
    "settings": ("SystemSettings.exe", "ApplicationFrameHost.exe", "System Settings"),
}


def _merge_lower_dict(base: dict[str, str], extra: Any) -> dict[str, str]:
    merged = dict(base)
    if isinstance(extra, dict):
        for k, v in extra.items():
            ks = str(k or "").strip().lower()
            vs = str(v or "").strip()
            if ks and vs:
                merged[ks] = vs
    return merged


@dataclass
class DesktopProfile:
    """Workspace-configurable OS automation & small-LLM runtime profile."""

    app_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_APP_URLS))
    darwin_apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_DARWIN_APPS))
    windows_apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_WINDOWS_APPS))
    linux_apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LINUX_APPS))
    process_aliases: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(DEFAULT_PROCESS_ALIASES))
    extra_allowed_apps: tuple[str, ...] = ()
    extra_fast_paths: list[dict[str, Any]] = field(default_factory=list)
    windows_volume_steps: int = 5
    fast_path_enabled: bool = True
    top_k_tool_filtering: bool = False
    top_k_max_tools: int = 8

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DesktopProfile:
        aliases = dict(DEFAULT_PROCESS_ALIASES)
        raw_aliases = raw.get("process_aliases")
        if isinstance(raw_aliases, dict):
            for k, vals in raw_aliases.items():
                key = str(k or "").strip().lower()
                if key and isinstance(vals, list):
                    cleaned = tuple(str(x).strip() for x in vals if str(x).strip())
                    if cleaned:
                        aliases[key] = cleaned

        raw_extra_apps = raw.get("extra_allowed_apps") or []
        extra_allowed = tuple(
            str(x).strip().lower()
            for x in raw_extra_apps
            if str(x).strip()
        ) if isinstance(raw_extra_apps, list) else ()

        raw_fast = raw.get("extra_fast_paths")
        extra_fast = [dict(r) for r in raw_fast if isinstance(r, dict)] if isinstance(raw_fast, list) else []

        def _safe_int(val: Any, default: int, lo: int, hi: int) -> int:
            try:
                num = int(val)
            except (TypeError, ValueError):
                return default
            return max(lo, min(hi, num))

        return cls(
            app_urls=_merge_lower_dict(DEFAULT_APP_URLS, raw.get("app_urls")),
            darwin_apps=_merge_lower_dict(DEFAULT_DARWIN_APPS, raw.get("darwin_apps")),
            windows_apps=_merge_lower_dict(DEFAULT_WINDOWS_APPS, raw.get("windows_apps")),
            linux_apps=_merge_lower_dict(DEFAULT_LINUX_APPS, raw.get("linux_apps")),
            process_aliases=aliases,
            extra_allowed_apps=extra_allowed,
            extra_fast_paths=extra_fast,
            windows_volume_steps=_safe_int(raw.get("windows_volume_steps"), 5, 1, 20),
            fast_path_enabled=bool(raw.get("fast_path_enabled", True)),
            top_k_tool_filtering=bool(raw.get("top_k_tool_filtering", False)),
            top_k_max_tools=_safe_int(raw.get("top_k_max_tools"), 8, 4, 20),
        )

    @classmethod
    def load(cls, workspace: Path | None = None, *, profile_path: Path | None = None) -> DesktopProfile:
        candidates: list[Path] = []
        if profile_path is not None:
            candidates.append(profile_path)
        env_path = os.getenv("JARVIS_DESKTOP_PROFILE", "").strip()
        if env_path:
            candidates.append(Path(env_path).expanduser())
        if workspace is not None:
            candidates.append(Path(workspace) / "desktop_profile.json")

        for candidate in candidates:
            if candidate.is_file():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return cls.from_dict(data)
                except Exception:
                    continue
        return cls()

    def resolve_app_command(self, system_name: str, target: str) -> str:
        key = target.strip().lower()
        if system_name == "Darwin":
            return self.darwin_apps.get(key, target.strip())
        if system_name == "Windows":
            return self.windows_apps.get(key, target.strip())
        return self.linux_apps.get(key, target.strip())

    def resolve_process_candidates(self, app_name: str) -> tuple[str, ...]:
        key = app_name.strip().lower()
        return self.process_aliases.get(key, (app_name.strip(),))

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_urls": self.app_urls,
            "darwin_apps": self.darwin_apps,
            "windows_apps": self.windows_apps,
            "linux_apps": self.linux_apps,
            "process_aliases": {k: list(v) for k, v in self.process_aliases.items()},
            "extra_allowed_apps": list(self.extra_allowed_apps),
            "extra_fast_paths": self.extra_fast_paths,
            "windows_volume_steps": self.windows_volume_steps,
            "fast_path_enabled": self.fast_path_enabled,
            "top_k_tool_filtering": self.top_k_tool_filtering,
            "top_k_max_tools": self.top_k_max_tools,
        }


def write_default_desktop_profile(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(DesktopProfile().to_dict(), indent=2), encoding="utf-8")
    return path
