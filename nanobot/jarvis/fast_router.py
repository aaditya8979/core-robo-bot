"""Zero-LLM sub-10ms Category 1 fast-path router and Top-K tool selector for 3B-7B efficiency."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from nanobot.jarvis.desktop_profile import DesktopProfile


@dataclass(frozen=True)
class FastPathCommand:
    tool_name: str
    args: dict[str, object]
    category: str
    matched_rule: str


_OPEN_VERBS = r"(?:open|launch|start|kholo|khol|chalu\s+karo?|chalao|run)"

_APP_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(rf"\b{_OPEN_VERBS}\s+(?:youtube|yt)\b|\b(?:youtube|yt)\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "YouTube"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+camera\b|\bcamera\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Camera"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+whatsapp\b|\bwhatsapp\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "WhatsApp"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+gmail\b|\bgmail\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Gmail"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+(?:chrome|browser)\b|\b(?:chrome|browser)\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Google Chrome"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+safari\b|\bsafari\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Safari"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+spotify\b|\bspotify\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Spotify"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+notes\b|\bnotes\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Notes"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+(?:vscode|vs\s*code)\b|\b(?:vscode|vs\s*code)\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Visual Studio Code"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+slack\b|\bslack\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Slack"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+zoom\b|\bzoom\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Zoom"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+discord\b|\bdiscord\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Discord"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+(?:microsoft\s+)?teams\b|\b(?:microsoft\s+)?teams\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Teams"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+notion\b|\bnotion\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Notion"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+obsidian\b|\bobsidian\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Obsidian"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+finder\b|\bfinder\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Finder"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+terminal\b|\bterminal\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Terminal"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+calendar\b|\bcalendar\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Calendar"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+calculator\b|\bcalculator\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Calculator"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+(?:edge|microsoft\s+edge)\b|\b(?:edge|microsoft\s+edge)\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Edge"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+(?:explorer|files)\b|\b(?:explorer|files)\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Explorer"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+notepad\b|\bnotepad\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Notepad"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+powershell\b|\bpowershell\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "PowerShell"),
    (re.compile(rf"\b{_OPEN_VERBS}\s+settings\b|\bsettings\s+{_OPEN_VERBS}\b", re.IGNORECASE), "open_app", "Settings"),
)

_MULTI_STEP_HINTS = re.compile(
    r"\b(?:and|aur|fir|phir|then|reply|draft|send|bhej|likh|check|padh|important|meet|attend|summary)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:don'?t|do\s+not|never|not|mat)\b", re.IGNORECASE)

_FILLER_PREFIX = re.compile(
    r"^(?:(?:ok|hey|hi)\s+)?(?:(?:jarvis|jane|jain|hey\s+jarvis|hey\s+jane|please|pls|zara|bhai|yaar)[,\s]+)+",
    re.IGNORECASE,
)
_FILLER_SUFFIX = re.compile(r"(?:\s+(?:please|pls|na|yaar|bhai))+[!?.]*$|[!?.]+$", re.IGNORECASE)


_URL_OPEN_RE = re.compile(rf"^(?:{_OPEN_VERBS})\s+(https?://\S+)$", re.IGNORECASE)


def _normalize_fast_query(user_text: str) -> str:
    cleaned = (user_text or "").strip()
    cleaned = _FILLER_PREFIX.sub("", cleaned).strip()
    cleaned = _FILLER_SUFFIX.sub("", cleaned).strip()
    return cleaned


def match_fast_path(
    user_text: str,
    *,
    profile: DesktopProfile | None = None,
) -> FastPathCommand | None:
    """Catch obvious single-step Category 1 commands in <10ms without waking the LLM."""
    if profile is not None and not profile.fast_path_enabled:
        return None
    text = _normalize_fast_query(user_text)
    if not text or len(text) > 120 or _NEGATION_RE.search(text):
        return None

    # Allow clean single-URL open before _MULTI_STEP_HINTS checks URL path segments
    url_match = _URL_OPEN_RE.match(text)
    if url_match:
        target_url = url_match.group(1).rstrip(".,;:")
        if target_url.endswith(")") and "(" not in target_url:
            target_url = target_url.rstrip(")")
        return FastPathCommand(
            tool_name="desktop_control",
            args={"action": "open_url", "target": target_url},
            category="cat1",
            matched_rule="open_url",
        )

    # Any multi-step conjunction routes straight to LLM / Category 2 planner
    if _MULTI_STEP_HINTS.search(text):
        return None

    if profile is not None and profile.extra_fast_paths:
        for rule in profile.extra_fast_paths:
            pat_raw = str(rule.get("pattern") or "").strip()
            if not pat_raw:
                continue
            raw_args = rule.get("args")
            args_dict = dict(raw_args) if isinstance(raw_args, dict) else {}
            try:
                if re.search(pat_raw, text, re.IGNORECASE):
                    return FastPathCommand(
                        tool_name=str(rule.get("tool_name") or "desktop_control"),
                        args=args_dict,
                        category="cat1",
                        matched_rule=str(rule.get("rule") or f"custom:{pat_raw}"),
                    )
            except re.error:
                continue

    if len(text) > 80:
        return None

    low = text.lower()
    if re.search(r"\b(?:mute|awaa?z\s+band|chup\s+ho\s+ja)\b", low):
        return FastPathCommand("desktop_control", {"action": "mute"}, "cat1", "mute")
    if re.search(r"\b(?:volume\s+up|awaa?z\s+badhao|awaa?z\s+tej(?:\s+karo)?)\b", low):
        return FastPathCommand("desktop_control", {"action": "volume_up"}, "cat1", "volume_up")
    if re.search(r"\b(?:volume\s+down|awaa?z\s+kam(?:\s+karo)?|awaa?z\s+dheemi(?:\s+karo)?)\b", low):
        return FastPathCommand("desktop_control", {"action": "volume_down"}, "cat1", "volume_down")
    if re.search(r"\b(?:gaana\s+chalao|play\s+spotify)\b", low):
        return FastPathCommand("desktop_control", {"action": "open_app", "target": "Spotify"}, "cat1", "open_app:Spotify")
    if re.search(r"\b(?:take\s+a?\s*screenshot|screen\s*shot\s+lo)\b", low):
        return FastPathCommand("desktop_control", {"action": "screenshot"}, "cat1", "screenshot")

    for pattern, action, target in _APP_PATTERNS:
        if pattern.search(text):
            return FastPathCommand(
                tool_name="desktop_control",
                args={"action": action, "target": target},
                category="cat1",
                matched_rule=f"{action}:{target}",
            )
    return None


def select_top_k_tool_names(
    user_text: str,
    *,
    max_tools: int = 8,
    extra_tools: Iterable[str] | None = None,
) -> list[str]:
    """Select only the minimal 4-8 relevant tools per turn to protect 3B-7B KV cache."""
    low = (user_text or "").lower()
    selected: list[str] = []

    def add(name: str) -> None:
        if name not in selected and len(selected) < max_tools:
            selected.append(name)

    for tool_name in extra_tools or ():
        if str(tool_name).strip():
            add(str(tool_name).strip())

    if any(k in low for k in ("meet", "zoom", "teams", "call", "attend", "join", "standup", "notes", "schedule", "remind")):
        add("meeting_worker")
        add("cron")
    if any(k in low for k in ("mail", "gmail", "email", "inbox", "padh", "reply", "whatsapp", "message", "text", "bhej", "msg")):
        add("email_check")
        add("message")
        add("desktop_control")
        add("permission_confirm")
    if any(k in low for k in ("confirm", "approve", "reject", "ticket", "cancel", "pending")):
        add("permission_confirm")
    if any(k in low for k in ("open", "launch", "focus", "youtube", "camera", "edge", "chrome", "type", "likh", "volume", "mute", "screenshot", "khol", "window")):
        add("desktop_control")
    if any(k in low for k in ("file", "read", "write", "edit", "patch", "grep", "code", "workspace", "log", "folder")):
        add("read_file")
        add("grep")
        add("find_files")
        add("write_file")
        add("edit_file")
        add("list_dir")
    if any(k in low for k in ("search", "google", "website", "url", "browse", "link", "http")):
        add("web_search")
        add("web_fetch")
    if any(k in low for k in ("shell", "command", "script", "process", "terminal", "status", "powershell")):
        add("exec")
        add("list_exec_sessions")

    for fallback in ("desktop_control", "message", "permission_confirm", "read_file", "web_search", "meeting_worker"):
        add(fallback)

    return selected[:max_tools]


def classify_intent_category(user_text: str) -> str:
    """Classify utterance into Category 1 fast-path, Category 2 planner, or Category 3 worker."""
    if match_fast_path(user_text) is not None:
        return "cat1_fast"
    low = (user_text or "").lower()
    if any(k in low for k in ("meet.google.com", "zoom.us", "teams.microsoft.com", "attend my", "join meet")):
        return "cat3_autonomous_worker"
    return "cat2_multi_step"


def list_supported_fast_apps() -> list[str]:
    """Return sorted canonical app names directly handled by Category 1 fast-path."""
    return sorted({target for _, _, target in _APP_PATTERNS})
