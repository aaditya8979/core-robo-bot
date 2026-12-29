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


_OPEN_VERBS = (
    r"(?:open|or\s+fun|ofen|launch|start|kholo|khol|kolho|kolo|khulo|kholu|"
    r"khol\s+do|chalu\s+(?:karo?|kar\s+do)|chalao|run)"
)
_CLOSE_VERBS = (
    r"(?:close|quit|exit|bandh?\s+(?:karo?|kar\s+do)|band\s+kar|kill)"
)

_APP_SPECS: tuple[tuple[str, str, bool], ...] = (
    (r"(?:youtube|you\s+tube|yt)", "YouTube", False),
    (r"(?:camera|photo\s+booth)", "Camera", True),
    (r"whatsapp", "WhatsApp", True),
    (r"gmail", "Gmail", False),
    (r"(?:chrome|google\s+chrome|browser)", "Google Chrome", True),
    (r"safari", "Safari", True),
    (r"comet", "Comet", True),
    (r"spotify", "Spotify", True),
    (r"notes", "Notes", True),
    (r"(?:vscode|vs\s*code)", "Visual Studio Code", True),
    (r"slack", "Slack", True),
    (r"zoom", "Zoom", True),
    (r"discord", "Discord", True),
    (r"(?:microsoft\s+)?teams", "Teams", True),
    (r"notion", "Notion", True),
    (r"obsidian", "Obsidian", True),
    (r"finder", "Finder", True),
    (r"terminal", "Terminal", True),
    (r"calendar", "Calendar", True),
    (r"calculator", "Calculator", True),
    (r"(?:edge|microsoft\s+edge)", "Edge", True),
    (r"(?:explorer|files)", "Explorer", True),
    (r"notepad", "Notepad", True),
    (r"powershell", "PowerShell", True),
    (r"(?:system\s+)?settings", "Settings", True),
    (r"mail", "Mail", True),
    (r"facetime", "FaceTime", True),
    (r"photos", "Photos", True),
    (r"reminders", "Reminders", True),
    (r"music", "Music", True),
    (r"preview", "Preview", True),
    (r"textedit", "TextEdit", True),
    (r"activity\s+monitor", "Activity Monitor", True),
    (r"docker", "Docker", True),
    (r"keynote", "Keynote", True),
    (r"pages", "Pages", True),
    (r"gemini", "Gemini", True),
    (r"antigravity(?:\s+ide)?", "Antigravity IDE", True),
)

_APP_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    [
        (
            re.compile(
                rf"\b{_OPEN_VERBS}\s+{alias}\b|\b{alias}\s+{_OPEN_VERBS}\b",
                re.IGNORECASE,
            ),
            "open_app",
            canonical,
        )
        for alias, canonical, _ in _APP_SPECS
    ]
    + [
        (
            re.compile(
                rf"\b{_CLOSE_VERBS}\s+{alias}\b|\b{alias}\s+{_CLOSE_VERBS}\b",
                re.IGNORECASE,
            ),
            "close_app",
            canonical,
        )
        for alias, canonical, allow_close in _APP_SPECS
        if allow_close
    ]
)

_ARTICLE_BETWEEN_VERB_RE = re.compile(
    rf"\b({_OPEN_VERBS}|{_CLOSE_VERBS})\s+(?:the|my|this|that|a|an|app)\s+",
    re.IGNORECASE,
)

_MULTI_STEP_HINTS = re.compile(
    r"\b(?:and|aur|fir|phir|then|reply|draft|send|bhej|likh|check|padh|important|meet|attend|summary)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:don'?t|do\s+not|never|not|mat)\b", re.IGNORECASE)

_FILLER_PREFIX = re.compile(
    r"^(?:(?:ok(?:ay)?|hey|hi|hello)[,\s]+)*(?:(?:jarvis|jarvish|jervish|jane|jain|jen|jayne|please|pls|zara|bhai|yaar)[,\s]+)+"
    r"|^(?:ok(?:ay)?|hey|hi|hello)[,\s]+",
    re.IGNORECASE,
)
_FILLER_SUFFIX = re.compile(
    r"(?:[,\s]+(?:please|pls|na|yaar|bhai))+[,!?.]*$|[,!?.]+$",
    re.IGNORECASE,
)
_CONVERSATIONAL_NOOP_RE = re.compile(
    r"^(?:thank\s+you(?:\s+(?:very\s+much|so\s+much|for\s+watching))?|thanks(?:\s+a\s+lot)?|"
    r"bye(?:-bye)?|goodbye|you|okay|ok|hello|hi|hey|"
    r"what'?s\s+up|how\s+are\s+you|are\s+you\s+(?:there|listening|awake|online))[\s,!?.]*$",
    re.IGNORECASE,
)
_TIME_QUERY_RE = re.compile(
    r"^(?:what(?:'s|\s+is)\s+the\s+(?:current\s+)?time(?:\s+(?:right\s+now|now|please))?|"
    r"what\s+time\s+is\s+it(?:\s+(?:right\s+now|now))?|tell\s+me\s+the\s+time|"
    r"time\s+(?:kya\s+hai|batao|please)|kitne\s+baje\s+hai[n]?|samay\s+kya\s+hai)[\s,!?.]*$",
    re.IGNORECASE,
)
_DATE_QUERY_RE = re.compile(
    r"^(?:what(?:'s|\s+is)\s+(?:the\s+|today'?s\s+)date|which\s+day\s+is\s+(?:it|today)|"
    r"what\s+day\s+is\s+(?:it|today)|aaj\s+(?:kya\s+din|kaun\s+sa\s+din|ki\s+tarikh)\s+hai)[\s,!?.]*$",
    re.IGNORECASE,
)


_URL_OPEN_RE = re.compile(rf"^(?:{_OPEN_VERBS})\s+(https?://\S+)$", re.IGNORECASE)


def _normalize_fast_query(user_text: str) -> str:
    cleaned = (user_text or "").strip()
    for _ in range(3):
        prev = cleaned
        cleaned = _FILLER_PREFIX.sub("", cleaned).strip()
        cleaned = _FILLER_SUFFIX.sub("", cleaned).strip()
        if cleaned == prev:
            break
    return cleaned


def is_conversational_noop(user_text: str) -> str | None:
    """Return 'noop' for Whisper silence hallucinations or 'greeting' for pure status chatter."""
    raw = (user_text or "").strip()
    if not raw or not _CONVERSATIONAL_NOOP_RE.match(raw):
        return None
    low = raw.lower()
    if any(k in low for k in ("what's up", "how are you", "listening", "awake", "there", "online", "hello", "hi", "hey")):
        return "greeting"
    return "noop"


def is_time_or_date_query(user_text: str) -> str | None:
    """Return 'time' or 'date' for pure clock queries that need 0 LLM tokens."""
    cleaned = _normalize_fast_query(user_text)
    if not cleaned:
        return None
    if _TIME_QUERY_RE.match(cleaned):
        return "time"
    if _DATE_QUERY_RE.match(cleaned):
        return "date"
    return None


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

    # Strip intra-clause Whisper punctuation cleanly after URL check
    text = re.sub(r"[,;]+|\.(?=\s|$)", " ", text)
    text = _ARTICLE_BETWEEN_VERB_RE.sub(r"\1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 80:
        return None

    low = text.lower()
    awaz = r"(?:aa?w|av)aa?[zj]"
    if re.search(rf"\b(?:mute|{awaz}\s+bandh?|{awaz}\s+bund|chup\s+ho\s+ja)\b", low):
        return FastPathCommand("desktop_control", {"action": "mute"}, "cat1", "mute")
    if re.search(rf"\b(?:volume\s+up|{awaz}\s+(?:badhao|badao|badha\s+do|tej(?:\s+karo?)?))\b", low):
        return FastPathCommand("desktop_control", {"action": "volume_up"}, "cat1", "volume_up")
    if re.search(rf"\b(?:volume\s+down|{awaz}\s+(?:kam|kum)(?:\s+(?:karo?|kar\s+do|karde))?|{awaz}\s+dheemi(?:\s+karo?)?)\b", low):
        return FastPathCommand("desktop_control", {"action": "volume_down"}, "cat1", "volume_down")
    if re.search(r"\b(?:gaana\s+chalao|play\s+spotify)\b", low):
        return FastPathCommand("desktop_control", {"action": "open_app", "target": "Spotify"}, "cat1", "open_app:Spotify")
    if re.search(r"\b(?:(?:take|capture)\s+(?:a\s+)?screen\s*shot|screen\s*shot\s+(?:lo|lelo|le\s+lo|kheecho))\b", low):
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
