"""Receipt-anchored Cognitive Supervisor suppressing 3B-7B hallucinations across Cat 1-3."""

from __future__ import annotations

import asyncio
import json
import ntpath
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from nanobot.agent.tools.base import ToolResult
from nanobot.agent.tools.registry import is_tool_error_result
from nanobot.jarvis.desktop_profile import DesktopProfile
from nanobot.jarvis.fast_router import (
    is_conversational_noop,
    is_general_faq_query,
    is_time_or_date_query,
    match_deictic_app_action,
    match_fast_path,
)
from nanobot.jarvis.live_context import collect_live_desktop_state, probe_accessibility_permissions
from nanobot.security.permission_gate import GateStatus, PermissionGate

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BRACKET_EMAIL_RE = re.compile(r"<\s*([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\s*>")
_URL_RE = re.compile(r"https?://[^\s<>'\"`\]\)]+", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s]{6,14}\d)")
_WIN_PATH_RE = re.compile(r'(?:"([A-Za-z]:\\[^"]+)"|([A-Za-z]:\\[^\s"\'<>|*?]+))')
_UNIX_PATH_RE = re.compile(
    r"(?:^|[\s'\"(=])((?:~/|\.\.?/|/(?:Users|home|tmp|var|etc|opt|mnt|Volumes)/)[^\s\"'<>`]+)"
)
_TICKET_RE = re.compile(r"\b[A-Fa-f0-9]{6}\b")

_READ_TOOLS: frozenset[str] = frozenset({
    "email_check",
    "read_file",
    "list_dir",
    "find_files",
    "grep",
    "web_fetch",
    "web_search",
    "clock",
    "list_exec_sessions",
    "read_session",
    "search_sessions",
})

_READ_TOOL_ACTIONS: frozenset[tuple[str, str]] = frozenset({
    ("meeting_worker", "list"),
    ("meeting_worker", "status"),
    ("meeting_worker", "stats"),
    ("permission_confirm", "list"),
    ("permission_confirm", "inspect"),
    ("desktop_control", "check_app_running"),
    ("desktop_control", "get_frontmost_app"),
    ("desktop_control", "screenshot"),
    ("desktop_control", "inspect_ui"),
    ("desktop_control", "read_chat"),
})

_APPROVE_ACTION_RE = re.compile(
    r"(?:^|\b)(?:approv(?:e|ed|ing)|confirm(?:ed|ing)?(?:\s+(?:ticket\s+)?[a-f0-9]{6})?|"
    r"yes\s*,?\s*(?:approve|confirm|send|proceed|open|do\s+it)|"
    r"haan\b|kar\s*do|ok\s+(?:send|open|proceed)|go\s+ahead|proceed)\b",
    re.IGNORECASE,
)
_EXPLICIT_REJECT_WORD_RE = re.compile(
    r"\b(?:reject|deny|cancel|decline|reject\s+karo|cancel\s+karo)\b",
    re.IGNORECASE,
)
_NEGATE_OR_DEFER_RE = re.compile(
    r"(?:\b(?:don'?t|do\s+not|didn'?t|did\s+not|not|never|no\b|stop|hold\s+off|wait|inspect|check|"
    r"what\s+is|should\s+i|mat\s+karo?|mat\s+karna)\b|\?\s*$)",
    re.IGNORECASE,
)
_MAIL_READ_CTX_RE = re.compile(r"\b(?:check|read|unread|emails?|inbox|mail|gmail|padh|dekho)\b", re.IGNORECASE)
_MSG_SEND_CLAIM_RE = re.compile(
    r"\b(?:sent\s+(?:the\s+|your\s+)?(?:email|message|reply|invite|msg)|"
    r"(?:i(?:'ve|\s+have)|has|have\s+been)\s+(?:sent|replied|messaged|emailed)|"
    r"your\s+(?:message|email|reply)\s+is\s+on\s+its\s+way|"
    r"(?:email|message)\s+sent|sent\s+successfully|bhej\s+diya)\b",
    re.IGNORECASE,
)
_MEET_SCHED_CLAIM_RE = re.compile(
    r"\b(?:scheduled\s+(?:your\s+)?(?:meeting|call)|meeting\s+is\s+booked|"
    r"(?:i(?:'ve|\s+have)|has|have\s+been)\s+(?:scheduled|booked)|scheduled\s+successfully)\b",
    re.IGNORECASE,
)

_PHANTOM_CLAIM_RE = re.compile(
    r"\b(?:done!?|completed\s+successfully|sent\s+successfully|email\s+sent|message\s+sent|"
    r"opened\s+cleanly|focused\s+cleanly|scheduled\s+successfully|"
    r"(?:i(?:'ve|\s+have)\s+(?:sent|opened|focused|scheduled|replied|booked))|"
    r"(?:has|have)\s+been\s+(?:sent|scheduled|booked|opened)|"
    r"scheduled\s+your\s+meeting|your\s+(?:message|email|reply)\s+is\s+on\s+its\s+way|"
    r"already\s+opened|is\s+now\s+open|sent\s+the\s+(?:email|message|reply|invite)|"
    r"meeting\s+is\s+booked|all\s+set\b|bhej\s+diya|khol\s+diya|ho\s+gaya)\b",
    re.IGNORECASE,
)
_ACTION_INTENT_RE = re.compile(
    r"\b(?:open|launch|kholo|khol|focus|send|bhej|reply|text|message|whatsapp|e?mail|"
    r"schedule|attend|join|book|start|ping|call|dm|forward|remind|mute|volume|screenshot)\b",
    re.IGNORECASE,
)
_NON_ACTION_QUESTION_RE = re.compile(
    r"^\s*(?:what|why|how|when|where|who|explain|define|describe|compare|difference|"
    r"tips\s+(?:to|for)|write\s+a\s+(?:python|js|typescript|bash|function|script|code|polite|sample|template)|"
    r"draft\s+a\s+(?:polite\s+)?(?:reply|email|message|template)\s+to\s+(?:decline|accept|request|thank)|"
    r"do\s+not\s+|don'?t\s+|can\s+you\s+check\s+my\s+meeting\s+schedule)",
    re.IGNORECASE,
)
_READ_ONLY_MAIL_RE = re.compile(
    r"\b(?:check|read|list|show|unread|important|search|padh|dekho|inbox)\b",
    re.IGNORECASE,
)
_WRITE_OR_SEND_RE = re.compile(
    r"(?:^\s*(?:message|whatsapp|e?mail|mail|dm|text|forward)\b|"
    r"\b(?:reply\s+(?:to|karo|bhej)|send\s+(?:a\s+|an\s+|the\s+)?(?:message|email|mail|whatsapp|text|dm|reply)|"
    r"bhej(?:o|\s+do)|forward\s+(?:the|this|that|it)|"
    r"whatsapp\s+(?:karo|bhejo)|message\s+(?:karo|bhejo|my))\b)",
    re.IGNORECASE,
)
_MEET_ACTION_RE = re.compile(
    r"\b(?:attend|join|schedule|book)\b.*\b(?:meet|meeting|zoom|teams)\b|"
    r"\b(?:meet|meeting|zoom|teams)\b.*\b(?:attend|join|schedule|book)\b",
    re.IGNORECASE,
)
_FOCUS_SCREENSHOT_RE = re.compile(
    r"^(?:(?:hey|ok)\s+)?(?:please\s+|jarvis[,\s]+)*(?P<verb>open|launch|focus)\s+(?P<app>[A-Za-z0-9._ \-]{2,40}?)"
    r"(?:\s+window)?\s+(?:and|aur|then|fir|phir)\s+(?:take|capture)?\s*(?:a\s+)?(?:screenshot|screen\s*shot)\s*(?:lo)?[.!]?$"
    r"|^(?:(?:hey|ok)\s+)?(?:please\s+|jarvis[,\s]+)*(?P<h_app>[A-Za-z0-9._ \-]{2,40}?)\s+(?P<h_verb>kholo|khol)\s+"
    r"(?:aur|and|fir|phir)\s+(?:screenshot|screen\s*shot)\s*(?:lo)?[.!]?$",
    re.IGNORECASE,
)
_TARGET_PAT = r'["\']?(?P<target>[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}|@?[A-Za-z0-9][A-Za-z0-9._\-]{1,30})["\']?'
_EMAIL_REPLY_WORKFLOW_RE = re.compile(
    rf"(?:(?:gmail|e?mail).*?(?:check|read|padho|kholo)|(?:check|read|padho)\s+(?:my\s+|unread\s+|important\s+)*(?:gmail|e?mail)s?).*?"
    rf"(?:reply|respond)\s+(?:to\s+)?{_TARGET_PAT}"
    rf"(?:\s+(?:with|saying|that|msg|message)\s*[:\-]?\s*|\s*:\s*)(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_HINDI_EMAIL_REPLY_RE = re.compile(
    rf"(?:gmail|e?mail).*?(?:kholo|padho|check|dekho).*?(?:^|\s)"
    rf"{_TARGET_PAT}"
    rf"\s+ko\s+(?:ek\s+)?(?:reply|jawab|message)\s+(?:bhej(?:o|\s*do)|kar\s*do|do)(?:\s+(?:ki|that))?\s*[:\-]?\s*(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_CHAT_READ_SUMMARY_RE = re.compile(
    r"(?:check|read|open|show|fetch|get|summari[sz]e|summary\s+of)\s+"
    r"(?:for\s+)?(?:the\s+|all\s+|recent\s+|latest\s+)*(?:chat|messages?|conversation)\s*"
    r"(?:summary\s+(?:of|for)\s+|from\s+|of\s+|in\s+|with\s+)?"
    r"(?P<target>[A-Za-z0-9._'\- ]{2,48}?)"
    r"(?:\s+(?:on|in)\s+(?P<app>whatsapp|messages|slack|discord|teams))?"
    r"(?:\s+(?:and\s+(?:summari[sz]e|summarize)|chat|for\s+me|please|right\s+now))*[.?!]*$"
    r"|^(?:whatsapp|messages|slack)\s+(?:pe|par|in|on)\s+(?P<h_target>[A-Za-z0-9._'\- ]{2,40}?)\s+"
    r"(?:ke|ka|ki)\s+(?:messages?|chat)\s+(?:check|padh(?:o)?|dekho|summari[sz]e)",
    re.IGNORECASE,
)


def _norm_token(value: str) -> str:
    return (value or "").strip().rstrip(".,;:!?").lower()


def _digits_only(value: str) -> str:
    return re.sub(r"\D", "", value or "")


def _canon_phone(value: str) -> str:
    digits = _digits_only(value).lstrip("0")
    if len(digits) < 7:
        return ""
    return digits


def _url_signature(raw_url: str) -> tuple[str, str, str] | None:
    clean = (raw_url or "").strip()
    if clean.endswith(")") and "(" not in clean:
        clean = clean.rstrip(")")
    clean = clean.rstrip(".,;:")
    parsed = urlparse(clean)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return None
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    return parsed.scheme.lower(), netloc, path


def _extract_email_only(line: str) -> str | None:
    bracket = _BRACKET_EMAIL_RE.search(line or "")
    if bracket:
        return bracket.group(1).lower()
    # Ignore quoted display name if present, parse remainder
    cleaned = re.sub(r'"[^"]*"', " ", line or "")
    m = _EMAIL_RE.search(cleaned)
    return m.group(0).lower() if m else None


def _extract_grounded_parts(
    text: str,
) -> tuple[set[str], set[tuple[str, str, str]], set[str], set[str]]:
    """Extract typed grounded tokens: (emails, urls, phones, paths)."""
    emails: set[str] = set()
    urls: set[tuple[str, str, str]] = set()
    phones: set[str] = set()
    paths: set[str] = set()
    raw = text or ""

    for m in _EMAIL_RE.findall(raw):
        emails.add(m.lower())

    for m in _URL_RE.findall(raw):
        sig = _url_signature(m)
        if sig is not None:
            urls.add(sig)

    for grp1, grp2 in _WIN_PATH_RE.findall(raw):
        win_p = (grp1 or grp2).strip().rstrip(".,;:")
        if win_p:
            low_p = win_p.lower()
            paths.add(low_p)
            base = ntpath.basename(low_p)
            if len(base) >= 3:
                paths.add(base)

    for u_p in _UNIX_PATH_RE.findall(raw):
        unix_p = u_p.strip().rstrip(".,;:")
        if unix_p:
            low_p = unix_p.lower()
            paths.add(low_p)
            base = Path(low_p).name
            if len(base) >= 3:
                paths.add(base)

    for phone in _PHONE_RE.findall(raw):
        canon = _canon_phone(phone)
        if canon:
            phones.add(canon)
            if len(canon) > 10:
                phones.add(canon[-10:])

    return emails, urls, phones, paths


@dataclass(frozen=True)
class EntityRecord:
    alias: str
    entity_type: str
    canonical_target: str
    channel: str = ""
    display_name: str = ""


class EntityStore:
    """Grounded personal contact/app/meeting alias store backed by jarvis_state.db."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    alias TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT '',
                    canonical_target TEXT NOT NULL,
                    display_name TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                )
                """
            )

    def upsert_entity(
        self,
        *,
        alias: str,
        entity_type: str,
        canonical_target: str,
        channel: str = "",
        display_name: str = "",
    ) -> EntityRecord:
        clean_alias = alias.strip().lower()
        clean_target = canonical_target.strip()
        if not clean_alias or not clean_target:
            raise ValueError("Both alias and canonical_target are required.")
        rec = EntityRecord(
            alias=clean_alias,
            entity_type=entity_type.strip().lower() or "contact",
            canonical_target=clean_target,
            channel=channel.strip().lower(),
            display_name=display_name.strip() or clean_alias,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO entities (alias, entity_type, channel, canonical_target, display_name, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(alias) DO UPDATE SET
                    entity_type = excluded.entity_type,
                    channel = excluded.channel,
                    canonical_target = excluded.canonical_target,
                    display_name = excluded.display_name,
                    updated_at = excluded.updated_at
                """,
                (rec.alias, rec.entity_type, rec.channel, rec.canonical_target, rec.display_name, time.time()),
            )
        return rec

    def get_entity(self, alias: str) -> EntityRecord | None:
        clean = alias.strip().lower()
        if not clean:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM entities WHERE alias = ?", (clean,)).fetchone()
        if row is None:
            return None
        return EntityRecord(
            alias=row["alias"],
            entity_type=row["entity_type"],
            canonical_target=row["canonical_target"],
            channel=row["channel"],
            display_name=row["display_name"],
        )

    def list_entities(self) -> list[EntityRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM entities ORDER BY updated_at DESC").fetchall()
        return [
            EntityRecord(
                alias=r["alias"],
                entity_type=r["entity_type"],
                canonical_target=r["canonical_target"],
                channel=r["channel"],
                display_name=r["display_name"],
            )
            for r in rows
        ]

    def match_entities_in_prompt(self, prompt: str, *, limit: int = 20) -> list[EntityRecord]:
        text = prompt or ""
        if not text.strip():
            return []
        matched: list[EntityRecord] = []
        for rec in self.list_entities():
            if re.search(rf"(?<!\w){re.escape(rec.alias)}(?!\w)", text, re.IGNORECASE):
                matched.append(rec)
                if len(matched) >= limit:
                    break
        return matched

    def format_prompt_entities(self, prompt: str, *, limit: int = 5) -> str:
        matches = self.match_entities_in_prompt(prompt, limit=limit)
        if not matches:
            return ""
        lines = ["Grounded workspace entities (use these exact targets instead of guessing):"]
        for rec in matches:
            ch = f" channel={rec.channel}" if rec.channel else ""
            lines.append(f"- {rec.alias} ({rec.entity_type}{ch}) -> {rec.canonical_target}")
        return "\n".join(lines)


@dataclass
class TurnToolRecord:
    tool_name: str
    action: str
    target: str
    ok: bool
    status: str = ""
    ticket_id: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    raw_text: str = ""


def _extract_call_target(tool_name: str, params: dict[str, Any]) -> str:
    raw = str(
        params.get("target")
        or params.get("chat_id")
        or params.get("meet_url")
        or params.get("url")
        or params.get("path")
        or params.get("command")
        or params.get("query")
        or ""
    ).strip()
    if tool_name == "message":
        email = _extract_email_only(raw)
        if email:
            return email
    return raw


@dataclass
class TurnLedger:
    """Single source of truth for typed grounded provenance & executed tools in one turn."""

    user_prompt: str
    route_channel: str
    route_chat_id: str
    matched_entities: list[EntityRecord] = field(default_factory=list)
    observed_emails: set[str] = field(default_factory=set)
    observed_urls: set[tuple[str, str, str]] = field(default_factory=set)
    observed_phones: set[str] = field(default_factory=set)
    observed_paths: set[str] = field(default_factory=set)
    observed_ids: set[str] = field(default_factory=set)
    records: list[TurnToolRecord] = field(default_factory=list)
    requires_action: bool = False

    def __post_init__(self) -> None:
        self.requires_action = bool(
            _ACTION_INTENT_RE.search(self.user_prompt or "")
            and not _NON_ACTION_QUESTION_RE.search(self.user_prompt or "")
        )
        self._absorb_text(self.user_prompt)
        for ent in self.matched_entities:
            self._absorb_text(ent.canonical_target)
            # Also accept bare alphanumeric handles/targets stored verbatim on entities
            if ent.canonical_target.strip():
                self.observed_ids.add(ent.canonical_target.strip().lower())

    def _absorb_text(self, text: str) -> None:
        emails, urls, phones, paths = _extract_grounded_parts(text)
        self.observed_emails.update(emails)
        self.observed_urls.update(urls)
        self.observed_phones.update(phones)
        self.observed_paths.update(paths)

    def resolve_alias_entity(self, raw_target: str) -> EntityRecord | None:
        norm = _norm_token(raw_target)
        for ent in self.matched_entities:
            if ent.alias == norm:
                return ent
        return None

    def is_target_grounded(self, raw_target: str) -> bool:
        clean = (raw_target or "").strip()
        if not clean:
            return True
        if self.route_chat_id.strip() and clean.lower() == self.route_chat_id.strip().lower():
            return True
        if clean.lower() in self.observed_ids:
            return True

        # URL provenance: exact (scheme, netloc, path) AND decoded query keys/values must not sneak foreign URLs or //hosts
        if re.match(r"^https?://", clean, re.IGNORECASE):
            sig = _url_signature(clean)
            if sig is None or sig not in self.observed_urls:
                return False
            if "?" in clean:
                raw_q = clean.split("?", 1)[1]
                decoded_q = unquote(unquote(raw_q))
                if re.search(r"(?:^|[=&])//[^\s&]+", decoded_q):
                    return False
                q_emails, q_urls, _, _ = _extract_grounded_parts(decoded_q)
                if any(eu not in self.observed_urls for eu in q_urls):
                    return False
                if any(qe not in self.observed_emails for qe in q_emails):
                    return False
            return True

        # Email provenance: exact email address match
        if "@" in clean:
            extracted = _extract_email_only(clean)
            return bool(extracted and extracted in self.observed_emails)

        # Phone provenance: canonical full digits (leading 0 stripped) or exact 10-digit suffix when <=12 digits
        digits = _canon_phone(clean)
        if digits and not re.search(r"[A-Za-z]", clean):
            if digits in self.observed_phones:
                return True
            if len(digits) == 12 and digits.startswith("91") and digits[-10:] in self.observed_phones:
                return True
            return False

        # Filesystem path provenance
        norm_p = _norm_token(clean)
        if norm_p in self.observed_paths:
            return True
        return False

    def record_tool_outcome(
        self,
        tool_name: str,
        args: dict[str, Any] | Any,
        result: Any,
        *,
        is_error: bool = False,
        db_path: Path | None = None,
    ) -> None:
        params = args if isinstance(args, dict) else {}
        action = str(params.get("action") or "").strip().lower()
        target = _extract_call_target(tool_name, params)
        raw_text = str(result or "")
        ok = not is_error and not is_tool_error_result(result)
        status = ""
        ticket_id: str | None = None
        error_code = result.error_code if isinstance(result, ToolResult) else None
        error_message = raw_text if not ok else None

        parsed = self._try_parse_json(raw_text)
        if parsed is not None:
            if "ok" in parsed:
                ok = bool(parsed["ok"]) and ok
            if tool_name == "permission_confirm" and action in ("approve", "reject"):
                if parsed.get("resolved") is False:
                    ok = False
                    error_code = error_code or "TICKET_NOT_RESOLVED"
                    error_message = error_message or f"Ticket {parsed.get('ticket_id')} could not be resolved."
            status = str(parsed.get("status") or "")
            if parsed.get("ticket_id"):
                ticket_id = str(parsed["ticket_id"])
            if parsed.get("error_code"):
                error_code = str(parsed["error_code"])
            if parsed.get("error_message"):
                error_message = str(parsed["error_message"])
            self._absorb_trusted_receipt_targets(tool_name, parsed, db_path=db_path)

        if status == "requires_confirmation":
            ok = False

        self.records.append(
            TurnToolRecord(
                tool_name=tool_name,
                action=action,
                target=target,
                ok=ok,
                status=status,
                ticket_id=ticket_id,
                error_code=error_code,
                error_message=error_message,
                raw_text=raw_text[:500],
            )
        )

    @staticmethod
    def _try_parse_json(raw_text: str) -> dict[str, Any] | None:
        s = (raw_text or "").split("\n\n[Consider this result", 1)[0].strip()
        if s.startswith("Error:"):
            idx = s.find("{")
            if idx != -1:
                s = s[idx:]
        if not s.startswith("{"):
            return None
        try:
            data = json.loads(s)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @staticmethod
    def _extract_email_header_from(content: str) -> str | None:
        # Inspect ONLY the leading header block before Snippet/blank line so body lines never forge From:
        header_lines: list[str] = []
        for line in (content or "").splitlines():
            stripped = line.strip()
            if stripped.startswith("<UNTRUSTED_DATA"):
                continue
            if not stripped or stripped.lower().startswith("snippet:"):
                break
            header_lines.append(stripped)
            if stripped.lower().startswith("from:"):
                return _extract_email_only(stripped[5:])
        return None

    def _absorb_trusted_receipt_targets(
        self,
        tool_name: str,
        parsed: dict[str, Any],
        *,
        db_path: Path | None = None,
    ) -> None:
        if tool_name == "email_check" and parsed.get("ok"):
            for item in parsed.get("emails") or ():
                if not isinstance(item, dict):
                    continue
                sender_email = self._extract_email_header_from(str(item.get("content") or ""))
                if sender_email:
                    self.observed_emails.add(sender_email)
        elif tool_name in ("find_files", "list_dir") and isinstance(parsed.get("paths"), list):
            for p in parsed["paths"]:
                if isinstance(p, str) and p.strip():
                    self.observed_paths.add(_norm_token(p))
        elif tool_name == "meeting_worker" and parsed.get("job_id"):
            self.observed_ids.add(_norm_token(str(parsed["job_id"])))
        elif tool_name == "permission_confirm" and parsed.get("resolved") is True and parsed.get("ticket_id"):
            tid = str(parsed["ticket_id"]).strip().upper()
            self.observed_ids.add(tid.lower())
            if db_path is not None and db_path.is_file():
                ticket_rec = PermissionGate(db_path).get_ticket(tid)
                if ticket_rec and ticket_rec.get("args_json"):
                    self._absorb_text(str(ticket_rec["args_json"]))
        if parsed.get("ticket_id"):
            self.observed_ids.add(str(parsed["ticket_id"]).strip().lower())

    @property
    def pending_ticket_records(self) -> list[TurnToolRecord]:
        resolved_ids = {
            r.ticket_id.upper()
            for r in self.records
            if r.tool_name == "permission_confirm" and r.ok and r.ticket_id
        }
        return [
            r
            for r in self.records
            if r.status == "requires_confirmation" and r.ticket_id and r.ticket_id.upper() not in resolved_ids
        ]

    @property
    def unrecovered_failures(self) -> list[TurnToolRecord]:
        succeeded_keys = {(r.tool_name, r.action, _norm_token(r.target)) for r in self.records if r.ok}
        return [
            r
            for r in self.records
            if not r.ok
            and r.status != "requires_confirmation"
            and (r.tool_name, r.action, _norm_token(r.target)) not in succeeded_keys
        ]

    @property
    def any_side_effect_succeeded(self) -> bool:
        return any(
            r.ok
            and r.tool_name not in _READ_TOOLS
            and (r.tool_name, r.action) not in _READ_TOOL_ACTIONS
            for r in self.records
        )

    def failure_count_for(self, tool_name: str, action: str, target: str) -> int:
        norm_t = _norm_token(target)
        return sum(
            1
            for r in self.records
            if not r.ok
            and r.tool_name == tool_name
            and r.action == action
            and _norm_token(r.target) == norm_t
        )


class CognitiveSupervisor:
    """Unified pre-LLM router, mid-turn provenance firewall, and post-LLM receipt lock."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace)
        self.db_path = self.workspace / "jarvis_state.db"
        self.entity_store = EntityStore(self.db_path)

    def create_ledger(
        self,
        *,
        user_prompt: str,
        channel: str,
        chat_id: str,
    ) -> TurnLedger:
        matched = self.entity_store.match_entities_in_prompt(user_prompt)
        return TurnLedger(
            user_prompt=user_prompt,
            route_channel=channel,
            route_chat_id=chat_id,
            matched_entities=matched,
        )

    def validate_tool_call(
        self,
        ledger: TurnLedger,
        tool_name: str,
        params: dict[str, Any] | Any,
    ) -> ToolResult | None:
        """Enforce typed provenance, polarity, and anti-loop rules before any tool runs."""
        if not isinstance(params, dict):
            return None

        action = str(params.get("action") or "").strip().lower()
        target = _extract_call_target(tool_name, params)

        if ledger.failure_count_for(tool_name, action, target) >= 2:
            return ToolResult.error(
                f"Blocked repeated failing call to {tool_name}({action}={target!r}). Stop retrying and report the failure.",
                error_code="LOOP_BLOCKED",
            )

        if tool_name == "message":
            raw_chat = str(params.get("chat_id") or "").strip()
            if raw_chat and raw_chat.lower() != ledger.route_chat_id.strip().lower():
                ent = ledger.resolve_alias_entity(raw_chat)
                if ent is not None:
                    params["chat_id"] = ent.canonical_target
                    if ent.channel and (not params.get("channel") or params.get("channel") != ent.channel):
                        params["channel"] = ent.channel
                    raw_chat = ent.canonical_target
                if not ledger.is_target_grounded(raw_chat):
                    grounded_hint = ", ".join(sorted(ledger.observed_emails | ledger.observed_phones)[:3])
                    hint = (
                        f" Use a verified target ({grounded_hint}) instead."
                        if grounded_hint
                        else " Ask the user for the exact recipient or call email_check first."
                    )
                    return ToolResult.error(
                        f"Blocked ungrounded recipient target {raw_chat!r}.{hint}",
                        error_code="UNGROUNDED_TARGET",
                    )

        elif tool_name == "meeting_worker":
            if action == "cancel":
                prompt = ledger.user_prompt or ""
                if not re.search(r"\b(?:cancel|stop|remove|abort|band|hatao)\b", prompt, re.IGNORECASE):
                    return ToolResult.error(
                        "Blocked unrequested meeting_worker cancel action; user prompt must explicitly request cancellation.",
                        error_code="UNTRUSTED_CANCEL_INTENT",
                    )
            elif action == "schedule":
                meet_url = str(params.get("meet_url") or "").strip()
                ent = ledger.resolve_alias_entity(meet_url) if meet_url else None
                if ent is not None:
                    params["meet_url"] = ent.canonical_target
                    meet_url = ent.canonical_target
                if meet_url and not ledger.is_target_grounded(meet_url):
                    return ToolResult.error(
                        f"Blocked hallucinated meeting URL {meet_url!r}; require the user's exact https:// link.",
                        error_code="UNGROUNDED_TARGET",
                    )
                deliver_to = str(params.get("deliver_to") or "").strip()
                if deliver_to and deliver_to.lower() not in ("phone", "telegram", "whatsapp", "cli", "self", "websocket"):
                    if not ledger.is_target_grounded(deliver_to):
                        return ToolResult.error(
                            f"Blocked ungrounded deliver_to target {deliver_to!r}.",
                            error_code="UNGROUNDED_TARGET",
                        )

        elif tool_name == "desktop_control" and action == "open_url":
            url_target = str(params.get("target") or "").strip()
            if url_target and not ledger.is_target_grounded(url_target):
                return ToolResult.error(
                    f"Blocked ungrounded URL {url_target!r} for open_url; must originate from user or workspace entity.",
                    error_code="UNGROUNDED_TARGET",
                )

        elif tool_name in ("exec", "exec_session"):
            decision = PermissionGate(self.db_path).evaluate(
                tool_name=tool_name,
                args=params,
                channel=ledger.route_channel,
                chat_id=ledger.route_chat_id,
                ticket_id=str(params.get("ticket_id")) if params.get("ticket_id") else None,
            )
            if decision.status is GateStatus.DENIED:
                return ToolResult.error(decision.reason, error_code="PERMISSION_DENIED")
            if decision.status is GateStatus.REQUIRES_CONFIRMATION:
                return ToolResult.error(
                    json.dumps(
                        {
                            "status": "requires_confirmation",
                            "ticket_id": decision.ticket_id,
                            "reason": decision.reason,
                        },
                        ensure_ascii=False,
                    ),
                    error_code="REQUIRES_CONFIRMATION",
                )

        elif tool_name == "permission_confirm" and action in ("approve", "reject"):
            prompt = ledger.user_prompt or ""
            is_negated_or_question = bool(_NEGATE_OR_DEFER_RE.search(prompt))
            has_approve = bool(_APPROVE_ACTION_RE.search(prompt))
            has_explicit_reject = bool(_EXPLICIT_REJECT_WORD_RE.search(prompt))
            has_mail_read = bool(_MAIL_READ_CTX_RE.search(prompt)) and not _TICKET_RE.search(prompt)

            if action == "approve":
                if is_negated_or_question or has_explicit_reject or has_mail_read or not has_approve:
                    return ToolResult.error(
                        "Blocked unrequested permission_confirm approval; explicit direct user confirmation is required.",
                        error_code="UNTRUSTED_APPROVAL_INTENT",
                    )
            else:
                if is_negated_or_question or has_mail_read or not has_explicit_reject:
                    return ToolResult.error(
                        "Blocked unrequested permission_confirm rejection; explicit direct user rejection is required.",
                        error_code="UNTRUSTED_APPROVAL_INTENT",
                    )

        return None

    async def try_handle_before_llm(
        self,
        *,
        user_text: str,
        tools: Any,
        profile: DesktopProfile | None = None,
        fast_path_enabled: bool = True,
        micro_summarize: Callable[[str, str], Awaitable[str | None]] | None = None,
    ) -> tuple[bool, str | None, str]:
        """Handle Cat-1 fast path, Pre-LLM ambiguity gate, and deterministic Cat-2 workflows."""
        # 1. Category 1 (<10ms, 0 LLM) with safe transient startup retry
        if fast_path_enabled:
            fast = match_fast_path(user_text, profile=profile)
            if fast is not None and fast.tool_name == "desktop_control" and tools.has("desktop_control"):
                raw = await tools.execute(fast.tool_name, fast.args)
                action = str(fast.args.get("action") or "")
                target = str(fast.args.get("target") or "")
                parsed = TurnLedger._try_parse_json(str(raw))
                if (
                    action == "open_app"
                    and parsed is not None
                    and parsed.get("error_code") == "APP_NOT_DETECTED"
                ):
                    await asyncio.sleep(0.25)
                    raw = await tools.execute("desktop_control", {"action": "check_app_running", "target": target})
                return True, self._format_cat1_reply(fast.args, raw), "cat1_fast"

        # 1b. Pure greetings / Whisper silence noise / local clock / general FAQ / live status avoid LLM hallucinations
        noop_kind = is_conversational_noop(user_text)
        if noop_kind == "greeting":
            return (
                True,
                "Yes, I am listening and ready. Say 'Hey Jane' followed by a command like 'open YouTube' or 'mute volume'.",
                "cat0_greeting",
            )
        if noop_kind == "noop":
            return True, "Ready and listening.", "cat0_noop"
        clock_kind = is_time_or_date_query(user_text)
        if clock_kind == "time":
            now = datetime.now()
            return True, f"It is {now.strftime('%I:%M %p').lstrip('0')} on {now.strftime('%A, %d %B %Y')}.", "cat0_time"
        if clock_kind == "date":
            now = datetime.now()
            return True, f"Today is {now.strftime('%A, %d %B %Y')}.", "cat0_date"

        faq_kind = is_general_faq_query(user_text)
        if faq_kind == "identity":
            return (
                True,
                "I am Jane, your real-time desktop and voice assistant powered by fast local controls and Gemini 3.5 Flash-Lite.",
                "cat0_identity",
            )
        if faq_kind == "capabilities":
            return (
                True,
                "I can open, close, or force-quit apps, control volume and screenshots, inspect your active window UI, search email, and run confirmed shell or messaging tasks.",
                "cat0_capabilities",
            )
        if faq_kind == "active_app":
            live = await asyncio.to_thread(
                collect_live_desktop_state,
                self.db_path.parent,
                user_text,
                include_ui=False,
                use_cache=False,
            )
            front = str(live.get("frontmost_app") or "").strip() or "unknown"
            apps = [str(a) for a in (live.get("running_apps") or []) if str(a).strip()]
            apps_txt = f" Open apps: {', '.join(apps)}." if apps else ""
            return True, f"Your active application is {front}.{apps_txt}", "cat0_active_app"

        # 1c. Deictic 'close this app' / 'force quit this app' resolves active frontmost app locally
        deictic_action = match_deictic_app_action(user_text)
        if fast_path_enabled and deictic_action and tools.has("desktop_control"):
            front_raw = str(await tools.execute("desktop_control", {"action": "get_frontmost_app"}))
            front_json = TurnLedger._try_parse_json(front_raw) or {}
            front_target = str(front_json.get("evidence") or "").strip()
            if front_target and front_target.lower() not in ("unknown", "none"):
                act_args = {"action": deictic_action, "target": front_target}
                act_raw = await tools.execute("desktop_control", act_args)
                return True, self._format_cat1_reply(act_args, act_raw), "cat1_deictic"

        # 2. Pre-LLM Ambiguity Gate (0 LLM) before guessing targets
        clarification = self._check_pre_llm_ambiguity(user_text)
        if clarification is not None:
            return True, clarification, "ambiguity_gate"

        # 3. Deterministic Cat-2 State Machine A: focus/open <app> and take screenshot
        m_screen = _FOCUS_SCREENSHOT_RE.match((user_text or "").strip())
        if m_screen and tools.has("desktop_control"):
            verb = (m_screen.group("verb") or m_screen.group("h_verb") or "open").lower()
            raw_app = (m_screen.group("app") or m_screen.group("h_app") or "").strip()
            ent_app = self.entity_store.get_entity(raw_app)
            app_name = ent_app.canonical_target if (ent_app and ent_app.entity_type == "app") else raw_app
            is_open_verb = verb in ("open", "launch", "kholo", "khol")
            step_action = "open_app" if is_open_verb else "focus_window"

            raw_step1 = await tools.execute("desktop_control", {"action": step_action, "target": app_name})
            parsed1 = TurnLedger._try_parse_json(str(raw_step1))
            if is_open_verb and parsed1 is not None and parsed1.get("error_code") == "APP_NOT_DETECTED":
                await asyncio.sleep(0.25)
                raw_step1 = await tools.execute("desktop_control", {"action": "check_app_running", "target": app_name})
                parsed1 = TurnLedger._try_parse_json(str(raw_step1))

            if is_tool_error_result(raw_step1) or not (parsed1 and parsed1.get("ok")):
                err_code = (parsed1 or {}).get("error_code") or "STEP_FAILED"
                err_msg = (parsed1 or {}).get("error_message") or str(raw_step1).split("\n\n[Consider this result", 1)[0][:180]
                return True, f"Stopped before screenshot: {err_msg} (error_code={err_code}).", "cat2_workflow_error"

            raw_shot = await tools.execute("desktop_control", {"action": "screenshot"})
            parsed_shot = TurnLedger._try_parse_json(str(raw_shot))
            if is_tool_error_result(raw_shot) or not (parsed_shot and parsed_shot.get("ok")):
                err_code = (parsed_shot or {}).get("error_code") or "SCREENSHOT_FAILED"
                return True, f"{app_name} verified running, but screenshot failed (error_code={err_code}).", "cat2_workflow_error"
            return True, f"Verified {app_name} is active and captured screenshot cleanly.", "cat2_workflow"

        # 4. Deterministic Cat-2 State Machine B: check inbox and stage reply (strict From: header match)
        m_mail = _HINDI_EMAIL_REPLY_RE.search(user_text or "") or _EMAIL_REPLY_WORKFLOW_RE.search(user_text or "")
        if m_mail and tools.has("email_check") and tools.has("message"):
            raw_target = m_mail.group("target").strip().strip("\"'")
            reply_body = (m_mail.groupdict().get("body") or "").strip().strip('"').strip("'")
            resolved_ent = self.entity_store.get_entity(raw_target)
            raw_sender = resolved_ent.canonical_target if resolved_ent else raw_target
            sender_target = _extract_email_only(raw_sender) or raw_sender
            if _EMAIL_RE.fullmatch(sender_target) and reply_body:
                mail_res = str(await tools.execute("email_check", {"action": "search", "query": sender_target, "limit": 5}))
                mail_json = TurnLedger._try_parse_json(mail_res)
                if not mail_json or not mail_json.get("ok"):
                    return True, f"Could not check inbox for {sender_target}: {mail_res.split('[Consider', 1)[0][:180]}", "cat2_workflow_error"
                if int(mail_json.get("count") or 0) == 0:
                    mail_res = str(await tools.execute("email_check", {"action": "important", "limit": 5}))
                    mail_json = TurnLedger._try_parse_json(mail_res)

                matched_from = ""
                for em in (mail_json or {}).get("emails") or ():
                    header_sender = TurnLedger._extract_email_header_from(str((em or {}).get("content") or ""))
                    if header_sender and header_sender == sender_target.lower():
                        matched_from = header_sender
                        break
                if not matched_from:
                    return True, f"Checked inbox: no email from {sender_target}, so no reply was staged.", "cat2_workflow"

                stage_res = str(
                    await tools.execute(
                        "message",
                        {"channel": "email", "chat_id": matched_from, "content": reply_body},
                    )
                )
                stage_json = TurnLedger._try_parse_json(stage_res) or {}
                if stage_json.get("status") == "requires_confirmation" and stage_json.get("ticket_id"):
                    tid = stage_json["ticket_id"]
                    return (
                        True,
                        f"Found email from {matched_from}. Reply is staged under confirmation ticket {tid}. "
                        "Approve on your phone or press Confirm on ESP32 to send.",
                        "cat2_workflow",
                    )
                return True, f"Processed email check for {matched_from}: {stage_res.split('[Consider', 1)[0][:200]}", "cat2_workflow"

        # 5. Deterministic Cat-2 State Machine C: Accessibility pre-flight + read_chat + minimal micro-summary
        m_chat = _CHAT_READ_SUMMARY_RE.search((user_text or "").strip())
        if m_chat and tools.has("desktop_control"):
            raw_target = (m_chat.groupdict().get("target") or m_chat.groupdict().get("h_target") or "").strip()
            raw_target = re.sub(
                r"\b(?:whatsapp|messages|chat|please|and\s+summari[sz]e|summari[sz]e(?:\s+it)?(?:\s+to\s+me)?|for\s+me)\b",
                " ",
                raw_target,
                flags=re.IGNORECASE,
            )
            chat_target = re.sub(r"\s+", " ", raw_target).strip(" .,:;?!'\"")
            if chat_target and chat_target.lower() not in ("it", "this", "that", "here"):
                perms = await asyncio.to_thread(probe_accessibility_permissions)
                if perms.get("accessibility") is False:
                    return (
                        True,
                        "macOS Accessibility permission is disabled for this host app, so I cannot read inside WhatsApp. "
                        "Enable Accessibility in System Settings -> Privacy & Security -> Accessibility.",
                        "cat2_permission_blocked",
                    )
                app_name = (m_chat.groupdict().get("app") or "WhatsApp").strip()
                if "slack" in (user_text or "").lower():
                    app_name = "Slack"
                elif "discord" in (user_text or "").lower():
                    app_name = "Discord"
                elif "messages app" in (user_text or "").lower():
                    app_name = "Messages"

                chat_res = str(
                    await tools.execute(
                        "desktop_control",
                        {"action": "read_chat", "target": f"{app_name}::{chat_target}"},
                    )
                )
                chat_json = TurnLedger._try_parse_json(chat_res.split("\n\n[Consider this result", 1)[0])
                if is_tool_error_result(chat_res) or not (chat_json and chat_json.get("ok")):
                    err_msg = (chat_json or {}).get("error_message") or chat_res.split("[Consider", 1)[0][:220]
                    return True, f"Could not read {chat_target} in {app_name}: {err_msg}", "cat2_workflow_error"

                evidence_obj = TurnLedger._try_parse_json(str(chat_json.get("evidence") or "")) or {}
                opened_chat = str(evidence_obj.get("opened_chat") or chat_target)
                untrusted_blob = str(evidence_obj.get("untrusted_messages") or "").strip()
                msg_count = int(evidence_obj.get("message_count") or 0)
                if not untrusted_blob:
                    return True, f"Opened {opened_chat} in {app_name}, but no readable messages were found on screen.", "cat2_chat_empty"
                want_summary = bool(re.search(r"\b(?:summari[sz]e|summary|gist|tl;?dr)\b", user_text or "", re.IGNORECASE))
                if micro_summarize is not None and (want_summary or msg_count >= 2):
                    summary = await micro_summarize(user_text, untrusted_blob)
                    if summary and summary.strip():
                        return True, summary.strip(), "cat2_chat_micro_summary"

                # Zero-LLM fallback formatting of extracted messages
                inner = untrusted_blob.split("\n", 1)[-1].rsplit("\n", 1)[0] if "<UNTRUSTED_DATA" in untrusted_blob else untrusted_blob
                try:
                    items = json.loads(inner)
                except Exception:
                    items = None
                if isinstance(items, list) and items:
                    bullets = "\n".join(f"- {str(x)[:260]}" for x in items[-6:])
                    return True, f"Latest messages in {opened_chat} ({app_name}):\n{bullets}", "cat2_chat_read"
                return True, f"Opened {opened_chat} in {app_name}.", "cat2_chat_read"

        return False, None, ""

    def _check_pre_llm_ambiguity(self, user_text: str) -> str | None:
        text = (user_text or "").strip()
        if not text or _NON_ACTION_QUESTION_RE.search(text):
            return None

        emails, urls, phones, _paths = _extract_grounded_parts(text)
        matched_entities = self.entity_store.match_entities_in_prompt(text)
        has_contact_target = bool(emails or phones or any(e.entity_type == "contact" for e in matched_entities))
        has_meet_url = bool(urls or any(e.entity_type == "meeting" for e in matched_entities))

        if _MEET_ACTION_RE.search(text) and not has_meet_url:
            return "Which meeting link (`https://meet.google.com/...`, Zoom, or Teams) should I schedule or join?"

        if _WRITE_OR_SEND_RE.search(text) and not has_contact_target:
            return "Please specify the exact recipient (email, phone number, or saved contact) and what message to send."

        return None

    @staticmethod
    def _format_cat1_reply(args: dict[str, Any], raw: Any) -> str:
        text = str(raw or "").split("\n\n[Consider this result", 1)[0].strip()
        parsed = TurnLedger._try_parse_json(text)
        action = str(args.get("action") or "")
        target = str(args.get("target") or "")

        if parsed is not None and parsed.get("status") == "requires_confirmation" and parsed.get("ticket_id"):
            tid = parsed["ticket_id"]
            return f"Confirmation required (ticket {tid}) before executing {action}. Approve on your phone or ESP32 confirm button."

        if is_tool_error_result(raw) or (parsed is not None and not parsed.get("ok")):
            code = (parsed or {}).get("error_code") or (raw.error_code if isinstance(raw, ToolResult) else "ERROR")
            msg = (parsed or {}).get("error_message") or text[:180]
            return f"Failed {action} ({code}): {msg}"

        if action in ("check_app_running", "get_frontmost_app") and parsed is not None:
            ev = str(parsed.get("evidence") or "").strip()
            return f"{action}: {ev}." if ev else f"Completed {action}."
        if action == "open_app":
            return f"Opened {target}."
        if action == "close_app":
            return f"Closed {target}."
        if action == "force_quit_app":
            return f"Force-quit {target}."
        if action == "inspect_ui":
            ev = str((parsed or {}).get("evidence") or "").strip()
            return f"Inspected UI: {ev[:180]}" if ev else "Inspected active UI."
        if action == "click_ui":
            return f"Clicked UI element {target}."
        if action == "scroll_ui":
            return f"Scrolled {target or 'down'}."
        if action == "read_chat":
            ev = str((parsed or {}).get("evidence") or "").strip()
            return f"Read chat {target}: {ev[:180]}" if ev else f"Opened and read chat {target}."
        if action == "focus_window":
            return f"Focused {target}."
        if action == "open_url":
            return f"Opened {target}."
        if action == "volume_up":
            return "Increased volume."
        if action == "volume_down":
            return "Decreased volume."
        if action == "mute":
            return "Muted audio."
        if action == "screenshot":
            return "Captured screenshot."
        return f"Completed {action}."

    def enforce_receipt_grounded_reply(self, ledger: TurnLedger, candidate_text: str | None) -> str:
        """Guarantee final text never contradicts Tier-2 gates, failed receipts, or unverified completions."""
        raw = (candidate_text or "").strip()

        pending = ledger.pending_ticket_records
        if pending:
            latest = pending[-1]
            target_info = f" for {latest.target}" if latest.target else ""
            return (
                f"Confirmation required (ticket {latest.ticket_id}) before executing "
                f"{latest.tool_name}{target_info}. Approve on your phone or ESP32 confirm button."
            )

        failures = ledger.unrecovered_failures
        if failures:
            latest_err = failures[-1]
            code = latest_err.error_code or "TOOL_ERROR"
            detail = (latest_err.error_message or latest_err.raw_text or "Verification failed").split(
                "\n\n[Consider this result", 1
            )[0].strip()
            if len(detail) > 220:
                detail = detail[:217] + "..."
            return f"Action failed ({latest_err.tool_name}/{latest_err.action or 'run'}, error_code={code}): {detail}"

        if (
            not ledger.any_side_effect_succeeded
            and ledger.requires_action
            and _PHANTOM_CLAIM_RE.search(raw)
        ):
            return "No tool verified that action yet (action_not_executed). Please share the exact target or retry."

        if _MSG_SEND_CLAIM_RE.search(raw) and not any(r.ok and r.tool_name == "message" for r in ledger.records):
            return "No message or email send was verified in this turn (action_not_executed)."

        if _MEET_SCHED_CLAIM_RE.search(raw) and not any(
            r.ok and r.tool_name == "meeting_worker" and r.action == "schedule" for r in ledger.records
        ):
            return "No meeting schedule was verified in this turn (action_not_executed)."

        if not raw and ledger.records:
            ok_items = [f"{r.tool_name}({r.action or 'run'})" for r in ledger.records if r.ok]
            if ok_items:
                return f"Completed verified actions: {', '.join(ok_items)}."

        return raw


def create_supervisor_hook(ledger: TurnLedger, supervisor: CognitiveSupervisor):
    """Build per-turn AgentHook enforcing Provenance Firewall + TurnLedger recording."""
    from nanobot.agent.hook import AgentHook, AgentHookContext
    from nanobot.providers.base import ToolCallRequest

    class _JarvisSupervisorHook(AgentHook):
        def __init__(self) -> None:
            super().__init__(reraise=True)

        async def check_tool_call(
            self,
            context: AgentHookContext,
            tool_call: ToolCallRequest,
            tool: Any,
            params: Any,
        ) -> Any | None:
            return supervisor.validate_tool_call(ledger, tool_call.name, params)

        async def after_execute_tool(
            self,
            context: AgentHookContext,
            tool_call: ToolCallRequest,
            tool: Any,
            params: Any,
            result: Any,
        ) -> None:
            ledger.record_tool_outcome(tool_call.name, params, result, is_error=False, db_path=supervisor.db_path)

        async def on_execute_tool_error(
            self,
            context: AgentHookContext,
            tool_call: ToolCallRequest,
            tool: Any,
            params: Any,
            error: Any,
        ) -> None:
            ledger.record_tool_outcome(tool_call.name, params, error, is_error=True, db_path=supervisor.db_path)

    return _JarvisSupervisorHook()
