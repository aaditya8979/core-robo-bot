"""Deterministic, non-LLM permission broker and challenge-ticket store."""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable


class RiskTier(str, Enum):
    TIER_0_READ = "tier_0_read"
    TIER_1_LOCAL_REVERSIBLE = "tier_1_local_reversible"
    TIER_2_EXTERNAL_CONFIRM = "tier_2_external_confirm"
    TIER_3_HARD_DENY = "tier_3_hard_deny"


class GateStatus(str, Enum):
    ALLOWED = "allowed"
    REQUIRES_CONFIRMATION = "requires_confirmation"
    DENIED = "denied"


@dataclass(frozen=True)
class GateDecision:
    status: GateStatus
    tier: RiskTier
    reason: str
    ticket_id: str | None = None
    expires_at: float | None = None


ALLOWED_APPS: frozenset[str] = frozenset({
    "youtube",
    "whatsapp",
    "gmail",
    "camera",
    "chrome",
    "google chrome",
    "edge",
    "microsoft edge",
    "browser",
    "safari",
    "finder",
    "explorer",
    "files",
    "terminal",
    "powershell",
    "cmd",
    "notes",
    "notepad",
    "spotify",
    "visual studio code",
    "vs code",
    "vscode",
    "code",
    "calculator",
    "calendar",
    "messages",
    "slack",
    "discord",
    "zoom",
    "microsoft teams",
    "teams",
    "notion",
    "obsidian",
    "postman",
    "iterm",
    "warp",
    "vlc",
    "settings",
})

ALLOWED_SYSTEM_ACTIONS: frozenset[str] = frozenset({
    "open_app",
    "close_app",
    "force_quit_app",
    "open_url",
    "focus_window",
    "type_text",
    "volume_up",
    "volume_down",
    "mute",
    "screenshot",
    "check_app_running",
    "get_frontmost_app",
    "inspect_ui",
    "click_ui",
    "scroll_ui",
    "read_chat",
})

_RISKY_CLICK_RE = re.compile(
    r"(?:\b(?:send|approve|confirm|delete|erase|remove|pay|transfer|purchase|submit|allow|grant|uninstall)\b|"
    r"^\s*\d+\s*,\s*\d+\s*$)",
    re.IGNORECASE,
)

BLOCKED_SHELL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-rf\b", re.IGNORECASE),
    re.compile(r"\bsudo\b", re.IGNORECASE),
    re.compile(r"\bmkfs\b", re.IGNORECASE),
    re.compile(r"\bdd\s+if=", re.IGNORECASE),
    re.compile(r"(?:^|\s)/(?:etc|System|Library/Keychains|\.ssh)/"),
    re.compile(r"curl\s+[^|]+\|\s*(?:sh|bash)", re.IGNORECASE),
    re.compile(r"base64\s+(?:-d|--decode)[^|]*\|\s*(?:sh|bash)", re.IGNORECASE),
    re.compile(r":\(\)\s*\{\s*:\|\s*:&\s*\};:"),
    re.compile(r"\bchmod\s+-R\s+777\s+/"),
    re.compile(r"\bchown\s+-R\s+"),
    re.compile(r">\s*/dev/(?:sd[a-z]|disk[0-9]|nvme[0-9])"),
    re.compile(r"\bformat\s+[a-zA-Z]:"),
    re.compile(r"\bdel\s+/[fqs].*[a-zA-Z]:\\", re.IGNORECASE),
    re.compile(r"\b(?:rd|rmdir)\s+/s\s+/q\s+[a-zA-Z]:\\", re.IGNORECASE),
    re.compile(r"\breg\s+delete\s+hklm", re.IGNORECASE),
    re.compile(r"\bbcdedit\b", re.IGNORECASE),
    re.compile(r"powershell(?:\.exe)?\s+.*(?:-e|-enc|-encodedcommand)\s+", re.IGNORECASE),
)

DEFAULT_TOOL_TIERS: dict[str, RiskTier] = {
    "read_file": RiskTier.TIER_0_READ,
    "list_dir": RiskTier.TIER_0_READ,
    "web_search": RiskTier.TIER_0_READ,
    "web_fetch": RiskTier.TIER_0_READ,
    "list_exec_sessions": RiskTier.TIER_0_READ,
    "desktop_control": RiskTier.TIER_1_LOCAL_REVERSIBLE,
    "meeting_worker": RiskTier.TIER_2_EXTERNAL_CONFIRM,
    "message": RiskTier.TIER_2_EXTERNAL_CONFIRM,
    "email_send": RiskTier.TIER_2_EXTERNAL_CONFIRM,
    "whatsapp_send": RiskTier.TIER_2_EXTERNAL_CONFIRM,
}

DEFAULT_TICKET_TTL_SEC = 600.0


def tag_untrusted_text(source: str, content: str) -> str:
    """Wrap external data so downstream prompts clearly separate data from user intent."""
    safe_source = re.sub(r"[^a-zA-Z0-9_.:-]", "_", source)[:64] or "external"
    return f"<UNTRUSTED_DATA source={safe_source}>\n{content}\n</UNTRUSTED_DATA>"


class PermissionGate:
    """Non-LLM SQLite-backed policy broker enforcing tiered confirmation gates."""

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
                CREATE TABLE IF NOT EXISTS pending_confirmations (
                    ticket_id TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    action_summary TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    resolved_by TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS permission_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    tool_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    ticket_id TEXT
                )
                """
            )

    _APP_ALIAS_MAP: dict[str, str] = {
        "photo booth": "camera",
        "iterm2": "iterm",
        "system preferences": "settings",
        "system settings": "settings",
        "zoom.us": "zoom",
        "cisco packet tracer 9.0.1": "cisco packet tracer",
    }

    @classmethod
    def _normalize_app_target(cls, raw: str) -> str:
        name = str(raw or "").strip().lower().rstrip("/")
        if "/" in name or "\\" in name:
            name = Path(name).name.lower()
        if name.endswith(".app"):
            name = name[:-4].strip()
        return cls._APP_ALIAS_MAP.get(name, name)

    def classify_tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        extra_allowed_apps: Iterable[str] | None = None,
    ) -> tuple[RiskTier, str | None]:
        params = args or {}
        if tool_name in ("exec", "exec_session", "shell"):
            cmd = str(params.get("command") or "")
            for pattern in BLOCKED_SHELL_PATTERNS:
                if pattern.search(cmd):
                    return RiskTier.TIER_3_HARD_DENY, "Blocked destructive or privileged shell pattern."
            return RiskTier.TIER_2_EXTERNAL_CONFIRM, None

        if tool_name == "desktop_control":
            action = str(params.get("action") or "").strip().lower()
            if action not in ALLOWED_SYSTEM_ACTIONS:
                return RiskTier.TIER_3_HARD_DENY, f"Unsupported desktop_control action: {action!r}"
            if action in ("check_app_running", "get_frontmost_app", "screenshot", "inspect_ui"):
                return RiskTier.TIER_0_READ, None
            if action == "read_chat":
                raw_target = str(params.get("target") or "").strip()
                app_part = raw_target.split("::", 1)[0].strip() if "::" in raw_target else "whatsapp"
                app = self._normalize_app_target(app_part)
                allowed = ALLOWED_APPS | {
                    self._normalize_app_target(str(a)) for a in (extra_allowed_apps or ()) if str(a).strip()
                }
                if app and app not in allowed:
                    return RiskTier.TIER_3_HARD_DENY, f"App {app!r} is not in ALLOWED_APPS."
                return RiskTier.TIER_0_READ, None
            if action == "click_ui":
                raw_target = str(params.get("target") or "").strip()
                app_part, _, label_part = raw_target.partition("::")
                if "::" in raw_target and app_part.strip():
                    app = self._normalize_app_target(app_part)
                    allowed = ALLOWED_APPS | {
                        self._normalize_app_target(str(a)) for a in (extra_allowed_apps or ()) if str(a).strip()
                    }
                    if app not in allowed:
                        return RiskTier.TIER_3_HARD_DENY, f"App {app!r} is not in ALLOWED_APPS."
                    elem_label = label_part.strip()
                else:
                    elem_label = raw_target
                if _RISKY_CLICK_RE.search(elem_label):
                    return RiskTier.TIER_2_EXTERNAL_CONFIRM, None
                return RiskTier.TIER_1_LOCAL_REVERSIBLE, None
            if action in ("open_app", "focus_window", "close_app", "force_quit_app"):
                app = self._normalize_app_target(str(params.get("target") or ""))
                allowed = ALLOWED_APPS | {
                    self._normalize_app_target(str(a)) for a in (extra_allowed_apps or ()) if str(a).strip()
                }
                if app and app not in allowed:
                    return RiskTier.TIER_3_HARD_DENY, f"App {app!r} is not in ALLOWED_APPS."
            if action == "open_url":
                url = str(params.get("target") or "").strip().lower()
                if not (url.startswith("https://") or url.startswith("http://")):
                    return RiskTier.TIER_3_HARD_DENY, "Only http:// and https:// URLs are allowed."
            if action == "type_text":
                # Typing with Enter OR embedded newlines can execute unintended submissions/commands
                target_txt = str(params.get("target") or "")
                if bool(params.get("press_enter", False)) or "\n" in target_txt or "\r" in target_txt:
                    return RiskTier.TIER_2_EXTERNAL_CONFIRM, None
            return RiskTier.TIER_1_LOCAL_REVERSIBLE, None

        if tool_name == "meeting_worker":
            job_action = str(params.get("action") or "schedule").strip().lower()
            if job_action in ("status", "list"):
                return RiskTier.TIER_0_READ, None
            return RiskTier.TIER_2_EXTERNAL_CONFIRM, None

        return DEFAULT_TOOL_TIERS.get(tool_name, RiskTier.TIER_1_LOCAL_REVERSIBLE), None

    def evaluate(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        channel: str = "local",
        chat_id: str = "default",
        action_summary: str = "",
        ticket_id: str | None = None,
        from_untrusted_data: bool = False,
        ttl_seconds: float = DEFAULT_TICKET_TTL_SEC,
        extra_allowed_apps: Iterable[str] | None = None,
    ) -> GateDecision:
        """Evaluate execution policy independently of LLM text generation."""
        tier, deny_reason = self.classify_tool(tool_name, args, extra_allowed_apps=extra_allowed_apps)
        if tier is RiskTier.TIER_3_HARD_DENY:
            self._audit(tool_name, tier, GateStatus.DENIED, deny_reason or "Denied", channel, chat_id, None)
            return GateDecision(status=GateStatus.DENIED, tier=tier, reason=deny_reason or "Denied")

        if from_untrusted_data and tier in (RiskTier.TIER_1_LOCAL_REVERSIBLE, RiskTier.TIER_2_EXTERNAL_CONFIRM):
            tier = RiskTier.TIER_2_EXTERNAL_CONFIRM

        if tier in (RiskTier.TIER_0_READ, RiskTier.TIER_1_LOCAL_REVERSIBLE):
            self._audit(tool_name, tier, GateStatus.ALLOWED, "Allowlisted low-risk action", channel, chat_id, None)
            return GateDecision(status=GateStatus.ALLOWED, tier=tier, reason="Allowed by deterministic policy.")

        # TIER_2 requires an explicit external approval ticket resolved by non-LLM input
        now = time.time()
        if ticket_id:
            approved = self._consume_approved_ticket(ticket_id, tool_name, now, args=args)
            if approved:
                self._audit(tool_name, tier, GateStatus.ALLOWED, "Confirmed via external ticket", channel, chat_id, ticket_id)
                return GateDecision(
                    status=GateStatus.ALLOWED,
                    tier=tier,
                    reason="Approved by verified external confirmation.",
                    ticket_id=ticket_id,
                )

        new_ticket = secrets.token_hex(3).upper()
        expires_at = now + max(10.0, ttl_seconds)
        summary = action_summary or f"{tool_name}({json.dumps(args, ensure_ascii=False)[:180]})"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pending_confirmations (
                    ticket_id, tool_name, action_summary, args_json,
                    channel, chat_id, created_at, expires_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (
                    new_ticket,
                    tool_name,
                    summary,
                    json.dumps(args, ensure_ascii=False, sort_keys=True),
                    channel,
                    chat_id,
                    now,
                    expires_at,
                ),
            )
        reason = (
            f"External confirmation required before executing {tool_name}. "
            f"Approve ticket {new_ticket} via phone button, ESP32 button, or fresh user confirmation."
        )
        self._audit(tool_name, tier, GateStatus.REQUIRES_CONFIRMATION, reason, channel, chat_id, new_ticket)
        return GateDecision(
            status=GateStatus.REQUIRES_CONFIRMATION,
            tier=tier,
            reason=reason,
            ticket_id=new_ticket,
            expires_at=expires_at,
        )

    def resolve_ticket(
        self,
        ticket_id: str,
        *,
        verifier_source: str,
        approved: bool = True,
    ) -> bool:
        """Resolve a pending confirmation strictly from non-LLM user/hardware input."""
        clean_id = ticket_id.strip().upper()
        now = time.time()
        target_status = "approved" if approved else "rejected"
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE pending_confirmations
                SET status = ?, resolved_by = ?
                WHERE ticket_id = ? AND status = 'pending' AND expires_at >= ?
                """,
                (target_status, verifier_source, clean_id, now),
            )
            return cur.rowcount > 0

    def revoke_ticket(self, ticket_id: str, *, reason: str = "revoked") -> bool:
        """Revoke an approved or pending confirmation ticket before use."""
        clean_id = ticket_id.strip().upper()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE pending_confirmations
                SET status = 'revoked', resolved_by = ?
                WHERE ticket_id = ? AND status IN ('pending', 'approved')
                """,
                (reason[:64], clean_id),
            )
            return cur.rowcount > 0

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        """Inspect a confirmation ticket record by ID."""
        clean_id = ticket_id.strip().upper()
        if not clean_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_confirmations WHERE ticket_id = ?",
                (clean_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def purge_expired_tickets(self, *, now: float | None = None) -> int:
        """Mark expired still-pending tickets as 'expired' and return count."""
        cutoff = time.time() if now is None else now
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE pending_confirmations
                SET status = 'expired'
                WHERE status = 'pending' AND expires_at < ?
                """,
                (cutoff,),
            )
            return cur.rowcount

    def list_pending(self) -> list[dict[str, Any]]:
        now = time.time()
        self.purge_expired_tickets(now=now)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ticket_id, tool_name, action_summary, channel, chat_id, expires_at
                FROM pending_confirmations
                WHERE status = 'pending' AND expires_at >= ?
                ORDER BY created_at DESC
                """,
                (now,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _consume_approved_ticket(
        self,
        ticket_id: str,
        tool_name: str,
        now: float,
        *,
        args: dict[str, Any] | None = None,
    ) -> bool:
        clean_id = ticket_id.strip().upper()
        expected_args = json.dumps(args or {}, ensure_ascii=False, sort_keys=True)
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE pending_confirmations
                SET status = 'consumed'
                WHERE ticket_id = ?
                  AND tool_name = ?
                  AND args_json = ?
                  AND status = 'approved'
                  AND expires_at >= ?
                """,
                (clean_id, tool_name, expected_args, now),
            )
            return cur.rowcount > 0

    def _audit(
        self,
        tool_name: str,
        tier: RiskTier,
        status: GateStatus,
        reason: str,
        channel: str,
        chat_id: str,
        ticket_id: str | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO permission_audit (ts, tool_name, tier, status, reason, channel, chat_id, ticket_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), tool_name, tier.value, status.value, reason, channel, chat_id, ticket_id),
            )

    def list_audit(self, *, limit: int = 25, status_filter: str | None = None) -> list[dict[str, Any]]:
        """Return recent permission audit decisions, optionally filtered by GateStatus value."""
        with self._connect() as conn:
            if status_filter:
                rows = conn.execute(
                    """
                    SELECT ts, tool_name, tier, status, reason, channel, chat_id, ticket_id
                    FROM permission_audit
                    WHERE status = ?
                    ORDER BY ts DESC
                    LIMIT ?
                    """,
                    (status_filter.strip().lower(), max(1, limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ts, tool_name, tier, status, reason, channel, chat_id, ticket_id
                    FROM permission_audit
                    ORDER BY ts DESC
                    LIMIT ?
                    """,
                    (max(1, limit),),
                ).fetchall()
        return [dict(r) for r in rows]
