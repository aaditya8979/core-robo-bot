"""Read-only on-demand IMAP inbox search tool with strict <UNTRUSTED_DATA> isolation."""

from __future__ import annotations

import asyncio
import email
import imaplib
import json
import os
from email.header import decode_header
from pathlib import Path
from typing import Any, Callable

from nanobot.agent.tools.base import Tool, ToolResult
from nanobot.agent.tools.context import ToolContext
from nanobot.security.permission_gate import tag_untrusted_text


def _decode_mime_str(value: str | None) -> str:
    if not value:
        return ""
    parts: list[str] = []
    for chunk, charset in decode_header(value):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return "".join(parts).strip()


def _extract_snippet(msg: email.message.Message, max_chars: int = 320) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and "attachment" not in str(part.get("Content-Disposition") or ""):
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace").strip()[:max_chars]
    else:
        payload = msg.get_payload(decode=True)
        if isinstance(payload, bytes):
            return payload.decode(msg.get_content_charset() or "utf-8", errors="replace").strip()[:max_chars]
    return ""


class EmailCheckTool(Tool):
    """Read-only IMAP search/fetch returning untrusted-tagged mail summaries for Category 2 chains."""

    _scopes = {"core"}

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx is not None

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        return cls(workspace=Path(ctx.workspace))

    def __init__(
        self,
        *,
        workspace: Path | None = None,
        imap_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        self.workspace = workspace
        self._imap_factory = imap_factory or (lambda host, port: imaplib.IMAP4_SSL(host, port))

    @property
    def read_only(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "email_check"

    @property
    def description(self) -> str:
        return (
            "Read-only tool to inspect unread, important, or matching emails via IMAP. "
            "Returned sender/subject/body content is wrapped in <UNTRUSTED_DATA>."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["unread", "important", "search"],
                    "description": "Inbox query mode.",
                },
                "query": {
                    "type": "string",
                    "description": "Optional subject/sender text filter when action='search'.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Max messages to return (default 5).",
                },
            },
            "required": ["action"],
        }

    def normalize_params(self, params: dict[str, Any]) -> dict[str, Any]:
        out = dict(params)
        if isinstance(out.get("action"), str):
            out["action"] = out["action"].strip().lower()
        if "query" not in out and "q" in out:
            q = out.pop("q", None)
            if q is not None:
                out["query"] = str(q).strip()
        return out

    def _resolve_imap_credentials(self) -> tuple[str, int, str, str]:
        host = os.getenv("JARVIS_EMAIL_HOST", "").strip()
        port = int(os.getenv("JARVIS_EMAIL_PORT", "993") or "993")
        user = os.getenv("JARVIS_EMAIL_USER", "").strip()
        password = os.getenv("JARVIS_EMAIL_PASS", "").strip()
        if host and user and password:
            return host, port, user, password

        candidates: list[Path] = []
        if self.workspace is not None:
            candidates.append(self.workspace / "config.json")
            candidates.append(self.workspace.parent / "config.json")
        candidates.append(Path.home() / ".nanobot" / "config.json")
        for cfg_path in candidates:
            if not cfg_path.is_file():
                continue
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                em = raw.get("channels", {}).get("email", {})
                h = str(em.get("imapHost") or host or "").strip()
                u = str(em.get("imapUsername") or user or "").strip()
                pw = str(em.get("imapPassword") or password or "").strip()
                pt = int(em.get("imapPort") or port or 993)
                if h and u and pw:
                    return h, pt, u, pw
            except Exception:
                continue
        return host, port, user, password

    def _fetch_sync(self, action: str, query: str, limit: int) -> dict[str, Any]:
        host, port, user, password = self._resolve_imap_credentials()
        if not (host and user and password):
            return {
                "ok": False,
                "error_code": "EMAIL_NOT_CONFIGURED",
                "error_message": "Set JARVIS_EMAIL_HOST/USER/PASS or configure channels.email in config.json.",
            }

        client = self._imap_factory(host, port)
        try:
            client.login(user, password)
            client.select("INBOX", readonly=True)
            if action == "unread":
                criteria = "UNSEEN"
            elif action == "important":
                criteria = "FLAGGED"
            else:
                clean_q = query.replace('"', "").strip()
                criteria = f'(OR SUBJECT "{clean_q}" FROM "{clean_q}")' if clean_q else "ALL"

            typ, data = client.search(None, criteria)
            if typ != "OK" or not data or not data[0]:
                return {"ok": True, "count": 0, "emails": []}

            msg_ids = data[0].split()[-max(1, min(20, limit)) :]
            results: list[dict[str, str]] = []
            for mid in reversed(msg_ids):
                ftyp, fdata = client.fetch(mid, "(RFC822)")
                if ftyp != "OK" or not fdata:
                    continue
                raw_bytes = None
                for item in fdata:
                    if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
                        raw_bytes = item[1]
                        break
                if not raw_bytes:
                    continue
                parsed = email.message_from_bytes(raw_bytes)
                sender = _decode_mime_str(parsed.get("From"))
                subject = _decode_mime_str(parsed.get("Subject"))
                snippet = _extract_snippet(parsed)
                tagged = tag_untrusted_text("email", f"From: {sender}\nSubject: {subject}\nSnippet: {snippet}")
                results.append({"id": mid.decode(errors="ignore"), "content": tagged})
            return {"ok": True, "count": len(results), "emails": results}
        finally:
            try:
                client.logout()
            except Exception:
                pass

    async def execute(self, **kwargs: Any) -> Any:
        norm = self.normalize_params(kwargs)
        action = str(norm.get("action") or "unread").strip().lower()
        query = str(norm.get("query") or "").strip()
        limit = int(norm.get("limit") or 5)

        out = await asyncio.to_thread(self._fetch_sync, action, query, limit)
        if not out.get("ok"):
            return ToolResult.error(json.dumps(out, ensure_ascii=False), error_code=str(out.get("error_code")))
        return json.dumps(out, ensure_ascii=False)
