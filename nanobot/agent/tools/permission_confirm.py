"""Tool interface to inspect or resolve pending Tier-2 PermissionGate tickets from real user input."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nanobot.agent.tools.base import Tool, ToolResult
from nanobot.agent.tools.context import BACKGROUND_CHECK_META, RequestContext, ToolContext
from nanobot.security.permission_gate import PermissionGate


class PermissionConfirmTool(Tool):
    """Inspect pending Tier-2 challenge tickets or apply a direct user confirmation."""

    _scopes = {"core"}

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx is not None

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        return cls(PermissionGate(Path(ctx.workspace) / "jarvis_state.db"))

    def __init__(self, permission_gate: PermissionGate) -> None:
        self.permission_gate = permission_gate
        self._req_ctx: RequestContext | None = None

    def set_context(self, ctx: RequestContext) -> None:
        self._req_ctx = ctx

    def normalize_params(self, params: dict[str, Any]) -> dict[str, Any]:
        out = dict(params)
        if "ticket_id" not in out:
            for alias in ("ticket", "id", "code"):
                val = out.pop(alias, None)
                if val is not None and str(val).strip():
                    out["ticket_id"] = str(val).strip()
                    break
        if isinstance(out.get("action"), str):
            out["action"] = out["action"].strip().lower()
        return out

    @property
    def name(self) -> str:
        return "permission_confirm"

    @property
    def description(self) -> str:
        return "List pending Tier-2 action tickets or approve/reject a ticket only after explicit direct user approval."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "inspect", "approve", "reject"]},
                "ticket_id": {"type": "string", "description": "6-char confirmation ticket ID."},
            },
            "required": ["action"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        action = str(kwargs.get("action") or "list").strip().lower()
        if action == "list":
            pending = self.permission_gate.list_pending()
            return json.dumps({"count": len(pending), "pending": pending}, ensure_ascii=False)
        if action == "inspect":
            ticket_id = str(kwargs.get("ticket_id") or "").strip()
            if not ticket_id:
                return ToolResult.error("ticket_id is required for inspect.", error_code="MISSING_TICKET")
            ticket = self.permission_gate.get_ticket(ticket_id)
            if not ticket:
                return ToolResult.error(f"Ticket {ticket_id!r} not found.", error_code="TICKET_NOT_FOUND")
            return json.dumps(ticket, ensure_ascii=False)

        if self._req_ctx is not None:
            if self._req_ctx.channel == "system" or self._req_ctx.metadata.get(BACKGROUND_CHECK_META):
                return ToolResult.error(
                    "Tickets can only be resolved from direct user input channels, never background system turns.",
                    error_code="UNTRUSTED_APPROVAL_SOURCE",
                )

        ticket_id = str(kwargs.get("ticket_id") or "").strip()
        if not ticket_id:
            return ToolResult.error("ticket_id is required to approve or reject.", error_code="MISSING_TICKET")

        source = f"user_channel:{self._req_ctx.channel if self._req_ctx else 'cli'}"
        resolved = self.permission_gate.resolve_ticket(
            ticket_id,
            verifier_source=source,
            approved=(action == "approve"),
        )
        return json.dumps({"ticket_id": ticket_id.upper(), "resolved": resolved, "action": action})
