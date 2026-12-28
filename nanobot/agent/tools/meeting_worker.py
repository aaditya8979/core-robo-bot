"""Category 3 autonomous meeting attendance & note summarization dispatcher tool."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from nanobot.agent.tools.base import Tool, ToolResult
from nanobot.agent.tools.context import RequestContext, ToolContext
from nanobot.jarvis.meeting_worker import MeetingWorkerQueue, validate_meeting_url
from nanobot.security.permission_gate import GateStatus, PermissionGate


class MeetingWorkerTool(Tool):
    """Dispatch or check asynchronous Category 3 online meeting attendance jobs."""

    _scopes = {"core"}

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx is not None

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        db_path = Path(ctx.workspace) / "jarvis_state.db"
        return cls(
            queue=MeetingWorkerQueue(db_path),
            permission_gate=PermissionGate(db_path),
        )

    def __init__(
        self,
        *,
        queue: MeetingWorkerQueue,
        permission_gate: PermissionGate | None = None,
    ) -> None:
        self.queue = queue
        self.permission_gate = permission_gate or PermissionGate(queue.db_path)
        self._req_ctx: RequestContext | None = None

    def set_context(self, ctx: RequestContext) -> None:
        self._req_ctx = ctx

    def normalize_params(self, params: dict[str, Any]) -> dict[str, Any]:
        out = dict(params)
        if "meet_url" not in out:
            for alias in ("url", "meeting_url", "link"):
                val = out.pop(alias, None)
                if val is not None and str(val).strip():
                    out["meet_url"] = str(val).strip()
                    break
        if "scheduled_time" not in out:
            for alias in ("time", "schedule_time", "at"):
                val = out.pop(alias, None)
                if val is not None and str(val).strip():
                    out["scheduled_time"] = str(val).strip()
                    break
        if "job_id" not in out and "job" in out:
            val = out.pop("job", None)
            if val is not None:
                out["job_id"] = str(val).strip()
        if "ticket_id" not in out and "ticket" in out:
            val = out.pop("ticket", None)
            if val is not None:
                out["ticket_id"] = str(val).strip()
        if isinstance(out.get("action"), str):
            out["action"] = out["action"].strip().lower()
        return out

    @property
    def name(self) -> str:
        return "meeting_worker"

    @property
    def description(self) -> str:
        return (
            "Schedule an autonomous background worker to join a Google Meet/Zoom/Teams call, "
            "transcribe audio, summarize key notes, and send them back to the user, or check job status."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["schedule", "status", "list", "stats", "cancel"]},
                "meet_url": {"type": "string", "description": "HTTPS Google Meet/Zoom/Teams URL."},
                "scheduled_time": {"type": "string", "description": "ISO time or 'now'."},
                "deliver_to": {"type": "string", "description": "Target channel/destination (phone/email/telegram)."},
                "job_id": {"type": "string", "description": "Existing job_id when action='status' or 'cancel'."},
                "active_only": {"type": "boolean", "description": "When action='list', return only scheduled/running jobs."},
                "ticket_id": {"type": "string", "description": "Approved PermissionGate ticket_id for scheduling."},
            },
            "required": ["action"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        action = str(kwargs.get("action") or "list").strip().lower()
        if action == "list":
            jobs = self.queue.list_active_jobs() if kwargs.get("active_only") else self.queue.list_jobs()
            return json.dumps({"jobs": jobs}, ensure_ascii=False)
        if action == "stats":
            return json.dumps(self.queue.stats(), ensure_ascii=False)
        if action == "cancel":
            job_id = str(kwargs.get("job_id") or "").strip()
            if not job_id:
                return ToolResult.error("job_id is required to cancel a meeting job.", error_code="MISSING_JOB_ID")
            cancelled = self.queue.cancel_job(job_id)
            return json.dumps({"job_id": job_id, "cancelled": cancelled}, ensure_ascii=False)
        if action == "status":
            job_id = str(kwargs.get("job_id") or "").strip()
            job = self.queue.get_job(job_id) if job_id else None
            if not job:
                return ToolResult.error(f"Meeting job {job_id!r} not found.", error_code="JOB_NOT_FOUND")
            return json.dumps(job, ensure_ascii=False)

        meet_url = str(kwargs.get("meet_url") or "").strip()
        url_err = validate_meeting_url(meet_url)
        if url_err:
            return ToolResult.error(url_err, error_code="INVALID_MEETING_URL")
        scheduled_time = str(kwargs.get("scheduled_time") or "now").strip()
        deliver_to = str(kwargs.get("deliver_to") or "phone").strip()
        ticket_id = kwargs.get("ticket_id")

        channel = self._req_ctx.channel if self._req_ctx else "local"
        chat_id = self._req_ctx.chat_id if self._req_ctx else "default"
        decision = self.permission_gate.evaluate(
            tool_name=self.name,
            args={"action": "schedule", "meet_url": meet_url, "scheduled_time": scheduled_time, "deliver_to": deliver_to},
            channel=channel,
            chat_id=chat_id,
            action_summary=f"Join meeting {meet_url} at {scheduled_time} and send notes to {deliver_to}",
            ticket_id=str(ticket_id) if ticket_id else None,
        )
        if decision.status is GateStatus.DENIED:
            return ToolResult.error(decision.reason, error_code="PERMISSION_DENIED")
        if decision.status is GateStatus.REQUIRES_CONFIRMATION:
            return json.dumps({
                "status": "requires_confirmation",
                "ticket_id": decision.ticket_id,
                "reason": decision.reason,
            })

        try:
            job = self.queue.schedule_job(
                meet_url=meet_url,
                scheduled_time=scheduled_time,
                deliver_to=deliver_to,
                worker_command=os.getenv("JARVIS_MEETING_BOT_CMD"),
            )
        except ValueError as exc:
            return ToolResult.error(str(exc), error_code="INVALID_MEETING_URL")

        return json.dumps(job.to_dict(), ensure_ascii=False)
