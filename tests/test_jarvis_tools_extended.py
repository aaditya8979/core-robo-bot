from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from nanobot.agent.tools.context import BACKGROUND_CHECK_META, RequestContext
from nanobot.agent.tools.desktop_control import DesktopControlTool
from nanobot.agent.tools.meeting_worker import MeetingWorkerTool
from nanobot.agent.tools.permission_confirm import PermissionConfirmTool
from nanobot.jarvis.meeting_worker import MeetingWorkerQueue
from nanobot.security.permission_gate import PermissionGate


def test_desktop_check_app_running_when_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = DesktopControlTool(workspace=tmp_path)
    monkeypatch.setattr(tool.verifier, "_run_probe", lambda cmd, timeout_s=4.0: (0, "912"))

    out = json.loads(asyncio.run(tool.execute(action="check_app_running", target="Slack")))
    assert out["ok"] is True
    assert out["action"] == "check_app_running"
    assert out["pid"] == 912


def test_desktop_check_app_absent_and_frontmost_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = DesktopControlTool(workspace=tmp_path)
    monkeypatch.setattr(tool.verifier, "_run_probe", lambda cmd, timeout_s=4.0: (1, ""))

    res = asyncio.run(tool.execute(action="check_app_running", target="Zoom"))
    assert res.is_error
    payload = json.loads(res)
    assert payload["ok"] is False
    assert payload["action"] == "check_app_running"

    monkeypatch.setattr(tool.verifier, "_run_probe", lambda cmd, timeout_s=4.0: (0, "Finder"))
    if tool._system == "Darwin":
        front = json.loads(asyncio.run(tool.execute(action="get_frontmost_app")))
        assert front["ok"] is True
        assert front["evidence"] == "Finder"


def test_permission_confirm_and_meeting_worker_extended_actions(tmp_path: Path) -> None:
    db = tmp_path / "jarvis_state.db"
    gate = PermissionGate(db)
    queue = MeetingWorkerQueue(db)
    confirm_tool = PermissionConfirmTool(gate)
    meet_tool = MeetingWorkerTool(queue=queue, permission_gate=gate)

    # Invalid URL must fail fast without queuing a pending ticket
    bad_url = asyncio.run(meet_tool.execute(action="schedule", meet_url="http://evil.invalid/room"))
    assert bad_url.is_error and bad_url.error_code == "INVALID_MEETING_URL"
    assert gate.list_pending() == []

    # Valid schedule creates pending ticket, visible via permission_confirm inspect & list
    req = json.loads(asyncio.run(meet_tool.execute(action="schedule", meet_url="https://meet.google.com/abc-defg-hij")))
    tid = req["ticket_id"]

    listed = json.loads(asyncio.run(confirm_tool.execute(action="list")))
    assert listed["count"] == 1
    inspected = json.loads(asyncio.run(confirm_tool.execute(action="inspect", ticket_id=tid)))
    assert inspected["ticket_id"] == tid

    # System/background turn cannot approve tickets
    confirm_tool.set_context(RequestContext(channel="system", chat_id="bg", metadata={BACKGROUND_CHECK_META: True}))
    blocked = asyncio.run(confirm_tool.execute(action="approve", ticket_id=tid))
    assert blocked.is_error and blocked.error_code == "UNTRUSTED_APPROVAL_SOURCE"

    # Direct user turn approves and allows scheduling + stats + cancel
    confirm_tool.set_context(RequestContext(channel="telegram", chat_id="u1"))
    approved = json.loads(asyncio.run(confirm_tool.execute(action="approve", ticket_id=tid)))
    assert approved["resolved"] is True

    job = json.loads(asyncio.run(meet_tool.execute(
        action="schedule",
        meet_url="https://meet.google.com/abc-defg-hij",
        ticket_id=tid,
    )))
    stats = json.loads(asyncio.run(meet_tool.execute(action="stats")))
    assert stats["scheduled"] == 1
    cancelled = json.loads(asyncio.run(meet_tool.execute(action="cancel", job_id=job["job_id"])))
    assert cancelled["cancelled"] is True
    assert queue.list_active_jobs() == []


def test_desktop_empty_target_and_meeting_complete_job(tmp_path: Path) -> None:
    db = tmp_path / "jarvis_state.db"
    desktop = DesktopControlTool(workspace=tmp_path)
    missing = asyncio.run(desktop.execute(action="focus_window", target=""))
    assert missing.is_error and missing.error_code == "MISSING_TARGET"

    queue = MeetingWorkerQueue(db)
    job = queue.schedule_job(meet_url="https://meet.google.com/xyz-1234-abc")
    meet_tool = MeetingWorkerTool(queue=queue)
    active = json.loads(asyncio.run(meet_tool.execute(action="list", active_only=True)))
    assert len(active["jobs"]) == 1

    assert queue.complete_job(job.job_id, summary="Discussed release plan") is True
    stored = queue.get_job(job.job_id)
    assert stored is not None and stored["status"] == "completed"
    assert stored["summary"] == "Discussed release plan"



