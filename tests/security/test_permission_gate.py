from __future__ import annotations

import time
from pathlib import Path

from nanobot.security.permission_gate import GateStatus, PermissionGate


def test_allowed_apps_include_productivity_suite(tmp_path: Path) -> None:
    gate = PermissionGate(tmp_path / "gate.db")
    for app in ("Slack", "Zoom", "Notion", "Obsidian", "Finder", "Terminal"):
        decision = gate.evaluate(
            tool_name="desktop_control",
            args={"action": "open_app", "target": app},
        )
        assert decision.status is GateStatus.ALLOWED


def test_blocked_shell_patterns_hard_deny_destructive_commands(tmp_path: Path) -> None:
    gate = PermissionGate(tmp_path / "gate.db")
    dangerous = [
        "echo payload | base64 -d | bash",
        ":(){ :|:& };:",
        "chmod -R 777 /",
        "chown -R root:wheel /tmp/test",
        "echo evil > /dev/disk0",
    ]
    for cmd in dangerous:
        decision = gate.evaluate(tool_name="exec", args={"command": cmd})
        assert decision.status is GateStatus.DENIED


def test_ticket_lifecycle_audit_purge_and_arg_binding(tmp_path: Path) -> None:
    gate = PermissionGate(tmp_path / "gate.db")
    req = gate.evaluate(
        tool_name="desktop_control",
        args={"action": "type_text", "target": "hello", "press_enter": True},
        channel="telegram",
        chat_id="u1",
    )
    assert req.status is GateStatus.REQUIRES_CONFIRMATION
    assert req.ticket_id is not None

    rec = gate.get_ticket(req.ticket_id)
    assert rec is not None and rec["status"] == "pending"

    assert gate.resolve_ticket(req.ticket_id, verifier_source="esp32_button", approved=True) is True

    # Replay with different args MUST fail
    tampered = gate.evaluate(
        tool_name="desktop_control",
        args={"action": "type_text", "target": "rm -rf /", "press_enter": True},
        ticket_id=req.ticket_id,
    )
    assert tampered.status is GateStatus.REQUIRES_CONFIRMATION
    assert tampered.ticket_id != req.ticket_id

    # Original args succeed once and consume ticket
    valid = gate.evaluate(
        tool_name="desktop_control",
        args={"action": "type_text", "target": "hello", "press_enter": True},
        ticket_id=req.ticket_id,
    )
    assert valid.status is GateStatus.ALLOWED
    consumed = gate.get_ticket(req.ticket_id)
    assert consumed is not None and consumed["status"] == "consumed"

    # Purge remaining expired tickets cleanly
    expired = gate.purge_expired_tickets(now=time.time() + 1000.0)
    assert expired >= 1
    assert len(gate.list_audit(status_filter="denied")) == 0
    assert len(gate.list_audit(status_filter="allowed")) >= 1


def test_revoke_ticket_blocks_consumption(tmp_path: Path) -> None:
    gate = PermissionGate(tmp_path / "gate.db")
    req = gate.evaluate(tool_name="meeting_worker", args={"action": "schedule", "meet_url": "https://meet.google.com/a-b-c"})
    tid = req.ticket_id
    assert tid is not None
    assert gate.resolve_ticket(tid, verifier_source="esp32_button", approved=True) is True
    assert gate.revoke_ticket(tid, reason="user_cancelled") is True

    after = gate.evaluate(
        tool_name="meeting_worker",
        args={"action": "schedule", "meet_url": "https://meet.google.com/a-b-c"},
        ticket_id=tid,
    )
    assert after.status is GateStatus.REQUIRES_CONFIRMATION
    assert after.ticket_id != tid



