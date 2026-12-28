from __future__ import annotations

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

