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
