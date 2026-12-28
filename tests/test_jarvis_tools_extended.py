from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from nanobot.agent.tools.desktop_control import DesktopControlTool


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

