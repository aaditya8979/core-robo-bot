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
