from __future__ import annotations

from pathlib import Path

from nanobot.agent.tools.exec_session import ExecSessionTool
from nanobot.agent.tools.shell import ExecTool
from nanobot.jarvis.desktop_profile import DesktopProfile
from nanobot.jarvis.fast_router import (
    is_conversational_noop,
    is_time_or_date_query,
    match_fast_path,
)
from nanobot.security.permission_gate import GateStatus, PermissionGate


def test_noisy_whisper_phonetics_and_greetings() -> None:
    for utter in (
        "Hello, YouTube, Kolho.",
        "Jane youtube kolo",
        "Or fun YouTube.",
        "Hey, Jane, YouTube kholo",
        "Open YouTube, please.",
    ):
        cmd = match_fast_path(utter)
        assert cmd is not None, f"Failed fast-path on {utter!r}"
        assert cmd.tool_name == "desktop_control" and cmd.args["target"] == "YouTube"

    shot = match_fast_path("take a screen shot please")
    assert shot is not None and shot.args["action"] == "screenshot"

    vol = match_fast_path("aawaz kum kar do")
    assert vol is not None and vol.args["action"] == "volume_down"

    close_wa = match_fast_path("Close the WhatsApp.")
    assert close_wa is not None and close_wa.args == {"action": "close_app", "target": "WhatsApp"}

    assert is_conversational_noop("Thank you.") == "noop"
    assert is_conversational_noop("what's up?") == "greeting"
    assert is_conversational_noop("are you listening?") == "greeting"
    assert is_time_or_date_query("what's the time?") == "time"
    assert is_time_or_date_query("what's the date?") == "date"


def test_exec_schemas_accept_ticket_id_and_app_normalization(tmp_path: Path) -> None:
    exec_schema = ExecTool().parameters
    assert "ticket_id" in exec_schema["properties"]

    sess_schema = ExecSessionTool().parameters
    assert "ticket_id" in sess_schema["properties"]

    gate = PermissionGate(tmp_path / "gate.db")
    profile = DesktopProfile.load(Path("workspace"))
    for app_target in ("Safari.app", "/Applications/Google Chrome.app", "Comet", "Photo Booth", "Docker"):
        dec = gate.evaluate(
            tool_name="desktop_control",
            args={"action": "open_app", "target": app_target},
            extra_allowed_apps=profile.extra_allowed_apps,
        )
        assert dec.status is GateStatus.ALLOWED, f"Blocked valid app {app_target!r}: {dec.reason}"
    close_dec = gate.evaluate(
        tool_name="desktop_control",
        args={"action": "close_app", "target": "WhatsApp"},
        extra_allowed_apps=profile.extra_allowed_apps,
    )
    assert close_dec.status is GateStatus.ALLOWED
