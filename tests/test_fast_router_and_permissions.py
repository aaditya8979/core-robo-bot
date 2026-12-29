from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from nanobot.agent.tools.context import RequestContext
from nanobot.agent.tools.desktop_control import DesktopControlTool
from nanobot.agent.tools.exec_session import ExecSessionTool
from nanobot.agent.tools.shell import ExecTool
from nanobot.jarvis.desktop_profile import DesktopProfile
from nanobot.jarvis.fast_router import (
    is_conversational_noop,
    is_general_faq_query,
    is_time_or_date_query,
    match_deictic_app_action,
    match_fast_path,
    select_top_k_tool_names,
)
from nanobot.jarvis.live_context import collect_live_desktop_state, format_live_desktop_context
from nanobot.jarvis.supervisor import CognitiveSupervisor, EntityStore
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

    fq_wa = match_fast_path("close or force quit this WhatsApp application")
    assert fq_wa is not None and fq_wa.args == {"action": "force_quit_app", "target": "WhatsApp"}

    assert match_deictic_app_action("force quit this app") == "force_quit_app"
    assert match_deictic_app_action("close this window") == "close_app"
    assert is_general_faq_query("who are you") == "identity"
    assert is_general_faq_query("what can you do") == "capabilities"
    assert is_general_faq_query("which app is open") == "active_app"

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
    fq_dec = gate.evaluate(
        tool_name="desktop_control",
        args={"action": "force_quit_app", "target": "WhatsApp"},
        extra_allowed_apps=profile.extra_allowed_apps,
    )
    assert fq_dec.status is GateStatus.ALLOWED
    ui_dec = gate.evaluate(tool_name="desktop_control", args={"action": "inspect_ui"})
    assert ui_dec.status is GateStatus.ALLOWED


@pytest.mark.asyncio
async def test_live_context_and_deictic_supervisor_flow(tmp_path: Path) -> None:
    db_path = tmp_path / "jarvis_state.db"
    EntityStore(db_path).upsert_entity(
        alias="papa",
        entity_type="contact",
        canonical_target="+919876543210",
        channel="whatsapp",
        display_name="Papa",
    )
    sup = CognitiveSupervisor(tmp_path)
    # Read-only message check for Papa must NOT be blocked by send-ambiguity gate
    assert sup._check_pre_llm_ambiguity("check the message from papa") is None

    def _fake_probe(cmd: list[str]) -> tuple[int, str]:
        return 0, "WhatsApp||WhatsApp||WhatsApp, Finder, Comet||AXTextField:Search | AXButton:Papa"

    state = collect_live_desktop_state(
        tmp_path,
        "check the message from papa",
        system_name="Darwin",
        launcher=_fake_probe,
        use_cache=False,
    )
    assert state["frontmost_app"] == "WhatsApp"
    assert state["saved_entities"][0]["alias"] == "papa"
    block = format_live_desktop_context(state)
    assert "Frontmost: WhatsApp" in block.content
    assert "papa (contact:whatsapp) -> +919876543210" in block.content
    assert "<UNTRUSTED_DATA source=live_desktop_ui>" in block.content

    tool = DesktopControlTool(
        workspace=tmp_path,
        system_name="Darwin",
        launcher=_fake_probe,
    )
    ctx_provider = tool.runtime_context_provider()
    ctx_block = await ctx_provider(RequestContext(channel="websocket", chat_id="esp32:jane_hud", original_user_text="check message from papa", workspace=tmp_path))
    assert ctx_block is not None and "WhatsApp" in ctx_block.content

    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeTools:
        def has(self, name: str) -> bool:
            return name == "desktop_control"

        async def execute(self, name: str, args: dict[str, object]) -> str:
            calls.append((name, dict(args)))
            if args.get("action") == "get_frontmost_app":
                return '{"ok": true, "evidence": "WhatsApp"}'
            return '{"ok": true, "evidence": "force-quit WhatsApp"}'

    handled, reply, route = await sup.try_handle_before_llm(
        user_text="force quit this app",
        tools=_FakeTools(),
        profile=SimpleNamespace(fast_path_enabled=True, app_urls={}, extra_fast_paths=()),  # type: ignore[arg-type]
        fast_path_enabled=True,
    )
    assert handled is True and route == "cat1_deictic"
    assert reply == "Force-quit WhatsApp."
    assert calls[-1] == ("desktop_control", {"action": "force_quit_app", "target": "WhatsApp"})


@pytest.mark.asyncio
async def test_read_chat_click_ui_and_approved_intent(tmp_path: Path) -> None:
    gate = PermissionGate(tmp_path / "gate.db")
    assert gate.evaluate(tool_name="desktop_control", args={"action": "read_chat", "target": "WhatsApp::Project exhibition 1"}).status is GateStatus.ALLOWED
    assert gate.evaluate(tool_name="desktop_control", args={"action": "click_ui", "target": "WhatsApp::Project exhibition 1"}).status is GateStatus.ALLOWED
    assert gate.evaluate(tool_name="desktop_control", args={"action": "click_ui", "target": "WhatsApp::Send"}).status is GateStatus.REQUIRES_CONFIRMATION
    assert gate.evaluate(tool_name="desktop_control", args={"action": "click_ui", "target": "500,600"}).status is GateStatus.REQUIRES_CONFIRMATION

    def _chat_launcher(cmd: list[str]) -> tuple[int, str]:
        if len(cmd) > 1 and cmd[1] == "click":
            return 0, '{"ok": true, "clicked": "Project exhibition 1", "target_app": "WhatsApp"}'
        long_msg = "Message from Aditi VB, Haa sahi lag rahi hai " + ("details " * 40)
        return 0, f"WhatsApp||WhatsApp||WhatsApp, Finder||AXStaticText:{long_msg}"

    tool = DesktopControlTool(workspace=tmp_path, permission_gate=gate, system_name="Darwin", launcher=_chat_launcher)
    res_raw = await tool.execute(action="read_chat", app="WhatsApp", chat="Project exhibition 1")
    assert "Project exhibition 1" in str(res_raw)
    assert "<UNTRUSTED_DATA source=live_chat_ui>" in str(res_raw)
    assert "</UNTRUSTED_DATA>" in str(res_raw)  # Not truncated at 240 chars!

    sup = CognitiveSupervisor(tmp_path)
    ledger = sup.create_ledger(user_prompt="I have actually approved that.", channel="websocket", chat_id="esp32:jane_hud")
    assert sup.validate_tool_call(ledger, "permission_confirm", {"action": "approve", "ticket_id": "71115B"}) is None

    minimal_tools = select_top_k_tool_names("Open WhatsApp", max_tools=5)
    assert minimal_tools == ["desktop_control", "permission_confirm"]

    captured_summary_calls: list[tuple[str, str]] = []

    class _ChatToolBox:
        def has(self, name: str) -> bool:
            return name == "desktop_control"

        async def execute(self, name: str, args: dict[str, object]) -> str:
            assert name == "desktop_control" and args == {"action": "read_chat", "target": "WhatsApp::Sweet Papa"}
            return '{"ok": true, "evidence": "{\\"opened_chat\\": \\"Sweet Papa\\", \\"message_count\\": 2, \\"untrusted_messages\\": \\"<UNTRUSTED_DATA source=live_chat_ui>\\\\n[\\\\\\"Msg 1\\\\\\", \\\\\\"Msg 2\\\\\\"]\\\\n</UNTRUSTED_DATA>\\"}"}'

    async def _fake_micro(prompt: str, data: str) -> str:
        captured_summary_calls.append((prompt, data))
        return "Summary: Sweet Papa sent 2 messages."

    handled, reply, route = await sup.try_handle_before_llm(
        user_text="Check for the messages summary of Sweet Papa on WhatsApp.",
        tools=_ChatToolBox(),
        profile=SimpleNamespace(fast_path_enabled=True, app_urls={}, extra_fast_paths=()),  # type: ignore[arg-type]
        fast_path_enabled=True,
        micro_summarize=_fake_micro,
    )
    assert handled is True and route == "cat2_chat_micro_summary"
    assert reply == "Summary: Sweet Papa sent 2 messages."
    assert len(captured_summary_calls) == 1 and "Sweet Papa" in captured_summary_calls[0][0]
