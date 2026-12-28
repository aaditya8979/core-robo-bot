from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from agent.session_helpers import make_agent_loop

from nanobot.agent.tools.desktop_control import DesktopControlTool, _escape_sendkeys
from nanobot.agent.tools.meeting_worker import MeetingWorkerTool
from nanobot.agent.tools.message import MessageTool
from nanobot.agent.tools.permission_confirm import PermissionConfirmTool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.config.live_settings import SettingsStore
from nanobot.config.schema import AgentDefaults
from nanobot.execution.verifier import PostConditionVerifier
from nanobot.jarvis.desktop_profile import DesktopProfile, write_default_desktop_profile
from nanobot.jarvis.fast_router import match_fast_path
from nanobot.jarvis.meeting_worker import MeetingWorkerQueue
from nanobot.providers.base import LLMProvider, LLMResponse, parse_tool_arguments
from nanobot.security.permission_gate import GateStatus, PermissionGate
from nanobot.utils.runtime import repeated_command_notice


def test_desktop_profile_custom_rules_and_extra_apps(tmp_path: Path) -> None:
    profile_path = write_default_desktop_profile(tmp_path / "desktop_profile.json")
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    data["extra_allowed_apps"] = ["obsidian_vault"]
    data["extra_fast_paths"] = [
        {
            "pattern": r"^demo\s+kholo$",
            "tool_name": "desktop_control",
            "args": {"action": "open_url", "target": "https://example.org/demo"},
            "rule": "custom:demo",
        }
    ]
    profile_path.write_text(json.dumps(data), encoding="utf-8")

    loaded = DesktopProfile.load(tmp_path)
    assert "obsidian_vault" in loaded.extra_allowed_apps
    fast = match_fast_path("demo kholo", profile=loaded)
    assert fast is not None
    assert fast.matched_rule == "custom:demo"
    assert fast.args["target"] == "https://example.org/demo"

    gate = PermissionGate(tmp_path / "gate.db")
    decision = gate.evaluate(
        tool_name="desktop_control",
        args={"action": "open_app", "target": "obsidian_vault"},
        extra_allowed_apps=loaded.extra_allowed_apps,
    )
    assert decision.status is GateStatus.ALLOWED


def test_windows_desktop_actions_and_verifier_csv_pid(tmp_path: Path) -> None:
    cmds: list[list[str]] = []

    def win_launcher(cmd: list[str]) -> tuple[int, str]:
        cmds.append(cmd)
        return 0, "ok"

    def win_probe(cmd: list[str]) -> tuple[int, str]:
        if cmd[0] == "tasklist":
            return 0, '"System Idle Process","0","Services","0","8 K"\n"msedge.exe","4812","Console","1","120,000 K"\n'
        return 0, "msedge"

    verifier = PostConditionVerifier(tmp_path / "win.db", probe_runner=win_probe, system_name="Windows")
    tool = DesktopControlTool(
        workspace=tmp_path,
        verifier=verifier,
        launcher=win_launcher,
        system_name="Windows",
    )

    open_res = json.loads(asyncio.run(tool.execute(action="open_app", target="Edge")))
    assert open_res["ok"] is True
    assert open_res["verified_by"] == "windows_tasklist"
    assert open_res["pid"] == 4812

    focus_res = json.loads(asyncio.run(tool.execute(action="focus_window", target="Edge")))
    assert focus_res["action"] == "focus_window"
    assert focus_res["pid"] == 4812

    vol_res = json.loads(asyncio.run(tool.execute(action="volume_up")))
    assert vol_res["ok"] is True
    assert any("175" in " ".join(c) for c in cmds)

    front_res = json.loads(asyncio.run(tool.execute(action="get_frontmost_app")))
    assert front_res["verified_by"] == "windows_foreground_hwnd"
    assert front_res["evidence"] == "msedge"

    # Empty 0-byte screenshot must fail verification rather than hallucinating success
    empty_shot = asyncio.run(tool.execute(action="screenshot"))
    assert empty_shot.is_error is True

    # Windows SendKeys escaping safety check
    escaped = _escape_sendkeys("hello + world (100%)\nnext")
    assert escaped == "hello {+} world {(}100{%}{)}{ENTER}next"

    # Windows destructive shell block
    gate = PermissionGate(tmp_path / "win.db")
    for bad_cmd in ("format C:", r"del /f /s /q C:\Windows", "reg delete HKLM\\Software", "powershell -enc AAAA"):
        assert gate.evaluate(tool_name="exec", args={"command": bad_cmd}).status is GateStatus.DENIED


def test_small_llm_argument_repair_aliases_and_empty_think_guard(tmp_path: Path) -> None:
    clean_wrapped = "<tool_call>\n```json\n{\"action\": \"open_app\", \"app\": \"Slack\"}\n```\n</tool_call>"
    assert parse_tool_arguments(clean_wrapped) == {"action": "open_app", "app": "Slack"}

    dirty_raw = "<tool_call>\n```json\n{\"action\": \"open_app\", \"app\": \"Slack\",}\n```\n</tool_call>"

    reg = ToolRegistry()
    reg.register(DesktopControlTool(workspace=tmp_path))
    reg.register(PermissionConfirmTool(PermissionGate(tmp_path / "g.db")))
    reg.register(MeetingWorkerTool(queue=MeetingWorkerQueue(tmp_path / "g.db")))

    _, norm_desk, err1 = reg.prepare_call("desktop_control", dirty_raw)
    assert err1 is None and norm_desk["target"] == "Slack"

    _, norm_conf, err2 = reg.prepare_call("permission_confirm", {"action": "inspect", "ticket": "ABC123"})
    assert err2 is None and norm_conf["ticket_id"] == "ABC123"

    _, norm_meet, err3 = reg.prepare_call(
        "meeting_worker",
        {"action": "list", "url": "https://meet.google.com/a-b-c", "time": "17:00"},
    )
    assert err3 is None and norm_meet["meet_url"] == "https://meet.google.com/a-b-c"

    msg_tool = MessageTool(default_channel="telegram", default_chat_id="u1", workspace=tmp_path)
    blank = asyncio.run(msg_tool.execute(content="<think>internal reasoning only</think>   "))
    assert blank.is_error is True and blank.error_code == "EMPTY_MESSAGE"


def test_repeated_command_notice_guards_desktop_tool_loops() -> None:
    req = {
        "role": "assistant",
        "tool_calls": [{"id": "1", "type": "function", "function": {"name": "desktop_control", "arguments": '{"action":"focus_window"}'}}],
    }
    res = {"role": "tool", "name": "desktop_control", "content": '{"ok": true}'}
    messages = [req, res, req, res, req, res]
    events = [{"status": "ok"}, {"status": "ok"}, {"status": "ok"}]
    notice = repeated_command_notice(messages, events)
    assert notice is not None and "identical" in notice.lower()


def test_agent_loop_fast_path_and_top_k_schema_pruning(tmp_path: Path) -> None:
    class _CountingProvider(LLMProvider):
        def __init__(self) -> None:
            super().__init__(provider_name="counting-test")
            self.calls = 0
            self.seen_tool_counts: list[int] = []
            self.seen_system_chars: list[int] = []

        def get_default_model(self) -> str:
            return "test-small-qwen"

        async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
            return await self.chat_stream_with_retry(**kwargs)

        async def chat_stream_with_retry(
            self,
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            self.calls += 1
            self.seen_tool_counts.append(len(tools or []))
            sys_content = messages[0].get("content", "") if messages else ""
            self.seen_system_chars.append(len(str(sys_content)))
            return LLMResponse(content="Done cleanly.", tool_calls=[], finish_reason="stop")

    async def _run() -> None:
        bus = MessageBus()
        provider = _CountingProvider()
        loop = make_agent_loop(bus=bus, provider=provider, workspace=tmp_path)
        cfg = AgentDefaults(
            workspace=str(tmp_path),
            fast_path_desktop=True,
            top_k_tool_filtering=True,
            top_k_max_tools=6,
            compact_system_prompt=True,
            idle_compact_check_interval_seconds=0,
        )
        loop.settings_store = SettingsStore.from_defaults(cfg)

        # Replace desktop_control with deterministic mock-launched tool so no real OS GUI pops open
        gate = PermissionGate(tmp_path / "jarvis_state.db")
        verifier = PostConditionVerifier(tmp_path / "jarvis_state.db", probe_runner=lambda c: (0, "1234"), system_name="Darwin")
        loop.tools.register(
            DesktopControlTool(
                workspace=tmp_path,
                permission_gate=gate,
                verifier=verifier,
                launcher=lambda c: (0, "opened"),
                system_name="Darwin",
            )
        )

        # Category 1 executes with ZERO LLM calls
        out_fast = await loop._process_message(
            InboundMessage(channel="telegram", sender_id="u", chat_id="c1", content="youtube kholo")
        )
        assert out_fast is not None
        assert json.loads(out_fast.content)["ok"] is True
        assert provider.calls == 0

        # Category 2 wakes LLM with Top-K pruned schemas (<= 6 instead of all 22)
        out_cat2 = await loop._process_message(
            InboundMessage(
                channel="telegram",
                sender_id="u",
                chat_id="c1",
                content="check important gmail and reply on whatsapp",
            )
        )
        assert out_cat2 is not None and "Done cleanly." in out_cat2.content
        assert provider.calls == 1
        assert provider.seen_tool_counts == [6]
        assert provider.seen_system_chars[0] < 2500

    asyncio.run(_run())
