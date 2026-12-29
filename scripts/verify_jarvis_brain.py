"""Reproducible live AgentLoop + ESP32 WebSocket + PermissionGate smoke harness."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

import websockets

from nanobot.agent.context import ContextBuilder
from nanobot.agent.loop import AgentLoop
from nanobot.agent.model_runtime import ModelRuntimeResolver
from nanobot.agent.tool_assembly import register_default_tools
from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.agent.tools.meeting_worker import MeetingWorkerTool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.config.network import NetworkConfig
from nanobot.config.schema import AgentDefaults, ToolsConfig
from nanobot.execution.verifier import PostConditionVerifier
from nanobot.jarvis.esp32_bridge import ESP32BridgeConfig, ESP32VoiceBridge
from nanobot.jarvis.meeting_worker import MeetingWorkerQueue
from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from nanobot.security.permission_gate import GateStatus, PermissionGate
from nanobot.session.manager import SessionManager


class SmokeBrainProvider(LLMProvider):
    """Deterministic brain driver to exercise real AgentLoop tool dispatch without external keys."""

    def __init__(self) -> None:
        super().__init__(provider_name="smoke-brain")

    def get_default_model(self) -> str:
        return "smoke-brain-qwen"

    async def chat(self, *args, **kwargs) -> LLMResponse:
        return await self.chat_stream_with_retry(**kwargs)

    async def chat_stream_with_retry(
        self,
        *,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        on_stream_delta=None,
        **kwargs,
    ) -> LLMResponse:
        seen_ids: set[str] = set()
        results: dict[str, str] = {}
        user_text = ""
        for msg in messages:
            if msg.get("role") == "user":
                user_text = str(msg.get("content") or "")
            elif msg.get("role") == "tool":
                tid = str(msg.get("tool_call_id") or "")
                seen_ids.add(tid)
                results[tid] = str(msg.get("content") or "")

        if "focus" in user_text.lower():
            if "tc_open" not in seen_ids:
                return LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(
                        id="tc_open",
                        name="desktop_control",
                        arguments={"action": "open_app", "target": "Finder"},
                    )],
                    finish_reason="tool_calls",
                )
            if "tc_focus" not in seen_ids:
                return LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(
                        id="tc_focus",
                        name="desktop_control",
                        arguments={"action": "focus_window", "target": "Finder"},
                    )],
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content=f"open={results['tc_open']} | focus={results['tc_focus']}",
                tool_calls=[],
                finish_reason="stop",
            )

        if "meet" in user_text.lower() and "tc_meet" not in seen_ids:
            return LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(
                    id="tc_meet",
                    name="meeting_worker",
                    arguments={
                        "action": "schedule",
                        "meet_url": "https://meet.google.com/abc-defg-hij",
                        "scheduled_time": "16:00",
                        "deliver_to": "phone",
                    },
                )],
                finish_reason="tool_calls",
            )

        return LLMResponse(
            content=results.get("tc_meet", "Smoke run completed"),
            tool_calls=[],
            finish_reason="stop",
        )


async def run_smoke() -> None:
    with tempfile.TemporaryDirectory(prefix="jarvis_smoke_") as td:
        ws = Path(td)
        bus = MessageBus()
        provider = SmokeBrainProvider()
        settings = AgentDefaults(
            workspace=str(ws),
            max_tool_iterations=10,
            compact_system_prompt=True,
            top_k_tool_filtering=True,
            fast_path_desktop=True,
        )
        runtime = ModelRuntimeResolver.from_provider(
            provider,
            model=provider.get_default_model(),
            context_window_tokens=settings.context_window_tokens,
        )
        loop = AgentLoop(
            bus=bus,
            runtime_resolver=runtime,
            settings=settings,
            context_builder=ContextBuilder(ws),
            session_manager=SessionManager(ws),
            tool_registry=ToolRegistry(),
            restrict_to_workspace=False,
        )
        register_default_tools(
            loop,
            tools_config=ToolsConfig(enforce_external_message_gate=True),
            network_config=NetworkConfig(),
        )
        gate = PermissionGate(ws / "jarvis_state.db")

        async def _fake_stt(wav_path: Path) -> str:
            return "youtube kholo"

        bridge = ESP32VoiceBridge(
            bus,
            permission_gate=gate,
            transcribe_fn=_fake_stt,
            config=ESP32BridgeConfig(host="127.0.0.1", port=0),
        )
        await bridge.start()
        assert bridge._server is not None
        port = bridge._server.sockets[0].getsockname()[1]

        async with websockets.connect(f"ws://127.0.0.1:{port}") as sock:
            await sock.send(json.dumps({"type": "hello", "device_id": "esp32-smoke"}))
            hello = json.loads(await sock.recv())
            assert hello["type"] == "hello"

            await sock.send(json.dumps({"type": "listen", "state": "start"}))
            assert json.loads(await sock.recv())["state"] == "recording"
            await sock.send(b"\x01\x00" * 1600)
            await sock.send(json.dumps({"type": "listen", "state": "stop"}))
            stt = json.loads(await sock.recv())
            inbound = await asyncio.wait_for(bus.consume_inbound(), timeout=2.0)
            assert stt["text"] == "youtube kholo"
            assert inbound.metadata["fast_path"]["rule"] == "open_app:YouTube"

            out_meet = await loop._process_message(
                InboundMessage(
                    channel="telegram",
                    sender_id="smoke",
                    chat_id="smoke-chat",
                    content="Schedule attend my meet on Google Meet",
                )
            )
            ticket_id = json.loads(out_meet.content)["ticket_id"]
            await sock.send(json.dumps({"type": "confirm_ticket", "ticket_id": ticket_id, "approved": True}))
            ack = json.loads(await sock.recv())
            assert ack["resolved"] is True

            mt = MeetingWorkerTool(queue=MeetingWorkerQueue(ws / "jarvis_state.db"), permission_gate=gate)
            with request_context(RequestContext(channel="telegram", chat_id="smoke-chat")):
                sched = json.loads(await mt.execute(
                    action="schedule",
                    meet_url="https://meet.google.com/abc-defg-hij",
                    scheduled_time="16:00",
                    deliver_to="phone",
                    ticket_id=ticket_id,
                ))
            assert sched["status"] == "scheduled"
            assert gate.evaluate(tool_name="exec", args={"command": "rm -rf /"}).status is GateStatus.DENIED
            assert PostConditionVerifier(ws / "jarvis_state.db").summary_stats()["total"] >= 0

            # Also verify CognitiveSupervisor live mode (ambiguity gate + grounded ticket lock)
            from nanobot.config.live_settings import SettingsStore

            sup_settings = settings.model_copy(update={"cognitive_supervisor": True})
            loop.settings_store = SettingsStore.from_defaults(sup_settings)
            out_amb = await loop._process_message(
                InboundMessage(channel="telegram", sender_id="smoke", chat_id="sup-1", content="Join my meeting")
            )
            assert out_amb is not None and "link" in out_amb.content.lower()

            out_sup = await loop._process_message(
                InboundMessage(
                    channel="telegram",
                    sender_id="smoke",
                    chat_id="sup-2",
                    content="Schedule https://meet.google.com/abc-defg-hij at 16:00",
                )
            )
            assert out_sup is not None and "Confirmation required" in out_sup.content

        await bridge.stop()
        print("JarvisCore live smoke verification succeeded cleanly.")


if __name__ == "__main__":
    _ = AgentDefaults()
    asyncio.run(run_smoke())
    sys.exit(0)
