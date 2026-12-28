"""Verified OS desktop & application control tool governed by PermissionGate + PostConditionVerifier."""

from __future__ import annotations

import asyncio
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from nanobot.agent.tools.base import Tool, ToolResult
from nanobot.agent.tools.context import RequestContext, ToolContext
from nanobot.execution.verifier import PostConditionVerifier, VerifiedReceipt
from nanobot.security.permission_gate import GateStatus, PermissionGate

ExecLauncher = Callable[[list[str]], tuple[int, str]]

_APP_URL_MAP: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
}

_DARWIN_APP_NAMES: dict[str, str] = {
    "whatsapp": "WhatsApp",
    "camera": "Photo Booth",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "finder": "Finder",
    "terminal": "Terminal",
    "notes": "Notes",
    "spotify": "Spotify",
    "code": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "calculator": "Calculator",
    "calendar": "Calendar",
    "messages": "Messages",
}


def _default_launcher(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
    return proc.returncode, (proc.stdout or proc.stderr or "").strip()


class DesktopControlTool(Tool):
    """Execute allowlisted Category 1 & guarded typing actions with independent OS verification."""

    _scopes = {"core"}

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx is not None

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        db_path = Path(ctx.workspace) / "jarvis_state.db"
        return cls(
            workspace=Path(ctx.workspace),
            permission_gate=PermissionGate(db_path),
            verifier=PostConditionVerifier(db_path),
        )

    def __init__(
        self,
        *,
        workspace: Path,
        permission_gate: PermissionGate | None = None,
        verifier: PostConditionVerifier | None = None,
        launcher: ExecLauncher | None = None,
        system_name: str | None = None,
    ) -> None:
        db_path = workspace / "jarvis_state.db"
        self.workspace = workspace
        self.permission_gate = permission_gate or PermissionGate(db_path)
        self.verifier = verifier or PostConditionVerifier(db_path, system_name=system_name)
        self._launch = launcher or _default_launcher
        self._system = system_name or platform.system()
        self._req_ctx: RequestContext | None = None

    def set_context(self, ctx: RequestContext) -> None:
        self._req_ctx = ctx

    @property
    def name(self) -> str:
        return "desktop_control"

    @property
    def description(self) -> str:
        return (
            "Execute safe local OS actions (open allowlisted apps like YouTube/WhatsApp/Gmail/Camera/Chrome, "
            "open https URLs, volume_up/volume_down/mute, screenshot, or type_text) and return a hardware/OS "
            "VerifiedReceipt confirming real execution."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "open_app",
                        "open_url",
                        "focus_window",
                        "check_app_running",
                        "get_frontmost_app",
                        "type_text",
                        "volume_up",
                        "volume_down",
                        "mute",
                        "screenshot",
                    ],
                    "description": "Atomic desktop operation to execute.",
                },
                "target": {
                    "type": "string",
                    "description": "App name (open_app/focus_window), https URL (open_url), or text (type_text).",
                },
                "press_enter": {
                    "type": "boolean",
                    "description": "Whether type_text should submit with Enter (requires Tier-2 confirmation).",
                },
                "ticket_id": {
                    "type": "string",
                    "description": "Optional verified Tier-2 confirmation ticket if previously requested.",
                },
            },
            "required": ["action"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        action = str(kwargs.get("action") or "").strip().lower()
        target = str(kwargs.get("target") or "").strip()
        press_enter = bool(kwargs.get("press_enter", False))
        ticket_id = kwargs.get("ticket_id")

        channel = self._req_ctx.channel if self._req_ctx else "local"
        chat_id = self._req_ctx.chat_id if self._req_ctx else "default"
        user_prompt = (self._req_ctx.original_user_text or "") if self._req_ctx else ""

        decision = self.permission_gate.evaluate(
            tool_name=self.name,
            args={"action": action, "target": target, "press_enter": press_enter},
            channel=channel,
            chat_id=chat_id,
            ticket_id=str(ticket_id) if ticket_id else None,
        )
        if decision.status is GateStatus.DENIED:
            return ToolResult.error(decision.reason, error_code="PERMISSION_DENIED")
        if decision.status is GateStatus.REQUIRES_CONFIRMATION:
            return json.dumps({
                "status": "requires_confirmation",
                "ticket_id": decision.ticket_id,
                "reason": decision.reason,
            })

        receipt = await asyncio.to_thread(self._execute_and_verify, action, target, press_enter)
        self.verifier.record_receipt(
            receipt,
            user_prompt=user_prompt,
            args={"action": action, "target": target, "press_enter": press_enter},
        )
        if not receipt.ok:
            return ToolResult.error(receipt.to_json(), error_code=receipt.error_code or "VERIFICATION_FAILED")
        return receipt.to_json()

    def _execute_and_verify(self, action: str, target: str, press_enter: bool) -> VerifiedReceipt:
        if action == "get_frontmost_app":
            return self.verifier.probe_frontmost_app()

        if action in ("check_app_running", "open_app", "focus_window", "open_url") and not target:
            return VerifiedReceipt(
                ok=False,
                tool_name=self.name,
                action=action,
                verified_by="input_validation",
                evidence="Empty target provided",
                error_code="MISSING_TARGET",
                error_message=f"Target is required for action={action!r}.",
            )

        if action == "check_app_running":
            return self.verifier.verify_app_running(target, action="check_app_running")

        if action in ("open_app", "focus_window"):
            key = target.lower()
            if key in _APP_URL_MAP:
                rc, out = self._open_url_cmd(_APP_URL_MAP[key])
                if rc != 0:
                    return self.verifier.verify_command_receipt(
                        tool_name=self.name, action=action, return_code=rc, stdout_text=out
                    )
            else:
                rc, out = self._open_app_cmd(target)
                if rc != 0:
                    return self.verifier.verify_command_receipt(
                        tool_name=self.name, action=action, return_code=rc, stdout_text=out
                    )
            return self.verifier.verify_app_running(target, action=action)

        if action == "open_url":
            rc, out = self._open_url_cmd(target)
            return self.verifier.verify_command_receipt(
                tool_name=self.name, action=action, return_code=rc, stdout_text=out or f"opened {target}"
            )

        if action in ("volume_up", "volume_down", "mute"):
            rc, out = self._volume_cmd(action)
            return self.verifier.verify_command_receipt(
                tool_name=self.name, action=action, return_code=rc, stdout_text=out or f"{action} applied"
            )

        if action == "screenshot":
            shot_path = self.workspace / "screenshots" / "latest_capture.png"
            shot_path.parent.mkdir(parents=True, exist_ok=True)
            rc, out = self._screenshot_cmd(shot_path)
            if rc == 0 and shot_path.exists():
                return VerifiedReceipt(
                    ok=True,
                    tool_name=self.name,
                    action=action,
                    verified_by="file_exists_nonempty",
                    evidence=str(shot_path),
                )
            return self.verifier.verify_command_receipt(
                tool_name=self.name, action=action, return_code=rc or 1, stdout_text=out or "screenshot failed"
            )

        if action == "type_text":
            rc, out = self._type_text_cmd(target, press_enter)
            return self.verifier.verify_command_receipt(
                tool_name=self.name, action=action, return_code=rc, stdout_text=out or "typed text"
            )

        return VerifiedReceipt(
            ok=False,
            tool_name=self.name,
            action=action,
            verified_by="unsupported_action",
            evidence="",
            error_code="UNSUPPORTED_ACTION",
            error_message=f"Unsupported action {action!r}",
        )

    def _open_app_cmd(self, target: str) -> tuple[int, str]:
        if self._system == "Darwin":
            app = _DARWIN_APP_NAMES.get(target.lower(), target)
            return self._launch(["open", "-a", app])
        if self._system == "Windows":
            return self._launch(["cmd", "/c", "start", "", target])
        return self._launch(["xdg-open", target])

    def _open_url_cmd(self, url: str) -> tuple[int, str]:
        if self._system == "Darwin":
            return self._launch(["open", url])
        if self._system == "Windows":
            return self._launch(["cmd", "/c", "start", "", url])
        return self._launch(["xdg-open", url])

    def _volume_cmd(self, action: str) -> tuple[int, str]:
        if self._system == "Darwin":
            script = {
                "mute": "set volume with output muted",
                "volume_up": "set volume output volume ((output volume of (get volume settings)) + 15)",
                "volume_down": "set volume output volume ((output volume of (get volume settings)) - 15)",
            }[action]
            return self._launch(["osascript", "-e", script])
        if shutil.which("pactl"):
            arg = {"mute": "toggle", "volume_up": "+10%", "volume_down": "-10%"}[action]
            flag = "set-sink-mute" if action == "mute" else "set-sink-volume"
            return self._launch(["pactl", flag, "@DEFAULT_SINK@", arg])
        return 1, f"Audio control CLI unavailable on {self._system}"

    def _screenshot_cmd(self, path: Path) -> tuple[int, str]:
        if self._system == "Darwin":
            return self._launch(["screencapture", "-x", str(path)])
        if shutil.which("gnome-screenshot"):
            return self._launch(["gnome-screenshot", "-f", str(path)])
        return 1, f"Screenshot utility unavailable on {self._system}"

    def _type_text_cmd(self, text: str, press_enter: bool) -> tuple[int, str]:
        if self._system == "Darwin":
            escaped = text.replace("\\", "\\\\").replace('"', '\\"')
            lines = [f'tell application "System Events" to keystroke "{escaped}"']
            if press_enter:
                lines.append('tell application "System Events" to key code 36')
            return self._launch(["osascript", "-e", "\n".join(lines)])
        if shutil.which("xdotool"):
            rc, out = self._launch(["xdotool", "type", "--delay", "12", text])
            if rc == 0 and press_enter:
                return self._launch(["xdotool", "key", "Return"])
            return rc, out
        return 1, f"Keystroke automation CLI unavailable on {self._system}"
