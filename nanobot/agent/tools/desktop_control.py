"""Verified cross-platform OS desktop & app control tool governed by PermissionGate + PostConditionVerifier."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from nanobot.agent.tools.base import Tool, ToolResult
from nanobot.agent.tools.context import RequestContext, ToolContext
from nanobot.execution.verifier import PostConditionVerifier, VerifiedReceipt
from nanobot.jarvis.desktop_profile import DesktopProfile
from nanobot.jarvis.live_context import (
    collect_live_desktop_state,
    format_live_desktop_context,
    invalidate_live_desktop_cache,
    probe_live_ui_state,
)
from nanobot.runtime_context import RuntimeContextBlock, RuntimeContextProvider
from nanobot.security.permission_gate import GateStatus, PermissionGate, tag_untrusted_text

ExecLauncher = Callable[[list[str]], tuple[int, str]]


def _default_launcher(cmd: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str]:
    merged_env = os.environ.copy() if env else None
    if merged_env is not None and env:
        merged_env.update(env)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8.0, check=False, env=merged_env)
        return proc.returncode, (proc.stdout or proc.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, f"command timed out after 8s: {cmd[0]}"
    except OSError as exc:
        return 1, str(exc)


def _escape_sendkeys(text: str) -> str:
    """Escape .NET SendKeys special tokens so arbitrary user text cannot trigger hotkeys."""
    special = set("+^%~()[]{}")
    out: list[str] = []
    for ch in text:
        if ch == "\r":
            continue
        if ch == "\n":
            out.append("{ENTER}")
        elif ch in special:
            out.append(f"{{{ch}}}")
        else:
            out.append(ch)
    return "".join(out)


class DesktopControlTool(Tool):
    """Execute allowlisted Category 1 & guarded typing actions across Windows, macOS, and Linux."""

    _scopes = {"core"}

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx is not None

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        ws = Path(ctx.workspace)
        db_path = ws / "jarvis_state.db"
        profile = DesktopProfile.load(ws)
        return cls(
            workspace=ws,
            permission_gate=PermissionGate(db_path),
            verifier=PostConditionVerifier(db_path, profile=profile),
            profile=profile,
        )

    def __init__(
        self,
        *,
        workspace: Path,
        permission_gate: PermissionGate | None = None,
        verifier: PostConditionVerifier | None = None,
        launcher: ExecLauncher | None = None,
        system_name: str | None = None,
        profile: DesktopProfile | None = None,
    ) -> None:
        db_path = workspace / "jarvis_state.db"
        self.workspace = workspace
        self._custom_profile = profile is not None
        self.profile = profile or DesktopProfile.load(workspace)
        self.permission_gate = permission_gate or PermissionGate(db_path)
        self.verifier = verifier or PostConditionVerifier(db_path, system_name=system_name, profile=self.profile)
        self._custom_launcher = launcher
        self._launch = launcher or (lambda cmd: _default_launcher(cmd))
        self._system = system_name or platform.system()
        self._req_ctx: RequestContext | None = None

    def set_context(self, ctx: RequestContext) -> None:
        self._req_ctx = ctx

    def runtime_context_provider(self) -> RuntimeContextProvider:
        async def _desktop_context(request: RequestContext) -> RuntimeContextBlock | None:
            ws = request.workspace or self.workspace
            state = await asyncio.to_thread(
                collect_live_desktop_state,
                ws,
                request.original_user_text or "",
                include_ui=True,
                system_name=self._system,
                launcher=self._custom_launcher,
                use_cache=True,
            )
            return format_live_desktop_context(state)

        return _desktop_context

    def normalize_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Repair common 3B-7B LLM parameter-name hallucinations before JSON schema validation."""
        out = dict(params)
        if not str(out.get("target") or "").strip():
            out.pop("target", None)
            for alias in ("app", "application", "url", "text", "query", "window", "name"):
                val = out.pop(alias, None)
                if val is not None and str(val).strip():
                    out["target"] = str(val).strip()
                    break
        if "ticket_id" not in out and "ticket" in out:
            val = out.pop("ticket", None)
            if val is not None:
                out["ticket_id"] = str(val).strip()
        if isinstance(out.get("action"), str):
            out["action"] = out["action"].strip().lower().replace(" ", "_")
        return out

    def _run_cmd(self, cmd: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str]:
        if self._custom_launcher is not None:
            return self._custom_launcher(cmd)
        if self._launch is not None and env is None:
            return self._launch(cmd)
        return _default_launcher(cmd, env=env)

    @property
    def name(self) -> str:
        return "desktop_control"

    @property
    def description(self) -> str:
        return (
            "Execute safe cross-platform OS actions (open/close/force_quit allowlisted apps like YouTube/WhatsApp/Gmail/Camera/Chrome/Edge, "
            "open https URLs, focus_window, check_app_running, get_frontmost_app, inspect_ui, volume_up/volume_down/mute, "
            "screenshot, or type_text) and return a VerifiedReceipt confirming real execution."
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
                        "close_app",
                        "force_quit_app",
                        "open_url",
                        "focus_window",
                        "check_app_running",
                        "get_frontmost_app",
                        "inspect_ui",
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
                    "description": "App name (open_app/focus_window/check_app_running), https URL (open_url), or text (type_text).",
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
        if not self._custom_profile:
            self.profile = DesktopProfile.load(self.workspace)
            self.verifier.profile = self.profile
        norm = self.normalize_params(kwargs)
        action = str(norm.get("action") or "").strip().lower()
        target = str(norm.get("target") or "").strip()
        press_enter = bool(norm.get("press_enter", False))
        ticket_id = norm.get("ticket_id")

        channel = self._req_ctx.channel if self._req_ctx else "local"
        chat_id = self._req_ctx.chat_id if self._req_ctx else "default"
        user_prompt = (self._req_ctx.original_user_text or "") if self._req_ctx else ""

        decision = self.permission_gate.evaluate(
            tool_name=self.name,
            args={"action": action, "target": target, "press_enter": press_enter},
            channel=channel,
            chat_id=chat_id,
            ticket_id=str(ticket_id) if ticket_id else None,
            extra_allowed_apps=self.profile.extra_allowed_apps,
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
        if action in ("open_app", "close_app", "force_quit_app", "focus_window", "open_url", "type_text"):
            invalidate_live_desktop_cache()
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

        if action == "inspect_ui":
            snap = probe_live_ui_state(
                target_app=target,
                max_scan=450,
                max_items=60,
                include_ui=True,
                system_name=self._system,
                launcher=self._custom_launcher,
                cache_ttl_sec=0.0,
            )
            payload = {
                "frontmost_app": snap.get("frontmost_app"),
                "running_apps": snap.get("running_apps"),
                "untrusted_ui": tag_untrusted_text(
                    "inspect_ui",
                    json.dumps(
                        {
                            "frontmost_window": snap.get("frontmost_window"),
                            "active_url": snap.get("active_url"),
                            "ui_elements": snap.get("ui_elements"),
                        },
                        ensure_ascii=False,
                    ),
                ),
            }
            return VerifiedReceipt(
                ok=True,
                tool_name=self.name,
                action=action,
                verified_by="live_accessibility_probe",
                evidence=json.dumps(payload, ensure_ascii=False),
            )

        if action in ("check_app_running", "open_app", "close_app", "force_quit_app", "focus_window", "open_url") and not target:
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

        if action == "close_app":
            rc, out = self._close_app_cmd(target)
            return self.verifier.verify_command_receipt(
                tool_name=self.name, action=action, return_code=rc, stdout_text=out or f"closed {target}"
            )

        if action == "force_quit_app":
            rc, out = self._force_quit_app_cmd(target)
            return self.verifier.verify_command_receipt(
                tool_name=self.name, action=action, return_code=rc, stdout_text=out or f"force-quit {target}"
            )

        if action in ("open_app", "focus_window"):
            key = target.lower()
            app_urls = self.profile.app_urls
            if key in app_urls:
                url_check = self.verifier.verify_url_syntax(app_urls[key])
                if not url_check.ok:
                    return url_check
                rc, out = self._open_url_cmd(app_urls[key])
                if rc != 0:
                    return self.verifier.verify_command_receipt(
                        tool_name=self.name, action=action, return_code=rc, stdout_text=out
                    )
            else:
                if action == "focus_window":
                    rc, out = self._focus_window_cmd(target)
                else:
                    rc, out = self._open_app_cmd(target)
                if rc != 0:
                    return self.verifier.verify_command_receipt(
                        tool_name=self.name, action=action, return_code=rc, stdout_text=out
                    )
            return self.verifier.verify_app_running(target, action=action)

        if action == "open_url":
            url_check = self.verifier.verify_url_syntax(target)
            if not url_check.ok:
                return url_check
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
            prev_mtime_ns = shot_path.stat().st_mtime_ns if shot_path.exists() else 0
            rc, out = self._screenshot_cmd(shot_path)
            if (
                rc == 0
                and shot_path.exists()
                and shot_path.stat().st_size > 0
                and shot_path.stat().st_mtime_ns >= prev_mtime_ns
                and (prev_mtime_ns == 0 or shot_path.stat().st_mtime_ns > prev_mtime_ns or self._custom_launcher is not None)
            ):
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
            app = self.profile.resolve_app_command("Darwin", target)
            return self._run_cmd(["open", "-a", app])
        if self._system == "Windows":
            cmd_target = self.profile.resolve_app_command("Windows", target)
            ps = "Start-Process -FilePath $env:NANOBOT_TARGET_APP -ErrorAction Stop"
            return self._run_cmd(
                ["powershell", "-NoProfile", "-Command", ps],
                env={"NANOBOT_TARGET_APP": cmd_target},
            )
        cmd_target = self.profile.resolve_app_command("Linux", target)
        parts = shlex.split(cmd_target)
        return self._run_cmd(parts if parts else ["xdg-open", target])

    def _close_app_cmd(self, target: str) -> tuple[int, str]:
        if self._system == "Darwin":
            app = self.profile.resolve_app_command("Darwin", target)
            escaped = app.replace("\\", "\\\\").replace('"', '\\"')
            return self._run_cmd(["osascript", "-e", f'tell application "{escaped}" to quit'])
        if self._system == "Windows":
            cmd_target = self.profile.resolve_app_command("Windows", target)
            ps = "Stop-Process -Name $env:NANOBOT_TARGET_APP -ErrorAction SilentlyContinue"
            return self._run_cmd(
                ["powershell", "-NoProfile", "-Command", ps],
                env={"NANOBOT_TARGET_APP": Path(cmd_target).stem},
            )
        cmd_target = self.profile.resolve_app_command("Linux", target)
        return self._run_cmd(["pkill", "-x", Path(cmd_target).name])

    def _force_quit_app_cmd(self, target: str) -> tuple[int, str]:
        if self._system == "Darwin":
            app = self.profile.resolve_app_command("Darwin", target)
            rc, out = self._run_cmd(["pkill", "-9", "-ix", app])
            if rc != 0:
                rc2, out2 = self._run_cmd(["pkill", "-9", "-f", f"{app}.app/Contents/MacOS"])
                if rc2 == 0:
                    return 0, f"force-quit {app}"
                check_rc, _ = self._run_cmd(["pgrep", "-ix", app])
                if check_rc != 0:
                    return 0, out2 or out or f"closed/not running: {app}"
            return rc, out or f"force-quit {app}"
        if self._system == "Windows":
            cmd_target = self.profile.resolve_app_command("Windows", target)
            ps = "Stop-Process -Name $env:NANOBOT_TARGET_APP -Force -ErrorAction SilentlyContinue"
            return self._run_cmd(
                ["powershell", "-NoProfile", "-Command", ps],
                env={"NANOBOT_TARGET_APP": Path(cmd_target).stem},
            )
        cmd_target = self.profile.resolve_app_command("Linux", target)
        return self._run_cmd(["pkill", "-9", "-x", Path(cmd_target).name])

    def _focus_window_cmd(self, target: str) -> tuple[int, str]:
        if self._system == "Darwin":
            app = self.profile.resolve_app_command("Darwin", target)
            return self._run_cmd(["open", "-a", app])
        if self._system == "Windows":
            resolved = self.profile.resolve_app_command("Windows", target)
            ps = (
                "$w = New-Object -ComObject WScript.Shell; "
                "if (-not $w.AppActivate($env:NANOBOT_TARGET_APP)) { "
                "  Start-Process -FilePath $env:NANOBOT_TARGET_CMD -ErrorAction Stop "
                "}"
            )
            return self._run_cmd(
                ["powershell", "-NoProfile", "-Command", ps],
                env={"NANOBOT_TARGET_APP": target, "NANOBOT_TARGET_CMD": resolved},
            )
        return self._open_app_cmd(target)

    def _open_url_cmd(self, url: str) -> tuple[int, str]:
        if self._system == "Darwin":
            return self._run_cmd(["open", url])
        if self._system == "Windows":
            ps = "Start-Process -FilePath $env:NANOBOT_TARGET_URL -ErrorAction Stop"
            return self._run_cmd(
                ["powershell", "-NoProfile", "-Command", ps],
                env={"NANOBOT_TARGET_URL": url},
            )
        return self._run_cmd(["xdg-open", url])

    def _volume_cmd(self, action: str) -> tuple[int, str]:
        if self._system == "Darwin":
            script = {
                "mute": "set volume with output muted",
                "volume_up": "set volume output volume ((output volume of (get volume settings)) + 15)",
                "volume_down": "set volume output volume ((output volume of (get volume settings)) - 15)",
            }[action]
            return self._run_cmd(["osascript", "-e", script])
        if self._system == "Windows":
            steps = self.profile.windows_volume_steps
            if action == "mute":
                key_expr = "$w.SendKeys([char]173)"
            elif action == "volume_up":
                key_expr = f"1..{steps} | ForEach-Object {{ $w.SendKeys([char]175) }}"
            else:
                key_expr = f"1..{steps} | ForEach-Object {{ $w.SendKeys([char]174) }}"
            ps = f"$w = New-Object -ComObject WScript.Shell; {key_expr}"
            return self._run_cmd(["powershell", "-NoProfile", "-Command", ps])
        if shutil.which("pactl"):
            arg = {"mute": "1", "volume_up": "+10%", "volume_down": "-10%"}[action]
            flag = "set-sink-mute" if action == "mute" else "set-sink-volume"
            return self._run_cmd(["pactl", flag, "@DEFAULT_SINK@", arg])
        return 1, f"Audio control CLI unavailable on {self._system}"

    def _screenshot_cmd(self, path: Path) -> tuple[int, str]:
        if self._system == "Darwin":
            return self._run_cmd(["screencapture", "-x", str(path)])
        if self._system == "Windows":
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
                "$b = [System.Windows.Forms.SystemInformation]::VirtualScreen; "
                "$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height; "
                "$g = [System.Drawing.Graphics]::FromImage($bmp); "
                "$g.CopyFromScreen($b.Left, $b.Top, 0, 0, $bmp.Size); "
                "$bmp.Save($env:NANOBOT_SHOT_PATH, [System.Drawing.Imaging.ImageFormat]::Png); "
                "$g.Dispose(); $bmp.Dispose()"
            )
            return self._run_cmd(
                ["powershell", "-NoProfile", "-Command", ps],
                env={"NANOBOT_SHOT_PATH": str(path)},
            )
        if shutil.which("gnome-screenshot"):
            return self._run_cmd(["gnome-screenshot", "-f", str(path)])
        if shutil.which("scrot"):
            return self._run_cmd(["scrot", str(path)])
        return 1, f"Screenshot utility unavailable on {self._system}"

    def _type_text_cmd(self, text: str, press_enter: bool) -> tuple[int, str]:
        if self._system == "Darwin":
            chunks = text.replace("\r\n", "\n").split("\n")
            lines: list[str] = []
            for idx, chunk in enumerate(chunks):
                if chunk:
                    escaped = chunk.replace("\\", "\\\\").replace('"', '\\"')
                    lines.append(f'tell application "System Events" to keystroke "{escaped}"')
                if idx < len(chunks) - 1 or press_enter:
                    lines.append('tell application "System Events" to key code 36')
            if not lines:
                return 0, "typed empty text"
            return self._run_cmd(["osascript", "-e", "\n".join(lines)])
        if self._system == "Windows":
            safe_keys = _escape_sendkeys(text) + ("{ENTER}" if press_enter else "")
            ps = "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait($env:NANOBOT_SEND_KEYS)"
            return self._run_cmd(
                ["powershell", "-NoProfile", "-Command", ps],
                env={"NANOBOT_SEND_KEYS": safe_keys},
            )
        if shutil.which("xdotool"):
            rc, out = self._run_cmd(["xdotool", "type", "--delay", "12", "--", text])
            if rc == 0 and press_enter:
                return self._run_cmd(["xdotool", "key", "Return"])
            return rc, out
        return 1, f"Keystroke automation CLI unavailable on {self._system}"
