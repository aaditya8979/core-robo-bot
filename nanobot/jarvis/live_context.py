"""Real-time desktop, window, UI-element, receipt, and entity context for Gemini & local routing."""

from __future__ import annotations

import json
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from nanobot.execution.verifier import PostConditionVerifier
from nanobot.runtime_context import RuntimeContextBlock, wrap_runtime_context_lines
from nanobot.security.permission_gate import PermissionGate, tag_untrusted_text

ExecLauncher = Callable[[list[str]], tuple[int, str]]

_CACHE_LOCK = threading.Lock()
_UI_CACHE: dict[tuple[str, bool, int, int], tuple[float, dict[str, Any]]] = {}
_AX_LOCK = threading.Lock()
_APP_INDEX_CACHE: tuple[float, dict[str, str]] | None = None
_PERM_CACHE: tuple[float, dict[str, Any]] | None = None

_BROWSER_URL_SCRIPTS: dict[str, str] = {
    "Safari": 'tell application "Safari" to if (count of documents) > 0 then return URL of current tab of front window',
    "Google Chrome": 'tell application "Google Chrome" to if (count of windows) > 0 then return URL of active tab of front window',
    "Comet": 'tell application "Comet" to if (count of windows) > 0 then return URL of active tab of front window',
}


def invalidate_live_desktop_cache() -> None:
    """Drop cached live desktop probes after any mutating desktop action."""
    with _CACHE_LOCK:
        _UI_CACHE.clear()


def discover_installed_apps(*, system_name: str | None = None, cache_ttl_sec: float = 60.0) -> dict[str, str]:
    """Return {lowercase_name: DisplayAppName} for GUI apps installed on the system."""
    global _APP_INDEX_CACHE
    sys_name = system_name or platform.system()
    if sys_name != "Darwin":
        return {}
    now = time.monotonic()
    with _CACHE_LOCK:
        if _APP_INDEX_CACHE is not None and (now - _APP_INDEX_CACHE[0]) <= cache_ttl_sec:
            return dict(_APP_INDEX_CACHE[1])
    found: dict[str, str] = {}
    app_dirs = (
        Path("/Applications"),
        Path("/System/Applications"),
        Path("/System/Applications/Utilities"),
        Path.home() / "Applications",
    )
    for base in app_dirs:
        if not base.is_dir():
            continue
        try:
            for item in base.iterdir():
                if item.suffix == ".app":
                    stem = item.stem.strip()
                    if stem:
                        found.setdefault(stem.lower(), stem)
        except OSError:
            continue
    with _CACHE_LOCK:
        _APP_INDEX_CACHE = (now, dict(found))
    return found


def probe_accessibility_permissions(*, system_name: str | None = None, cache_ttl_sec: float = 10.0) -> dict[str, Any]:
    """Fast read-only TCC accessibility and screen-recording readiness check."""
    global _PERM_CACHE
    sys_name = system_name or platform.system()
    if sys_name != "Darwin":
        return {"accessibility": True, "screen_recording": True}
    now = time.monotonic()
    with _CACHE_LOCK:
        if _PERM_CACHE is not None and (now - _PERM_CACHE[0]) <= cache_ttl_sec:
            return dict(_PERM_CACHE[1])
    perms: dict[str, Any] = {"accessibility": None, "screen_recording": None}
    try:
        import ctypes

        app_svc = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        app_svc.AXIsProcessTrusted.restype = ctypes.c_bool
        perms["accessibility"] = bool(app_svc.AXIsProcessTrusted())
    except Exception:
        pass
    try:
        import ctypes

        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        perms["screen_recording"] = bool(cg.CGPreflightScreenCaptureAccess())
    except Exception:
        pass
    with _CACHE_LOCK:
        _PERM_CACHE = (now, dict(perms))
    return perms


def ensure_mac_ax_helper(workspace: Path | None = None) -> Path | None:
    """Compile and return the cached Swift macOS Accessibility CLI if swiftc is available."""
    if platform.system() != "Darwin":
        return None
    swift_src = Path(__file__).resolve().with_name("mac_ax.swift")
    if not swift_src.is_file():
        return None
    ws = Path(workspace) if workspace is not None else Path("./workspace")
    bin_path = ws / "bin" / "mac_ax_helper"
    with _AX_LOCK:
        if bin_path.is_file() and bin_path.stat().st_mtime >= swift_src.stat().st_mtime:
            return bin_path
        import shutil

        swiftc = shutil.which("swiftc")
        if not swiftc:
            return None
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [swiftc, "-O", str(swift_src), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode == 0 and bin_path.is_file():
            return bin_path
    return None


def run_mac_ax(
    workspace: Path | None,
    args: list[str],
    *,
    launcher: ExecLauncher | None = None,
    timeout_sec: float = 4.0,
) -> dict[str, Any]:
    """Run mac_ax_helper subcommand and return parsed JSON result."""
    helper = ensure_mac_ax_helper(workspace) if launcher is None else Path("mac_ax_helper")
    if helper is None:
        return {"ok": False, "error": "mac_ax_helper unavailable"}
    cmd = [str(helper), *args]
    if launcher is not None:
        rc, out = launcher(cmd)
    else:
        rc, out = _default_launcher(cmd, timeout_sec=timeout_sec)
    if out:
        try:
            data = json.loads(out)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {"ok": rc == 0, "error": out or f"exit {rc}"}


def _default_launcher(cmd: list[str], timeout_sec: float = 1.6) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec)
        return proc.returncode, (proc.stdout or proc.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "live probe timed out"
    except OSError as exc:
        return 1, str(exc)


def _darwin_probe_script(*, target_app: str, include_ui: bool, max_scan: int, max_items: int) -> str:
    escaped_target = target_app.replace("\\", "\\\\").replace('"', '\\"').strip()
    proc_selector = (
        f'first application process whose name is "{escaped_target}"'
        if escaped_target
        else "first application process whose frontmost is true"
    )
    ui_block = ""
    if include_ui:
        ui_block = f"""
  set scanned to 0
  try
    set elems to entire contents of front window of targetProc
    repeat with el in elems
      set scanned to scanned + 1
      if scanned > {int(max_scan)} or (count of uiList) >= {int(max_items)} then exit repeat
      try
        set r to role of el
        if r is in {{"AXButton", "AXTextField", "AXTextArea", "AXStaticText", "AXLink", "AXCell"}} then
          set lbl to ""
          try
            set v to title of el
            if v is not missing value then set lbl to (v as text)
          end try
          if lbl is "" then
            try
              set v to description of el
              if v is not missing value then set lbl to (v as text)
            end try
          end if
          if lbl is "" then
            try
              set v to value of el
              if v is not missing value then set lbl to (v as text)
            end try
          end if
          if lbl is not "" and lbl is not "missing value" then
            set coord to ""
            try
              set p to position of el
              set s to size of el
              if p is not missing value and s is not missing value then
                set cx to ((item 1 of p) + ((item 1 of s) div 2)) as integer
                set cy to ((item 2 of p) + ((item 2 of s) div 2)) as integer
                set coord to ("@(" & cx & "," & cy & ")")
              end if
            end try
            set end of uiList to (r & coord & ":" & text 1 thru (my minlen(length of lbl, 80)) of lbl)
          end if
        end if
      end try
    end repeat
  end try
"""
    return f"""
tell application "System Events"
  set targetProc to {proc_selector}
  set targetName to name of targetProc
  set winTitle to ""
  set uiList to {{}}
  try
    set winTitle to name of front window of targetProc
  end try
{ui_block}
  set appNames to name of every application process whose background only is false
  return targetName & "||" & winTitle & "||" & (my joinList(appNames, ", ")) & "||" & (my joinList(uiList, " | "))
end tell
on minlen(a, b)
  if a < b then return a
  return b
end minlen
on joinList(lst, sep)
  set AppleScript's text item delimiters to sep
  set s to lst as text
  set AppleScript's text item delimiters to ""
  return s
end joinList
""".strip()


def probe_live_ui_state(
    *,
    target_app: str = "",
    max_scan: int = 160,
    max_items: int = 25,
    include_ui: bool = True,
    system_name: str | None = None,
    launcher: ExecLauncher | None = None,
    cache_ttl_sec: float = 1.5,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Capture frontmost app, window title, open GUI apps, active browser URL, and Accessibility items."""
    sys_name = system_name or platform.system()
    clean_target = (target_app or "").strip()
    cache_key = (clean_target.lower(), bool(include_ui), int(max_scan), int(max_items))
    now = time.monotonic()

    if cache_ttl_sec > 0 and launcher is None:
        with _CACHE_LOCK:
            cached = _UI_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) <= cache_ttl_sec:
                return dict(cached[1])

    run = launcher or _default_launcher
    result: dict[str, Any] = {
        "platform": sys_name,
        "frontmost_app": "",
        "frontmost_window": "",
        "active_url": "",
        "running_apps": [],
        "ui_elements": [],
        "captured_at": time.time(),
    }

    if sys_name == "Darwin":
        ax_used = False
        if launcher is None:
            ax_args = ["inspect", "--max-scan", str(max_scan), "--max-items", str(max_items)]
            if clean_target:
                ax_args.extend(["--app", clean_target])
            ax_res = run_mac_ax(workspace, ax_args, timeout_sec=3.0)
            if ax_res.get("ok"):
                ax_used = True
                result["frontmost_app"] = str(ax_res.get("target_app") or ax_res.get("frontmost_app") or "")
                result["frontmost_window"] = str(ax_res.get("frontmost_window") or "")
                result["running_apps"] = [str(a) for a in (ax_res.get("running_apps") or []) if str(a).strip()][:20]
                elems = ax_res.get("elements") or []
                if include_ui and isinstance(elems, list):
                    formatted: list[str] = []
                    for el in elems[:max_items]:
                        if not isinstance(el, dict):
                            continue
                        role = str(el.get("role") or "")
                        lbl = str(el.get("label") or "")
                        if not lbl:
                            continue
                        if "x" in el and "y" in el:
                            formatted.append(f"{role}@({el['x']},{el['y']}):{lbl}")
                        else:
                            formatted.append(f"{role}:{lbl}")
                    result["ui_elements"] = formatted

        if not ax_used:
            script = _darwin_probe_script(
                target_app=clean_target,
                include_ui=include_ui,
                max_scan=max_scan,
                max_items=max_items,
            )
            rc, out = run(["osascript", "-e", script])
            if rc == 0 and out and "||" in out:
                parts = out.split("||", 3)
                result["frontmost_app"] = parts[0].strip()
                result["frontmost_window"] = parts[1].strip() if len(parts) > 1 else ""
                raw_apps = parts[2].strip() if len(parts) > 2 else ""
                raw_ui = parts[3].strip() if len(parts) > 3 else ""
                result["running_apps"] = [a.strip() for a in raw_apps.split(",") if a.strip()][:20]
                result["ui_elements"] = [u.strip() for u in raw_ui.split(" | ") if u.strip()][:max_items]
            else:
                rc2, app_out = run([
                    "osascript",
                    "-e",
                    'tell application "System Events" to get name of first application process whose frontmost is true',
                ])
                if rc2 == 0 and app_out.strip():
                    result["frontmost_app"] = app_out.strip()

        front = str(result.get("frontmost_app") or "")
        url_script = _BROWSER_URL_SCRIPTS.get(front)
        if url_script:
            rc_u, url_out = run(["osascript", "-e", url_script])
            if rc_u == 0 and url_out.strip().startswith(("http://", "https://")):
                result["active_url"] = url_out.strip()[:240]
    elif sys_name == "Windows":
        ps = (
            "Add-Type @'\n"
            "using System;\nusing System.Runtime.InteropServices;\nusing System.Text;\n"
            "public class W { [DllImport(\"user32.dll\")] public static extern IntPtr GetForegroundWindow(); "
            "[DllImport(\"user32.dll\", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, StringBuilder s, int c); }\n'@; "
            "$h=[W]::GetForegroundWindow(); $b=New-Object System.Text.StringBuilder 256; [void][W]::GetWindowText($h,$b,256); "
            "$apps=(Get-Process | Where-Object {$_.MainWindowTitle -ne ''} | Select-Object -First 15 -ExpandProperty ProcessName) -join ', '; "
            "Write-Output ($b.ToString() + '||' + $apps)"
        )
        rc, out = run(["powershell", "-NoProfile", "-Command", ps])
        if rc == 0 and "||" in out:
            win_t, apps_csv = out.split("||", 1)
            result["frontmost_window"] = win_t.strip()
            result["running_apps"] = [a.strip() for a in apps_csv.split(",") if a.strip()][:20]
            if result["running_apps"]:
                result["frontmost_app"] = result["running_apps"][0]
    else:
        rc, out = run(["xdotool", "getactivewindow", "getwindowname"])
        if rc == 0 and out.strip():
            result["frontmost_window"] = out.strip()

    if cache_ttl_sec > 0 and launcher is None:
        with _CACHE_LOCK:
            _UI_CACHE[cache_key] = (now, dict(result))
    return result


def _list_saved_entities(db_path: Path, user_text: str) -> list[dict[str, str]]:
    from nanobot.jarvis.supervisor import EntityStore

    store = EntityStore(db_path)
    matched = store.match_entities_in_prompt(user_text or "", limit=6)
    seen = {e.alias for e in matched}
    combined = list(matched)
    for rec in store.list_entities():
        if rec.alias not in seen:
            combined.append(rec)
            seen.add(rec.alias)
        if len(combined) >= 10:
            break
    return [
        {
            "alias": r.alias,
            "type": r.entity_type,
            "channel": r.channel,
            "target": r.canonical_target,
            "display_name": r.display_name,
        }
        for r in combined
    ]


def collect_live_desktop_state(
    workspace: Path,
    user_text: str = "",
    *,
    target_app: str = "",
    include_ui: bool = True,
    system_name: str | None = None,
    launcher: ExecLauncher | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Assemble live desktop UI telemetry plus trusted SQLite receipts, pending tickets, and entities."""
    ui = probe_live_ui_state(
        target_app=target_app,
        include_ui=include_ui,
        system_name=system_name,
        launcher=launcher,
        cache_ttl_sec=1.5 if use_cache else 0.0,
        workspace=workspace,
    )
    db_path = Path(workspace) / "jarvis_state.db"
    recent_receipts: list[dict[str, Any]] = []
    pending_tickets: list[dict[str, Any]] = []
    saved_entities: list[dict[str, str]] = []
    if db_path.exists():
        try:
            recent = PostConditionVerifier(db_path).list_recent(limit=5)
            now = time.time()
            for r in recent:
                age_s = max(0, int(now - float(r.get("ts") or now)))
                recent_receipts.append({
                    "age_sec": age_s,
                    "tool": str(r.get("tool_name") or ""),
                    "action": str(r.get("action") or ""),
                    "ok": bool(r.get("ok")),
                    "evidence": str(r.get("evidence") or r.get("error_message") or "")[:120],
                })
        except Exception:
            pass
        try:
            for t in PermissionGate(db_path).list_pending()[:5]:
                pending_tickets.append({
                    "ticket_id": str(t.get("ticket_id") or ""),
                    "tool_name": str(t.get("tool_name") or ""),
                    "summary": str(t.get("action_summary") or "")[:120],
                })
        except Exception:
            pass
        try:
            saved_entities = _list_saved_entities(db_path, user_text)
        except Exception:
            pass

    ui["recent_receipts"] = recent_receipts
    ui["pending_tickets"] = pending_tickets
    ui["saved_entities"] = saved_entities
    if launcher is None and (system_name or platform.system()) == "Darwin":
        installed = discover_installed_apps(system_name=system_name)
        ui["installed_apps"] = sorted(set(installed.values()))[:45]
        ui["permissions"] = probe_accessibility_permissions(system_name=system_name)
    return ui


def format_live_desktop_context(state: dict[str, Any]) -> RuntimeContextBlock:
    """Format compact, token-efficient live desktop & Accessibility state safely."""
    lines: list[str] = [
        f"Live System & Accessibility State ({state.get('platform') or platform.system()}):",
    ]
    front_app = str(state.get("frontmost_app") or "").strip()
    running = [str(a) for a in (state.get("running_apps") or []) if str(a).strip()]
    if front_app or running:
        lines.append(f"- Frontmost: {front_app or 'unknown'} | Running Apps: {', '.join(running[:12]) or 'none'}")

    perms = state.get("permissions") or {}
    if perms:
        lines.append(
            f"- Core Permissions: accessibility={perms.get('accessibility')}, screen_recording={perms.get('screen_recording')}"
        )

    installed = [str(a) for a in (state.get("installed_apps") or []) if str(a).strip()]
    if installed:
        lines.append(f"- Installed Apps ({len(installed)}): {', '.join(installed[:25])}")

    recent = state.get("recent_receipts") or []
    if recent:
        summary = "; ".join(
            f"{r['action']}({'ok' if r['ok'] else 'fail'}, {r['age_sec']}s ago)"
            for r in recent[:3]
        )
        lines.append(f"- Recent Actions: {summary}")

    pending = state.get("pending_tickets") or []
    if pending:
        tickets = "; ".join(f"{p['ticket_id']}:{p['tool_name']}" for p in pending[:3])
        lines.append(f"- Pending Tickets: {tickets}")

    entities = state.get("saved_entities") or []
    if entities:
        ent_str = "; ".join(
            f"{e['alias']} ({e['type']}{':' + e['channel'] if e['channel'] else ''}) -> {e['target']}"
            for e in entities[:6]
        )
        lines.append(f"- Known Contacts/Entities: {ent_str}")

    lines.append(
        "- Execution Plan: for chats use desktop_control(action='read_chat', target='WhatsApp::<Chat>') or click_ui/inspect_ui; "
        "for unlisted/garbled app names ask to clarify rather than guessing."
    )

    untrusted_parts: list[str] = []
    front_win = str(state.get("frontmost_window") or "").strip()
    if front_win:
        untrusted_parts.append(f"window={front_win}")
    active_url = str(state.get("active_url") or "").strip()
    if active_url:
        untrusted_parts.append(f"url={active_url}")
    ui_items = [str(u) for u in (state.get("ui_elements") or []) if str(u).strip()]
    if ui_items:
        untrusted_parts.append("ui=" + " | ".join(ui_items[:12]))

    body = wrap_runtime_context_lines(lines)
    if untrusted_parts:
        body = f"{body}\n{tag_untrusted_text('live_desktop_ui', json.dumps(untrusted_parts, ensure_ascii=False))}"
    return RuntimeContextBlock(source="live_desktop", content=body)
