"""Compact macOS Accessibility, Browser History, and Wait-Until-Ready helper for OpenClaw + Jane."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure standalone CLI invocation works regardless of working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_BROWSER_APP_NAMES = ("Comet", "Safari", "Google Chrome")

# Common ASR homophone expansions so spoken queries match browser/app entities reliably.
_ASR_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "sinky": ("syncy",),
    "synkey": ("syncy",),
    "synckey": ("syncy",),
    "synci": ("syncy",),
    "sinki": ("syncy",),
    "sync": ("syncy",),
    "comment": ("comet",),
    "locks": ("logs",),
}

_WEB_HISTORY_HINT_RE = re.compile(
    r"\b(?:history|youtube|yt|comet|comment|browser|tab|tabs|web|site|url|link|watch|watched|"
    r"search|searched|syncy|sinky|synckey|sync|app|open|kholo|check|explore|last|recent)\b",
    re.IGNORECASE,
)

_CHROMIUM_HISTORY_PATHS: tuple[tuple[str, Path], ...] = (
    ("Comet", Path.home() / "Library" / "Application Support" / "Comet" / "Default" / "History"),
    ("Chrome", Path.home() / "Library" / "Application Support" / "Google" / "Chrome" / "Default" / "History"),
)

_WEBKIT_EPOCH_OFFSET_US = 11_644_473_600 * 1_000_000


def _run_osascript(script: str, *, timeout: float = 2.5) -> str:
    if sys.platform != "darwin":
        return ""
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except (subprocess.TimeoutExpired, OSError):
        return ""


def _webkit_time_to_iso(webkit_us: int | float | None) -> str:
    if not webkit_us or webkit_us <= _WEBKIT_EPOCH_OFFSET_US:
        return ""
    unix_ts = (float(webkit_us) - _WEBKIT_EPOCH_OFFSET_US) / 1_000_000.0
    try:
        return datetime.fromtimestamp(unix_ts, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
    except (OSError, OverflowError, ValueError):
        return ""


def expand_search_terms(query: str) -> list[str]:
    """Extract normalized search tokens plus ASR homophone aliases (preserving order)."""
    raw_words = re.findall(r"[a-zA-Z0-9._-]{2,}", (query or "").lower())
    stop = {
        "hey", "jane", "open", "the", "my", "web", "app", "application", "please",
        "check", "explore", "take", "reference", "from", "and", "with", "for", "that",
        "this", "what", "is", "are", "was", "currently", "on", "in", "to", "history",
        "comment", "comet", "kholo", "batao", "show", "tell", "me", "mac", "actually",
    }
    seen: list[str] = []
    for w in raw_words:
        if w in stop:
            continue
        if w not in seen:
            seen.append(w)
        for alias in _ASR_EXPANSIONS.get(w, ()):
            if alias not in seen:
                seen.append(alias)
    for idx in range(len(raw_words) - 1):
        joined = raw_words[idx] + raw_words[idx + 1]
        if joined in _ASR_EXPANSIONS:
            for alias in _ASR_EXPANSIONS[joined]:
                if alias not in seen:
                    seen.append(alias)
        if raw_words[idx] == "sync" and raw_words[idx + 1] == "key" and "syncy" not in seen:
            seen.append("syncy")
    return seen


def get_running_apps_fast() -> list[str]:
    """List visible GUI applications via Peekaboo (preferred) or System Events."""
    peekaboo_bin = shutil.which("peekaboo")
    if peekaboo_bin:
        try:
            proc = subprocess.run(
                [peekaboo_bin, "app", "list", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=2.5,
            )
            if proc.returncode == 0:
                payload = json.loads(proc.stdout)
                apps = ((payload.get("data") or {}).get("apps")) or []
                names = [str(a.get("name")).strip() for a in apps if isinstance(a, dict) and a.get("name")]
                if names:
                    return names
        except Exception:
            pass

    out = _run_osascript(
        'tell application "System Events" to get name of every application process whose background only is false'
    )
    return [part.strip() for part in out.split(",") if part.strip()]


def get_frontmost_window_info() -> dict[str, str]:
    """Return active foreground app name and focused window title cleanly."""
    script = (
        'tell application "System Events"\n'
        "  set p to first application process whose frontmost is true\n"
        "  set appName to name of p\n"
        '  set winTitle to ""\n'
        "  try\n"
        '    if (count of windows of p) > 0 then set winTitle to (name of front window of p as text)\n'
        "  end try\n"
        '  return appName & tab & winTitle\n'
        "end tell"
    )
    out = _run_osascript(script, timeout=2.5)
    if "\t" in out:
        app_name, win_title = out.split("\t", 1)
        return {"frontmost_app": app_name.strip(), "frontmost_window": win_title.strip()}
    return {"frontmost_app": out.strip(), "frontmost_window": ""}


def get_open_browser_tabs(
    running_apps: list[str] | None = None,
    *,
    limit_per_browser: int = 40,
) -> dict[str, list[dict[str, str]]]:
    """Collect open tab titles and URLs from active macOS browsers via AppleScript (active tab first)."""
    active_set = {a.lower() for a in (running_apps or [])}
    tabs_by_browser: dict[str, list[dict[str, str]]] = {}

    for browser in _BROWSER_APP_NAMES:
        if running_apps is not None and browser.lower() not in active_set:
            continue
        script = (
            f'tell application "{browser}"\n'
            '  set outLines to {}\n'
            '  try\n'
            '    set actTab to active tab of front window\n'
            '    set end of outLines to ((name of actTab as text) & "\t" & (URL of actTab as text))\n'
            '  end try\n'
            '  repeat with w in windows\n'
            '    repeat with t in tabs of w\n'
            '      try\n'
            '        set end of outLines to ((name of t as text) & "\t" & (URL of t as text))\n'
            '      end try\n'
            '    end repeat\n'
            '  end repeat\n'
            '  set AppleScript\'s text item delimiters to linefeed\n'
            '  return outLines as text\n'
            'end tell'
        )
        raw = _run_osascript(script, timeout=2.5)
        if not raw:
            continue
        entries: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for line in raw.splitlines():
            if "\t" not in line:
                continue
            title, url = line.split("\t", 1)
            url_clean = url.strip()
            if not url_clean or url_clean in seen_urls:
                continue
            seen_urls.add(url_clean)
            entries.append({"title": title.strip()[:120], "url": url_clean[:240]})
            if len(entries) >= limit_per_browser:
                break
        if entries:
            tabs_by_browser[browser] = entries
    return tabs_by_browser


def get_present_screen_state() -> dict[str, Any]:
    """Capture a lightweight, real-time snapshot of the Mac's frontmost window, apps, and browser tabs."""
    front = get_frontmost_window_info()
    running = get_running_apps_fast()
    tabs = get_open_browser_tabs(running)
    return {
        "frontmost_app": front.get("frontmost_app", ""),
        "frontmost_window": front.get("frontmost_window", ""),
        "running_apps": running,
        "open_tabs": tabs,
    }


def search_browser_history(
    query: str = "",
    *,
    browser: str = "all",
    limit: int = 10,
    history_dbs: tuple[tuple[str, Path], ...] | None = None,
) -> list[dict[str, Any]]:
    """Query readable Chromium-family browser History SQLite DBs safely via read-only snapshot."""
    dbs = history_dbs or _CHROMIUM_HISTORY_PATHS
    q_lower = (query or "").lower()
    terms = expand_search_terms(query)
    wants_youtube = any(k in q_lower for k in ("youtube", "yt", "video", "watch"))
    if wants_youtube and "youtube" not in terms:
        terms.insert(0, "youtube")

    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for b_name, db_path in dbs:
        if browser != "all" and browser.lower() != b_name.lower():
            continue
        if not db_path.is_file():
            continue
        try:
            with tempfile.TemporaryDirectory(prefix="jane_hist_") as td:
                snap = Path(td) / "History"
                shutil.copy2(db_path, snap)
                conn = sqlite3.connect(snap)
                try:
                    if terms:
                        clauses: list[str] = []
                        params: list[str] = []
                        for term in terms[:6]:
                            like = f"%{term}%"
                            clauses.append("(lower(url) LIKE ? OR lower(title) LIKE ?)")
                            params.extend([like, like])
                        sql = (
                            "SELECT url, title, visit_count, last_visit_time FROM urls "
                            f"WHERE {' OR '.join(clauses)} "
                            "ORDER BY last_visit_time DESC LIMIT ?"
                        )
                        params_all: tuple[Any, ...] = (*params, max(limit * 2, 12))
                        rows = conn.execute(sql, params_all).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT url, title, visit_count, last_visit_time FROM urls "
                            "ORDER BY last_visit_time DESC LIMIT ?",
                            (limit,),
                        ).fetchall()
                finally:
                    conn.close()
        except (OSError, sqlite3.Error):
            continue

        for url, title, visits, last_visit in rows:
            url_s = str(url or "").strip()
            if not url_s or url_s in seen_urls:
                continue
            seen_urls.add(url_s)
            results.append(
                {
                    "browser": b_name,
                    "url": url_s[:240],
                    "title": str(title or "").strip()[:120],
                    "visits": int(visits or 0),
                    "visited_at": _webkit_time_to_iso(last_visit),
                    "_raw_ts": int(last_visit or 0),
                }
            )

    results.sort(key=lambda r: r.pop("_raw_ts", 0), reverse=True)
    return results[:limit]


def discover_local_targets(query: str, *, search_roots: tuple[Path, ...] | None = None, limit: int = 8) -> list[str]:
    """Perform a fast, non-recursive top-level lookup in Applications/Downloads/Desktop/Documents."""
    terms = expand_search_terms(query)
    if not terms:
        return []
    roots = search_roots or (
        Path("/Applications"),
        Path.home() / "Applications",
        Path.home() / "Downloads",
        Path.home() / "Desktop",
        Path.home() / "Documents",
    )
    matches: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            for item in root.iterdir():
                low = item.name.lower()
                if any(t in low for t in terms):
                    matches.append(str(item))
                    if len(matches) >= limit:
                        return matches
        except OSError:
            continue
    return matches


def pick_preferred_browser(running_apps: list[str] | None = None, frontmost_app: str = "") -> str:
    """Choose the best active macOS browser, preferring frontmost or running Comet/Chrome/Safari."""
    if frontmost_app in _BROWSER_APP_NAMES:
        return frontmost_app
    running_low = {a.lower(): a for a in (running_apps or get_running_apps_fast())}
    for candidate in ("comet", "google chrome", "safari"):
        if candidate in running_low:
            return running_low[candidate]
    return "Safari"


def wait_for_screen_ready(
    *,
    app: str = "",
    url_contains: str = "",
    timeout: float = 8.0,
    poll_interval: float = 0.35,
) -> dict[str, Any]:
    """Poll frontmost window & active browser tabs quickly until target finishes loading."""
    t0 = time.monotonic()
    deadline = t0 + max(1.0, timeout)
    target_app_low = app.strip().lower()
    target_url_low = url_contains.strip().lower()
    host = re.sub(r"^https?://", "", target_url_low).split("/", 1)[0] if target_url_low else ""
    last_sig = ""
    stable_count = 0
    latest_state: dict[str, Any] = {}

    def _poll_snapshot() -> dict[str, Any]:
        if app and app in _BROWSER_APP_NAMES:
            front = get_frontmost_window_info()
            tabs = get_open_browser_tabs([app], limit_per_browser=50)
            if front.get("frontmost_app") or tabs:
                return {
                    "frontmost_app": front.get("frontmost_app", ""),
                    "frontmost_window": front.get("frontmost_window", ""),
                    "running_apps": [app],
                    "open_tabs": tabs,
                }
        return get_present_screen_state()

    while True:
        latest_state = _poll_snapshot()
        front_app = latest_state.get("frontmost_app", "")
        front_win = latest_state.get("frontmost_window", "")
        open_tabs = latest_state.get("open_tabs", {})

        app_matched = not target_app_low or target_app_low in front_app.lower()
        tab_match: dict[str, str] | None = None
        if target_url_low:
            for needle in (target_url_low, host):
                if not needle:
                    continue
                for b_name, tabs in open_tabs.items():
                    for t in tabs:
                        if needle in t.get("url", "").lower():
                            tab_match = {"browser": b_name, **t}
                            break
                    if tab_match:
                        break
                if tab_match:
                    break

        loading_hint = "loading" in front_win.lower() or (
            tab_match is not None and tab_match.get("title", "").lower() in {"", "untitled", "loading..."}
        )

        # Safari exposes document.readyState directly when JS from Apple Events is enabled
        safari_ready = True
        if front_app == "Safari" and (target_url_low or target_app_low == "safari"):
            js_state = _run_osascript(
                'tell application "Safari" to do JavaScript "document.readyState" in current tab of window 1',
                timeout=1.2,
            )
            if js_state and js_state != "complete":
                safari_ready = False

        sig = json.dumps({"f": front_app, "w": front_win, "t": tab_match}, sort_keys=True)
        if sig == last_sig:
            stable_count += 1
        else:
            last_sig = sig
            stable_count = 0

        ready_now = (
            app_matched
            and (not target_url_low or tab_match is not None)
            and not loading_hint
            and safari_ready
            and stable_count >= 1
        )
        if ready_now or time.monotonic() >= deadline:
            return {
                "ok": bool(app_matched and (not target_url_low or tab_match is not None)),
                "ready": bool(ready_now),
                "waited_s": round(time.monotonic() - t0, 2),
                "matched_tab": tab_match,
                "frontmost_app": front_app,
                "frontmost_window": front_win,
                "open_tabs": {k: v[:8] for k, v in open_tabs.items()},
            }
        time.sleep(poll_interval)


def open_and_wait(target: str, *, browser: str = "auto", timeout: float = 8.0) -> dict[str, Any]:
    """Open a URL or macOS application cleanly, wait until loaded/ready, and return final state."""
    clean = (target or "").strip()
    if not clean:
        return {"ok": False, "error": "target cannot be empty"}

    state = get_present_screen_state()
    if clean.startswith(("http://", "https://")):
        chosen_browser = (
            pick_preferred_browser(state.get("running_apps"), state.get("frontmost_app", ""))
            if browser == "auto"
            else browser
        )
        if sys.platform == "darwin":
            if chosen_browser == "Safari":
                _run_osascript(
                    f'tell application "Safari"\n  activate\n  if (count of windows) = 0 then make new document\n  set URL of current tab of window 1 to "{clean}"\nend tell',
                    timeout=3.0,
                )
            else:
                subprocess.run(["open", "-a", chosen_browser, clean], check=False, timeout=4.0)
        return wait_for_screen_ready(app=chosen_browser, url_contains=clean, timeout=timeout)

    if sys.platform == "darwin":
        subprocess.run(["open", "-a", clean], check=False, timeout=4.0)
    return wait_for_screen_ready(app=clean, timeout=timeout)


def build_structured_voice_packet(user_prompt: str) -> str:
    """Build a compact structured context envelope so OpenClaw executes in 1-2 turns without guessing."""
    prompt_clean = (user_prompt or "").strip()
    state = get_present_screen_state()
    running_str = ", ".join(state.get("running_apps") or []) or "unknown"

    tab_lines: list[str] = []
    for b_name, tabs in (state.get("open_tabs") or {}).items():
        for t in tabs[:4]:
            tab_lines.append(f"{b_name}: {t['title']} ({t['url']})")

    history_lines: list[str] = []
    local_matches: list[str] = []
    if _WEB_HISTORY_HINT_RE.search(prompt_clean):
        hist_hits = search_browser_history(prompt_clean, limit=6)
        for h in hist_hits:
            when = f" [{h['visited_at']}]" if h.get("visited_at") else ""
            history_lines.append(f"{h['browser']}{when}: {h['title'] or '(untitled)'} -> {h['url']}")
        local_matches = discover_local_targets(prompt_clean, limit=5)

    preferred_browser = pick_preferred_browser(
        state.get("running_apps"), state.get("frontmost_app", "")
    )
    helper_cmd = f"{sys.executable} {Path(__file__).resolve()}"

    lines = [
        "[SCREEN_STATE]",
        f"frontmost_app: {state.get('frontmost_app') or 'unknown'}",
        f"frontmost_window: {state.get('frontmost_window') or 'none'}",
        f"preferred_browser: {preferred_browser}",
        f"running_apps: {running_str}",
    ]
    if tab_lines:
        lines.append("open_tabs: " + " | ".join(tab_lines[:6]))
    if history_lines:
        lines.append("browser_history_hits: " + " | ".join(history_lines[:6]))
    if local_matches:
        lines.append("local_matches: " + ", ".join(local_matches))
    lines.extend(
        [
            "[OPENCLAW_EXEC_POLICY]",
            f"- For web/URLs, apps, UI checks, or waiting until pages finish loading, run `{helper_cmd}` via exec:",
            '  * Open URL/app & wait ready: `open-and-wait "<url_or_app>" --browser auto --timeout 7`',
            '  * Query browser/YouTube history: `history --query "<keywords>" --limit 10`',
            '  * Wait for slow UI/app: `wait-ready --app "<name>" --timeout 7`',
            "  * Live screen state: `present-state` | UI controls: `peekaboo app list --json`, `peekaboo window list --app \"<name>\" --json`, `osascript`",
            "- NEVER run `find ~` or `grep -r ~/`. Always verify final screen state before replying in 1-3 plain spoken sentences.",
            "[USER_COMMAND]",
            prompt_clean,
        ]
    )
    return "\n".join(lines)


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Jane/OpenClaw macOS Accessibility & Wait Helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("present-state", help="Print live frontmost app, running apps, and open browser tabs")

    p_hist = sub.add_parser("history", help="Query local Comet/Chrome browser history")
    p_hist.add_argument("--query", default="")
    p_hist.add_argument("--browser", default="all")
    p_hist.add_argument("--limit", type=int, default=10)

    p_open = sub.add_parser("open-and-wait", help="Open app/URL in active browser and wait until ready")
    p_open.add_argument("target")
    p_open.add_argument("--browser", default="auto")
    p_open.add_argument("--timeout", type=float, default=8.0)

    p_wait = sub.add_parser("wait-ready", help="Wait for an app/tab on screen to finish loading")
    p_wait.add_argument("--app", default="")
    p_wait.add_argument("--url-contains", default="")
    p_wait.add_argument("--timeout", type=float, default=8.0)

    args = parser.parse_args()
    if args.cmd == "present-state":
        print(json.dumps(get_present_screen_state(), ensure_ascii=False, indent=2))
    elif args.cmd == "history":
        print(json.dumps(search_browser_history(args.query, browser=args.browser, limit=args.limit), ensure_ascii=False, indent=2))
    elif args.cmd == "open-and-wait":
        print(json.dumps(open_and_wait(args.target, browser=args.browser, timeout=args.timeout), ensure_ascii=False, indent=2))
    elif args.cmd == "wait-ready":
        print(json.dumps(wait_for_screen_ready(app=args.app, url_contains=args.url_contains, timeout=args.timeout), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli_main()
