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
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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

_INVALID_PAGE_TITLE_RE = re.compile(
    r"^(?:page not found|404\b|not found|this site can'?t be reached|just a moment|"
    r"access denied|forbidden|bad gateway|service unavailable|error\s*\d{3}\b)",
    re.IGNORECASE,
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
    """List visible GUI applications via fast System Events (~40ms) with Peekaboo fallback."""
    out = _run_osascript(
        'tell application "System Events" to get name of every application process whose background only is false'
    )
    if out:
        return [part.strip() for part in out.split(",") if part.strip()]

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
    return []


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


def is_invalid_page_title(title: str) -> bool:
    """Return True when a recorded or live tab title indicates a 404/error/blocked page."""
    return bool(_INVALID_PAGE_TITLE_RE.match((title or "").strip()))


def search_browser_history(
    query: str = "",
    *,
    browser: str = "all",
    limit: int = 10,
    include_errors: bool = False,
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
                        params_all: tuple[Any, ...] = (*params, max(limit * 3, 20))
                        rows = conn.execute(sql, params_all).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT url, title, visit_count, last_visit_time FROM urls "
                            "ORDER BY last_visit_time DESC LIMIT ?",
                            (max(limit * 2, 15),),
                        ).fetchall()
                finally:
                    conn.close()
        except (OSError, sqlite3.Error):
            continue

        for url, title, visits, last_visit in rows:
            url_s = str(url or "").strip()
            title_s = str(title or "").strip()[:120]
            if not url_s or url_s in seen_urls:
                continue
            if not include_errors and is_invalid_page_title(title_s):
                continue
            seen_urls.add(url_s)
            results.append(
                {
                    "browser": b_name,
                    "url": url_s[:240],
                    "title": title_s,
                    "visits": int(visits or 0),
                    "visited_at": _webkit_time_to_iso(last_visit),
                    "_raw_ts": int(last_visit or 0),
                }
            )

    results.sort(key=lambda r: r.pop("_raw_ts", 0), reverse=True)
    return results[:limit]


def infer_github_username(history_dbs: tuple[tuple[str, Path], ...] | None = None) -> str:
    """Infer the user's primary GitHub handle from Comet/Chrome history or local git config."""
    dbs = history_dbs or _CHROMIUM_HISTORY_PATHS
    counts: dict[str, int] = {}
    for _, db_path in dbs:
        if not db_path.is_file():
            continue
        try:
            with tempfile.TemporaryDirectory(prefix="jane_ghuser_") as td:
                snap = Path(td) / "History"
                shutil.copy2(db_path, snap)
                conn = sqlite3.connect(snap)
                try:
                    rows = conn.execute(
                        "SELECT url, visit_count FROM urls WHERE lower(url) LIKE '%github.com/%' ORDER BY visit_count DESC LIMIT 60"
                    ).fetchall()
                finally:
                    conn.close()
            for url, visits in rows:
                u = str(url or "")
                m_auth = re.search(r"author(?:%3A|:)([a-zA-Z0-9-]+)", u)
                if m_auth:
                    u_name = m_auth.group(1)
                    counts[u_name] = counts.get(u_name, 0) + int(visits or 1) * 5
                m_prof = re.match(r"^https?://github\.com/([a-zA-Z0-9-]+)(?:\?tab=|$)", u)
                if m_prof and m_prof.group(1).lower() not in {"settings", "pulls", "issues", "explore", "marketplace", "notifications", "login", "features"}:
                    u_name = m_prof.group(1)
                    counts[u_name] = counts.get(u_name, 0) + int(visits or 1) * 2
        except (OSError, sqlite3.Error):
            continue
    if counts:
        return max(counts.items(), key=lambda kv: kv[1])[0]
    try:
        proc = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "remote", "get-url", "origin"],
            capture_output=True, text=True, check=False, timeout=2.0,
        )
        m_rem = re.search(r"github\.com[:/]([a-zA-Z0-9-]+)/", proc.stdout or "")
        if m_rem:
            return m_rem.group(1)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def search_github_prs(
    username: str = "",
    *,
    state: str = "merged",
    limit: int = 6,
    timeout: float = 4.0,
) -> list[dict[str, Any]]:
    """Query live GitHub public PRs via GitHub Search API, falling back to valid browser PR history."""
    user = (username or "").strip() or infer_github_username()
    if user:
        qualifiers = [f"author:{user}", "is:pr"]
        if state == "merged":
            qualifiers.append("is:merged")
        elif state in {"open", "closed"}:
            qualifiers.append(f"is:{state}")
        q = urllib.parse.quote(" ".join(qualifiers))
        api_url = f"https://api.github.com/search/issues?q={q}&sort=updated&per_page={max(1, min(limit, 15))}"
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "JaneVoiceAssistant/1.0", "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                out: list[dict[str, Any]] = []
                for item in payload.get("items", []):
                    html_url = str(item.get("html_url") or "")
                    repo_url = str(item.get("repository_url") or "")
                    repo_name = "/".join(repo_url.rsplit("/", 2)[-2:]) if "/" in repo_url else ""
                    out.append(
                        {
                            "title": str(item.get("title") or "").strip()[:120],
                            "url": html_url,
                            "repo": repo_name,
                            "state": "merged" if (item.get("pull_request") or {}).get("merged_at") else str(item.get("state") or ""),
                            "updated_at": str(item.get("updated_at") or "")[:10],
                        }
                    )
                if out:
                    return out
        except Exception:
            pass

    hist = search_browser_history("github.com /pull/", limit=limit * 2)
    return [
        {"title": h["title"], "url": h["url"], "repo": "", "state": "history", "updated_at": h["visited_at"]}
        for h in hist
        if "/pull/" in h["url"]
    ][:limit]


def check_url_health(url: str, *, timeout: float = 3.0) -> dict[str, Any]:
    """Quickly verify a public URL does not return HTTP 404/410/5xx before opening."""
    clean = (url or "").strip()
    if not clean.startswith(("http://", "https://")):
        return {"url": clean, "ok": False, "status": 0, "error": "invalid URL scheme"}
    parsed = urllib.parse.urlparse(clean)
    if parsed.hostname in {"127.0.0.1", "localhost", "::1"}:
        return {"url": clean, "ok": True, "status": 200}

    for method in ("HEAD", "GET"):
        req = urllib.request.Request(
            clean,
            method=method,
            headers={"User-Agent": "Mozilla/5.0 JaneVoiceAssistant/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = int(getattr(resp, "status", 200) or 200)
                return {"url": clean, "ok": code < 400, "status": code}
        except urllib.error.HTTPError as exc:
            if exc.code == 405 and method == "HEAD":
                continue
            if exc.code in {401, 403}:
                # Auth-protected web apps still load validly in the user's browser session.
                return {"url": clean, "ok": True, "status": exc.code}
            return {"url": clean, "ok": False, "status": exc.code, "error": f"HTTP {exc.code} {exc.reason}"}
        except Exception as exc:
            if method == "HEAD":
                continue
            return {"url": clean, "ok": False, "status": 0, "error": str(exc)}
    return {"url": clean, "ok": True, "status": 200}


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

    while True:
        latest_state = get_present_screen_state()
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

        loading_hint = (
            "loading" in front_win.lower()
            or "just a moment" in front_win.lower()
            or (
                tab_match is not None
                and (
                    tab_match.get("title", "").lower() in {"", "untitled", "loading...", "just a moment..."}
                    or is_invalid_page_title(tab_match.get("title", ""))
                )
            )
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
    """Open a single URL or macOS application cleanly, validating HTTP health and load readiness."""
    clean = (target or "").strip()
    if not clean:
        return {"ok": False, "error": "target cannot be empty"}
    if clean.startswith(("http://", "https://")):
        return open_many_and_wait([clean], browser=browser, timeout=timeout)

    if sys.platform == "darwin":
        subprocess.run(["open", "-a", clean], check=False, timeout=4.0)
    return wait_for_screen_ready(app=clean, timeout=timeout)


def open_many_and_wait(targets: list[str], *, browser: str = "auto", timeout: float = 8.0) -> dict[str, Any]:
    """Validate multiple URLs concurrently, open all valid URLs in browser tabs, and wait until loaded."""
    urls = [u.strip() for u in targets if (u or "").strip()]
    if not urls:
        return {"ok": False, "error": "No URLs provided to open."}

    with ThreadPoolExecutor(max_workers=min(4, len(urls))) as pool:
        health_results = list(pool.map(check_url_health, urls))

    valid_urls = [r["url"] for r in health_results if r.get("ok")]
    invalid_targets = [r for r in health_results if not r.get("ok")]
    if not valid_urls:
        reasons = "; ".join(f"{r['url']} ({r.get('error', 'invalid')})" for r in invalid_targets)
        return {
            "ok": False,
            "ready": False,
            "error": f"Refused to open broken URL(s): {reasons}",
            "invalid_targets": invalid_targets,
            "opened_tabs": [],
        }

    state = get_present_screen_state()
    chosen_browser = (
        pick_preferred_browser(state.get("running_apps"), state.get("frontmost_app", ""))
        if browser == "auto"
        else browser
    )
    if sys.platform == "darwin":
        if chosen_browser == "Safari":
            for idx, u in enumerate(valid_urls):
                if idx == 0:
                    _run_osascript(
                        f'tell application "Safari"\n  activate\n  if (count of windows) = 0 then make new document\n  set URL of current tab of window 1 to "{u}"\nend tell',
                        timeout=3.0,
                    )
                else:
                    _run_osascript(
                        f'tell application "Safari" to tell window 1 to make new tab with properties {{URL:"{u}"}}',
                        timeout=3.0,
                    )
        else:
            subprocess.run(["open", "-a", chosen_browser, *valid_urls], check=False, timeout=5.0)

    wait_res = wait_for_screen_ready(app=chosen_browser, url_contains=valid_urls[-1], timeout=timeout)
    tabs_after = (wait_res.get("open_tabs") or {}).get(chosen_browser, [])
    opened_tabs: list[dict[str, str]] = []
    for u in valid_urls:
        host = re.sub(r"^https?://", "", u.lower())
        match = next((t for t in tabs_after if host in t.get("url", "").lower()), None)
        if match is not None and is_invalid_page_title(match.get("title", "")):
            invalid_targets.append({"url": u, "ok": False, "error": match.get("title", "Error page")})
        else:
            opened_tabs.append(match or {"url": u, "title": ""})

    return {
        "ok": bool(opened_tabs),
        "ready": bool(wait_res.get("ready")),
        "browser": chosen_browser,
        "waited_s": wait_res.get("waited_s", 0.0),
        "matched_tab": wait_res.get("matched_tab"),
        "opened_tabs": opened_tabs,
        "invalid_targets": invalid_targets,
        "frontmost_app": wait_res.get("frontmost_app", ""),
        "frontmost_window": wait_res.get("frontmost_window", ""),
    }


def close_app_and_wait(app_name: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """Quit a macOS application cleanly and verify it exited."""
    clean = (app_name or "").strip()
    if not clean:
        return {"ok": False, "error": "app name cannot be empty"}
    if sys.platform == "darwin":
        _run_osascript(f'tell application "{clean}" to quit', timeout=2.5)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            running = {a.lower() for a in get_running_apps_fast()}
            if clean.lower() not in running:
                return {"ok": True, "closed": clean}
            time.sleep(0.3)
    return {"ok": True, "closed": clean}


def extract_pdf_text(
    query_or_path: str,
    *,
    max_pages: int = 4,
    max_chars: int = 2400,
    search_roots: tuple[Path, ...] | None = None,
) -> dict[str, Any]:
    """Find a matching PDF locally (shallow search) and extract bounded text via pypdf cleanly."""
    clean = (query_or_path or "").strip()
    target_path: Path | None = None
    p_cand = Path(clean).expanduser()
    if p_cand.is_file() and p_cand.suffix.lower() == ".pdf":
        target_path = p_cand
    else:
        for hit in discover_local_targets(clean, search_roots=search_roots, limit=8):
            hp = Path(hit)
            if hp.is_file() and hp.suffix.lower() == ".pdf":
                target_path = hp
                break
    if target_path is None:
        return {"ok": False, "error": f"No PDF matching '{clean}' found in Downloads, Desktop, or Documents."}

    try:
        import pypdf

        reader = pypdf.PdfReader(str(target_path))
        chunks: list[str] = []
        total = 0
        for page in reader.pages[:max_pages]:
            txt = " ".join((page.extract_text() or "").split())
            if not txt:
                continue
            rem = max_chars - total
            if rem <= 0:
                break
            chunks.append(txt[:rem])
            total += len(chunks[-1])
        combined = "\n".join(chunks).strip()
        if not combined:
            return {"ok": False, "path": str(target_path), "error": "PDF contains no extractable text (possibly scanned images)."}
        return {
            "ok": True,
            "path": str(target_path),
            "name": target_path.name,
            "pages_total": len(reader.pages),
            "text": combined[:max_chars],
        }
    except Exception as exc:
        return {"ok": False, "path": str(target_path), "error": str(exc)}


def build_structured_voice_packet(
    user_prompt: str,
    *,
    recent_turns: list[str] | None = None,
    last_urls: list[str] | None = None,
) -> str:
    """Build an ultra-compact structured packet (~220-650 chars, or bounded PDF excerpt) to minimize tokens."""
    prompt_clean = (user_prompt or "").strip()
    state = get_present_screen_state()
    running_str = ", ".join(state.get("running_apps") or []) or "unknown"
    preferred_browser = pick_preferred_browser(state.get("running_apps"), state.get("frontmost_app", ""))

    low = prompt_clean.lower()
    tab_lines: list[str] = []
    if any(k in low for k in ("tab", "browser", "comet", "comment", "safari", "chrome", "movie", "opened", "open", "page", "leetcode", "codeforces")):
        for b_name, tabs in (state.get("open_tabs") or {}).items():
            for t in tabs:
                if "127.0.0.1:8767" in t.get("url", ""):
                    continue
                tab_lines.append(f"{b_name}:{t['title'][:40]}({t['url'][:70]})")
                if len(tab_lines) >= 4:
                    break
            if len(tab_lines) >= 4:
                break

    history_lines: list[str] = []
    pr_lines: list[str] = []
    local_matches: list[str] = []
    pdf_block = ""

    if any(k in low for k in ("pdf", "report", "document", "analyze", "analyse", "brief")):
        pdf_res = extract_pdf_text(prompt_clean, max_pages=4, max_chars=2200)
        if pdf_res.get("ok"):
            pdf_block = f"[PDF {pdf_res['name']} ({pdf_res['pages_total']}p)] {pdf_res['text']}"
        else:
            local_matches = discover_local_targets(prompt_clean, limit=3)
    elif "github" in low and any(k in low for k in ("pr", "pull", "merge")):
        for pr in search_github_prs(state="merged" if "merge" in low else "all", limit=4):
            pr_lines.append(f"{pr['title'][:55]}({pr['url']})")
    elif _WEB_HISTORY_HINT_RE.search(prompt_clean):
        for h in search_browser_history(prompt_clean, limit=4):
            history_lines.append(f"{h['title'][:45] or h['browser']}->{h['url'][:80]}")
        local_matches = discover_local_targets(prompt_clean, limit=3)

    lines = [
        f"[SCREEN] app={state.get('frontmost_app') or '?'} win={state.get('frontmost_window', '')[:50]} browser={preferred_browser} apps={running_str}",
    ]
    if tab_lines:
        lines.append("[TABS] " + " | ".join(tab_lines))
    if pr_lines:
        lines.append("[GITHUB_PRS] " + " | ".join(pr_lines))
    if history_lines:
        lines.append("[HIST] " + " | ".join(history_lines))
    if local_matches:
        lines.append("[LOCAL] " + ", ".join(local_matches))
    if last_urls:
        lines.append("[LAST_URLS] " + " | ".join(last_urls[:3]))
    if recent_turns:
        lines.append("[CTX] " + " / ".join(recent_turns[-2:]))
    if pdf_block:
        lines.append(pdf_block)
    lines.append(f"[USER] {prompt_clean}")
    return "\n".join(lines)


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Jane/OpenClaw macOS Accessibility & Wait Helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("present-state", help="Print live frontmost app, running apps, and open browser tabs")

    p_hist = sub.add_parser("history", help="Query local Comet/Chrome browser history")
    p_hist.add_argument("--query", default="")
    p_hist.add_argument("--browser", default="all")
    p_hist.add_argument("--limit", type=int, default=10)

    p_open = sub.add_parser("open-and-wait", help="Open app or URLs in active browser, validate, and wait ready")
    p_open.add_argument("targets", nargs="+")
    p_open.add_argument("--browser", default="auto")
    p_open.add_argument("--timeout", type=float, default=8.0)

    p_gh = sub.add_parser("github-prs", help="Query live merged/open GitHub PRs for inferred or given user")
    p_gh.add_argument("--user", default="")
    p_gh.add_argument("--state", default="merged", choices=["merged", "open", "closed", "all"])
    p_gh.add_argument("--limit", type=int, default=6)

    p_pdf = sub.add_parser("read-pdf", help="Find matching PDF locally and extract bounded text via pypdf")
    p_pdf.add_argument("query")
    p_pdf.add_argument("--pages", type=int, default=4)
    p_pdf.add_argument("--max-chars", type=int, default=2400)

    p_wait = sub.add_parser("wait-ready", help="Wait for an app/tab on screen to finish loading")
    p_wait.add_argument("--app", default="")
    p_wait.add_argument("--url-contains", default="")
    p_wait.add_argument("--timeout", type=float, default=8.0)

    args = parser.parse_args()
    if args.cmd == "present-state":
        print(json.dumps(get_present_screen_state(), ensure_ascii=False, indent=2))
    elif args.cmd == "history":
        print(json.dumps(search_browser_history(args.query, browser=args.browser, limit=args.limit), ensure_ascii=False, indent=2))
    elif args.cmd == "github-prs":
        print(json.dumps(search_github_prs(args.user, state=args.state, limit=args.limit), ensure_ascii=False, indent=2))
    elif args.cmd == "open-and-wait":
        if len(args.targets) == 1:
            print(json.dumps(open_and_wait(args.targets[0], browser=args.browser, timeout=args.timeout), ensure_ascii=False, indent=2))
        else:
            print(json.dumps(open_many_and_wait(args.targets, browser=args.browser, timeout=args.timeout), ensure_ascii=False, indent=2))
    elif args.cmd == "read-pdf":
        print(json.dumps(extract_pdf_text(args.query, max_pages=args.pages, max_chars=args.max_chars), ensure_ascii=False, indent=2))
    elif args.cmd == "wait-ready":
        print(json.dumps(wait_for_screen_ready(app=args.app, url_contains=args.url_contains, timeout=args.timeout), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli_main()
