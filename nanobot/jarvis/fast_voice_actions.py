"""Fast zero-token local voice router for deterministic macOS & browser commands."""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

from nanobot.jarvis.accessibility_helper import (
    close_app_and_wait,
    get_open_browser_tabs,
    get_present_screen_state,
    open_and_wait,
    open_many_and_wait,
    search_browser_history,
    search_github_prs,
)

_KNOWN_MAC_APPS: dict[str, str] = {
    "safari": "Safari",
    "comet": "Comet",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "whatsapp": "WhatsApp",
    "whats app": "WhatsApp",
    "finder": "Finder",
    "notes": "Notes",
    "apple notes": "Notes",
    "reminders": "Reminders",
    "messages": "Messages",
    "mail": "Mail",
    "calendar": "Calendar",
    "calculator": "Calculator",
    "terminal": "Terminal",
    "system settings": "System Settings",
    "settings": "System Settings",
    "preview": "Preview",
    "keynote": "Keynote",
    "music": "Music",
    "spotify": "Spotify",
    "antigravity": "Antigravity IDE",
    "antigravity ide": "Antigravity IDE",
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
}

_COMPLEX_ACTION_WORDS = re.compile(
    r"\b(?:and\s+(?:check|read|summarize|reply|send|write|scroll|click|type)|"
    r"summarize|summary|unread|messages?|reply|email|chat|inside)\b",
    re.IGNORECASE,
)

_RUNNING_APPS_RE = re.compile(
    r"\b(?:what|which)\s+(?:apps?|applications?)\s+(?:are\s+)?(?:currently\s+)?(?:running|open)\b",
    re.IGNORECASE,
)
_ACTIVE_APP_RE = re.compile(
    r"\b(?:what|which)\s+is\s+(?:the\s+|my\s+)?(?:currently\s+)?(?:active|frontmost|current)\s+(?:app|application|window)\b",
    re.IGNORECASE,
)
_YT_HISTORY_RE = re.compile(
    r"\b(?:explore|check|show|what|tell|list).{0,25}\byoutube\s+history\b|"
    r"\bwhat\s+(?:videos?|did\s+i)\s+(?:watch|watched)\s+on\s+youtube\b",
    re.IGNORECASE,
)
_YT_SEARCH_RE = re.compile(
    r"^(?:please\s+)?(?:open|play|search|find)\s+(.+?)\s+on\s+youtube\b[\s.!?,]*$",
    re.IGNORECASE,
)
_GITHUB_PR_QUERY_RE = re.compile(
    r"\b(?:search|check|find|show|list|get|what).{0,40}\b(?:pr|prs|pull\s+requests?)\b.{0,30}\bgithub\b|"
    r"\bgithub\b.{0,35}\b(?:merged?\s*(?:to\s+)?pr|pr|prs|pull\s+requests?)\b",
    re.IGNORECASE,
)
_OPEN_LAST_URLS_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+(?:please\s+)?)?open\s+(?:(?:both|all|these|those|the\s+last)\s+){1,2}"
    r"(?:of\s+(?:these|those)\s+)?(?:merged\s+)?(?:pr|prs|pull\s+requests?|links?|urls?|tabs?)(?:\s+.*)?$",
    re.IGNORECASE,
)
_CLOSE_APP_RE = re.compile(
    r"^(?:please\s+)?(?:close|quit|force\s+quit)\s+(?:the\s+)?([a-zA-Z0-9 ._-]{2,40})[\s.!?,]*$",
    re.IGNORECASE,
)
_OPEN_TABS_LIST_RE = re.compile(
    r"\b(?:all\s+(?:the\s+)?tabs|tabs?\s+(?:are\s+)?(?:currently\s+)?open(?:ed)?|currently\s+open(?:ed)?\s+tabs?)\b",
    re.IGNORECASE,
)
_MOVIE_TAB_RE = re.compile(
    r"\b(?:what|which)\s+(?:sort\s+of\s+)?(?:movie|streaming|video|film)\b.{0,30}\b(?:tab|open(?:ed)?|browser)\b",
    re.IGNORECASE,
)
_OPEN_TARGET_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+(?:please\s+)?)?(?:open|launch|start)\s+(?:the\s+|my\s+)?(.+?)[\s.!?,]*$",
    re.IGNORECASE,
)


@dataclass
class VoiceSessionMemory:
    """Compact per-caller state keeping recent URLs and short turn summaries without token bloat."""

    turn_count: int = 0
    last_urls: list[str] = field(default_factory=list)
    recent_turns: list[str] = field(default_factory=list)

    def record(self, user_text: str, reply_text: str, urls: list[str] | None = None) -> None:
        self.turn_count += 1
        u_clean = " ".join((user_text or "").split())[:90]
        r_clean = " ".join((reply_text or "").split())[:130]
        if u_clean and r_clean:
            self.recent_turns.append(f"U:{u_clean} -> A:{r_clean}")
            self.recent_turns = self.recent_turns[-3:]
        if urls:
            deduped: list[str] = []
            for item in urls:
                if item and item not in deduped:
                    deduped.append(item)
            if deduped:
                self.last_urls = deduped[:6]


def _extract_urls(text: str) -> list[str]:
    return [u.rstrip(".,;:)") for u in re.findall(r"https?://[^\s<>\"']+", text or "")]


def try_fast_voice_action(prompt: str, memory: VoiceSessionMemory) -> dict[str, Any] | None:
    """Execute deterministic desktop/browser commands locally (<1.5s, 0 LLM tokens) when unambiguous."""
    text = (prompt or "").strip()
    if not text or _COMPLEX_ACTION_WORDS.search(text):
        return None

    # 1. Running apps / active window checks (<150ms, 0 tokens)
    if _RUNNING_APPS_RE.search(text):
        state = get_present_screen_state()
        apps = state.get("running_apps") or []
        reply = f"Running apps are {', '.join(apps)}." if apps else "I couldn't detect any open apps."
        memory.record(text, reply)
        return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "running_apps", "model": "local/fast"}

    if _ACTIVE_APP_RE.search(text):
        state = get_present_screen_state()
        app = state.get("frontmost_app") or "unknown"
        win = state.get("frontmost_window") or ""
        reply = f"The active app is {app}, showing {win}." if win else f"The active app is {app}."
        memory.record(text, reply)
        return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "active_app", "model": "local/fast"}

    # 1b. Browser open tabs summary (<150ms, 0 tokens)
    if _OPEN_TABS_LIST_RE.search(text):
        low = text.lower()
        target_browser = (
            ["Safari"] if "safari" in low else (["Google Chrome"] if "chrome" in low else ["Comet", "Safari", "Google Chrome"])
        )
        tabs_map = get_open_browser_tabs(target_browser, limit_per_browser=60)
        flat = [t for b_tabs in tabs_map.values() for t in b_tabs if "127.0.0.1:8767" not in t.get("url", "")]
        if not flat:
            reply = "No open browser tabs were detected."
            return {"ok": False, "reply": reply, "spoken": reply, "fast_local": "open_tabs"}
        samples = "; ".join((t.get("title") or t.get("url"))[:45] for t in flat[:5])
        browser_label = ", ".join(tabs_map.keys())
        reply = f"You have {len(flat)} tabs open in {browser_label}, including {samples}."
        memory.record(text, reply, urls=[t["url"] for t in flat[:6]])
        return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "open_tabs", "model": "local/fast"}

    # 1c. Identify movie/streaming tab directly from open browser tabs (<120ms, 0 tokens)
    if _MOVIE_TAB_RE.search(text):
        tabs_map = get_open_browser_tabs(["Comet", "Safari", "Google Chrome"], limit_per_browser=50)
        flat = [t for b_tabs in tabs_map.values() for t in b_tabs]

        def _movie_score(tab: dict[str, str]) -> int:
            blob = (tab.get("title", "") + " " + tab.get("url", "")).lower()
            if any(k in blob for k in ("hdplay", "netflix", "primevideo", "hotstar", "imdb", "v4cam", "tt2", "movie", "film", "cinema")):
                return 3
            if any(k in blob for k in ("stream", "/watch/")) and "youtube.com" not in blob:
                return 2
            return 1 if "youtube.com/watch" in blob else 0

        ranked = sorted(((t, _movie_score(t)) for t in flat), key=lambda kv: kv[1], reverse=True)
        if ranked and ranked[0][1] > 0:
            t0 = ranked[0][0]
            reply = f"Your open movie tab is {t0.get('title') or t0.get('url')}."
            memory.record(text, reply, urls=[t0["url"]])
            return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "movie_tab", "model": "local/fast"}

    # 2. YouTube history exploration (<150ms, 0 tokens)
    if _YT_HISTORY_RE.search(text):
        hits = search_browser_history("youtube", limit=6)
        yt_items = [h for h in hits if h.get("title") and h["title"].lower() != "youtube"]
        urls = [h["url"] for h in yt_items]
        if not yt_items:
            reply = "No recent specific videos were found in your Comet YouTube history."
        else:
            titles = "; ".join(f"{h['title']}" for h in yt_items[:3])
            reply = f"Your recent YouTube history includes {titles}."
        memory.record(text, reply, urls=urls)
        return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "youtube_history", "model": "local/fast"}

    # 3. Direct YouTube search (<1.5s, 0 tokens)
    m_yts = _YT_SEARCH_RE.match(text)
    if m_yts and "history" not in text.lower():
        query = m_yts.group(1).strip()
        url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"
        res = open_many_and_wait([url], timeout=7.0)
        if not res.get("ok"):
            err = res.get("error") or "Failed to open YouTube search."
            return {"ok": False, "reply": err, "spoken": err, "fast_local": "youtube_search"}
        reply = f"Opened YouTube search for {query} in {res.get('browser', 'browser')}."
        memory.record(text, reply, urls=[url])
        return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "youtube_search", "model": "local/fast"}

    # 4. Live GitHub PR search (verified via GitHub API, no broken 404 history links!)
    if _GITHUB_PR_QUERY_RE.search(text):
        want_merged = "merge" in text.lower()
        prs = search_github_prs(state="merged" if want_merged else "all", limit=4)
        if not prs:
            reply = "I couldn't find any matching pull requests on GitHub."
            memory.record(text, reply)
            return {"ok": False, "reply": reply, "spoken": reply, "fast_local": "github_prs"}
        top_desc = "; ".join(f"{p['title']} in {p['repo']}" if p.get("repo") else p["title"] for p in prs[:3])
        urls = [p["url"] for p in prs if p.get("url")]
        reply = f"Your latest {'merged ' if want_merged else ''}GitHub pull requests are: {top_desc}."
        memory.record(text, reply, urls=urls)
        return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "github_prs", "model": "local/fast"}

    # 5. Open previously listed PRs / links in new tabs (validated non-404!)
    if _OPEN_LAST_URLS_RE.match(text):
        if not memory.last_urls:
            return None  # Let OpenClaw look up context if no cached URLs exist yet
        target_urls = memory.last_urls[:2] if "both" in text.lower() else memory.last_urls[:4]
        res = open_many_and_wait(target_urls, timeout=7.5)
        opened = res.get("opened_tabs") or []
        invalid = res.get("invalid_targets") or []
        if not opened:
            err = res.get("error") or "Those pages could not be opened."
            return {"ok": False, "reply": err, "spoken": err, "fast_local": "open_last_urls"}
        names = ", ".join((t.get("title") or t.get("url"))[:45] for t in opened)
        reply = f"Opened {len(opened)} tab(s) in {res.get('browser', 'browser')}: {names}."
        if invalid:
            reply += f" Skipped {len(invalid)} invalid link."
        memory.record(text, reply, urls=[t.get("url", "") for t in opened])
        return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "open_last_urls", "model": "local/fast"}

    # 6. Close known macOS app (<1s, 0 tokens)
    m_close = _CLOSE_APP_RE.match(text)
    if m_close:
        raw_target = m_close.group(1).strip().lower()
        app_name = _KNOWN_MAC_APPS.get(raw_target)
        if app_name and not app_name.startswith("http"):
            close_app_and_wait(app_name, timeout=4.0)
            reply = f"Closed {app_name}."
            memory.record(text, reply)
            return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "close_app", "model": "local/fast"}

    # 7. Open known macOS app OR matching web app from browser history (e.g. Syncy!)
    m_open = _OPEN_TARGET_RE.match(text)
    if m_open:
        raw_target = m_open.group(1).strip()
        cleaned = re.sub(
            r"\b(?:web\s*app(?:lication)?|from\s+(?:my\s+)?(?:comet|comment|browser)\s+history|application|app)\b",
            "",
            raw_target,
            flags=re.IGNORECASE,
        ).strip()
        key = cleaned.lower()
        if key in _KNOWN_MAC_APPS:
            dest = _KNOWN_MAC_APPS[key]
            res = open_and_wait(dest, timeout=7.0)
            if not res.get("ok"):
                err = res.get("error") or f"Failed to open {cleaned}."
                return {"ok": False, "reply": err, "spoken": err, "fast_local": "open_known"}
            reply = f"Opened {cleaned.title() if dest.startswith('http') else dest}."
            memory.record(text, reply, urls=[dest] if dest.startswith("http") else None)
            return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "open_known", "model": "local/fast"}

        # Check Comet/Chrome history for web apps (like Syncy -> https://syncy-tau.vercel.app/)
        if key and len(key) >= 3:
            hits = search_browser_history(cleaned, limit=5)
            # Prefer root web app URLs over GitHub repo/actions URLs when user says "open <name>"
            web_hits = [h for h in hits if "github.com/" not in h["url"].lower()] or hits
            if web_hits:
                url = web_hits[0]["url"]
                res = open_many_and_wait([url], timeout=7.5)
                if not res.get("ok"):
                    err = res.get("error") or f"Could not open {cleaned}."
                    return {"ok": False, "reply": err, "spoken": err, "fast_local": "open_history_app"}
                title = (res.get("opened_tabs") or [{}])[0].get("title") or web_hits[0].get("title") or cleaned
                reply = f"Opened {title} in {res.get('browser', 'browser')}."
                memory.record(text, reply, urls=[url])
                return {"ok": True, "reply": reply, "spoken": reply, "fast_local": "open_history_app", "model": "local/fast"}

    return None
