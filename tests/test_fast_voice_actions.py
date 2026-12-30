from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest

from nanobot.jarvis.accessibility_helper import (
    check_url_health,
    infer_github_username,
    search_github_prs,
)
from nanobot.jarvis.fast_voice_actions import VoiceSessionMemory, try_fast_voice_action
from nanobot.jarvis.openclaw_backend import OpenClawGatewayClient, load_openclaw_gateway_settings


def test_fast_voice_actions_github_prs_and_follow_up_open() -> None:
    mem = VoiceSessionMemory()
    fake_prs = [
        {
            "title": "Chore/repo cleanup and fixes",
            "url": "https://github.com/aaditya8979/syncy/pull/4",
            "repo": "aaditya8979/syncy",
            "state": "merged",
            "updated_at": "2026-12-20",
        },
        {
            "title": "Read the alpha attribute of Swish",
            "url": "https://github.com/root-project/root/pull/24234",
            "repo": "root-project/root",
            "state": "merged",
            "updated_at": "2026-12-18",
        },
    ]

    with patch("nanobot.jarvis.fast_voice_actions.search_github_prs", return_value=fake_prs):
        r1 = try_fast_voice_action("can you please search for my merged PR on my GitHub?", mem)
    assert r1 is not None and r1["ok"] is True
    assert r1["fast_local"] == "github_prs"
    assert len(mem.last_urls) == 2

    with patch(
        "nanobot.jarvis.fast_voice_actions.open_many_and_wait",
        return_value={
            "ok": True,
            "browser": "Comet",
            "opened_tabs": [
                {"title": "Chore/repo cleanup · PR #4", "url": "https://github.com/aaditya8979/syncy/pull/4"},
                {"title": "Read the alpha attribute · PR #24234", "url": "https://github.com/root-project/root/pull/24234"},
            ],
            "invalid_targets": [],
        },
    ) as mock_open:
        r2 = try_fast_voice_action("can you please open both of these pull requests which are merged into new tab?", mem)
    assert r2 is not None and r2["ok"] is True
    assert r2["fast_local"] == "open_last_urls"
    assert mock_open.call_args.args[0] == [
        "https://github.com/aaditya8979/syncy/pull/4",
        "https://github.com/root-project/root/pull/24234",
    ]


def test_fast_voice_actions_youtube_history_and_syncy() -> None:
    mem = VoiceSessionMemory()
    with patch(
        "nanobot.jarvis.fast_voice_actions.search_browser_history",
        return_value=[{"browser": "Comet", "title": "2 Pointer Pattern - YouTube", "url": "https://www.youtube.com/watch?v=x", "visited_at": "2026-12-29"}],
    ):
        yt = try_fast_voice_action("explore my YouTube history", mem)
    assert yt is not None and yt["ok"] is True and "2 Pointer Pattern" in yt["reply"]

    with (
        patch(
            "nanobot.jarvis.fast_voice_actions.search_browser_history",
            return_value=[{"browser": "Comet", "title": "Syncy — Listen Together", "url": "https://syncy-tau.vercel.app/", "visited_at": "2026-12-22"}],
        ),
        patch(
            "nanobot.jarvis.fast_voice_actions.open_many_and_wait",
            return_value={"ok": True, "browser": "Comet", "opened_tabs": [{"title": "Syncy — Listen Together", "url": "https://syncy-tau.vercel.app/"}], "invalid_targets": []},
        ),
    ):
        syncy = try_fast_voice_action("open Syncy web app from my Comet history", mem)
    assert syncy is not None and syncy["ok"] is True and "Syncy" in syncy["reply"]


def test_fast_voice_actions_tabs_and_movie_tab() -> None:
    mem = VoiceSessionMemory()
    fake_tabs = {
        "Comet": [
            {"title": "Avengers: Doomsday *V4Cam — HDPlay4u", "url": "https://hdplay4u.net/watch/tt21357150"},
            {"title": "Squares of a Sorted Array - LeetCode", "url": "https://leetcode.com/problems/squares/"},
        ]
    }
    with patch("nanobot.jarvis.fast_voice_actions.get_open_browser_tabs", return_value=fake_tabs):
        tabs_res = try_fast_voice_action("check all tabs currently opened in my Comet", mem)
        movie_res = try_fast_voice_action("what sort of movie is currently opened in my tab?", mem)

    assert tabs_res is not None and tabs_res["ok"] is True and "2 tabs open in Comet" in tabs_res["reply"]
    assert movie_res is not None and movie_res["ok"] is True and "Avengers: Doomsday" in movie_res["reply"]


@pytest.mark.asyncio
async def test_openclaw_client_handles_empty_reply_and_429_cleanly(tmp_path) -> None:
    cfg = tmp_path / "openclaw.json"
    cfg.write_text(json.dumps({"gateway": {"auth": {"token": "tok_err_test"}}}), encoding="utf-8")
    settings = load_openclaw_gateway_settings(cfg)

    def _handler(request: httpx.Request) -> httpx.Response:
        if "rate" in request.content.decode("utf-8"):
            return httpx.Response(429, json={"error": {"message": "429 RESOURCE_EXHAUSTED quota exceeded"}})
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": ""}}]})

    client = OpenClawGatewayClient(
        settings,
        transport=httpx.MockTransport(_handler),
        inject_screen_context=False,
        enable_fast_actions=False,
    )
    try:
        r_empty = await client.chat("hello")
        assert r_empty["ok"] is False and "did not return" in r_empty["spoken"].lower()

        r_429 = await client.chat("rate limit check")
        assert r_429["ok"] is False and "rate limit" in r_429["spoken"].lower()
    finally:
        await client.aclose()


def test_github_helpers_and_url_health_validation(tmp_path) -> None:
    import sqlite3

    db = tmp_path / "History"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE urls (url TEXT, title TEXT, visit_count INTEGER, last_visit_time INTEGER)")
    conn.execute("INSERT INTO urls VALUES (?, ?, ?, ?)", ("https://github.com/aaditya8979", "aaditya8979", 41, 13411500000000000))
    conn.execute("INSERT INTO urls VALUES (?, ?, ?, ?)", ("https://github.com/llvm/llvm-project/pull/237624", "Page not found · GitHub", 11, 13411500000000000))
    conn.commit()
    conn.close()

    assert infer_github_username((("Comet", db),)) == "aaditya8979"
    assert check_url_health("http://127.0.0.1:8767")["ok"] is True
    assert check_url_health("not-a-url")["ok"] is False
    with patch("nanobot.jarvis.accessibility_helper.urllib.request.urlopen", side_effect=OSError("offline")):
        prs = search_github_prs(username="aaditya8979", state="merged", limit=5)
    assert isinstance(prs, list)
