from __future__ import annotations

import threading

import httpx

from nanobot.jarvis.fast_router import match_fast_path
from nanobot.jarvis.jane_hud import make_jane_hud_server, parse_wake_utterance


def test_hey_jane_wake_word_parsing_and_fast_path() -> None:
    p1 = parse_wake_utterance("Hey Jane")
    assert p1["woke"] is True and p1["keep_awake"] is True and p1["command"] == ""

    p2 = parse_wake_utterance("Hey Jane, YouTube kholo")
    assert p2["woke"] is True and p2["command"] == "YouTube kholo"
    fast = match_fast_path("Hey Jane, YouTube kholo")
    assert fast is not None and fast.tool_name == "desktop_control" and fast.args == {"action": "open_app", "target": "YouTube"}

    p3 = parse_wake_utterance("random background chatter", awake=False)
    assert p3["woke"] is False and p3["command"] == ""

    p4 = parse_wake_utterance("open WhatsApp", awake=True)
    assert p4["woke"] is True and p4["command"] == "open WhatsApp"


def test_jane_hud_http_endpoints_and_headers() -> None:
    srv = make_jane_hud_server(host="127.0.0.1", port=0, ws_url="ws://127.0.0.1:8766")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with httpx.Client(timeout=5.0) as client:
            page = client.get(f"http://127.0.0.1:{port}/")
            assert page.status_code == 200
            assert "Jane Voice HUD" in page.text
            assert page.headers.get("x-content-type-options") == "nosniff"
            assert "frame-ancestors 'none'" in page.headers.get("content-security-policy", "")

            health = client.get(f"http://127.0.0.1:{port}/health").json()
            assert health["status"] == "ok" and health["assistant"] == "Jane"
    finally:
        srv.shutdown()
        srv.server_close()
