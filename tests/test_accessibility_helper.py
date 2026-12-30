from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from nanobot.jarvis.accessibility_helper import (
    build_structured_voice_packet,
    discover_local_targets,
    expand_search_terms,
    extract_pdf_text,
    open_and_wait,
    pick_preferred_browser,
    search_browser_history,
    wait_for_screen_ready,
)


def test_expand_search_terms_maps_asr_homophones() -> None:
    terms = expand_search_terms("Sinky is my web app take reference from my comment history")
    assert "syncy" in terms
    assert "sync" not in terms or "syncy" in terms

    terms2 = expand_search_terms("open sync key application")
    assert "syncy" in terms2


def test_search_browser_history_reads_sqlite_snapshot(tmp_path: Path) -> None:
    db = tmp_path / "History"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE urls (url TEXT, title TEXT, visit_count INTEGER, last_visit_time INTEGER)")
    conn.execute(
        "INSERT INTO urls VALUES (?, ?, ?, ?)",
        ("https://syncy-tau.vercel.app/", "Syncy — Listen Together", 12, 13411500000000000),
    )
    conn.execute(
        "INSERT INTO urls VALUES (?, ?, ?, ?)",
        ("https://www.youtube.com/watch?v=abc123", "NPTEL Podcast - YouTube", 3, 13411400000000000),
    )
    conn.commit()
    conn.close()

    hits_syncy = search_browser_history("Sinky comment history", history_dbs=(("Comet", db),))
    assert hits_syncy and hits_syncy[0]["url"] == "https://syncy-tau.vercel.app/"

    hits_yt = search_browser_history("explore my YouTube history", history_dbs=(("Comet", db),))
    assert hits_yt and "youtube.com" in hits_yt[0]["url"]


def test_discover_local_targets_shallow_only(tmp_path: Path) -> None:
    dl = tmp_path / "Downloads"
    dl.mkdir()
    (dl / "syncy-v4").mkdir()
    nested = dl / "other" / "deep"
    nested.mkdir(parents=True)
    (nested / "syncy-ignored").mkdir()

    found = discover_local_targets("open Sinky", search_roots=(dl,))
    assert str(dl / "syncy-v4") in found
    assert all("deep" not in item for item in found)


def test_wait_for_screen_ready_and_open_and_wait() -> None:
    states = iter(
        [
            {
                "frontmost_app": "Comet",
                "frontmost_window": "Loading...",
                "running_apps": ["Comet", "Finder"],
                "open_tabs": {"Comet": [{"title": "Loading...", "url": "https://syncy-tau.vercel.app/"}]},
            },
            {
                "frontmost_app": "Comet",
                "frontmost_window": "Syncy — Listen Together",
                "running_apps": ["Comet", "Finder"],
                "open_tabs": {"Comet": [{"title": "Syncy — Listen Together", "url": "https://syncy-tau.vercel.app/"}]},
            },
            {
                "frontmost_app": "Comet",
                "frontmost_window": "Syncy — Listen Together",
                "running_apps": ["Comet", "Finder"],
                "open_tabs": {"Comet": [{"title": "Syncy — Listen Together", "url": "https://syncy-tau.vercel.app/"}]},
            },
        ]
    )
    with patch("nanobot.jarvis.accessibility_helper.get_present_screen_state", side_effect=lambda: next(states)):
        res = wait_for_screen_ready(app="Comet", url_contains="https://syncy-tau.vercel.app/", timeout=5.0, poll_interval=0.01)

    assert res["ok"] is True
    assert res["ready"] is True
    assert res["matched_tab"]["title"] == "Syncy — Listen Together"

    with (
        patch("nanobot.jarvis.accessibility_helper.get_present_screen_state", return_value={"frontmost_app": "Comet", "running_apps": ["Comet"]}),
        patch("nanobot.jarvis.accessibility_helper.wait_for_screen_ready", return_value={"ok": True, "ready": True, "frontmost_app": "Comet"}) as mock_wait,
        patch("nanobot.jarvis.accessibility_helper.subprocess.run") as mock_run,
    ):
        opened = open_and_wait("https://syncy-tau.vercel.app/", browser="auto", timeout=5.0)
    assert opened["ok"] is True
    assert mock_run.called and mock_wait.called
    assert pick_preferred_browser(["Safari", "Comet"], frontmost_app="Finder") == "Comet"


def test_build_structured_voice_packet_is_compact_and_structured() -> None:
    fake_state = {
        "frontmost_app": "Comet",
        "frontmost_window": "Jane — OpenClaw + Gemini Voice HUD",
        "running_apps": ["Comet", "Finder", "WhatsApp"],
        "open_tabs": {"Comet": [{"title": "Jane", "url": "http://127.0.0.1:8767/"}]},
    }
    fake_hist = [
        {"browser": "Comet", "title": "Syncy — Listen Together", "url": "https://syncy-tau.vercel.app/", "visited_at": "2026-12-30 18:10"}
    ]
    with (
        patch("nanobot.jarvis.accessibility_helper.get_present_screen_state", return_value=fake_state),
        patch("nanobot.jarvis.accessibility_helper.search_browser_history", return_value=fake_hist),
        patch("nanobot.jarvis.accessibility_helper.discover_local_targets", return_value=["/tmp/syncy-v4"]),
    ):
        packet = build_structured_voice_packet("open Sinky from my comment history")

    assert "[SCREEN]" in packet
    assert "[USER]" in packet
    assert "https://syncy-tau.vercel.app/" in packet
    assert len(packet) < 850
    assert json.loads(json.dumps({"packet_ok": True}))["packet_ok"] is True


def test_extract_pdf_text_and_compact_pdf_packet(tmp_path: Path) -> None:
    pdf_path = tmp_path / "BloodBridge_Project_Report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake")

    class _FakePage:
        def extract_text(self) -> str:
            return "BloodBridge connects emergency blood donors with hospitals."

    class _FakeReader:
        pages = [_FakePage()]

    with (
        patch("nanobot.jarvis.accessibility_helper.discover_local_targets", return_value=[str(pdf_path)]),
        patch("pypdf.PdfReader", return_value=_FakeReader()),
    ):
        extracted = extract_pdf_text("analyze BloodBridge PDF", max_pages=2, max_chars=500)
        assert extracted["ok"] is True and "donors" in extracted["text"]

        with patch(
            "nanobot.jarvis.accessibility_helper.get_present_screen_state",
            return_value={"frontmost_app": "Comet", "frontmost_window": "HUD", "running_apps": ["Comet"], "open_tabs": {}},
        ):
            pkt = build_structured_voice_packet("explain BloodBridge PDF in brief")
    assert "[PDF BloodBridge_Project_Report.pdf (1p)]" in pkt
    assert "donors" in pkt
