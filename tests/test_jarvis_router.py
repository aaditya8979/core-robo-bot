from __future__ import annotations

from nanobot.jarvis.fast_router import match_fast_path


def test_hinglish_media_and_volume_fast_path() -> None:
    assert match_fast_path("gaana chalao") is not None
    assert match_fast_path("gaana chalao").args == {"action": "open_app", "target": "Spotify"}
    assert match_fast_path("awaaz tej karo").args == {"action": "volume_up"}
    assert match_fast_path("awaaz dheemi karo").args == {"action": "volume_down"}
    assert match_fast_path("chup ho ja").args == {"action": "mute"}


def test_expanded_app_patterns_and_filler_stripping() -> None:
    assert match_fast_path("Jarvis please open Slack!") is not None
    assert match_fast_path("Jarvis please open Slack!").args == {"action": "open_app", "target": "Slack"}
    assert match_fast_path("bhai zara youtube kholo na").args == {"action": "open_app", "target": "YouTube"}
    assert match_fast_path("launch Obsidian").args == {"action": "open_app", "target": "Obsidian"}
    assert match_fast_path("open Terminal").args == {"action": "open_app", "target": "Terminal"}

