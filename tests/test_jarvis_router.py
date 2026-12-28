from __future__ import annotations

from nanobot.jarvis.fast_router import (
    classify_intent_category,
    list_supported_fast_apps,
    match_fast_path,
    select_top_k_tool_names,
)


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


def test_url_fast_path_top_k_and_intent_category() -> None:
    url_cmd = match_fast_path("open https://github.com/aaditya8979/core-robo-bot.")
    assert url_cmd is not None
    assert url_cmd.tool_name == "desktop_control"
    assert url_cmd.args == {"action": "open_url", "target": "https://github.com/aaditya8979/core-robo-bot"}

    # Multi-step clause around a URL must bypass fast-path
    assert match_fast_path("open https://github.com and check issues") is None

    code_tools = select_top_k_tool_names("search code log files in workspace with grep", max_tools=5)
    assert {"read_file", "grep", "find_files"} <= set(code_tools)

    shell_tools = select_top_k_tool_names("check terminal process status", max_tools=5)
    assert "exec" in shell_tools

    assert classify_intent_category("youtube kholo") == "cat1_fast"
    assert classify_intent_category("check gmail and reply to manager") == "cat2_multi_step"
    assert classify_intent_category("attend my 4pm meet.google.com call") == "cat3_autonomous_worker"


def test_list_supported_fast_apps_sorted() -> None:
    apps = list_supported_fast_apps()
    assert apps == sorted(apps)
    assert {"YouTube", "WhatsApp", "Slack", "Zoom", "Terminal"} <= set(apps)



