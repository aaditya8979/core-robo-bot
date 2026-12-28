from __future__ import annotations

import json
from pathlib import Path

from nanobot.execution.verifier import _APP_PROCESS_ALIASES, PostConditionVerifier, VerifiedReceipt


def test_verified_receipt_truncates_oversized_evidence() -> None:
    receipt = VerifiedReceipt(
        ok=True,
        tool_name="desktop_control",
        action="open_app",
        verified_by="darwin_pgrep",
        evidence="X" * 500,
    )
    payload = json.loads(receipt.to_json(max_evidence_chars=120))
    assert len(payload["evidence"]) == 120
    assert payload["evidence"].endswith("...")


def test_verifier_summary_stats_and_recent_queries(tmp_path: Path) -> None:
    verifier = PostConditionVerifier(tmp_path / "jarvis.db")
    verifier.record_receipt(
        verifier.verify_command_receipt(tool_name="desktop_control", action="mute", return_code=0, stdout_text="ok"),
        user_prompt="mute",
    )
    verifier.record_receipt(
        verifier.verify_command_receipt(tool_name="desktop_control", action="screenshot", return_code=1, stdout_text="denied"),
        user_prompt="take screenshot",
    )

    recent = verifier.list_recent(limit=5)
    assert len(recent) == 2
    last = verifier.get_last_receipt()
    assert last is not None and last["action"] == "screenshot"

    stats = verifier.summary_stats()
    assert stats["total"] == 2
    assert stats["passed"] == 1
    assert stats["failed"] == 1
    assert stats["top_errors"] == {"NON_ZERO_EXIT": 1}


def test_verify_url_syntax_and_process_aliases(tmp_path: Path) -> None:
    verifier = PostConditionVerifier(tmp_path / "jarvis.db")
    ok_res = verifier.verify_url_syntax("https://github.com/aaditya8979/core-robo-bot")
    assert ok_res.ok is True
    assert ok_res.evidence == "https://github.com"

    bad_res = verifier.verify_url_syntax("javascript:alert(1)")
    assert bad_res.ok is False
    assert bad_res.error_code == "INVALID_URL_SCHEME"

    assert "Slack" in _APP_PROCESS_ALIASES["slack"]
    assert "VLC" in _APP_PROCESS_ALIASES["vlc"]


def test_prune_old_receipts_keeps_latest(tmp_path: Path) -> None:
    verifier = PostConditionVerifier(tmp_path / "jarvis.db")
    for idx in range(5):
        verifier.record_receipt(
            verifier.verify_command_receipt(tool_name="desktop_control", action="mute", return_code=0, stdout_text=f"ok-{idx}")
        )
    deleted = verifier.prune_old_receipts(keep_latest=2)
    assert deleted == 3
    assert len(verifier.list_recent(limit=10)) == 2



