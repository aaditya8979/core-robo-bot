from __future__ import annotations

import json
from pathlib import Path

from nanobot.execution.verifier import PostConditionVerifier, VerifiedReceipt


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

