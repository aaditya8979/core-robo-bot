from __future__ import annotations

import json

from nanobot.execution.verifier import VerifiedReceipt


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
