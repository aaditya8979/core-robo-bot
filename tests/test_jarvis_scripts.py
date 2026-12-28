from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from nanobot.config.schema import Config
from nanobot.execution.verifier import PostConditionVerifier
from nanobot.jarvis.dual_llm_config import (
    build_jarvis_config_dict,
    context_budget_report,
    validate_endpoint_url,
)
from scripts.export_failure_traces import export_failures_to_jsonl


def test_context_budget_report_summarizes_primary_and_fallback(tmp_path: Path) -> None:
    cfg = build_jarvis_config_dict(
        workspace=str(tmp_path),
        cloud_model="Qwen/Qwen2.5-7B-Instruct",
        local_fallback_model="qwen3:4b",
    )
    report = context_budget_report(cfg)
    assert report["primary_provider"] == "vllm"
    assert report["primary_context_tokens"] == 32768
    assert report["fallback_count"] == 1
    assert report["fallback_models"] == ["qwen3:4b"]


def test_export_failures_deduplication_and_dpo_pairs(tmp_path: Path) -> None:
    db = tmp_path / "jarvis_state.db"
    verifier = PostConditionVerifier(db)
    receipt = verifier.verify_command_receipt(
        tool_name="desktop_control", action="screenshot", return_code=1, stdout_text="no display"
    )
    verifier.record_receipt(receipt, user_prompt="take screenshot")
    verifier.record_receipt(receipt, user_prompt="take screenshot")

    out_dedup = tmp_path / "dedup.jsonl"
    n_dedup = export_failures_to_jsonl(db, out_dedup, trace_format="dpo_pairs", deduplicate=True)
    assert n_dedup == 1
    row = json.loads(out_dedup.read_text(encoding="utf-8").splitlines()[0])
    assert {"prompt", "chosen", "rejected", "meta"} <= set(row.keys())

    out_raw = tmp_path / "raw.jsonl"
    n_raw = export_failures_to_jsonl(db, out_raw, trace_format="conversations", deduplicate=False)
    assert n_raw == 2


def test_run_jarvis_core_cli_diagnostics_and_example_config(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    example_cfg = json.loads((repo_root / "config.jarvis.example.json").read_text(encoding="utf-8"))
    validated = Config.model_validate(example_cfg)
    assert validated.agents.defaults.provider == "vllm"

    ws = tmp_path / "ws"
    res_stats = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_jarvis_core.py"), "--workspace", str(ws), "--stats"],
        capture_output=True,
        text=True,
        check=True,
    )
    stats_payload = json.loads(res_stats.stdout)
    assert stats_payload["pending_tickets"] == 0

    res_audit = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_jarvis_core.py"), "--workspace", str(ws), "--show-audit"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(res_audit.stdout) == []
    assert validate_endpoint_url("https://api.example.com/v1") is True
    assert validate_endpoint_url("ftp://invalid.host") is False
    assert validate_endpoint_url("") is False



