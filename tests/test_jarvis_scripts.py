from __future__ import annotations

from pathlib import Path

from nanobot.jarvis.dual_llm_config import build_jarvis_config_dict, context_budget_report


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
