"""Export real execution failure traces from SQLite into Unsloth/ASTRA JSONL for cloud fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nanobot.execution.verifier import PostConditionVerifier


def export_failures_to_jsonl(
    db_path: str | Path,
    output_path: str | Path,
    *,
    limit: int = 500,
    trace_format: str = "conversations",
    deduplicate: bool = True,
) -> int:
    verifier = PostConditionVerifier(db_path)
    failures = verifier.list_failures(limit=limit)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    seen_keys: set[tuple[str, str, str, str]] = set()
    with out.open("w", encoding="utf-8") as fh:
        for row in failures:
            prompt = str(row.get("user_prompt") or "").strip()
            if not prompt:
                continue
            dedup_key = (
                prompt,
                str(row.get("tool_name") or ""),
                str(row.get("action") or ""),
                str(row.get("error_code") or ""),
            )
            if deduplicate and dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            chosen_thought = (
                f"<think>Previous attempt on {row['tool_name']} failed with "
                f"{row['error_code']}: {row['error_message']}. Verify target before retrying.</think>"
            )
            if trace_format == "dpo_pairs":
                record: dict[str, object] = {
                    "prompt": prompt,
                    "chosen": chosen_thought,
                    "rejected": f"Called {row['tool_name']}({row['action']}) without pre-check -> {row['error_code']}",
                    "meta": {
                        "tool_name": row["tool_name"],
                        "action": row["action"],
                        "error_code": row["error_code"],
                    },
                }
            else:
                record = {
                    "conversations": [
                        {
                            "role": "system",
                            "content": "You are JarvisCore. Emit accurate JSON tool calls and handle errors safely.",
                        },
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": chosen_thought},
                    ],
                    "meta": {
                        "tool_name": row["tool_name"],
                        "action": row["action"],
                        "error_code": row["error_code"],
                    },
                }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Export failed execution traces for cloud QLoRA fine-tuning.")
    parser.add_argument("--db", default="./workspace/jarvis_state.db", help="Path to jarvis_state.db")
    parser.add_argument("--out", default="./workspace/failure_traces.jsonl", help="Output JSONL file path")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--format", choices=("conversations", "dpo_pairs"), default="conversations")
    parser.add_argument("--no-dedup", action="store_true", help="Preserve duplicate failure prompts")
    args = parser.parse_args()
    n = export_failures_to_jsonl(
        args.db,
        args.out,
        limit=args.limit,
        trace_format=args.format,
        deduplicate=not args.no_dedup,
    )
    print(f"Exported {n} failure traces ({args.format}) to {args.out}")


if __name__ == "__main__":
    main()
