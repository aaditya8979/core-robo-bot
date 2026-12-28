"""Export real execution failure traces from SQLite into Unsloth/ASTRA JSONL for cloud fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nanobot.execution.verifier import PostConditionVerifier


def export_failures_to_jsonl(db_path: str | Path, output_path: str | Path, *, limit: int = 500) -> int:
    verifier = PostConditionVerifier(db_path)
    failures = verifier.list_failures(limit=limit)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as fh:
        for row in failures:
            prompt = str(row.get("user_prompt") or "").strip()
            if not prompt:
                continue
            record = {
                "conversations": [
                    {
                        "role": "system",
                        "content": "You are JarvisCore. Emit accurate JSON tool calls and handle errors safely.",
                    },
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "content": (
                            f"<think>Previous attempt on {row['tool_name']} failed with "
                            f"{row['error_code']}: {row['error_message']}. Verify target before retrying.</think>"
                        ),
                    },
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
    args = parser.parse_args()
    n = export_failures_to_jsonl(args.db, args.out, limit=args.limit)
    print(f"Exported {n} failure traces to {args.out}")


if __name__ == "__main__":
    main()
