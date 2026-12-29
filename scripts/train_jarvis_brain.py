"""Cloud GPU QLoRA SFT + DPO + GGUF/vLLM trainer for JarvisCore 3B-7B models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def validate_dataset_dir(data_dir: Path) -> dict[str, int]:
    """Validate required JSONL splits exist and contain valid JSON records."""
    summary: dict[str, int] = {}
    for name in ("sft_train.jsonl", "sft_val.jsonl", "dpo_pairs.jsonl"):
        p = data_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing dataset split: {p}")
        lines = [line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Empty dataset split: {p}")
        json.loads(lines[0])
        summary[name] = len(lines)
    return summary


def build_training_plan(
    *,
    base_model: str,
    data_dir: Path,
    output_dir: Path,
    stage: str,
    export_gguf: str | None,
    hf_repo: str | None,
    max_seq_length: int = 2048,
    batch_size: int = 2,
    grad_accum: int = 8,
) -> dict[str, Any]:
    counts = validate_dataset_dir(data_dir)
    return {
        "base_model": base_model,
        "stage": stage,
        "dataset_counts": counts,
        "lora": {
            "r": 32,
            "lora_alpha": 64,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "load_in_4bit": True,
        },
        "sft": {
            "epochs": 3,
            "learning_rate": 2e-4,
            "max_seq_length": max_seq_length,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "assistant_only_loss": True,
        },
        "dpo": {"epochs": 1, "learning_rate": 5e-6, "beta": 0.1},
        "output_dir": str(output_dir),
        "export_gguf": export_gguf,
        "hf_repo": hf_repo,
    }


def run_cloud_training(args: argparse.Namespace) -> None:
    """Execute Unsloth/TRL QLoRA training on a cloud GPU environment."""
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    plan = build_training_plan(
        base_model=args.model,
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        stage=args.stage,
        export_gguf=args.export_gguf,
        hf_repo=args.hf_repo,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=plan["sft"]["max_seq_length"],
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=plan["lora"]["r"],
        target_modules=plan["lora"]["target_modules"],
        lora_alpha=plan["lora"]["lora_alpha"],
        lora_dropout=0.0,
        use_gradient_checkpointing="unsloth",
    )

    if args.stage in ("sft", "all"):
        train_ds = load_dataset("json", data_files=str(Path(args.data_dir) / "sft_train.jsonl"), split="train")
        val_ds = load_dataset("json", data_files=str(Path(args.data_dir) / "sft_val.jsonl"), split="train")

        def _format_chat(example: dict[str, Any]) -> dict[str, str]:
            text = tokenizer.apply_chat_template(example["conversations"], tokenize=False, add_generation_prompt=False)
            return {"text": text}

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds.map(_format_chat),
            eval_dataset=val_ds.map(_format_chat),
            args=SFTConfig(
                output_dir=str(out / "sft_checkpoints"),
                dataset_text_field="text",
                num_train_epochs=plan["sft"]["epochs"],
                per_device_train_batch_size=plan["sft"]["batch_size"],
                gradient_accumulation_steps=plan["sft"]["grad_accum"],
                learning_rate=plan["sft"]["learning_rate"],
                lr_scheduler_type="cosine",
                logging_steps=10,
                save_strategy="epoch",
            ),
        )
        trainer.train()
        model.save_pretrained(str(out / "lora_sft"))
        tokenizer.save_pretrained(str(out / "lora_sft"))

    if args.stage in ("dpo", "all"):
        dpo_ds = load_dataset("json", data_files=str(Path(args.data_dir) / "dpo_pairs.jsonl"), split="train")
        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=dpo_ds,
            args=DPOConfig(
                output_dir=str(out / "dpo_checkpoints"),
                num_train_epochs=plan["dpo"]["epochs"],
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                learning_rate=plan["dpo"]["learning_rate"],
                beta=plan["dpo"]["beta"],
                logging_steps=10,
            ),
        )
        dpo_trainer.train()

    final_lora = out / "final_lora"
    model.save_pretrained(str(final_lora))
    tokenizer.save_pretrained(str(final_lora))

    if args.export_gguf:
        model.save_pretrained_gguf(str(out / "gguf"), tokenizer, quantization_method=args.export_gguf)

    if args.hf_repo and os.getenv("HF_TOKEN"):
        model.push_to_hub_merged(args.hf_repo, tokenizer, save_method="merged_16bit", token=os.getenv("HF_TOKEN"))
        print(f"Pushed merged model to huggingface.co/{args.hf_repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud Unsloth QLoRA SFT + DPO trainer for JarvisCore.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--data-dir", default="./workspace/datasets")
    parser.add_argument("--output-dir", default="./workspace/trained_brain")
    parser.add_argument("--stage", choices=("sft", "dpo", "all"), default="all")
    parser.add_argument("--export-gguf", default=None, help="Optional GGUF quant method, e.g. q4_k_m")
    parser.add_argument("--hf-repo", default=None, help="Optional private HF destination repo (user/model)")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Context length for QLoRA (2048 fits T4 16GB)")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device SFT microbatch size")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--dry-run", action="store_true", help="Validate datasets and print GPU training plan without GPU")
    args = parser.parse_args()

    plan = build_training_plan(
        base_model=args.model,
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        stage=args.stage,
        export_gguf=args.export_gguf,
        hf_repo=args.hf_repo,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    run_cloud_training(args)


if __name__ == "__main__":
    main()
