"""CLI to probe 28 layers, sculpt Dual-Head Router + Takeover adapters, and serve on Apple Silicon MLX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nanobot.jarvis.dual_brain_core import (
    DualBrainEngine,
    make_dual_brain_http_server,
    probe_qwen_layer_circuits,
    train_dual_heads_mlx,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-Head Qwen2.5-7B-Instruct-4bit MLX probe/train/serve CLI.")
    parser.add_argument("--model-path", default="./workspace/models/qwen2.5-7b-4bit")
    parser.add_argument("--data-dir", default="./workspace/datasets")
    parser.add_argument("--out-dir", default="./workspace/dual_brain")
    parser.add_argument("--action", choices=("probe", "train", "serve", "all"), default="all")
    parser.add_argument("--router-iters", type=int, default=60)
    parser.add_argument("--takeover-iters", type=int, default=50)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()

    model_path = Path(args.model_path)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    if args.action == "probe":
        from mlx_lm import load

        model, tokenizer = load(str(model_path))
        metrics, by_layer = probe_qwen_layer_circuits(
            model,
            tokenizer,
            dataset_dir=data_dir,
            output_dir=out_dir,
            top_k_layers=8,
        )
        print(json.dumps({
            "selected_layers": sorted(by_layer.keys()),
            "top_metrics": [m.to_dict() for m in sorted(metrics, key=lambda x: (x.holdout_acc, x.combined_score), reverse=True)[:8]],
        }, indent=2))
        return

    if args.action in ("train", "all"):
        summary = train_dual_heads_mlx(
            model_path=model_path,
            dataset_dir=data_dir,
            out_dir=out_dir,
            router_iters=args.router_iters,
            takeover_iters=args.takeover_iters,
            rank=args.rank,
        )
        print(json.dumps(summary, indent=2))
        if args.action == "train":
            return

    engine = DualBrainEngine.from_workspace(model_path=model_path, dual_dir=out_dir)
    srv = make_dual_brain_http_server(engine, host=args.host, port=args.port)
    print(f"DualBrain 7B MLX server live on http://{args.host}:{args.port}/v1 ({json.dumps(engine.status_dict())})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped DualBrain server.")
        srv.server_close()


if __name__ == "__main__":
    main()
