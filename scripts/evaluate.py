"""CLI Step 5: Evaluate a saved AegisLM checkpoint on validation or test shards."""

import argparse
from pathlib import Path

from aegislm.training.evaluator import evaluate_checkpoint


def main() -> None:
    """Load a checkpoint and report loss, perplexity, throughput, and VRAM usage."""
    parser = argparse.ArgumentParser(description="Evaluate an AegisLM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pretrain/best"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/tokenized/pretrain"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    metrics = evaluate_checkpoint(
        checkpoint_dir=args.checkpoint,
        data_dir=args.data_dir,
        split=args.split,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        device=args.device,
    )
    print(f"Evaluation ({args.split}) for {args.checkpoint}: {metrics}")


if __name__ == "__main__":
    main()
