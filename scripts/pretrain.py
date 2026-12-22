"""CLI Step 4: Pretrain AegisLM from random weights (or resume from a checkpoint)."""

import argparse
from pathlib import Path

from aegislm.model import AegisLMConfig
from aegislm.tokenizer import AegisTokenizer
from aegislm.training import Pretrainer, TrainingConfig


def main() -> None:
    """Load model/training configs, optionally resume, and run causal LM pretraining."""
    parser = argparse.ArgumentParser(description="Pretrain AegisLM from scratch.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/aegislm_tiny.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/pretrain_tiny.yaml"))
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint dir to resume from.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument("--eval-interval", type=int, default=None, help="Override eval_interval.")
    parser.add_argument("--save-interval", type=int, default=None, help="Override save_interval.")
    args = parser.parse_args()

    model_cfg = AegisLMConfig.from_yaml(args.model_config)
    train_cfg = TrainingConfig.from_yaml(args.train_config)
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.eval_interval is not None:
        train_cfg.eval_interval = args.eval_interval
    if args.save_interval is not None:
        train_cfg.save_interval = args.save_interval

    tok_path = Path(train_cfg.tokenizer_path)
    tokenizer = AegisTokenizer.load(tok_path) if tok_path.exists() else None

    trainer = Pretrainer(model_cfg, train_cfg, tokenizer=tokenizer)
    if args.resume is not None:
        trainer.resume(args.resume)
        print(f"Resumed training from {args.resume} at step {trainer.step}")

    summary = trainer.train()
    print(f"Pretraining complete: {summary}")


if __name__ == "__main__":
    main()
