"""CLI Step 6: Supervised Instruction Fine-Tuning (SFT) on conversational JSONL data."""

import argparse
from pathlib import Path

from aegislm.tokenizer import AegisTokenizer
from aegislm.training.sft import SFTConfig, SFTTrainer


def main() -> None:
    """Load SFT config and tokenizer, then fine-tune the pretrained checkpoint."""
    parser = argparse.ArgumentParser(description="Instruction fine-tune AegisLM.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft_tiny.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/aegislm_bpe_4096.model"))
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = SFTConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps

    tok = AegisTokenizer.load(args.tokenizer)
    trainer = SFTTrainer(cfg, tok)
    summary = trainer.train()
    print(f"SFT complete: {summary}")


if __name__ == "__main__":
    main()
