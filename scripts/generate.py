"""CLI Step 7: Standalone autoregressive text generation from a saved checkpoint."""

import argparse
from pathlib import Path

from aegislm.inference import AegisGenerator, GenerationConfig
from aegislm.utils.reproducibility import set_seed


def main() -> None:
    """Load model + tokenizer from checkpoint and generate text for ``--prompt``."""
    parser = argparse.ArgumentParser(description="Generate text with AegisLM.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pretrain/best"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    gen = AegisGenerator.from_checkpoint(args.checkpoint, tokenizer_path=args.tokenizer)
    cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )

    if args.stream:
        print(args.prompt, end="", flush=True)
        for chunk in gen.stream_generate(args.prompt, config=cfg):
            print(chunk, end="", flush=True)
        print()
    else:
        output = gen.generate(args.prompt, config=cfg)
        print(f"{args.prompt}{output}")


if __name__ == "__main__":
    main()
