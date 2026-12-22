"""CLI Step 3: Clean, deduplicate, split, and tokenize raw text into binary shards."""

import argparse
from pathlib import Path

from aegislm.data import DatasetPipeline, ProvenanceRecord
from aegislm.tokenizer import AegisTokenizer


def main() -> None:
    """Run the streaming dataset pipeline and record manifest + provenance metadata."""
    parser = argparse.ArgumentParser(description="Prepare tokenized dataset shards for AegisLM.")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Raw .txt or .jsonl files.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to trained .model file.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/tokenized/pretrain"))
    parser.add_argument("--dataset-name", type=str, default="custom_corpus")
    parser.add_argument("--source-url", type=str, default="local")
    parser.add_argument("--license", type=str, default="CC0 / Public Domain")
    parser.add_argument("--description", type=str, default="Pretraining text corpus")
    parser.add_argument("--shard-size-tokens", type=int, default=5_000_000)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--test-ratio", type=float, default=0.02)
    parser.add_argument("--min-chars", type=int, default=50)
    parser.add_argument("--no-lang-filter", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tok = AegisTokenizer.load(args.tokenizer)
    pipeline = DatasetPipeline(
        tokenizer=tok,
        output_dir=args.output_dir,
        shard_size_tokens=args.shard_size_tokens,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        min_chars=args.min_chars,
        filter_language=not args.no_lang_filter,
    )
    prov = ProvenanceRecord(
        dataset_name=args.dataset_name,
        source_url=args.source_url,
        license_name=args.license,
        description=args.description,
    )
    manifest = pipeline.process(args.input, prov)
    print(f"Dataset prepared in {args.output_dir}: {manifest['splits']}")


if __name__ == "__main__":
    main()
