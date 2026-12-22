"""CLI Step 2: Train a custom SentencePiece BPE tokenizer on raw text files."""

import argparse
from pathlib import Path

from aegislm.tokenizer import AegisTokenizer


def main() -> None:
    """Parse CLI arguments and train the BPE tokenizer from scratch."""
    parser = argparse.ArgumentParser(description="Train AegisLM SentencePiece BPE tokenizer.")
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Input text file(s) for tokenizer training.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("tokenizer/aegislm_bpe_4096"),
        help="Output model prefix (creates <prefix>.model and <prefix>.vocab).",
    )
    parser.add_argument("--vocab-size", type=int, default=4096, help="Vocabulary size.")
    parser.add_argument(
        "--character-coverage", type=float, default=0.9995, help="Character coverage."
    )
    args = parser.parse_args()

    tok = AegisTokenizer.train(
        input_files=args.input,
        model_prefix=args.output_prefix,
        vocab_size=args.vocab_size,
        character_coverage=args.character_coverage,
    )
    print(
        f"Trained tokenizer saved to {tok.model_path} "
        f"(vocab_size={tok.vocab_size}, pad={tok.pad_id}, unk={tok.unk_id}, "
        f"bos={tok.bos_id}, eos={tok.eos_id})"
    )


if __name__ == "__main__":
    main()
