"""Step 2: Train SentencePiece BPE tokenizer on all .txt files in data/raw/."""

from pathlib import Path

from aegislm.tokenizer import train_tokenizer

# =============================================================================
# SETTINGS (Edit here if needed):
#   - Input raw text            <- data/raw/*.txt
#   - Output tokenizer model    -> tokenizer/aegislm_bpe_32768.model & .vocab
# =============================================================================
INPUT_DIR = Path("data/raw")
OUTPUT_PREFIX = Path("tokenizer/aegislm_bpe_32768")
VOCAB_SIZE = 32768
CHARACTER_COVERAGE = 0.9995

input_files = sorted(INPUT_DIR.glob("*.txt"))
if not input_files:
    raise SystemExit(f"No .txt files found in {INPUT_DIR}")

print(f"Training tokenizer on {len(input_files)} file(s): {[p.name for p in input_files]}")

tok, model_path = train_tokenizer(
    input_files=input_files,
    model_prefix=OUTPUT_PREFIX,
    vocab_size=VOCAB_SIZE,
    character_coverage=CHARACTER_COVERAGE,
)

print(
    f"Saved tokenizer to {model_path} "
    f"(vocab_size={tok.GetPieceSize()}, pad={tok.pad_id()}, unk={tok.unk_id()}, "
    f"bos={tok.bos_id()}, eos={tok.eos_id()})"
)
print("Next step: python scripts/prepare_data.py")
