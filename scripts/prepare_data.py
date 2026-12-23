"""Step 3: Clean, deduplicate, split, and tokenize all files in data/raw/."""

from pathlib import Path

from aegislm.data import prepare_pretrain_data
from aegislm.tokenizer import load_tokenizer

# =============================================================================
# SETTINGS (Edit here if needed):
#   - Input raw text            <- data/raw/*.txt & *.jsonl
#   - Input tokenizer           <- tokenizer/aegislm_bpe_32768.model
#   - Output token shards       -> data/tokenized/pretrain_agent/*.bin + manifest.json
# =============================================================================
INPUT_DIR = Path("data/raw")
TOKENIZER_PATH = Path("tokenizer/aegislm_bpe_32768.model")
OUTPUT_DIR = Path("data/tokenized/pretrain_agent")
SHARD_SIZE_TOKENS = 5_000_000
VAL_RATIO = 0.02
TEST_RATIO = 0.02
MIN_CHARS = 50
FILTER_LANGUAGE = True
SEED = 42

input_files = sorted(INPUT_DIR.glob("*.txt")) + sorted(INPUT_DIR.glob("*.jsonl"))
if not input_files:
    raise SystemExit(f"No .txt or .jsonl files found in {INPUT_DIR}")

print(f"Preparing {len(input_files)} file(s): {[p.name for p in input_files]}")

tok = load_tokenizer(TOKENIZER_PATH)
manifest = prepare_pretrain_data(
    input_files=input_files,
    tokenizer=tok,
    output_dir=OUTPUT_DIR,
    dataset_name="aegislm_agent_corpus",
    source_url="HuggingFace (fineweb-edu, wikipedia, open-web-math, codeparrot-clean)",
    license_name="Mixed Open Licenses",
    description="Pretraining corpus for reasoning, math, and coding",
    shard_size_tokens=SHARD_SIZE_TOKENS,
    val_ratio=VAL_RATIO,
    test_ratio=TEST_RATIO,
    seed=SEED,
    min_chars=MIN_CHARS,
    filter_language=FILTER_LANGUAGE,
)

print(f"Dataset ready in {OUTPUT_DIR}: {manifest['splits']}")
print("Next step: python scripts/pretrain.py")
