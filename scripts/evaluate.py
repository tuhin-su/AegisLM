"""Step 5: Evaluate the pretrained model on the test split (loss & perplexity)."""

from pathlib import Path

from aegislm.training.evaluator import evaluate_checkpoint

# =============================================================================
# SETTINGS (Edit here if needed):
#   - Model checkpoint          <- checkpoints/pretrain_agent/best/
#   - Evaluation token shards   <- data/tokenized/pretrain_agent/
# =============================================================================
CHECKPOINT_DIR = Path("checkpoints/pretrain_agent/best")
DATA_DIR = Path("data/tokenized/pretrain_agent")
SPLIT = "test"
SEQ_LEN = 2048
BATCH_SIZE = 2
MAX_BATCHES = 100
DEVICE = "auto"

metrics = evaluate_checkpoint(
    checkpoint_dir=CHECKPOINT_DIR,
    data_dir=DATA_DIR,
    split=SPLIT,
    seq_len=SEQ_LEN,
    batch_size=BATCH_SIZE,
    max_batches=MAX_BATCHES,
    device=DEVICE,
)

print(f"Evaluation ({SPLIT}) for {CHECKPOINT_DIR}: {metrics}")
print("Next step: python scripts/prepare_agent_sft.py")
