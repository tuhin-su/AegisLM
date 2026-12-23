"""Step 4: Pretrain AegisLM-Agent from scratch."""

from pathlib import Path

from aegislm.model import AegisLMConfig
from aegislm.training import TrainingConfig, run_pretraining

# =============================================================================
# SETTINGS (Edit here if needed):
#   - Model & train settings    <- configs/aegislm_agent.yaml & configs/pretrain_agent.yaml
#   - Input token shards        <- data/tokenized/pretrain_agent/*.bin
#   - Saved checkpoints         -> checkpoints/pretrain_agent/best & latest
#   - TensorBoard logs          -> logs/pretrain_agent/
# =============================================================================
MODEL_CONFIG = Path("configs/aegislm_agent.yaml")
TRAIN_CONFIG = Path("configs/pretrain_agent.yaml")
RESUME_FROM = None  # Set to Path("checkpoints/pretrain_agent/latest") to resume

if __name__ == "__main__":
    model_cfg = AegisLMConfig.from_yaml(MODEL_CONFIG)
    train_cfg = TrainingConfig.from_yaml(TRAIN_CONFIG)

    summary = run_pretraining(model_cfg, train_cfg, resume_dir=RESUME_FROM)
    print(f"Pretraining complete: {summary}")
    print("Next step: python scripts/evaluate.py")
