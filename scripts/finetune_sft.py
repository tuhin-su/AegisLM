"""Step 7: Fine-tune the pretrained model on chat / tool-use SFT data."""

from pathlib import Path

from aegislm.tokenizer import load_tokenizer
from aegislm.training import SFTConfig, run_sft

# =============================================================================
# SETTINGS (Edit here if needed):
#   - SFT settings              <- configs/sft_agent.yaml
#   - Tokenizer                 <- tokenizer/aegislm_bpe_32768.model
#   - Saved SFT checkpoints     -> checkpoints/sft_agent/best & latest
#   - TensorBoard logs          -> logs/sft_agent/
# =============================================================================
SFT_CONFIG = Path("configs/sft_agent.yaml")
TOKENIZER_PATH = Path("tokenizer/aegislm_bpe_32768.model")

cfg = SFTConfig.from_yaml(SFT_CONFIG)
tok = load_tokenizer(TOKENIZER_PATH)

summary = run_sft(cfg, tok, tokenizer_path=TOKENIZER_PATH)
print(f"SFT complete: {summary}")
print("Next step: python scripts/generate.py")
