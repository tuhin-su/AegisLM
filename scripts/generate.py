"""Step 8: Generate text word-by-word from the trained model."""

from pathlib import Path

from aegislm.inference import (
    GenerationConfig,
    generate_text,
    load_model_for_inference,
    stream_text,
)
from aegislm.utils.reproducibility import set_seed

# =============================================================================
# SETTINGS (Edit PROMPT or CHECKPOINT_DIR here):
#   - Saved model & tokenizer   <- checkpoints/sft_agent/best/ (or pretrain_agent/best/)
# =============================================================================
CHECKPOINT_DIR = Path("checkpoints/sft_agent/best")
PROMPT = "<|user|>\nWrite a Python function to check if a number is prime.\n<|assistant|>\n"
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.8
TOP_K = 40
TOP_P = 0.9
REPETITION_PENALTY = 1.1
STREAM = True
SEED = 42

set_seed(SEED)
model, tok, device = load_model_for_inference(CHECKPOINT_DIR)
cfg = GenerationConfig(
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_k=TOP_K,
    top_p=TOP_P,
    repetition_penalty=REPETITION_PENALTY,
)

if STREAM:
    print(PROMPT, end="", flush=True)
    for chunk in stream_text(model, tok, device, PROMPT, config=cfg):
        print(chunk, end="", flush=True)
    print()
else:
    output = generate_text(model, tok, device, PROMPT, config=cfg)
    print(f"{PROMPT}{output}")
