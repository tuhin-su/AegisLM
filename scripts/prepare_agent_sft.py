"""Step 6: Prepare chat/tool-use JSONL trajectories for SFT."""

from itertools import chain
import json
from pathlib import Path

from aegislm.data.agent_sft import (
    iter_hf_records,
    iter_local_records,
    prepare_agent_sft_data,
)

# =============================================================================
# SETTINGS (Edit here — comment/uncomment datasets below):
#   - Output train/val JSONL -> data/processed/agent_sft/sft_train.jsonl & sft_val.jsonl
# =============================================================================
OUTPUT_DIR = Path("data/processed/agent_sft")
OUTPUT_FORMAT = "aegislm"  # "aegislm" or "openai"
MAX_SAMPLES_PER_DATASET = 5_000
VAL_RATIO = 0.05
SEED = 42

# Uncomment local JSON/JSONL files or folders if you have any:
LOCAL_INPUTS: list[Path] = [
    # Path("data/raw/my_trajectories.jsonl"),
]

# Comment (#) or uncomment Hugging Face SFT / Thinking / Tool-Calling datasets:
HF_SFT_DATASETS = [
    # --- CATEGORY: coding_agents & tool_calling ---
    {"hf_id": "NousResearch/hermes-function-calling-v1", "subset": None, "split": "train"},
    # {"hf_id": "Salesforce/xlam-function-calling-60k", "subset": None, "split": "train"},
    # {"hf_id": "nebius/SWE-agent-trajectories", "subset": None, "split": "train"},
    # {"hf_id": "glaiveai/glaive-function-calling-v2", "subset": None, "split": "train"},
    # {"hf_id": "ise-uiuc/Magicoder-OSS-Instruct-75K", "subset": None, "split": "train"},

    # --- CATEGORY: thinking & reasoning ---
    # {"hf_id": "bespokelabs/Bespoke-Stratos-17k", "subset": None, "split": "train"},
    # {"hf_id": "nvidia/OpenCodeReasoning", "subset": None, "split": "train"},
    # {"hf_id": "open-r1/OpenR1-Math-220k", "subset": None, "split": "train"},

    # --- CATEGORY: chat & alignment ---
    # {"hf_id": "allenai/tulu-3-sft-mixture", "subset": None, "split": "train"},
    # {"hf_id": "HuggingFaceH4/ultrachat_200k", "subset": None, "split": "train_sft"},
    # {"hf_id": "Anthropic/hh-rlhf", "subset": None, "split": "train"},
]

streams = []
if LOCAL_INPUTS:
    streams.append(iter_local_records(LOCAL_INPUTS))
for item in HF_SFT_DATASETS:
    streams.append(
        iter_hf_records(
            dataset_name=item["hf_id"],
            split=item["split"],
            subset=item["subset"],
            max_samples=MAX_SAMPLES_PER_DATASET,
        )
    )

manifest = prepare_agent_sft_data(
    records=chain.from_iterable(streams),
    output_dir=OUTPUT_DIR,
    output_format=OUTPUT_FORMAT,
    val_ratio=VAL_RATIO,
    seed=SEED,
)
print(json.dumps(manifest, indent=2))
print("Next step: python scripts/finetune_sft.py")
