"""Simple function-based data cleaning, sharding, and SFT preparation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aegislm.data.agent_sft import (
        format_for_aegislm_sft,
        format_for_openai_sft,
        iter_hf_records,
        iter_local_records,
        normalize_trajectory,
        prepare_agent_sft_data,
    )
    from aegislm.data.cleaning import (
        clean_text,
        is_duplicate_text,
        is_english_text,
        is_high_quality,
    )
    from aegislm.data.dataset import ShardedTokenDataset
    from aegislm.data.pipeline import assign_split, prepare_pretrain_data

__all__ = [
    "assign_split",
    "clean_text",
    "format_for_aegislm_sft",
    "format_for_openai_sft",
    "is_duplicate_text",
    "is_english_text",
    "is_high_quality",
    "iter_hf_records",
    "iter_local_records",
    "normalize_trajectory",
    "prepare_agent_sft_data",
    "prepare_pretrain_data",
    "ShardedTokenDataset",
]

_LAZY_MAP = {
    "assign_split": ("aegislm.data.pipeline", "assign_split"),
    "clean_text": ("aegislm.data.cleaning", "clean_text"),
    "format_for_aegislm_sft": ("aegislm.data.agent_sft", "format_for_aegislm_sft"),
    "format_for_openai_sft": ("aegislm.data.agent_sft", "format_for_openai_sft"),
    "is_duplicate_text": ("aegislm.data.cleaning", "is_duplicate_text"),
    "is_english_text": ("aegislm.data.cleaning", "is_english_text"),
    "is_high_quality": ("aegislm.data.cleaning", "is_high_quality"),
    "iter_hf_records": ("aegislm.data.agent_sft", "iter_hf_records"),
    "iter_local_records": ("aegislm.data.agent_sft", "iter_local_records"),
    "normalize_trajectory": ("aegislm.data.agent_sft", "normalize_trajectory"),
    "prepare_agent_sft_data": ("aegislm.data.agent_sft", "prepare_agent_sft_data"),
    "prepare_pretrain_data": ("aegislm.data.pipeline", "prepare_pretrain_data"),
    "ShardedTokenDataset": ("aegislm.data.dataset", "ShardedTokenDataset"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_name, attr_name = _LAZY_MAP[name]
        module = __import__(mod_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
