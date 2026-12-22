"""Dataset cleaning, deduplication, sharding, and PyTorch dataset loading."""

from aegislm.data.cleaning import (
    DocumentDeduplicator,
    clean_text,
    is_english_text,
    is_high_quality,
)
from aegislm.data.dataset import ShardedTokenDataset
from aegislm.data.pipeline import DatasetPipeline, ProvenanceRecord

__all__ = [
    "DocumentDeduplicator",
    "clean_text",
    "is_english_text",
    "is_high_quality",
    "ShardedTokenDataset",
    "DatasetPipeline",
    "ProvenanceRecord",
]
