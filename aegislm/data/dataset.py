"""
Chapter 9c: Memory-Mapped PyTorch Dataset
=========================================

During pretraining, we do not load gigabytes of tokenized shards into system RAM.
Instead, ``ShardedTokenDataset`` opens each ``.bin`` shard with ``np.memmap``,
letting the OS page in only the slices needed for each batch.

For next-token prediction with context length ``T = seq_len``, we read a window
of ``T + 1`` tokens and split it into:
- ``input_ids = chunk[:-1]`` (tokens ``0 .. T-1``)
- ``targets   = chunk[1:]``  (tokens ``1 .. T``, shifted by 1 position)
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ShardedTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Zero-copy memory-mapped dataset serving ``(input_ids, targets)`` training windows."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        seq_len: int = 512,
    ) -> None:
        """Index all binary shards for ``split`` without loading them into RAM."""
        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_len = seq_len

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        if split not in manifest["splits"]:
            raise ValueError(f"Split '{split}' not found in manifest")

        split_info = manifest["splits"][split]
        self.shards: list[np.memmap] = []
        self.shard_lengths: list[int] = []
        self.cumulative_samples: list[int] = []
        total_samples = 0

        # Each sample requires seq_len + 1 contiguous tokens (for input + 1-step shifted target)
        window = seq_len + 1
        for shard_meta in split_info["shards"]:
            shard_path = self.data_dir / shard_meta["file"]
            mm = np.memmap(shard_path, dtype=np.uint16, mode="r")
            n_samples = max(0, (len(mm) - 1) // seq_len)
            if n_samples > 0:
                self.shards.append(mm)
                self.shard_lengths.append(len(mm))
                total_samples += n_samples
                self.cumulative_samples.append(total_samples)

        self._total_samples = total_samples
        self._window = window

    def __len__(self) -> int:
        """Return total number of non-overlapping ``seq_len`` windows across all shards."""
        return self._total_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch the ``idx``-th ``(input_ids, targets)`` pair using binary search over shards."""
        if idx < 0 or idx >= self._total_samples:
            raise IndexError(f"Index {idx} out of range [0, {self._total_samples})")

        # Binary search to find which shard owns global sample index `idx`
        lo, hi = 0, len(self.cumulative_samples) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if idx < self.cumulative_samples[mid]:
                hi = mid
            else:
                lo = mid + 1

        prev_total = self.cumulative_samples[lo - 1] if lo > 0 else 0
        local_idx = idx - prev_total
        start = local_idx * self.seq_len

        # Copy the small slice into int64 (required by PyTorch nn.Embedding and CrossEntropyLoss)
        chunk = np.asarray(self.shards[lo][start : start + self._window], dtype=np.int64)
        input_ids = torch.from_numpy(chunk[:-1].copy())
        targets = torch.from_numpy(chunk[1:].copy())
        return input_ids, targets
