"""
Chapter 11d: Model Evaluation & Perplexity
========================================

During evaluation, we disable gradient tracking (``@torch.no_grad()``) and switch
the model to ``eval()`` mode (disabling dropout) to measure:
- **Validation/Test Loss**: Average cross-entropy per token on unseen data.
- **Perplexity**: ``exp(loss)``, interpretable as the effective number of equally
  likely next-token choices the model is uncertain between (lower is better).
- **Throughput & Memory**: Tokens/sec and GPU VRAM usage.
"""

import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from aegislm.data import ShardedTokenDataset
from aegislm.training.checkpoint import load_checkpoint
from aegislm.utils.hardware import detect_hardware, get_memory_stats


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_dir: str | Path,
    data_dir: str | Path,
    split: str = "test",
    seq_len: int = 512,
    batch_size: int = 2,
    max_batches: int = 100,
    device: str = "auto",
) -> dict[str, float]:
    """Evaluate a saved checkpoint on a tokenized ``val`` or ``test`` split."""
    hw = detect_hardware(device)
    model, state = load_checkpoint(checkpoint_dir, device=hw.device, restore_rng=False)
    model.eval()

    ds = ShardedTokenDataset(data_dir, split=split, seq_len=seq_len)
    if len(ds) == 0:
        raise ValueError(f"Evaluation split '{split}' is empty in {data_dir}")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    losses: list[float] = []
    total_tokens = 0
    t0 = time.perf_counter()

    for idx, (input_ids, targets) in enumerate(loader):
        if idx >= max_batches:
            break
        input_ids = input_ids.to(hw.device)
        targets = targets.to(hw.device)
        with torch.amp.autocast(
            device_type=hw.device.type,
            dtype=hw.amp_dtype,
            enabled=hw.amp_supported,
        ):
            _, loss = model(input_ids, targets=targets)
        if loss is not None:
            losses.append(float(loss.item()))
            total_tokens += input_ids.numel()

    elapsed = max(time.perf_counter() - t0, 1e-6)
    mean_loss = sum(losses) / len(losses)
    mem = get_memory_stats(hw.device)

    return {
        "step": float(state.get("step", 0)),
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20.0)),
        "tokens_evaluated": float(total_tokens),
        "tokens_per_sec": total_tokens / elapsed,
        "gpu_allocated_mb": mem["allocated_mb"],
        "gpu_peak_mb": mem["peak_mb"],
    }
