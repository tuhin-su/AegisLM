"""
Chapter 10a: Reproducibility & RNG State Management
===================================================

To make experiments reproducible and checkpoint resumption exact, we seed all
random number generators (Python ``random``, NumPy, PyTorch CPU, and CUDA) and
snapshot/restore their internal states inside every training checkpoint.
"""

import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + all CUDA devices) deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict[str, Any]:
    """Snapshot current RNG states so training can resume with identical randomness."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG states from a checkpoint snapshot.

    Note: PyTorch's ``set_rng_state`` requires CPU ``ByteTensor`` objects, so we
    explicitly call ``.cpu()`` in case the checkpoint was loaded with a CUDA ``map_location``.
    """
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])
