"""
Chapter 11b: Learning-Rate Schedule (Linear Warmup + Cosine Decay)
==================================================================

At step 0, weights are random and gradients can be large/noisy. **Linear warmup**
ramps the learning rate gently from ~0 up to ``max_lr`` over ``warmup_steps``.
Afterward, **Cosine decay** smoothly lowers the learning rate down to
``min_lr_ratio * max_lr`` so the model settles into a sharp minimum.
"""

import math
import torch
from torch.optim.lr_scheduler import LambdaLR


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """Create a PyTorch ``LambdaLR`` implementing linear warmup then cosine decay."""

    def lr_lambda(current_step: int) -> float:
        # Phase 1: Linear warmup from 1/warmup_steps -> 1.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        # Phase 3: Floor at min_lr_ratio once max_steps is reached
        if current_step >= max_steps:
            return min_lr_ratio
        # Phase 2: Cosine annealing from 1.0 -> min_lr_ratio
        decay_steps = max(1, max_steps - warmup_steps)
        progress = float(current_step - warmup_steps) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)
