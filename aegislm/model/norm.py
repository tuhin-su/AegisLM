"""
Chapter 5: Layer Normalization
==============================

Layer Normalization stabilizes deep Transformer training by normalizing activations
across the feature dimension (``d_model``) for each token independently:

    y = ((x - mean(x)) / sqrt(var(x) + eps)) * gamma + beta

where ``gamma`` (weight) and ``beta`` (bias) are learnable per-feature parameters.
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Thin wrapper around ``nn.LayerNorm`` for consistent AegisLM configuration."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        """Initialize LayerNorm over the last dimension ``d_model``."""
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` across its last (hidden) dimension."""
        return self.norm(x)
