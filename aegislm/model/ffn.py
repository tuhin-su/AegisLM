"""
Chapter 4: Position-Wise Feed-Forward Network (FFN)
===================================================

While self-attention mixes information *across* token positions, the Feed-Forward
Network processes each token position *independently* through a two-layer MLP:

    FFN(x) = Dropout( W_2 * GELU(W_1 * x + b_1) + b_2 )

In AegisLM-Tiny, ``W_1`` expands ``d_model=384`` up to ``d_ff=1536`` (4x width),
applies smooth non-linear GELU activation, and ``W_2`` projects back down to ``384``.
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """Two-layer position-wise MLP with GELU non-linearity and dropout."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        """Initialize expansion (fc1), GELU activation, contraction (fc2), and dropout."""
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform hidden states independently at each sequence position.

        Args:
            x: Tensor of shape ``(batch_size, seq_len, d_model)``.

        Returns:
            Tensor of shape ``(batch_size, seq_len, d_model)``.
        """
        return self.dropout(self.fc2(self.act(self.fc1(x))))
