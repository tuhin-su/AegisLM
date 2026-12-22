"""
Chapter 6: Pre-LayerNorm Transformer Decoder Block
==================================================

A Transformer block pairs **Causal Self-Attention** (communication between tokens)
with a **Feed-Forward Network** (computation at each token), wrapped in **Pre-LayerNorm**
and **Residual Connections**:

    x = x + Attention(LayerNorm(x))
    x = x + FFN(LayerNorm(x))

Why Pre-LayerNorm + Residuals?
- Residual connections (``x + ...``) give gradients an unimpeded highway backward
  from the loss to early layers, preventing vanishing gradients.
- Normalizing *before* each sub-layer (Pre-LN) keeps activation scales well-behaved
  even at initialization, eliminating the need for fragile learning-rate tuning.
"""

from typing import Optional

import torch
import torch.nn as nn

from aegislm.model.attention import CausalSelfAttention
from aegislm.model.config import AegisLMConfig
from aegislm.model.ffn import FeedForward
from aegislm.model.norm import LayerNorm


class TransformerBlock(nn.Module):
    """Single decoder-only Transformer layer with Pre-LN and residual connections."""

    def __init__(self, config: AegisLMConfig) -> None:
        """Construct pre-attention norm, causal attention, pre-FFN norm, and FFN."""
        super().__init__()
        self.ln1 = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.attn = CausalSelfAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            bias=config.bias,
        )
        self.ln2 = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.ffn = FeedForward(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout,
            bias=config.bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply one full attention + FFN residual pass.

        Args:
            x: Residual stream tensor of shape ``(batch_size, seq_len, d_model)``.
            attention_mask: Optional padding mask of shape ``(batch_size, seq_len)``.

        Returns:
            Updated residual stream tensor of shape ``(batch_size, seq_len, d_model)``.
        """
        # Sub-layer 1: Causal self-attention with Pre-LayerNorm and residual add
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask)
        # Sub-layer 2: Position-wise FFN with Pre-LayerNorm and residual add
        x = x + self.ffn(self.ln2(x))
        return x
