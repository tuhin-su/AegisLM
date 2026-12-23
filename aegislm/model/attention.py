"""
Chapter 3: Causal Multi-Head Self-Attention
===========================================

Self-attention lets every token in a sequence gather information from other
tokens. In a **decoder-only** (autoregressive) language model, token ``t`` may
only attend to itself and earlier tokens ``0..t``—never future tokens ``t+1..T-1``.

Mathematically, for each attention head we compute:

    Attention(Q, K, V) = softmax( (Q K^T) / sqrt(d_k) + M ) V

where:
- ``Q`` (Queries): "what am I looking for?"
- ``K`` (Keys): "what do I contain?"
- ``V`` (Values): "what information do I pass along if attended to?"
- ``sqrt(d_k)``: prevents dot products from growing too large and pushing softmax
  into tiny-gradient regions.
- ``M``: causal mask with ``0`` on/below the main diagonal and ``-inf`` above it,
  forcing ``softmax`` weights for future tokens to exact ``0.0``.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention implemented from PyTorch primitives."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        """Initialize Q, K, V, and output projections plus the static causal mask.

        Args:
            d_model: Input and output hidden dimension.
            n_heads: Number of parallel attention heads.
            max_seq_len: Maximum supported context length for the causal mask buffer.
            dropout: Dropout probability on attention probabilities and output projection.
            bias: Whether linear projections include bias terms.
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.scale = 1.0 / math.sqrt(self.d_head)

        # Separate linear projections make the Q, K, V roles explicit for learning
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        # Recombines information across all heads back into the residual stream
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Precompute the lower-triangular causal mask once as a non-persistent buffer
        # (1/True on and below diagonal = allowed; 0/False above diagonal = future/masked)
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, max_seq_len, max_seq_len),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute causal multi-head self-attention over sequence ``x``.

        Args:
            x: Input tensor of shape ``(batch_size, seq_len, d_model)``.
            attention_mask: Optional padding mask of shape ``(batch_size, seq_len)``
                where ``1``/``True`` marks real tokens and ``0``/``False`` marks padding.

        Returns:
            Contextualized tensor of shape ``(batch_size, seq_len, d_model)``.
        """
        batch_size, seq_len, _ = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )

        # 1. Project inputs to Q, K, V and split d_model into (n_heads, d_head).
        #    Transpose to (B, n_heads, T, d_head) so matrix multiplication runs per head.
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # 2. Compute FlashAttention / Memory-Efficient Attention (O(N) VRAM instead of O(N^2))
        dropout_p = self.attn_dropout.p if self.training else 0.0
        if attention_mask is None:
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        else:
            causal = self.causal_mask[:, :, :seq_len, :seq_len]
            pad_mask = attention_mask.to(dtype=torch.bool).view(batch_size, 1, 1, seq_len)
            combined_mask = causal & pad_mask
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=combined_mask, dropout_p=dropout_p, is_causal=False
            )

        # 3. Concatenate heads back into (B, T, d_model) and apply output projection
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(context))
