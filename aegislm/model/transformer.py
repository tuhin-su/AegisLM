"""
Chapter 7: Complete Decoder-Only Transformer Language Model
===========================================================

This module assembles all building blocks into **AegisLMModel**:

    input_ids (B, T)
       -> AegisEmbeddings (Token + Positional + Dropout)  -> (B, T, d_model)
       -> N x TransformerBlock (Pre-LN Causal Attn + FFN) -> (B, T, d_model)
       -> Final LayerNorm (ln_f)                          -> (B, T, d_model)
       -> LM Head Linear (tied with TokenEmbedding)       -> logits (B, T, vocab_size)

When ``targets`` are provided, it computes the standard causal next-token
prediction Cross-Entropy loss over all unmasked positions.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from aegislm.model.block import TransformerBlock
from aegislm.model.config import AegisLMConfig
from aegislm.model.embeddings import AegisEmbeddings
from aegislm.model.norm import LayerNorm


class AegisLMModel(nn.Module):
    """Complete decoder-only Transformer language model (AegisLM)."""

    def __init__(self, config: AegisLMConfig) -> None:
        """Build the full Transformer stack, tie embeddings, and initialize weights."""
        super().__init__()
        self.config = config

        self.embeddings = AegisEmbeddings(
            vocab_size=config.vocab_size,
            max_seq_len=config.max_seq_len,
            d_model=config.d_model,
            dropout=config.dropout,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        # Pre-LN architectures require one final LayerNorm after the last block
        self.ln_f = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: input embedding and output projection share the same matrix,
        # saving ~1.57M parameters and enforcing geometric consistency between input/output tokens.
        if config.tie_embeddings:
            self.lm_head.weight = self.embeddings.token_embedding.weight

        # Initialize all layers from scratch (random normal + zero biases)
        self.apply(self._init_weights)

        # Scale residual output projections by 1 / sqrt(2 * n_layers) so variance
        # along the residual stream does not grow linearly with depth.
        residual_std = config.init_std / math.sqrt(2.0 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize Linear, Embedding, and LayerNorm parameters from scratch."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run a forward pass and optionally compute next-token Cross-Entropy loss.

        Args:
            input_ids: Token IDs of shape ``(batch_size, seq_len)``.
            attention_mask: Optional padding mask of shape ``(batch_size, seq_len)``
                with ``1``/``True`` for valid tokens and ``0``/``False`` for padding.
            targets: Optional target token IDs of shape ``(batch_size, seq_len)``,
                already shifted by +1 relative to ``input_ids``
                (e.g., ``input_ids = seq[:, :-1]``, ``targets = seq[:, 1:]``).
            ignore_index: Target ID excluded from loss computation (used for padding
                and prompt-token masking during instruction fine-tuning).

        Returns:
            Tuple ``(logits, loss)`` where ``logits`` has shape
            ``(batch_size, seq_len, vocab_size)`` and ``loss`` is a scalar tensor
            (or ``None`` when ``targets`` is not provided).
        """
        x = self.embeddings(input_ids)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            # Flatten (B, T, V) -> (B*T, V) and (B, T) -> (B*T,) for cross_entropy
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=ignore_index,
            )

        return logits, loss

    def num_parameters(self, only_trainable: bool = False) -> int:
        """Count unique model parameters (tied weights are counted only once)."""
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
