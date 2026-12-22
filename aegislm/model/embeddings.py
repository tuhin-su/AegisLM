"""
Chapter 2: Token and Positional Embeddings
========================================

Neural networks operate on continuous vectors, not discrete integer token IDs.
This module converts integer token sequences of shape ``(B, T)`` into dense
continuous representations of shape ``(B, T, d_model)`` by summing:

1. **Token Embeddings**: A lookup table mapping each vocabulary ID to a learned vector.
2. **Learned Positional Embeddings**: A lookup table mapping each position
   ``0, 1, ..., T-1`` to a learned vector. Because self-attention is permutation-equivariant
   on its own, positional embeddings inject word-order information into the model.
"""

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Lookup table mapping discrete token IDs to ``d_model``-dimensional vectors."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        """Initialize the token embedding matrix of shape ``(vocab_size, d_model)``."""
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)

    @property
    def weight(self) -> torch.Tensor:
        """Expose the raw weight matrix so the output LM head can share (tie) it."""
        return self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up embeddings for token IDs.

        Args:
            input_ids: Integer tensor of shape ``(batch_size, seq_len)``.

        Returns:
            Float tensor of shape ``(batch_size, seq_len, d_model)``.
        """
        return self.embedding(input_ids)


class PositionalEmbedding(nn.Module):
    """Learned absolute positional embeddings for sequence positions ``[0, max_seq_len)``."""

    def __init__(self, max_seq_len: int, d_model: int) -> None:
        """Initialize the position lookup table of shape ``(max_seq_len, d_model)``."""
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(max_seq_len, d_model)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate positional vectors for a sequence of length ``seq_len``.

        Args:
            seq_len: Current sequence length ``T`` (must be ``<= max_seq_len``).
            device: Target device matching ``input_ids``.

        Returns:
            Float tensor of shape ``(seq_len, d_model)``.
        """
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )
        # Create position indices [0, 1, ..., seq_len - 1] on the same device as inputs
        positions = torch.arange(seq_len, dtype=torch.long, device=device)
        return self.embedding(positions)


class AegisEmbeddings(nn.Module):
    """Combines token and positional embeddings with dropout regularization."""

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
    ) -> None:
        """Initialize token embedding, positional embedding, and embedding dropout."""
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.positional_embedding = PositionalEmbedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute initial hidden states entering the first Transformer block.

        Args:
            input_ids: Token IDs of shape ``(batch_size, seq_len)``.

        Returns:
            Embedded representations of shape ``(batch_size, seq_len, d_model)``.
        """
        _, seq_len = input_ids.shape
        tok_emb = self.token_embedding(input_ids)              # (B, T, d_model)
        pos_emb = self.positional_embedding(seq_len, input_ids.device)  # (T, d_model)

        # Broadcast pos_emb across the batch dimension and apply dropout
        return self.dropout(tok_emb + pos_emb.unsqueeze(0))
