"""
Chapter 1: Model Configuration and Validation
=============================================

Before building any neural network, we define a single source of truth for its
hyperparameters. Keeping configuration separate from implementation lets us
experiment with different model sizes (e.g., AegisLM-Tiny vs. larger variants)
without touching model code, and guarantees that saved checkpoints always carry
the exact architectural recipe needed to reconstruct them.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AegisLMConfig:
    """Architectural hyperparameters for the AegisLM decoder-only Transformer.

    Attributes:
        model_name: Human-readable identifier for this model variant.
        version: Semantic version string of the architecture definition.
        vocab_size: Number of unique subword tokens the model can read/predict.
        max_seq_len: Maximum context window length (in tokens) the model supports.
        n_layers: Number of stacked Transformer decoder blocks.
        d_model: Width of the residual stream (hidden state dimension).
        n_heads: Number of parallel self-attention heads per layer.
            Must evenly divide ``d_model`` so each head has ``d_head = d_model // n_heads``.
        d_ff: Inner width of the position-wise feed-forward network (typically ``4 * d_model``).
        dropout: Dropout probability applied to embeddings, attention weights, and residuals.
        bias: Whether linear projections (Q, K, V, out, FFN) include learnable bias vectors.
        tie_embeddings: If True, share weights between the input token embedding table
            and the final output vocabulary projection (reduces parameters and regularizes).
        layer_norm_eps: Small constant added to variance in LayerNorm for numerical stability.
        init_std: Standard deviation for normal weight initialization (e.g., 0.02).
    """

    model_name: str = "AegisLM-Tiny"
    version: str = "0.1.0"
    vocab_size: int = 4096
    max_seq_len: int = 512
    n_layers: int = 5
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    dropout: float = 0.1
    bias: bool = True
    tie_embeddings: bool = True
    layer_norm_eps: float = 1e-5
    init_std: float = 0.02

    def __post_init__(self) -> None:
        """Automatically validate hyperparameters right after instantiation."""
        self.validate()

    def validate(self) -> None:
        """Check that all architectural constraints are mathematically valid.

        Raises:
            ValueError: If any dimension is non-positive, ``d_model`` is not
                divisible by ``n_heads``, or probabilities/constants are out of bounds.
        """
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        # Multi-head attention splits d_model evenly across n_heads
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.layer_norm_eps <= 0.0:
            raise ValueError(
                f"layer_norm_eps must be positive, got {self.layer_norm_eps}"
            )
        if self.init_std <= 0.0:
            raise ValueError(f"init_std must be positive, got {self.init_std}")

    @property
    def d_head(self) -> int:
        """Compute the dimensionality ``d_k`` of each individual attention head."""
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        """Convert this configuration dataclass into a plain Python dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AegisLMConfig":
        """Construct and validate a config instance from a dictionary."""
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        """Serialize the configuration to a human-readable YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AegisLMConfig":
        """Load and validate a configuration from a YAML file on disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid YAML config in {path}: expected mapping")
        return cls.from_dict(data)
