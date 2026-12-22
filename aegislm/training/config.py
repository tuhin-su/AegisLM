"""
Chapter 11a: Pretraining Configuration
======================================

Stores all optimizer, schedule, batching, hardware, and logging hyperparameters
for causal language-model pretraining in a validated dataclass backed by YAML.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainingConfig:
    """Configurable hyperparameters for causal LM pretraining."""

    data_dir: str = "data/tokenized/pretrain"
    tokenizer_path: str = "tokenizer/aegislm_bpe_4096.model"
    checkpoint_dir: str = "checkpoints/pretrain"
    log_dir: str = "logs/pretrain"

    batch_size: int = 2
    grad_accum_steps: int = 16
    seq_len: int = 512
    max_steps: int = 10000
    warmup_steps: int = 500
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    use_amp: bool = True
    device: str = "auto"
    num_workers: int = 2
    seed: int = 42

    log_interval: int = 10
    eval_interval: int = 250
    eval_steps: int = 50
    save_interval: int = 500

    def __post_init__(self) -> None:
        """Validate core training bounds after initialization."""
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Serialize training config to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        """Load and validate a TrainingConfig from a YAML file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Training config not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        """Write this TrainingConfig to a YAML file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
