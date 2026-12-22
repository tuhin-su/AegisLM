"""
Chapter 11c: Checkpoint Management (Safetensors + Full Trainer State)
=====================================================================

A self-contained checkpoint directory stores everything needed for both
inference and exact training resumption:
- ``model.safetensors``: Model weights in safe, zero-copy Safetensors format.
- ``config.yaml``: ``AegisLMConfig`` so the model can be reconstructed anywhere.
- ``tokenizer.model`` / ``.vocab``: The exact SentencePiece tokenizer used.
- ``trainer_state.pt``: Optimizer moments, LR scheduler step, best val loss, and RNG states.
"""

from pathlib import Path
from typing import Any, Optional

from safetensors.torch import load_model, save_model
import torch

from aegislm.model import AegisLMConfig, AegisLMModel
from aegislm.tokenizer import AegisTokenizer
from aegislm.utils.reproducibility import get_rng_state, set_rng_state


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: AegisLMModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    step: int = 0,
    best_val_loss: float = float("inf"),
    tokenizer: Optional[AegisTokenizer] = None,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Persist model weights (Safetensors), config, tokenizer, and trainer state."""
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # safetensors.torch.save_model handles tied weights (shared tensors) cleanly
    save_model(model, str(out_dir / "model.safetensors"))
    model.config.to_yaml(out_dir / "config.yaml")

    if tokenizer is not None:
        tokenizer.save(out_dir, name="tokenizer")

    trainer_state: dict[str, Any] = {
        "step": step,
        "best_val_loss": best_val_loss,
        "rng_state": get_rng_state(),
        "extra": extra_metadata or {},
    }
    if optimizer is not None:
        trainer_state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        trainer_state["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(trainer_state, out_dir / "trainer_state.pt")
    return out_dir


def load_checkpoint(
    checkpoint_dir: str | Path,
    device: torch.device | str = "cpu",
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    restore_rng: bool = True,
) -> tuple[AegisLMModel, dict[str, Any]]:
    """Reconstruct ``AegisLMModel`` from Safetensors and optionally restore training state."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    config = AegisLMConfig.from_yaml(ckpt_dir / "config.yaml")
    model = AegisLMModel(config)
    load_model(model, str(ckpt_dir / "model.safetensors"), device=str(device))
    model.to(device)

    state_path = ckpt_dir / "trainer_state.pt"
    trainer_state: dict[str, Any] = {"step": 0, "best_val_loss": float("inf")}
    if state_path.exists():
        trainer_state = torch.load(state_path, map_location=device, weights_only=False)
        if optimizer is not None and "optimizer_state_dict" in trainer_state:
            optimizer.load_state_dict(trainer_state["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in trainer_state:
            scheduler.load_state_dict(trainer_state["scheduler_state_dict"])
        if restore_rng and "rng_state" in trainer_state:
            set_rng_state(trainer_state["rng_state"])

    return model, trainer_state
