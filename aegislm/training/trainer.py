"""
Chapter 11e: Causal Language-Model Pretraining Engine
=====================================================

Pretraining teaches the randomly initialized Transformer to predict the next
token across millions of text windows. To fit comfortably on a 6 GB laptop GPU
while maintaining a large effective batch size (``2 * 16 * 512 = 16,384`` tokens
per optimizer update), this engine uses:

1. **Gradient Accumulation**: Accumulates gradients over ``grad_accum_steps``
   micro-batches before calling ``optimizer.step()``.
2. **Automatic Mixed Precision (AMP)**: Runs forward/backward passes in
   ``bfloat16``/``float16`` for ~2x speedup and lower VRAM usage.
3. **Decoupled Weight Decay (AdamW)**: Applies weight decay to 2D weight matrices
   only, excluding 1D biases and LayerNorm gains.
4. **Gradient Norm Clipping**: Caps total gradient L2 norm at ``1.0`` to prevent
   training spikes.
5. **Checkpointing & TensorBoard**: Saves ``latest`` and ``best`` checkpoints
   and logs loss, LR, grad norm, throughput, and VRAM usage.
"""

import math
from pathlib import Path
import time
from typing import Optional

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from aegislm.data import ShardedTokenDataset
from aegislm.model import AegisLMConfig, AegisLMModel
from aegislm.tokenizer import AegisTokenizer
from aegislm.training.checkpoint import load_checkpoint, save_checkpoint
from aegislm.training.config import TrainingConfig
from aegislm.training.scheduler import build_cosine_warmup_scheduler
from aegislm.utils.hardware import detect_hardware, get_memory_stats
from aegislm.utils.reproducibility import set_seed


def create_optimizer(
    model: AegisLMModel,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
) -> torch.optim.AdamW:
    """Build AdamW with weight decay applied only to >=2D weight matrices.

    1D parameters (biases, LayerNorm scales) are excluded from weight decay
    because shrinking them toward zero hurts normalization and bias shifts.
    Tied parameters are deduplicated via ``id(param)``.
    """
    decay_params = []
    no_decay_params = []
    seen_ids: set[int] = set()
    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas)


class Pretrainer:
    """Orchestrates causal LM pretraining, periodic validation, and checkpointing."""

    def __init__(
        self,
        model_config: AegisLMConfig,
        train_config: TrainingConfig,
        tokenizer: Optional[AegisTokenizer] = None,
    ) -> None:
        """Initialize model, optimizer, LR scheduler, AMP scaler, and TensorBoard writer."""
        self.model_config = model_config
        self.train_config = train_config
        self.tokenizer = tokenizer

        set_seed(train_config.seed)
        self.hw = detect_hardware(train_config.device)
        self.device = self.hw.device
        self.use_amp = train_config.use_amp and self.hw.amp_supported
        self.amp_dtype = self.hw.amp_dtype if self.use_amp else None

        self.model = AegisLMModel(model_config).to(self.device)
        self.optimizer = create_optimizer(
            self.model,
            learning_rate=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
            betas=(train_config.beta1, train_config.beta2),
        )
        self.scheduler = build_cosine_warmup_scheduler(
            self.optimizer,
            warmup_steps=train_config.warmup_steps,
            max_steps=train_config.max_steps,
            min_lr_ratio=train_config.min_lr_ratio,
        )
        # GradScaler is only needed for float16 (bfloat16 has fp32 dynamic range)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.use_amp and self.amp_dtype == torch.float16),
        )

        self.step = 0
        self.best_val_loss = float("inf")
        self.writer = SummaryWriter(log_dir=train_config.log_dir)

    def resume(self, checkpoint_dir: str | Path) -> None:
        """Restore weights, optimizer moments, LR scheduler, step count, and RNG state."""
        loaded_model, state = load_checkpoint(
            checkpoint_dir,
            device=self.device,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            restore_rng=True,
        )
        self.model.load_state_dict(loaded_model.state_dict())
        # Re-establish weight tying after load_state_dict
        if self.model.config.tie_embeddings:
            self.model.lm_head.weight = self.model.embeddings.token_embedding.weight
        self.step = int(state.get("step", 0))
        self.best_val_loss = float(state.get("best_val_loss", float("inf")))

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader, max_batches: int) -> dict[str, float]:
        """Measure average validation loss and perplexity over up to ``max_batches``."""
        self.model.eval()
        losses: list[float] = []
        for idx, (input_ids, targets) in enumerate(val_loader):
            if idx >= max_batches:
                break
            input_ids = input_ids.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                _, loss = self.model(input_ids, targets=targets)
            if loss is not None:
                losses.append(float(loss.item()))
        self.model.train()
        if not losses:
            return {"val_loss": float("nan"), "val_ppl": float("nan")}
        mean_loss = sum(losses) / len(losses)
        return {"val_loss": mean_loss, "val_ppl": math.exp(min(mean_loss, 20.0))}

    def train(self) -> dict[str, float]:
        """Execute the main pretraining loop until ``max_steps``."""
        cfg = self.train_config
        train_ds = ShardedTokenDataset(cfg.data_dir, split="train", seq_len=cfg.seq_len)
        val_ds = ShardedTokenDataset(cfg.data_dir, split="val", seq_len=cfg.seq_len)

        if len(train_ds) == 0:
            raise ValueError(f"Training dataset is empty in {cfg.data_dir}")

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=(self.device.type == "cuda"),
            drop_last=True,
        )
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=cfg.batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
                pin_memory=(self.device.type == "cuda"),
            )
            if len(val_ds) > 0
            else None
        )

        ckpt_root = Path(cfg.checkpoint_dir)
        self.model.train()
        data_iter = iter(train_loader)
        last_train_loss = float("nan")
        tokens_per_step = cfg.batch_size * cfg.seq_len * cfg.grad_accum_steps

        try:
            while self.step < cfg.max_steps:
                t0 = time.perf_counter()
                self.optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0

                # Accumulate gradients across micro-batches to simulate a larger batch
                for _ in range(cfg.grad_accum_steps):
                    try:
                        input_ids, targets = next(data_iter)
                    except StopIteration:
                        data_iter = iter(train_loader)
                        input_ids, targets = next(data_iter)

                    input_ids = input_ids.to(self.device, non_blocking=True)
                    targets = targets.to(self.device, non_blocking=True)

                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.use_amp,
                    ):
                        _, loss = self.model(input_ids, targets=targets)
                        assert loss is not None
                        # Divide by grad_accum_steps so summed gradients match mean loss
                        scaled_loss = loss / cfg.grad_accum_steps

                    accum_loss += float(loss.item()) / cfg.grad_accum_steps
                    self.scaler.scale(scaled_loss).backward()

                # Unscale before clipping so grad_clip applies to true gradient magnitudes
                self.scaler.unscale_(self.optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip).item()
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.step += 1
                last_train_loss = accum_loss

                dt = max(time.perf_counter() - t0, 1e-6)
                tok_per_sec = tokens_per_step / dt
                lr = float(self.scheduler.get_last_lr()[0])

                if self.step % cfg.log_interval == 0 or self.step == 1:
                    mem = get_memory_stats(self.device)
                    self.writer.add_scalar("train/loss", last_train_loss, self.step)
                    self.writer.add_scalar("train/lr", lr, self.step)
                    self.writer.add_scalar("train/grad_norm", grad_norm, self.step)
                    self.writer.add_scalar("train/tokens_per_sec", tok_per_sec, self.step)
                    self.writer.add_scalar("system/gpu_mem_mb", mem["allocated_mb"], self.step)
                    print(
                        f"step {self.step}/{cfg.max_steps} | loss={last_train_loss:.4f} "
                        f"| lr={lr:.6f} | grad_norm={grad_norm:.3f} "
                        f"| tok/s={tok_per_sec:.0f} | mem={mem['allocated_mb']:.1f}MB"
                    )

                if val_loader is not None and self.step % cfg.eval_interval == 0:
                    metrics = self.evaluate(val_loader, cfg.eval_steps)
                    self.writer.add_scalar("val/loss", metrics["val_loss"], self.step)
                    self.writer.add_scalar("val/ppl", metrics["val_ppl"], self.step)
                    print(
                        f"[eval step {self.step}] val_loss={metrics['val_loss']:.4f} "
                        f"| val_ppl={metrics['val_ppl']:.2f}"
                    )
                    if metrics["val_loss"] < self.best_val_loss:
                        self.best_val_loss = metrics["val_loss"]
                        save_checkpoint(
                            ckpt_root / "best",
                            self.model,
                            self.optimizer,
                            self.scheduler,
                            step=self.step,
                            best_val_loss=self.best_val_loss,
                            tokenizer=self.tokenizer,
                        )

                if self.step % cfg.save_interval == 0:
                    save_checkpoint(
                        ckpt_root / "latest",
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        step=self.step,
                        best_val_loss=self.best_val_loss,
                        tokenizer=self.tokenizer,
                    )
        finally:
            # Always persist latest checkpoint on normal completion or Ctrl+C interruption
            save_checkpoint(
                ckpt_root / "latest",
                self.model,
                self.optimizer,
                self.scheduler,
                step=self.step,
                best_val_loss=self.best_val_loss,
                tokenizer=self.tokenizer,
            )
            self.writer.close()

        return {
            "last_train_loss": last_train_loss,
            "best_val_loss": self.best_val_loss,
            "step": float(self.step),
        }
