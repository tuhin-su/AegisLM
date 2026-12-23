"""Simple function-based pretraining loop (AdamW, AMP, grad accumulation, TensorBoard)."""

import math
from pathlib import Path
import time
from typing import Optional

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from aegislm.data import ShardedTokenDataset
from aegislm.model import AegisLMConfig, AegisLMModel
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
    """Create AdamW optimizer (applies weight decay only to 2D+ weight matrices)."""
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

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=betas,
    )


@torch.no_grad()
def evaluate_model(
    model: AegisLMModel,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
) -> dict[str, float]:
    """Measure average validation loss and perplexity."""
    model.eval()
    losses: list[float] = []
    for idx, (input_ids, targets) in enumerate(val_loader):
        if idx >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(input_ids, targets=targets)
        if loss is not None:
            losses.append(float(loss.item()))
    model.train()
    if not losses:
        return {"val_loss": float("nan"), "val_ppl": float("nan")}
    mean_loss = sum(losses) / len(losses)
    return {"val_loss": mean_loss, "val_ppl": math.exp(min(mean_loss, 20.0))}


def run_pretraining(
    model_config: AegisLMConfig,
    train_config: TrainingConfig,
    tokenizer_path: Optional[str | Path] = None,
    resume_dir: Optional[str | Path] = None,
) -> dict[str, float]:
    """Run causal next-token pretraining from scratch (or resume from a checkpoint)."""
    set_seed(train_config.seed)
    hw = detect_hardware(train_config.device)
    device = hw.device
    use_amp = train_config.use_amp and hw.amp_supported
    amp_dtype = hw.amp_dtype if use_amp else None

    model = AegisLMModel(model_config).to(device)
    optimizer = create_optimizer(
        model,
        learning_rate=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=(train_config.beta1, train_config.beta2),
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        warmup_steps=train_config.warmup_steps,
        max_steps=train_config.max_steps,
        min_lr_ratio=train_config.min_lr_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = 0
    best_val_loss = float("inf")
    if resume_dir is not None:
        loaded_model, state = load_checkpoint(
            resume_dir, device=device, optimizer=optimizer, scheduler=scheduler, restore_rng=True
        )
        model.load_state_dict(loaded_model.state_dict())
        if model.config.tie_embeddings:
            model.lm_head.weight = model.embeddings.token_embedding.weight
        step = int(state.get("step", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        print(f"Resumed training from {resume_dir} at step {step}")

    tok_path = tokenizer_path if tokenizer_path is not None else train_config.tokenizer_path
    train_ds = ShardedTokenDataset(train_config.data_dir, split="train", seq_len=train_config.seq_len)
    val_ds = ShardedTokenDataset(train_config.data_dir, split="val", seq_len=train_config.seq_len)
    if len(train_ds) == 0:
        raise ValueError(f"Training dataset is empty in {train_config.data_dir}")

    train_loader = DataLoader(
        train_ds,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=train_config.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        if len(val_ds) > 0
        else None
    )

    writer = SummaryWriter(log_dir=train_config.log_dir)
    ckpt_root = Path(train_config.checkpoint_dir)
    model.train()
    data_iter = iter(train_loader)
    last_train_loss = float("nan")
    tokens_per_step = train_config.batch_size * train_config.seq_len * train_config.grad_accum_steps

    try:
        while step < train_config.max_steps:
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(train_config.grad_accum_steps):
                try:
                    input_ids, targets = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    input_ids, targets = next(data_iter)

                input_ids = input_ids.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(input_ids, targets=targets)
                    assert loss is not None
                    scaled_loss = loss / train_config.grad_accum_steps

                accum_loss += float(loss.item()) / train_config.grad_accum_steps
                scaler.scale(scaled_loss).backward()

            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip).item())
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            last_train_loss = accum_loss

            dt = max(time.perf_counter() - t0, 1e-6)
            tok_per_sec = tokens_per_step / dt
            lr = float(scheduler.get_last_lr()[0])

            if step % train_config.log_interval == 0 or step == 1:
                mem = get_memory_stats(device)
                writer.add_scalar("train/loss", last_train_loss, step)
                writer.add_scalar("train/lr", lr, step)
                writer.add_scalar("train/grad_norm", grad_norm, step)
                writer.add_scalar("train/tokens_per_sec", tok_per_sec, step)
                writer.add_scalar("system/gpu_mem_mb", mem["allocated_mb"], step)
                print(
                    f"step {step}/{train_config.max_steps} | loss={last_train_loss:.4f} "
                    f"| lr={lr:.6f} | grad_norm={grad_norm:.3f} "
                    f"| tok/s={tok_per_sec:.0f} | mem={mem['allocated_mb']:.1f}MB"
                )

            if val_loader is not None and step % train_config.eval_interval == 0:
                metrics = evaluate_model(
                    model, val_loader, device, train_config.eval_steps, use_amp=use_amp, amp_dtype=amp_dtype
                )
                writer.add_scalar("val/loss", metrics["val_loss"], step)
                writer.add_scalar("val/ppl", metrics["val_ppl"], step)
                print(
                    f"[eval step {step}] val_loss={metrics['val_loss']:.4f} "
                    f"| val_ppl={metrics['val_ppl']:.2f}"
                )
                if metrics["val_loss"] < best_val_loss:
                    best_val_loss = metrics["val_loss"]
                    save_checkpoint(
                        ckpt_root / "best",
                        model,
                        optimizer,
                        scheduler,
                        step=step,
                        best_val_loss=best_val_loss,
                        tokenizer_path=tok_path,
                    )

            if step % train_config.save_interval == 0:
                save_checkpoint(
                    ckpt_root / "latest",
                    model,
                    optimizer,
                    scheduler,
                    step=step,
                    best_val_loss=best_val_loss,
                    tokenizer_path=tok_path,
                )
    finally:
        save_checkpoint(
            ckpt_root / "latest",
            model,
            optimizer,
            scheduler,
            step=step,
            best_val_loss=best_val_loss,
            tokenizer_path=tok_path,
        )
        writer.close()

    return {"last_train_loss": last_train_loss, "best_val_loss": best_val_loss, "step": float(step)}
