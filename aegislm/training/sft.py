"""Simple function-based Supervised Fine-Tuning (SFT) on chat JSONL data."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional

import sentencepiece as spm
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import yaml

from aegislm.tokenizer import encode_text
from aegislm.training.checkpoint import load_checkpoint, save_checkpoint
from aegislm.training.scheduler import build_cosine_warmup_scheduler
from aegislm.training.trainer import create_optimizer
from aegislm.utils.hardware import detect_hardware, get_memory_stats
from aegislm.utils.reproducibility import set_seed


def validate_sft_record(record: dict[str, Any]) -> list[dict[str, str]]:
    """Verify a JSONL conversation has valid roles, non-empty text, and an assistant turn."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("SFT record must contain a non-empty 'messages' list")

    has_assistant = False
    validated: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a dict")
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported role: {role}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Message content for role '{role}' must be a non-empty string")
        if role == "assistant":
            has_assistant = True
        validated.append({"role": role, "content": content})

    if not has_assistant:
        raise ValueError("SFT record must contain at least one 'assistant' message")
    return validated


def format_and_mask_conversation(
    messages: list[dict[str, str]],
    tokenizer: spm.SentencePieceProcessor,
    max_seq_len: int,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn chat messages into (input_ids, targets, attention_mask), masking user turns with -100."""
    bos_id = int(tokenizer.bos_id())
    eos_id = int(tokenizer.eos_id())
    pad_id = int(tokenizer.pad_id())

    token_ids: list[int] = [bos_id]
    loss_mask: list[bool] = [False]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        header_ids = encode_text(tokenizer, f"<|{role}|>\n")
        content_ids = encode_text(tokenizer, content)

        token_ids.extend(header_ids)
        loss_mask.extend([False] * len(header_ids))

        token_ids.extend(content_ids)
        if role == "assistant":
            loss_mask.extend([True] * len(content_ids))
            token_ids.append(eos_id)
            loss_mask.append(True)
        else:
            loss_mask.extend([False] * len(content_ids))
            newline_ids = encode_text(tokenizer, "\n")
            token_ids.extend(newline_ids)
            loss_mask.extend([False] * len(newline_ids))

    token_ids = token_ids[: max_seq_len + 1]
    loss_mask = loss_mask[: max_seq_len + 1]
    if len(token_ids) < 2:
        raise ValueError("Formatted conversation too short")

    inp = token_ids[:-1]
    tgt = [t if m else ignore_index for t, m in zip(token_ids[1:], loss_mask[1:])]
    attn = [1] * len(inp)

    pad_len = max_seq_len - len(inp)
    if pad_len > 0:
        inp.extend([pad_id] * pad_len)
        tgt.extend([ignore_index] * pad_len)
        attn.extend([0] * pad_len)

    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(tgt, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
    )


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset holding validated, assistant-masked SFT conversations."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: spm.SentencePieceProcessor,
        max_seq_len: int = 512,
    ) -> None:
        self.samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"SFT dataset not found: {path}")

        with path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                try:
                    msgs = validate_sft_record(record)
                except ValueError as exc:
                    raise ValueError(f"Invalid SFT record at line {line_num}: {exc}") from exc
                self.samples.append(format_and_mask_conversation(msgs, tokenizer, max_seq_len=max_seq_len))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.samples[idx]


@dataclass
class SFTConfig:
    """Hyperparameters for supervised instruction fine-tuning."""

    pretrained_checkpoint: str = "checkpoints/pretrain/best"
    train_jsonl: str = "data/processed/sft_train.jsonl"
    val_jsonl: Optional[str] = None
    checkpoint_dir: str = "checkpoints/sft"
    log_dir: str = "logs/sft"

    batch_size: int = 2
    grad_accum_steps: int = 8
    seq_len: int = 512
    max_steps: int = 500
    warmup_steps: int = 50
    learning_rate: float = 5e-5
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    use_amp: bool = True
    device: str = "auto"
    seed: int = 42
    log_interval: int = 10
    save_interval: int = 100

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SFTConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls(**yaml.safe_load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_sft(
    cfg: SFTConfig,
    tokenizer: spm.SentencePieceProcessor,
    tokenizer_path: Optional[str | Path] = None,
) -> dict[str, float]:
    """Fine-tune a pretrained checkpoint on conversational SFT JSONL data."""
    set_seed(cfg.seed)
    hw = detect_hardware(cfg.device)
    device = hw.device
    use_amp = cfg.use_amp and hw.amp_supported
    amp_dtype = hw.amp_dtype if use_amp else None

    model, _ = load_checkpoint(cfg.pretrained_checkpoint, device=device, restore_rng=False)
    optimizer = create_optimizer(
        model,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        warmup_steps=cfg.warmup_steps,
        max_steps=cfg.max_steps,
        min_lr_ratio=cfg.min_lr_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    ds = SFTDataset(cfg.train_jsonl, tokenizer, max_seq_len=cfg.seq_len)
    if len(ds) == 0:
        raise ValueError("SFT dataset is empty")

    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    data_iter = iter(loader)
    ckpt_root = Path(cfg.checkpoint_dir)
    writer = SummaryWriter(log_dir=cfg.log_dir)

    step = 0
    model.train()
    last_loss = float("nan")

    try:
        while step < cfg.max_steps:
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(cfg.grad_accum_steps):
                try:
                    input_ids, targets, attention_mask = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    input_ids, targets, attention_mask = next(data_iter)

                input_ids = input_ids.to(device)
                targets = targets.to(device)
                attention_mask = attention_mask.to(device)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(
                        input_ids,
                        attention_mask=attention_mask,
                        targets=targets,
                        ignore_index=-100,
                    )
                    assert loss is not None
                    scaled = loss / cfg.grad_accum_steps

                accum_loss += float(loss.item()) / cfg.grad_accum_steps
                scaler.scale(scaled).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            last_loss = accum_loss

            if step % cfg.log_interval == 0 or step == 1:
                mem = get_memory_stats(device)
                writer.add_scalar("sft/loss", last_loss, step)
                print(f"sft step {step}/{cfg.max_steps} | loss={last_loss:.4f} | mem={mem['allocated_mb']:.1f}MB")

            if step % cfg.save_interval == 0:
                save_checkpoint(
                    ckpt_root / "latest",
                    model,
                    optimizer,
                    scheduler,
                    step=step,
                    tokenizer_path=tokenizer_path,
                )
    finally:
        save_checkpoint(
            ckpt_root / "latest",
            model,
            optimizer,
            scheduler,
            step=step,
            tokenizer_path=tokenizer_path,
        )
        writer.close()

    return {"last_loss": last_loss, "step": float(step)}
