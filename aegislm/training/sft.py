"""
Chapter 12: Supervised Instruction Fine-Tuning (SFT)
====================================================

Pretraining teaches next-token prediction on raw text, but does not teach the
model how to follow user instructions or stop when an answer is complete.
**Supervised Fine-Tuning (SFT)** adapts the pretrained checkpoint on
``(user, assistant)`` conversations with two crucial mechanisms:

1. **Assistant-Response Loss Masking**: Prompt/user tokens and ``<pad>`` tokens
   are assigned target ``-100`` (``ignore_index``), so the model is only penalized
   for mistakes in the assistant's reply.
2. **EOS Termination**: Every assistant turn ends with ``eos_id`` (``</s>``),
   and that ``eos_id`` *is* included in the unmasked loss so the model learns
   exactly when to stop generating.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import yaml

from aegislm.tokenizer import AegisTokenizer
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
    tokenizer: AegisTokenizer,
    max_seq_len: int,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Serialize a multi-turn conversation into ``(input_ids, targets, attention_mask)``.

    User/system turns and role headers are masked with ``ignore_index`` (-100) in
    ``targets``; only assistant response tokens and the trailing ``eos_id`` are
    trained on. Sequences shorter than ``max_seq_len`` are right-padded with
    ``pad_id`` and masked out in ``attention_mask``.
    """
    token_ids: list[int] = [tokenizer.bos_id]
    loss_mask: list[bool] = [False]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        header_ids = tokenizer.encode(f"<|{role}|>\n")
        content_ids = tokenizer.encode(content)

        # Role header is never part of the assistant's predicted answer
        token_ids.extend(header_ids)
        loss_mask.extend([False] * len(header_ids))

        token_ids.extend(content_ids)
        if role == "assistant":
            loss_mask.extend([True] * len(content_ids))
            # Train the model to emit EOS right after finishing its response
            token_ids.append(tokenizer.eos_id)
            loss_mask.append(True)
        else:
            loss_mask.extend([False] * len(content_ids))
            newline_ids = tokenizer.encode("\n")
            token_ids.extend(newline_ids)
            loss_mask.extend([False] * len(newline_ids))

    # Truncate to max_seq_len + 1 so shifted input/target pairs have length <= max_seq_len
    token_ids = token_ids[: max_seq_len + 1]
    loss_mask = loss_mask[: max_seq_len + 1]

    if len(token_ids) < 2:
        raise ValueError("Formatted conversation too short")

    inp = token_ids[:-1]
    tgt_raw = token_ids[1:]
    tgt_mask = loss_mask[1:]

    tgt = [t if m else ignore_index for t, m in zip(tgt_raw, tgt_mask)]
    attn = [1] * len(inp)

    # Right-pad to fixed max_seq_len for batching
    pad_len = max_seq_len - len(inp)
    if pad_len > 0:
        inp.extend([tokenizer.pad_id] * pad_len)
        tgt.extend([ignore_index] * pad_len)
        attn.extend([0] * pad_len)

    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(tgt, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
    )


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """In-memory PyTorch dataset of validated, assistant-masked SFT conversations."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: AegisTokenizer,
        max_seq_len: int = 512,
    ) -> None:
        """Load and validate every conversation from a ``.jsonl`` file."""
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
                self.samples.append(
                    format_and_mask_conversation(msgs, tokenizer, max_seq_len=max_seq_len)
                )

    def __len__(self) -> int:
        """Return number of conversations in the SFT dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(input_ids, targets, attention_mask)`` for conversation ``idx``."""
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
        """Load SFT configuration from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as f:
            return cls(**yaml.safe_load(f))

    def to_dict(self) -> dict[str, Any]:
        """Serialize SFT configuration to a dictionary."""
        return asdict(self)


class SFTTrainer:
    """Fine-tunes a pretrained AegisLM checkpoint on conversational instruction data."""

    def __init__(self, cfg: SFTConfig, tokenizer: AegisTokenizer) -> None:
        """Load pretrained weights and initialize a lower-LR optimizer for fine-tuning."""
        self.cfg = cfg
        self.tokenizer = tokenizer
        set_seed(cfg.seed)

        self.hw = detect_hardware(cfg.device)
        self.device = self.hw.device
        self.use_amp = cfg.use_amp and self.hw.amp_supported
        self.amp_dtype = self.hw.amp_dtype if self.use_amp else None

        # Start from the pretrained Safetensors checkpoint (do not overwrite pretrain dir)
        self.model, _ = load_checkpoint(
            cfg.pretrained_checkpoint, device=self.device, restore_rng=False
        )
        self.optimizer = create_optimizer(
            self.model,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2),
        )
        self.scheduler = build_cosine_warmup_scheduler(
            self.optimizer,
            warmup_steps=cfg.warmup_steps,
            max_steps=cfg.max_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.use_amp and self.amp_dtype == torch.float16),
        )
        self.step = 0
        self.writer = SummaryWriter(log_dir=cfg.log_dir)

    def train(self) -> dict[str, float]:
        """Run supervised fine-tuning with assistant-only loss masking and padding masks."""
        cfg = self.cfg
        ds = SFTDataset(cfg.train_jsonl, self.tokenizer, max_seq_len=cfg.seq_len)
        if len(ds) == 0:
            raise ValueError("SFT dataset is empty")

        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
        data_iter = iter(loader)
        ckpt_root = Path(cfg.checkpoint_dir)
        self.model.train()
        last_loss = float("nan")

        try:
            while self.step < cfg.max_steps:
                self.optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0

                for _ in range(cfg.grad_accum_steps):
                    try:
                        input_ids, targets, attention_mask = next(data_iter)
                    except StopIteration:
                        data_iter = iter(loader)
                        input_ids, targets, attention_mask = next(data_iter)

                    input_ids = input_ids.to(self.device)
                    targets = targets.to(self.device)
                    attention_mask = attention_mask.to(self.device)

                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.use_amp,
                    ):
                        _, loss = self.model(
                            input_ids,
                            attention_mask=attention_mask,
                            targets=targets,
                            ignore_index=-100,
                        )
                        assert loss is not None
                        scaled = loss / cfg.grad_accum_steps

                    accum_loss += float(loss.item()) / cfg.grad_accum_steps
                    self.scaler.scale(scaled).backward()

                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.step += 1
                last_loss = accum_loss

                if self.step % cfg.log_interval == 0 or self.step == 1:
                    mem = get_memory_stats(self.device)
                    self.writer.add_scalar("sft/loss", last_loss, self.step)
                    print(
                        f"sft step {self.step}/{cfg.max_steps} | loss={last_loss:.4f} "
                        f"| mem={mem['allocated_mb']:.1f}MB"
                    )

                if self.step % cfg.save_interval == 0:
                    save_checkpoint(
                        ckpt_root / "latest",
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        step=self.step,
                        tokenizer=self.tokenizer,
                    )
        finally:
            save_checkpoint(
                ckpt_root / "latest",
                self.model,
                self.optimizer,
                self.scheduler,
                step=self.step,
                tokenizer=self.tokenizer,
            )
            self.writer.close()

        return {"last_loss": last_loss, "step": float(self.step)}
