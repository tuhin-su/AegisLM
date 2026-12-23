"""Simple function-based autoregressive text generator (temperature, Top-K, Top-P)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import sentencepiece as spm
import torch
import torch.nn.functional as F

from aegislm.model import AegisLMModel
from aegislm.tokenizer import decode_ids, encode_text, load_tokenizer
from aegislm.training.checkpoint import load_checkpoint
from aegislm.utils.hardware import detect_hardware


@dataclass
class GenerationConfig:
    """Sampling and stopping settings for text generation."""

    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_on_eos: bool = True


def _apply_repetition_penalty(
    logits: torch.Tensor, generated_ids: list[int], penalty: float
) -> torch.Tensor:
    """Discourage repeating tokens that already appeared."""
    if penalty == 1.0 or not generated_ids:
        return logits
    for token_id in set(generated_ids):
        score = logits[token_id]
        logits[token_id] = score * penalty if score < 0 else score / penalty
    return logits


def _top_k_top_p_filter(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Keep only the top-K and top-P (nucleus) likely next tokens."""
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[1:] = sorted_mask[:-1].clone()
        sorted_mask[0] = False
        logits[sorted_indices[sorted_mask]] = float("-inf")

    return logits


def load_model_for_inference(
    checkpoint_dir: str | Path,
    tokenizer_path: Optional[str | Path] = None,
    device: str = "auto",
) -> tuple[AegisLMModel, spm.SentencePieceProcessor, torch.device]:
    """Load model weights and SentencePiece tokenizer from a checkpoint folder."""
    ckpt = Path(checkpoint_dir)
    hw = detect_hardware(device)
    model, _ = load_checkpoint(ckpt, device=hw.device, restore_rng=False)
    model.eval()
    tok_path = Path(tokenizer_path) if tokenizer_path is not None else ckpt / "tokenizer.model"
    tokenizer = load_tokenizer(tok_path)
    return model, tokenizer, hw.device


@torch.no_grad()
def stream_text(
    model: AegisLMModel,
    tokenizer: spm.SentencePieceProcessor,
    device: torch.device,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    add_bos: bool = True,
) -> Iterator[str]:
    """Yield newly generated text chunks one token at a time."""
    cfg = config or GenerationConfig()
    bos_id = int(tokenizer.bos_id())
    eos_id = int(tokenizer.eos_id())

    prompt_ids = encode_text(tokenizer, prompt, add_bos=add_bos, add_eos=False)
    if not prompt_ids:
        prompt_ids = [bos_id]

    tokens = list(prompt_ids)
    max_ctx = model.config.max_seq_len
    prev_text = ""

    for _ in range(cfg.max_new_tokens):
        context = tokens[-max_ctx:]
        input_tensor = torch.tensor([context], dtype=torch.long, device=device)
        logits, _ = model(input_tensor)
        next_logits = logits[0, -1, :].float().clone()
        next_logits = _apply_repetition_penalty(next_logits, tokens, cfg.repetition_penalty)

        if cfg.temperature <= 0.0:
            next_id = int(torch.argmax(next_logits).item())
        else:
            next_logits = next_logits / cfg.temperature
            next_logits = _top_k_top_p_filter(next_logits, cfg.top_k, cfg.top_p)
            probs = F.softmax(next_logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        if cfg.stop_on_eos and next_id == eos_id:
            break

        tokens.append(next_id)
        decoded = decode_ids(tokenizer, tokens[len(prompt_ids) :], skip_special_tokens=True)
        delta = decoded[len(prev_text) :]
        if delta:
            prev_text = decoded
            yield delta


def generate_text(
    model: AegisLMModel,
    tokenizer: spm.SentencePieceProcessor,
    device: torch.device,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    add_bos: bool = True,
) -> str:
    """Generate and return the full continuation for a prompt."""
    return "".join(stream_text(model, tokenizer, device, prompt, config=config, add_bos=add_bos))
