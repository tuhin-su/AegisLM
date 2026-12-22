"""
Chapter 13: Standalone Autoregressive Inference Engine
======================================================

During inference, the model generates text one token at a time in a loop:

1. Encode the prompt into token IDs.
2. Feed the context (up to ``max_seq_len``) into ``AegisLMModel`` to obtain
   next-token logits at the final position ``logits[0, -1, :]``.
3. Apply **Repetition Penalty** to discourage loops.
4. Either pick the greedy argmax (``temperature == 0``) or sample after
   **Temperature Scaling**, **Top-K**, and **Top-P (Nucleus)** filtering.
5. Stop if ``eos_id`` is sampled; otherwise append the token, decode the new
   text delta for streaming, and repeat.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import torch
import torch.nn.functional as F

from aegislm.model import AegisLMModel
from aegislm.tokenizer import AegisTokenizer
from aegislm.training.checkpoint import load_checkpoint
from aegislm.utils.hardware import detect_hardware


@dataclass
class GenerationConfig:
    """Sampling and stopping hyperparameters for text generation."""

    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_on_eos: bool = True


def _apply_repetition_penalty(
    logits: torch.Tensor, generated_ids: list[int], penalty: float
) -> torch.Tensor:
    """Penalize tokens that already appeared in the context to reduce repetition.

    Divides positive logits by ``penalty`` and multiplies negative logits by
    ``penalty`` so both positive and negative scores become less likely.
    """
    if penalty == 1.0 or not generated_ids:
        return logits
    unique_ids = set(generated_ids)
    for token_id in unique_ids:
        score = logits[token_id]
        logits[token_id] = score * penalty if score < 0 else score / penalty
    return logits


def _top_k_top_p_filter(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Filter low-probability tail tokens via Top-K and Top-P (nucleus) sampling."""
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs > top_p
        # Shift right by 1 so the first token pushing cumulative prob > top_p is kept
        sorted_mask[1:] = sorted_mask[:-1].clone()
        sorted_mask[0] = False
        indices_to_remove = sorted_indices[sorted_mask]
        logits[indices_to_remove] = float("-inf")

    return logits


class AegisGenerator:
    """Standalone autoregressive text generator requiring no external model server."""

    def __init__(
        self,
        model: AegisLMModel,
        tokenizer: AegisTokenizer,
        device: torch.device | str = "auto",
    ) -> None:
        """Bind a loaded model and tokenizer to the target compute device in eval mode."""
        if isinstance(device, str):
            self.device = detect_hardware(device).device
        else:
            self.device = device
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        tokenizer_path: Optional[str | Path] = None,
        device: str = "auto",
    ) -> "AegisGenerator":
        """Load both Safetensors weights and SentencePiece tokenizer from a checkpoint."""
        ckpt = Path(checkpoint_dir)
        hw = detect_hardware(device)
        model, _ = load_checkpoint(ckpt, device=hw.device, restore_rng=False)
        tok_path = Path(tokenizer_path) if tokenizer_path is not None else ckpt / "tokenizer.model"
        tokenizer = AegisTokenizer.load(tok_path)
        return cls(model=model, tokenizer=tokenizer, device=hw.device)

    @torch.no_grad()
    def stream_generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        add_bos: bool = True,
    ) -> Iterator[str]:
        """Yield newly decoded text chunks token-by-token as generation proceeds."""
        cfg = config or GenerationConfig()
        prompt_ids = self.tokenizer.encode(prompt, add_bos=add_bos, add_eos=False)
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_id]

        tokens = list(prompt_ids)
        max_ctx = self.model.config.max_seq_len
        prev_text = ""

        for _ in range(cfg.max_new_tokens):
            # Sliding window: keep at most the last max_seq_len tokens
            context = tokens[-max_ctx:]
            input_tensor = torch.tensor([context], dtype=torch.long, device=self.device)
            logits, _ = self.model(input_tensor)
            next_logits = logits[0, -1, :].float().clone()

            next_logits = _apply_repetition_penalty(next_logits, tokens, cfg.repetition_penalty)

            if cfg.temperature <= 0.0:
                # Greedy decoding: always pick the single most likely token
                next_id = int(torch.argmax(next_logits).item())
            else:
                next_logits = next_logits / cfg.temperature
                next_logits = _top_k_top_p_filter(next_logits, cfg.top_k, cfg.top_p)
                probs = F.softmax(next_logits, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            if cfg.stop_on_eos and next_id == self.tokenizer.eos_id:
                break

            tokens.append(next_id)
            # Decode the full generated suffix so multi-byte/SentencePiece spacing stays clean
            generated_only = tokens[len(prompt_ids) :]
            decoded = self.tokenizer.decode(generated_only, skip_special_tokens=True)
            delta = decoded[len(prev_text) :]
            if delta:
                prev_text = decoded
                yield delta

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        add_bos: bool = True,
    ) -> str:
        """Generate and return the complete text continuation for ``prompt``."""
        return "".join(self.stream_generate(prompt, config=config, add_bos=add_bos))
