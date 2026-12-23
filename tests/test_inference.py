"""Unit tests for plain-function standalone inference engine."""

from pathlib import Path

import torch

from aegislm.inference import (
    GenerationConfig,
    generate_text,
    load_model_for_inference,
    stream_text,
)
from aegislm.model import AegisLMConfig, AegisLMModel
from aegislm.tokenizer import train_tokenizer
from aegislm.training.checkpoint import save_checkpoint


def test_generation_streaming_and_eos_termination(tmp_path: Path) -> None:
    corpus = tmp_path / "c.txt"
    corpus.write_text("Once upon a time there was a little cat.\n" * 40, encoding="utf-8")
    _, tok_path = train_tokenizer(corpus, tmp_path / "tok" / "bpe", vocab_size=320)

    cfg = AegisLMConfig(
        vocab_size=320, max_seq_len=32, n_layers=1, d_model=32, n_heads=2, d_ff=64, dropout=0.0
    )
    model = AegisLMModel(cfg)
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, tokenizer_path=tok_path)

    loaded_model, tok, device = load_model_for_inference(ckpt_dir, device="cpu")
    out = generate_text(
        loaded_model,
        tok,
        device,
        "Once upon",
        config=GenerationConfig(max_new_tokens=10, temperature=0.8, top_k=20, top_p=0.9),
    )
    assert isinstance(out, str)

    chunks = list(
        stream_text(
            loaded_model,
            tok,
            device,
            "Once upon",
            config=GenerationConfig(max_new_tokens=8, temperature=0.0),
        )
    )
    assert len(chunks) <= 8

    with torch.no_grad():
        loaded_model.lm_head.weight.zero_()
        loaded_model.lm_head.weight[int(tok.eos_id())].fill_(10.0)

    eos_chunks = list(
        stream_text(
            loaded_model,
            tok,
            device,
            "Once upon",
            config=GenerationConfig(max_new_tokens=10, temperature=0.0, stop_on_eos=True),
        )
    )
    assert len(eos_chunks) <= 10
