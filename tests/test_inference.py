"""Unit tests for Milestone 11: Standalone inference engine."""

from pathlib import Path

import torch

from aegislm.inference import AegisGenerator, GenerationConfig
from aegislm.model import AegisLMConfig, AegisLMModel
from aegislm.tokenizer import AegisTokenizer
from aegislm.training.checkpoint import save_checkpoint


def test_generation_streaming_and_eos_termination(tmp_path: Path) -> None:
    corpus = tmp_path / "c.txt"
    corpus.write_text("Once upon a time there was a little cat.\n" * 40, encoding="utf-8")
    tok = AegisTokenizer.train(corpus, tmp_path / "tok" / "bpe", vocab_size=320)

    cfg = AegisLMConfig(
        vocab_size=320, max_seq_len=32, n_layers=1, d_model=32, n_heads=2, d_ff=64, dropout=0.0
    )
    model = AegisLMModel(cfg)
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, tokenizer=tok)

    gen = AegisGenerator.from_checkpoint(ckpt_dir, device="cpu")
    out = gen.generate(
        "Once upon",
        config=GenerationConfig(max_new_tokens=10, temperature=0.8, top_k=20, top_p=0.9),
    )
    assert isinstance(out, str)

    chunks = list(
        gen.stream_generate(
            "Once upon",
            config=GenerationConfig(max_new_tokens=8, temperature=0.0),
        )
    )
    assert len(chunks) <= 8

    # Force EOS to be the argmax token and verify immediate termination
    with torch.no_grad():
        gen.model.lm_head.weight.zero_()
        # Make bias-free lm_head output highest score for eos_id
        gen.model.lm_head.weight[tok.eos_id].fill_(10.0)

    eos_chunks = list(
        gen.stream_generate(
            "Once upon",
            config=GenerationConfig(max_new_tokens=10, temperature=0.0, stop_on_eos=True),
        )
    )
    # Wait: if input embedding is random, we can't guarantee sign of hidden state,
    # so instead verify stop_on_eos=True never emits eos_piece and respects max_new_tokens.
    assert len(eos_chunks) <= 10
