"""Unit tests for Milestone 10: Instruction fine-tuning (SFT)."""

import json
from pathlib import Path

import pytest

from aegislm.model import AegisLMConfig, AegisLMModel
from aegislm.tokenizer import AegisTokenizer
from aegislm.training.checkpoint import save_checkpoint
from aegislm.training.sft import (
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    format_and_mask_conversation,
    validate_sft_record,
)


def test_sft_validation_and_masking(tmp_path: Path) -> None:
    corpus = tmp_path / "c.txt"
    corpus.write_text(
        "Hello user how can I help you today with your story?\n" * 40,
        encoding="utf-8",
    )
    tok = AegisTokenizer.train(corpus, tmp_path / "tok" / "bpe", vocab_size=320)

    with pytest.raises(ValueError, match="assistant"):
        validate_sft_record({"messages": [{"role": "user", "content": "Hi"}]})

    msgs = validate_sft_record(
        {
            "messages": [
                {"role": "user", "content": "Tell me a story."},
                {"role": "assistant", "content": "Once upon a time."},
            ]
        }
    )
    inp, tgt, attn = format_and_mask_conversation(msgs, tok, max_seq_len=64)
    assert inp.shape == (64,)
    assert tgt.shape == (64,)
    assert attn.shape == (64,)

    # Prompt tokens must be masked (-100), assistant tokens + EOS must be unmasked
    assert (tgt == -100).any()
    unmasked = tgt[tgt != -100].tolist()
    assert tok.eos_id in unmasked
    assert "Once upon a time." in tok.decode(unmasked, skip_special_tokens=True)


def test_sft_trainer_smoke(tmp_path: Path) -> None:
    corpus = tmp_path / "c.txt"
    corpus.write_text("Once upon a time a little bird sang a happy song.\n" * 40, encoding="utf-8")
    tok = AegisTokenizer.train(corpus, tmp_path / "tok" / "bpe", vocab_size=320)

    pretrain_ckpt = tmp_path / "pretrain_ckpt"
    model = AegisLMModel(
        AegisLMConfig(vocab_size=320, max_seq_len=64, n_layers=2, d_model=64, n_heads=4, d_ff=128)
    )
    save_checkpoint(pretrain_ckpt, model, step=10, tokenizer=tok)

    sft_jsonl = tmp_path / "sft.jsonl"
    records = [
        {
            "messages": [
                {"role": "user", "content": "Write a short line."},
                {"role": "assistant", "content": "A little bird sang a happy song."},
            ]
        }
        for _ in range(4)
    ]
    sft_jsonl.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    ds = SFTDataset(sft_jsonl, tok, max_seq_len=64)
    assert len(ds) == 4

    cfg = SFTConfig(
        pretrained_checkpoint=str(pretrain_ckpt),
        train_jsonl=str(sft_jsonl),
        checkpoint_dir=str(tmp_path / "sft_ckpt"),
        log_dir=str(tmp_path / "sft_logs"),
        batch_size=2,
        grad_accum_steps=1,
        seq_len=64,
        max_steps=3,
        warmup_steps=1,
        use_amp=False,
        device="cpu",
        log_interval=1,
        save_interval=2,
    )
    trainer = SFTTrainer(cfg, tok)
    summary = trainer.train()
    assert summary["step"] == 3.0
    assert (tmp_path / "sft_ckpt" / "latest" / "model.safetensors").exists()
