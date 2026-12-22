"""Unit tests for Milestone 7: Pretraining engine, scheduler, and checkpoints."""

from pathlib import Path

import torch

from aegislm.data import DatasetPipeline, ProvenanceRecord
from aegislm.model import AegisLMConfig, AegisLMModel
from aegislm.tokenizer import AegisTokenizer
from aegislm.training import (
    Pretrainer,
    TrainingConfig,
    build_cosine_warmup_scheduler,
    create_optimizer,
    load_checkpoint,
    save_checkpoint,
)
from aegislm.utils.hardware import detect_hardware, recommend_batch_size


def test_cosine_warmup_scheduler() -> None:
    model = AegisLMModel(
        AegisLMConfig(vocab_size=64, max_seq_len=16, n_layers=1, d_model=32, n_heads=2, d_ff=64)
    )
    opt = create_optimizer(model, learning_rate=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
    sched = build_cosine_warmup_scheduler(opt, warmup_steps=4, max_steps=10, min_lr_ratio=0.1)

    lrs = []
    for _ in range(10):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()

    assert lrs[0] < lrs[3]  # Warmup increases LR
    assert abs(lrs[3] - 1e-3) < 1e-7
    assert lrs[-1] < lrs[3]  # Cosine decay decreases LR
    assert lrs[-1] >= 1e-4 - 1e-7


def test_checkpoint_save_load_exact_reproducibility(tmp_path: Path) -> None:
    cfg = AegisLMConfig(
        vocab_size=128, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.0
    )
    model = AegisLMModel(cfg)
    opt = create_optimizer(model, 3e-4, 0.1, (0.9, 0.95))
    sched = build_cosine_warmup_scheduler(opt, warmup_steps=2, max_steps=10)

    x = torch.randint(0, 128, (2, 16))
    model.eval()
    with torch.no_grad():
        orig_logits, _ = model(x)

    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, opt, sched, step=5, best_val_loss=1.23)

    assert (ckpt_dir / "model.safetensors").exists()
    assert (ckpt_dir / "config.yaml").exists()
    assert (ckpt_dir / "trainer_state.pt").exists()

    reloaded_model, state = load_checkpoint(ckpt_dir, device="cpu")
    reloaded_model.eval()
    with torch.no_grad():
        reloaded_logits, _ = reloaded_model(x)

    assert state["step"] == 5
    assert state["best_val_loss"] == 1.23
    assert torch.allclose(orig_logits, reloaded_logits, atol=1e-6)
    assert reloaded_model.lm_head.weight is reloaded_model.embeddings.token_embedding.weight


def test_pretrainer_smoke_and_resume(tmp_path: Path) -> None:
    raw = tmp_path / "corpus.txt"
    docs = [
        f"Sample document {i}: AegisLM learns next token prediction on causal sequences of tokens."
        for i in range(40)
    ]
    raw.write_text("\n\n".join(docs), encoding="utf-8")

    tok = AegisTokenizer.train(raw, tmp_path / "tok" / "bpe", vocab_size=320)
    data_dir = tmp_path / "tokenized"
    pipeline = DatasetPipeline(tok, data_dir, shard_size_tokens=500, val_ratio=0.1, test_ratio=0.1, min_chars=20)
    pipeline.process([raw], ProvenanceRecord("smoke", "local", "MIT", "smoke"))

    model_cfg = AegisLMConfig(
        vocab_size=320, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.0
    )
    train_cfg = TrainingConfig(
        data_dir=str(data_dir),
        tokenizer_path=str(tok.model_path),
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        batch_size=2,
        grad_accum_steps=2,
        seq_len=16,
        max_steps=4,
        warmup_steps=2,
        learning_rate=1e-3,
        use_amp=False,
        device="cpu",
        num_workers=0,
        log_interval=2,
        eval_interval=2,
        eval_steps=2,
        save_interval=2,
    )

    trainer = Pretrainer(model_cfg, train_cfg, tokenizer=tok)
    res1 = trainer.train()
    assert res1["step"] == 4.0
    assert (tmp_path / "ckpts" / "latest" / "model.safetensors").exists()

    # Resume for 2 more steps
    train_cfg.max_steps = 6
    trainer2 = Pretrainer(model_cfg, train_cfg, tokenizer=tok)
    trainer2.resume(tmp_path / "ckpts" / "latest")
    assert trainer2.step == 4
    res2 = trainer2.train()
    assert res2["step"] == 6.0


def test_hardware_detection() -> None:
    hw = detect_hardware("auto")
    assert hw.device.type in ("cuda", "cpu")
    bs = recommend_batch_size(6144.0, seq_len=512)
    assert bs == 2
