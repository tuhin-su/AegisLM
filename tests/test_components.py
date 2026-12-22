"""Unit tests for Milestone 2: Core Transformer components."""

import pytest
import torch

from aegislm.model.attention import CausalSelfAttention
from aegislm.model.block import TransformerBlock
from aegislm.model.config import AegisLMConfig
from aegislm.model.embeddings import AegisEmbeddings
from aegislm.model.ffn import FeedForward
from aegislm.model.norm import LayerNorm


def test_config_validation() -> None:
    cfg = AegisLMConfig()
    assert cfg.d_head == 64

    with pytest.raises(ValueError, match="divisible"):
        AegisLMConfig(d_model=384, n_heads=5)

    with pytest.raises(ValueError, match="vocab_size"):
        AegisLMConfig(vocab_size=0)

    with pytest.raises(ValueError, match="dropout"):
        AegisLMConfig(dropout=1.0)


def test_config_yaml_roundtrip(tmp_path) -> None:
    cfg = AegisLMConfig.from_yaml("configs/aegislm_tiny.yaml")
    assert cfg.model_name == "AegisLM-Tiny"
    assert cfg.n_layers == 5
    assert cfg.d_model == 384
    assert cfg.n_heads == 6
    assert cfg.d_ff == 1536
    assert cfg.vocab_size == 4096
    assert cfg.max_seq_len == 512

    out_path = tmp_path / "cfg.yaml"
    cfg.to_yaml(out_path)
    reloaded = AegisLMConfig.from_yaml(out_path)
    assert reloaded == cfg


def test_embeddings_shape_and_bounds() -> None:
    emb = AegisEmbeddings(vocab_size=4096, max_seq_len=32, d_model=64, dropout=0.0)
    ids = torch.randint(0, 4096, (2, 16))
    out = emb(ids)
    assert out.shape == (2, 16, 64)

    too_long = torch.randint(0, 4096, (1, 33))
    with pytest.raises(ValueError, match="max_seq_len"):
        emb(too_long)


def test_causal_attention_shapes_and_masking() -> None:
    torch.manual_seed(42)
    attn = CausalSelfAttention(d_model=64, n_heads=4, max_seq_len=32, dropout=0.0)
    attn.eval()

    x = torch.randn(2, 10, 64)
    out = attn(x)
    assert out.shape == (2, 10, 64)

    # Future-token masking: modifying token t > k must NOT change output at position k
    x_perturbed = x.clone()
    x_perturbed[:, 5:, :] = torch.randn(2, 5, 64)
    out_perturbed = attn(x_perturbed)
    assert torch.allclose(out[:, :5, :], out_perturbed[:, :5, :], atol=1e-6)


def test_ffn_and_norm_and_block() -> None:
    cfg = AegisLMConfig(vocab_size=128, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=256, dropout=0.0)
    ffn = FeedForward(cfg.d_model, cfg.d_ff, dropout=0.0)
    ln = LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
    block = TransformerBlock(cfg)

    x = torch.randn(2, 12, cfg.d_model)
    assert ffn(x).shape == (2, 12, cfg.d_model)
    normed = ln(x)
    assert normed.shape == (2, 12, cfg.d_model)
    assert torch.allclose(normed.mean(dim=-1), torch.zeros(2, 12), atol=1e-5)

    block_out = block(x)
    assert block_out.shape == (2, 12, cfg.d_model)
