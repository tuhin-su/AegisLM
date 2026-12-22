"""Unit tests for Milestone 4: Complete AegisLM model and parameter verification."""

import torch

from aegislm.model import AegisLMConfig, AegisLMModel


def test_aegislm_tiny_parameter_count() -> None:
    """Verify AegisLM-Tiny has ~10.64M parameters (exact: 10,642,560)."""
    config = AegisLMConfig.from_yaml("configs/aegislm_tiny.yaml")
    model = AegisLMModel(config)

    n_params = model.num_parameters()
    assert n_params == 10_642_560
    assert abs(n_params / 1e6 - 10.64) < 0.01


def test_tied_embeddings() -> None:
    """Verify lm_head shares the exact weight tensor with token_embedding."""
    config = AegisLMConfig.from_yaml("configs/aegislm_tiny.yaml")
    model = AegisLMModel(config)
    assert model.lm_head.weight is model.embeddings.token_embedding.weight


def test_forward_shapes_and_loss() -> None:
    """Verify logits shape, loss computation, and ignore_index masking."""
    config = AegisLMConfig(
        vocab_size=256, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=256, dropout=0.0
    )
    model = AegisLMModel(config)
    input_ids = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    logits, loss = model(input_ids, targets=targets)
    assert logits.shape == (2, 16, 256)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    logits_no_loss, none_loss = model(input_ids)
    assert logits_no_loss.shape == (2, 16, 256)
    assert none_loss is None

    # Test ignore_index
    masked_targets = targets.clone()
    masked_targets[:, 8:] = -100
    _, masked_loss = model(input_ids, targets=masked_targets, ignore_index=-100)
    assert masked_loss is not None
    assert torch.isfinite(masked_loss)


def test_end_to_end_causal_masking() -> None:
    """Verify changing future tokens does not affect past logits."""
    torch.manual_seed(0)
    config = AegisLMConfig(
        vocab_size=256, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=256, dropout=0.0
    )
    model = AegisLMModel(config)
    model.eval()

    seq1 = torch.randint(0, 256, (1, 12))
    seq2 = seq1.clone()
    seq2[:, 6:] = (seq2[:, 6:] + 1) % 256

    logits1, _ = model(seq1)
    logits2, _ = model(seq2)

    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-6)
    assert not torch.allclose(logits1[:, 6:, :], logits2[:, 6:, :], atol=1e-6)


def test_gradient_propagation() -> None:
    """Verify all parameters receive finite, non-zero gradients."""
    torch.manual_seed(123)
    config = AegisLMConfig(
        vocab_size=256, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=256, dropout=0.0
    )
    model = AegisLMModel(config)
    input_ids = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    _, loss = model(input_ids, targets=targets)
    assert loss is not None
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_cuda_forward_backward() -> None:
    """Verify model forward and backward pass on CUDA if available."""
    if not torch.cuda.is_available():
        return
    config = AegisLMConfig(
        vocab_size=256, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=256, dropout=0.1
    )
    model = AegisLMModel(config).cuda()
    input_ids = torch.randint(0, 256, (2, 16), device="cuda")
    targets = torch.randint(0, 256, (2, 16), device="cuda")

    logits, loss = model(input_ids, targets=targets)
    assert logits.device.type == "cuda"
    assert loss is not None
    loss.backward()
