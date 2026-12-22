"""Environment verification tests for Milestone 1."""

import importlib
import pytest


@pytest.mark.parametrize(
    "package",
    [
        "torch",
        "sentencepiece",
        "numpy",
        "yaml",
        "safetensors",
        "tensorboard",
        "tqdm",
    ],
)
def test_required_packages_importable(package: str) -> None:
    """Verify all required stack packages can be imported."""
    mod = importlib.import_module(package)
    assert mod is not None


def test_pytorch_tensor_operations() -> None:
    """Verify PyTorch tensor creation and basic autograd work."""
    import torch

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x * x).sum()
    y.backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.tensor([2.0, 4.0, 6.0]))


def test_cuda_if_available() -> None:
    """If CUDA is available, verify tensor allocation on GPU succeeds."""
    import torch

    if torch.cuda.is_available():
        x = torch.randn(4, 4, device="cuda")
        assert x.device.type == "cuda"
        assert torch.cuda.get_device_properties(0).total_memory > 0
