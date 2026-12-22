"""
Chapter 10b: Hardware Detection & Memory Monitoring
===================================================

Personal GPUs (like a 6 GB RTX 3050 Laptop GPU) have tight VRAM budgets.
This module inspects available compute hardware, picks the best mixed-precision
format (``bfloat16`` on Ampere+ GPUs, ``float16`` on older CUDA GPUs, or full
``float32`` on CPU), recommends safe micro-batch sizes, and reports live VRAM usage.
"""

from dataclasses import dataclass
import torch


@dataclass
class HardwareInfo:
    """Summary of the selected compute device and its mixed-precision capabilities."""

    device: torch.device
    device_name: str
    vram_total_mb: float
    amp_supported: bool
    amp_dtype: torch.dtype | None


def detect_hardware(requested_device: str = "auto") -> HardwareInfo:
    """Select GPU or CPU, query VRAM capacity, and determine AMP support."""
    use_cuda = (
        torch.cuda.is_available()
        if requested_device == "auto"
        else requested_device.startswith("cuda") and torch.cuda.is_available()
    )

    if use_cuda:
        device = torch.device(requested_device if requested_device != "auto" else "cuda")
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        vram_mb = props.total_memory / (1024.0 * 1024.0)
        # Prefer bfloat16 when hardware supports it (same exponent range as fp32, no loss scaling needed)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
        return HardwareInfo(
            device=device,
            device_name=props.name,
            vram_total_mb=vram_mb,
            amp_supported=True,
            amp_dtype=amp_dtype,
        )

    return HardwareInfo(
        device=torch.device("cpu"),
        device_name="CPU",
        vram_total_mb=0.0,
        amp_supported=False,
        amp_dtype=None,
    )


def recommend_batch_size(vram_total_mb: float, seq_len: int = 512) -> int:
    """Choose a conservative micro-batch size based on available GPU VRAM."""
    if vram_total_mb <= 0.0:
        return 2
    if vram_total_mb <= 6500:
        return 2 if seq_len >= 512 else 4
    if vram_total_mb <= 12500:
        return 4 if seq_len >= 512 else 8
    return 8


def get_memory_stats(device: torch.device) -> dict[str, float]:
    """Query allocated, reserved, and peak CUDA memory in megabytes (0 on CPU)."""
    if device.type != "cuda":
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}
    scale = 1.0 / (1024.0 * 1024.0)
    return {
        "allocated_mb": torch.cuda.memory_allocated(device) * scale,
        "reserved_mb": torch.cuda.memory_reserved(device) * scale,
        "peak_mb": torch.cuda.max_memory_allocated(device) * scale,
    }
