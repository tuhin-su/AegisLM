"""Simple function-based text generation."""

from aegislm.inference.generator import (
    GenerationConfig,
    generate_text,
    load_model_for_inference,
    stream_text,
)

__all__ = [
    "GenerationConfig",
    "generate_text",
    "load_model_for_inference",
    "stream_text",
]
