"""Unit test for GGUF export script."""

from pathlib import Path
import sys

import gguf

from aegislm.model import AegisLMConfig, AegisLMModel
from aegislm.tokenizer import train_tokenizer
from aegislm.training.checkpoint import save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from export_gguf import export_checkpoint_to_gguf  # noqa: E402


def test_export_gguf_roundtrip(tmp_path: Path) -> None:
    corpus = tmp_path / "c.txt"
    corpus.write_text("Once upon a time there was a tiny language model.\n" * 40, encoding="utf-8")
    _, tok_path = train_tokenizer(corpus, tmp_path / "tok" / "bpe", vocab_size=320)

    cfg = AegisLMConfig(
        vocab_size=320, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=128
    )
    model = AegisLMModel(cfg)
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, tokenizer_path=tok_path)

    gguf_path = tmp_path / "aegislm.gguf"
    export_checkpoint_to_gguf(ckpt_dir, gguf_path, dtype="f16")
    assert gguf_path.exists()

    reader = gguf.GGUFReader(str(gguf_path))
    tensor_names = {t.name for t in reader.tensors}
    assert "token_embd.weight" in tensor_names
    assert "position_embd.weight" in tensor_names
    assert "blk.0.attn_qkv.weight" in tensor_names
    assert "blk.1.ffn_down.weight" in tensor_names
    assert "output.weight" in tensor_names
