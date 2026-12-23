"""CLI Step 8 (Optional): Export an AegisLM checkpoint to GGUF (GPT-2 compatible) for llama.cpp.

This script maps AegisLM's Safetensors weights, YAML architecture config, and
SentencePiece BPE tokenizer into a self-contained ``.gguf`` file using the
``gpt2`` architecture in ``llama.cpp``:
- ``embeddings.token_embedding.weight``      -> ``token_embd.weight``
- ``embeddings.positional_embedding.weight`` -> ``position_embd.weight``
- ``blocks.{i}.ln1.norm.{weight,bias}``      -> ``blk.{i}.attn_norm.{weight,bias}``
- ``blocks.{i}.attn.{q,k,v}_proj``           -> ``blk.{i}.attn_qkv.{weight,bias}`` (concatenated)
- ``blocks.{i}.attn.out_proj``               -> ``blk.{i}.attn_output.{weight,bias}``
- ``blocks.{i}.ln2.norm.{weight,bias}``      -> ``blk.{i}.ffn_norm.{weight,bias}``
- ``blocks.{i}.ffn.fc1``                     -> ``blk.{i}.ffn_up.{weight,bias}``
- ``blocks.{i}.ffn.fc2``                     -> ``blk.{i}.ffn_down.{weight,bias}``
- ``ln_f.norm.{weight,bias}``                -> ``output_norm.{weight,bias}``
- ``lm_head.weight``                         -> ``output.weight``
"""

import argparse
from pathlib import Path

import gguf
import numpy as np
import torch

from aegislm.tokenizer import load_tokenizer
from aegislm.training.checkpoint import load_checkpoint


def export_checkpoint_to_gguf(
    checkpoint_dir: str | Path,
    output_path: str | Path,
    tokenizer_path: str | Path | None = None,
    dtype: str = "f16",
) -> Path:
    """Convert an AegisLM Safetensors checkpoint into a GGUF file.

    Args:
        checkpoint_dir: Directory containing ``model.safetensors`` and ``config.yaml``.
        output_path: Destination ``.gguf`` file path.
        tokenizer_path: Optional override path to SentencePiece ``.model``.
        dtype: Output weight precision (``"f16"`` or ``"f32"``; norms/biases stay ``f32``).

    Returns:
        Path to the written GGUF file.
    """
    ckpt = Path(checkpoint_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model, _ = load_checkpoint(ckpt, device="cpu", restore_rng=False)
    cfg = model.config

    tok_path = Path(tokenizer_path) if tokenizer_path is not None else ckpt / "tokenizer.model"
    sp = load_tokenizer(tok_path)

    np_dtype = np.float16 if dtype == "f16" else np.float32
    file_type = gguf.LlamaFileType.MOSTLY_F16 if dtype == "f16" else gguf.LlamaFileType.ALL_F32

    writer = gguf.GGUFWriter(str(out), arch="gpt2")
    writer.add_name(cfg.model_name)
    writer.add_file_type(file_type)
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(cfg.n_layers)
    writer.add_feed_forward_length(cfg.d_ff)
    writer.add_head_count(cfg.n_heads)
    writer.add_layer_norm_eps(cfg.layer_norm_eps)

    # Pack SentencePiece vocabulary pieces, scores, and token types
    tokens: list[str] = []
    scores: list[float] = []
    token_types: list[int] = []
    for i in range(int(sp.GetPieceSize())):
        tokens.append(sp.IdToPiece(i))
        scores.append(float(sp.GetScore(i)))
        if sp.IsUnknown(i):
            token_types.append(int(gguf.TokenType.UNKNOWN))
        elif sp.IsControl(i):
            token_types.append(int(gguf.TokenType.CONTROL))
        elif sp.IsByte(i):
            token_types.append(int(gguf.TokenType.BYTE))
        elif sp.IsUnused(i):
            token_types.append(int(gguf.TokenType.UNUSED))
        else:
            token_types.append(int(gguf.TokenType.NORMAL))

    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(token_types)
    writer.add_bos_token_id(int(sp.bos_id()))
    writer.add_eos_token_id(int(sp.eos_id()))
    writer.add_unk_token_id(int(sp.unk_id()))
    writer.add_pad_token_id(int(sp.pad_id()))

    def _to_np(t: torch.Tensor, cast_dtype: np.dtype) -> np.ndarray:
        return t.detach().cpu().numpy().astype(cast_dtype, copy=False)

    # Embeddings & final norm
    writer.add_tensor("token_embd.weight", _to_np(model.embeddings.token_embedding.weight, np_dtype))
    writer.add_tensor(
        "position_embd.weight", _to_np(model.embeddings.positional_embedding.embedding.weight, np_dtype)
    )
    writer.add_tensor("output_norm.weight", _to_np(model.ln_f.norm.weight, np.float32))
    writer.add_tensor("output_norm.bias", _to_np(model.ln_f.norm.bias, np.float32))
    writer.add_tensor("output.weight", _to_np(model.lm_head.weight, np_dtype))

    # Transformer blocks
    for i, block in enumerate(model.blocks):
        prefix = f"blk.{i}"
        writer.add_tensor(f"{prefix}.attn_norm.weight", _to_np(block.ln1.norm.weight, np.float32))
        writer.add_tensor(f"{prefix}.attn_norm.bias", _to_np(block.ln1.norm.bias, np.float32))

        qkv_w = torch.cat(
            [block.attn.q_proj.weight, block.attn.k_proj.weight, block.attn.v_proj.weight], dim=0
        )
        writer.add_tensor(f"{prefix}.attn_qkv.weight", _to_np(qkv_w, np_dtype))
        if block.attn.q_proj.bias is not None:
            qkv_b = torch.cat(
                [block.attn.q_proj.bias, block.attn.k_proj.bias, block.attn.v_proj.bias], dim=0
            )
            writer.add_tensor(f"{prefix}.attn_qkv.bias", _to_np(qkv_b, np.float32))

        writer.add_tensor(f"{prefix}.attn_output.weight", _to_np(block.attn.out_proj.weight, np_dtype))
        if block.attn.out_proj.bias is not None:
            writer.add_tensor(f"{prefix}.attn_output.bias", _to_np(block.attn.out_proj.bias, np.float32))

        writer.add_tensor(f"{prefix}.ffn_norm.weight", _to_np(block.ln2.norm.weight, np.float32))
        writer.add_tensor(f"{prefix}.ffn_norm.bias", _to_np(block.ln2.norm.bias, np.float32))

        writer.add_tensor(f"{prefix}.ffn_up.weight", _to_np(block.ffn.fc1.weight, np_dtype))
        if block.ffn.fc1.bias is not None:
            writer.add_tensor(f"{prefix}.ffn_up.bias", _to_np(block.ffn.fc1.bias, np.float32))

        writer.add_tensor(f"{prefix}.ffn_down.weight", _to_np(block.ffn.fc2.weight, np_dtype))
        if block.ffn.fc2.bias is not None:
            writer.add_tensor(f"{prefix}.ffn_down.bias", _to_np(block.ffn.fc2.bias, np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out


def main() -> None:
    """Parse CLI arguments and export an AegisLM checkpoint to GGUF."""
    parser = argparse.ArgumentParser(description="Export AegisLM checkpoint to GGUF for llama.cpp.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pretrain/best"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/aegislm-tiny-f16.gguf"))
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    args = parser.parse_args()

    out = export_checkpoint_to_gguf(
        checkpoint_dir=args.checkpoint,
        output_path=args.output,
        tokenizer_path=args.tokenizer,
        dtype=args.dtype,
    )
    print(f"Exported GGUF model to {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
