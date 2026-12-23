"""Simple function-based streaming pipeline to clean, split, and tokenize raw text."""

import hashlib
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import sentencepiece as spm
from tqdm import tqdm

from aegislm.data.cleaning import (
    clean_text,
    is_duplicate_text,
    is_english_text,
    is_high_quality,
)
from aegislm.tokenizer.bpe import encode_text


def iter_documents(paths: Sequence[str | Path]) -> Iterator[str]:
    """Read documents one by one from .txt (split by blank lines) or .jsonl files."""
    for path_like in paths:
        path = Path(path_like)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text", "")
                    if isinstance(text, str) and text.strip():
                        yield text
        else:
            buffer: list[str] = []
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.strip() == "":
                        if buffer:
                            yield "\n".join(buffer)
                            buffer.clear()
                    else:
                        buffer.append(line.rstrip("\n"))
            if buffer:
                yield "\n".join(buffer)


def assign_split(text: str, val_ratio: float = 0.02, test_ratio: float = 0.02, seed: int = 42) -> str:
    """Assign text deterministically to train, val, or test using its hash."""
    h = hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(h, "big") / float(1 << 64)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def _flush_shard(
    out_dir: Path,
    split: str,
    shard_idx: int,
    tokens: list[int],
) -> dict[str, int | str]:
    """Write one uint16 token shard (.bin) to disk."""
    filename = f"{split}_{shard_idx:04d}.bin"
    arr = np.asarray(tokens, dtype=np.uint16)
    arr.tofile(out_dir / filename)
    return {"file": filename, "num_tokens": len(tokens)}


def prepare_pretrain_data(
    input_files: Sequence[str | Path],
    tokenizer: spm.SentencePieceProcessor,
    output_dir: str | Path,
    dataset_name: str = "custom_corpus",
    source_url: str = "local",
    license_name: str = "CC0 / Public Domain",
    description: str = "Pretraining text corpus",
    shard_size_tokens: int = 5_000_000,
    val_ratio: float = 0.02,
    test_ratio: float = 0.02,
    seed: int = 42,
    min_chars: int = 50,
    filter_language: bool = True,
) -> dict[str, object]:
    """Stream, clean, deduplicate, split, and tokenize raw text into uint16 shards."""
    if int(tokenizer.GetPieceSize()) > 65535:
        raise ValueError("uint16 shards require vocab_size <= 65535")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in input_files]
    total_bytes = sum(p.stat().st_size for p in paths if p.exists())

    seen_hashes: set[str] = set()
    buffers: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    shards: dict[str, list[dict[str, int | str]]] = {"train": [], "val": [], "test": []}
    total_tokens: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    stats = {
        "dataset_name": dataset_name,
        "source_url": source_url,
        "license_name": license_name,
        "description": description,
        "total_raw_docs": 0,
        "kept_docs": 0,
        "filtered_quality": 0,
        "filtered_language": 0,
        "filtered_duplicate": 0,
    }

    with tqdm(
        total=total_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="Preparing data",
    ) as pbar:
        for raw_doc in iter_documents(paths):
            pbar.update(len(raw_doc.encode("utf-8")) + 2)
            stats["total_raw_docs"] += 1

            cleaned = clean_text(raw_doc)
            if not is_high_quality(cleaned, min_chars=min_chars):
                stats["filtered_quality"] += 1
                continue
            if filter_language and not is_english_text(cleaned):
                stats["filtered_language"] += 1
                continue
            if is_duplicate_text(cleaned, seen_hashes):
                stats["filtered_duplicate"] += 1
                continue

            stats["kept_docs"] += 1
            pbar.set_postfix(kept=stats["kept_docs"], refresh=False)

            split = assign_split(cleaned, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
            tokens = encode_text(tokenizer, cleaned, add_bos=True, add_eos=True, preprocess=False)
            buffers[split].extend(tokens)

            while len(buffers[split]) >= shard_size_tokens:
                chunk = buffers[split][:shard_size_tokens]
                buffers[split] = buffers[split][shard_size_tokens:]
                shards[split].append(_flush_shard(out_dir, split, len(shards[split]), chunk))
                total_tokens[split] += len(chunk)

    for split in ("train", "val", "test"):
        if buffers[split]:
            chunk = buffers[split]
            shards[split].append(_flush_shard(out_dir, split, len(shards[split]), chunk))
            total_tokens[split] += len(chunk)
            buffers[split].clear()

    manifest: dict[str, object] = {
        "vocab_size": int(tokenizer.GetPieceSize()),
        "dtype": "uint16",
        "splits": {
            split: {"total_tokens": total_tokens[split], "shards": shards[split]}
            for split in ("train", "val", "test")
        },
    }
    stats["split_tokens"] = total_tokens

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "provenance.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return manifest
