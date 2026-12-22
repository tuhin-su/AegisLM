"""
Chapter 9b: Streaming Dataset Pipeline & Shard Writer
=====================================================

Large text corpora cannot fit in RAM all at once. This pipeline streams documents
one by one from ``.txt`` or ``.jsonl`` files, cleans and deduplicates them, assigns
each document deterministically to ``train`` / ``val`` / ``test`` by hashing its
content (preventing data leakage), tokenizes it, and flushes compact ``uint16``
binary shards (``*.bin``) alongside ``manifest.json`` and ``provenance.json``.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from aegislm.data.cleaning import (
    DocumentDeduplicator,
    clean_text,
    is_english_text,
    is_high_quality,
)
from aegislm.tokenizer import AegisTokenizer


@dataclass
class ProvenanceRecord:
    """Audit record of dataset source, license, and filtering statistics."""

    dataset_name: str
    source_url: str
    license_name: str
    description: str
    total_raw_docs: int = 0
    kept_docs: int = 0
    filtered_quality: int = 0
    filtered_language: int = 0
    filtered_duplicate: int = 0
    split_tokens: dict[str, int] | None = None


def iter_documents(paths: Sequence[Path]) -> Iterator[str]:
    """Lazily yield raw documents from ``.jsonl`` or delimited ``.txt`` files."""
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input data file not found: {path}")
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text", "")
                    if isinstance(text, str) and text:
                        yield text
        else:
            # Group consecutive non-empty lines separated by blank lines or <|endoftext|>
            buffer: list[str] = []
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    stripped = line.rstrip("\n")
                    if stripped == "" or stripped == "<|endoftext|>":
                        if buffer:
                            yield "\n".join(buffer)
                            buffer.clear()
                    else:
                        buffer.append(stripped)
                if buffer:
                    yield "\n".join(buffer)


def assign_split(
    doc_text: str,
    val_ratio: float = 0.02,
    test_ratio: float = 0.02,
    seed: int = 42,
) -> str:
    """Deterministically map a document to ``train``, ``val``, or ``test`` via SHA-256.

    Using a hash of the document text ensures that identical or re-ordered runs
    always place the same document in the same split with zero leakage.
    """
    h = hashlib.sha256(f"{seed}:".encode("utf-8") + doc_text.encode("utf-8")).digest()
    bucket = int.from_bytes(h[:8], "big") / float(1 << 64)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


class _ShardWriter:
    """Buffers token IDs in memory and flushes fixed-size ``uint16`` binary files."""

    def __init__(self, out_dir: Path, split: str, shard_size_tokens: int) -> None:
        """Initialize a shard writer for one dataset split."""
        self.out_dir = out_dir
        self.split = split
        self.shard_size_tokens = shard_size_tokens
        self.buffer: list[int] = []
        self.shard_idx = 0
        self.shards: list[dict[str, int | str]] = []
        self.total_tokens = 0

    def add_tokens(self, tokens: list[int]) -> None:
        """Append tokens to the buffer and flush complete shards to disk."""
        self.buffer.extend(tokens)
        while len(self.buffer) >= self.shard_size_tokens:
            chunk = self.buffer[: self.shard_size_tokens]
            self.buffer = self.buffer[self.shard_size_tokens :]
            self._flush_chunk(chunk)

    def _flush_chunk(self, chunk: list[int]) -> None:
        """Write a single ``uint16`` NumPy array shard to disk."""
        if not chunk:
            return
        filename = f"{self.split}_{self.shard_idx:04d}.bin"
        path = self.out_dir / filename
        # uint16 takes 2 bytes per token (supports vocab sizes up to 65,535)
        arr = np.asarray(chunk, dtype=np.uint16)
        arr.tofile(path)
        self.shards.append({"file": filename, "num_tokens": len(chunk)})
        self.total_tokens += len(chunk)
        self.shard_idx += 1

    def finalize(self) -> list[dict[str, int | str]]:
        """Flush any remaining buffered tokens into a final partial shard."""
        if self.buffer:
            self._flush_chunk(self.buffer)
            self.buffer.clear()
        return self.shards


class DatasetPipeline:
    """End-to-end streaming preprocessor from raw text files to tokenized shards."""

    def __init__(
        self,
        tokenizer: AegisTokenizer,
        output_dir: str | Path,
        shard_size_tokens: int = 5_000_000,
        val_ratio: float = 0.02,
        test_ratio: float = 0.02,
        seed: int = 42,
        min_chars: int = 50,
        filter_language: bool = True,
    ) -> None:
        """Configure sharding, split ratios, and filtering thresholds."""
        if tokenizer.vocab_size > 65535:
            raise ValueError("uint16 shards require vocab_size <= 65535")
        if val_ratio + test_ratio >= 1.0:
            raise ValueError("val_ratio + test_ratio must be < 1.0")

        self.tokenizer = tokenizer
        self.output_dir = Path(output_dir)
        self.shard_size_tokens = shard_size_tokens
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.min_chars = min_chars
        self.filter_language = filter_language

    def process(
        self,
        input_files: Sequence[str | Path],
        provenance: ProvenanceRecord,
    ) -> dict[str, object]:
        """Stream, clean, deduplicate, split, tokenize, and write shards + metadata."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        paths = [Path(p) for p in input_files]
        dedup = DocumentDeduplicator()

        writers = {
            split: _ShardWriter(self.output_dir, split, self.shard_size_tokens)
            for split in ("train", "val", "test")
        }

        for raw_doc in iter_documents(paths):
            provenance.total_raw_docs += 1
            cleaned = clean_text(raw_doc)
            if not is_high_quality(cleaned, min_chars=self.min_chars):
                provenance.filtered_quality += 1
                continue
            if self.filter_language and not is_english_text(cleaned):
                provenance.filtered_language += 1
                continue
            if dedup.is_duplicate(cleaned):
                provenance.filtered_duplicate += 1
                continue

            provenance.kept_docs += 1
            split = assign_split(
                cleaned,
                val_ratio=self.val_ratio,
                test_ratio=self.test_ratio,
                seed=self.seed,
            )
            # Wrap each document with BOS and EOS so the model learns document boundaries
            tokens = self.tokenizer.encode(cleaned, add_bos=True, add_eos=True, preprocess=False)
            writers[split].add_tokens(tokens)

        manifest: dict[str, object] = {
            "vocab_size": self.tokenizer.vocab_size,
            "dtype": "uint16",
            "splits": {},
        }
        split_tokens: dict[str, int] = {}
        for split, writer in writers.items():
            shards = writer.finalize()
            manifest["splits"][split] = {  # type: ignore[index]
                "total_tokens": writer.total_tokens,
                "shards": shards,
            }
            split_tokens[split] = writer.total_tokens

        provenance.split_tokens = split_tokens

        with (self.output_dir / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        with (self.output_dir / "provenance.json").open("w", encoding="utf-8") as f:
            json.dump(asdict(provenance), f, indent=2)

        return manifest
