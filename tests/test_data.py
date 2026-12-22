"""Unit tests for Milestone 6: Dataset cleaning, splitting, sharding, and loading."""

import json
from pathlib import Path

from aegislm.data import (
    DatasetPipeline,
    DocumentDeduplicator,
    ProvenanceRecord,
    ShardedTokenDataset,
    clean_text,
    is_english_text,
    is_high_quality,
)
from aegislm.data.pipeline import assign_split
from aegislm.tokenizer import AegisTokenizer


def test_cleaning_and_quality_filters() -> None:
    dirty = "Hello   world!\r\n\r\n\r\nThis   is a test.\x00"
    assert clean_text(dirty) == "Hello world!\n\nThis is a test."

    assert not is_high_quality("short", min_chars=50)
    assert not is_high_quality("1234567890!@#$%^&*()_+" * 5, min_chars=20)
    assert is_high_quality("This is a clean English paragraph with enough alphabetic characters to pass.")

    assert is_english_text("The quick brown fox jumps over the lazy dog in the park.")
    assert not is_english_text("这是一个中文测试句子，用来验证语言过滤器的功能。")


def test_deduplication_and_leakage_free_split() -> None:
    dedup = DocumentDeduplicator()
    assert not dedup.is_duplicate("First document about transformers.")
    assert dedup.is_duplicate("  first document about transformers.  ")
    assert len(dedup) == 1

    s1 = assign_split("Document A", val_ratio=0.1, test_ratio=0.1, seed=42)
    s2 = assign_split("Document A", val_ratio=0.1, test_ratio=0.1, seed=42)
    assert s1 == s2


def test_dataset_pipeline_and_sharded_loader(tmp_path: Path) -> None:
    raw_file = tmp_path / "raw.txt"
    docs = [
        f"Document number {i}: The decoder-only Transformer model processes tokens in a causal manner and predicts the next token."
        for i in range(60)
    ]
    # Add a duplicate and a low-quality line
    docs.append(docs[0])
    docs.append("bad")
    raw_file.write_text("\n\n".join(docs), encoding="utf-8")

    tok = AegisTokenizer.train(raw_file, tmp_path / "tok" / "bpe", vocab_size=320)
    out_dir = tmp_path / "tokenized"

    pipeline = DatasetPipeline(
        tokenizer=tok,
        output_dir=out_dir,
        shard_size_tokens=200,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        min_chars=20,
    )
    prov = ProvenanceRecord(
        dataset_name="unit_test_corpus",
        source_url="local",
        license_name="MIT",
        description="Synthetic test documents",
    )
    manifest = pipeline.process([raw_file], prov)

    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "provenance.json").exists()
    prov_data = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov_data["filtered_duplicate"] == 1
    assert prov_data["filtered_quality"] == 1
    assert prov_data["kept_docs"] == 60
    assert manifest["splits"]["train"]["total_tokens"] > 0

    train_ds = ShardedTokenDataset(out_dir, split="train", seq_len=16)
    assert len(train_ds) > 0
    x, y = train_ds[0]
    assert x.shape == (16,)
    assert y.shape == (16,)
    # Targets are shifted by 1 relative to input_ids
    # Verify dtype and range
    assert x.min().item() >= 0
    assert x.max().item() < tok.vocab_size
