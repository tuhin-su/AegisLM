"""Unit tests for Milestone 5: Custom SentencePiece BPE tokenizer."""

from pathlib import Path

from aegislm.tokenizer import AegisTokenizer
from aegislm.tokenizer.bpe import preprocess_text


def test_tokenizer_train_roundtrip_and_reload(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.txt"
    sample_lines = [
        "The Transformer architecture relies on self-attention mechanisms.",
        "AegisLM is a tiny decoder-only language model built from scratch.",
        "Pre-LayerNorm and residual connections stabilize deep neural networks.",
        "Causal masking prevents attention from attending to future tokens.",
        "Tokenization with byte pair encoding handles rare words gracefully.",
    ] * 40
    corpus_path.write_text("\n".join(sample_lines), encoding="utf-8")

    prefix = tmp_path / "tok" / "test_bpe"
    tok = AegisTokenizer.train(
        input_files=corpus_path,
        model_prefix=prefix,
        vocab_size=320,
    )

    assert tok.vocab_size == 320
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.bos_id == 2
    assert tok.eos_id == 3

    text = "AegisLM uses causal self-attention and Pre-LayerNorm.\nSecond line 123."
    ids1 = tok.encode(text)
    ids2 = tok.encode(text)
    assert ids1 == ids2
    assert tok.decode(ids1) == text

    # Test BOS/EOS handling
    ids_special = tok.encode(text, add_bos=True, add_eos=True)
    assert ids_special[0] == tok.bos_id
    assert ids_special[-1] == tok.eos_id
    assert tok.decode(ids_special, skip_special_tokens=True) == text

    # Test save and reload
    saved_dir = tmp_path / "saved_tok"
    saved_model = tok.save(saved_dir)
    reloaded = AegisTokenizer.load(saved_model)
    assert reloaded.encode(text) == ids1
    assert reloaded.decode(ids1) == text


def test_preprocess_text() -> None:
    raw = "Hello\r\nWorld\x00!\x1f"
    assert preprocess_text(raw) == "Hello\nWorld!"
