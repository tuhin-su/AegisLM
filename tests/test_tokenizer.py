"""Unit tests for plain-function SentencePiece BPE tokenizer."""

from pathlib import Path

from aegislm.tokenizer import (
    decode_ids,
    encode_text,
    load_tokenizer,
    preprocess_text,
    save_tokenizer_files,
    train_tokenizer,
)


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
    tok, model_path = train_tokenizer(input_files=corpus_path, model_prefix=prefix, vocab_size=320)

    assert int(tok.GetPieceSize()) == 320
    assert int(tok.pad_id()) == 0
    assert int(tok.unk_id()) == 1
    assert int(tok.bos_id()) == 2
    assert int(tok.eos_id()) == 3

    text = "AegisLM uses causal self-attention and Pre-LayerNorm.\nSecond line 123."
    ids1 = encode_text(tok, text)
    ids2 = encode_text(tok, text)
    assert ids1 == ids2
    assert decode_ids(tok, ids1) == text

    ids_special = encode_text(tok, text, add_bos=True, add_eos=True)
    assert ids_special[0] == int(tok.bos_id())
    assert ids_special[-1] == int(tok.eos_id())
    assert decode_ids(tok, ids_special, skip_special_tokens=True) == text

    saved_dir = tmp_path / "saved_tok"
    saved_model = save_tokenizer_files(model_path, saved_dir)
    reloaded = load_tokenizer(saved_model)
    assert encode_text(reloaded, text) == ids1
    assert decode_ids(reloaded, ids1) == text


def test_preprocess_text() -> None:
    raw = "Hello\r\nWorld\x00!\x1f"
    assert preprocess_text(raw) == "Hello\nWorld!"
