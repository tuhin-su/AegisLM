"""Simple, function-based SentencePiece BPE tokenizer.

No wrapper classes — just plain functions to train, load, encode, decode, and save.
"""

from pathlib import Path
import re
import shutil
import unicodedata
from typing import Iterable, Sequence

import sentencepiece as spm

# Matches weird invisible control characters (keeps tab, newline, carriage return)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def preprocess_text(text: str) -> str:
    """Clean Unicode and line endings before tokenizing."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL_CHARS_RE.sub("", text)


def load_tokenizer(path: str | Path) -> spm.SentencePieceProcessor:
    """Load a SentencePiece .model file (or a folder containing tokenizer.model)."""
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.model"
    if not p.exists():
        raise FileNotFoundError(f"Tokenizer model not found: {p}")
    sp = spm.SentencePieceProcessor()
    sp.Load(str(p))
    return sp


def train_tokenizer(
    input_files: str | Path | Sequence[str | Path],
    model_prefix: str | Path,
    vocab_size: int = 4096,
    character_coverage: float = 0.9995,
    input_sentence_size: int = 2_000_000,
    shuffle_input_sentence: bool = True,
    byte_fallback: bool = True,
) -> tuple[spm.SentencePieceProcessor, Path]:
    """Train a BPE tokenizer from raw text files and return (tokenizer, model_path)."""
    files = [str(input_files)] if isinstance(input_files, (str, Path)) else [str(f) for f in input_files]
    if not files:
        raise ValueError("input_files must not be empty")
    for f in files:
        if not Path(f).exists():
            raise FileNotFoundError(f"Training corpus file not found: {f}")

    prefix = Path(model_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    spm.SentencePieceTrainer.Train(
        input=",".join(files),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=character_coverage,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        byte_fallback=byte_fallback,
        normalization_rule_name="identity",
        split_digits=True,
        allow_whitespace_only_pieces=True,
        remove_extra_whitespaces=False,
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=shuffle_input_sentence,
        seed_sentencepiece_size=1_000_000,
    )
    model_path = Path(f"{prefix}.model")
    return load_tokenizer(model_path), model_path


def encode_text(
    sp: spm.SentencePieceProcessor,
    text: str,
    add_bos: bool = False,
    add_eos: bool = False,
    preprocess: bool = True,
) -> list[int]:
    """Turn a string into a list of integer token IDs."""
    if preprocess:
        text = preprocess_text(text)
    ids = list(sp.EncodeAsIds(text))
    if add_bos:
        ids = [int(sp.bos_id())] + ids
    if add_eos:
        ids = ids + [int(sp.eos_id())]
    return ids


def decode_ids(
    sp: spm.SentencePieceProcessor,
    ids: Iterable[int],
    skip_special_tokens: bool = True,
) -> str:
    """Turn a list of integer token IDs back into readable text."""
    id_list = [int(i) for i in ids]
    if skip_special_tokens:
        special = {int(sp.pad_id()), int(sp.bos_id()), int(sp.eos_id())}
        id_list = [i for i in id_list if i not in special]
    return str(sp.DecodeIds(id_list))


def save_tokenizer_files(src_model_path: str | Path, directory: str | Path, name: str = "tokenizer") -> Path:
    """Copy .model and .vocab files into a checkpoint directory."""
    src = Path(src_model_path)
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_model = out_dir / f"{name}.model"
    if src.resolve() != dst_model.resolve():
        shutil.copy2(src, dst_model)
    src_vocab = src.with_suffix(".vocab")
    if src_vocab.exists():
        dst_vocab = out_dir / f"{name}.vocab"
        if src_vocab.resolve() != dst_vocab.resolve():
            shutil.copy2(src_vocab, dst_vocab)
    return dst_model
