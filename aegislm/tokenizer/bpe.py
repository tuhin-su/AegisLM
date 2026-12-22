"""
Chapter 8: Custom SentencePiece BPE Tokenizer
=============================================

Language models cannot read raw UTF-8 strings directly; they need a mapping
between text and integer token IDs. **Byte Pair Encoding (BPE)** starts with
individual characters/bytes and iteratively merges the most frequent adjacent
pairs in the training corpus until reaching the target vocabulary (4096 tokens).

Key design choices in AegisTokenizer:
- **Special tokens**: ``<pad>=0``, ``<unk>=1``, ``<s>=2`` (BOS), ``</s>=3`` (EOS).
- **Byte fallback**: Any rare/unseen UTF-8 byte is represented as ``<0xNN>``
  so encoding never fails or loses information.
- **Identity normalization**: Preserves newlines (``\\n``) and exact spacing
  after our own NFC + control-character cleanup, enabling lossless round-trips.
"""

from pathlib import Path
import re
import shutil
import unicodedata
from typing import Iterable, Sequence

import sentencepiece as spm


# Matches ASCII control characters except tab (\x09), newline (\x0a), and carriage return (\x0d)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def preprocess_text(text: str) -> str:
    """Clean and normalize raw text before tokenization or trainer ingestion.

    Performs Unicode NFC normalization, unifies Windows/classic Mac line endings
    to ``\\n``, and strips non-printable control characters.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    return text


class AegisTokenizer:
    """Wrapper around an independently trained SentencePiece BPE model."""

    def __init__(self, model_path: str | Path) -> None:
        """Load a compiled SentencePiece ``.model`` file from disk."""
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Tokenizer model not found: {self.model_path}")
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(self.model_path))

    @classmethod
    def load(cls, path: str | Path) -> "AegisTokenizer":
        """Load a tokenizer from either a ``.model`` file or a directory containing ``tokenizer.model``."""
        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.model"
        return cls(p)

    @classmethod
    def train(
        cls,
        input_files: str | Path | Sequence[str | Path],
        model_prefix: str | Path,
        vocab_size: int = 4096,
        character_coverage: float = 0.9995,
        input_sentence_size: int = 2_000_000,
        shuffle_input_sentence: bool = True,
        byte_fallback: bool = True,
    ) -> "AegisTokenizer":
        """Train a new SentencePiece BPE tokenizer from scratch on raw text files.

        Args:
            input_files: One or more raw UTF-8 text corpus paths.
            model_prefix: Output path prefix (writes ``<prefix>.model`` and ``<prefix>.vocab``).
            vocab_size: Total number of tokens including special tokens and byte pieces.
            character_coverage: Fraction of characters covered before falling back to bytes/UNK.
            input_sentence_size: Maximum number of lines sampled for BPE merge learning.
            shuffle_input_sentence: Whether to sample sentences randomly across the corpus.
            byte_fallback: Reserve 256 byte tokens so any UTF-8 byte sequence can be encoded.

        Returns:
            A loaded ``AegisTokenizer`` ready for encoding and decoding.
        """
        if isinstance(input_files, (str, Path)):
            files = [str(input_files)]
        else:
            files = [str(f) for f in input_files]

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
            # Fixed special token IDs shared across dataset prep, SFT, and inference
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<pad>",
            unk_piece="<unk>",
            bos_piece="<s>",
            eos_piece="</s>",
            byte_fallback=byte_fallback,
            # Identity rule preserves newlines (\n) via byte fallback instead of collapsing them
            normalization_rule_name="identity",
            split_digits=True,
            allow_whitespace_only_pieces=True,
            remove_extra_whitespaces=False,
            input_sentence_size=input_sentence_size,
            shuffle_input_sentence=shuffle_input_sentence,
            seed_sentencepiece_size=1_000_000,
        )
        return cls(f"{prefix}.model")

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size."""
        return int(self.sp.GetPieceSize())

    @property
    def pad_id(self) -> int:
        """Return ID of the ``<pad>`` token."""
        return int(self.sp.pad_id())

    @property
    def unk_id(self) -> int:
        """Return ID of the ``<unk>`` token."""
        return int(self.sp.unk_id())

    @property
    def bos_id(self) -> int:
        """Return ID of the ``<s>`` (beginning-of-sequence) token."""
        return int(self.sp.bos_id())

    @property
    def eos_id(self) -> int:
        """Return ID of the ``</s>`` (end-of-sequence) token."""
        return int(self.sp.eos_id())

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        preprocess: bool = True,
    ) -> list[int]:
        """Deterministically convert a text string into a list of integer token IDs.

        Args:
            text: Input string to tokenize.
            add_bos: Prepend ``bos_id`` if True.
            add_eos: Append ``eos_id`` if True.
            preprocess: Apply ``preprocess_text`` normalization before encoding.
        """
        if preprocess:
            text = preprocess_text(text)
        ids = list(self.sp.EncodeAsIds(text))
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(
        self,
        ids: Iterable[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Convert a sequence of token IDs back into a UTF-8 string.

        Args:
            ids: Iterable of integer token IDs.
            skip_special_tokens: Strip ``pad_id``, ``bos_id``, and ``eos_id`` before decoding.
        """
        id_list = [int(i) for i in ids]
        if skip_special_tokens:
            special = {self.pad_id, self.bos_id, self.eos_id}
            id_list = [i for i in id_list if i not in special]
        return str(self.sp.DecodeIds(id_list))

    def save(self, directory: str | Path, name: str = "tokenizer") -> Path:
        """Copy ``.model`` and ``.vocab`` files into ``directory`` for checkpoint portability."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_model = out_dir / f"{name}.model"
        if self.model_path.resolve() != dst_model.resolve():
            shutil.copy2(self.model_path, dst_model)
        src_vocab = self.model_path.with_suffix(".vocab")
        if src_vocab.exists():
            dst_vocab = out_dir / f"{name}.vocab"
            if src_vocab.resolve() != dst_vocab.resolve():
                shutil.copy2(src_vocab, dst_vocab)
        return dst_model
