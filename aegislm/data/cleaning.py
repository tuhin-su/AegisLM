"""
Chapter 9a: Data Cleaning, Quality Filtering, and Deduplication
=============================================================

A language model is only as good as its training corpus ("garbage in, garbage out").
Before tokenizing text, we stream each document through four lightweight filters:

1. ``clean_text``: Normalizes Unicode, strips control bytes, collapses excess blank lines.
2. ``is_high_quality``: Rejects tiny snippets, corrupted Unicode (``\\ufffd``), and symbol spam.
3. ``is_english_text``: Fast ASCII/stopword heuristic to filter non-English documents.
4. ``DocumentDeduplicator``: Tracks SHA-256 hashes of normalized documents so duplicate
   text never inflates training or leaks between train and validation/test splits.
"""

import hashlib
import re
import unicodedata

from aegislm.tokenizer.bpe import preprocess_text


_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MULTI_SPACES_RE = re.compile(r"[ \t]{2,}")
_COMMON_EN_WORDS = frozenset(
    {
        "the", "and", "of", "to", "a", "in", "is", "it", "that", "for",
        "was", "with", "on", "as", "he", "she", "they", "be", "at", "one",
        "have", "this", "from", "by", "not", "or", "an", "but", "are", "you",
    }
)


def clean_text(text: str) -> str:
    """Normalize text formatting while preserving paragraph breaks."""
    text = preprocess_text(text)
    text = _MULTI_SPACES_RE.sub(" ", text)
    text = _MULTI_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def is_high_quality(
    text: str,
    min_chars: int = 50,
    max_chars: int = 500_000,
    min_alpha_ratio: float = 0.5,
) -> bool:
    """Return True if the document meets basic length and alphabetic content thresholds."""
    n = len(text)
    if n < min_chars or n > max_chars:
        return False

    alpha_count = sum(1 for ch in text if ch.isalpha())
    if alpha_count / n < min_alpha_ratio:
        return False

    # Reject documents with >1% Unicode replacement characters (encoding corruption)
    if text.count("\ufffd") / n > 0.01:
        return False

    return True


def is_english_text(
    text: str,
    min_ascii_ratio: float = 0.85,
    min_stopword_hits: int = 2,
) -> bool:
    """Lightweight heuristic language filter for English prose."""
    if not text:
        return False
    ascii_count = sum(1 for ch in text if ord(ch) < 128)
    if ascii_count / len(text) < min_ascii_ratio:
        return False

    # Sample the first 2000 characters to check for common English function words
    words = {w.strip(".,!?;:\"'()[]").lower() for w in text[:2000].split()}
    hits = len(words & _COMMON_EN_WORDS)
    if len(words) >= 15 and hits < min_stopword_hits:
        return False
    return True


class DocumentDeduplicator:
    """Memory-efficient exact-document deduplicator using 32-byte SHA-256 digests."""

    def __init__(self) -> None:
        """Initialize an empty hash set."""
        self._seen_hashes: set[bytes] = set()

    def is_duplicate(self, text: str) -> bool:
        """Return True if normalized text has been seen before; otherwise record its hash."""
        normalized = unicodedata.normalize("NFC", text).strip().lower()
        digest = hashlib.sha256(normalized.encode("utf-8")).digest()
        if digest in self._seen_hashes:
            return True
        self._seen_hashes.add(digest)
        return False

    def __len__(self) -> int:
        """Return the number of unique documents seen so far."""
        return len(self._seen_hashes)
