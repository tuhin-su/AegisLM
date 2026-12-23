"""Simple text cleaning, quality filtering, and duplicate checking functions."""

import hashlib
import re

from aegislm.tokenizer.bpe import preprocess_text

_WHITESPACE_LINE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def clean_text(text: str) -> str:
    """Normalize text spacing and remove extra blank lines."""
    text = preprocess_text(text)
    lines = [_WHITESPACE_LINE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def is_high_quality(text: str, min_chars: int = 50, max_symbol_ratio: float = 0.35) -> bool:
    """Return True if text is long enough and not mostly symbols/gibberish."""
    if len(text) < min_chars:
        return False
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return False
    alnum = sum(1 for ch in non_space if ch.isalnum())
    if (1.0 - (alnum / len(non_space))) > max_symbol_ratio:
        return False
    words = _WORD_RE.findall(text)
    if not words:
        return False
    avg_word_len = sum(len(w) for w in words) / len(words)
    return 2.0 <= avg_word_len <= 14.0


def is_english_text(text: str, min_ascii_letter_ratio: float = 0.65) -> bool:
    """Quick check that most letters are standard English A-Z characters."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    ascii_letters = sum(1 for ch in letters if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    return (ascii_letters / len(letters)) >= min_ascii_letter_ratio


def is_duplicate_text(text: str, seen_hashes: set[str]) -> bool:
    """Check if text was already seen (using a SHA-256 fingerprint) and remember it."""
    normalized = " ".join(text.lower().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    if digest in seen_hashes:
        return True
    seen_hashes.add(digest)
    return False
