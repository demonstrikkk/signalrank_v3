"""Text utilities for deterministic, offline candidate ranking."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

_WORD_RE = re.compile(r"[a-z0-9+#.@/-]+")


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[_|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(normalize_text(text))


def term_hits(text: str, terms: Iterable[str]) -> list[str]:
    norm = f" {normalize_text(text)} "
    hits: list[str] = []
    for term in terms:
        t = normalize_text(term)
        if not t:
            continue
        if " " in t or "/" in t or "@" in t:
            if t in norm:
                hits.append(term)
        else:
            if re.search(rf"(?<![a-z0-9+#]){re.escape(t)}(?![a-z0-9+#])", norm):
                hits.append(term)
    return sorted(set(hits), key=lambda x: (len(x), x))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def compact_counter(tokens: Iterable[str], top_n: int = 20) -> dict[str, int]:
    return dict(Counter(tokens).most_common(top_n))
