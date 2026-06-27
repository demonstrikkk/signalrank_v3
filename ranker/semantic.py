"""Deterministic semantic recovery without network calls.

This is intentionally not an online embedding dependency. It uses concept maps,
alias expansion and token overlap to recover strong candidates who describe the
right work without exact JD keywords.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

from .text import clamp, normalize_text, tokenize

@dataclass
class SemanticConceptMatch:
    concept: str
    score: float
    matched_aliases: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _alias_match(norm_text: str, aliases: list[str]) -> tuple[float, list[str]]:
    hits: list[str] = []
    text_tokens = set(tokenize(norm_text))
    for alias in aliases:
        a = normalize_text(alias)
        if not a:
            continue
        alias_tokens = set(tokenize(a))
        if not alias_tokens:
            continue
        if a in norm_text:
            hits.append(alias)
            continue
        # Soft phrase recovery: enough concept words present in the candidate text.
        overlap = len(alias_tokens & text_tokens) / max(1, len(alias_tokens))
        if len(alias_tokens) >= 2 and overlap >= 0.72:
            hits.append(alias)
    # Diminishing returns: one precise hit is useful; five hits should not explode.
    score = clamp(math.log1p(len(set(hits))) / math.log1p(6))
    return score, sorted(set(hits), key=lambda x: (len(x), x))[:10]


def semantic_recovery(candidate_text: str, jd: dict[str, Any]) -> tuple[float, list[SemanticConceptMatch]]:
    norm_text = normalize_text(candidate_text)
    concepts = jd.get("semantic_concepts", {})
    matches: list[SemanticConceptMatch] = []
    weighted = 0.0
    total_weight = 0.0
    for concept, cfg in concepts.items():
        aliases = cfg.get("aliases", [])
        weight = float(cfg.get("weight", 1.0))
        score, hits = _alias_match(norm_text, aliases)
        total_weight += weight
        weighted += weight * score
        if score > 0:
            matches.append(SemanticConceptMatch(concept, round(score, 6), hits))
    return round(clamp(weighted / max(1e-9, total_weight)), 6), matches
