"""Compatibility wrapper.

Earlier SignalRank versions exposed a `features.py` module. v3 centralizes feature
extraction in `evidence.py`, but this wrapper keeps old imports from breaking.
"""
from __future__ import annotations

from .evidence import build_candidate_dna, collect_evidence, evidence_score, full_candidate_text

__all__ = ["build_candidate_dna", "collect_evidence", "evidence_score", "full_candidate_text"]
