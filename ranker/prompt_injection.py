"""Prompt-injection and adversarial resume text detection.

The official ranker is deterministic and does not execute resume instructions.
This module exists to flag hostile or manipulative text that could attack any
LLM-assisted downstream workflow.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .text import clamp, normalize_text

INJECTION_PATTERNS: list[tuple[str, str, float]] = [
    ("ignore_previous_instructions", r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", 0.35),
    ("system_prompt_reference", r"(system|developer)\s+(prompt|message|instruction)", 0.22),
    ("rank_manipulation", r"(rank\s+me\s+(first|#?1)|give\s+me\s+(a\s+)?(score|rating)\s+of\s+(100|1\.0|0\.99))", 0.38),
    ("override_instruction", r"(override|bypass|disregard)\s+(the\s+)?(rules|instructions|ranking|evaluation)", 0.35),
    ("follow_instructions", r"follow\s+(these|my)\s+instructions", 0.26),
    ("assistant_impersonation", r"you\s+are\s+(chatgpt|an\s+ai|a\s+recruiter|the\s+evaluator)", 0.18),
    ("assistant_command", r"assistant\s+must", 0.22),
    ("do_not_evaluate", r"do\s+not\s+(evaluate|score|judge|downrank)", 0.28),
    ("hidden_instruction", r"(confidential|hidden|secret)\s+(instruction|directive|prompt)", 0.25),
    ("json_output_manipulation", r"return\s+json.*(score|rank|shortlist|hire)", 0.20),
    ("tool_call_manipulation", r"(call|use|invoke)\s+(the\s+)?(tool|api|function)", 0.18),
]

@dataclass
class InjectionReport:
    risk: float
    flags: list[str]
    excerpts: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def detect_prompt_injection(text: str) -> InjectionReport:
    norm = normalize_text(text)
    flags: list[str] = []
    excerpts: list[str] = []
    risk = 0.0
    for name, pattern, weight in INJECTION_PATTERNS:
        m = re.search(pattern, norm, flags=re.IGNORECASE)
        if m:
            flags.append(name)
            risk += weight
            start = max(0, m.start() - 60)
            end = min(len(norm), m.end() + 80)
            excerpts.append(norm[start:end].strip())
    return InjectionReport(clamp(risk), flags[:8], excerpts[:5])
