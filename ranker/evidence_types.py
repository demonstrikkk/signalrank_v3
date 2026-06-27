from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

@dataclass
class EvidenceItem:
    cluster: str
    source: str
    hits: list[str]
    strength: float
    snippet: str
    verification_level: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
