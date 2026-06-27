"""Optional Groq assistive drafting for Role DNA.

This module is deliberately outside the scoring path. It only drafts structured
role requirements for user review, and the deterministic compiler remains the
fallback when Groq is not configured.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv; load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


ROLE_DNA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "role_title": {"type": "string"},
        "must_have_capabilities": {"type": "array", "items": {"type": "string"}},
        "nice_to_have_capabilities": {"type": "array", "items": {"type": "string"}},
        "semantic_aliases": {
            "type": "object",
            "additionalProperties": {"type": "array", "items": {"type": "string"}},
        },
        "role_dimensions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "label": {"type": "string"},
                    "weight": {"type": "number"},
                    "required": {"type": "boolean"},
                    "terms": {"type": "array", "items": {"type": "string"}},
                    "evidence_sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["key", "label", "weight", "required", "terms", "evidence_sources"],
                "additionalProperties": False,
            },
        },
        "risk_flags": {"type": "array", "items": {"type": "string"}},
        "verification_focus": {"type": "array", "items": {"type": "string"}},
        "archetype_targets": {"type": "array", "items": {"type": "string"}},
        "behavioral_priorities": {"type": "array", "items": {"type": "string"}},
        "suggested_interview_probes": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "role_title",
        "must_have_capabilities",
        "nice_to_have_capabilities",
        "semantic_aliases",
        "role_dimensions",
        "risk_flags",
        "verification_focus",
        "archetype_targets",
        "behavioral_priorities",
        "suggested_interview_probes",
    ],
    "additionalProperties": False,
}


def groq_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def draft_role_dna_with_groq(hiring_brief: str, timeout: int = 30) -> dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")

    payload = {
        "model": DEFAULT_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You draft recruiter-reviewed Role DNA for deterministic evidence-based ranking. "
                    "Return job-relevant dimensions for any role, including non-technical roles. "
                    "Do not include protected attributes. Do not make hiring decisions."
                ),
            },
            {"role": "user", "content": hiring_brief},
        ],
        "temperature": 0.2,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "signalrank_role_dna",
                "strict": False,
                "schema": ROLE_DNA_SCHEMA,
            },
        },
    }
    request = urllib.request.Request(
        GROQ_BASE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Groq request failed: HTTP {exc.code} {detail[:300]}") from exc
    content = body["choices"][0]["message"]["content"]
    return json.loads(content or "{}")
