"""
Atomic facts ("learnings") — the citable unit below a finding.

Inspired by dzhng/deep-research (Zod `learnings[]` with entities) and
gpt-researcher ({insight, source, confidence}). A finding's `conclusion` is
prose; a `Learning` is one atomic, dedupable claim bound to the specific
source ids that support it. Workers emit learnings as part of the
`record_finding` tool call (no extra LLM round-trip), so the facts are signed
into the ledger alongside the finding and become the substrate the synthesizer
and the evaluation score reason over.

This module is pure data: a frozen dataclass plus validation/dedup helpers, so
it carries no model or network dependency.

Called by: worker.py (coerce tool input → signed evidence), evaluate.py (counts),
roles.py (render learnings into the synthesizer context).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9]+")
MAX_LEARNINGS_PER_FINDING = 8


@dataclass(frozen=True)
class Learning:
    """One atomic, source-bound claim distilled from a finding."""

    fact: str
    source_ids: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    confidence: float = 0.5

    def to_dict(self) -> dict:
        """Serialize this Learning to a plain JSON-ready dict."""
        return {
            "fact": self.fact,
            "source_ids": list(self.source_ids),
            "entities": list(self.entities),
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Learning:
        """Build a Learning from a possibly-malformed dict, coercing defensively."""
        return cls(
            fact=str(d.get("fact", "")).strip(),
            source_ids=[str(s) for s in (d.get("source_ids") or [])],
            entities=[str(e) for e in (d.get("entities") or [])],
            confidence=_clamp(d.get("confidence", 0.5)),
        )


def _clamp(x, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp x into the closed interval [lo, hi]."""
    try:
        return max(lo, min(hi, float(x)))
    except (TypeError, ValueError):
        return 0.5


def _norm(fact: str) -> str:
    """Normalize a fact to a comparison key (lowercased word sequence)."""
    return " ".join(_WORD.findall(fact.lower()))


def coerce(raw, valid_source_ids: set[str] | None = None) -> list[Learning]:
    """
    Validate model-supplied learnings into `Learning`s: drop empties, de-duplicate
    by normalized text, cap the count, and (if given the retrieved set) keep only
    source ids the swarm actually pulled — so a fact can't cite a phantom source.
    """
    out: list[Learning] = []
    seen: set[str] = set()
    # The model may misformat the field (a scalar instead of a list); coerce
    # defensively so a bad tool input never crashes record_finding.
    items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
    for item in items:
        if not isinstance(item, dict):
            continue
        learning = Learning.from_dict(item)
        if not learning.fact:
            continue
        key = _norm(learning.fact)
        if not key or key in seen:
            continue
        if valid_source_ids is not None:
            kept = [s for s in learning.source_ids if s in valid_source_ids]
            learning = Learning(learning.fact, kept, learning.entities, learning.confidence)
        seen.add(key)
        out.append(learning)
        if len(out) >= MAX_LEARNINGS_PER_FINDING:
            break
    return out


def dedupe(learnings: list[Learning]) -> list[Learning]:
    """De-duplicate a flat list of learnings by normalized fact text."""
    seen: set[str] = set()
    out: list[Learning] = []
    for learning in learnings:
        key = _norm(learning.fact)
        if key and key not in seen:
            seen.add(key)
            out.append(learning)
    return out
