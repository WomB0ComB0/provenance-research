"""
Novelty scoring — how original is a finding relative to what's already known?

The goal isn't to prove new theorems; it's to be among the *first* to research a
specific thing. A finding is novel to the degree that the prior work it could find
does NOT already say it. We embed the finding's conclusion and compare it to the
summaries of the sources it actually retrieved: if nothing close turns up, the
literature doesn't cover the claim — a candidate original contribution.

Paired with the signed, timestamped ledger (and optional OpenTimestamps anchoring),
a high-novelty finding becomes a *verifiable, dated claim of priority*: "we found
this, here is the reproducible evidence, on this date, and no prior work matched."

Pure function over the passed embedder (fastembed in real runs, the deterministic
hash embedder under --mock), so it stays offline and reproducible.

Called by: worker.py (per-finding score into evidence), evaluate.py (labels/aggregate).
"""

from __future__ import annotations

FRONTIER = 0.70  # no close prior work found — candidate "first to study this"
EMERGING = 0.40  # thinly covered


def score(text: str, sources: list[dict], embedder) -> float:
    """
    0.0 = the retrieved prior work already says this (well-studied) …
    1.0 = nothing close was found (frontier / unstudied).
    With no usable sources we return 1.0 — absence of findable prior work is itself
    the signal that the area is unstudied (the ledger still records what was searched).
    """
    if not text.strip():
        return 0.0
    summaries = [s.get("summary", "") for s in (sources or []) if s.get("summary", "").strip()]
    if not summaries:
        return 1.0
    vectors = embedder.embed([text, *summaries])  # L2-normalized → dot = cosine
    sims = vectors[1:] @ vectors[0]
    return round(float(max(0.0, 1.0 - float(sims.max()))), 3)


def label(value: float) -> str:
    """Human label for a novelty score."""
    if value >= FRONTIER:
        return "frontier"
    if value >= EMERGING:
        return "emerging"
    return "well-studied"
