"""
A lightweight, deterministic quality score for a research run.

karpathy/autoresearch's lesson is that you can only improve what you can score:
it compares runs by a single deterministic metric (val_bpb at a fixed seed). We
have guards (citation resolution, referee verdicts, atomic facts) but no single
comparable number, so we can't tell whether more depth or full-text reading
actually improved a run. `score_run` blends the signals we already collect into
one 0..1 score plus its components, stored (signed) in the report's `checks`.

Pure functions over plain data — no model, no network — so the score is
reproducible and stable on the offline --mock run.

Called by: swarm.py (score_run, printed + recorded in record_report checks).
"""

from __future__ import annotations

from . import novelty, validate


def _learning_count(findings: list[dict]) -> int:
    """Total atomic facts (learnings) recorded across findings."""
    return sum(len((f.get("evidence") or {}).get("learnings", [])) for f in findings)


def _read_count(findings: list[dict]) -> int:
    """Number of findings that read a source's full text."""
    return sum(len((f.get("evidence") or {}).get("read", {})) for f in findings)


def score_run(findings: list[dict], report_md: str, sources: list[dict], verdicts: dict) -> dict:
    """
    Score a run on grounding, support, and citation density.

      grounding_rate     fraction of the report's citations that resolve to a
                         retrieved source (1.0 = nothing invented)
      supported_fraction fraction of findings the referee marked 'supported'
      citation_density   resolved citations per atomic fact (capped at 1.0)
      overall            0.5*grounding + 0.3*support + 0.2*density
    """
    cc = validate.resolve_citations(report_md, sources)
    n_cited = len(cc["cited"])
    grounding_rate = (len(cc["resolved"]) / n_cited) if n_cited else 1.0

    supported = sum(1 for v in verdicts.values() if v.get("verdict") == "supported")
    supported_fraction = (supported / len(verdicts)) if verdicts else 0.0

    n_facts = _learning_count(findings)
    citation_density = min(1.0, len(cc["resolved"]) / n_facts) if n_facts else 0.0

    # Novelty is orthogonal to quality — kept separate, not folded into `overall`.
    nov = [(f.get("evidence") or {}).get("novelty") for f in findings]
    nov = [v for v in nov if isinstance(v, (int, float))]
    mean_novelty = round(sum(nov) / len(nov), 3) if nov else 0.0
    frontier = sum(1 for v in nov if v >= novelty.FRONTIER)

    overall = round(0.5 * grounding_rate + 0.3 * supported_fraction + 0.2 * citation_density, 3)
    return {
        "overall": overall,
        "grounding_rate": round(grounding_rate, 3),
        "supported_fraction": round(supported_fraction, 3),
        "citation_density": round(citation_density, 3),
        "mean_novelty": mean_novelty,
        "frontier_findings": frontier,
        "n_findings": len(findings),
        "n_facts": n_facts,
        "n_full_text_reads": _read_count(findings),
        "unresolved_citations": cc["unresolved"],
    }


def format_score(score: dict) -> str:
    """One-line human summary of a run score."""
    return (
        f"overall={score['overall']}  grounding={score['grounding_rate']}  "
        f"supported={score['supported_fraction']}  facts={score['n_facts']}  "
        f"reads={score['n_full_text_reads']}  "
        f"novelty={score['mean_novelty']} ({score['frontier_findings']} frontier)"
    )
