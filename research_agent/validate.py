"""
Validation guards for the swarm's references and report.

Two jobs:

  * resolve_citations — the anti-hallucination guard. Every reference the
    synthesized report cites (e.g. [arXiv:2401.00002], [doi:10.x/y]) must be a
    source the swarm *actually retrieved*. Anything cited that isn't in the
    retrieved set is flagged as unresolved (likely invented).

  * validation_score / rank — order sources by how much we should trust + prefer
    them: semantic relevance, citation count (validation by the community),
    recency, and venue prestige. Used to hand the synthesizer the best-grounded
    references first.

Pure functions over plain data, so they're trivial to unit-test and carry no
network or model dependency.

Called by: swarm.py (citation guard, source ranking), literature.py (ranking).
"""

from __future__ import annotations

import math
import re

# Matches the citation tokens the synthesizer is told to emit.
_CITE = re.compile(
    r"\[(arXiv:[\w./-]+|doi:[\w./-]+|openalex:[A-Za-z0-9]+|S2:[\w-]+)\]", re.IGNORECASE
)
_ARXIV_VERSION = re.compile(r"v\d+$", re.IGNORECASE)


def _norm_id(source_id: str) -> str:
    """Normalize an id for comparison: lowercase, and drop arXiv version suffixes
    so arXiv:1234.5678 and arXiv:1234.5678v4 are treated as the same paper."""
    sid = source_id.strip().lower()
    return _ARXIV_VERSION.sub("", sid) if sid.startswith("arxiv:") else sid


# Reference "now" for recency scoring. Kept explicit (not datetime) so scores
# are deterministic and reproducible across runs.
CURRENT_YEAR = 2026
_CITATION_SATURATION = 1000  # citations at which the citation term saturates to ~1
_VENUE_NEUTRAL = 0.5  # prestige for unknown venues / preprints — neither rewarded nor penalized

# Venue prestige is a deterministic, dependency-free heuristic — NOT a learned model —
# so ranking stays a pure, reproducible function (no labels, no ML dep). Matched as whole
# words/acronyms, case-insensitive, against the free-form `venue` string sources already
# carry. Flagship, highly-selective venues:
_VENUE_TOP = re.compile(
    r"\b(pnas|neurips|nips|icml|iclr|jmlr|cvpr|iccv|eccv|acl|emnlp|naacl|"
    r"kdd|sigmod|vldb|sigcomm|osdi|sosp|stoc|focs|aaai|ijcai)\b",
    re.IGNORECASE,
)
# Nature-family journals all START with "Nature" (Nature, Nature Methods, Nature
# Machine Intelligence, …). Anchor to the string start so a venue that merely
# contains the common word "nature" (e.g. the Springer journal "Human Nature")
# isn't mis-promoted to flagship.
_VENUE_NATURE = re.compile(r"^\s*nature\b", re.IGNORECASE)
# Any other peer-reviewed journal / proceedings — above neutral, below flagship:
_VENUE_PEER_REVIEWED = re.compile(
    r"\b(ieee|acm|siam|springer|elsevier|wiley|transactions|journal|"
    r"proceedings|conference|symposium|workshop)\b",
    re.IGNORECASE,
)


def extract_citations(report_md: str) -> list[str]:
    """Distinct citation tokens that appear in the report, in sorted order."""
    return sorted({m.group(1) for m in _CITE.finditer(report_md)})


def resolve_citations(report_md: str, retrieved: list[dict], extra_ids=None) -> dict:
    """
    Check the report's citations against everything the swarm actually retrieved.

    `retrieved` is the source list shown to the synthesizer; `extra_ids` is the
    full set of source ids the swarm pulled this run (every finding's sources +
    full-text reads), so a real citation isn't flagged just because it didn't make
    the displayed shortlist. Returns {cited, resolved, unresolved}; `unresolved`
    are references the swarm never pulled — treat them as suspect.
    """
    have = {_norm_id(s["source_id"]) for s in retrieved}
    if extra_ids:
        have |= {_norm_id(i) for i in extra_ids}
    cited = extract_citations(report_md)
    resolved = [c for c in cited if _norm_id(c) in have]
    unresolved = [c for c in cited if _norm_id(c) not in have]
    return {"cited": cited, "resolved": resolved, "unresolved": unresolved}


def venue_tier(venue: str | None) -> float:
    """
    Map a free-form venue string to a prestige score in [0, 1].

    Recognized flagship venues score 1.0; any other peer-reviewed journal /
    proceedings 0.7; unknown venues and preprints (arXiv, local corpus, empty)
    stay at the neutral default, so they're neither rewarded nor penalized
    relative to the prior venue-blind ranking.
    """
    if not venue:
        return _VENUE_NEUTRAL
    if _VENUE_TOP.search(venue) or _VENUE_NATURE.match(venue):
        return 1.0
    if _VENUE_PEER_REVIEWED.search(venue):
        return 0.7
    return _VENUE_NEUTRAL


def validation_score(
    citation_count: int | None,
    year: int | None,
    similarity: float,
    venue: str | None = None,
) -> float:
    """
    Blend relevance + community validation + recency + venue prestige into one
    0..1 score.

      0.55 * semantic similarity   (is it on-topic?)
      0.25 * log-scaled citations  (has the field validated it by citing it?)
      0.10 * recency               (is it current?)
      0.10 * venue prestige        (was it peer-reviewed somewhere selective?)

    `venue` is optional and defaults to the neutral tier, so callers that don't
    pass it get the same relevance/citation/recency ordering, only re-weighted.
    """
    sim = max(0.0, min(1.0, similarity))
    # max(0, …) guards malformed/negative provider counts — math.log1p(<-1) raises.
    cites = math.log1p(max(0, citation_count or 0)) / math.log1p(_CITATION_SATURATION)
    cites = max(0.0, min(1.0, cites))
    recency = 1.0 if not year else max(0.0, min(1.0, 1 - (CURRENT_YEAR - year) / 50))
    prestige = venue_tier(venue)
    return 0.55 * sim + 0.25 * cites + 0.10 * recency + 0.10 * prestige


def rank(scored, top_k: int | None = None) -> list:
    """
    Sort `store.ScoredSource`s by validation_score (relevance × citations ×
    recency × venue), best first. Returns the same objects, ordered (optionally
    capped).
    """
    ordered = sorted(
        scored,
        key=lambda ss: validation_score(
            ss.source.citation_count, ss.source.year, ss.similarity, ss.source.venue
        ),
        reverse=True,
    )
    return ordered[:top_k] if top_k else ordered
