"""
The `search_literature` tool layer: retrieve → cache → rank.

This is the thin façade the worker calls. Each search:
  1. pulls fresh results from the providers (arXiv + OpenAlex + Semantic Scholar),
  2. upserts them into the local vector library (embedded once, de-duplicated,
     persisted across runs),
  3. re-ranks the accumulated, on-topic corpus by validation score
     (relevance × citation count × recency) and returns the best.

So a worker benefits from everything every other worker — and every prior run —
has already retrieved, while still preferring well-cited, current references.
With no library (or empty), it falls back to the freshly-fetched results.

`Source` is re-exported from sources.py so existing callers keep importing it
from here.

Called by: worker.py (tool dispatch).
"""

from __future__ import annotations

from . import sources, validate
from .sources import Source  # re-export for callers

DEFAULT_MAX_RESULTS = 5


def search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    offline: bool = False,
    library=None,
) -> list[Source]:
    """Retrieve, cache into the library, and return the best-validated sources."""
    fresh = sources.search_providers(query, k=max_results, offline=offline)
    if library is not None and fresh:
        library.upsert(fresh)

    if library is not None and library.count():
        scored = library.search(query, k=max_results * 3)
        ranked = validate.rank(scored, top_k=max_results)
        return [ss.source for ss in ranked]
    return fresh[:max_results]


def format_for_tool(found: list[Source]) -> str:
    """Render search results (with validation signals) as the tool_result string."""
    if not found:
        return "No sources found (search returned nothing or the lookups failed)."
    lines = []
    for s in found:
        cites = f"{s.citation_count} cites" if s.citation_count is not None else "cites n/a"
        venue = s.venue or s.provider
        lines.append(f"{s.source_id} [{cites} · {venue} · {s.year or '—'}] {s.title} ({s.authors})")
        lines.append(f"  {s.summary[:240]}")
    return "\n".join(lines)
