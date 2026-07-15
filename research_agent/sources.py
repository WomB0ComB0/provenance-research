"""
Unified multi-provider literature retrieval.

arXiv + OpenAlex + Semantic Scholar, normalized into one `Source` carrying
validation signals — citation count, venue, year — so the swarm can prefer
well-cited, real references over the model's memory. stdlib only (urllib + json
+ xml); keyless except an optional `S2_API_KEY` for higher Semantic Scholar
rate limits. Network failures degrade to [] per provider, never raising.

Results are merged and de-duplicated across providers by DOI (then normalized
title), keeping the richest record and the highest citation count.

Called by: store.py (the `Source` type), literature.py (`search_providers`).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

TIMEOUT = 15  # seconds, per provider
_ARXIV = "http://export.arxiv.org/api/query"
_OPENALEX = "https://api.openalex.org/works"
_S2 = "https://api.semanticscholar.org/graph/v1/paper/search"
_ATOM = "{http://www.w3.org/2005/Atom}"
# Contact for the OpenAlex "polite pool" + the User-Agent, overridable via env. A real
# address gets faster, more reliable OpenAlex rate limits (and is courteous to every provider).
CONTACT_EMAIL = os.environ.get("RESEARCH_AGENT_CONTACT_EMAIL", "research-pipeline@example.com")
_UA = {"User-Agent": f"research-pipeline/0.2 (mailto:{CONTACT_EMAIL})"}

DEFAULT_PROVIDERS = ("arxiv", "openalex", "semantic_scholar")

# Env flag set by the CLIs and read here to force real-offline retrieval (cached library
# only, no provider network). Named once so the setter and reader can't drift apart.
ENV_OFFLINE = "RESEARCH_AGENT_OFFLINE"


@dataclass(frozen=True)
class Source:
    """A citable reference, normalized across providers."""

    source_id: str  # "arXiv:2401.01234" | "doi:10.x/y" | "openalex:Wxxx" | "S2:xxx"
    title: str
    authors: str
    year: int | None
    url: str
    provider: str  # "arxiv" | "openalex" | "semantic_scholar"
    citation_count: int | None
    venue: str
    summary: str
    doi: str | None = None

    def cite(self) -> str:
        """One-line, human-readable citation string for this source."""
        yr = f" ({self.year})" if self.year else ""
        cc = f" — {self.citation_count} citations" if self.citation_count is not None else ""
        venue = f" · {self.venue}" if self.venue else ""
        return f"[{self.source_id}] {self.title} — {self.authors}{yr}{venue}{cc}. {self.url}"

    def to_dict(self) -> dict:
        """Serialize this Source to a plain JSON-ready dict."""
        return {
            "source_id": self.source_id,
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "url": self.url,
            "provider": self.provider,
            "citation_count": self.citation_count,
            "venue": self.venue,
            "summary": self.summary[:600],
            "doi": self.doi,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Source:
        """Build a Source from a dict (inverse of to_dict)."""
        return cls(
            source_id=d["source_id"],
            title=d["title"],
            authors=d["authors"],
            year=d.get("year"),
            url=d.get("url", ""),
            provider=d.get("provider", "?"),
            citation_count=d.get("citation_count"),
            venue=d.get("venue", ""),
            summary=d.get("summary", ""),
            doi=d.get("doi"),
        )


# --- http + text helpers ------------------------------------------------


def _get(url: str, headers: dict | None = None, timeout: int = TIMEOUT) -> bytes:
    """HTTP GET with a timeout, returning the raw bytes."""
    req = urllib.request.Request(url, headers={**_UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


_S2_MAX_TRIES = 3  # S2's /search endpoint 429s under load even for keyed callers
_S2_MAX_BACKOFF = 5.0  # cap the per-retry wait so a run never stalls on S2 throttle


def _get_s2(url: str, headers: dict) -> bytes:
    """
    GET against Semantic Scholar with bounded retries on HTTP 429.

    The relevance-search endpoint is aggressively throttled globally, so a single
    request often 429s even with a valid key. Retry a couple of times, honoring
    `Retry-After` when present (capped), so a transient throttle doesn't silently
    drop S2 from the merge. Non-429 errors and the final 429 propagate to the
    caller's per-provider degrade-to-[].
    """
    delay = 1.0
    for attempt in range(_S2_MAX_TRIES):
        try:
            return _get(url, headers=headers)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == _S2_MAX_TRIES - 1:
                raise
            hinted = (exc.headers.get("Retry-After") or "").strip()
            wait = float(hinted) if hinted.isdigit() else delay
            time.sleep(min(wait, _S2_MAX_BACKOFF))
            delay *= 2
    raise RuntimeError("unreachable")  # pragma: no cover


def _clean(text: str | None) -> str:
    """Collapse whitespace and strip a text field."""
    return " ".join((text or "").split())


def _authors(names: list[str]) -> str:
    """Join a list of author names into a display string."""
    names = [n for n in (_clean(n) for n in names) if n]
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "") if names else "unknown"


def _norm_title(title: str) -> str:
    """Normalize a title for de-duplication (lowercase, alphanumeric runs)."""
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _deinvert(inverted: dict | None) -> str:
    """Rebuild an abstract from OpenAlex's inverted index {word: [positions]}."""
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        positions.extend((i, word) for i in idxs)
    positions.sort()
    return " ".join(word for _, word in positions)


# --- providers ----------------------------------------------------------


def search_arxiv(query: str, k: int) -> list[Source]:
    """Query arXiv and return up to k normalized Sources."""
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": k,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    feed = ET.fromstring(_get(f"{_ARXIV}?{params}"))
    out = []
    for e in feed.findall(f"{_ATOM}entry"):
        raw_id = (e.findtext(f"{_ATOM}id") or "").strip()
        num = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id
        names = [
            n.text or "" for a in e.findall(f"{_ATOM}author") for n in a.findall(f"{_ATOM}name")
        ]
        published = (e.findtext(f"{_ATOM}published") or "")[:4]
        out.append(
            Source(
                source_id=f"arXiv:{num}",
                title=_clean(e.findtext(f"{_ATOM}title")),
                authors=_authors(names),
                year=int(published) if published.isdigit() else None,
                url=raw_id or "https://arxiv.org",
                provider="arxiv",
                citation_count=None,
                venue="arXiv",
                summary=_clean(e.findtext(f"{_ATOM}summary")),
                doi=None,
            )
        )
    return out


def search_openalex(query: str, k: int) -> list[Source]:
    """Query OpenAlex (abstracts de-inverted) and return up to k Sources."""
    params = urllib.parse.urlencode({"search": query, "per_page": k, "mailto": CONTACT_EMAIL})
    data = json.loads(_get(f"{_OPENALEX}?{params}"))
    out = []
    for w in data.get("results", []):
        oid = (w.get("id") or "").rsplit("/", 1)[-1]
        doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
        names = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author")]
        venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
        out.append(
            Source(
                source_id=f"openalex:{oid}",
                title=_clean(w.get("display_name") or "untitled"),
                authors=_authors(names),
                year=w.get("publication_year"),
                url=w.get("id") or (f"https://doi.org/{doi}" if doi else ""),
                provider="openalex",
                citation_count=w.get("cited_by_count"),
                venue=_clean(venue),
                summary=_deinvert(w.get("abstract_inverted_index")),
                doi=doi,
            )
        )
    return out


def search_semantic_scholar(query: str, k: int) -> list[Source]:
    """Query Semantic Scholar and return up to k Sources."""
    fields = "title,abstract,year,authors,citationCount,venue,externalIds,url,tldr"
    params = urllib.parse.urlencode({"query": query, "limit": k, "fields": fields})
    headers = {}
    if os.environ.get("S2_API_KEY"):
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    data = json.loads(_get_s2(f"{_S2}?{params}", headers=headers))
    out = []
    for p in data.get("data") or []:
        ext = p.get("externalIds") or {}
        doi, arx = ext.get("DOI"), ext.get("ArXiv")
        sid = f"arXiv:{arx}" if arx else (f"doi:{doi}" if doi else f"S2:{p.get('paperId')}")
        names = [a.get("name", "") for a in (p.get("authors") or [])]
        tldr = (p.get("tldr") or {}).get("text")
        out.append(
            Source(
                source_id=sid,
                title=_clean(p.get("title") or "untitled"),
                authors=_authors(names),
                year=p.get("year"),
                url=p.get("url") or "",
                provider="semantic_scholar",
                citation_count=p.get("citationCount"),
                venue=_clean(p.get("venue") or ""),
                summary=tldr or _clean(p.get("abstract")),
                doi=doi,
            )
        )
    return out


_PROVIDERS = {
    "arxiv": search_arxiv,
    "openalex": search_openalex,
    "semantic_scholar": search_semantic_scholar,
}

# Canned multi-provider results for offline / --mock (no network).
_OFFLINE_FIXTURE = [
    Source(
        "arXiv:2308.00001",
        "A Survey of Provenance in Autonomous Research Systems",
        "A. Researcher et al.",
        2023,
        "https://arxiv.org/abs/2308.00001",
        "arxiv",
        None,
        "arXiv",
        "(offline) Tamper-evident logging and reproducibility for agent-driven discovery.",
        None,
    ),
    Source(
        "openalex:W4300000001",
        "Symbolic Verification of Mathematical Conjectures",
        "B. Theorist, C. Prover",
        2024,
        "https://openalex.org/W4300000001",
        "openalex",
        42,
        "J. Symbolic Comput.",
        "(offline) CAS-based screening of conjectures before formal proof.",
        "10.1000/offline.2024",
    ),
    Source(
        "S2:offline0003",
        "Citation-Grounded Synthesis for Research Agents",
        "D. Synth et al.",
        2025,
        "https://semanticscholar.org/paper/offline0003",
        "semantic_scholar",
        7,
        "NeurIPS",
        "(offline) Binding generated claims to retrieved, validated references.",
        None,
    ),
]


# --- merge + dedupe -----------------------------------------------------


def _merge(a: Source, b: Source) -> Source:
    """Merge two records of the same work, preferring the richer fields."""
    counts = [c for c in (a.citation_count, b.citation_count) if c is not None]
    sid = (
        a.source_id
        if a.source_id.startswith("arXiv:")
        else (b.source_id if b.source_id.startswith("arXiv:") else a.source_id)
    )
    return replace(
        a,
        source_id=sid,
        citation_count=max(counts) if counts else None,
        summary=a.summary if len(a.summary) >= len(b.summary) else b.summary,
        venue=a.venue or b.venue,
        year=a.year or b.year,
        doi=a.doi or b.doi,
    )


def _dedupe(srcs: list[Source]) -> list[Source]:
    """De-duplicate Sources by DOI, falling back to normalized title."""
    by_key: dict[str, Source] = {}
    order: list[str] = []
    for s in srcs:
        key = (s.doi or "").lower() or _norm_title(s.title)
        if key not in by_key:
            by_key[key] = s
            order.append(key)
        else:
            by_key[key] = _merge(by_key[key], s)
    return [by_key[k] for k in order]


def search_providers(query: str, k: int = 5, offline: bool = False, providers=None) -> list[Source]:
    """Fan out across providers, merge, de-duplicate. Each provider degrades to []."""
    if offline:
        return _OFFLINE_FIXTURE[: max(1, k)]
    if os.environ.get(ENV_OFFLINE) == "1":
        return []  # real offline: no provider network -> retrieval falls back to the cached library
    collected: list[Source] = []
    for name in providers or DEFAULT_PROVIDERS:
        fn = _PROVIDERS.get(name)
        if not fn:
            continue
        try:
            collected.extend(fn(query, k))
        except Exception:  # network/parse/ratelimit — non-fatal, try the next provider
            continue
    return _dedupe(collected)
