"""
Full-text reading: the `read_source` tool's engine.

Workers otherwise ground claims on abstracts/snippets only — the weakness every
one of the four studied repos calls out (Alibaba/DeepResearch's NestBrowse
"visit", dzhng & gpt-researcher's full-text scraping). `fetch` pulls the actual
article text for a source id: arXiv HTML via ar5iv; for a DOI, its best legal
open-access copy via Unpaywall (optionally structured through a self-hosted
GROBID service); else the source's URL. It strips the result to plain text with
the stdlib (no scraping dependency, honoring the keyless ethos) and returns it
for the worker to read.

It also returns the sha256 of exactly what was read, so the worker can record
*proof of what it read* in the signed evidence — without bloating the ledger
with the full text. Network failures degrade to the cached abstract and never
raise (mirroring sources.py discipline). Offline / --mock returns a deterministic
fixture body, so reading works with no network.

Called by: worker.py (read_source dispatch).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from html.parser import HTMLParser

from . import sources  # reuse the stdlib HTTP getter

MAX_CHARS = 12000  # cap on returned text, keeps worker context bounded
_AR5IV = "https://ar5iv.labs.arxiv.org/html/"
_ARXIV_ABS = "https://arxiv.org/abs/"
# Unpaywall resolves a DOI to its best legal open-access copy (free, email-keyed) so
# non-arXiv papers become readable in full instead of abstract-only.
_UNPAYWALL = "https://api.unpaywall.org/v2/"
_DOI_RE = re.compile(r"10\.\d{4,9}/\S+")
# Optional self-hosted GROBID service turns an OA PDF into structured text. Off unless
# the operator points at one — no dependency, no default network to a third party.
_GROBID_ENV = "RESEARCH_AGENT_GROBID_URL"  # e.g. http://localhost:8070


class _TextExtractor(HTMLParser):
    """Collect visible text, skipping script/style/noscript."""

    _SKIP = {"script", "style", "noscript", "head"}

    def __init__(self):
        """Initialize the HTML-to-text parser state."""
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag, attrs):
        """Track entering a skipped element (script/style/head/...)."""
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        """Track leaving a skipped element."""
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        """Collect text that falls outside skipped elements."""
        if self._skip_depth == 0 and data.strip():
            self._chunks.append(data)

    def text(self) -> str:
        """The accumulated, whitespace-collapsed plain text."""
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


def strip_html(html: str) -> str:
    """Return readable plain text from an HTML document."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        # An unclosed script/style/head tag would leave us permanently skipping,
        # silently dropping the article body — fall back rather than return garbage.
        if parser._skip_depth > 0:
            raise ValueError("unbalanced skip tag")
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)  # crude fallback
    return parser.text()


# Deterministic full-text bodies for offline / --mock (keyed by source id).
_OFFLINE_FULLTEXT = {
    "arXiv:2308.00001": (
        "Provenance in autonomous research systems. We survey tamper-evident logging, "
        "hash-chained ledgers, and reproducibility guarantees for agent-driven discovery. "
        "Signed, content-addressed records bind each claim to the evidence that produced it; "
        "external anchoring closes the key-holder gap. (offline fixture full text)"
    ),
    "openalex:W4300000001": (
        "Symbolic verification of mathematical conjectures. Computer-algebra systems screen "
        "conjectures numerically and symbolically before a formal proof is attempted, cheaply "
        "ruling out false starts and surfacing counterexamples. (offline fixture full text)"
    ),
    "S2:offline0003": (
        "Citation-grounded synthesis for research agents. Binding every generated claim to a "
        "retrieved, validated reference reduces hallucinated citations and makes reports "
        "auditable against their sources. (offline fixture full text)"
    ),
}


def _result(source_id: str, text: str, ok: bool) -> dict:
    """Assemble a read result: capped text plus a sha256 of exactly what was read."""
    text = text[:MAX_CHARS]
    return {
        "source_id": source_id,
        "text": text,
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ok": ok,
    }


# --- open-access resolution (Unpaywall + optional GROBID) ----------------


def _doi_of(source_id: str, url: str) -> str | None:
    """Recover a DOI from a `doi:` source id or a doi.org URL, else None."""
    if source_id.startswith("doi:"):
        return source_id.split(":", 1)[1] or None
    m = _DOI_RE.search(url or "")
    return m.group(0).rstrip(".,;)/") if m else None


def unpaywall_oa(doi: str) -> tuple[str | None, str | None]:
    """
    Best open-access (pdf_url, html_url) for a DOI via Unpaywall, or (None, None).

    Free and keyless beyond the polite-pool email. Fails open on any error so a
    missing/closed record never breaks reading — the caller falls back to the
    landing URL and then the cached abstract.
    """
    try:
        data = json.loads(
            sources._get(f"{_UNPAYWALL}{doi}?email={sources.CONTACT_EMAIL}", timeout=15)
        )
    except Exception:
        return None, None
    loc = data.get("best_oa_location") or {}
    return loc.get("url_for_pdf"), loc.get("url")


def _tei_text(tei: str) -> str:
    """Plain body text from GROBID TEI-XML: keep <text>…</text>, drop the header."""
    m = re.search(r"<text\b.*?</text>", tei, re.DOTALL)
    return strip_html(m.group(0) if m else tei)


def grobid_fulltext(pdf: bytes) -> str | None:
    """
    Structured full text from a PDF via a self-hosted GROBID service.

    Enabled only when RESEARCH_AGENT_GROBID_URL points at a GROBID instance;
    returns None otherwise or on any failure (optional, best-effort add-on).
    """
    base = os.environ.get(_GROBID_ENV, "").rstrip("/")
    if not base or not pdf:
        return None
    boundary = "----researchPipelineGrobid"
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="input"; '
            f'filename="paper.pdf"\r\nContent-Type: application/pdf\r\n\r\n'
        ).encode()
        + pdf
        + f"\r\n--{boundary}--\r\n".encode()
    )
    try:
        req = urllib.request.Request(
            f"{base}/api/processFulltextDocument",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            tei = resp.read().decode("utf-8", "replace")
    except Exception:
        return None
    text = _tei_text(tei)
    return text if len(text) > 200 else None


def fetch(source_id: str, offline: bool = False, fallback_summary: str = "", url: str = "") -> dict:
    """
    Return the readable full text for a source id (capped to MAX_CHARS) plus a
    sha256 of exactly what was read. Degrades to `fallback_summary` on any
    failure; offline returns a deterministic fixture body.
    """
    if offline:
        body = (
            _OFFLINE_FULLTEXT.get(source_id)
            or fallback_summary
            or f"(no offline full text for {source_id})"
        )
        return _result(source_id, body, ok=source_id in _OFFLINE_FULLTEXT)

    candidates = []
    if source_id.startswith("arXiv:"):
        arxiv_id = re.sub(r"v\d+$", "", source_id.split(":", 1)[1])
        candidates = [f"{_AR5IV}{arxiv_id}", f"{_ARXIV_ABS}{arxiv_id}"]
    else:
        doi = _doi_of(source_id, url)
        if doi:
            pdf_url, html_url = unpaywall_oa(doi)
            # GROBID (if configured) on the OA PDF is the richest text for a
            # non-arXiv paper; try it before HTML scraping.
            if pdf_url and os.environ.get(_GROBID_ENV):
                try:
                    text = grobid_fulltext(sources._get(pdf_url, timeout=30))
                    if text:
                        return _result(source_id, text, ok=True)
                except Exception:
                    pass
            candidates = [c for c in (html_url, url) if c]
        elif url:
            candidates = [url]

    for candidate in candidates:
        try:
            html = sources._get(candidate, timeout=20).decode("utf-8", "replace")
            text = strip_html(html)
            if len(text) > 200:  # got a real page, not an error stub
                return _result(source_id, text, ok=True)
        except Exception:
            continue

    return _result(
        source_id,
        fallback_summary or f"(full text unavailable for {source_id})",
        ok=False,
    )
