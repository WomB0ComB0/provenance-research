"""
Document assembly: stitch sections into a LaTeX paper with a real bibliography.

Turns the per-section drafts + the run's retrieved sources into a compilable
LaTeX project: a main.tex (preamble, title, abstract, sections, bibliography) and
a refs.bib whose keys match the \\cite{key} calls the writers emitted. Optionally
compiles to PDF if a LaTeX toolchain is present — otherwise it leaves a clean
.tex/.bib for post-production (e.g. Overleaf or a coding agent).

Pure string builders plus one optional subprocess (compile_pdf). The cite-key
function is the single source of truth shared with writer.py so citations and the
bibliography always agree.

Called by: paper.py (assemble), writer.py (citekey).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

_NONWORD = re.compile(r"[^A-Za-z0-9]+")
# Text-mode escapes for a run of non-math BibTeX text. Applied in a single pass
# (dict lookup per source char) so the braces/backslashes the replacements
# introduce are emitted verbatim and never re-escaped. "$" is handled by
# _bib_escape itself, which decides whether it delimits math.
_TEXT_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def citekey(source: dict) -> str:
    """Deterministic, BibTeX-safe key for a source (shared by writer + bib)."""
    return _NONWORD.sub("", source.get("source_id", "")) or "ref"


def _escape_text(text: str) -> str:
    """Escape one run of literal (non-math) text for a BibTeX field."""
    return "".join(_TEXT_SPECIALS.get(ch, ch) for ch in text)


def _bib_escape(text: str) -> str:
    """Escape a BibTeX field value while keeping balanced inline math intact.

    Source titles routinely carry LaTeX math (e.g. ``$\\zeta(s)$``). Escaping the
    ``$`` delimiters — the old per-char behaviour — stranded commands like
    ``\\zeta`` in text mode and broke the build with "Missing $ inserted". We keep
    balanced ``$...$`` spans verbatim and escape only the surrounding text; when
    the ``$`` are unbalanced (so they cannot be math) we escape everything,
    ``$`` included, so the document always compiles.
    """
    text = text or ""
    if "$" in text and text.count("$") % 2 == 0:
        # split() alternates text / math / text / math / ...; keep odd parts as math
        return "".join(
            f"${part}$" if i % 2 else _escape_text(part) for i, part in enumerate(text.split("$"))
        )
    return _escape_text(text).replace("$", r"\$")


def bib_entry(source: dict) -> str:
    """One @misc BibTeX entry; the `note` preserves the canonical source id."""
    key = citekey(source)
    fields = [
        ("title", _bib_escape(source.get("title", "Untitled"))),
        ("author", _bib_escape(source.get("authors", "Unknown"))),
        ("year", str(source.get("year") or "")),
        ("howpublished", f"\\url{{{source.get('url', '')}}}"),
        ("note", _bib_escape(source.get("source_id", ""))),
    ]
    body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields if value)
    return f"@misc{{{key},\n{body}\n}}"


def write_bib(sources: list[dict]) -> str:
    """Full refs.bib content, de-duplicated by cite key."""
    seen, entries = set(), []
    for s in sources:
        key = citekey(s)
        if key in seen:
            continue
        seen.add(key)
        entries.append(bib_entry(s))
    return "\n\n".join(entries) + "\n"


# --- citation canonicalization: dedupe cross-provider dups, repair/strip \cite keys ---

_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})")
_KEY_LEN_SLACK = 2  # max inserted chars a mangled key may differ by and still match


def _norm_title(title: str) -> str:
    """Normalize a title for de-duplication (lowercase, alphanumeric runs)."""
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _norm_key(key: str) -> str:
    """Lowercased, alphanumeric-only form of a cite key for fuzzy comparison."""
    return _NONWORD.sub("", key or "").lower()


def _source_identity(source: dict) -> str:
    """A cross-provider identity for a source: DOI, else arXiv id, else title."""
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", (source.get("doi") or "").strip().lower())
    if doi:
        return "doi:" + doi
    m = _ARXIV_ID.search(source.get("source_id") or "")
    if m:
        return "arxiv:" + m.group(1)
    title = _norm_title(source.get("title", ""))
    return "title:" + title if title else "sid:" + (source.get("source_id") or "")


def dedupe_sources(sources: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Merge sources that are the same paper harvested under different provider ids
    (same DOI, else arXiv id, else normalized title), keeping the richest record
    (most citations). Returns (deduped, remap) where `remap` sends each dropped
    source's cite key to the surviving canonical key, so \\cite calls can be rewritten
    to agree and the same paper is never listed twice.
    """
    best: dict[str, dict] = {}
    order: list[str] = []
    for s in sources:
        ident = _source_identity(s)
        if ident not in best:
            best[ident] = s
            order.append(ident)
        elif (s.get("citation_count") or 0) > (best[ident].get("citation_count") or 0):
            best[ident] = s
    deduped = [best[i] for i in order]
    canon_key = {i: citekey(best[i]) for i in order}
    remap = {}
    for s in sources:
        k, ck = citekey(s), canon_key[_source_identity(s)]
        if k != ck:
            remap[k] = ck
    return deduped, remap


def _is_subsequence(a: str, b: str) -> bool:
    """True if every character of `a` appears in `b` in order."""
    it = iter(b)
    return all(ch in it for ch in a)


def repair_key(bad_key: str, valid_keys) -> str | None:
    """Recover a mangled \\cite key (e.g. a dropped digit) by matching it to a UNIQUE
    retrieved key. Conservative: an exact normalized match wins outright; otherwise
    the normalized keys must be within a couple of inserted characters (subsequence),
    and there must be exactly one candidate — so a real-but-miskeyed source is
    recovered without risking a citation to the wrong paper. Returns None if no unique
    safe match exists (the caller then drops the citation).
    """
    nb = _norm_key(bad_key)
    if not nb:
        return None
    candidates = []
    for v in valid_keys:
        nv = _norm_key(v)
        if nb == nv:
            return v
        lo, hi = sorted((nb, nv), key=len)
        if len(hi) - len(lo) <= _KEY_LEN_SLACK and _is_subsequence(lo, hi):
            candidates.append(v)
    return candidates[0] if len(candidates) == 1 else None


def rewrite_citations(tex: str, resolve: dict) -> str:
    """Rewrite every \\cite{...}: map each key through `resolve` (a missing key is
    kept as-is; a value of None drops that key). Dedupes keys within one \\cite and
    removes the \\cite{} entirely when nothing survives — so no dangling reference
    reaches the PDF.
    """

    def _sub(match):
        out: list[str] = []
        for key in (part.strip() for part in match.group(1).split(",")):
            replacement = resolve.get(key, key)
            if replacement and replacement not in out:
                out.append(replacement)
        return f"\\cite{{{','.join(out)}}}" if out else ""

    return re.sub(r"\\cite\{([^}]+)\}", _sub, tex)


_PREAMBLE = r"""\documentclass[11pt]{article}
% Engine-agnostic Unicode: compiles under XeLaTeX/LuaLaTeX (native UTF-8, e.g. tectonic)
% and pdflatex (Overleaf default) via inputenc/fontenc for common accented-Latin names.
\usepackage{iftex}
\ifPDFTeX
  \usepackage[T1]{fontenc}
  \usepackage[utf8]{inputenc}
\else
  \usepackage{fontspec}
\fi
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage[hidelinks]{hyperref}
\newtheorem{theorem}{Theorem}
\newtheorem{lemma}{Lemma}
\newtheorem{corollary}{Corollary}
\newtheorem{proposition}{Proposition}
\newtheorem{conjecture}{Conjecture}
\newtheorem{claim}{Claim}
\theoremstyle{definition}
\newtheorem{definition}{Definition}
\theoremstyle{remark}
\newtheorem{remark}{Remark}
\newtheorem{example}{Example}
"""


# Model tool-call serialization (e.g. <parameter name="...">) occasionally leaks into a
# returned field value; everything from the first such tag onward is leaked, so truncate
# there before it reaches the LaTeX (the paper-19 Opus compile break).
_TOOL_ARTIFACT = re.compile(r"</?(?:antml:)?(?:parameter|invoke|function_calls?)\b[^>]*>")


def _strip_tool_artifacts(text: str) -> str:
    """Truncate a field at the first leaked tool-call tag (keeps the clean leading prose)."""
    m = _TOOL_ARTIFACT.search(text or "")
    return text[: m.start()].rstrip() if m else (text or "")


def assemble_latex(
    title: str, abstract: str, sections: list[str], author: str = "Research Swarm"
) -> str:
    """Build the complete main.tex from section LaTeX bodies."""
    title = _strip_tool_artifacts(title)
    abstract = _strip_tool_artifacts(abstract)
    sections = [_strip_tool_artifacts(s) for s in sections]
    body = "\n\n".join(sections)
    return (
        _PREAMBLE
        + f"\n\\title{{{title}}}\n\\author{{{author}}}\n\\date{{\\today}}\n\n"
        + "\\begin{document}\n\\maketitle\n\n"
        + f"\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}\n\n"
        + body
        + "\n\n\\bibliographystyle{plain}\n\\bibliography{refs}\n\n"
        + "\\end{document}\n"
    )


# Binaries the pipeline shells out to may live outside the subprocess PATH (Homebrew/
# linuxbrew, cargo) — search these too so a working tectonic isn't reported missing.
_EXTRA_BIN_DIRS = [
    "/home/linuxbrew/.linuxbrew/bin",
    "/opt/homebrew/bin",
    "/usr/local/bin",
    os.path.expanduser("~/.cargo/bin"),
]


def _which(name: str) -> str | None:
    """Locate an executable on PATH, or in common non-PATH install dirs (brew, cargo)."""
    found = shutil.which(name)
    if found:
        return found
    for d in _EXTRA_BIN_DIRS:
        candidate = os.path.join(d, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def compile_pdf(workdir, main: str = "main.tex") -> str:
    """
    Compile main.tex → PDF in `workdir`. Returns a status:
      "compiled"     a PDF was produced
      "no-toolchain" no tectonic / latexmk / pdflatex found (PATH or brew/cargo dirs)
      "failed"       a toolchain ran but produced no PDF (e.g. broken TeX install)
    Always non-fatal — the .tex/.bib remain on disk for post-production either way.
    """
    workdir = Path(workdir)
    stem = main[:-4]
    # Engine preference: tectonic is self-contained — no system TeX / global format
    # file (exactly the half-installed-distro failure mode); then latexmk; then a
    # manual pdflatex+bibtex sequence. Each path resolves \cite and cross-references.
    # _which also searches brew/cargo dirs, so a tectonic off the subprocess PATH counts.
    if tectonic := _which("tectonic"):
        runs = [[tectonic, "--keep-logs", main]]  # --synctex is boolean here; no "=0"
    elif latexmk := _which("latexmk"):
        runs = [[latexmk, "-pdf", "-interaction=nonstopmode", "-halt-on-error", main]]
    elif pdflatex := _which("pdflatex"):
        pdf = [pdflatex, "-interaction=nonstopmode", "-halt-on-error", main]
        runs = [
            pdf,
            [_which("bibtex") or "bibtex", stem],
            pdf,
            pdf,
        ]  # resolve \cite via bibtex
    else:
        return "no-toolchain"
    last = None
    try:
        for run in runs:
            last = subprocess.run(
                run,
                cwd=str(workdir),
                capture_output=True,
                timeout=300,
                check=False,
                text=True,
            )
    except (subprocess.TimeoutExpired, OSError):
        return "failed"
    if (workdir / f"{stem}.pdf").exists():
        return "compiled"
    # Surface the toolchain's own diagnostics instead of swallowing them.
    if last is not None:
        (workdir / "COMPILE_ERRORS.log").write_text(
            (last.stdout or "") + "\n--- stderr ---\n" + (last.stderr or "")
        )
    return "failed"
