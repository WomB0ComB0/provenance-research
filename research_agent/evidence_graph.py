"""
Deterministic contradiction / corroboration graph over an assembled paper.

The LLM cross-check (crosscheck.py) reads for consistency but can be fooled by fluent prose.
This pass cannot: it extracts numeric-magnitude claims and their referents from the text,
builds a small graph — magnitude *mentions* are nodes, a shared (non-generic) referent word
is an edge — and flags any referent that carries DIVERGENT values (the "five counterexample
magnitudes" failure) or is asserted both *proven* and *open* (the §2.6-vs-§5.5 conflict).

Pure and deterministic: no model, no network, so it belongs with the trust guards and its
verdict can't drift with phrasing. It catches DISAGREEMENTS between claims in the document;
it cannot catch a lone confident falsehood (an inverted theorem with nothing to contradict
it) — that still needs claim-vs-source entailment or a human.

Precision over recall: math referents are often symbols ($M(x)$, $\\rho$) that strip away,
leaving only the prose around a number to match on. To avoid crying wolf on connective
scaffolding, a generous generic-word list and a cap on how many magnitudes one referent may
span (_MAX_DISTINCT_VALUES) filter the candidates — at the cost of missing referents that
live only in stripped notation. A flagged conflict is worth a human look; silence is not a
proof of consistency.

Called by: paper.py (assemble); runnable as `python -m research_agent.evidence_graph FILE`.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Numeric-magnitude expressions, most specific first so scientific notation and exp(...) win
# over the bare power / decimal they contain.
_VALUE_RE = re.compile(
    r"-?\d+(?:\.\d+)?\s*(?:\\times|\\cdot)\s*10\s*\^\s*\{[^{}]*\}"  # 3.21 \times 10^{10}
    r"|-?\d+(?:\.\d+)?\s*(?:\\times|\\cdot)\s*10\s*\^\s*-?\d+"  # 3.21 \times 10^10
    r"|\\?exp\s*\([^()]*\)"  # exp(...)
    r"|10\s*\^\s*\{(?:[^{}]|\{[^{}]*\})*\}"  # 10^{...} (one nesting level -> 10^{10^{30}})
    r"|10\s*\^\s*-?\d+"  # 10^30
    r"|-?\d+\.\d+"  # decimals: 1.06, -1.009, 0.57
)

_WORD_RE = re.compile(r"[A-Za-z]{4,}")

# Generic English + paper/math scaffolding words that must not act as a referent.
_STOPWORD_TEXT = """the that this these those with from into over under between which where when what
    have been being will would should could there their they them then than thus hence also
    such only same both each more most other some over under above below about paper section
    theorem lemma corollary proof result results bound bounds value values number numbers
    function functions conjecture conjectures formula formulas equation equations figure table
    using given follows shown define defined denote holds case cases term terms order form
    forms known unknown recent classical general precise explicit implicit above
    approx approximately estimate estimates estimated computation computations computed
    actual direct further improved available near around roughly respectively obtained
    satisfies following consistent found confirmed attained arising against beyond before
    arxiv doi cite computational distribution free constant
    prove proven proved proves proving open holds hold shown show establish established
    hypothesis statement claim asserted assert true false remains remain unproved unproven
    analytic numerical central studied observe observed note noting reaching maximum minimum
    since still even first second third while whereas whether although though within without
    across along toward towards overall together versus rather quite very much many few
    slowly quickly rapidly roughly comfortably likewise similarly conversely essentially
    effectively evidently apparently typically merely simply barely nearly numerically
    here there expects expect probes probe indicates indicate suggests suggest reveals reveal
    confirms confirm matches match exceeds exceed occurs occur locates locate reaches reach
    crossing cross converging converge diverging diverge agree agrees agreement disagree
    exhibit exhibits yields yield appears appear becomes become gives give exists exist
    places place grows grow decreases decrease increases increase lies lie sits sit
    comparable stronger weaker larger smaller bigger higher lower rough smooth typical
    magnitude magnitudes scale scales evidence original verified supply supplies smallest
    largest near below beyond hundred thousand million billion trillion"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())

# Status markers: a claim asserted as settled vs. still open.
_PROVEN = re.compile(
    r"\b(we prove|is proven|was proven|proved that|is established|unconditionally "
    r"(?:prov|establish)|is a theorem|it follows that|has been shown)\b",
    re.IGNORECASE,
)
_OPEN = re.compile(
    r"\b(remains? open|is open|unproven|unproved|not known|open problem|is unknown|"
    r"conjectur|it is not known|remains? unproved)\b",
    re.IGNORECASE,
)


def _sentences(text: str) -> list[str]:
    """Split into rough sentences (period/semicolon/newline), for local referent context."""
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", text or "") if s.strip()]


def _keywords(sentence: str) -> set[str]:
    """Lowercased significant words of a sentence (the referent signature)."""
    return {w.lower() for w in _WORD_RE.findall(sentence)}


def _universal(sentences: list[str]) -> set[str]:
    """Words in MORE than half the sentences — the document's topic terms, too generic to be
    a specific referent (e.g. 'mertens', 'riemann'). Removed from referent candidates.
    """
    df: Counter[str] = Counter()
    for s in sentences:
        df.update(_keywords(s))
    half = len(sentences) / 2
    return {w for w, c in df.items() if c > half}


def _norm_value(value: str) -> str:
    """Canonicalize a magnitude expression so equal values compare equal."""
    v = re.sub(r"\s+", "", value)
    v = v.replace("\\times", "x").replace("\\cdot", "x")
    return v.replace("\\exp", "exp").replace("\\", "")


_ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}")  # arXiv ids look like decimals but aren't magnitudes

_LATEX_ENV = re.compile(r"\\(?:cite\w*|label|ref|eqref|url|begin|end|includegraphics)\s*\{[^}]*\}")
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")


def _strip_latex(s: str) -> str:
    """Drop LaTeX so referent keywords are prose, not command names (cite/begin/times/zeta)."""
    s = _LATEX_ENV.sub(" ", s)
    s = _LATEX_CMD.sub(" ", s)
    return s.replace("{", " ").replace("}", " ").replace("$", " ")


def _bucket(value: str) -> str:
    """Coarse magnitude class, so only CROSS-class divergence (a real contradiction) is flagged
    and close same-scale numbers (0.571 vs 0.6) are not."""
    if "10^{10^" in value or "^{10^" in value or re.search(r"exp\(.*10\s*\^", value):
        return "tower"  # power tower / exp of a power -> astronomically large
    m = re.search(r"10\^\{?(\d+)", value)
    if value.startswith("exp") or (m and int(m.group(1)) >= 8):
        return "huge"
    if m:
        return "large"  # 10^{k}, k < 8
    try:
        return "unit" if abs(float(value)) < 10 else "mid"
    except ValueError:
        return "other"


_CTX_WORDS = 4  # significant words on each side of a value form its (localized) referent

# A genuine "this quantity has divergent values" contradiction pits a specific quantity
# against a FEW competing magnitudes (the "five counterexample magnitudes" failure). A word
# sitting near many different magnitudes across the paper is prose scaffolding, not a
# referent — so cap the distinct values a referent may span before we call it a conflict.
_MAX_DISTINCT_VALUES = 6


def _mentions(sentences: list[str]) -> list[tuple[str, set[str]]]:
    """Every (normalized value, referent-keywords) magnitude mention; arXiv ids skipped.

    The referent is a small window of prose words around the value — not the whole sentence —
    so a distant author name or connective doesn't get linked to it.
    """
    out: list[tuple[str, set[str]]] = []
    for s in sentences:
        for m in _VALUE_RE.finditer(s):
            value = _norm_value(m.group(0))
            if _ARXIV_ID.fullmatch(value):
                continue
            left = _WORD_RE.findall(_strip_latex(s[: m.start()]))[-_CTX_WORDS:]
            right = _WORD_RE.findall(_strip_latex(s[m.end() :]))[:_CTX_WORDS]
            out.append((value, {w.lower() for w in left + right}))
    return out


def divergent_values(text: str) -> list[dict]:
    """Referents that carry two or more DIFFERENT numeric values across the document."""
    sentences = _sentences(text)
    mentions = _mentions(sentences)
    if len(mentions) < 2:
        return []
    generic = _STOPWORDS | _universal(sentences)
    by_referent: dict[str, set[str]] = defaultdict(set)  # keyword -> distinct values
    for value, kws in mentions:
        for kw in kws - generic:
            by_referent[kw].add(value)
    findings, seen = [], set()
    for kw in sorted(by_referent):
        values = sorted(by_referent[kw])
        signature = tuple(values)
        spans_classes = len({_bucket(v) for v in values}) >= 2
        within_cap = 2 <= len(values) <= _MAX_DISTINCT_VALUES
        if within_cap and spans_classes and signature not in seen:
            seen.add(signature)
            findings.append(
                {
                    "kind": "divergent_value",
                    "referent": kw,
                    "values": values,
                    "issue": f"'{kw}' is given divergent values: {', '.join(values)}",
                    "severity": "high",
                    "source": "evidence-graph",
                }
            )
    return findings


def status_conflicts(text: str) -> list[dict]:
    """Referents asserted as proven in one place and open/unproven in another."""
    sentences = _sentences(text)
    generic = _STOPWORDS | _universal(sentences)
    tagged: dict[str, set[str]] = defaultdict(set)  # keyword -> {"proven","open"}
    for s in sentences:
        tag = "proven" if _PROVEN.search(s) else "open" if _OPEN.search(s) else None
        if tag:
            for kw in _keywords(_strip_latex(s)) - generic:
                tagged[kw].add(tag)
    return [
        {
            "kind": "proven_vs_open",
            "referent": kw,
            "issue": f"'{kw}' is asserted proven in one place and open/unproven in another",
            "severity": "high",
            "source": "evidence-graph",
        }
        for kw in sorted(tagged)
        if {"proven", "open"} <= tagged[kw]
    ]


def check(text: str) -> list[dict]:
    """All deterministic contradiction findings for a paper (divergent values + status)."""
    return divergent_values(text) + status_conflicts(text)


def main() -> None:
    """CLI: print the contradiction report for a .tex/.md/.txt file."""
    if len(sys.argv) != 2:
        sys.exit("usage: python -m research_agent.evidence_graph FILE")
    findings = check(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"))
    if not findings:
        print("no deterministic contradictions found.")
        return
    for f in findings:
        print(f"[{f['severity']}] {f['kind']}: {f['issue']}")


if __name__ == "__main__":
    main()
