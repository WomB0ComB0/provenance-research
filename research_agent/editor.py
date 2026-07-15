"""
The editor: make stitched sections read as one paper.

After every section is drafted, the editor reads summaries of them all and writes
the connective material that single-section drafting cannot: a real abstract, an
Introduction that motivates and gives a roadmap, and a Conclusion that synthesizes
and lists open problems — all derived from what the sections actually say, not a
stub. It also flags cross-section coherence issues (contradictions, redundant
overlap, inconsistent notation) so they're surfaced and signed rather than buried.

One LLM call (cost-conscious): section summaries are extracted deterministically
from the drafted LaTeX, not via N extra calls. A mock twin keeps --mock offline.
The editor produces front/back matter and notes; it does not rewrite sections
(that would risk the citations), leaving targeted fixes to post-production.

Called by: paper.py.
"""

from __future__ import annotations

import re

from . import backends, context_budget

_CMD = re.compile(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?")
SUMMARY_CHARS = 400
# Cap the section digest fed to the editor LLM, so a many-section paper can't
# overflow the editor's context (the digest grows ~SUMMARY_CHARS per section).
EDITOR_DIGEST_TOKENS = 6000

# Cosine at/above which two drafted sections are flagged as topically redundant.
# Tuned for sentence embeddings; the hash embedder (--mock) runs hotter, so genuinely
# near-identical mock sections legitimately trip it.
REDUNDANCY_THRESHOLD = 0.88

# "Proper Name (ACRONYM)" — shared by the editor's acronym-drift check and the paper's
# terminology lock (paper.py imports this), so the two stay the same pattern by construction.
TERM_RE = re.compile(r"\b([A-Z][\w-]*(?:\s+[A-Z][\w-]*)+)\s*\(([A-Z]{2,8})\)")


def _strip_latex(tex: str) -> str:
    """Strip LaTeX markup to plain text for deterministic section summaries."""
    text = _CMD.sub(" ", tex).replace("{", " ").replace("}", " ").replace("$", " ")
    return " ".join(text.split())


def summarize_sections(sections: list[dict]) -> str:
    """Deterministic digest of drafted sections (no LLM): title + leading prose."""
    lines = []
    for s in sections:
        body = _strip_latex(s.get("tex", ""))
        lines.append(f"§{s['id']} {s['title']}: {body[:SUMMARY_CHARS]}")
    return "\n".join(lines)


def _redundancy_notes(sections: list[dict], embedder) -> list[dict]:
    """Flag section PAIRS whose drafted prose is near-duplicate (cosine >= threshold),
    reusing the same embedder the RAG store uses. Deterministic and offline under --mock.
    """
    indexed = [(s, _strip_latex(s.get("tex", ""))) for s in sections]
    indexed = [(s, t) for s, t in indexed if t.strip()]
    if len(indexed) < 2:
        return []
    mat = embedder.embed([t for _, t in indexed])  # rows are L2-normalized
    notes: list[dict] = []
    for a in range(len(indexed)):
        for b in range(a + 1, len(indexed)):
            sim = float(mat[a] @ mat[b])
            if sim >= REDUNDANCY_THRESHOLD:
                sa, sb = indexed[a][0], indexed[b][0]
                notes.append(
                    {
                        "issue": f"near-duplicate content (cosine {sim:.2f}): sections "
                        "substantially overlap; consider merging or differentiating them.",
                        "sections": f"§{sa['id']} {sa['title']} ↔ §{sb['id']} {sb['title']}",
                        "severity": "high" if sim >= 0.95 else "medium",
                        "source": "deterministic:embedding-redundancy",
                    }
                )
    return notes


def _norm_expansion(name: str) -> str:
    """Comparison key for an acronym's expansion: lowercase, collapse whitespace, and
    drop one trailing plural 's' so 'Temporal Graph Network' and '… Networks' are not
    reported as drift (English pluralization is not an acronym inconsistency)."""
    key = " ".join(name.split()).lower()
    return key[:-1] if key.endswith("s") else key


def _acronym_drift_notes(sections: list[dict]) -> list[dict]:
    """Flag any acronym expanded DIFFERENTLY across sections (the 'GPR → Geo-Path Routing'
    drift the writer's terminology lock tries to prevent). Pure and deterministic;
    complements — does not duplicate — the editor LLM's prose-level review."""
    # acronym -> {normalized expansion -> [first-seen display form, {section labels}]}
    seen: dict[str, dict[str, list]] = {}
    for s in sections:
        label = f"§{s['id']}"
        for name, acro in TERM_RE.findall(s.get("tex", "")):
            display = " ".join(name.split())
            entry = seen.setdefault(acro, {}).setdefault(_norm_expansion(display), [display, set()])
            entry[1].add(label)
    notes: list[dict] = []
    for acro, variants in seen.items():
        if len(variants) > 1:
            parts = "; ".join(
                f'"{disp}" ({", ".join(sorted(labels))})'
                for _, (disp, labels) in sorted(variants.items())
            )
            involved = sorted({lbl for _, (_, labels) in variants.items() for lbl in labels})
            notes.append(
                {
                    "issue": f"acronym {acro} expanded inconsistently: {parts}",
                    "sections": ", ".join(involved),
                    "severity": "high",
                    "source": "deterministic:acronym-drift",
                }
            )
    return notes


# A theorem environment asserts a PROVED result. Flag blocks whose body reads as a
# conjecture / open problem / unproven claim — the "disproven conjecture typeset as a
# theorem" failure. Advisory (a human confirms), like the other coherence notes.
_THEOREM_ENV = re.compile(r"\\begin\{theorem\}(.*?)\\end\{theorem\}", re.DOTALL | re.IGNORECASE)
_THEOREM_MISUSE = re.compile(
    r"\bconjectur\w*|\bunprov\w*|\bopen problem\b|\bremains? open\b", re.IGNORECASE
)


def _theorem_env_notes(sections: list[dict]) -> list[dict]:
    """Flag a \\begin{theorem} whose body reads as a conjecture / open problem / unproven
    claim — a theorem environment should state a proved result. Advisory."""
    notes = []
    for s in sections:
        for m in _THEOREM_ENV.finditer(s.get("tex", "")):
            hit = _THEOREM_MISUSE.search(m.group(1))
            if hit:
                notes.append(
                    {
                        "issue": (
                            f"§{s.get('id', '?')}: a theorem environment mentions "
                            f"'{hit.group(0)}' — confirm it states a proved result, not a "
                            "conjecture/open problem (use a definition, remark, or plain text)"
                        ),
                        "severity": "medium",
                    }
                )
    return notes


def coherence_notes(sections: list[dict], embedder) -> list[dict]:
    """Deterministic, signed-note coherence checks over the drafted sections: cross-section
    embedding redundancy + acronym-expansion drift + theorem-environment misuse. The
    returned notes are MERGED with the editor LLM's notes and signed into the ledger; they
    never modify signed section text. `sections` is a list of {id, title, tex}."""
    return (
        _redundancy_notes(sections, embedder)
        + _acronym_drift_notes(sections)
        + _theorem_env_notes(sections)
    )


EDITOR_SYSTEM = """You are the editor of a long research paper. You are given its title,
the intended abstract direction, and a summary of every drafted section. Write the
connective material that makes the sections read as ONE coherent paper:
- abstract: one rigorous paragraph summarizing the whole paper.
- introduction: LaTeX starting with \\section{Introduction} — motivate the problem and
  give a roadmap referencing the sections in order.
- conclusion: LaTeX starting with \\section{Conclusion} — synthesize the findings and
  state the open problems.
Also flag coherence issues ACROSS sections: contradictions, redundant overlap, or
inconsistent notation/terminology. Ground everything ONLY in the provided summaries;
introduce no new claims or citations (do not invent \\cite keys). Call record_frontmatter."""

EDITOR_TOOL = {
    "name": "record_frontmatter",
    "description": "Return the abstract, introduction, conclusion, and cross-section coherence notes.",
    "input_schema": {
        "type": "object",
        "properties": {
            "abstract": {"type": "string"},
            "introduction": {
                "type": "string",
                "description": "LaTeX body starting with \\section{Introduction}.",
            },
            "conclusion": {
                "type": "string",
                "description": "LaTeX body starting with \\section{Conclusion}.",
            },
            "coherence_notes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "issue": {"type": "string"},
                        "sections": {
                            "type": "string",
                            "description": "Which sections are involved.",
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                        },
                    },
                    "required": ["issue"],
                },
            },
        },
        "required": ["abstract", "introduction", "conclusion"],
    },
}


def edit(title: str, abstract_hint: str, sections_digest: str, llm) -> dict:
    """Write abstract + intro + conclusion and flag coherence issues."""
    # Bound the digest so a many-section paper can't overflow the editor's window.
    sections_digest = context_budget.trim_to_budget(
        sections_digest, max_tokens=EDITOR_DIGEST_TOKENS
    )
    context = (
        f"Paper title: {title}\n"
        f"Intended abstract direction: {abstract_hint}\n\n"
        f"Drafted section summaries:\n{sections_digest}\n"
    )
    resp = llm.create(
        messages=[{"role": "user", "content": context}],
        system=EDITOR_SYSTEM,
        tools=[EDITOR_TOOL],
        tool_choice={"type": "tool", "name": "record_frontmatter"},
        max_tokens=4096,  # abstract + introduction + conclusion LaTeX is sizable
    )
    out = backends.first_tool_input(resp, "record_frontmatter") or {}
    return {
        "abstract": out.get("abstract") or abstract_hint,
        "introduction": out.get("introduction") or "\\section{Introduction}\n",
        "conclusion": out.get("conclusion") or "\\section{Conclusion}\n",
        "coherence_notes": out.get("coherence_notes") or [],
    }


class MockEditorClient:
    """Deterministic front/back matter derived from the section digest (no key/network)."""

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=3072):
        """Offline mock twin of the editor LLM: return canned front-matter (no key/network)."""
        context = messages[-1]["content"]
        title = "the paper"
        titles = []
        for line in context.splitlines():
            if line.startswith("Paper title:"):
                title = line.split(":", 1)[1].strip()
            if line.startswith("§"):
                titles.append(line.split(":", 1)[0].strip())
        roadmap = "; ".join(titles) or "the sections that follow"
        return backends.make_response(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "ed1",
                    "name": "record_frontmatter",
                    "input": {
                        "abstract": f"This paper, {title}, is assembled from independently researched, "
                        "signed sections covering the topic end to end. (offline mock abstract.)",
                        "introduction": "\\section{Introduction}\n\\label{sec:introduction}\n\n"
                        "This paper is organized as follows: " + roadmap + ". "
                        "(Offline mock introduction; run without --mock for a written one.)\n",
                        "conclusion": "\\section{Conclusion}\n\\label{sec:conclusion}\n\n"
                        "We have surveyed the topic across the sections above. Open problems "
                        "remain as noted throughout. (Offline mock conclusion.)\n",
                        "coherence_notes": [],
                    },
                }
            ],
        )
