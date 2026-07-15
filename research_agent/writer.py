"""
The section writer: draft one section of the paper in LaTeX, grounded by RAG.

For each section the orchestrator retrieves the most relevant sources from the
vector library (the RAG step) plus that section's signed findings, and hands them
here. The writer produces LaTeX for exactly that section — no preamble — citing
ONLY the provided sources via \\cite{key}, where the keys come from
document.citekey so they match the generated .bib.

One synthesis call per section is what lets total output scale to a long paper:
N sections × ~target_words each, instead of a single capped call. Context is
budget-trimmed; a deterministic mock twin keeps --mock offline.

Called by: paper.py.
"""

from __future__ import annotations

import os

from . import backends, context_budget, document

# Output cap per section. Longer sections → fewer needed for a target length;
# override with RESEARCH_AGENT_SECTION_TOKENS for models that allow bigger outputs.
MAX_OUTPUT_TOKENS = int(os.environ.get("RESEARCH_AGENT_SECTION_TOKENS", "8000"))

# Cap the (optional) serial-mode carryover so it can never crowd the mandatory
# grounding evidence out of the section context.
PRIOR_DIGEST_MAX_TOKENS = 2000

WRITER_SYSTEM = """You are writing ONE section of a long, rigorous research paper in
LaTeX. Output only the LaTeX body for this section (start with \\section{...}); do NOT
emit \\documentclass, a preamble, \\begin{document}, or a bibliography.

Rules:
- Ground every claim ONLY in the provided findings and sources. Do not invent results.
- TERMINOLOGY: if a "Canonical terminology" block is given, use those names and acronym
  expansions VERBATIM every time. Never invent or vary an acronym's expansion — e.g. if
  told GPR means "Ghost Pre-Routing", never write "Geo-Path Routing" or any other phrase.
  More generally, reuse the exact wording the brief and sources use for defined concepts.
- Cite sources inline with \\cite{key} using EXACTLY the keys given in the sources list;
  never cite a key that is not listed.
- Use proper LaTeX: \\subsection where useful, amsmath ($...$, equation, align) for math,
  and amsthm (theorem/lemma/proof) when stating results.
- If figures are listed, include the relevant ones with a figure environment and
  \\includegraphics[width=0.8\\linewidth]{figures/NAME} + a \\caption{...}; use ONLY the
  listed figure filenames, never invent one.
- CONSISTENCY: if a "Previously written sections" digest is provided, do NOT repeat their
  content and do NOT contradict them — build on them and keep notation/terminology consistent
  with what they already established.
- Be substantive and precise; aim near the section's target length. Prefer rigor and
  correct attribution over breadth. Distinguish proven results from conjectural ones."""


def _as_dict(x) -> dict:
    """A dict view of `x`, or {} if it isn't one. Model-recorded findings occasionally
    carry a str where a structured object is expected; degrade gracefully instead of
    crashing the whole section (the paper-17 §3 AttributeError)."""
    return x if isinstance(x, dict) else {}


def _evidence_digest(findings: list[dict]) -> str:
    """Render a section's findings (claims, facts, computations) for the writer."""
    if not findings:
        return "(no findings recorded for this section)"
    blocks = []
    for rec in findings:
        rec = _as_dict(rec)
        claim = _as_dict(rec.get("claim"))
        ev = _as_dict(rec.get("evidence"))
        exp = _as_dict(ev.get("experiment"))
        stdout = (exp.get("stdout") or "").strip()
        facts = [f for f in (ev.get("learnings") or []) if isinstance(f, dict)]
        fact_str = (
            "; ".join(
                f"{f.get('fact', '')} [{','.join(f.get('source_ids', [])) or '—'}]"
                for f in facts[:8]
            )
            or "none"
        )
        blocks.append(
            f"- by {rec.get('agent_id', '?')}: {claim.get('hypothesis', '')}\n"
            f"  conclusion: {claim.get('conclusion', '')}\n"
            f"  atomic facts: {fact_str}\n"
            f"  computation (exit {exp.get('returncode', 'n/a')}): {stdout[:400]}"
        )
    return "\n".join(blocks)


def _sources_block(sources: list[dict]) -> str:
    """Render the citable sources (cite-key list) for the writer."""
    if not sources:
        return "(no sources available)"
    lines = []
    for s in sources:
        cc = f"{s['citation_count']} cites" if s.get("citation_count") is not None else "cites n/a"
        lines.append(
            f"- key={document.citekey(s)} | {s['source_id']} | {s['title']} "
            f"({s.get('authors', '')}, {s.get('year') or '—'}, {cc})"
        )
    return "\n".join(lines)


def _figures_block(figures: list[dict]) -> str:
    """Render the available figure filenames for the writer."""
    if not figures:
        return "(no figures available — do not include any \\includegraphics)"
    return "\n".join(f"- figures/{f['name']}" for f in figures)


def build_context(
    section: dict,
    findings: list[dict],
    sources: list[dict],
    figures=None,
    glossary: str = "",
    prior_digest: str = "",
) -> str:
    """Assemble the budget-trimmed writer prompt. Mandatory grounding (the task, the
    cite-key sources, then the findings) leads so it survives trim_to_budget; optional
    context (glossary, figures, and the serial-mode prior-section digest) trails and is
    dropped first on overflow — so cite-keys/evidence are never starved out by coherence
    material."""
    # Cap the carryover up front so it can never displace the evidence below it.
    if prior_digest.strip():
        prior_digest = context_budget.trim_to_budget(
            prior_digest, max_tokens=PRIOR_DIGEST_MAX_TOKENS
        )
    gloss_block = (
        f"Canonical terminology (use these names and acronym expansions VERBATIM; "
        f"never invent a different expansion):\n{glossary}\n\n"
        if glossary.strip()
        else ""
    )
    prior_block = (
        f"Previously written sections (for consistency — do NOT repeat or contradict these; "
        f"build on them and keep terminology consistent):\n{prior_digest}\n\n"
        if prior_digest.strip()
        else ""
    )
    context = (
        f"Section title: {section['title']}\n"
        f"Section brief: {section['brief']}\n"
        f"Target length: ~{section.get('target_words', 1200)} words.\n\n"
        f"Sources you may cite (use \\cite{{key}} with these keys ONLY):\n{_sources_block(sources)}\n\n"
        f"Findings for this section:\n{_evidence_digest(findings)}\n\n"
        f"{gloss_block}"
        f"Figures you may include (use ONLY these filenames):\n{_figures_block(figures or [])}\n\n"
        f"{prior_block}"
    )
    return context_budget.trim_to_budget(context)


def draft_section(
    section: dict,
    findings: list[dict],
    sources: list[dict],
    llm,
    figures=None,
    glossary: str = "",
    prior_digest: str = "",
) -> str:
    """Draft one section as LaTeX, grounded in its findings + retrieved sources + figures.
    `prior_digest` (serial coherence mode) lets the writer avoid repeating/contradicting
    already-written sections."""
    context = build_context(
        section,
        findings,
        sources,
        figures,
        glossary=glossary,
        prior_digest=prior_digest,
    )
    resp = llm.create(
        messages=[{"role": "user", "content": context}],
        system=WRITER_SYSTEM,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    return backends.text_of(resp)


class MockWriterClient:
    """Deterministic LaTeX section referencing the provided cite keys (no key/network)."""

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=4096):
        """Offline mock twin: return a canned LaTeX section (no key/network)."""
        context = messages[-1]["content"]
        title = "Section"
        keys = []
        for line in context.splitlines():
            if line.startswith("Section title:"):
                title = line.split(":", 1)[1].strip()
            if "key=" in line:
                keys.append(line.split("key=", 1)[1].split(" ", 1)[0])
        cites = " ".join(f"\\cite{{{k}}}" for k in keys[:5]) or "(no citations available)"
        body = (
            f"\\section{{{title}}}\n"
            f"\\label{{sec:{title.lower().replace(' ', '-')[:24]}}}\n\n"
            "This section was generated by the offline mock writer to exercise the paper "
            "pipeline end to end. It draws on the section's signed findings and the sources "
            f"retrieved for it via RAG: {cites}.\n\n"
            "\\begin{equation}\n  \\sum_{n \\le x} \\mu(n) = M(x)\n\\end{equation}\n\n"
            "Run without --mock for a substantive, model-written section.\n"
        )
        return backends.make_response("end_turn", [{"type": "text", "text": body}])
