"""
The document planner: a topic becomes a structured outline.

A long paper needs a skeleton before any prose: a title, an abstract direction,
and an ordered list of sections, each with its own self-contained research brief
and a target length. The brief is what the swarm researches for that section, and
what the section writer drafts from — so the outline is the contract that lets
each section be researched and written independently, then assembled.

Single forced tool call (structured output) with a deterministic mock twin so the
offline --mock pipeline still produces a full plan with no key/network.

Called by: paper.py.
"""

from __future__ import annotations

from . import backends

LEAD_SYSTEM = """You are the lead author planning a long, rigorous research paper /
survey. Given a topic, produce a coherent outline: a title, a one-paragraph abstract
direction, and an ordered list of sections. Sections should form a logical arc
(background → core development → analysis → open problems) with NO overlap between
them. For each section give a self-contained research brief — a precise instruction
describing exactly what that section must investigate and cover — and a target word
count. Aim for sections that are individually researchable and writable. Call
propose_outline."""

OUTLINE_TOOL = {
    "name": "propose_outline",
    "description": "Return the paper's title, abstract direction, and ordered sections.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "abstract": {
                "type": "string",
                "description": "One-paragraph direction for the abstract.",
            },
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "brief": {
                            "type": "string",
                            "description": "Self-contained research+writing brief.",
                        },
                        "target_words": {"type": "integer"},
                    },
                    "required": ["title", "brief"],
                },
            },
        },
        "required": ["title", "abstract", "sections"],
    },
}

DEFAULT_TARGET_WORDS = 1200


def plan(topic: str, llm, n_sections: int = 8) -> dict:
    """Return {title, abstract, sections:[{id,title,brief,target_words}]}."""
    resp = llm.create(
        messages=[
            {
                "role": "user",
                "content": f"Topic: {topic}\n\nPlan up to {n_sections} sections.",
            }
        ],
        system=LEAD_SYSTEM,
        tools=[OUTLINE_TOOL],
        tool_choice={"type": "tool", "name": "propose_outline"},
        max_tokens=4096,  # title + abstract + several detailed section briefs is a lot of JSON
    )
    payload = backends.first_tool_input(resp, "propose_outline") or {}
    raw_sections = [s for s in payload.get("sections", []) if s.get("title") and s.get("brief")]
    if not raw_sections:
        raw_sections = [{"title": "Overview", "brief": f"Survey the topic: {topic}"}]
    sections = [
        {
            "id": i,
            "title": s["title"],
            "brief": s["brief"],
            "target_words": int(s.get("target_words") or DEFAULT_TARGET_WORDS),
        }
        for i, s in enumerate(raw_sections[:n_sections], 1)
    ]
    return {
        "title": payload.get("title") or f"A Survey of {topic}",
        "abstract": payload.get("abstract") or f"This paper surveys {topic}.",
        "sections": sections,
    }


class MockOutlineClient:
    """Deterministic, topic-derived outline (no key/network) for --mock."""

    _SECTIONS = [
        (
            "Introduction and Background",
            "Introduce the problem, definitions, and historical context for: {t}",
        ),
        (
            "Formal Setup",
            "State the precise definitions, notation, and foundational results for: {t}",
        ),
        (
            "Core Results",
            "Survey and verify the central theorems and computations bearing on: {t}",
        ),
        (
            "Boundary and Special Cases",
            "Probe limiting cases, counterexamples, and edge behavior of: {t}",
        ),
        (
            "Connections to Prior Work",
            "Situate the question within the broader literature on: {t}",
        ),
        (
            "Open Problems and Conclusion",
            "Summarize the state of knowledge and open questions for: {t}",
        ),
    ]

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=2048):
        """Offline mock twin: return a canned, topic-derived outline (no key/network)."""
        topic = messages[-1]["content"].split("\n", 1)[0].replace("Topic:", "").strip()
        sections = [
            {
                "title": title,
                "brief": brief.format(t=topic),
                "target_words": DEFAULT_TARGET_WORDS,
            }
            for title, brief in self._SECTIONS
        ]
        return backends.make_response(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "out1",
                    "name": "propose_outline",
                    "input": {
                        "title": f"A Survey of {topic}",
                        "abstract": f"This paper surveys {topic}, covering definitions, core results, "
                        "boundary cases, connections to prior work, and open problems.",
                        "sections": sections,
                    },
                }
            ],
        )
