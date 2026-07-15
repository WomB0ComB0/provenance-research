"""
Cross-document validator: an adversarial consistency review of the WHOLE assembled paper.

The swarm researches and drafts each section independently, so the defects that survive
per-section review are cross-section: a quantity stated several incompatible ways, the same
formula written inconsistently, a claim asserted both proven and unproven, a proof that is a
non-sequitur, or a hedge papering over a lost thread. This pass reads the full paper at once
and flags those. Findings are advisory and SIGNED into the paper record (like the referee's
verdicts) — they never rewrite the signed section text.

Backend-agnostic: any object with `.create(...)` works, so the existing ClaudeClient runs it
today and a Gemini/other backend can be swapped in later via the role→model routing. A mock
twin keeps --mock offline and byte-reproducible.

Called by: paper.py (assemble).
"""

from __future__ import annotations

from . import backends, context_budget

# The whole paper is fed in (consistency needs full text), bounded so a very long paper
# can't overflow the reviewer's window; longer papers are trimmed (a known v1 limit).
CROSSCHECK_TOKENS = 24000

_SEVERITIES = ("high", "medium", "low")

CROSSCHECK_SYSTEM = """You are an adversarial consistency reviewer for a single research \
paper. You are given the FULL LaTeX source. Find defects visible only across the whole \
document — not local typos or style. Report ONLY concrete, evidence-backed issues in these \
classes:
- NUMERIC CONTRADICTION: the same quantity given incompatible values in different places.
- FORMULA INCONSISTENCY: the same formula or definition written differently (a sign, factor, \
or term that changes between sections).
- PROVEN vs UNPROVEN: a statement asserted as established in one place and open/unproven in \
another.
- INVALID ARGUMENT: a proof or justification that does not follow (a non-sequitur).
- HEDGE / INCOHERENCE: a passage that contradicts itself or trails off into vagueness where a \
claim was promised.
Ground every finding in the given text and quote the conflicting snippets. Do NOT invent \
issues and do NOT flag style. If the paper is consistent, return an empty findings list. \
Call record_crosscheck."""

CROSSCHECK_TOOL = {
    "name": "record_crosscheck",
    "description": "Report cross-document consistency findings (empty list if none).",
    "input_schema": {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": [
                                "numeric_contradiction",
                                "formula_inconsistency",
                                "proven_vs_unproven",
                                "invalid_argument",
                                "hedge",
                            ],
                        },
                        "issue": {
                            "type": "string",
                            "description": "The defect, with the conflicting snippets quoted.",
                        },
                        "severity": {"type": "string", "enum": list(_SEVERITIES)},
                    },
                    "required": ["issue"],
                },
            }
        },
        "required": ["findings"],
    },
}


def _coerce(findings) -> list[dict]:
    """Keep only well-formed findings with a non-empty issue; normalize severity/kind."""
    out: list[dict] = []
    if not isinstance(findings, list):
        return out
    for f in findings:
        if not isinstance(f, dict):
            continue
        issue = (f.get("issue") or "").strip()
        if not issue:
            continue
        severity = f.get("severity") if f.get("severity") in _SEVERITIES else "medium"
        out.append(
            {
                "issue": issue,
                "severity": severity,
                "kind": f.get("kind") or "consistency",
                "source": "crosscheck",
            }
        )
    return out


def review(paper_tex: str, llm) -> list[dict]:
    """Run the whole-paper consistency review; return signed-ready finding dicts.

    Fails open: the validator is advisory and runs at the end of an expensive paper build,
    so a backend outage surfaces as one low-severity note rather than sinking assembly.
    """
    text = context_budget.trim_to_budget(paper_tex or "", max_tokens=CROSSCHECK_TOKENS)
    try:
        resp = llm.create(
            messages=[{"role": "user", "content": text}],
            system=CROSSCHECK_SYSTEM,
            tools=[CROSSCHECK_TOOL],
            tool_choice={"type": "tool", "name": "record_crosscheck"},
            max_tokens=2048,
        )
    except Exception as exc:  # advisory pass must not crash the paper on a backend outage
        return [
            {
                "issue": f"cross-check did not run: {type(exc).__name__}: {exc}"[:200],
                "severity": "low",
                "kind": "error",
                "source": "crosscheck",
            }
        ]
    out = backends.first_tool_input(resp, "record_crosscheck") or {}
    return _coerce(out.get("findings"))


class MockCrosscheckClient:
    """Offline twin: reports no findings (deterministic, keeps --mock byte-reproducible)."""

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=2048):
        """Return an empty crosscheck so --mock stays offline and reproducible."""
        return backends.make_response(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "cc1",
                    "name": "record_crosscheck",
                    "input": {"findings": []},
                }
            ],
        )
