"""
The two non-worker brains of the swarm: the lead and the synthesizer.

  * lead        — decompose(question) splits a research question into 2-4
                  independent sub-investigations, one per worker.
  * synthesizer — synthesize(question, findings, sources) writes a cited
                  markdown report grounded only in the swarm's signed findings
                  and the literature it actually pulled.

Both are single-shot Claude calls (no tool loop) and both ship a scripted mock
so the whole pipeline runs offline. Decomposition is forced through a tool call
so the lead returns structured subtasks rather than prose.

Called by: swarm.py.
"""

from __future__ import annotations

from . import backends, context_budget

# --- lead: decomposition ------------------------------------------------

LEAD_SYSTEM = """You are the lead of a research swarm. Decompose the user's research
question into 2-4 INDEPENDENT sub-investigations that separate worker agents can
pursue in parallel without coordinating. Aim for complementary angles, e.g.:
  - a direct symbolic/numeric verification,
  - a probe of special, limiting, or boundary cases (or a counterexample search),
  - a literature-grounding question (what is already known / named results / bounds).
Each sub-task must be a self-contained instruction a single worker can act on alone.
Call propose_subtasks."""

SUBTASK_TOOL = {
    "name": "propose_subtasks",
    "description": "Return the independent sub-investigations for the research question.",
    "input_schema": {
        "type": "object",
        "properties": {
            "subtasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["verify", "boundary", "literature", "derive"],
                        },
                        "task": {
                            "type": "string",
                            "description": "Self-contained instruction to one worker.",
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Why this angle matters.",
                        },
                    },
                    "required": ["kind", "task"],
                },
            }
        },
        "required": ["subtasks"],
    },
}


def decompose(question: str, llm, max_subtasks: int = 4) -> list[dict]:
    """Split the question into worker sub-tasks (falls back to the whole question)."""
    resp = llm.create(
        messages=[{"role": "user", "content": question}],
        system=LEAD_SYSTEM,
        tools=[SUBTASK_TOOL],
        tool_choice={"type": "tool", "name": "propose_subtasks"},
        max_tokens=2048,  # avoid truncating the subtask list mid-JSON
    )
    payload = backends.first_tool_input(resp, "propose_subtasks") or {}
    subtasks = [s for s in payload.get("subtasks", []) if s.get("task")]
    if not subtasks:
        subtasks = [
            {
                "kind": "verify",
                "task": question,
                "rationale": "investigate the question directly",
            }
        ]
    return subtasks[:max_subtasks]


# --- synthesizer: cited report ------------------------------------------

SYNTH_SYSTEM = """You are the synthesizer for a research swarm. Write a concise,
rigorous research report in Markdown, grounded ONLY in the findings and sources
provided — do not invent results or citations. Cite literature inline by the
exact source id shown in the sources list, e.g. [arXiv:2401.00002] or
[doi:10.x/y]; NEVER cite an id that is not in that list. Each finding carries a
referee verdict (supported / uncertain / unsupported) — lean on supported
findings, hedge on uncertain ones, and explicitly flag unsupported ones rather
than relying on them. Use exactly this structure:

# <short title>
**Question.** Restate the research question in one line.
## Approach
How the swarm decomposed and attacked it (1-2 sentences).
## Findings
One subsection per finding: what was claimed, what the evidence showed, the
worker that produced it, and its referee verdict. Distinguish verified from
suggestive.
## Synthesis & Confidence
The overall answer and how confident it is, given the evidence and verdicts.
## Open Questions
What remains unverified or worth a deeper experiment.
## References
The sources actually cited above, one per line, with citation counts."""


def _findings_digest(findings: list[dict], verdicts: dict | None) -> str:
    """Render findings (claims, facts, reads, verdicts) into prompt text."""
    if not findings:
        return "(no findings were recorded)"
    verdicts = verdicts or {}
    blocks = []
    for rec in findings:
        claim = rec.get("claim", {})
        evidence = rec.get("evidence") or {}
        exp = evidence.get("experiment") or {}
        stdout = (exp.get("stdout") or "").strip()
        cited = [s["source_id"] for s in evidence.get("sources", [])]
        learns = evidence.get("learnings", [])
        reads = evidence.get("read", {})
        learn_str = (
            "; ".join(
                f"{ln['fact']} [{','.join(ln.get('source_ids', [])) or '—'}]" for ln in learns[:6]
            )
            or "none"
        )
        v = verdicts.get(rec["content_hash"], {})
        verdict = f"{v.get('verdict', 'unrefereed')} — {v.get('reason', '')}".strip(" —")
        blocks.append(
            f"- finding by {rec['agent_id']} (hash {rec['content_hash'][:12]})\n"
            f"  referee verdict: {verdict}\n"
            f"  hypothesis: {claim.get('hypothesis', '')}\n"
            f"  conclusion: {claim.get('conclusion', '')}\n"
            f"  run_python exit={exp.get('returncode', 'n/a')}; stdout:\n"
            f"    {stdout[:500].replace(chr(10), chr(10) + '    ')}\n"
            f"  atomic facts: {learn_str}\n"
            f"  full-text read: {', '.join(reads) if reads else 'none'}\n"
            f"  sources used: {', '.join(cited) if cited else 'none'}"
        )
    return "\n".join(blocks)


def _sources_block(sources: list[dict]) -> str:
    """Render retrieved sources as a cite-key list for a prompt."""
    if not sources:
        return "(no literature sources were pulled)"
    lines = []
    for s in sources:
        cc = (
            f"{s['citation_count']} citations"
            if s.get("citation_count") is not None
            else "citations n/a"
        )
        venue = s.get("venue") or s.get("provider", "")
        lines.append(
            f"- [{s['source_id']}] {s['title']} — {s['authors']} ({s.get('year') or '—'}, "
            f"{venue}, {cc}). {s['url']}"
        )
    return "\n".join(lines)


def build_context(
    question: str,
    findings: list[dict],
    sources: list[dict],
    verdicts: dict | None = None,
) -> str:
    """The single user message handed to the synthesizer (real or mock), budget-trimmed."""
    # Sources before findings: the cite-key block is compact and load-bearing (lose it
    # and nothing resolves), so it must survive trim_to_budget; only the longer findings
    # tail is dropped on overflow.
    context = (
        f"Research question:\n{question}\n\n"
        f"Validated literature sources available for citation (cite ONLY these ids):\n"
        f"{_sources_block(sources)}\n\n"
        f"Signed, refereed findings from the swarm:\n{_findings_digest(findings, verdicts)}\n"
    )
    return context_budget.trim_to_budget(context)


def synthesize(
    question: str,
    findings: list[dict],
    sources: list[dict],
    llm,
    verdicts: dict | None = None,
) -> str:
    """Produce the cited markdown report."""
    context = build_context(question, findings, sources, verdicts)
    resp = llm.create(
        messages=[{"role": "user", "content": context}],
        system=SYNTH_SYSTEM,
        max_tokens=4096,
    )
    return backends.text_of(resp)


# --- referee: adversarial finding check ---------------------------------

REFEREE_SYSTEM = """You are an adversarial referee for a research swarm. Given ONE
finding and its evidence — the code output it ran and/or the sources it cited —
decide whether the evidence actually supports the stated conclusion. Be skeptical:
return 'unsupported' if the conclusion overreaches the evidence, 'uncertain' if the
evidence is thin or indirect, and 'supported' only when the evidence clearly backs
the conclusion. Call record_verdict."""

REFEREE_TOOL = {
    "name": "record_verdict",
    "description": "Record your adjudication of whether the evidence supports the finding.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["supported", "uncertain", "unsupported"],
            },
            "reason": {
                "type": "string",
                "description": "One sentence justifying the verdict.",
            },
        },
        "required": ["verdict", "reason"],
    },
}


def referee(finding: dict, llm) -> dict:
    """Adversarially check one finding against its evidence; return {verdict, reason}."""
    claim = finding.get("claim", {})
    evidence = finding.get("evidence", {})
    exp = evidence.get("experiment") or {}
    srcs = evidence.get("sources", [])
    src_lines = (
        "\n".join(
            f"- [{s['source_id']}] {s['title']} ({s.get('citation_count', '?')} cites)"
            for s in srcs
        )
        or "(none)"
    )
    context = (
        f"Finding by {finding.get('agent_id', '?')}:\n"
        f"Hypothesis: {claim.get('hypothesis', '')}\n"
        f"Conclusion: {claim.get('conclusion', '')}\n\n"
        f"Code output (exit {exp.get('returncode', 'n/a')}):\n{(exp.get('stdout') or '(none)')[:800]}\n\n"
        f"Cited sources:\n{src_lines}"
    )
    resp = llm.create(
        messages=[{"role": "user", "content": context}],
        system=REFEREE_SYSTEM,
        tools=[REFEREE_TOOL],
        tool_choice={"type": "tool", "name": "record_verdict"},
        max_tokens=512,
    )
    out = backends.first_tool_input(resp, "record_verdict") or {}
    return {
        "verdict": out.get("verdict", "uncertain"),
        "reason": out.get("reason", "no verdict returned"),
    }


# --- follow-up questions: the iterative-deepening planner ---------------

FOLLOWUP_SYSTEM = """You are the lead of a research swarm planning the NEXT round of
investigation. Given the question and the findings so far, propose the most valuable
follow-up sub-questions to deepen the research: chase named results, probe gaps left
open, resolve uncertainties or conflicts. Each must be a self-contained instruction a
single worker can pursue alone. Return fewer, sharper questions over many vague ones.
Call propose_follow_ups."""

FOLLOWUP_TOOL = {
    "name": "propose_follow_ups",
    "description": "Return the follow-up sub-questions for the next research round.",
    "input_schema": {
        "type": "object",
        "properties": {
            "follow_ups": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Self-contained follow-up sub-questions, most valuable first.",
            }
        },
        "required": ["follow_ups"],
    },
}


def extract_follow_ups(
    question: str, findings: list[dict], llm, max_followups: int = 3
) -> list[str]:
    """Propose the next round's sub-questions from the findings so far (may be empty)."""
    # Bound the digest: this planning call only needs the gist, and findings accumulate
    # across rounds. trim keeps the leading (earliest-settled) findings.
    digest = context_budget.trim_to_budget(_findings_digest(findings, None))
    resp = llm.create(
        messages=[
            {
                "role": "user",
                "content": f"Question: {question}\n\nFindings so far:\n{digest}",
            }
        ],
        system=FOLLOWUP_SYSTEM,
        tools=[FOLLOWUP_TOOL],
        tool_choice={"type": "tool", "name": "propose_follow_ups"},
        max_tokens=512,
    )
    payload = backends.first_tool_input(resp, "propose_follow_ups") or {}
    return [q for q in payload.get("follow_ups", []) if q][:max_followups]


# --- offline backends ---------------------------------------------------


class MockLeadClient:
    """Returns a canned, question-derived decomposition (no network/key)."""

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=1024):
        """Offline mock twin: return a canned decomposition (no key/network)."""
        question = messages[-1]["content"]
        subtasks = [
            {
                "kind": "verify",
                "task": f"Verify computationally: {question}",
                "rationale": "direct numeric/symbolic screen",
            },
            {
                "kind": "boundary",
                "task": f"Probe special and limiting cases of: {question}",
                "rationale": "boundary behavior often hides counterexamples",
            },
            {
                "kind": "literature",
                "task": f"Find prior work and known results bearing on: {question}",
                "rationale": "ground the claim in literature",
            },
        ]
        return backends.make_response(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "lead1",
                    "name": "propose_subtasks",
                    "input": {"subtasks": subtasks},
                }
            ],
        )


class MockSynthClient:
    """Wraps the real evidence digest into a templated report (no network/key)."""

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=4096):
        """Offline mock twin: return canned follow-up questions (no key/network)."""
        context = messages[-1]["content"]
        report = (
            "# Research Report (offline mock)\n"
            "**Question.** See the question restated from the swarm context below.\n\n"
            "## Approach\n"
            "The lead split the question into independent sub-investigations; workers "
            "verified numerically and grounded claims in literature in parallel.\n\n"
            "## Findings\n"
            "Synthesized from the swarm's signed, hash-chained findings:\n\n"
            f"{context}\n"
            "## Synthesis & Confidence\n"
            "Offline mock: the harness, parallel workers, signed ledger, and citation "
            "plumbing all ran end to end. Run without --mock for a real synthesized answer.\n\n"
            "## Open Questions\n"
            "Replace the mock backend with Claude to obtain a substantive conclusion.\n\n"
            "## References\n"
            "See the arXiv ids listed in the sources block above.\n"
        )
        return backends.make_response("end_turn", [{"type": "text", "text": report}])


class MockRefereeClient:
    """Returns a deterministic 'supported' verdict (no network/key)."""

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=512):
        """Offline mock twin: return a canned referee verdict (no key/network)."""
        return backends.make_response(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "ref1",
                    "name": "record_verdict",
                    "input": {
                        "verdict": "supported",
                        "reason": "Offline mock: the deterministic screen and cited sources are "
                        "consistent with the conclusion.",
                    },
                }
            ],
        )


class MockFollowUpClient:
    """Returns a deterministic follow-up derived from the question (no network/key)."""

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=512):
        """Offline mock twin: return a canned synthesized report (no key/network)."""
        content = messages[-1]["content"]
        first = content.split("\n", 1)[0].replace("Question:", "").strip()[:60]
        return backends.make_response(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "fu1",
                    "name": "propose_follow_ups",
                    "input": {
                        "follow_ups": [f"Probe a boundary case raised by the findings on: {first}"],
                    },
                }
            ],
        )
