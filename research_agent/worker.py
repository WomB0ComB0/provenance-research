"""
A worker agent: the ReAct loop, made reusable for the swarm.

One worker owns one sub-question. It thinks, gathers evidence with two tools —
`run_python` (symbolic/numeric verification) and `search_literature` (arXiv
grounding) — iterates, and signs a finding into the shared ledger when the
evidence is clear. The harness attaches the *real* tool evidence to that
finding, so the record reflects what actually ran and what was actually read,
not what the model asserts.

`run_worker` is backend-agnostic: hand it a real ClaudeClient or a scripted
MockWorkerClient. All loop state is local to the call, so many workers can run
in parallel threads safely. Events stream to an optional `on_event(agent_id,
kind, text)` callback so the orchestrator can interleave live swarm output.

Called by: swarm.py (parallel workers), agent.py (single-agent CLI).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import backends, facts, fulltext, literature, novelty, provenance, tools

MAX_STEPS = 18

# Caps on what a run_python result contributes to the GROWING ReAct history (it is
# re-sent every step). The full, uncapped output still lives in last_experiment and is
# what gets signed into the ledger as evidence — only the in-conversation copy is bounded.
TOOL_RESULT_STDOUT_CHARS = 2000
TOOL_RESULT_STDERR_CHARS = 300

WORKER_SYSTEM = """You are a worker in a research swarm, assigned ONE sub-question.
Work only on your sub-question — other workers cover the rest.
1. State a falsifiable hypothesis for your sub-question.
2. Gather evidence:
   - run_python to verify computationally (sympy for symbolic algebra, mpmath for
     arbitrary precision, numpy for numerics). Prefer the smallest deterministic
     check that could disconfirm the claim. Set random seeds. Print key numbers.
   - search_literature to ground the claim in prior work and collect citable arXiv ids.
   - read_source to read a promising paper's ACTUAL text (not just its abstract)
     before you rely on it.
3. Iterate if the result is ambiguous or the code errored.
4. Be efficient: a few targeted experiments, searches, and reads are enough — do NOT
   keep exploring until you run out of steps. Once your evidence is sufficient, stop
   gathering and record.
5. ALWAYS call record_finding YOURSELF before you stop — even if your sub-question is
   open or you only gathered literature. Record what IS established, what remains open,
   and cite the source ids ([arXiv:...], [doi:...]) you relied on. Include `learnings`:
   the atomic, source-bound facts you established. Recording is the goal, not exploring;
   never burn your whole step budget without recording a finding."""


@dataclass(frozen=True)
class WorkerResult:
    """What one worker produced: its signed findings and the sources it pulled."""

    agent_id: str
    task: str
    findings: list[dict] = field(default_factory=list)  # ledger records
    sources: list[literature.Source] = field(default_factory=list)


def _noop(agent_id: str, kind: str, text: str) -> None:  # default event sink
    """Default no-op event callback."""
    pass


def run_worker(
    *,
    task: str,
    llm,
    agent_id: str,
    offline: bool = False,
    max_steps: int = MAX_STEPS,
    on_event=None,
    library=None,
    assets_dir=None,
) -> WorkerResult:
    """Run the loop for one sub-question and return the worker's signed findings."""
    emit = on_event or _noop
    messages = [{"role": "user", "content": task}]
    last_experiment: dict | None = None
    sources: dict[str, literature.Source] = {}  # keyed by source_id to dedupe
    reads: dict[str, dict] = {}  # source_id -> proof of what was read
    figures: list[dict] = []  # captured figures (name, sha256, bytes)
    findings: list[dict] = []

    for _ in range(max_steps):
        resp = llm.create(messages=messages, system=WORKER_SYSTEM, tools=tools.TOOL_SCHEMAS)

        for block in resp.content:
            if block.type == "text" and block.text.strip():
                emit(agent_id, "think", block.text.strip())

        if resp.stop_reason != "tool_use":
            break

        messages.append(
            {
                "role": "assistant",
                "content": [backends.block_to_dict(b) for b in resp.content],
            }
        )

        results = []
        for block in backends.tool_uses(resp):
            if block.name == "run_python":
                last_experiment = tools.run_python(block.input["code"], assets_dir=assets_dir)
                figs = last_experiment.get("figures", [])
                figures.extend(figs)
                fig_note = f"  +{len(figs)} figure(s)" if figs else ""
                emit(
                    agent_id,
                    "run_python",
                    f"exit={last_experiment['returncode']}{fig_note}\n"
                    f"{last_experiment['stdout'].rstrip()}",
                )
                payload = json.dumps(
                    {
                        # bounded for the history; full output stays in last_experiment
                        # → provenance.record_finding (the signed ledger evidence).
                        "stdout": last_experiment["stdout"][-TOOL_RESULT_STDOUT_CHARS:],
                        "stderr": last_experiment["stderr"][:TOOL_RESULT_STDERR_CHARS],
                        "returncode": last_experiment["returncode"],
                        "figures": [f["name"] for f in figs],
                    }
                )

            elif block.name == "search_literature":
                query = block.input["query"]
                n = max(
                    1,
                    min(
                        int(block.input.get("max_results") or literature.DEFAULT_MAX_RESULTS),
                        10,
                    ),
                )
                hits = literature.search(query, max_results=n, offline=offline, library=library)
                for s in hits:
                    sources[s.source_id] = s
                emit(agent_id, "search_literature", f"{query!r} → {len(hits)} source(s)")
                payload = literature.format_for_tool(hits)

            elif block.name == "read_source":
                sid = block.input["source_id"]
                known = sources.get(sid)
                res = fulltext.fetch(
                    sid,
                    offline=offline,
                    fallback_summary=known.summary if known else "",
                    url=known.url if known else "",
                )
                reads[sid] = {
                    "sha256": res["sha256"],
                    "chars": res["chars"],
                    "ok": res["ok"],
                }
                emit(
                    agent_id,
                    "read_source",
                    f"{sid} → {res['chars']} chars (ok={res['ok']})",
                )
                payload = res["text"][:6000]

            elif block.name == "record_finding":
                if last_experiment is None and not sources and not reads:
                    payload = "ERROR: run an experiment, search literature, or read a source first."
                else:
                    # A fact may cite a source the worker searched OR one it read in full.
                    valid_ids = set(sources) | set(reads)
                    learnings = facts.coerce(
                        block.input.get("learnings"), valid_source_ids=valid_ids
                    )
                    src_dicts = [s.to_dict() for s in sources.values()]
                    conclusion = block.input["conclusion"]
                    evidence = {
                        "experiment": last_experiment,
                        "sources": src_dicts,
                        "learnings": [lr.to_dict() for lr in learnings],
                        "read": reads,
                        "figures": figures,
                        # how original is this vs. the prior work the worker could find?
                        "novelty": (
                            novelty.score(conclusion, src_dicts, library.embedder)
                            if library
                            else None
                        ),
                    }
                    rec = provenance.record_finding(
                        task=task,
                        hypothesis=block.input["hypothesis"],
                        conclusion=block.input["conclusion"],
                        evidence=evidence,
                        agent_id=agent_id,
                    )
                    findings.append(rec)
                    emit(
                        agent_id,
                        "record",
                        f"#{rec['id']}  {len(learnings)} fact(s)  hash={rec['content_hash'][:16]}…",
                    )
                    payload = json.dumps(
                        {
                            "recorded": True,
                            "id": rec["id"],
                            "content_hash": rec["content_hash"],
                        }
                    )

            else:
                payload = f"ERROR: unknown tool {block.name}"

            results.append({"type": "tool_result", "tool_use_id": block.id, "content": payload})

        messages.append({"role": "user", "content": results})

    # Safety net: a worker that gathered evidence but stopped without recording
    # (common for open problems with no clean computational test) still gets one
    # signed finding, so its sources are attributed and bound into the report.
    if not findings and (last_experiment is not None or sources or reads):
        cited = ", ".join(list(sources)[:6]) or "none"
        tail = ((last_experiment or {}).get("stdout") or "").strip()[-700:]
        rec = provenance.record_finding(
            task=task,
            hypothesis=task[:160],
            conclusion=(
                "Step-limited auto-capture: the worker gathered evidence but ran out of steps "
                "before recording an explicit finding. "
                + (f"Last experiment output (tail): {tail} " if tail else "")
                + f"Cited sources: {cited}."
            ),
            evidence={
                "experiment": last_experiment,
                "sources": [s.to_dict() for s in sources.values()],
                "learnings": [],
                "read": reads,
                "figures": figures,
                "novelty": None,  # step-limited auto-capture — novelty not assessed
            },
            agent_id=agent_id,
        )
        findings.append(rec)
        emit(agent_id, "record", f"#{rec['id']} (auto)  hash={rec['content_hash'][:16]}…")

    return WorkerResult(
        agent_id=agent_id, task=task, findings=findings, sources=list(sources.values())
    )


# --- offline backend ----------------------------------------------------

_MOCK_CODE = """\
# deterministic screen: sum of the first n odd numbers == n**2
for n in (1, 5, 25, 100):
    s = sum(2 * k - 1 for k in range(1, n + 1))
    print(f"n={n:>4}  sum_odds={s:>6}  n^2={n * n:>6}  match={s == n * n}")
"""


class MockWorkerClient:
    """Scripted: think → run_python → search → read_source → record(+facts) → stop."""

    _READ_ID = "arXiv:2308.00001"  # an id in the offline source + fulltext fixtures

    def __init__(self, task: str):
        """Initialize the offline mock worker client for `task`."""
        self.task = task
        self.step = 0

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=2048):
        """Offline mock twin: emit canned tool calls then a finding (no key/network)."""
        self.step += 1
        if self.step == 1:
            return backends.make_response(
                "tool_use",
                [
                    {
                        "type": "text",
                        "text": f"Hypothesis for «{self.task[:70]}»: the claim holds; "
                        "I'll screen it numerically first.",
                    },
                    {
                        "type": "tool_use",
                        "id": "m1",
                        "name": "run_python",
                        "input": {"code": _MOCK_CODE},
                    },
                ],
            )
        if self.step == 2:
            return backends.make_response(
                "tool_use",
                [
                    {
                        "type": "text",
                        "text": "Numbers are consistent. Grounding it in prior work.",
                    },
                    {
                        "type": "tool_use",
                        "id": "m2",
                        "name": "search_literature",
                        "input": {"query": self.task[:80], "max_results": 2},
                    },
                ],
            )
        if self.step == 3:
            return backends.make_response(
                "tool_use",
                [
                    {
                        "type": "text",
                        "text": "Reading the most relevant source in full before relying on it.",
                    },
                    {
                        "type": "tool_use",
                        "id": "m3",
                        "name": "read_source",
                        "input": {"source_id": self._READ_ID},
                    },
                ],
            )
        if self.step == 4:
            return backends.make_response(
                "tool_use",
                [
                    {
                        "type": "text",
                        "text": "Evidence is consistent and the source corroborates it. Recording.",
                    },
                    {
                        "type": "tool_use",
                        "id": "m4",
                        "name": "record_finding",
                        "input": {
                            "hypothesis": self.task[:140],
                            "conclusion": "Supported: the deterministic numeric screen matched the claim, "
                            "and the cited prior work corroborates it.",
                            "learnings": [
                                {
                                    "fact": self.task[:120],
                                    "source_ids": [self._READ_ID],
                                    "confidence": 0.7,
                                },
                            ],
                        },
                    },
                ],
            )
        return backends.make_response(
            "end_turn", [{"type": "text", "text": "Sub-question done; finding logged."}]
        )
