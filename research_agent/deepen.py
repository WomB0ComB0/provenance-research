"""
Iterative deepening: turn the one-shot fan-out into a depth-controlled tree.

Inspired by dzhng/deep-research's `deepResearch` recursion (breadth/depth with
learnings carryover) and gpt-researcher's breadth/depth tree. Our swarm fanned
out exactly once; a worker that surfaced a promising thread (a named theorem, a
counterexample lead) had no way to chase it. `iterative_research` wraps the
existing round in a loop:

  round 0   = lead.decompose → parallel workers (unchanged behavior)
  round r+1 = follow-up questions distilled from round r's findings → workers,
              with breadth halved each round (search wide, then narrow)

Findings accumulate across rounds; the shared `Library` carries sources forward,
so each round reuses what earlier rounds retrieved. Every round's plan is signed
into the ledger (`record_round_plan`) so the research *tree* is auditable, and
every finding is signed exactly as before. With depth=1 the path is identical to
the single-round swarm, so the offline --mock output stays byte-stable.

Called by: swarm.py (run).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from . import provenance, roles, worker

MAX_CONCURRENCY = 8  # ceiling on parallel worker threads per round (large --breadth)


def _run_round(
    subtasks: list[dict],
    *,
    round_index: int,
    mock: bool,
    library,
    max_steps: int,
    on_event,
    worker_client_factory,
    assets_dir=None,
) -> list:
    """Fan out one round's sub-tasks across parallel worker threads."""
    results = []
    with ThreadPoolExecutor(max_workers=max(1, min(len(subtasks), MAX_CONCURRENCY))) as pool:
        futures = {
            pool.submit(
                worker.run_worker,
                task=st["task"],
                llm=worker_client_factory(st["task"]),
                agent_id=f"r{round_index}-worker-{i}",
                offline=mock,
                max_steps=max_steps,
                on_event=on_event,
                library=library,
                assets_dir=assets_dir,
            ): f"r{round_index}-worker-{i}"
            for i, st in enumerate(subtasks, 1)
        }
        for future in as_completed(futures):
            agent_id = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # one worker failing shouldn't sink the round
                on_event(agent_id, "error", f"worker crashed: {exc!r}")
    return results


def iterative_research(
    question: str,
    *,
    breadth: int,
    depth: int,
    mock: bool,
    library,
    max_steps: int,
    on_event,
    lead,
    worker_client_factory,
    follow_client_factory,
    assets_dir=None,
) -> tuple[list[dict], list]:
    """
    Run up to `depth` rounds of research, halving breadth each round. Returns
    (all findings across rounds, all WorkerResults across rounds).
    """
    all_findings: list[dict] = []
    all_results: list = []
    subtasks = roles.decompose(question, lead, max_subtasks=breadth)

    for round_index in range(depth):
        provenance.record_round_plan(
            question=question,
            round_index=round_index,
            subtasks=[s["task"] for s in subtasks],
        )
        on_event(
            "lead",
            "record",
            f"round {round_index}: dispatching {len(subtasks)} sub-task(s)",
        )

        results = _run_round(
            subtasks,
            round_index=round_index,
            mock=mock,
            library=library,
            max_steps=max_steps,
            on_event=on_event,
            worker_client_factory=worker_client_factory,
            assets_dir=assets_dir,
        )
        all_results.extend(results)
        round_findings = [rec for r in results for rec in r.findings]
        all_findings.extend(round_findings)

        if round_index == depth - 1:
            break

        next_breadth = max(1, breadth // 2)
        # Plan over ALL findings so far (not just this round) so later rounds don't
        # re-explore ground already covered — the "learnings carryover" idea.
        follow_ups = roles.extract_follow_ups(
            question, all_findings, follow_client_factory(), max_followups=next_breadth
        )
        if not follow_ups:
            on_event("lead", "record", "no follow-ups proposed; deepening stops early")
            break
        breadth = next_breadth
        subtasks = [{"kind": "follow_up", "task": q} for q in follow_ups]
        on_event(
            "lead",
            "think",
            f"round {round_index + 1} follow-ups: " + " | ".join(follow_ups),
        )

    return all_findings, all_results
