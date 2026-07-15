"""
Single research agent — one worker loop run directly on one question.

    # Watch the loop + ledger work offline (no key, no tokens, no network):
    python agent.py --mock "Does the sample mean of Bernoulli(0.3) converge to 0.3 as n grows?"

    # Real run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python agent.py "Is quicksort faster than mergesort on already-sorted input?"

This is a thin CLI over worker.run_worker — the same agent the swarm dispatches,
just one of it. For the multi-agent version that decomposes a question and runs
many workers in parallel into the same signed ledger, see swarm.py.
"""

from __future__ import annotations

import argparse

from . import backends, console, worker

_KIND_LABEL = {
    "think": "agent",
    "run_python": "run_python",
    "search_literature": "literature",
    "record": "ledger",
}


def _show(agent_id: str, kind: str, text: str) -> None:
    """Pretty-print one worker event to the terminal, colored by kind."""
    color = console.KIND_COLOR.get(kind, "")
    label = _KIND_LABEL.get(kind, kind)
    lead = "\n" if kind == "think" else ""
    print(f"{lead}{color}[{label}]{console.RESET} {text}")


def run(task: str, mock: bool) -> None:
    """Run a single worker on `question`, stream its events, and print the finding."""
    llm = worker.MockWorkerClient(task) if mock else backends.ClaudeClient()
    result = worker.run_worker(task=task, llm=llm, agent_id="agent", offline=mock, on_event=_show)
    print(
        f"\n{console.DIM}— run complete: {len(result.findings)} finding(s), "
        f"{len(result.sources)} source(s). verify with: python verify.py —{console.RESET}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run a single research agent on one question.")
    ap.add_argument("task", help="the research question")
    ap.add_argument(
        "--mock",
        action="store_true",
        help="use the scripted backend (no API key needed)",
    )
    args = ap.parse_args()
    run(args.task, args.mock)
