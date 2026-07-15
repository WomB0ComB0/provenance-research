"""
The swarm orchestrator.

    python swarm.py "Is the sum of the first n odd numbers always n^2?"
    python swarm.py --mock "..."        # offline dry-run: no key, no tokens, no network

Pipeline:
  1. LEAD       decomposes the question into independent sub-investigations.
  2. WORKERS    run in parallel (one thread each), every worker its own ReAct
                loop with run_python + search_literature, each signing findings
                into the shared, hash-chained ledger.
  3. SYNTHESIZER reads every finding + source and writes a cited markdown report,
                which is itself recorded and hash-bound to the findings it cites.

Worker output is interleaved live, prefixed by agent id. The ledger write lock
(see provenance.py) keeps the parallel appends from forking the chain.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import (
    backends,
    console,
    deepen,
    evaluate,
    provenance,
    roles,
    sources,
    store,
    validate,
    worker,
)

_MAX_CONCURRENCY = 8  # ceiling on parallel referee threads (one per finding otherwise)


# --- orchestration ------------------------------------------------------


def _next_report_path():
    """Allocate the next runs/report-N.md path."""
    provenance.RUN_DIR.mkdir(exist_ok=True)
    existing = list(provenance.RUN_DIR.glob("report-*.md"))
    return provenance.RUN_DIR / f"report-{len(existing) + 1}.md"


def run(question: str, *, mock: bool, breadth: int, depth: int, max_steps: int) -> None:
    # --- shared vector library (caches every source, across rounds + runs) ---
    """Run the deepening swarm on `question`, producing a signed, citation-guarded report plus a quality score."""
    if mock:  # fixed timestamps → the ledger + library are byte-reproducible offline
        provenance.MOCK_TIMESTAMP = provenance.MOCK_EPOCH
    embedder = store.build_embedder(mock)
    provenance.RUN_DIR.mkdir(exist_ok=True)
    library = store.Library(
        provenance.RUN_DIR / f"library-{embedder.name}.db", embedder, offline=mock
    )
    console.log(f"library: {library.count()} source(s) cached  (embedder={embedder.name})")

    # --- iterative deepening: lead → parallel workers, round after round ---
    lead = roles.MockLeadClient() if mock else backends.ClaudeClient(role="lead")

    def worker_llm(task: str):
        """Build a worker LLM client for a sub-task (mock or real)."""
        return worker.MockWorkerClient(task) if mock else backends.ClaudeClient(role="worker")

    def follow_llm():
        """Build a follow-up/lead LLM client (mock or real)."""
        return roles.MockFollowUpClient() if mock else backends.ClaudeClient(role="lead")

    console.log(f"researching «{question[:70]}»  (breadth={breadth}, depth={depth})\n")
    all_findings, _results = deepen.iterative_research(
        question,
        breadth=breadth,
        depth=depth,
        mock=mock,
        library=library,
        max_steps=max_steps,
        on_event=console.emit,
        lead=lead,
        worker_client_factory=worker_llm,
        follow_client_factory=follow_llm,
    )
    # Order by stable agent_id (+ content_hash) — thread scheduling only affects
    # the ledger id, so sorting on it would make the report non-reproducible.
    findings = sorted(all_findings, key=lambda rec: (rec["agent_id"], rec["content_hash"]))

    # --- referee guard: adjudicate each finding against its evidence (in parallel) ---
    verdicts: dict[str, dict] = {}
    if findings:
        console.log("\nreferee: adjudicating findings against their evidence…")
        with ThreadPoolExecutor(max_workers=min(len(findings), _MAX_CONCURRENCY)) as pool:
            ref_futures = {
                pool.submit(
                    roles.referee,
                    f,
                    (roles.MockRefereeClient() if mock else backends.ClaudeClient(role="referee")),
                ): f
                for f in findings
            }
            for future in as_completed(ref_futures):
                f = ref_futures[future]
                try:
                    v = future.result()
                except Exception as exc:
                    v = {"verdict": "uncertain", "reason": f"referee error: {exc!r}"}
                verdicts[f["content_hash"]] = {
                    **v,
                    "finding_id": f["id"],
                    "agent_id": f["agent_id"],
                }
                console.emit("referee", "record", f"finding #{f['id']} → {v['verdict']}")

    # --- sources for the report + the authoritative "retrieved" set for the guard ---
    # Workers' own cited sources are the ground truth of what was retrieved; the
    # library adds best-ranked extras for breadth. The guard validates against the
    # FULL retrieved set, not just the displayed shortlist, so a real citation that
    # didn't make the top list isn't wrongly flagged.
    finding_sources: dict[str, dict] = {}
    retrieved_ids: set[str] = set()
    for f in findings:
        ev = f.get("evidence") or {}
        for s in ev.get("sources", []):
            finding_sources.setdefault(s["source_id"], s)
            retrieved_ids.add(s["source_id"])
        retrieved_ids.update((ev.get("read") or {}).keys())

    report_sources = list(finding_sources.values())
    if library.count():
        for ss in validate.rank(library.search(question, k=20)):
            sd = ss.source.to_dict()
            if sd["source_id"] not in finding_sources:
                report_sources.append(sd)
    report_sources = report_sources[:24]
    retrieved_ids.update(s["source_id"] for s in report_sources)

    console.log(
        f"\nswarm: {len(findings)} signed finding(s), {len(report_sources)} validated source(s)."
    )

    # --- synthesize the cited report ---
    console.log("synthesizer: writing the cited report…")
    synth = roles.MockSynthClient() if mock else backends.ClaudeClient(role="synth")
    report_md = roles.synthesize(question, findings, report_sources, synth, verdicts=verdicts)

    # --- citation guard: every cited id must be a source we actually retrieved ---
    citation_check = validate.resolve_citations(report_md, report_sources, extra_ids=retrieved_ids)
    if citation_check["unresolved"]:
        console.emit(
            "guard",
            "error",
            "unresolved citations (not in retrieved set): "
            + ", ".join(citation_check["unresolved"]),
        )

    score = evaluate.score_run(findings, report_md, report_sources, verdicts)

    path = _next_report_path()
    report_bytes = report_md.encode()
    path.write_bytes(report_bytes)  # encode explicitly so the on-disk bytes match the hash
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    checks = {
        "referee": {h: v["verdict"] for h, v in verdicts.items()},
        "citation_check": citation_check,
        "score": score,
    }
    rec = provenance.record_report(
        task=question,
        report_path=str(path.relative_to(provenance.ROOT)),
        report_sha256=report_sha,
        summary=question[:200],
        cites=[f["content_hash"] for f in findings],
        sources=report_sources,
        checks=checks,
    )

    tally: dict[str, int] = {}
    for v in verdicts.values():
        tally[v["verdict"]] = tally.get(v["verdict"], 0) + 1
    tally_str = (
        ", ".join(
            f"{n} {k}"
            for k, v in (
                ("supported", "supported"),
                ("uncertain", "uncertain"),
                ("unsupported", "unsupported"),
            )
            for n in [tally.get(k, 0)]
            if n
        )
        or "none"
    )
    cc = citation_check
    guard_line = (
        f"all {len(cc['resolved'])} citation(s) resolve to retrieved sources"
        if not cc["unresolved"]
        else console.paint(console.RED, f"{len(cc['unresolved'])} unresolved citation(s)")
    )

    g = console.GREEN
    r = console.RESET
    print(
        f"\n{g}[report]{r} {path.relative_to(provenance.ROOT)}  (sha256 {report_sha[:16]}…)\n"
        f"{g}[ledger]{r} report recorded as #{rec['id']}, bound to {len(findings)} finding(s).\n"
        f"{g}[referee]{r} verdicts: {tally_str}.\n"
        f"{g}[eval]{r} {evaluate.format_score(score)}\n"
        f"{g}[guard]{r} {guard_line}.  library now holds {library.count()} source(s)."
    )
    print(
        f"\n{console.DIM}— swarm complete. read the report above; verify with: python verify.py —{r}"
    )


def main() -> None:
    """CLI entry point: parse args and run the deepening swarm."""
    ap = argparse.ArgumentParser(description="Run a swarm of research agents on one question.")
    ap.add_argument("question", help="the research question")
    ap.add_argument(
        "--mock",
        action="store_true",
        help="offline dry-run (no key, no tokens, no network)",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="real offline run: real embeddings, no provider network -> cached library only",
    )
    ap.add_argument(
        "--breadth",
        "--workers",
        type=int,
        default=4,
        dest="breadth",
        help="parallel workers / sub-tasks in round 0 (default 4)",
    )
    ap.add_argument(
        "--depth",
        type=int,
        default=1,
        help="rounds of iterative deepening; breadth halves each round (default 1)",
    )
    ap.add_argument("--max-steps", type=int, default=worker.MAX_STEPS, help="tool steps per worker")
    args = ap.parse_args()
    if args.offline:
        os.environ[sources.ENV_OFFLINE] = "1"
    run(
        args.question,
        mock=args.mock,
        breadth=max(1, args.breadth),
        depth=max(1, args.depth),
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
