"""
The long-paper orchestrator: outline → per-section RAG research → draft → assemble.

    python paper.py --mock "The growth of the Mertens function"          # offline demo
    python paper.py --sections 8 --depth 2 "The growth of the Mertens function"

Pipeline:
  1. OUTLINE   the lead plans a title, abstract, and sections (each a research brief).
  2. PER SECTION, in order:
       a. RESEARCH  run the deepening swarm on the section brief (populates the library).
       b. RETRIEVE  RAG: pull the best-validated sources for the brief from the library,
                    union with the section's own finding sources.
       c. DRAFT     the section writer produces LaTeX grounded in (a)+(b).
       Each section is signed into the ledger.
  3. ASSEMBLE  stitch sections into main.tex + a matching refs.bib; optionally compile PDF.

This is how output scales past a single capped synthesis call: one drafting call per
section. The whole run is signed — outline, every section, and the final paper — and
runs offline under --mock. Heavy by design; size it with --sections/--breadth/--depth.

Output lands in runs/paper-N/ (main.tex, refs.bib, sections/).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import (
    backends,
    checkpoint,
    console,
    crosscheck,
    deepen,
    document,
    editor,
    evidence_graph,
    outline,
    provenance,
    roles,
    sources,
    store,
    validate,
    worker,
    writer,
)

SECTION_SOURCES = 12  # sources offered to each section writer (RAG shortlist)
# Serial coherence mode: carry only the most recent sections forward, so the writer's
# prior-section digest stays bounded instead of growing with every drafted section.
PRIOR_DIGEST_MAX_SECTIONS = 5


def _slug(text: str) -> str:
    """Filesystem-safe slug derived from a title (<=32 chars)."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:32] or "section"


def _canonical_glossary(topic: str, plan: dict) -> str:
    """Deterministic terminology lock: pull "Name (ACRONYM)" pairs from the topic and
    outline so every section writer is told the exact expansion and cannot confabulate
    its own (the failure mode where GPR drifts to "Geo-Path Routing" per section). Uses
    the shared editor.TERM_RE so the lock and the drift check match the same pattern."""
    text = " ".join([topic, plan.get("title", ""), plan.get("abstract", "")])
    seen: dict[str, str] = {}  # acronym -> canonical name (first occurrence wins)
    for name, acro in editor.TERM_RE.findall(text):
        seen.setdefault(acro, " ".join(name.split()))
    return "\n".join(
        f'- "{acro}" ALWAYS means "{name} ({acro})"; never expand {acro} any other way.'
        for acro, name in seen.items()
    )


def _next_paper_dir():
    """Allocate and create the next runs/paper-N/ directory.

    Numbered max(existing index) + 1, never a directory count: once any earlier paper-N
    is deleted, count + 1 points back at a live directory and would clobber it.
    """
    provenance.RUN_DIR.mkdir(exist_ok=True)
    used = [
        int(m.group(1))
        for p in provenance.RUN_DIR.glob("paper-*")
        if p.is_dir() and (m := re.fullmatch(r"paper-(\d+)", p.name))
    ]
    paper_dir = provenance.RUN_DIR / f"paper-{(max(used) + 1) if used else 1}"
    (paper_dir / "sections").mkdir(parents=True, exist_ok=True)
    return paper_dir


def _section_sources(findings: list[dict], brief: str, library) -> list[dict]:
    """RAG: the section's own finding sources, plus the best-validated library matches."""
    chosen: dict[str, dict] = {}
    for f in findings:
        for s in (f.get("evidence") or {}).get("sources", []):
            chosen.setdefault(s["source_id"], s)
    if library.count():
        for ss in validate.rank(library.search(brief, k=SECTION_SOURCES)):
            sd = ss.source.to_dict()
            chosen.setdefault(sd["source_id"], sd)
    return list(chosen.values())[:SECTION_SOURCES]


def _section_figures(findings: list[dict]) -> list[dict]:
    """Figures produced by this section's experiments, de-duplicated by name."""
    figs: dict[str, dict] = {}
    for f in findings:
        for fig in (f.get("evidence") or {}).get("figures", []):
            figs.setdefault(fig["name"], fig)
    return list(figs.values())


def run(
    topic: str,
    *,
    mock: bool,
    n_sections: int,
    breadth: int,
    depth: int,
    max_steps: int,
    resume_dir=None,
    section_workers: int = 3,
) -> None:
    """Generate a multi-section paper: outline -> per-section research/RAG/draft -> edit -> assemble; signed and resumable."""
    if mock:
        provenance.MOCK_TIMESTAMP = provenance.MOCK_EPOCH
    embedder = store.build_embedder(mock)
    provenance.RUN_DIR.mkdir(exist_ok=True)
    library = store.Library(
        provenance.RUN_DIR / f"library-{embedder.name}.db", embedder, offline=mock
    )
    console.log(f"library: {library.count()} source(s) cached  (embedder={embedder.name})")

    # backends (mock twins keep --mock offline)
    # outline + editor run sequentially, so a shared client is fine; the per-section
    # lead/writer clients are built inside _build_section (never shared across threads).
    outline_llm = outline.MockOutlineClient() if mock else backends.ClaudeClient(role="lead")
    editor_llm = editor.MockEditorClient() if mock else backends.ClaudeClient(role="editor")
    crosscheck_llm = crosscheck.MockCrosscheckClient() if mock else backends.build("validator")

    def worker_llm(task: str):
        """Build a worker LLM client for a sub-task (mock or real)."""
        return worker.MockWorkerClient(task) if mock else backends.ClaudeClient(role="worker")

    def follow_llm():
        """Build a follow-up/lead LLM client (mock or real)."""
        return roles.MockFollowUpClient() if mock else backends.ClaudeClient(role="lead")

    # 1. OUTLINE — fresh plan, or resume a prior paper dir from its checkpoint
    if resume_dir:
        cp = checkpoint.load(resume_dir)
        if not cp:
            raise SystemExit(f"no checkpoint found at {resume_dir}")
        # Resolve to absolute: a relative --resume dir (e.g. "runs/paper-17") otherwise
        # breaks the later paper_dir.relative_to(provenance.ROOT) calls with a ValueError.
        paper_dir = Path(resume_dir).resolve()
        topic, plan = cp["topic"], cp["outline"]
        console.log(
            f"resuming {paper_dir} — «{topic[:60]}» "
            f"({len(cp['sections'])}/{len(plan['sections'])} sections already done)"
        )
    else:
        console.log(f"lead: outlining «{topic[:70]}» into up to {n_sections} sections…")
        plan = outline.plan(topic, outline_llm, n_sections=n_sections)
        provenance.record_outline(topic=topic, title=plan["title"], sections=plan["sections"])
        paper_dir = _next_paper_dir()
        cp = checkpoint.init(topic, plan)
        checkpoint.save(paper_dir, cp)
    for s in plan["sections"]:
        console.log(f"  §{s['id']} {s['title']}")

    glossary = _canonical_glossary(topic, plan)
    if glossary:
        console.log("terminology lock:\n" + glossary)

    assets_dir = paper_dir / "figures"
    cp_lock = threading.Lock()
    results: dict[int, dict] = {}  # section_id -> {tex, content_hash, sources}

    # 2a. Reuse already-finished sections from the checkpoint (cheap, in order)
    pending = []
    for sec in plan["sections"]:
        done = checkpoint.completed_section(cp, paper_dir, sec["id"])
        if done:
            results[sec["id"]] = {
                "tex": (paper_dir / done["relpath"]).read_text(),
                "content_hash": done["content_hash"],
                "sources": done["sources"],
            }
            console.emit("writer", "record", f"§{sec['id']} reused from checkpoint")
        else:
            pending.append(sec)

    # 2b. Research + draft each remaining section. Sections are independent, so run
    # them in parallel (bounded); the ledger lock + checkpoint lock keep writes safe,
    # and we reorder by section id before assembly so output stays deterministic.
    def _build_section(sec: dict, prior_digest: str = "") -> tuple[int, dict]:
        # Per-thread clients — never share one LLM wrapper across parallel sections.
        """Research, RAG-retrieve, and draft one section; sign and checkpoint it.
        `prior_digest` (serial mode only) carries earlier sections in for coherence."""
        sec_lead = roles.MockLeadClient() if mock else backends.ClaudeClient(role="lead")
        sec_writer = writer.MockWriterClient() if mock else backends.ClaudeClient(role="writer")
        console.log(
            f"\n=== §{sec['id']} {sec['title']} — researching (breadth={breadth}, depth={depth}) ==="
        )
        findings, _ = deepen.iterative_research(
            sec["brief"],
            breadth=breadth,
            depth=depth,
            mock=mock,
            library=library,
            max_steps=max_steps,
            on_event=console.emit,
            lead=sec_lead,
            worker_client_factory=worker_llm,
            follow_client_factory=follow_llm,
            assets_dir=assets_dir,
        )
        findings = sorted(findings, key=lambda r: (r["agent_id"], r["content_hash"]))
        sources = _section_sources(findings, sec["brief"], library)
        figures = _section_figures(findings)
        tex = writer.draft_section(
            sec,
            findings,
            sources,
            sec_writer,
            figures=figures,
            glossary=glossary,
            prior_digest=prior_digest,
        )
        section_path = paper_dir / "sections" / f"{sec['id']:02d}-{_slug(sec['title'])}.tex"
        section_path.write_bytes(tex.encode())
        sha = hashlib.sha256(tex.encode()).hexdigest()
        rec = provenance.record_section(
            topic=topic,
            section_id=sec["id"],
            title=sec["title"],
            path=str(section_path.relative_to(provenance.ROOT)),
            sha256=sha,
            cites=[document.citekey(s) for s in sources],
        )
        with cp_lock:  # durable after every section
            checkpoint.mark_section(
                cp,
                section_id=sec["id"],
                relpath=str(section_path.relative_to(paper_dir)),
                sha256=sha,
                content_hash=rec["content_hash"],
                sources=sources,
            )
            checkpoint.save(paper_dir, cp)
        console.emit(
            "writer",
            "record",
            f"§{sec['id']} drafted ({len(tex)} chars, {len(sources)} sources, {len(figures)} figure(s))",
        )
        # Bib must cover every source the writer might cite — the shortlist it was shown
        # PLUS any source visible in the findings — so no \cite is left dangling.
        bib_sources = {s["source_id"]: s for s in sources}
        for f in findings:
            for s in (f.get("evidence") or {}).get("sources", []):
                bib_sources.setdefault(s["source_id"], s)
        return sec["id"], {
            "tex": tex,
            "content_hash": rec["content_hash"],
            "sources": list(bib_sources.values()),
        }

    if pending and section_workers == 1:
        # Serial coherence mode (--section-workers 1): draft sections in outline order,
        # carrying a digest of the already-written sections into each writer so it avoids
        # repeating/contradicting them. Trades section-level parallelism for consistency.
        console.log(f"\ndrafting {len(pending)} section(s) sequentially with coherence carryover…")
        prior: list[str] = []
        for sec in plan["sections"]:
            if sec["id"] in results:  # reused from checkpoint — still feed it forward
                tex = results[sec["id"]]["tex"]
            else:
                try:
                    # only the most recent sections, joined on a blank line so an
                    # over-budget digest trims whole entries (not mid-section).
                    digest = "\n\n".join(prior[-PRIOR_DIGEST_MAX_SECTIONS:])
                    _, res = _build_section(sec, prior_digest=digest)
                    results[sec["id"]] = res
                    tex = res["tex"]
                except Exception as exc:  # uncheckpointed → --resume retries it
                    console.emit(
                        "writer",
                        "error",
                        f"§{sec['id']} failed: {exc!r} — rerun with --resume to retry",
                    )
                    continue
            prior.append(
                f"§{sec['id']} {sec['title']}: {editor._strip_latex(tex)[: editor.SUMMARY_CHARS]}"
            )
    elif pending:
        n_par = max(1, min(len(pending), section_workers))
        console.log(f"\ndrafting {len(pending)} section(s) with {n_par} parallel writer(s)…")
        with ThreadPoolExecutor(max_workers=n_par) as pool:
            futures = {pool.submit(_build_section, s): s for s in pending}
            for future in as_completed(futures):
                sec = futures[future]
                try:
                    sid, res = future.result()
                    results[sid] = res
                except (
                    Exception
                ) as exc:  # a failed section stays uncheckpointed → --resume retries it
                    console.emit(
                        "writer",
                        "error",
                        f"§{sec['id']} failed: {exc!r} — rerun with --resume to retry",
                    )

    missing = [s for s in plan["sections"] if s["id"] not in results]
    if missing:
        raise SystemExit(
            f"{len(missing)} section(s) did not complete; rerun with "
            f"--resume {paper_dir.relative_to(provenance.ROOT)} to finish."
        )

    # 2c. Order by the outline so assembly + hashes are deterministic
    ordered = [results[s["id"]] for s in plan["sections"]]
    section_tex = [r["tex"] for r in ordered]
    section_hashes = [r["content_hash"] for r in ordered]
    all_sources: dict[str, dict] = {}
    for r in ordered:
        for s in r["sources"]:
            all_sources.setdefault(s["source_id"], s)

    # 2.5 EDITOR: abstract + introduction + conclusion from the drafted sections,
    # plus a cross-section coherence review — what makes the parts read as one paper.
    console.log("\neditor: writing abstract / introduction / conclusion + coherence review…")
    digest = editor.summarize_sections(
        [
            {"id": s["id"], "title": s["title"], "tex": t}
            for s, t in zip(plan["sections"], section_tex, strict=True)
        ]
    )
    front = editor.edit(plan["title"], plan["abstract"], digest, editor_llm)
    # Deterministic coherence checks (embedding redundancy + acronym-expansion drift),
    # reusing the RAG embedder. Merged with the editor LLM's notes and signed into the
    # ledger; they never alter the signed section text.
    det_notes = editor.coherence_notes(
        [
            {"id": s["id"], "title": s["title"], "tex": t}
            for s, t in zip(plan["sections"], section_tex, strict=True)
        ],
        embedder,
    )
    all_notes = front["coherence_notes"] + det_notes
    provenance.record_edit(
        topic=topic,
        abstract=front["abstract"],
        coherence_notes=all_notes,
    )
    for note in all_notes:
        console.emit(
            "editor",
            "record",
            f"coherence ({note.get('severity', '?')}): {note.get('issue', '')[:90]}",
        )

    # 3. ASSEMBLE — introduction, body sections, conclusion, under the editor's abstract
    console.log("\nassembling main.tex + refs.bib…")
    body = [front["introduction"], *section_tex, front["conclusion"]]
    main_tex = document.assemble_latex(plan["title"], front["abstract"], body)

    # Citation canonicalization + guard (all deterministic). Collapse the same paper
    # harvested under two provider ids into one reference (#7), repair a mangled \cite
    # key to its unique retrieved source (#6), and drop any \cite the swarm never
    # retrieved so no dangling reference reaches the PDF. Dropped keys are still
    # reported, not buried.
    deduped, dup_remap = document.dedupe_sources(list(all_sources.values()))
    canon_keyed = {document.citekey(s): s for s in deduped}
    cite_keys = {
        k.strip() for c in re.findall(r"\\cite\{([^}]+)\}", main_tex) for k in c.split(",")
    }
    resolve: dict[str, str | None] = {}
    unresolved = []
    for k in cite_keys:
        canon = dup_remap.get(k, k)
        if canon in canon_keyed:
            resolve[k] = canon
        elif (repaired := document.repair_key(canon, canon_keyed)) is not None:
            resolve[k] = repaired
        else:
            resolve[k] = None
            unresolved.append(k)
    unresolved.sort()
    main_tex = document.rewrite_citations(main_tex, resolve)
    (paper_dir / "main.tex").write_bytes(main_tex.encode())
    main_sha = hashlib.sha256(main_tex.encode()).hexdigest()

    # Lean bibliography: ONLY the (deduped, resolved) sources actually cited.
    final_keys = sorted({resolve[k] for k in cite_keys if resolve[k]})
    cited_sources = [canon_keyed[k] for k in final_keys]
    (paper_dir / "refs.bib").write_bytes(document.write_bib(cited_sources).encode())

    if unresolved:
        console.emit(
            "guard",
            "error",
            "unresolved citations dropped (not retrieved): " + ", ".join(unresolved),
        )
    citation_check = {"cited": len(cite_keys), "unresolved": unresolved}

    # Whole-document consistency review (advisory, signed). Reads the assembled paper for
    # cross-section defects the per-section pass can't see: contradictory quantities,
    # inconsistent formulas, proven-vs-unproven conflicts. Backend-agnostic; offline under --mock.
    crosscheck_findings = crosscheck.review(main_tex, crosscheck_llm)
    for f in crosscheck_findings:
        console.emit(
            "crosscheck",
            "record",
            f"{f.get('severity', '?')}: {f.get('issue', '')[:90]}",
        )

    # Deterministic contradiction graph (numeric divergence + proven/open) — can't be fooled by
    # fluent prose, so it complements the LLM cross-check. Advisory, signed.
    graph_findings = evidence_graph.check(main_tex)
    for f in graph_findings:
        console.emit("evidence-graph", "record", f"{f['severity']}: {f['issue'][:90]}")

    rec = provenance.record_paper(
        topic=topic,
        path=str((paper_dir / "main.tex").relative_to(provenance.ROOT)),
        sha256=main_sha,
        title=plan["title"],
        section_hashes=section_hashes,
        sources=list(all_sources.values()),
        checks={
            "citation_check": citation_check,
            "crosscheck": crosscheck_findings,
            "evidence_graph": graph_findings,
        },
    )
    pdf_status = document.compile_pdf(paper_dir)

    rel = paper_dir.relative_to(provenance.ROOT)
    words = sum(len(t.split()) for t in section_tex)
    pdf_line = {
        "compiled": f"compiled {rel}/main.pdf",
        "no-toolchain": "no LaTeX toolchain — .tex/.bib ready for post-production",
        "failed": "LaTeX toolchain present but compile failed — .tex/.bib ready for post-production",
    }[pdf_status]
    g = console.GREEN
    r = console.RESET
    print(
        f"\n{g}[paper]{r} {rel}/main.tex  (sha256 {main_sha[:16]}…)\n"
        f"{g}[paper]{r} {len(section_tex)} section(s) + intro/conclusion, ~{words} words, "
        f"{len(cited_sources)} cited source(s) in refs.bib ({len(all_sources)} retrieved)\n"
        f"{g}[editor]{r} {len(all_notes)} coherence note(s)\n"
        f"{g}[crosscheck]{r} {len(crosscheck_findings)} consistency finding(s)\n"
        f"{g}[evidence-graph]{r} {len(graph_findings)} deterministic contradiction(s)\n"
        f"{g}[guard]{r} "
        + (
            console.paint(console.RED, f"{len(unresolved)} unresolved citation(s)")
            if unresolved
            else f"all {len(cite_keys)} citation(s) resolve to retrieved sources"
        )
        + "\n"
        f"{g}[pdf]{r} {pdf_line}\n"
        f"{g}[ledger]{r} paper recorded as #{rec['id']}, bound to {len(section_hashes)} section(s)."
    )
    print(f"\n{console.DIM}— paper complete. verify with: python verify.py —{r}")


def main() -> None:
    """CLI entry point: parse args and run the long-paper pipeline."""
    ap = argparse.ArgumentParser(description="Generate a long, sectioned research paper (LaTeX).")
    ap.add_argument("topic", nargs="?", help="the paper topic (omit when using --resume)")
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
    ap.add_argument("--sections", type=int, default=6, help="max sections (default 6)")
    ap.add_argument(
        "--breadth", type=int, default=3, help="workers per section round 0 (default 3)"
    )
    ap.add_argument("--depth", type=int, default=1, help="deepening rounds per section (default 1)")
    ap.add_argument("--max-steps", type=int, default=worker.MAX_STEPS, help="tool steps per worker")
    ap.add_argument(
        "--section-workers",
        type=int,
        default=3,
        help="sections drafted in parallel (default 3; 1 = sequential)",
    )
    ap.add_argument("--resume", metavar="DIR", help="resume a paper dir, e.g. runs/paper-2")
    ap.add_argument(
        "--model",
        metavar="ID",
        help="use one model for every role, e.g. claude-opus-4-8 (best) or claude-sonnet-5; "
        "per-role RESEARCH_AGENT_*_MODEL env vars still take precedence",
    )
    args = ap.parse_args()
    if args.model:
        backends.set_model_override(args.model)
    if args.offline:
        os.environ[sources.ENV_OFFLINE] = "1"
    if not args.topic and not args.resume:
        ap.error("provide a topic, or --resume DIR to continue a prior run")
    run(
        args.topic or "",
        mock=args.mock,
        n_sections=max(1, args.sections),
        breadth=max(1, args.breadth),
        depth=max(1, args.depth),
        max_steps=args.max_steps,
        resume_dir=args.resume,
        section_workers=max(1, args.section_workers),
    )


if __name__ == "__main__":
    main()
