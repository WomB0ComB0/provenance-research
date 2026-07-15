# provenance-research

> A **signed, RAG-grounded research swarm** — and long-paper generator — for math-y / deeptech questions.

A **lead** decomposes a question; a pool of **workers** runs in parallel — verifying claims in code, grounding them in real literature (arXiv + OpenAlex + Semantic Scholar), and **reading papers in full** — distilling **atomic, source-bound facts**. An adversarial **referee** grades every finding, the lead spins up **follow-up rounds** to chase open threads, and a **synthesizer** writes a **citation-guarded report**. Every finding, round plan, and report is signed into a **tamper-evident, hash-chained ledger**, and each run gets a single **quality score** so improvements are measurable. `paper.py` reuses the whole swarm as a per-section subroutine to assemble a multi-section **LaTeX paper**, then runs it through three signed review layers — a citation guard, an LLM cross-check (Claude or Gemini), and a deterministic contradiction graph — before compiling the PDF.

Runs fully offline in `--mock` (no key, no tokens, no network, deterministic) so you can watch the entire pipeline before spending anything.

```
Python ≥ 3.11 · embeddings local (fastembed/ONNX) · ed25519-signed ledger · offline --mock
```

## Contents

- [System at a glance](#system-at-a-glance)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [The swarm](#the-swarm)
- [The worker loop](#the-worker-loop)
- [RAG &amp; the vector library](#rag--the-vector-library)
- [Long-form papers](#long-form-papers-paperpy)
- [Provenance &amp; integrity](#provenance--integrity)
- [Your own corpus](#your-own-corpus--rag-ingestpy)
- [Tuning, cost &amp; hardening](#tuning-cost--hardening)
- [Layout](#layout)
- [Security](#security)
- [Extending](#extending)
- [Module reference](#module-reference)

---

## System at a glance

Three entry points share one engine; everything touches the vector library and the signed ledger.

```mermaid
flowchart TB
    topic(["Topic / question"]):::in
    corpus(["Your PDFs / notes"]):::in -.->|ingest.py| lib[("Vector library<br/>SQLite + embeddings")]:::rag

    topic --> E
    subgraph E["Entry points"]
      direction LR
      A["agent.py<br/>one worker"]:::e
      S["swarm.py<br/>cited report"]:::e
      P["paper.py<br/>LaTeX paper"]:::e
    end

    E --> ENG
    subgraph ENG["Engine"]
      direction TB
      lead["Lead — decompose"]:::sw --> work["Parallel workers — ReAct"]:::sw
      work --> ref["Referee — grade each finding"]:::g
      ref --> syn["Synthesize / draft"]:::out
    end
    work <-->|search &amp; cache| lib

    ENG --> guards["Citation guard + quality score"]:::g
    guards --> out(["Cited report  ·  main.tex + refs.bib"]):::out

    ENG -. sign every step .-> L[("Signed, hash-chained ledger<br/>provenance.py · verify.py")]:::prov
    out -. sign .-> L

    classDef in fill:#1e293b,stroke:#64748b,color:#e2e8f0
    classDef e fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe
    classDef sw fill:#3b0764,stroke:#c084fc,color:#f3e8ff
    classDef rag fill:#064e3b,stroke:#34d399,color:#d1fae5
    classDef g fill:#713f12,stroke:#facc15,color:#fef9c3
    classDef prov fill:#14532d,stroke:#4ade80,color:#dcfce7
    classDef out fill:#7f1d1d,stroke:#f87171,color:#fee2e2
```

---

## Installation

### Prerequisites

| Requirement | For | Notes |
|---|---|---|
| **Python ≥ 3.11** | everything | `python --version` |
| **git** | clone / the signed-run workflow | — |
| **Anthropic API key** | *real* runs only | `--mock` needs none |
| **TeX toolchain or tectonic** | PDF output (optional) | without it you still get `.tex/.bib` |

### 1. Get the code and a virtualenv

```bash
cd provenance-research                       # the project directory
python -m venv .venv
source .venv/bin/activate               # Windows: .venv\Scripts\activate
```

### 2. Install

```bash
pip install -e .                        # package + core deps (from pyproject.toml)
# equivalent:        pip install -r requirements.txt
# with dev tools:    pip install -e ".[dev]"      # ruff + pytest
# with PDF ingest:   pip install -e ".[ingest]"   # pypdf, to RAG over your own PDFs
```

Core deps: `anthropic`, `cryptography` (ed25519 ledger), `numpy` + `fastembed` (local embeddings), `sympy`/`mpmath` (the `run_python` verifier).

### 3. API key (real runs only)

```bash
cp .env.example .env
# edit .env →  ANTHROPIC_API_KEY=sk-ant-...      (auto-loaded by backends.py)
# optional   →  S2_API_KEY=...                    (higher Semantic Scholar limits; search is 429-retry resilient)
```

`.env` and `keys/` are git-ignored — never commit them. The ed25519 keypair is generated automatically on first run under `keys/`.

### 4. (Optional) PDF output

`paper.py` always emits `main.tex` + `refs.bib`. To compile a PDF, install **either**:

```bash
cargo install tectonic                  # self-contained, recommended (no system TeX)
# or a TeX distribution providing latexmk / pdflatex (e.g. TeX Live)
```

`compile_pdf` prefers tectonic, then latexmk, then pdflatex, and writes `COMPILE_ERRORS.log` on failure. (If pdflatex reports a missing format file, run `fmtutil-user --all` once.)

### 5. Verify the install

```bash
python swarm.py --mock "Is the sum of the first n odd numbers always n^2?"   # offline, no key
python -m pytest                        # 112 trust-guard tests (no network, no model)
```

First *real* run downloads a small fastembed ONNX model (cached afterwards; offline thereafter); `--mock` and `--offline` never hit the network. POSIX systems get advisory `flock` for multi-process ledger safety; on Windows it degrades gracefully with a warning.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not resolve authentication` | put `ANTHROPIC_API_KEY` in `.env` (or `export` it) |
| fastembed / ONNX install fails | it auto-falls back to hash embeddings; or use `--mock` |
| PDF: *can't find format file* | `fmtutil-user --all`, or `cargo install tectonic`; `.tex/.bib` work on Overleaf regardless |
| provider/network errors | retries + per-provider degradation are automatic; or run `--offline` against the cached library |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or: pip install -e .[dev]

# Whole pipeline offline — NO key, NO tokens, NO network, deterministic:
python swarm.py --mock "Is the sum of the first n odd numbers always n^2?"

# Real, single round (paste your key into .env — auto-loaded):
cp .env.example .env
python swarm.py "Do partial sums of the Möbius function satisfy M(x)=O(sqrt(x))?"

# Real, deep — 2 follow-up rounds, 4 workers in round 0:
python swarm.py --depth 2 --breadth 4 "Do partial sums of the Möbius function satisfy M(x)=O(sqrt(x))?"

# Library-only, no provider network (uses the accumulated corpus):
python swarm.py --offline "..."

# A single worker, run directly:
python agent.py "Is quicksort faster than mergesort on sorted input?"

# Verify nothing was altered, and re-run every recorded experiment:
python verify.py --reproduce

# Tests (pure trust guards, no network/model):
python -m pytest
```

Every command works as a shim (`python swarm.py …`) or a module (`python -m research_agent.swarm …`).

| Flag | Meaning |
|---|---|
| `--mock` | offline dry-run: hash embedder + canned sources, byte-reproducible |
| `--offline` | real run with **no provider network** — retrieve from the cached library only |
| `--breadth N` | workers in round 0 (default 4; halves each deepening round) |
| `--depth N` | deepening rounds (default 1) |
| `--max-steps N` | tool turns per worker |

---

## The swarm

| Role / layer | Module | What it does |
|---|---|---|
| **Lead** | `roles.py` | `decompose()` → sub-tasks; `extract_follow_ups()` → next-round questions |
| **Worker** ×N | `worker.py` | parallel ReAct loop; tools `run_python` · `search_literature` · `read_source`; always records a finding + atomic facts |
| **Referee** | `roles.py` | `referee()` — adversarially grades each finding: supported / uncertain / unsupported |
| **Synthesizer** | `roles.py` | `synthesize()` — cited Markdown report, leaning on supported findings |
| **Deepening** | `deepen.py` | `iterative_research()` — rounds of fan-out, breadth halving, follow-up carryover |
| **Orchestrator** | `swarm.py` | wires deepen → referee → synthesize → guards → score; live output |

The research **tree** — not just the leaves — is signed: each round's plan is a ledger record, so you can audit *why* the swarm asked what it asked.

```mermaid
flowchart TB
    Q["Sub-question / section brief"] --> D["lead.decompose → sub-tasks"]
    D --> R0
    subgraph R0["Round r · breadth N (halves each round)"]
      direction LR
      w1["worker"]:::sw
      w2["worker"]:::sw
      w3["worker"]:::sw
    end
    R0 --> REF["referee grades every finding"]:::g
    REF --> Q2{"depth remaining?"}
    Q2 -->|yes| FU["extract_follow_ups<br/>carry open threads · breadth ÷ 2"]:::sw
    FU --> R0
    Q2 -->|no| SY["synthesize → cited report"]:::out
    SY --> SC["guards + quality score"]:::g

    classDef sw fill:#3b0764,stroke:#c084fc,color:#f3e8ff
    classDef g fill:#713f12,stroke:#facc15,color:#fef9c3
    classDef out fill:#7f1d1d,stroke:#f87171,color:#fee2e2
```

---

## The worker loop

Each worker is a ReAct loop with three tools. It **always** records a finding — even for an open problem — and the harness attaches the *real* evidence (experiment output, sources, full-text read-hashes, atomic facts) to the signed record.

```mermaid
stateDiagram-v2
    [*] --> Think
    Think --> run_python: verify symbolically / numerically
    Think --> search_literature: ground in prior work
    Think --> read_source: read the actual full text
    run_python --> Think: real stdout / figures
    search_literature --> Think: cached + ranked sources
    read_source --> Think: text + sha256 of what was read
    Think --> record_finding: claim + atomic facts (source-bound)
    record_finding --> [*]: signed into the ledger
```

- **`run_python`** — symbolic/numeric **verifier** (sympy / mpmath / numpy); the harness runs the seeded experiment and returns the real output (and captures any saved figure).
- **`search_literature`** — fans across providers, **caches every result in the vector library**, returns the best-validated sources.
- **`read_source`** — pulls a paper's **actual full text** (ar5iv/HTML), records a hash of exactly what was read.
- **`record_finding`** — emits **atomic facts** (`Learning`s), each bound to the source ids that support it; phantom source ids are dropped by `facts.coerce`.

---

## RAG &amp; the vector library

`store.py` is a SQLite-backed, embedding-indexed store that **accumulates across runs** — overlapping queries hit the cache instead of the network. It *is* the RAG store for both worker research and section writing.

```mermaid
flowchart LR
    q["query / brief"] --> P{providers}
    P --> arx["arXiv"]:::p
    P --> oa["OpenAlex"]:::p
    P --> s2["Semantic Scholar"]:::p
    arx --> dd["dedupe by DOI / title"]:::rag
    oa --> dd
    s2 --> dd
    dd --> up["embed (fastembed) + upsert"]:::rag
    up --> lib[("vector library<br/>cross-run cache")]:::rag
    lib --> rk["validate.rank<br/>relevance × log(citations) × recency"]:::g
    rk --> best(["best-k validated sources"]):::out

    classDef p fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe
    classDef rag fill:#064e3b,stroke:#34d399,color:#d1fae5
    classDef g fill:#713f12,stroke:#facc15,color:#fef9c3
    classDef out fill:#7f1d1d,stroke:#f87171,color:#fee2e2
```

Embeddings are local via **fastembed** (ONNX, no key, offline after first download); `--mock` uses a deterministic hash embedder, so the whole pipeline — library included — runs offline and reproducibly. `validate.resolve_citations` rejects anything the swarm didn't actually retrieve.

---

## Long-form papers (`paper.py`)

`swarm.py` answers one question in one report. `paper.py` writes a **multi-section paper** by making the swarm a per-section subroutine — **one drafting call per section**, so output scales past a single capped synthesis call.

```bash
python paper.py --mock "The growth of the Mertens function"          # offline demo
python paper.py --sections 8 --depth 2 "The growth of the Mertens function"
python paper.py --resume runs/paper-2                                # finish a stopped run
```

> **See a real one:** [`examples/bounded-gaps-primes/`](examples/bounded-gaps-primes/) is a full ~7,770-word paper this pipeline generated (Opus 4.8 + a Gemini cross-check), with the compiled PDF — **and an honest account of the real mathematical errors its own review layers caught in that draft.** That contradiction-catching, not "trustworthy math," is the point.

```mermaid
flowchart TB
    T(["Topic"]):::in --> O["outline.py<br/>title · abstract · sections (each a research brief)"]:::e
    O --> LOOP
    subgraph LOOP["per section — parallel (--section-workers), checkpointed, resumable"]
      direction LR
      RS["research<br/>(deepening swarm)"]:::sw --> RG["RAG retrieve<br/>(library + finding sources)"]:::rag --> DR["writer.py<br/>LaTeX, cites retrieved only"]:::out
    end
    LOOP --> ED["editor.py<br/>abstract · intro · conclusion<br/>+ cross-section coherence notes"]:::e
    ED --> AS["document.py<br/>dedupe + cite-repair<br/>main.tex + refs.bib + PDF"]:::out
    AS --> RV["signed review layers<br/>crosscheck (Claude/Gemini) · evidence-graph"]:::e
    RV --> R(["runs/paper-N/"]):::in

    classDef in fill:#1e293b,stroke:#64748b,color:#e2e8f0
    classDef e fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe
    classDef sw fill:#3b0764,stroke:#c084fc,color:#f3e8ff
    classDef rag fill:#064e3b,stroke:#34d399,color:#d1fae5
    classDef out fill:#7f1d1d,stroke:#f87171,color:#fee2e2
```

The outline, every section, the editorial review, and the final paper are all signed. At assembly, **three review layers** run and are signed into the ledger: a **citation guard** (cross-provider dedup + `\cite`-key repair, so `refs.bib` carries only the cited sources with no dangling refs), a whole-document **cross-check** (an LLM second read for contradictions / formula variance / proven-vs-unproven — Claude by default, or Gemini via `RESEARCH_AGENT_VALIDATOR_MODEL`), and a deterministic **contradiction graph** (`evidence_graph` — flags the same referent given divergent numeric values, or asserted both proven and open; pure, so fluent prose can't fool it). **Figures** a worker saves (e.g. `matplotlib.savefig`) are captured into `runs/paper-N/figures/` under a content-addressed, signed name and offered to the writer to `\includegraphics`.

Reliably produces a comprehensive, citation-grounded **survey/monograph**; a novel 100-page original-research paper is a harder bar. **The review layers catch cross-document contradictions, not a lone confident falsehood — treat the output as footing for a human author, not a source of signable claims.** No TeX toolchain? You still get clean `.tex/.bib` for post-production (Overleaf — the preamble is engine-agnostic). `compile_pdf` prefers **tectonic** (self-contained, found even off `PATH` via brew/cargo), then latexmk/pdflatex, and writes `COMPILE_ERRORS.log` on failure.

Run the deterministic contradiction pass on any paper standalone: `python -m research_agent.evidence_graph runs/paper-N/main.tex`.

---

## Provenance &amp; integrity

Each record is content-addressed (sha256 of canonical content), hash-chained to the previous record, **ed25519-signed**, and attributed to its `agent_id`. The chain covers *all* asserted fields — findings, atomic facts, full-text read-hashes, round plans, referee verdicts, citation checks, the run score, sections, and papers.

```mermaid
flowchart LR
    G(["genesis"]):::p --> R1["outline"]:::p --> R2["round_plan"]:::p --> R3["finding<br/>+ facts + read-hash"]:::p --> R4["section"]:::p --> R5["edit"]:::p --> R6["paper<br/>+ citation check"]:::p

    subgraph REC["each record"]
      direction TB
      c["canonical content"] --> h["sha256"]
      prev["prev hash"] --> h
      h --> sig["ed25519 sign"]
    end

    classDef p fill:#14532d,stroke:#4ade80,color:#dcfce7
```

- **Detects:** accidental edits, and any third party *without the private key* rewriting history (`verify.py` flags a broken chain, a bad signature, or an id-sequence gap).
- **Does not detect alone:** the *key holder* rewriting the whole chain — close that by **anchoring** the head hash externally. `verify.py --anchor` does this with [OpenTimestamps](https://opentimestamps.org) (a free, keyless timestamp notarized into Bitcoin), so the head can't be back-dated even by the key holder.

```bash
python verify.py              # walk the chain, check every signature + id sequence
python verify.py --reproduce  # also re-run each recorded experiment & re-hash the report
python verify.py --anchor     # stamp the chain head via OpenTimestamps (needs `pip install opentimestamps-client`)
```

The anchor writes `runs/ledger.head.ots`; anyone can later confirm it independently with `ots verify runs/ledger.head.ots` — no trust in this repo required.

---

## Your own corpus — RAG (`ingest.py`)

Drop your own papers/notes/drafts in and the swarm grounds its research **and** section-writing on your material:

```bash
python ingest.py ./my_corpus     # .txt/.md/.tex/.rst natively; .pdf via `pip install pypdf`
```

Files are chunked, embedded, and stored as `local:` sources — retrievable and citable like any arXiv/OpenAlex/Semantic Scholar result. Combine with `--offline` for a fully local, no-network run over your corpus.

---

## Tuning, cost &amp; hardening

Knobs that remedy the known bottlenecks:

| Lever | How | Remedies |
|---|---|---|
| **Parallel sections** | `paper.py --section-workers N` (default 3; `1` = sequential) | sequential-section wall-clock |
| **Model routing** | env `RESEARCH_AGENT_WORKER_MODEL` (cheap) · `…_EDITOR_MODEL` (strong) · `…_LEAD_MODEL`; or `paper.py --model ID` for every role (e.g. `claude-opus-4-8`), per-role env still wins | cost — workers are the bulk of calls |
| **Gemini validator** | env `RESEARCH_AGENT_VALIDATOR_MODEL=gemini-3.1-pro-preview` (`pip install google-genai`, set `GEMINI_API_KEY`) — an independent second opinion for the cross-check | contradictions the Claude reviewer misses |
| **Prompt caching** | automatic — system + tool schemas marked `cache_control: ephemeral` | cost — ~90% off repeated input |
| **API concurrency cap** | env `RESEARCH_AGENT_MAX_CONCURRENCY` (default 16) — global ceiling on simultaneous live API calls across all section × worker threads | provider rate-limit bursts |
| **Longer sections** | env `RESEARCH_AGENT_SECTION_TOKENS` (default 8000) | per-section output cap |
| **Full-text grounding** | automatic — arXiv via ar5iv, DOIs via [Unpaywall](https://unpaywall.org) open-access resolution; set env `RESEARCH_AGENT_GROBID_URL` for structured PDF extraction via a self-hosted [GROBID](https://github.com/kermitt2/grobid) | abstract-only claim grounding |
| **Polite-pool contact** | env `RESEARCH_AGENT_CONTACT_EMAIL` (default `research-pipeline@example.com`; set your own) — used for the OpenAlex/Unpaywall polite pool + User-Agent | slower/throttled provider rate limits |
| **Semantic Scholar key** | env `S2_API_KEY` — richer citation metadata; `/paper/search` retries on HTTP 429 (honors `Retry-After`, capped) so a transient throttle doesn't silently drop S2 | S2 results lost to rate-limit bursts |
| **Offline retrieval** | `--offline` / env `RESEARCH_AGENT_OFFLINE=1` | external-service dependency |
| **Sandboxed exec** | env `RESEARCH_AGENT_SANDBOX=default` (bundled `jail.cfg`, needs nsjail) or a custom `"… {dir}"` prefix (firejail/docker) | unsandboxed `run_python` |
| **Faster search** | in-memory embedding-matrix cache (automatic, invalidated on upsert) | brute-force vector search |
| **Concurrent-safe ledger** | OS `flock` + tail-read on append (automatic) | single-writer ledger |

Documented next steps: an analytical-vs-measured claim guard, `sqlite-vec` ANN, the Message Batches API, and prior-section context carryover.

---

## Layout

```
research_agent/        the package — all 29 modules (provenance, store, swarm, paper, crosscheck, evidence_graph, fulltext, …)
swarm.py  paper.py     thin root CLI shims → research_agent.*  (so `python swarm.py` still works)
agent.py  ingest.py  verify.py
tests/                 pytest suite for the pure trust guards
runs/   keys/          runtime: signed ledger + papers, ed25519 keypair   (git-ignored)
pyproject.toml         packaging + ruff/pytest config · requirements.txt
```

```mermaid
flowchart TD
    subgraph cli["CLI shims (root)"]
      sh["swarm · paper · agent · ingest · verify"]
    end
    sh --> pkg
    subgraph pkg["research_agent/ package"]
      direction TB
      orch["swarm · paper · deepen"]:::sw --> roleslayer["roles · worker · writer · editor · outline"]:::sw
      roleslayer --> tools2["tools · facts · fulltext"]:::e
      roleslayer --> retr["literature · sources · store · validate"]:::rag
      orch --> spine["provenance · backends · context_budget · document · checkpoint · evaluate · novelty"]:::prov
    end

    classDef sw fill:#3b0764,stroke:#c084fc,color:#f3e8ff
    classDef e fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe
    classDef rag fill:#064e3b,stroke:#34d399,color:#d1fae5
    classDef prov fill:#14532d,stroke:#4ade80,color:#dcfce7
```

---

## Security

`run_python` uses a subprocess with a timeout and scratch dir — **not a security boundary**. Model-written code runs as your user; `read_source`/`search_literature` make outbound HTTP. For untrusted use, set `RESEARCH_AGENT_SANDBOX` to an nsjail/firejail/docker prefix, or run the whole thing in a container/microVM (`docker run --network=none`, gVisor, Firecracker). Secrets live in `.env` / `keys/` — both git-ignored; never commit them.

---

## Extending

- **More tools:** add a schema to `tools.TOOL_SCHEMAS` + a branch in `worker.py` (e.g. a `prove` tool, or a vector store over your own PDFs via `store.Library`).
- **More sources:** add a provider in `sources.py` and list it in the provider registry.
- **Swap embeddings/model:** any `.name` + `.embed(list[str]) -> ndarray` is an embedder; any `.create(messages=…, system=…, tools=…) -> .content/.stop_reason` is a backend.
- **Deferred roadmap**: cross-worker conflict reconciliation, multi-rollout "heavy mode", sub-task dependencies, batched search.

---

## Module reference

| Module | Responsibility |
|---|---|
| `swarm.py` | orchestrator: deepen → referee → synthesize → guards → score (single report) |
| `paper.py` | long-paper pipeline: outline → per-section RAG research → draft → assemble |
| `deepen.py` | iterative deepening: rounds, breadth halving, follow-up carryover |
| `agent.py` | a single worker, run directly |
| `worker.py` | ReAct worker loop (`run_python` / `search_literature` / `read_source` / record) |
| `roles.py` | lead decompose + follow-ups + referee + synthesizer (+ mocks) |
| `outline.py` | document planner (title, abstract, sections with briefs) |
| `writer.py` | per-section RAG-grounded LaTeX drafting (+ terminology lock) |
| `editor.py` | abstract/intro/conclusion from sections + coherence review + theorem-env lint |
| `crosscheck.py` | whole-document consistency validator (Claude **or** Gemini), signed |
| `evidence_graph.py` | deterministic contradiction graph: divergent numeric values + proven/open conflicts |
| `document.py` | LaTeX assembly + BibTeX + cross-provider dedup + cite-repair + tectonic/pdflatex compile |
| `checkpoint.py` | per-paper resumable state (skip completed sections on `--resume`) |
| `ingest.py` | RAG over your own docs (txt/md/pdf) into the library |
| `facts.py` | atomic, source-bound `Learning`s (+ phantom-source filtering) |
| `fulltext.py` | full-text reading for `read_source`: arXiv/ar5iv, Unpaywall OA resolution, optional GROBID PDF extraction (+ offline fixture) |
| `sources.py` | arXiv + OpenAlex + Semantic Scholar, normalized + de-duped; polite-pool email + 429-resilient S2 search |
| `store.py` | local SQLite vector library + pluggable embedders |
| `literature.py` | `search_literature` tool: retrieve → cache → rank |
| `validate.py` | citation-resolution guard + validation ranking |
| `evaluate.py` | per-run quality score (grounding × support × density) |
| `novelty.py` | per-finding novelty score (claim vs. retrieved prior work) |
| `context_budget.py` | deterministic context trimming so deep runs don't overflow |
| `backends.py` | `ClaudeClient` + optional `GeminiClient`; `build()` role routing (`--model`) + `.env` autoload |
| `tools.py` | `run_python` sandbox hook + tool schemas |
| `provenance.py` | signed, hash-chained, concurrency-safe ledger |
| `verify.py` | integrity check (+ optional experiment reproduction; `--anchor` head via OpenTimestamps) |

---

> **Design influences**: iterative deepening + `trimPrompt` (dzhng/deep-research), breadth/depth tree + retriever registry (assafelovic/gpt-researcher), full-text "visit" + parallel rollouts (Alibaba-NLP/DeepResearch), score-driven comparability (karpathy/autoresearch).
>
> Anthropic tool-use loop: <https://docs.claude.com/en/api/overview>
