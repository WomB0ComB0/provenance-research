"""
Characterization tests for the pure, trust-critical guards — no network, no model,
no ledger writes. These lock in the behavior of the functions that protect against
hallucinated citations, phantom sources, and unbounded context (audit "now" item #1).

Run: python -m pytest
"""

import json
import sys
from itertools import pairwise

import pytest

from research_agent import (
    backends,
    context_budget,
    crosscheck,
    document,
    editor,
    evidence_graph,
    facts,
    fulltext,
    ingest,
    novelty,
    paper,
    provenance,
    sources,
    store,
    tools,
    validate,
    writer,
)


# ---------------------------------------------------------------- document.citekey / write_bib
def test_citekey_strips_nonword_chars():
    # the exact paper-3 fix: "arXiv:2110.14979" must become a BibTeX-safe key
    assert document.citekey({"source_id": "arXiv:2110.14979"}) == "arXiv211014979"


def test_citekey_empty_falls_back_to_ref():
    assert document.citekey({}) == "ref"
    assert document.citekey({"source_id": ""}) == "ref"


def test_citekey_is_deterministic():
    s = {"source_id": "openalex:W123"}
    assert document.citekey(s) == document.citekey(s)


def test_write_bib_entry_contains_its_citekey():
    src = {
        "source_id": "arXiv:2401.1",
        "title": "A Title",
        "authors": "Doe, J.",
        "year": 2024,
    }
    bib = document.write_bib([src])
    assert bib.startswith("@") and document.citekey(src) in bib


def test_strip_tool_artifacts_truncates_at_leaked_tag():
    leaked = 'A clean abstract.\n</parameter>\n<parameter name="introduction">leaked intro'
    assert document._strip_tool_artifacts(leaked) == "A clean abstract."
    assert document._strip_tool_artifacts("no tags here") == "no tags here"


def test_assemble_latex_strips_leaked_tool_xml():
    # paper-19: Opus serialized its record_frontmatter fields as <parameter> XML into the
    # abstract, which broke the compile. Assembly must truncate the leak.
    tex = document.assemble_latex(
        "T", 'Real abstract.</parameter><parameter name="x">junk', ["body"]
    )
    assert "parameter" not in tex and "Real abstract." in tex


def test_bib_escape_preserves_balanced_inline_math():
    # the paper-14 bug: a source title "$\zeta(s)$" was corrupted to "\$\zeta(s)\$"
    # (delimiters escaped, \zeta stranded in text mode) -> LaTeX "Missing $ inserted".
    # Balanced inline math must survive intact so the paper still compiles.
    out = document._bib_escape(r"Estimates for $\zeta(s)$ in the strip")
    assert r"$\zeta(s)$" in out
    assert r"\$" not in out  # the math delimiters must not be escaped away


def test_bib_escape_neutralizes_bare_backslash_command():
    # a source title carrying a raw command but no math delimiters must not leave
    # a live control sequence behind, or the build breaks the same way.
    out = document._bib_escape(r"The \zeta function of order 2")
    assert "\\zeta" not in out


def test_bib_escape_still_escapes_text_specials_outside_math():
    out = document._bib_escape("Costs & Benefits: 50% off _now_ #1")
    assert r"\&" in out and r"\%" in out and r"\_" in out and r"\#" in out


def test_bib_escape_unbalanced_dollars_are_fully_escaped():
    # an odd number of "$" cannot be math; escape them all so the doc still compiles.
    out = document._bib_escape("the price is $5 today")
    assert r"\$5" in out


# ---------------------------------------------------------------- dedupe_sources / citations (#6/#7)
def test_dedupe_sources_merges_same_doi_keeping_richest():
    # paper-14 #7: one paper harvested from two providers must collapse to one entry,
    # and the richer record wins even when it is seen second.
    a = {
        "source_id": "openalex:W1",
        "title": "The sum of the Mobius function",
        "doi": "10.1112/blms/bdn119",
        "citation_count": 5,
    }
    b = {
        "source_id": "doi:10.1112/blms/bdn119",
        "title": "The sum of the Mobius function",
        "doi": "10.1112/blms/bdn119",
        "citation_count": 40,
    }
    deduped, remap = document.dedupe_sources([a, b])
    assert len(deduped) == 1 and deduped[0] is b
    assert remap[document.citekey(a)] == document.citekey(b)


def test_dedupe_sources_merges_same_normalized_title_without_doi():
    a = {"source_id": "S2:x", "title": "Disproof of the Mertens Conjecture."}
    b = {"source_id": "openalex:W1", "title": "disproof of the mertens conjecture"}
    deduped, remap = document.dedupe_sources([a, b])
    assert len(deduped) == 1 and len(remap) == 1


def test_dedupe_sources_keeps_distinct_papers():
    deduped, remap = document.dedupe_sources(
        [
            {"source_id": "arXiv:1", "title": "Alpha"},
            {"source_id": "arXiv:2", "title": "Beta"},
        ]
    )
    assert len(deduped) == 2 and remap == {}


def test_rewrite_citations_remaps_and_dedupes_within_one_cite():
    out = document.rewrite_citations(r"see \cite{dup,canon}", {"dup": "canon", "canon": "canon"})
    assert out == r"see \cite{canon}"


def test_rewrite_citations_drops_unresolvable_and_removes_empty_cite():
    out = document.rewrite_citations(r"x \cite{ghost} y", {"ghost": None})
    assert r"\cite" not in out


def test_repair_key_recovers_unique_near_match():
    # the paper-14 defect: \cite{arXiv411.13791} (a dropped digit) vs the retrieved
    # arXiv:2411.13791 must be recovered into refs.bib, not silently dropped.
    valid = {"arXiv241113791", "doi101112blmsbdn119"}
    assert document.repair_key("arXiv411.13791", valid) == "arXiv241113791"


def test_repair_key_returns_none_when_absent_or_ambiguous():
    assert document.repair_key("arXiv999", {"arXiv111", "arXiv222"}) is None
    assert document.repair_key("arXiv111", {"arXiv1112", "arXiv1113"}) is None


def test_assemble_latex_preamble_is_engine_agnostic():
    # fresh papers must compile under both pdflatex (Overleaf) and XeLaTeX/LuaLaTeX (tectonic)
    tex = document.assemble_latex("T", "an abstract", [r"\section{X} body"])
    assert "\\usepackage{iftex}" in tex
    assert "\\usepackage{fontspec}" in tex  # XeLaTeX/LuaLaTeX branch
    assert "inputenc" in tex  # pdflatex branch


def test_assemble_latex_defines_math_theorem_environments():
    # paper-20: a paper *about* the Mertens/Polya conjectures used \begin{conjecture},
    # which was undefined -> "Environment conjecture undefined" halted the compile.
    # Every theorem-like env a math paper reaches for must be predeclared.
    tex = document.assemble_latex("T", "an abstract", [r"\section{X} body"])
    for env in ("theorem", "lemma", "corollary", "proposition", "conjecture", "claim"):
        assert f"\\newtheorem{{{env}}}" in tex


def test_which_falls_back_to_extra_bin_dirs(tmp_path, monkeypatch):
    # compile_pdf must find a brew/cargo-installed tectonic that isn't on the subprocess PATH.
    fake = tmp_path / "tectonic"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setattr(document.shutil, "which", lambda name: None)  # nothing on PATH
    monkeypatch.setattr(document, "_EXTRA_BIN_DIRS", [str(tmp_path)])
    assert document._which("tectonic") == str(fake)
    assert document._which("does-not-exist-xyz") is None


# ---------------------------------------------------------------- sources contact email
def test_contact_email_is_overridable_placeholder():
    import pathlib

    # public default is a neutral, non-routable placeholder; operators set their own via env
    assert sources.CONTACT_EMAIL == "research-pipeline@example.com"
    assert sources.CONTACT_EMAIL in sources._UA["User-Agent"]
    # no organizational contact address baked into the published source
    assert "resq" not in pathlib.Path(sources.__file__).read_text().lower()


# ---------------------------------------------------------------- ingest._chunk
def test_chunk_empty_text_is_empty_list():
    assert ingest._chunk("") == []


def test_chunk_short_text_single_chunk():
    assert ingest._chunk("alpha beta gamma") == ["alpha beta gamma"]


def test_chunk_long_text_splits_without_dropping_words():
    words = [f"w{i}" for i in range(1000)]  # ~4-5k chars, distinct tokens
    chunks = ingest._chunk(" ".join(words))
    assert len(chunks) > 1
    assert set(words) <= set(" ".join(chunks).split())  # nothing dropped


def test_chunk_overlaps_consecutive_chunks_for_context_bridges():
    words = [f"w{i}" for i in range(1000)]
    chunks = ingest._chunk(" ".join(words))
    assert len(chunks) > 1
    # each chunk's head re-includes the prior chunk's tail (the context bridge)...
    for prev, nxt in pairwise(chunks):
        assert set(prev.split()) & set(nxt.split())
    # ...so the flattened stream is strictly longer than the unique word list.
    assert len(" ".join(chunks).split()) > len(words)


def test_chunk_overlap_stays_below_chunk_size():
    # overlap < chunk size is what guarantees forward progress (no runaway duplication)
    assert 0 < ingest.CHUNK_OVERLAP_CHARS < ingest.CHUNK_CHARS


def test_overlap_tail_bounded_and_drops_giant_word():
    # a single token over the overlap budget is dropped, not force-carried...
    tail, size = ingest._overlap_tail(["x" * (ingest.CHUNK_OVERLAP_CHARS * 3)])
    assert tail == [] and size == 0
    # ...while a normal buffer yields a non-empty, budget-bounded overlap.
    tail, size = ingest._overlap_tail([f"w{i}" for i in range(300)])
    assert tail and size <= ingest.CHUNK_OVERLAP_CHARS


def test_chunk_giant_token_keeps_all_words_without_dropping():
    giant = "x" * (ingest.CHUNK_CHARS + 500)
    words = [f"w{i}" for i in range(30)]
    chunks = ingest._chunk(giant + " " + " ".join(words))
    flat = " ".join(chunks).split()
    assert giant in flat and set(words) <= set(flat)  # nothing dropped


def test_chunk_never_emits_pure_overlap_trailing_chunk():
    # sweep across flush boundaries: the final chunk must always carry words beyond
    # the carried overlap (never just a duplicate subset of the previous chunk).
    for n in range(300, 900):
        chunks = ingest._chunk(" ".join(f"t{i}" for i in range(n)))
        if len(chunks) >= 2:
            last, prev = set(chunks[-1].split()), set(chunks[-2].split())
            assert not (last <= prev), f"pure-overlap trailing chunk at n={n}"


# ---------------------------------------------------------------- context_budget
def test_trim_keeps_text_within_budget():
    t = "a small paragraph that easily fits"
    assert context_budget.trim_to_budget(t, max_tokens=1000) == t


def test_trim_truncates_oversized_text():
    big = "\n\n".join(["paragraph " * 50] * 50)
    out = context_budget.trim_to_budget(big, max_tokens=20)
    assert len(out) < len(big)


def test_estimate_tokens_grows_with_length():
    assert context_budget.estimate_tokens("a" * 400) > context_budget.estimate_tokens("a" * 4)


# ---------------------------------------------------------------- novelty
def test_novelty_label_thresholds():
    assert novelty.label(novelty.FRONTIER) == "frontier"
    assert novelty.label(novelty.EMERGING) == "emerging"
    assert novelty.label(novelty.EMERGING - 0.01) == "well-studied"


def test_novelty_empty_text_is_zero():
    emb = store.build_embedder(mock=True)
    assert novelty.score("", [{"summary": "anything"}], emb) == 0.0


def test_novelty_no_sources_is_one():
    # documents current behavior: absence of prior work scores as "frontier"
    emb = store.build_embedder(mock=True)
    assert novelty.score("a claim", [], emb) == 1.0


def test_novelty_score_in_unit_interval():
    emb = store.build_embedder(mock=True)
    v = novelty.score(
        "graph neural nets for spoofing",
        [{"summary": "graph neural network spoofing detection"}],
        emb,
    )
    assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------- facts.coerce (anti-phantom-source)
def test_coerce_drops_source_ids_not_in_retrieved_set():
    out = facts.coerce(
        [{"fact": "X holds", "source_ids": ["s1", "phantom"]}], valid_source_ids={"s1"}
    )
    assert len(out) == 1 and out[0].source_ids == ["s1"]


def test_coerce_dedupes_by_normalized_fact():
    out = facts.coerce([{"fact": "The Sky is blue."}, {"fact": "the sky is blue"}])
    assert len(out) == 1


def test_coerce_drops_empty_and_tolerates_nonlist():
    assert facts.coerce([{"fact": ""}]) == []
    assert facts.coerce("not a list") == []


def test_coerce_caps_count():
    raw = [{"fact": f"distinct fact number {i}"} for i in range(50)]
    assert len(facts.coerce(raw)) <= facts.MAX_LEARNINGS_PER_FINDING


# ---------------------------------------------------------------- sources dedup
def _src(**kw):
    base = {
        "source_id": "x",
        "title": "t",
        "authors": "",
        "year": 2020,
        "url": "",
        "provider": "arxiv",
        "citation_count": None,
        "venue": "",
        "summary": "",
        "doi": None,
    }
    base.update(kw)
    return sources.Source(**base)


def test_norm_title_normalizes_case_and_spacing():
    assert sources._norm_title("  The  TITLE! ") == sources._norm_title("the title")


def test_dedupe_collapses_same_title_no_doi():
    a, b = _src(source_id="a", title="Same Paper"), _src(source_id="b", title="same  paper")
    assert len(sources._dedupe([a, b])) == 1


def test_dedupe_keeps_distinct_titles():
    a, b = _src(source_id="a", title="Paper One"), _src(source_id="b", title="Paper Two")
    assert len(sources._dedupe([a, b])) == 2


# ---------------------------------------------------------------- validate.venue_tier / validation_score / rank
def test_venue_tier_flagship_scores_top():
    assert validate.venue_tier("Advances in Neural Information Processing Systems (NeurIPS)") == 1.0
    assert validate.venue_tier("Nature") == 1.0


def test_venue_tier_peer_reviewed_above_neutral():
    score = validate.venue_tier("IEEE Transactions on Pattern Analysis and Machine Intelligence")
    assert validate._VENUE_NEUTRAL < score < 1.0


def test_venue_tier_unknown_and_preprint_are_neutral():
    assert validate.venue_tier("") == validate._VENUE_NEUTRAL
    assert validate.venue_tier(None) == validate._VENUE_NEUTRAL
    assert validate.venue_tier("arXiv") == validate._VENUE_NEUTRAL
    assert validate.venue_tier("local corpus") == validate._VENUE_NEUTRAL


def test_validation_score_stays_in_unit_interval():
    assert 0.0 <= validate.validation_score(None, None, 0.0, None) <= 1.0
    assert 0.0 <= validate.validation_score(10_000, 2026, 1.0, "NeurIPS") <= 1.0


def test_validation_score_prefers_flagship_venue_all_else_equal():
    base = {"citation_count": 10, "year": 2024, "similarity": 0.5}
    assert validate.validation_score(**base, venue="NeurIPS") > validate.validation_score(
        **base, venue="arXiv"
    )


def test_validation_score_venue_defaults_to_neutral():
    # omitting venue must equal passing a neutral/preprint venue (backward-compatible)
    assert validate.validation_score(10, 2024, 0.5) == validate.validation_score(
        10, 2024, 0.5, "arXiv"
    )


def test_rank_breaks_ties_toward_flagship_venue():
    top = store.ScoredSource(_src(source_id="top", venue="NeurIPS"), 0.5)
    weak = store.ScoredSource(_src(source_id="weak", venue="arXiv"), 0.5)
    ranked = validate.rank([weak, top])
    assert ranked[0].source.source_id == "top"


def test_validation_score_survives_negative_citation_count():
    # malformed provider data (a negative count) must not crash math.log1p
    assert 0.0 <= validate.validation_score(-5, 2020, 0.5, "arXiv") <= 1.0


def test_venue_tier_nature_family_only_at_string_start():
    assert validate.venue_tier("Nature") == 1.0  # the journal
    assert validate.venue_tier("Nature Machine Intelligence") == 1.0  # Nature-family
    assert validate.venue_tier("Human Nature") != 1.0  # Springer journal, not flagship


# ---------------------------------------------------------------- editor.coherence_notes (deterministic)
def _emb():
    return store.build_embedder(mock=True)


def test_coherence_flags_acronym_drift_across_sections():
    secs = [
        {"id": 1, "title": "A", "tex": "We study Ghost Pre-Routing (GPR) here."},
        {"id": 2, "title": "B", "tex": "Using Geo-Path Routing (GPR) we extend it."},
    ]
    drift = [n for n in editor.coherence_notes(secs, _emb()) if "acronym-drift" in n["source"]]
    assert drift and "GPR" in drift[0]["issue"]


def test_coherence_consistent_acronym_has_no_drift_note():
    secs = [
        {"id": 1, "title": "A", "tex": "Ghost Pre-Routing (GPR) is introduced."},
        {"id": 2, "title": "B", "tex": "We reuse Ghost Pre-Routing (GPR) again."},
    ]
    assert [n for n in editor.coherence_notes(secs, _emb()) if "acronym-drift" in n["source"]] == []


def test_coherence_plural_singular_is_not_acronym_drift():
    # "Network" vs "Networks" is English pluralization, not an inconsistent expansion
    secs = [
        {"id": 1, "title": "A", "tex": "Temporal Graph Network (TGN) is defined."},
        {"id": 2, "title": "B", "tex": "Temporal Graph Networks (TGN) work well."},
    ]
    assert [n for n in editor.coherence_notes(secs, _emb()) if "acronym-drift" in n["source"]] == []


def test_coherence_flags_near_duplicate_sections():
    body = "The Mertens function bounds are studied with analytic number theory tools. " * 5
    secs = [
        {"id": 1, "title": "One", "tex": "\\section{One}\n" + body},
        {"id": 2, "title": "Two", "tex": "\\section{Two}\n" + body},
    ]
    redun = [n for n in editor.coherence_notes(secs, _emb()) if "redundancy" in n["source"]]
    assert redun  # identical bodies → flagged


def test_coherence_distinct_sections_not_flagged_redundant():
    secs = [
        {
            "id": 1,
            "title": "Alpha",
            "tex": "\\section{Alpha}\nGroup theory and symmetry arguments.",
        },
        {
            "id": 2,
            "title": "Beta",
            "tex": "\\section{Beta}\nNumerical weather prediction and fluids.",
        },
    ]
    assert [n for n in editor.coherence_notes(secs, _emb()) if "redundancy" in n["source"]] == []


def test_coherence_handles_empty_and_single_section():
    assert editor.coherence_notes([], _emb()) == []
    assert (
        editor.coherence_notes([{"id": 1, "title": "X", "tex": "\\section{X}\nhi"}], _emb()) == []
    )


def test_theorem_env_flags_conjecture_stated_as_theorem():
    # paper-14 #8: the (false) Mertens conjecture typeset inside \begin{theorem}.
    notes = editor._theorem_env_notes(
        [
            {
                "id": 6,
                "tex": r"\begin{theorem} $|M(x)| < \sqrt{x}$, the Mertens conjecture. \end{theorem}",
            }
        ]
    )
    assert len(notes) == 1 and notes[0]["severity"] == "medium"


def test_theorem_env_flags_open_problem_stated_as_theorem():
    notes = editor._theorem_env_notes(
        [
            {
                "id": 2,
                "tex": r"\begin{theorem} Whether $P=NP$ remains open. \end{theorem}",
            }
        ]
    )
    assert len(notes) == 1


def test_theorem_env_ignores_a_genuine_theorem():
    notes = editor._theorem_env_notes(
        [
            {
                "id": 1,
                "tex": r"\begin{theorem} Every integer factors uniquely into primes. \end{theorem}",
            }
        ]
    )
    assert notes == []


def test_coherence_notes_includes_theorem_env_check():
    notes = editor.coherence_notes(
        [
            {
                "id": 1,
                "title": "S",
                "tex": r"\begin{theorem} the Riemann conjecture. \end{theorem}",
            }
        ],
        _emb(),
    )
    assert any("theorem" in n.get("issue", "").lower() for n in notes)


# ---------------------------------------------------------------- crosscheck (whole-doc consistency)
class _FakeCrosscheckClient:
    def __init__(self, findings):
        self._findings = findings

    def create(self, **kwargs):
        return backends.make_response(
            "tool_use",
            [
                {
                    "type": "tool_use",
                    "id": "x",
                    "name": "record_crosscheck",
                    "input": {"findings": self._findings},
                }
            ],
        )


def test_crosscheck_review_parses_and_coerces_findings():
    fake = _FakeCrosscheckClient(
        [
            {
                "issue": "counterexample size given as 10^30 and 10^10",
                "severity": "high",
                "kind": "numeric_contradiction",
            },
            {"issue": "   ", "severity": "high"},  # dropped: empty issue
            {
                "issue": "M(x) formula differs across sections",
                "severity": "bogus",
            },  # sev -> medium
        ]
    )
    out = crosscheck.review("full paper tex", fake)
    assert len(out) == 2
    assert out[0]["severity"] == "high" and out[0]["kind"] == "numeric_contradiction"
    assert out[1]["severity"] == "medium"
    assert all(o["source"] == "crosscheck" for o in out)


def test_crosscheck_mock_client_reports_nothing_offline():
    assert crosscheck.review("any paper", crosscheck.MockCrosscheckClient()) == []


def test_crosscheck_coerce_tolerates_nonlist_and_nondict():
    assert crosscheck._coerce("not a list") == []
    assert crosscheck._coerce([None, 3, {"issue": ""}]) == []


# ---------------------------------------------------------------- evidence_graph (deterministic)
def test_evidence_graph_norm_value_canonicalizes():
    assert evidence_graph._norm_value("10 ^ { 10 }") == evidence_graph._norm_value("10^{10}")
    assert evidence_graph._norm_value(r"3.21 \times 10^{10}") == "3.21x10^{10}"


def test_evidence_graph_flags_divergent_magnitudes():
    # the "five counterexample magnitudes" failure: one referent, incompatible values.
    text = (
        "The Mertens function is central to analytic number theory. "
        "The smallest counterexample occurs near exp(3.21 \\times 10^{10}). "
        "Riemann studied the zeta distribution extensively. "
        "A counterexample exists below 10^{40}. "
        "Prime numbers are the atoms of arithmetic."
    )
    out = evidence_graph.divergent_values(text)
    hit = next(f for f in out if f["referent"] == "counterexample")
    assert set(hit["values"]) == {"exp(3.21x10^{10})", "10^{40}"}
    assert hit["severity"] == "high"


def test_evidence_graph_ignores_consistent_values():
    text = (
        "The Mertens function is studied widely. "
        "The counterexample is near 10^{40} per Pintz. "
        "Riemann zeta zeros matter here. "
        "Another counterexample estimate is also 10^{40}. "
        "Primes are central objects."
    )
    assert evidence_graph.divergent_values(text) == []


def test_evidence_graph_flags_proven_and_open_status():
    # §2.6-vs-§5.5: the same statement asserted proven in one place, open in another.
    text = (
        "We prove that the unboundedness of the sum holds. "
        "The zeta distribution has many zeros. "
        "Studying primes took centuries. "
        "The unboundedness remains an open problem today."
    )
    out = evidence_graph.status_conflicts(text)
    assert any(f["referent"] == "unboundedness" for f in out)


def test_evidence_graph_ignores_scaffolding_word_referents():
    # paper-20 noise: adverbs/verbs/connectives sit next to numbers as prose glue and were
    # wrongly flagged as referents ('slowly', 'since', 'confirms', ...). They must be dropped.
    text = (
        "The remainder decreases slowly to 10^{4} in this range. "
        "Since the trend continues, it later reaches 0.40 rather slowly. "
        "This confirms 10^{16}, and separately confirms 0.57 elsewhere."
    )
    refs = {f["referent"] for f in evidence_graph.divergent_values(text)}
    assert not (refs & {"slowly", "since", "confirms", "reaches", "continues"})


def test_evidence_graph_caps_referent_sprayed_across_many_magnitudes():
    # a content word appearing near > _MAX_DISTINCT_VALUES distinct magnitudes is scaffolding,
    # not a specific quantity in conflict — it must not be flagged.
    vals = ["1.5", "12.0", "10^3", "10^9", "10^{20}", "10^{30}", "10^{44}"]  # 7, many classes
    text = " ".join(f"The widget parameter equals {v} in that model." for v in vals)
    refs = {f["referent"] for f in evidence_graph.divergent_values(text)}
    assert "widget" not in refs and "parameter" not in refs


def test_evidence_graph_still_flags_a_genuine_few_value_conflict():
    # the flagship must survive the tighter filters: a real referent whose two values fall in
    # different magnitude classes (10^4 vs 10^40) is a genuine cross-scale contradiction.
    # (Padded so 'crossover' is not in >half the sentences and thus not a "universal" topic word.)
    text = (
        "The Mertens function is central to analytic number theory. "
        "The smallest crossover point is estimated near 10^{4} by early work. "
        "Riemann studied the zeta distribution at length. "
        "A refined computation places the crossover at 1.66 \\times 10^{40}. "
        "Prime numbers are the atoms of arithmetic."
    )
    out = evidence_graph.divergent_values(text)
    assert any(f["referent"] == "crossover" for f in out)


# ---------------------------------------------------------------- paper._next_paper_dir (numbering)
def test_next_paper_dir_uses_max_index_not_count(tmp_path, monkeypatch):
    # regression: after an earlier paper-N is deleted, count+1 collides with a live dir
    # (the paper-14 clobber). max+1 must skip past the highest existing index instead.
    monkeypatch.setattr(provenance, "RUN_DIR", tmp_path)
    for name in ("paper-1", "paper-2", "paper-14"):  # gap where 3..13 were deleted
        (tmp_path / name).mkdir()
    assert paper._next_paper_dir().name == "paper-15"


# ---------------------------------------------------------------- backends: Gemini adapter
def test_build_routes_gemini_model_to_gemini_client(monkeypatch):
    monkeypatch.setenv("RESEARCH_AGENT_VALIDATOR_MODEL", "gemini-2.5-pro")
    client = backends.build("validator")
    assert isinstance(client, backends.GeminiClient) and client.model == "gemini-2.5-pro"


def test_build_routes_models_prefixed_gemini_to_gemini_client(monkeypatch):
    # the id from `models.list()` is "models/gemini-..."; that must route to Gemini too,
    # not silently fall through to Claude on the bare-prefix check.
    monkeypatch.setenv("RESEARCH_AGENT_VALIDATOR_MODEL", "models/gemini-3.1-pro-preview")
    client = backends.build("validator")
    assert isinstance(client, backends.GeminiClient)
    assert client.model == "models/gemini-3.1-pro-preview"


def test_build_routes_non_gemini_model_to_claude(monkeypatch):
    # stub ClaudeClient so we don't construct a real Anthropic client / need a key
    monkeypatch.setattr(backends, "ClaudeClient", lambda **kw: ("claude", kw))
    monkeypatch.setenv("RESEARCH_AGENT_VALIDATOR_MODEL", "claude-sonnet-4-6")
    kind, _ = backends.build("validator")
    assert kind == "claude"


def test_gemini_output_budget_floors_for_thinking():
    # Gemini 3.x spends ~17k tokens THINKING before the forced call; a small caller budget
    # (crosscheck passes 2048) truncates it -> MALFORMED_FUNCTION_CALL -> silent 0 findings.
    assert backends._gemini_output_budget(2048) == backends._GEMINI_MIN_OUTPUT_TOKENS
    assert backends._gemini_output_budget(100000) == 100000  # never shrinks a large budget


def test_model_override_sets_default_for_all_roles(monkeypatch):
    # --model claude-opus-4-8 => every role uses it (when no per-role env var is set).
    for var in set(backends._ROLE_ENV.values()):
        monkeypatch.delenv(var, raising=False)
    backends.set_model_override("claude-opus-4-8")
    try:
        assert backends.model_for("worker") == "claude-opus-4-8"
        assert backends.model_for("editor") == "claude-opus-4-8"
        assert backends.model_for(None) == "claude-opus-4-8"
    finally:
        backends.set_model_override(None)


def test_model_override_yields_to_per_role_env(monkeypatch):
    # per-role RESEARCH_AGENT_*_MODEL still wins over --model, so one role can be pinned.
    monkeypatch.setenv("RESEARCH_AGENT_WORKER_MODEL", "claude-haiku-4-5-20251001")
    monkeypatch.delenv("RESEARCH_AGENT_LEAD_MODEL", raising=False)
    backends.set_model_override("claude-opus-4-8")
    try:
        assert backends.model_for("worker") == "claude-haiku-4-5-20251001"
        assert backends.model_for("lead") == "claude-opus-4-8"
    finally:
        backends.set_model_override(None)


def test_gemini_contents_maps_roles():
    out = backends._gemini_contents(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    )
    assert out[0] == {"role": "user", "parts": [{"text": "hi"}]}
    assert out[1]["role"] == "model"


def test_gemini_function_declaration_maps_input_schema():
    decl = backends._gemini_function_declaration(
        {"name": "record", "description": "d", "input_schema": {"type": "object"}}
    )
    assert decl["name"] == "record" and decl["parameters"] == {"type": "object"}


def test_gemini_tool_config_forces_named_function():
    cfg = backends._gemini_tool_config({"type": "tool", "name": "record"})
    fcc = cfg["function_calling_config"]
    assert fcc["mode"] == "ANY" and fcc["allowed_function_names"] == ["record"]
    assert backends._gemini_tool_config(None) is None


def test_gemini_to_response_maps_function_call_and_text():
    from types import SimpleNamespace as NS

    fc = NS(name="record_crosscheck", args={"findings": [{"issue": "x"}]})
    resp = NS(candidates=[NS(content=NS(parts=[NS(function_call=fc, text=None)]))])
    out = backends._gemini_to_response(resp)
    assert out.stop_reason == "tool_use"
    assert backends.first_tool_input(out, "record_crosscheck") == {"findings": [{"issue": "x"}]}
    text_resp = NS(candidates=[NS(content=NS(parts=[NS(function_call=None, text="hello")]))])
    assert backends.text_of(backends._gemini_to_response(text_resp)) == "hello"


def test_evidence_digest_survives_str_claim_and_evidence():
    # paper-17 §3 crash: a worker recorded a finding whose claim/evidence was a str, not the
    # expected dict, so claim.get(...) raised AttributeError and dropped the whole section.
    findings = [
        {"agent_id": "w1", "claim": "just a string", "evidence": "also a string"},
        {
            "claim": {"hypothesis": "H", "conclusion": "C"},
            "evidence": {"learnings": ["not-a-dict", {"fact": "F", "source_ids": ["s1"]}]},
        },
        "a bare string finding",
    ]
    out = writer._evidence_digest(findings)  # must not raise
    assert "H" in out and "F" in out


def test_crosscheck_review_survives_backend_error():
    class _Boom:
        def create(self, **kwargs):
            raise RuntimeError("gemini down")

    out = crosscheck.review("paper", _Boom())
    assert len(out) == 1 and "did not run" in out[0]["issue"]


# ---------------------------------------------------------------- writer context carryover
def test_build_context_includes_prior_digest_when_provided():
    section = {"title": "Methods", "brief": "describe methods", "target_words": 500}
    ctx = writer.build_context(section, [], [], prior_digest="§1 Intro: we set up X.")
    assert "Previously written sections" in ctx and "we set up X" in ctx


def test_build_context_omits_prior_block_when_absent():
    section = {"title": "Methods", "brief": "describe methods", "target_words": 500}
    assert "Previously written sections" not in writer.build_context(section, [], [])


# ---------------------------------------------------------------- tools sandbox prefix
def test_sandbox_prefix_empty_when_unset(monkeypatch):
    monkeypatch.delenv("RESEARCH_AGENT_SANDBOX", raising=False)
    assert tools._sandbox_prefix("/work") == []


def test_sandbox_prefix_custom_substitutes_dir(monkeypatch):
    monkeypatch.setenv("RESEARCH_AGENT_SANDBOX", "firejail --quiet --private={dir}")
    assert tools._sandbox_prefix("/work") == ["firejail", "--quiet", "--private=/work"]


def test_sandbox_prefix_malformed_raises(monkeypatch):
    monkeypatch.setenv("RESEARCH_AGENT_SANDBOX", "firejail --private='unterminated")
    with pytest.raises(ValueError, match="malformed"):
        tools._sandbox_prefix("/work")


def test_sandbox_default_builds_nsjail_when_present(monkeypatch):
    monkeypatch.setenv("RESEARCH_AGENT_SANDBOX", "default")
    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/nsjail")
    prefix = tools._sandbox_prefix("/scratch/x")
    assert prefix[0] == "nsjail" and "--config" in prefix and prefix[-1] == "--"
    assert "/scratch/x:/scratch/x" in prefix  # scratch dir bind-mounted at its real path
    # the running interpreter prefix is bind-mounted read-only so the (venv) python +
    # packages are reachable inside the jail — unless it's already a system path.
    if not tools._under_system_mount(sys.prefix):
        assert "--bindmount_ro" in prefix and f"{sys.prefix}:{sys.prefix}" in prefix


def test_under_system_mount_covers_jail_cfg_paths():
    assert tools._under_system_mount("/usr/lib/python3.12")
    assert tools._under_system_mount("/lib64")
    assert not tools._under_system_mount("/home/u/proj/.venv")


def test_sandbox_default_fails_loud_without_nsjail(monkeypatch):
    monkeypatch.setenv("RESEARCH_AGENT_SANDBOX", "default")
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="nsjail"):
        tools._sandbox_prefix("/scratch/x")


# ---------------------------------------------------------------- provenance external anchoring
def _isolate_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "RUN_DIR", tmp_path)
    monkeypatch.setattr(provenance, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(provenance, "HEAD_FILE", tmp_path / "ledger.head")


def test_head_hash_none_on_empty_ledger(tmp_path, monkeypatch):
    _isolate_ledger(tmp_path, monkeypatch)
    assert provenance.head_hash() is None


def test_anchor_head_reports_nothing_on_empty_ledger(tmp_path, monkeypatch):
    _isolate_ledger(tmp_path, monkeypatch)
    st = provenance.anchor_head()
    assert st["anchored"] is False and "empty" in st["reason"]


def test_anchor_head_degrades_without_ots_client(tmp_path, monkeypatch):
    _isolate_ledger(tmp_path, monkeypatch)
    (tmp_path / "ledger.jsonl").write_text(
        json.dumps({"id": 1, "content_hash": "abc123", "prev_hash": "0" * 64}) + "\n"
    )
    monkeypatch.setattr(provenance.shutil, "which", lambda name: None)
    st = provenance.anchor_head()
    assert st["anchored"] is False and st["head"] == "abc123"
    # the head is still written out so it can be anchored manually...
    assert (tmp_path / "ledger.head").read_text().strip() == "abc123"
    assert "opentimestamps" in st["reason"].lower()  # ...with guidance on how


# ---------------------------------------------------------------- store search (brute force / ANN gate)
def test_load_sqlite_vec_returns_bool():
    import sqlite3

    assert isinstance(store._load_sqlite_vec(sqlite3.connect(":memory:")), bool)


def test_library_search_returns_most_similar(tmp_path):
    lib = store.Library(tmp_path / "lib.db", store.build_embedder(mock=True))
    lib.upsert([_src(source_id="a", title="graph neural networks for spoofing", summary="gnn")])
    lib.upsert([_src(source_id="b", title="numerical weather prediction", summary="rain")])
    hits = lib.search("graph neural network spoofing", k=1)
    assert hits and hits[0].source.source_id == "a"


def test_library_search_empty_is_empty(tmp_path):
    lib = store.Library(tmp_path / "lib.db", store.build_embedder(mock=True))
    assert lib.search("anything", k=3) == []


def test_ann_threshold_is_positive():
    # below this corpus size, exact brute force is used (and is faster anyway)
    assert store.ANN_THRESHOLD > 0


# ---------------------------------------------------------------- backends prompt-cache anchor
def test_cache_anchored_noop_for_single_message():
    msgs = [{"role": "user", "content": "task"}]
    assert backends._cache_anchored(msgs) == msgs


def test_cache_anchored_stamps_penultimate_turn_and_is_pure():
    msgs = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "x", "content": "r"}],
        },
    ]
    out = backends._cache_anchored(msgs)
    assert (
        out[-2]["content"][-1]["cache_control"] == backends._EPHEMERAL_CACHE
    )  # penultimate stamped
    assert "cache_control" not in msgs[-2]["content"][-1]  # input not mutated
    assert out[-1] == msgs[-1]  # last turn untouched


def test_cache_anchored_wraps_string_content():
    msgs = [
        {"role": "assistant", "content": "plain string turn"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "y", "content": "z"}],
        },
    ]
    block = backends._cache_anchored(msgs)[-2]["content"][0]
    assert block["type"] == "text" and block["cache_control"] == backends._EPHEMERAL_CACHE


# --- full-text resolvers: Unpaywall (open-access) + GROBID (PDF -> text) ------


def test_doi_of_extracts_from_id_and_url():
    assert fulltext._doi_of("doi:10.1112/blms/bdn119", "") == "10.1112/blms/bdn119"
    assert (
        fulltext._doi_of("openalex:W1", "https://doi.org/10.1515/crll.1985.357.138")
        == "10.1515/crll.1985.357.138"
    )
    assert fulltext._doi_of("arXiv:2401.00001", "") is None


def test_unpaywall_oa_parses_best_location(monkeypatch):
    canned = json.dumps(
        {"best_oa_location": {"url_for_pdf": "http://x/p.pdf", "url": "http://x/land"}}
    ).encode()
    monkeypatch.setattr(fulltext.sources, "_get", lambda *a, **k: canned)
    assert fulltext.unpaywall_oa("10.1/x") == ("http://x/p.pdf", "http://x/land")


def test_unpaywall_oa_none_when_no_open_access(monkeypatch):
    monkeypatch.setattr(fulltext.sources, "_get", lambda *a, **k: b'{"best_oa_location": null}')
    assert fulltext.unpaywall_oa("10.1/x") == (None, None)


def test_unpaywall_oa_fails_open_on_network_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(fulltext.sources, "_get", boom)
    assert fulltext.unpaywall_oa("10.1/x") == (None, None)


def test_grobid_returns_none_without_env(monkeypatch):
    monkeypatch.delenv(fulltext._GROBID_ENV, raising=False)
    assert fulltext.grobid_fulltext(b"%PDF-1.5 fake") is None


def test_tei_text_keeps_body_drops_header():
    tei = (
        "<TEI><teiHeader><title>META NOISE</title></teiHeader>"
        "<text><body><p>The real body sentence.</p></body></text></TEI>"
    )
    out = fulltext._tei_text(tei)
    assert "The real body sentence." in out
    assert "META NOISE" not in out


# --- Semantic Scholar 429 resilience ----------------------------------------


def _http_429(url):
    import urllib.error
    from email.message import Message

    return urllib.error.HTTPError(url, 429, "Too Many Requests", Message(), None)


def test_get_s2_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def flaky(url, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_429(url)
        return b'{"data": []}'

    monkeypatch.setattr(sources, "_get", flaky)
    monkeypatch.setattr(sources.time, "sleep", lambda *_a, **_k: None)
    assert sources._get_s2("http://x", {}) == b'{"data": []}'
    assert calls["n"] == 2  # one retry, then success


def test_get_s2_gives_up_after_max_tries(monkeypatch):
    import urllib.error

    calls = {"n": 0}

    def always_429(url, headers=None, timeout=None):
        calls["n"] += 1
        raise _http_429(url)

    monkeypatch.setattr(sources, "_get", always_429)
    monkeypatch.setattr(sources.time, "sleep", lambda *_a, **_k: None)
    with pytest.raises(urllib.error.HTTPError):
        sources._get_s2("http://x", {})
    assert calls["n"] == sources._S2_MAX_TRIES  # bounded, no infinite loop


def test_get_s2_does_not_retry_non_429(monkeypatch):
    import urllib.error
    from email.message import Message

    calls = {"n": 0}

    def server_error(url, headers=None, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(url, 500, "Server Error", Message(), None)

    monkeypatch.setattr(sources, "_get", server_error)
    with pytest.raises(urllib.error.HTTPError):
        sources._get_s2("http://x", {})
    assert calls["n"] == 1  # 500 propagates immediately, no retry
