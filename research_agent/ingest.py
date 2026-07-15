"""
Ingest your own documents into the RAG library.

The vector library (store.py) is the swarm's retrieval-augmented-generation store.
Workers and section writers retrieve from it — so dropping your own papers, notes,
or drafts in makes the swarm ground its research and writing on YOUR material, not
just public literature.

    python ingest.py ./my_corpus            # ingest .txt/.md/.pdf (pdf needs pypdf)

Each file is chunked and embedded into the same library the swarm uses; chunks are
stored as sources with provider="local" and ids like local:notes.md#3, so they show
up in retrieval and can be cited like any other source.

Called as a CLI; `ingest_dir` is importable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import sources as sources_mod
from . import store

CHUNK_CHARS = 1500
# Sliding overlap carried between chunks (< CHUNK_CHARS, so chunking always progresses).
CHUNK_OVERLAP_CHARS = 200
TEXT_SUFFIXES = {".txt", ".md", ".rst", ".tex"}


def _read_text(path: Path) -> str:
    """Read a file's text (PDF via pypdf when available; else best-effort)."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader  # optional dependency

            return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
        except Exception as exc:  # missing pypdf or unreadable pdf
            print(f"  skip {path.name}: pdf unreadable ({exc}); `pip install pypdf` to enable")
            return ""
    if path.suffix.lower() in TEXT_SUFFIXES:
        return path.read_text(errors="replace")
    return ""


def _overlap_tail(buf: list[str]) -> tuple[list[str], int]:
    """Trailing words of `buf` totaling up to ~CHUNK_OVERLAP_CHARS, used to seed the
    next chunk. Returns (words, char_size) with size <= CHUNK_OVERLAP_CHARS always —
    a single word that alone exceeds the budget (a giant base64/URL token) is dropped
    rather than force-carried, so the returned size stays < CHUNK_CHARS and the next
    chunk always needs genuinely new content to flush (guaranteed forward progress,
    no degenerate 1-word chunks)."""
    tail: list[str] = []
    size = 0
    for w in reversed(buf):
        if size + len(w) + 1 > CHUNK_OVERLAP_CHARS:
            break
        tail.insert(0, w)
        size += len(w) + 1
    return tail, size


def _chunk(text: str) -> list[str]:
    """
    Split text into word-bounded chunks of about CHUNK_CHARS characters, with a
    small sliding overlap (CHUNK_OVERLAP_CHARS) carried from the tail of each
    chunk into the head of the next. The overlap keeps a sentence that straddles
    a boundary retrievable from either chunk instead of being severed in two.
    """
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    carried = 0  # leading words of `buf` that are carried-over overlap, not new content
    for w in text.split():
        buf.append(w)
        size += len(w) + 1
        if size >= CHUNK_CHARS:
            chunks.append(" ".join(buf))
            buf, size = _overlap_tail(buf)
            carried = len(buf)
    # Emit a trailing chunk only if it holds words beyond the carried overlap, so a
    # pure-overlap remainder doesn't become a spurious duplicate of the prior chunk.
    if len(buf) > carried:
        chunks.append(" ".join(buf))
    return chunks


def _to_sources(path: Path) -> list[sources_mod.Source]:
    """Turn a file's chunks into citable local: Source records."""
    text = " ".join(_read_text(path).split())
    if not text:
        return []
    out = []
    for i, chunk in enumerate(_chunk(text)):
        out.append(
            sources_mod.Source(
                source_id=f"local:{path.name}#{i}",
                title=path.name,
                authors="(local)",
                year=None,
                url=str(path),
                provider="local",
                citation_count=None,
                venue="local corpus",
                summary=chunk,
                doi=None,
            )
        )
    return out


def ingest_dir(folder: str, library) -> int:
    """Chunk + embed every supported file under `folder` into the library. Returns chunk count."""
    root = Path(folder)
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and (p.suffix.lower() in TEXT_SUFFIXES or p.suffix.lower() == ".pdf")
    ]
    total = 0
    for path in sorted(files):
        srcs = _to_sources(path)
        added = library.upsert(srcs)
        total += added
        print(f"  {path.name}: {len(srcs)} chunk(s), {added} new")
    return total


def main() -> None:
    """CLI: chunk, embed, and ingest a folder of documents into the vector library."""
    ap = argparse.ArgumentParser(description="Ingest your own docs into the RAG library.")
    ap.add_argument("folder", help="directory of .txt/.md/.pdf files to ingest")
    args = ap.parse_args()

    from . import provenance

    embedder = store.build_embedder(mock=False)
    provenance.RUN_DIR.mkdir(exist_ok=True)
    library = store.Library(provenance.RUN_DIR / f"library-{embedder.name}.db", embedder)
    print(f"ingesting {args.folder} into library-{embedder.name}.db …")
    added = ingest_dir(args.folder, library)
    print(f"done: {added} new chunk(s); library now holds {library.count()} source(s).")


if __name__ == "__main__":
    main()
