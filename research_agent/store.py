"""
Local vector library: a persistent, semantically searchable corpus of every
source the swarm retrieves.

Each retrieved paper is embedded once and stored in a SQLite table
(runs/library-<embedder>.db). Workers can then search the *accumulated* corpus
semantically — across runs — instead of re-hitting the network, which both
improves quality (a growing, de-duplicated reference base) and performance
(cache hits avoid API calls).

Embedding is pluggable:
  * FastEmbedEmbedder — a local ONNX model (no API key, offline after first
    download). The real default.
  * HashEmbedder    — deterministic hashed bag-of-words vectors, zero extra
    deps. Used in --mock so the whole pipeline stays offline and reproducible.

Vectors are L2-normalized, so cosine similarity is a plain dot product. Search
is brute force in numpy — simple, exact, and plenty fast for a corpus of this
size. Writes are guarded by a lock so parallel workers can upsert safely.

Called by: swarm.py (build the Library), literature.py (upsert + search).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import sources

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric word tokens for the hash embedder."""
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1]


def _embed_text(s: sources.Source) -> str:
    """The text embedded for a source: its title plus summary."""
    return f"{s.title}. {s.summary}".strip()


# --- embedders ----------------------------------------------------------


class HashEmbedder:
    """Deterministic hashed bag-of-words embeddings — offline, no model, no key."""

    def __init__(self, dim: int = 256):
        """Initialize the deterministic hash embedder with a fixed dimension."""
        self.name = "hash"
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts as L2-normalized hashed bag-of-words vectors (offline)."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _tokenize(text):
                bucket = int(hashlib.sha1(tok.encode()).hexdigest(), 16) % self.dim
                out[i, bucket] += 1.0
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


class FastEmbedEmbedder:
    """Local ONNX sentence embeddings via fastembed (no API key, offline)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        """Configure the local ONNX embedding model (loaded lazily on first use)."""
        from fastembed import TextEmbedding  # lazy: only when really embedding

        self._model = TextEmbedding(model_name=model)
        self.name = model.split("/")[-1]

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts with the local ONNX model, L2-normalized."""
        arr = np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


def build_embedder(mock: bool):
    """Hash embedder for offline/mock; fastembed locally otherwise (with fallback)."""
    if mock:
        return HashEmbedder()
    try:
        return FastEmbedEmbedder()
    except Exception as exc:  # fastembed missing / model download failed
        print(f"[store] fastembed unavailable ({exc}); falling back to hash embeddings.")
        return HashEmbedder()


# Corpus size at/above which an ANN index (sqlite-vec) is worth using over exact
# brute force. Below this, brute force over the cached matrix is sub-millisecond and
# simpler; the in-memory cache already removed the per-query reload.
ANN_THRESHOLD = 4096


def _load_sqlite_vec(conn) -> bool:
    """Best-effort load of the optional sqlite-vec extension. Returns True if the
    vec0 virtual table is available on this connection; any failure (package absent,
    extension loading unsupported, old SQLite) → False, and search stays exact brute
    force. Never raises."""
    try:
        import sqlite_vec  # optional dependency

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            # Always re-disable, even if load() raises, so the shared connection is
            # never left able to load arbitrary extensions for its lifetime.
            conn.enable_load_extension(False)
        return True
    except Exception:
        return False


# --- library ------------------------------------------------------------


@dataclass(frozen=True)
class ScoredSource:
    """A source paired with its similarity score from a search."""

    source: sources.Source
    similarity: float


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id      TEXT PRIMARY KEY,
    provider       TEXT,
    title          TEXT,
    authors        TEXT,
    year           INTEGER,
    url            TEXT,
    doi            TEXT,
    citation_count INTEGER,
    venue          TEXT,
    summary        TEXT,
    embedding      BLOB,
    dim            INTEGER,
    retrieved_at   TEXT
)
"""


class Library:
    """A SQLite-backed, embedding-indexed store of retrieved sources."""

    def __init__(self, path, embedder, offline: bool = False):
        """Open or create the SQLite vector library at `path`."""
        self.embedder = embedder
        self._offline = offline
        self._lock = threading.Lock()
        self._cache = None  # (matrix, rows) of embeddings, built lazily for search
        self._cache_dim = None
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(_SCHEMA)
        # Optional ANN: enabled only if the sqlite-vec extension loads. When off
        # (the default), search is exact brute force and nothing below it changes.
        self._vec_ok = _load_sqlite_vec(self._conn)
        self._vec_built_for = None  # identity of the `keep` list the vec index was built from

    def _stamp(self) -> str:
        # Fixed timestamp under --mock so the library file is byte-reproducible.
        """Row timestamp (fixed under offline/mock for reproducibility)."""
        return (
            "1970-01-01T00:00:00Z"
            if self._offline
            else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )

    def count(self) -> int:
        """Number of sources currently in the library."""
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]

    def upsert(self, srcs: list[sources.Source]) -> int:
        """Embed and store any sources not already present. Returns how many were new."""
        if not srcs:
            return 0
        ids = [s.source_id for s in srcs]
        placeholders = ",".join("?" * len(ids))
        with self._lock:  # quick indexed read: which ids are new?
            have = {
                r[0]
                for r in self._conn.execute(
                    f"SELECT source_id FROM sources WHERE source_id IN ({placeholders})",
                    ids,
                )
            }
        fresh = [s for s in srcs if s.source_id not in have]
        if not fresh:
            return 0

        # Embedding (ONNX inference / hashing) is the expensive step — do it WITHOUT
        # the lock so concurrent searches/upserts aren't blocked on model inference.
        vectors = self.embedder.embed([_embed_text(s) for s in fresh])
        stamp = self._stamp()
        rows = [
            (
                s.source_id,
                s.provider,
                s.title,
                s.authors,
                s.year,
                s.url,
                s.doi,
                s.citation_count,
                s.venue,
                s.summary,
                v.astype(np.float32).tobytes(),
                int(v.shape[0]),
                stamp,
            )
            for s, v in zip(fresh, vectors, strict=True)
        ]
        with self._lock:  # OR IGNORE: a racing thread may have inserted the same id meanwhile
            with self._conn:
                cur = self._conn.executemany(
                    "INSERT OR IGNORE INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    rows,
                )
            if cur.rowcount and cur.rowcount > 0:  # only invalidate if rows truly landed
                self._cache = None  # (avoids cache thrash under concurrent upserts)
        return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0

    def _ensure_cache(self, dim: int):
        """Build (or reuse) the in-memory embedding matrix. Caller holds the lock."""
        if self._cache is not None and self._cache_dim == dim:
            return self._cache
        vectors, keep = [], []
        for r in self._conn.execute("SELECT * FROM sources"):
            blob = r["embedding"]
            if blob is None or len(blob) // 4 != dim:  # skip rows from a different embedder
                continue
            vectors.append(np.frombuffer(blob, dtype=np.float32))
            keep.append(r)
        matrix = np.vstack(vectors) if vectors else np.empty((0, dim), dtype=np.float32)
        self._cache, self._cache_dim = (matrix, keep), dim
        return self._cache

    def search(self, query: str, k: int = 5) -> list[ScoredSource]:
        """Return the k most semantically similar stored sources. Exact brute force over
        the cached matrix by default; a sqlite-vec ANN index above ANN_THRESHOLD sources
        when the extension is available (falling back to brute force on any vec error).
        """
        qv = self.embedder.embed([query])[0]
        dim = qv.shape[0]
        with self._lock:
            matrix, keep = self._ensure_cache(dim)
            if matrix.shape[0] == 0:
                return []
            if self._vec_ok and len(keep) >= ANN_THRESHOLD:
                hits = self._vec_search(qv, k, keep)
                if hits is not None:
                    return hits
            sims = matrix @ qv  # both L2-normalized → cosine similarity (exact, the fallback)
            order = np.argsort(-sims)[:k]
            return [ScoredSource(_row_to_source(keep[i]), float(sims[i])) for i in order]

    def _vec_search(self, qv, k: int, keep: list) -> list[ScoredSource] | None:
        """ANN top-k via sqlite-vec (cosine distance). Returns ScoredSources, or None on
        ANY error so search() falls back to exact brute force. Caller holds the lock.
        The vec0 index is keyed by position in `keep` and rebuilt whenever that cached
        row set changes (same invalidation as the brute-force matrix)."""
        try:
            if self._vec_built_for is not keep:  # cache (re)built → reindex atomically
                with self._conn:  # one transaction: no orphaned/partial index on failure
                    self._conn.execute("DROP TABLE IF EXISTS vec_idx")
                    self._conn.execute(
                        f"CREATE VIRTUAL TABLE vec_idx USING vec0("
                        f"embedding float[{qv.shape[0]}] distance_metric=cosine)"
                    )
                    self._conn.executemany(
                        "INSERT INTO vec_idx(rowid, embedding) VALUES (?, ?)",
                        ((i, r["embedding"]) for i, r in enumerate(keep)),
                    )
                self._vec_built_for = keep  # outside the txn — not a DB op
            rows = self._conn.execute(
                "SELECT rowid, distance FROM vec_idx WHERE embedding MATCH ? "
                "ORDER BY distance LIMIT ?",
                (qv.astype(np.float32).tobytes(), k),
            ).fetchall()
            # cosine distance → cosine similarity, matching the brute-force scores.
            return [
                ScoredSource(_row_to_source(keep[r["rowid"]]), 1.0 - float(r["distance"]))
                for r in rows
            ]
        except Exception as exc:  # disable ANN for this Library, fall back to exact search
            print(f"[store] sqlite-vec ANN failed ({exc}); using exact brute-force search.")
            self._vec_ok = False
            self._vec_built_for = None
            return None


def _row_to_source(r: sqlite3.Row) -> sources.Source:
    """Build a Source dict from a database row."""
    return sources.Source(
        source_id=r["source_id"],
        title=r["title"],
        authors=r["authors"],
        year=r["year"],
        url=r["url"],
        provider=r["provider"],
        citation_count=r["citation_count"],
        venue=r["venue"],
        summary=r["summary"],
        doi=r["doi"],
    )
