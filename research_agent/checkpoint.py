"""
Per-paper checkpoint so a long run is resumable.

A 100-page run is many hours and a lot of tokens; a crash or a deliberate stop
shouldn't throw away completed sections. After each section is researched, drafted,
and signed, paper.py writes a checkpoint here: the frozen outline plus, per finished
section, its file, hash, ledger content-hash, and the sources it used. On resume,
already-done sections are reused (verified by sha) instead of re-researched, so at
most the in-flight section is lost.

This is an operational sidecar (runs/paper-N/checkpoint.json), deliberately NOT
signed — the ledger remains the integrity authority; the checkpoint is just a
build cache that lets work continue.

Called by: paper.py.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

FILENAME = "checkpoint.json"


def _path(paper_dir) -> Path:
    """Path to a paper directory's checkpoint.json."""
    return Path(paper_dir) / FILENAME


def init(topic: str, outline: dict) -> dict:
    """A fresh checkpoint with the frozen outline and no completed sections."""
    return {"topic": topic, "outline": outline, "sections": {}}


def load(paper_dir) -> dict | None:
    """Load a paper's checkpoint, or None if absent/unreadable."""
    path = _path(paper_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return None


def save(paper_dir, data: dict) -> None:
    """Atomically write the checkpoint for a paper directory."""
    _path(paper_dir).write_text(json.dumps(data, indent=2))


def mark_section(
    data: dict,
    *,
    section_id: int,
    relpath: str,
    sha256: str,
    content_hash: str,
    sources: list[dict],
) -> None:
    """Record a finished section in the checkpoint (caller then save()s)."""
    data["sections"][str(section_id)] = {
        "relpath": relpath,
        "sha256": sha256,
        "content_hash": content_hash,
        "sources": sources,
    }


def completed_section(data: dict, paper_dir, section_id: int) -> dict | None:
    """
    Return the saved record for a section if it is genuinely complete — i.e. its
    .tex still exists and its bytes still match the recorded sha. Otherwise None
    (so the section is re-done). This guards against a half-written file.
    """
    rec = data.get("sections", {}).get(str(section_id))
    if not rec:
        return None
    path = Path(paper_dir) / rec["relpath"]
    if not path.exists():
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
        return None
    return rec
