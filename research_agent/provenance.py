"""
Provenance / integrity layer (swarm edition).

Every finding a worker records, and every report the synthesizer writes, is
captured as a record in an append-only, hash-chained, ed25519-signed ledger
(runs/ledger.jsonl). This gives you:

  * content addressing  - each record is identified by sha256 of its canonical content
  * tamper-evidence      - each record links to the previous record's hash (a hash chain)
  * authenticity         - each record is signed with the agent's private key
  * attribution          - each record names the agent_id that produced it

The chain is computed over *all* asserted fields (everything except the id,
timestamp, and the chain fields themselves), so the schema can grow — findings,
reports, future record kinds — without changing the integrity math.

Because the swarm appends from many worker threads at once, writes are guarded
by a process-wide lock: reading the head hash and appending the next record is
one atomic critical section. Without it, two concurrent appends could read the
same head and fork the chain.

What this DOES protect against: accidental edits, and any third party who does
not hold the private key silently rewriting history.

What it does NOT protect against on its own: the holder of the private key
rewriting the whole chain. To defend against that you "anchor" the latest head
hash somewhere you don't control (a public transparency log, a notary, or a
blockchain). That external anchor is the only place a chain genuinely earns its
keep over plain signed logs. See README.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import subprocess
import threading
import time
import warnings
from pathlib import Path

try:
    import fcntl  # POSIX advisory file locking (Linux/macOS)
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

_warned_no_flock = False  # set once, lazily, the first time fcntl is unavailable

ROOT = Path(__file__).resolve().parent.parent  # project root (parent of package)
KEY_DIR = ROOT / "keys"
RUN_DIR = ROOT / "runs"
LEDGER = RUN_DIR / "ledger.jsonl"
PRIV_PEM = KEY_DIR / "agent_ed25519_private.pem"
PUB_PEM = KEY_DIR / "agent_ed25519_public.pem"

GENESIS_PREV = "0" * 64

# The fixed UTC epoch stamped on --mock / offline artifacts so they are byte-reproducible.
MOCK_EPOCH = "1970-01-01T00:00:00Z"
# Set to a fixed string (by swarm.run under --mock) to make the ledger file
# byte-reproducible across offline runs; None uses the real wall clock.
MOCK_TIMESTAMP: str | None = None

# Fields the harness stamps onto a record; everything else is agent-asserted
# content and goes into the content hash.
_CHAIN_FIELDS = frozenset({"id", "timestamp", "content_hash", "prev_hash", "signature"})

# Two-level lock so the append critical section is safe across threads AND processes:
# the in-process lock serializes worker threads; the OS advisory file lock serializes
# separate processes writing the same ledger. Inside the lock we read the current head
# straight from the file tail (O(1), bounded read), so two concurrent runs can't fork
# the chain — and there is no stale in-memory head to go wrong.
_WRITE_LOCK = threading.Lock()


@contextlib.contextmanager
def _file_lock():
    """Exclusive advisory lock across processes (no-op where fcntl is unavailable)."""
    global _warned_no_flock
    RUN_DIR.mkdir(exist_ok=True)
    if fcntl is None and not _warned_no_flock:
        warnings.warn(
            "fcntl unavailable: ledger appends are thread-safe but NOT multi-process safe "
            "on this platform — run one writer process at a time.",
            RuntimeWarning,
            stacklevel=2,
        )
        _warned_no_flock = True
    handle = open(LEDGER.with_suffix(".lock"), "w", encoding="utf-8")  # noqa: SIM115
    try:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def _read_tail_record() -> dict | None:
    """The last record, read cheaply from the file tail (full-read fallback on huge records)."""
    if not LEDGER.exists():
        return None
    with open(LEDGER, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        if size == 0:
            return None
        fh.seek(max(0, size - 65536))
        lines = [ln for ln in fh.read().split(b"\n") if ln.strip()]
    try:
        return json.loads(lines[-1]) if lines else None
    except (ValueError, IndexError):
        records = _read_records()
        return records[-1] if records else None


# Serializes first-run key generation. Without it, two workers racing on the
# very first record could each generate a keypair and the second would overwrite
# the first's PEM — leaving the first record signed by a key no longer on disk.
_KEY_LOCK = threading.Lock()
_key_cache: Ed25519PrivateKey | None = None


# --- keys ---------------------------------------------------------------


def _ensure_keys() -> Ed25519PrivateKey:
    """
    Load the agent's signing key, generating one on first use. Thread-safe and
    memoized: the key is created/written exactly once even under a parallel
    swarm, then served from cache.
    """
    global _key_cache
    with _KEY_LOCK:
        if _key_cache is not None:
            return _key_cache

        KEY_DIR.mkdir(exist_ok=True)
        if PRIV_PEM.exists():
            _key_cache = serialization.load_pem_private_key(PRIV_PEM.read_bytes(), password=None)
            return _key_cache

        key = Ed25519PrivateKey.generate()
        PRIV_PEM.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        PUB_PEM.write_bytes(
            key.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
        PRIV_PEM.chmod(0o600)
        _key_cache = key
        return _key_cache


def _load_pubkey() -> Ed25519PublicKey:
    """Load (and cache) the ed25519 public key for signature verification."""
    return serialization.load_pem_public_key(PUB_PEM.read_bytes())


# --- hashing ------------------------------------------------------------


def _canonical(content: dict) -> bytes:
    """Deterministic byte representation used for hashing & signing."""
    return json.dumps(content, sort_keys=True, separators=(",", ":")).encode()


def content_hash(content: dict) -> str:
    """Content-address a record: sha256 over its canonical content."""
    return hashlib.sha256(_canonical(content)).hexdigest()


def _content_of(record: dict) -> dict:
    """The agent-asserted portion of a record (everything but chain fields)."""
    return {k: v for k, v in record.items() if k not in _CHAIN_FIELDS}


def _read_records() -> list[dict]:
    """Read all ledger records, tolerating a partial trailing line."""
    if not LEDGER.exists():
        return []
    out = []
    for line in LEDGER.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            # A transient partial line from an in-flight append (lock-free reader). A
            # genuinely corrupted record just goes missing here — the hash-chain check
            # then flags the resulting prev_hash gap, so integrity is never masked.
            continue
    return out


# --- write --------------------------------------------------------------


def _append(content: dict) -> dict:
    """
    Append one signed, chained record. The thread lock + file lock make this safe
    across worker threads and across separate processes; inside the lock we read the
    current head from the file tail (O(1)) so two concurrent runs can't fork the chain.
    """
    RUN_DIR.mkdir(exist_ok=True)
    key = _ensure_keys()
    ch = content_hash(content)

    with _WRITE_LOCK, _file_lock():
        last = _read_tail_record()
        prev = last["content_hash"] if last else GENESIS_PREV
        next_id = (last["id"] + 1) if last else 1
        signature = key.sign((prev + ch).encode()).hex()
        record = {
            "id": next_id,
            "timestamp": MOCK_TIMESTAMP or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **content,
            "content_hash": ch,
            "prev_hash": prev,
            "signature": signature,
        }
        with LEDGER.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
    return record


def record_finding(
    *,
    task: str,
    hypothesis: str,
    conclusion: str,
    evidence: dict,
    agent_id: str,
    role: str = "worker",
) -> dict:
    """
    Record a worker finding. `evidence` is the ground-truth bundle the harness
    assembled (the last run_python result and/or the literature sources the
    agent actually pulled) — not anything the model merely asserted.
    """
    return _append(
        {
            "kind": "finding",
            "task": task,
            "agent_id": agent_id,
            "role": role,
            "claim": {"hypothesis": hypothesis, "conclusion": conclusion},
            "evidence": evidence,
        }
    )


def record_report(
    *,
    task: str,
    report_path: str,
    report_sha256: str,
    summary: str,
    cites: list[str],
    sources: list[dict],
    checks: dict | None = None,
    agent_id: str = "synthesizer",
) -> dict:
    """
    Record the synthesized report. The report markdown lives on disk; the ledger
    stores its sha256 plus the content hashes of every finding it was built from,
    so the report is cryptographically bound to its evidence. `checks` carries the
    guard results (referee verdicts, citation-resolution check) for the record.
    """
    return _append(
        {
            "kind": "report",
            "task": task,
            "agent_id": agent_id,
            "role": "synthesizer",
            "report": {
                "path": report_path,
                "sha256": report_sha256,
                "summary": summary,
            },
            "evidence": {"cites": cites, "sources": sources, "checks": checks or {}},
        }
    )


def record_round_plan(
    *,
    question: str,
    round_index: int,
    subtasks: list[str],
    agent_id: str = "lead",
) -> dict:
    """
    Record the plan for one round of iterative deepening — the sub-questions the
    lead chose to pursue. Signed and chained like any record, so the research
    *tree* (not just the leaves) is part of the tamper-evident history.
    """
    return _append(
        {
            "kind": "round_plan",
            "task": question,
            "agent_id": agent_id,
            "role": "lead",
            "round": round_index,
            "subtasks": list(subtasks),
        }
    )


def record_outline(*, topic: str, title: str, sections: list[dict], agent_id: str = "lead") -> dict:
    """Record the paper outline (the document plan) inline — it is small and central."""
    return _append(
        {
            "kind": "outline",
            "task": topic,
            "agent_id": agent_id,
            "role": "lead",
            "title": title,
            "sections": [
                {"id": s["id"], "title": s["title"], "brief": s["brief"]} for s in sections
            ],
        }
    )


def record_section(
    *,
    topic: str,
    section_id: int,
    title: str,
    path: str,
    sha256: str,
    cites: list[str],
    agent_id: str = "writer",
) -> dict:
    """Record one drafted section: its on-disk .tex path + sha + the sources it cites."""
    return _append(
        {
            "kind": "section",
            "task": topic,
            "agent_id": agent_id,
            "role": "writer",
            "section": {
                "id": section_id,
                "title": title,
                "path": path,
                "sha256": sha256,
            },
            "evidence": {"cites": cites},
        }
    )


def record_edit(
    *, topic: str, abstract: str, coherence_notes: list[dict], agent_id: str = "editor"
) -> dict:
    """Record the editor's coherence review (abstract + cross-section issues), signed inline."""
    return _append(
        {
            "kind": "edit",
            "task": topic,
            "agent_id": agent_id,
            "role": "editor",
            "abstract": abstract,
            "coherence_notes": coherence_notes,
        }
    )


def record_paper(
    *,
    topic: str,
    path: str,
    sha256: str,
    title: str,
    section_hashes: list[str],
    sources: list[dict],
    checks: dict | None = None,
    agent_id: str = "editor",
) -> dict:
    """Record the assembled paper: main.tex path + sha, bound to its section + source set,
    plus `checks` (e.g. the citation-resolution guard result)."""
    return _append(
        {
            "kind": "paper",
            "task": topic,
            "agent_id": agent_id,
            "role": "editor",
            "paper": {"title": title, "path": path, "sha256": sha256},
            "evidence": {
                "section_hashes": section_hashes,
                "sources": sources,
                "checks": checks or {},
            },
        }
    )


# --- external anchoring -------------------------------------------------

HEAD_FILE = RUN_DIR / "ledger.head"  # the head hash written out for anchoring
OTS_PROOF = RUN_DIR / "ledger.head.ots"  # the OpenTimestamps proof, once stamped


def head_hash() -> str | None:
    """Content hash of the current chain head (None if the ledger is empty)."""
    last = _read_tail_record()
    return last["content_hash"] if last else None


def anchor_head() -> dict:
    """
    Anchor the current chain head externally with OpenTimestamps.

    The signed hash-chain proves no *third party* altered history, but the key
    holder can still rewrite the whole chain (see module docstring). Anchoring the
    head hash to a public timestamp (OpenTimestamps → Bitcoin) defends against that
    and gives an independently-provable "this existed by time T" — the basis of a
    priority claim.

    Writes the head to runs/ledger.head and stamps it with the `ots` client when
    available (→ runs/ledger.head.ots); otherwise writes the head and explains how
    to anchor it manually. Network only — never on the hot path. Returns a status
    dict; degrades loudly, never silently.
    """
    head = head_hash()
    if head is None:
        return {"anchored": False, "reason": "ledger is empty — nothing to anchor"}
    RUN_DIR.mkdir(exist_ok=True)
    HEAD_FILE.write_text(head + "\n")
    ots = shutil.which("ots")
    if ots is None:
        return {
            "anchored": False,
            "head": head,
            "head_path": str(HEAD_FILE),
            "reason": (
                "OpenTimestamps client not found. Install it (`pip install opentimestamps-client`), "
                f"then `ots stamp {HEAD_FILE}` to anchor and `ots verify {HEAD_FILE}.ots` later."
            ),
        }
    try:
        subprocess.run(
            [ots, "stamp", str(HEAD_FILE)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        return {
            "anchored": False,
            "head": head,
            "head_path": str(HEAD_FILE),
            "reason": f"`ots stamp` failed ({exc}); head written — anchor it manually.",
        }
    return {
        "anchored": True,
        "head": head,
        "head_path": str(HEAD_FILE),
        "proof_path": str(OTS_PROOF),
    }


# --- verify -------------------------------------------------------------


def verify_ledger() -> tuple[bool, list[str]]:
    """Re-derive every hash, walk the chain, and check every signature."""
    problems: list[str] = []
    records = _read_records()
    if not records:
        return True, ["ledger is empty"]

    pub = _load_pubkey()
    prev = GENESIS_PREV
    for i, rec in enumerate(records):
        recomputed = content_hash(_content_of(rec))

        if rec.get("id") != i + 1:
            problems.append(
                f"record {i + 1}: id={rec.get('id')} out of sequence (forked or gapped chain)"
            )
        if recomputed != rec["content_hash"]:
            problems.append(f"record {i + 1}: content_hash mismatch (content was altered)")
        if rec["prev_hash"] != prev:
            problems.append(f"record {i + 1}: broken chain (prev_hash does not match prior record)")
        try:
            pub.verify(
                bytes.fromhex(rec["signature"]),
                (rec["prev_hash"] + rec["content_hash"]).encode(),
            )
        except InvalidSignature:
            problems.append(f"record {i + 1}: invalid signature")

        prev = rec["content_hash"]

    return (len(problems) == 0), problems
