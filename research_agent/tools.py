"""
Tools the research agent can call.

run_python executes code the model wrote. It runs in a separate process with a
timeout and a scratch working directory, and stdin is closed. That stops the
agent from hanging the loop and contains casual file writes to a scratch dir.

SECURITY NOTE: a bare subprocess is NOT a security boundary. The code still runs
as your user with your network and filesystem. For anything you don't fully
trust, set RESEARCH_AGENT_SANDBOX to a command prefix that confines it, e.g.

    export RESEARCH_AGENT_SANDBOX="firejail --quiet --net=none --private"
    export RESEARCH_AGENT_SANDBOX="bwrap --unshare-all --ro-bind / / --tmpfs /tmp"
    export RESEARCH_AGENT_SANDBOX="docker run --rm --network=none -v {dir}:{dir} -w {dir} python:3"

The prefix is prepended to the interpreter invocation; `{dir}` (if present) is
substituted with the scratch working directory. Unset → the plain subprocess,
which is "safe enough for code you wrote or fully trust," not a sandbox.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_TIMEOUT = 30  # seconds
_IMAGE_SUFFIXES = {".png", ".pdf", ".svg", ".jpg", ".jpeg"}

# Bundled nsjail profile (shipped inside the package so it resolves for source,
# editable, and wheel installs alike) + the sentinel that selects it.
JAIL_CFG = Path(__file__).resolve().parent / "jail.cfg"
_SANDBOX_DEFAULT = "default"  # RESEARCH_AGENT_SANDBOX=default → the bundled nsjail profile
# Read-only system paths jail.cfg already bind-mounts; an interpreter prefix under one
# of these needs no extra mount (and re-mounting it would be a duplicate-mount conflict).
_SYSTEM_MOUNTS = ("/usr", "/bin", "/lib", "/lib64")


def _under_system_mount(path: str) -> bool:
    """True if `path` is already covered by jail.cfg's read-only system mounts."""
    return any(path == m or path.startswith(m + "/") for m in _SYSTEM_MOUNTS)


def _bundled_nsjail(workdir: str) -> list[str]:
    """The bundled nsjail invocation (RESEARCH_AGENT_SANDBOX=default): confine via the
    shipped jail.cfg, bind-mount the scratch dir rw at its real path, and cwd into it.
    Fails loud if nsjail or the profile is missing — a security setting must never
    silently degrade to no confinement."""
    if shutil.which("nsjail") is None:
        raise ValueError(
            "RESEARCH_AGENT_SANDBOX=default needs `nsjail` on PATH (https://github.com/"
            "google/nsjail); install it, or set RESEARCH_AGENT_SANDBOX to your own prefix."
        )
    if not JAIL_CFG.exists():
        raise ValueError(f"bundled nsjail profile not found at {JAIL_CFG}")
    cmd = [
        "nsjail",
        "--quiet",
        "--config",
        str(JAIL_CFG),
        "--bindmount",
        f"{workdir}:{workdir}",
    ]
    # The running interpreter + its packages must be reachable inside the jail. In a
    # virtualenv, sys.executable and site-packages live under sys.prefix (and the stdlib
    # under sys.base_prefix) — paths jail.cfg's system mounts don't cover — so bind-mount
    # those prefixes read-only, skipping any already under a system mount.
    for prefix in dict.fromkeys((sys.prefix, sys.base_prefix)):
        if not _under_system_mount(prefix):
            cmd += ["--bindmount_ro", f"{prefix}:{prefix}"]
    cmd += ["--cwd", workdir, "--"]
    return cmd


def _sandbox_prefix(workdir: str) -> list[str]:
    """Command prefix from RESEARCH_AGENT_SANDBOX (with {dir} → workdir), or [].
    The sentinel value `default` selects the bundled nsjail profile (jail.cfg)."""
    spec = os.environ.get("RESEARCH_AGENT_SANDBOX", "").strip()
    if not spec:
        return []
    if spec == _SANDBOX_DEFAULT:
        return _bundled_nsjail(workdir)
    try:
        return shlex.split(spec.replace("{dir}", workdir))
    except ValueError as exc:  # fail loud — a broken security setting must not silently no-op
        raise ValueError(f"malformed RESEARCH_AGENT_SANDBOX ({exc}): {spec!r}") from exc


def _capture_figures(workdir: Path, assets_dir) -> list[dict]:
    """Copy any image files the script produced into assets_dir, content-addressed."""
    if not assets_dir:
        return []
    assets = Path(assets_dir)
    assets.mkdir(parents=True, exist_ok=True)
    figures = []
    for path in sorted(workdir.iterdir()):
        if not path.is_file() or path.name == "experiment.py":
            continue
        if path.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        name = f"{digest[:16]}{path.suffix.lower()}"  # content-addressed → dedup + provenance
        target = assets / name
        if not target.exists():  # parallel workers may write the same figure concurrently;
            fd, tmp = tempfile.mkstemp(dir=str(assets), suffix=path.suffix.lower())
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, target)  # atomic on the same filesystem → never a torn file
        figures.append({"name": name, "sha256": digest, "bytes": len(data)})
    return figures


def run_python(code: str, timeout: int = DEFAULT_TIMEOUT, assets_dir=None) -> dict:
    """
    Run a snippet of Python and capture its output. If `assets_dir` is given, any
    image files the script writes to its working directory (e.g. a saved matplotlib
    figure) are copied there under content-addressed names and returned in `figures`.
    """
    with tempfile.TemporaryDirectory(prefix="exp_") as workdir:
        script = Path(workdir) / "experiment.py"
        script.write_text(code)
        cmd = [*_sandbox_prefix(workdir), sys.executable, str(script)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
            return {
                "code": code,
                "stdout": proc.stdout[-8000:],
                "stderr": proc.stderr[-4000:],
                "returncode": proc.returncode,
                "figures": _capture_figures(Path(workdir), assets_dir),
            }
        except subprocess.TimeoutExpired:
            return {
                "code": code,
                "stdout": "",
                "stderr": f"TimeoutExpired after {timeout}s",
                "returncode": -1,
                "figures": [],
            }


# --- Anthropic tool schemas ---------------------------------------------
# These are advertised to the model so it knows what it can call.

TOOL_SCHEMAS = [
    {
        "name": "run_python",
        "description": (
            "Execute a self-contained Python script to verify a claim and return "
            "its stdout, stderr, and exit code. Use it as a symbolic/numeric "
            "verifier: sympy (symbolic algebra, proof by simplification), mpmath "
            "(arbitrary precision), and numpy are available if installed. Set "
            "random seeds. Print the numbers or summary you care about; only "
            "stdout is returned to you. If you save a figure to a file (e.g. "
            "matplotlib savefig('plot.png')), it is captured for the paper."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Complete Python source to run.",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "search_literature",
        "description": (
            "Search arXiv for papers relevant to your sub-question and get back "
            "their ids, titles, authors, and abstracts. Use it to ground a claim "
            "in prior work — named theorems, known bounds, counterexamples — and "
            "to collect citable sources. Cite results by their arXiv id."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords or a short phrase describing what to look for.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "How many papers to return (1-10).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_source",
        "description": (
            "Read the actual full text of a source you found (not just its "
            "abstract), by its id (e.g. arXiv:2401.01234). Use this to ground a "
            "claim in what a paper really says before you rely on it. Returns the "
            "article text; the harness records a hash of exactly what you read."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "source_id": {
                    "type": "string",
                    "description": "The id of a source from a previous search_literature result.",
                }
            },
            "required": ["source_id"],
        },
    },
    {
        "name": "record_finding",
        "description": (
            "Record a finding to the signed provenance ledger once you are "
            "confident. The harness automatically attaches the most recent "
            "run_python result, the sources you pulled, and any full text you "
            "read as ground-truth evidence, so you do not pass code. Optionally "
            "include `learnings`: the atomic, source-bound facts you established."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hypothesis": {
                    "type": "string",
                    "description": "The hypothesis you tested.",
                },
                "conclusion": {
                    "type": "string",
                    "description": "What the evidence shows.",
                },
                "learnings": {
                    "type": "array",
                    "description": "Atomic facts you established, each bound to the source ids that support it.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "fact": {
                                "type": "string",
                                "description": "One self-contained, checkable claim.",
                            },
                            "source_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Ids of sources supporting this fact (from your searches).",
                            },
                            "confidence": {
                                "type": "number",
                                "description": "0..1 confidence in this fact.",
                            },
                        },
                        "required": ["fact"],
                    },
                },
            },
            "required": ["hypothesis", "conclusion"],
        },
    },
]
