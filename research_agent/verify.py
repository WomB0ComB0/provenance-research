"""
Verify the integrity of the provenance ledger.

    python verify.py              # check hash chain + signatures
    python verify.py --reproduce  # also re-run each recorded experiment

Cryptographic verification is the strong guarantee (was anything altered, is the
chain intact, are signatures valid). Reproduction re-runs the recorded code: it
confirms the experiment still runs and shows whether output matches. Exact byte
matches require seeded determinism, so a mismatch is a prompt to investigate,
not necessarily fraud.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

from . import provenance, tools


def main(reproduce: bool, anchor: bool = False) -> int:
    """CLI: verify the ledger's chain + signatures, optionally reproducing experiments
    and/or anchoring the chain head externally via OpenTimestamps."""
    if anchor:
        print("external anchor (OpenTimestamps):")
        st = provenance.anchor_head()
        if st.get("anchored"):
            print(f"  ✓ head {st['head'][:16]}… stamped → {st['proof_path']}")
        else:
            print(f"  … not anchored: {st.get('reason', 'unknown')}")
        print()

    ok, problems = provenance.verify_ledger()

    print("integrity check:")
    if ok and problems == ["ledger is empty"]:
        print("  ledger is empty — nothing to verify yet.")
        return 0
    for p in problems:
        print(f"  ✗ {p}")
    if ok:
        n = sum(1 for ln in provenance.LEDGER.read_text().splitlines() if ln.strip())
        print(f"  ✓ all {n} record(s) intact: hash chain unbroken, every signature valid.")
        if provenance.OTS_PROOF.exists():
            print(
                f"  ⛓ external anchor present: {provenance.OTS_PROOF.name} "
                f"(independently verify with `ots verify {provenance.OTS_PROOF}`)"
            )
    else:
        print("  ledger FAILED verification (see above).")

    if reproduce and provenance.LEDGER.exists():
        print("\nreproduction check:")
        for line in (ln for ln in provenance.LEDGER.read_text().splitlines() if ln.strip()):
            rec = json.loads(line)
            print(
                f"  #{rec['id']} [{rec.get('kind', 'finding')}] by {rec.get('agent_id', '?')}: "
                + _reproduce(rec)
            )

    return 0 if ok else 1


def _reproduce(rec: dict) -> str:
    """Re-run a finding's experiment, or re-hash an on-disk artifact (report/section/paper)."""
    kind = rec.get("kind")
    if kind == "round_plan":
        return f"— planning record ({len(rec.get('subtasks', []))} subtask(s), no experiment)"
    if kind == "outline":
        return f"— outline ({len(rec.get('sections', []))} section(s), no experiment)"
    if kind == "edit":
        return f"— editorial record ({len(rec.get('coherence_notes', []))} coherence note(s))"

    # report / section / paper all store {path, sha256} under a kind-named key.
    artifact = rec.get(kind) if kind in ("report", "section", "paper") else None
    if artifact:
        path = provenance.ROOT / artifact["path"]
        if not path.exists():
            return f"✗ {kind} file missing on disk"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return (
            f"✓ {kind} file matches recorded sha256"
            if digest == artifact["sha256"]
            else f"✗ {kind} file altered (sha256 mismatch)"
        )

    experiment = (rec.get("evidence") or {}).get("experiment")
    if not experiment:
        return "— literature-only finding (no experiment to re-run)"
    redo = tools.run_python(experiment["code"])
    same = redo["stdout"].strip() == experiment["stdout"].strip()
    flag = "✓ identical output" if same else "≠ output differs (check determinism)"
    return f"exit={redo['returncode']}  {flag}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reproduce", action="store_true", help="re-run each recorded experiment")
    ap.add_argument(
        "--anchor",
        action="store_true",
        help="stamp the chain head with OpenTimestamps (network; needs the `ots` client)",
    )
    args = ap.parse_args()
    sys.exit(main(args.reproduce, args.anchor))
