"""Z3 SMT2 invariant proofs for decoder softmax, uint8 resize, and postprocess thresholds."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent
PROOFS = (
    "decoder_softmax.smt2",
    "resize_fixed_point.smt2",
    "threshold_boundary.smt2",
)


@pytest.mark.parametrize("proof_name", PROOFS)
def test_z3_invariant_proof(proof_name: str) -> None:
    """Verify each SMT2 invariant proof is unsatisfiable (property holds universally)."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 solver is required to run SMT2 proofs")
    proof = PROOFS_DIR / proof_name
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert lines == ["unsat"], f"{proof_name} returned {completed.stdout!r}"
