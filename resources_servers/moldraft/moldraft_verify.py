"""Score one MolDraft answer the way the released records were scored.

xTB GFN2 single points (MAPPA's own run_xtb helper) give the reference and
answer WBO matrices at the reference charge/uhf, then the released
structure_verifier.verify_arrays decides. The caller owns the 300 s whole-case
watchdog, which covers both xTB runs.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import structure_verifier as sv
from mappa.chemistry_computations.xtb import run_xtb
from mappa.chemistry_computations.xyz import parse_xyz


def verify_answer(ref_xyz, ans_xyz, charge, uhf, workdir, omp_threads=1):
    workdir = Path(workdir)
    eR, xR, wR = run_xtb(ref_xyz, workdir / "ref", charge, uhf, omp_threads)
    if ans_xyz is None or not Path(ans_xyz).is_file():
        return {"flag": "no_answer", "overall_pass": False, "verifier_error": False, "error": "No archived answer.xyz"}
    try:
        # The released records check composition before the answer's xTB run (xTB fails on some wrong ones).
        if Counter(parse_xyz(ans_xyz)[0]) != Counter(eR):
            return {
                "flag": "wrong_mol",
                "aam_pass": False,
                "overall_pass": False,
                "verifier_error": False,
                "error": "element composition differs",
            }
        eP, xP, wP = run_xtb(ans_xyz, workdir / "pred", charge, uhf, omp_threads)
    except (RuntimeError, ValueError, IndexError) as exc:
        return {"flag": "pred_xtb_failed", "overall_pass": False, "verifier_error": False, "error": f"{exc}"}
    try:
        record = sv.verify_arrays(eR, xR, wR, eP, xP, wP)
    except sv.VerificationUnresolved as exc:
        return {
            **exc.verification_record,
            "flag": "verification_unresolved",
            "overall_pass": False,
            "verifier_error": True,
            "error": str(exc),
        }
    record.setdefault("verifier_error", False)
    return record


if __name__ == "__main__":
    # argv: ref_xyz ans_xyz|- charge uhf workdir out_json
    ref, ans, charge, uhf, wd, out = sys.argv[1:7]
    rec = verify_answer(ref, None if ans == "-" else ans, int(charge), int(uhf), wd)
    Path(out).write_text(json.dumps(rec, default=str))
