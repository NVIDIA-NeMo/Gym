# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score one MolDraft answer the way the released records were scored. Runs only inside a grading sandbox.

usage: python grade_answer.py REFERENCE_XYZ ANSWER_XYZ CHARGE UHF WORKDIR VERDICT_JSON

GFN2-xTB single points (MAPPA's own run_xtb helper) give the reference and answer bond orders at the reference's
charge and unpaired electrons, then the released structure_verifier.verify_arrays decides. The answer is only parsed
as coordinates. The caller owns the whole-case watchdog, which covers both xTB runs.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import structure_verifier as sv
from mappa.chemistry_computations.xtb import run_xtb
from mappa.chemistry_computations.xyz import parse_xyz


def verify_answer(ref_xyz: str, ans_xyz: str, charge: int, uhf: int, workdir: str) -> dict:
    workdir = Path(workdir)
    elements_ref, coords_ref, wbo_ref = run_xtb(ref_xyz, workdir / "ref", charge, uhf, 1)
    try:
        # The released records check composition before the answer's xTB run, which fails on some wrong answers.
        if Counter(parse_xyz(ans_xyz)[0]) != Counter(elements_ref):
            return {
                "flag": "wrong_mol",
                "aam_pass": False,
                "overall_pass": False,
                "verifier_error": False,
                "error": "element composition differs",
            }
        elements, coords, wbo = run_xtb(ans_xyz, workdir / "pred", charge, uhf, 1)
    except (RuntimeError, ValueError, IndexError) as exc:
        return {"flag": "pred_xtb_failed", "overall_pass": False, "verifier_error": False, "error": f"{exc}"}
    try:
        record = sv.verify_arrays(elements_ref, coords_ref, wbo_ref, elements, coords, wbo)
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
    reference, answer, charge, uhf, workdir, verdict = sys.argv[1:7]
    Path(verdict).write_text(json.dumps(verify_answer(reference, answer, int(charge), int(uhf), workdir), default=str))
