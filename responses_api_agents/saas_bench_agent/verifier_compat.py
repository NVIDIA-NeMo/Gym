# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Verifier reference: https://github.com/UniPat-AI/SaaS-Bench/blob/bc95ed489aa4fc5bc74b0a227568ccd2d1a39756/tasks/uni-m/Healthcare/healthcare_045/verify.py
# Original tasks: CC-BY-4.0, SaaS-Bench Authors; pinned local compatibility bytes are identified below.
# Adaptation: literal exception-control-flow repairs; goals, criteria, weights and scoring are retained.
"""Audited execution repairs for one immutable v1.1 verifier; criteria stay intact."""

import hashlib
import json
import os
from pathlib import Path


HEALTHCARE_045_SHA256 = "34edf22f2ba0dc301a9ed4047e47faa876522eac9b9c4330d7ca803ebe1f07f2"


def repaired_source(target: Path) -> str | None:
    """Repair known exception handling only for the exact qualified verifier bytes."""
    if target.parent.name != "healthcare_045" or target.name != "verify.py":
        return None
    original = target.read_bytes()
    if hashlib.sha256(original).hexdigest() != HEALTHCARE_045_SHA256:
        raise ValueError("healthcare_045 verifier differs from the audited compatibility repair")
    source = original.decode()
    replacements = [
        (
            "return str(e) if isinstance(e, CheckFail) else _exc_detail(e)",
            'return str(e) if isinstance(e, CheckFail) else "exception: " + str(e)',
        ),
        (
            'raise RuntimeError("form gate failed: form not found in forms table")',
            'raise CheckFail("form gate failed: form not found in forms table")',
        ),
        (
            'raise RuntimeError(_wb_cache["err"])',
            'raise (CheckFail if _wb_cache["err"] == "spreadsheet gate failed: document not found in files_file" else RuntimeError)(_wb_cache["err"])',
        ),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError("Audited verifier repair no longer matches")
        source = source.replace(before, after)
    evidence = os.environ.get("SAAS_VERIFIER_COMPAT_EVIDENCE")
    if evidence:
        Path(evidence).write_text(
            json.dumps(
                {
                    "target": str(target),
                    "original_sha256": HEALTHCARE_045_SHA256,
                    "executed_sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "repairs": [
                        "recursive exception formatter",
                        "missing form outcome",
                        "missing spreadsheet outcome",
                    ],
                    "original_file_modified": False,
                },
                indent=2,
            )
            + "\n"
        )
    return source
