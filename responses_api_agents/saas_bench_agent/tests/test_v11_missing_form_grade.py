# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Missing task output is gradeable; query failures must remain masked."""

import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "gate,dependent,expected_error",
    [
        ("form not found", "exception: form not found", False),
        ("form not found", "exception: opnform psql failed (rc=1): connection refused", True),
        ("form not found", "exception: form not found unexpectedly", True),
        ("connection refused", "exception: form not found", True),
    ],
)
def test_missing_form_sentinel_requires_successful_absence_check(monkeypatch, gate, dependent, expected_error):
    root = Path(__file__).parents[1] / "benchmark_v11"
    monkeypatch.syspath_prepend(str(root))
    saved = {
        name: module for name, module in sys.modules.items() if name == "saas_bench" or name.startswith("saas_bench.")
    }
    for name in saved:
        monkeypatch.delitem(sys.modules, name)
    spec = importlib.util.spec_from_file_location("missing_form_runner", root / "saas_bench/verify_runner.py")
    runner = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(runner)
        output = (
            f"[FAIL] (2pt) Form exists  ({gate})\n"
            f"[FAIL] (1pt) Fields match  ({dependent})\n"
            "SCORE: 0.000  PASS: False  (0/3)\n"
        )
        parsed = runner._parse_verify_output(output)
        assert bool(parsed["errors"]) is expected_error
        assert parsed["score"] == 0 and parsed["earned"] == 0 and parsed["total"] == 3
        assert parsed["checks"][1]["status"] == ("ERROR" if expected_error else "FAIL")
        explicit = runner._parse_verify_output(output.replace("[FAIL] (1pt)", "[ERROR] (1pt)"))
        assert explicit["errors"]
    finally:
        for name in list(sys.modules):
            if name == "saas_bench" or name.startswith("saas_bench."):
                sys.modules.pop(name)
        sys.modules.update(saved)
