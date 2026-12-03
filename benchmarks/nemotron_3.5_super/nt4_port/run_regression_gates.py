# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run local NT4/Super 3.5 shared-path gates; any failure, skip or empty suite fails."""

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


SUITES = {
    "model_state": (
        "vllm",
        [
            "tests/model_executor/test_nemotron_h_quantization.py",
            "tests/config/test_speculative_draft_hf_overrides.py",
            "tests/v1/worker/test_mamba_utils.py",
            "tests/v1/worker/test_mamba_hybrid_model_state.py",
            "tests/v1/attention/test_replayssm_metadata_builder.py",
            "tests/model_executor/test_replayssm_warmup.py",
            "tests/model_executor/model_loader/test_mtp_validation.py",
        ],
    ),
    "mamba_replay": (
        "vllm",
        [
            "tests/kernels/mamba/test_ssu_dispatch.py",
            "tests/kernels/mamba/test_replayssm_standard_decode_mamba2.py",
            "tests/kernels/mamba/test_replayssm_prefill_decode_equivalence_mamba2.py",
            "--deselect=tests/kernels/mamba/test_ssu_dispatch.py::test_flashinfer_import_error",
        ],
    ),
    "moe": (
        "vllm",
        [
            "tests/kernels/moe/test_trtllm_nvfp4_moe.py",
            "-k",
            "relu2 or nt4",
        ],
    ),
    "dwdp": (
        "vllm",
        [
            "tests/model_executor/offloader/test_dwdp.py",
            "-k",
            "nvfp4_merge_free or moe_refit_matches",
        ],
    ),
    "quantization": (
        "vllm",
        [
            "tests/quantization/test_online.py",
            "-k",
            "reuses_kernel or backend_contract or nt4_online or one_sided or original_expert_weights or moe_tp_weight_quant",
        ],
    ),
    "transfer": (
        "vllm",
        [
            "tests/v1/kv_connector/unit/test_nixl_connector_hma.py",
            "tests/v1/kv_connector/unit/test_nixl_desc_geometry.py",
            "tests/v1/kv_connector/unit/test_mooncake_store_hma_e2e.py",
            "tests/v1/kv_connector/unit/test_mooncake_store_layout.py",
            "--deselect=tests/v1/kv_connector/unit/test_nixl_connector_hma.py::test_fewer_blocks_with_hma[google/gemma-3-1b-it-512]",
        ],
    ),
    "flashinfer_prims": (
        "flashinfer",
        [
            "tests/prims_ts/test_moe_nvfp4_support.py",
            "-k",
            "relu2 or per_token or nt4 or resident_weights",
        ],
    ),
    "flashinfer_replay": ("flashinfer", ["tests/mamba/test_replayssm_materialize.py"]),
    "super35_engine": (
        "vllm",
        [
            "tests/v1/e2e/test_replayssm_decode.py",
            "-k",
            "super35_local",
        ],
    ),
}


def main() -> int:
    """Write per-suite logs/JUnit and a machine-readable, nonempty pass/fail report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path)
    parser.add_argument("--flashinfer-root", type=Path)
    parser.add_argument("--python", default=sys.executable, help="Python with the built vLLM/FlashInfer runtime")
    parser.add_argument("--suite", action="append", choices=SUITES, help="Repeat to select suites; default: all")
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(SUITES, indent=2))
        return 0
    selected = args.suite or list(SUITES)
    roots = {"vllm": args.vllm_root, "flashinfer": args.flashinfer_root}
    if args.report_dir is None or any(roots[SUITES[name][0]] is None for name in selected):
        parser.error("Supply --report-dir and each selected suite's source root")
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {"status": "failed", "suites": {}}
    report_path = report_dir / "regression-gates.json"
    report_path.write_text(json.dumps(report, indent=2))
    for name in selected:
        repository, tests = SUITES[name]
        xml = report_dir / f"{name}.xml"
        xml.unlink(missing_ok=True)
        command = [args.python, "-m", "pytest", "-q", "-ra", *tests, f"--junitxml={xml}"]
        started = time.monotonic()
        print(f"Running {name}", flush=True)
        with (report_dir / f"{name}.log").open("w") as log:
            result = subprocess.run(
                command,
                cwd=roots[repository],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                check=False,
            )
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        if xml.exists():
            for suite in ET.parse(xml).getroot().iter("testsuite"):
                for key in counts:
                    counts[key] += int(suite.get(key, "0"))
        passed = (
            result.returncode == 0
            and counts["tests"] > 0
            and not any(counts[key] for key in ("failures", "errors", "skipped"))
        )
        report["suites"][name] = {
            "status": "passed" if passed else "failed",
            "counts": counts,
            "returncode": result.returncode,
            "command": command,
            "cwd": str(roots[repository].resolve()),
            "seconds": time.monotonic() - started,
        }
        report_path.write_text(json.dumps(report, indent=2))
        print(f"{name}: {report['suites'][name]['status']} {counts}", flush=True)
    if all(suite["status"] == "passed" for suite in report["suites"].values()):
        report["status"] = "passed"
    report_path.write_text(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
