# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check the upstream simulator and scorer with privileged controls or a separate probe-only estimator."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REVISION = "1f03d78e959cf02469568250f61f9af88a53146f"
TASK = "time_budgeted_hamlearn_10q"
DEVICE = "hamlearn_10q_chain_v1"


def check_release(root: Path, logs: Path, *, blind: bool) -> dict[str, object]:
    """Run a fresh qsim session, poll every probe and score with upstream's standalone verifier."""
    git = ["git", "-C", str(root)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION or subprocess.check_output([*git, "status", "--porcelain"]):
        raise RuntimeError(f"Expected an unmodified checkout of GaugeForge/Quantum-Harbor at {REVISION}")
    configs = root / "configs"
    materials = configs / "task_materials" / TASK
    os.environ.update(
        QIQCBENCH_CONFIGS=str(configs),
        QIQCBENCH_TASK_PUBLIC_DIR=str(materials / "public"),
        QIQCBENCH_HIDDEN_SCORER_PATH=str(materials / "hidden" / "hidden_scorer.yaml"),
        QSIM_SNAPSHOT_HIDDEN_TRUTH="0",
        QSIM_BACKEND_MODE="simulator",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    sys.path.insert(0, str(root / "src"))
    from qiqcbench.qsim.actions.analog import submit_hamiltonian_probe_batch
    from qiqcbench.qsim.actions.base import ActionContext
    from qiqcbench.qsim.actions.common import get_device_spec, get_job_result, submit_final_answer
    from qiqcbench.qsim.server import _state_from_options

    scorer = root / "harbor_tasks" / TASK / "tests" / "score_hamlearn.py"
    state = _state_from_options(
        task_id=TASK,
        device_id=DEVICE,
        hidden_path=str(configs / "devices" / f"{DEVICE}.hidden.example.yaml"),
        log_dir=str(logs),
    )
    ctx = ActionContext(state=state, surface="mcp")
    spec = get_device_spec(ctx, device_id=DEVICE)
    cases = {}

    def grade(name: str, *, missing_answer: bool = False) -> None:
        report_path = logs / "score_report.json"
        report_path.unlink(missing_ok=True)
        answer_path = logs / ("lost.json" if missing_answer else "final_answer.json")
        run = subprocess.run(
            [sys.executable, str(scorer), str(logs / "experiment_log.jsonl"), str(answer_path), str(logs)],
            capture_output=True,
            timeout=300,
        )
        if missing_answer:
            if run.returncode != 3 or report_path.exists():
                raise RuntimeError("Missing accepted artifact should cause an infrastructure failure")
            cases[name] = {"scorer_exit": run.returncode, "reward": None, "mask_sample": True}
        else:
            if run.returncode not in (0, 1) or not report_path.is_file():
                raise RuntimeError(f"{name} returned no valid verdict (scorer exit {run.returncode})")
            report = json.loads(report_path.read_text())
            reward = int(run.returncode == 0)
            if report["reward_binary"] != reward or report["task_id"] != TASK:
                raise RuntimeError(f"Unexpected scorer report for {name}")
            result = report["result"]
            if name != "no_submission" and (not result or result["binary_pass"] is not bool(reward)):
                raise RuntimeError(f"{name} failed before scientific scoring")
            if result and result["verifiable_activity_consistent"] != (name != "incorrect_activity"):
                raise RuntimeError(f"{name} did not reach the expected evidence gate")
            if not blind and reward != int(name == "known_answer_control"):
                raise RuntimeError(f"Incorrect control verdict for {name}")
            cases[name] = {"scorer_exit": run.returncode, "reward": reward, "mask_sample": False}
            if blind:
                cases[name].update({key: result[key] for key in ("linf", "relative_l2", "budget_used_us")})

    def measure(batch: list[dict[str, object]]) -> list[float]:
        job = submit_hamiltonian_probe_batch(ctx, device_id=DEVICE, rows=batch)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = get_job_result(ctx, job_id=job["job_id"])
            if response["status"] in ("complete", "failed"):
                break
            time.sleep(0.1)
        if response["status"] != "complete":
            raise RuntimeError("Qsim did not complete the reference probes")
        if response["data"] is None:
            artifact = response["metadata"]["result_artifact"]
            raw = (logs / artifact["relative_path"]).read_bytes()
            if len(raw) != artifact["size_bytes"] or hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
                raise RuntimeError("Qsim published a corrupt raw-shot artifact")
            response = json.loads(raw)
        rows = response["data"]["rows"]
        if len(rows) != len(batch) or any(row["status"] != "accepted" for row in rows):
            raise RuntimeError("Qsim rejected a probe")
        return [sum(row["raw_pauli_outcomes"]) / row["num_internal_repetitions"] for row in rows]

    try:
        if blind:
            from estimator import TIME_US, design, estimate

            probes, duration = design(), TIME_US
            batch_size = spec["max_rows_per_batch"]
            means = [m for i in range(0, len(probes), batch_size) for m in measure(probes[i : i + batch_size])]
            coefficients, sigma = estimate(
                [entry["pauli"] for entry in spec["terms"]], means, spec["num_internal_repetitions"]
            )
            details = "Balanced neighbor signs. Local linear inversion followed by finite-time corrections and sparsification."
        else:
            probes = [{"initial_state": ["z+"] * 10, "evolve_time_us": 0.1, "observable_pauli": "XIIIIIIIII"}]
            duration = 0.1
            measure(probes)
            grade("no_submission")
            coefficients = [0.0] * spec["num_terms"]
            sigma = [0.1] * spec["num_terms"]
            details = "One probe and a synthetic verifier control. No inference or agent."
        activity = {
            "accepted_probe_rows": len(probes),
            "total_accepted_evolution_time_us": duration * len(probes),
            "min_accepted_evolve_time_us": duration,
            "max_accepted_evolve_time_us": duration,
        }
        answer = {
            "hamiltonian_convention": spec["hamiltonian_convention"],
            "term_order_convention": spec["term_order_convention"],
            "num_terms": spec["num_terms"],
            "omega_vector_raw_rad_per_us": coefficients,
            "omega_vector_raw_rad_per_us_1sigma": sigma,
            "activity_summary": {
                "schema_version": 2,
                "verifiable": activity,
                "trajectory": {
                    "protocol": "fixed_design",
                    "fit_model": "hybrid" if blind else "other",
                    "trajectory_details": details,
                },
            },
        }
        submit_final_answer(ctx, task_id=TASK, answer=answer)
        if blind:
            grade("probe_only_estimator")
        else:
            from qiqcbench.qsim.qtypes.blackbox_analog_dynamics.device import hidden_coefficient_vector

            grade("incorrect_coefficients")
            # Privileged check of the original verifier. Never expose this vector to a policy.
            answer["omega_vector_raw_rad_per_us"] = list(hidden_coefficient_vector(state.hidden, state.public))
            activity["accepted_probe_rows"] = 2
            submit_final_answer(ctx, task_id=TASK, answer=answer)
            grade("incorrect_activity")
            activity["accepted_probe_rows"] = 1
            submit_final_answer(ctx, task_id=TASK, answer=answer)
            grade("known_answer_control")
            grade("missing_accepted_answer_artifact", missing_answer=True)
    finally:
        state.jobs._executor.shutdown(wait=True)
    return {"revision": head, "task_id": TASK, "probe_rows": len(probes), "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Clean, pinned Quantum-Harbor checkout")
    parser.add_argument("--blind", action="store_true", help="Run the probe-only solver instead of the controls")
    args = parser.parse_args()
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="hamlearn-check-") as scratch:
        output = check_release(args.checkout.resolve(), Path(scratch), blind=args.blind)
    print(json.dumps({**output, "elapsed_ms": round(1000 * (time.monotonic() - start))}, indent=2))
