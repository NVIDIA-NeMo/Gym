# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end checks of real MCP calls and unmodified release verifiers."""

import hashlib
import json
import os
import select
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from resources_servers.quantum_hamlearn.reference.worker import HAMLEARN, SHADOW


ROOT = os.environ.get("QUANTUM_HARBOR_ROOT")
PYTHON = os.environ.get("QUANTUM_HARBOR_PYTHON")
pytestmark = pytest.mark.skipif(not ROOT or not PYTHON, reason="Set QUANTUM_HARBOR_ROOT and QUANTUM_HARBOR_PYTHON")
MEASUREMENTS = {
    "adaptive_clustered_clbcs_h2o": ("run_pilot_measurements", {"settings": [{"basis": "Z" * 14, "shots": 64}]}),
    "logical_cnot_decoder_calibration": ("run_memory_experiment", {"layout": "d5", "rounds": 2, "shots": 4}),
    HAMLEARN: (
        "run_hamiltonian_probe_batch",
        {"rows": [{"initial_state": ["z+"] * 10, "evolve_time_us": 0.1, "observable_pauli": "XIIIIIIIII"}]},
    ),
    SHADOW: ("run_basis_shots", {"blocks": [{"x": [0] * 6, "settings": [{"basis": "z" * 60, "shots": 4}]}]}),
    "tunable_coupler_cz_netzero": ("run_flux_pulse", {"coupler_flux": 0.0, "shots": 32, "idle_ns": 2.0}),
}


@contextmanager
def worker(task: str, scratch: Path) -> Iterator[subprocess.Popen[str]]:
    """Never leave an isolated worker running after a failed assertion."""
    script = Path(__file__).with_name("worker.py")
    with subprocess.Popen(
        [PYTHON, str(script), ROOT, task, str(scratch)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise


def request(proc: subprocess.Popen[str], op: str, **kwargs: object) -> dict:
    print(json.dumps({"op": op, **kwargs}), file=proc.stdin, flush=True)
    assert select.select([proc.stdout], [], [], 120)[0], "No Qsim response"
    return json.loads(proc.stdout.readline())


def call(proc: subprocess.Popen[str], name: str, **kwargs: object) -> object:
    return request(proc, "call", name=name, arguments=kwargs)["result"]


@pytest.mark.parametrize("task", MEASUREMENTS)
def test_measure_then_no_submission(task: str, tmp_path: Path) -> None:
    tool, args = MEASUREMENTS[task]
    with worker(task, tmp_path) as proc:
        tools = {entry["name"]: entry for entry in request(proc, "list")["tools"]}
        assert tools[tool]["parameters"]["type"] == "object"
        assert tools[tool]["type"] == "function" and tools[tool]["strict"] is False
        assert ("answer_file" in tools["submit_final_answer"]["parameters"]["properties"]) == (
            task in {SHADOW, HAMLEARN}
        )
        assert "error" in call(proc, "grade")
        assert "error" in call(proc, tool)
        (device_id,) = call(proc, "list_devices")
        spec = call(proc, "get_device_spec", device_id=device_id)
        assert spec["device_id"] == device_id
        job = call(proc, tool, device_id=device_id, **args)
        deadline = time.monotonic() + 60
        while True:
            data = call(proc, "get_job_result", job_id=job["job_id"])
            if data["status"] == "complete":
                break
            assert data["status"] in {"running", "queued"} and time.monotonic() < deadline
            time.sleep(0.1)
        assert data["data"]["kind"] and len(data["data"]) > 1
        assert request(proc, "grade") == {"reward": 0}
        assert proc.wait(timeout=10) == 0
        assert (tmp_path / "verifier/reward.txt").read_text().strip() == "0"


def test_shadow_idle_session_has_bootstrap_proof(tmp_path: Path) -> None:
    with worker(SHADOW, tmp_path) as proc:
        assert request(proc, "grade") == {"reward": 0}


def test_missing_submitted_file_is_ungraded(tmp_path: Path) -> None:
    with worker(HAMLEARN, tmp_path) as proc:
        request(proc, "list")
        contents = b'{"incomplete":true}'
        (tmp_path / "submission/user.json").write_bytes(contents)
        digest = hashlib.sha256(contents).hexdigest()
        refused = call(proc, "submit_final_answer", task_id=HAMLEARN, answer_file="../user.json", answer_sha256=digest)
        assert "error" in refused and str(tmp_path) not in json.dumps(refused)
        answer = call(proc, "submit_final_answer", task_id=HAMLEARN, answer_file="user.json", answer_sha256=digest)
        assert "error" not in answer
        (tmp_path / "qsim_logs/final_answer.json").unlink()
        verdict = request(proc, "grade")
        assert "error" in verdict and "reward" not in verdict
        assert proc.wait(timeout=10) != 0
        assert not (tmp_path / "verifier/reward.txt").exists()
