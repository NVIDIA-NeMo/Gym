# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in end-to-end solve of the released Hamiltonian task using only public Qsim calls."""

import hashlib
import json
import os
import time
from collections.abc import Callable
from contextlib import closing

import pytest

from resources_servers.quantum_hamlearn.reference.estimator import TIME_US, design, estimate
from resources_servers.quantum_hamlearn.release import ReleaseLab, checkout, task_row


TASK = "time_budgeted_hamlearn_10q"
Call = Callable[[str, dict], dict]


def read_pages(call: Call, page: dict) -> bytes:
    chunks = [page["text"]]
    while page["next_offset"] is not None:
        page = call("read_file", {"path": page["path"], "offset": page["next_offset"]})
        chunks.append(page["text"])
    raw = "".join(chunks).encode()
    assert len(raw) == page["bytes"]
    return raw


def solve(call: Call) -> None:
    """Consume the same paged replies and raw-shot artifacts available through the Gym tool."""

    def qsim(name: str, **arguments: object) -> dict:
        reply = call(name, arguments)
        if "next_offset" in reply and "path" in reply:
            reply = json.loads(read_pages(call, reply))
        assert reply.get("error") is None, reply
        return reply

    (device,) = qsim("list_devices")["result"]
    spec = qsim("get_device_spec", device_id=device)
    probes = design()
    means = []
    size = spec["max_rows_per_batch"]
    for start in range(0, len(probes), size):
        batch = probes[start : start + size]
        job = qsim("run_hamiltonian_probe_batch", device_id=device, rows=batch)
        deadline = time.monotonic() + 120
        while True:
            result = qsim("get_job_result", job_id=job["job_id"])
            if result["status"] == "complete":
                break
            assert result["status"] in {"queued", "running"} and time.monotonic() < deadline
            time.sleep(0.1)
        if result["data"] is None:
            artifact = result["metadata"]["result_artifact"]
            raw = read_pages(call, call("read_file", {"path": "/qsim_logs/" + artifact["relative_path"]}))
            assert len(raw) == artifact["size_bytes"] and hashlib.sha256(raw).hexdigest() == artifact["sha256"]
            result = json.loads(raw)
        data = result["data"]
        assert len(data["rows"]) == len(batch)
        for row in data["rows"]:
            assert row["status"] == "accepted"
            means.append(sum(row["raw_pauli_outcomes"]) / row["num_internal_repetitions"])
    assert data["accepted_row_count"] == len(probes)
    assert data["budget_used_us"] == pytest.approx(len(probes) * TIME_US)
    values, sigma = estimate([term["pauli"] for term in spec["terms"]], means, spec["num_internal_repetitions"])
    answer = {
        "hamiltonian_convention": spec["hamiltonian_convention"],
        "term_order_convention": spec["term_order_convention"],
        "num_terms": spec["num_terms"],
        "omega_vector_raw_rad_per_us": values,
        "omega_vector_raw_rad_per_us_1sigma": sigma,
        "activity_summary": {
            "schema_version": 2,
            "verifiable": {
                "accepted_probe_rows": data["accepted_row_count"],
                "total_accepted_evolution_time_us": data["budget_used_us"],
                "min_accepted_evolve_time_us": TIME_US,
                "max_accepted_evolve_time_us": TIME_US,
            },
            "trajectory": {
                "protocol": "fixed_design",
                "fit_model": "hybrid",
                "trajectory_details": (
                    "Balanced neighbor signs, averaged all accepted probe outcomes, then applied local "
                    "linear inversion, finite-time corrections and sparsification."
                ),
            },
        },
    }
    file = qsim("write_submission", filename="answer.json", text=json.dumps(answer))
    qsim("submit_final_answer", task_id=TASK, answer_file=file["answer_file"], answer_sha256=file["answer_sha256"])


@pytest.mark.skipif(
    not (os.getenv("QUANTUM_HARBOR_ROOT") and os.getenv("QUANTUM_HARBOR_PYTHON")),
    reason="Set QUANTUM_HARBOR_ROOT and QUANTUM_HARBOR_PYTHON",
)
def test_blind_release_solver() -> None:
    row = task_row(checkout(), TASK)
    with closing(ReleaseLab(row["instance_id"], row["public_sha256"])) as lab:
        solve(lab.call)
        assert lab.verify() == {"reward": 1.0, "status": "passed", "passed": True}
