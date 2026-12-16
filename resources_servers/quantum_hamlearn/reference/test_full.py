# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional Qsim integration tests. Run from the Gym checkout with Quantum-Harbor/src on PYTHONPATH."""

from importlib.util import find_spec

import pytest

from resources_servers.quantum_hamlearn.lab import LabError
from resources_servers.quantum_hamlearn.reference.estimator import TIME_US, estimate
from resources_servers.quantum_hamlearn.reference.full import FullLab


pytestmark = pytest.mark.skipif(find_spec("qiqcbench") is None, reason="Requires the pinned Quantum-Harbor checkout")
TEST_KEY = b"fixture for Qsim integration tests only"


@pytest.mark.parametrize("split", ["train", "eval"])
def test_public_solver_and_integrity(split: str) -> None:
    lab = FullLab(key=TEST_KEY, split=split, instance_id="full-scientific-check")
    public = lab.public()
    shots = public["shots_per_row"]
    groups = public["groups"]
    observed = lab.probe(terms=groups[:4], time_us=TIME_US, shots=shots)["plus_counts"]
    with pytest.raises(LabError, match="all ten"):
        lab.submit(estimates={"X0": 0.0})
    observed.update(lab.probe(terms=groups[4:], time_us=TIME_US, shots=shots)["plus_counts"])
    means = [2 * count / shots - 1 for group in groups for count in observed[group]]
    values, _ = estimate(public["paulis"], means, shots)
    for invalid in ({"X0": float("nan")}, {"X0": 3.2}, {"Q0": 0.1}, {}):
        with pytest.raises(LabError):
            lab.submit(estimates=invalid)
    lab.submit(estimates=dict(zip(public["terms"], values, strict=True)))
    score = lab.verify()
    assert score["probes"] == 360 and score["shots_used"] == 360 * shots
    assert score["time_used_us"] == 216 and score["relative_l2"] < 0.16
    assert score["linf"] < 0.11 and score["reward"] > 0.4
    with pytest.raises(LabError, match="closed"):
        lab.probe(terms=["Q0"], time_us=TIME_US, shots=shots)
    with pytest.raises(LabError, match="closed"):
        lab.submit(estimates={"X0": 0.5})
    lab._engine.evidence.accepted_rows[0]["raw_pauli_outcomes"][0] = 999
    with pytest.raises(RuntimeError, match="evidence"):
        lab.verify()
    lab._engine.evidence.accepted_rows.pop()
    with pytest.raises(RuntimeError, match="ledger"):
        lab.verify()


def test_budget_and_submission_controls() -> None:
    train = FullLab(key=TEST_KEY, split="train", instance_id="full-controls")
    held_out = FullLab(key=TEST_KEY, split="eval", instance_id="full-controls")
    assert all(x == 0 or 0.16 <= abs(x) <= 0.43 for x in train._omega.values())
    assert all(x == 0 or 0.46 <= abs(x) <= 0.60 for x in held_out._omega.values())
    device = train.public()
    shots = device["shots_per_row"]
    groups = device["groups"]
    assert device == FullLab(key=TEST_KEY, split="train", instance_id="full-controls").public()
    assert device != FullLab(key=TEST_KEY + b"2", split="train", instance_id="full-controls").public()
    for requested, duration, count in [
        (groups, 1.0, shots),
        (groups, 0.053, shots),
        (groups, float("inf"), shots),
        (groups, 0.1, shots + 1),
        (["Q1", "Q1"], 0.1, shots),
        (["X0"], 0.1, shots),
    ]:
        with pytest.raises(LabError):
            train.probe(terms=requested, time_us=duration, shots=count)
    assert train._engine is None
    assert train.verify()["status"] == "no_submission"
    train.probe(terms=groups, time_us=0.1, shots=shots)
    with pytest.raises(LabError, match="budget"):
        train.probe(terms=groups, time_us=0.1, shots=shots)
    train.submit(estimates={"X0": 0.0})
    score = train.verify()
    assert score["relative_l2"] == 1.0 and score["status"] == "science_failure"
    assert score["probes"] == 360 and score["time_used_us"] == 36
