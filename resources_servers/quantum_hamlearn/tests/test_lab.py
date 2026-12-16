# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts for the private split, experiment ledger and physical metrics."""

import json

import pytest

from resources_servers.quantum_hamlearn.lab import Lab, LabError, deployment_key, public_sha256, score_vector
from resources_servers.quantum_hamlearn.prepare import row


KEY = b"only for the unit test devices!!"


def device(split: str = "train") -> Lab:
    return Lab(split=split, instance_id="case-4", key=KEY)


def test_secrets_and_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUANTUM_HAMLEARN_KEY", raising=False)
    with pytest.raises(RuntimeError):
        deployment_key()
    with pytest.raises(ValueError):
        Lab(split="unknown", instance_id="abc", key=KEY)
    a, b = device(), device("eval")
    assert max(abs(x) for x in a._omega.values()) <= 0.43
    assert min(abs(x) for x in b._omega.values() if x) >= 0.46
    item = row(split="train", instance_id="case-4", key=KEY)
    params = item["responses_create_params"]
    assert json.loads(params["input"][1]["content"].split("\n")[1]) == a.public()
    assert item["public_sha256"] == public_sha256(a.public())
    assert set(item) == {"split", "instance_id", "public_sha256", "responses_create_params"}
    assert {t["name"] for t in params["tools"]} == {"probe", "submit"}
    assert KEY.decode() not in json.dumps(item)
    assert not any(str(x) in json.dumps(item) for x in a._omega.values() if x)
    assert Lab(split="train", instance_id="case-4", key=b"a" * 32).public() != a.public()


def test_bad_batches_are_atomic_and_replayable() -> None:
    a, b = device(), device()
    terms = a.public()["terms"]
    for group, time_us, shots in [
        ([], 1, 100),
        (terms[:1] * 2, 1, 100),
        (["fake"], 1, 100),
        (terms, 0.07, 100),
        (terms, float("nan"), 100),
        (terms, 1, True),
        (terms, 1, 4096),
        (terms, 6.0, int(a.public()["time_budget_us"] // (6 * len(terms))) + 1),
    ]:
        with pytest.raises(LabError):
            a.probe(terms=group, time_us=time_us, shots=shots)
    assert a.verify()["shots_used"] == 0
    kwargs = dict(terms=terms, time_us=1.2, shots=512)
    assert a.probe(**kwargs) == b.probe(**kwargs)
    assert a.verify()["time_used_us"] == pytest.approx(19 * 1.2 * 512)
    assert a.verify()["reward"] == 0


def test_submission_is_frozen_and_evidence_bound() -> None:
    lab = device()
    names = lab.public()["terms"]
    measured = names[0]
    lab.probe(terms=[measured], time_us=0.5, shots=64)
    for bad in [{}, {names[1]: 0}, {measured: float("nan")}, {measured: True}, {measured: 1}]:
        with pytest.raises(LabError):
            lab.submit(estimates=bad)
    answer = {measured: 0.0}
    assert lab.submit(estimates=answer) == {"submitted": True}
    answer[measured] = 0.75
    verdict = lab.verify()
    assert verdict["relative_l2"] == 1 and verdict["status"] == "science_failure"
    assert 0 < verdict["reward"] < 0.5
    with pytest.raises(LabError):
        lab.submit(estimates={measured: 0.01})
    lab._records.clear()
    with pytest.raises(RuntimeError, match="evidence"):
        lab.verify()


def test_both_error_gates_are_required() -> None:
    truth = {str(i): 0.5 for i in range(10)}
    assert score_vector(truth, truth)["reward"] == 1
    spread = score_vector(truth, dict.fromkeys(truth, 0.57))
    worst = score_vector(truth, truth | {"2": 0.6})
    assert spread["linf"] < 0.085 and not spread["passed"]
    assert worst["relative_l2"] < 0.12 and not worst["passed"]
    assert spread["reward"] < 0.5 and worst["reward"] < 0.5
