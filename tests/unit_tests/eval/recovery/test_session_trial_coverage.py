# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict consumer boundary controls; fixture metadata is not a new runtime acceptance claim."""

import hashlib
import json

import pytest

from nemo_gym.eval.recovery.evidence import (
    CollectedEvidence,
    ManagedRecoveryFact,
    _managed_trial_metadata,
)
from nemo_gym.eval.recovery.gate import (
    trial_health,
    trial_verdict,
)
from nemo_gym.eval.recovery.planner import decide_from_collected
from tests.helpers.recovery_health import recorded_run


def session_fixture(case="healthy"):
    value = json.loads(recorded_run(f"cpu-grading-mcqa-{case}"))
    c = CollectedEvidence.model_validate(value)
    row = c.results[0]
    environment = c.quality["provenance"]["servers"][row["_ng_environment_server"]]
    environment["implementation"] = "single_agent_turn_legacy"
    row["_ng_result_type"] = "single_agent_turn_legacy"
    row["materialized_task_id"] = "dataset-task"
    t = row["ng_trial_observations"]
    t["task_id"] = "dataset-task"
    t["turns"][0]["task_id"] = "dataset-task"
    t["invocations"][0].update(in_session=True, verification_skipped=None, invocation_id="root")
    t["turns"][0]["invocation_id"] = "root"
    c.checkpoint_enabled = False
    c.managed_selection = [
        ManagedRecoveryFact(identity=(0, 0), attempts=0, max_attempts=3, pending=False, reserved=False)
    ]
    return c


def health(c):
    d = decide_from_collected(c, max_infra_retries=3, max_walltime_s=None, live_job=False)
    return trial_health(d, c)[0]


@pytest.mark.parametrize("case,reward", [("healthy", 1), ("wrong", 0)])
def test_session_consumer_boundary_keeps_ordinary_wrong_zero(case, reward):
    c = session_fixture(case)
    assert c.results[0]["reward"] == reward
    assert health(c) is True


@pytest.mark.parametrize(
    "mutation",
    [
        "checkpoint",
        "unknown_checkpoint",
        "missing_id",
        "wrong_id",
        "foreign_invocation",
        "multiple_invocations",
        "missing_verifier",
        "failed_verifier",
        "tool",
        "wrong_turn",
        "wrong_response",
        "recovered",
        "no_reader",
        "stale",
        "wrong_session",
        "skip",
    ],
)
def test_session_metadata_is_reported_and_only_grading_or_failures_reject(mutation):
    c = session_fixture()
    assert health(c) is True
    row = c.results[0]
    t = row["ng_trial_observations"]
    if mutation == "checkpoint":
        c.checkpoint_enabled = True
    elif mutation == "unknown_checkpoint":
        c.checkpoint_enabled = None
    elif mutation == "missing_id":
        row.pop("materialized_task_id")
    elif mutation == "wrong_id":
        row["materialized_task_id"] = "another-task"
    elif mutation == "foreign_invocation":
        t["invocations"][0]["invocation_id"] = "activation-2"
    elif mutation == "multiple_invocations":
        t["invocations"].append(dict(t["invocations"][0]))
    elif mutation == "missing_verifier":
        t["verifier_invocations"] = []
    elif mutation == "failed_verifier":
        t["verifier_invocations"][0]["status"] = "failed"
    elif mutation == "tool":
        t["tool_call_count"] = 1
    elif mutation == "wrong_turn":
        t["turns"][0]["rollout_id"] = "foreign"
    elif mutation == "wrong_response":
        t["invocations"][0]["model_calls"][0]["response_id"] = "foreign"
    elif mutation == "recovered":
        row["_ng_failure_events"] = {"unselected": {"boundary": "model"}}
    elif mutation == "no_reader":
        c.managed_selection = None
    elif mutation == "stale":
        c.quality["source_matches"] = False
    elif mutation == "wrong_session":
        t["invocations"][0]["in_session"] = False
    elif mutation == "skip":
        t["invocations"][0]["verification_skipped"] = True
    if mutation in {"missing_verifier", "failed_verifier", "recovered", "no_reader", "stale", "skip"}:
        # No bound grading, a failure no recovery accounts for, or an unreadable source.
        assert health(c) is None
    else:
        # Session metadata is trajectory evidence: reported, never a coverage condition.
        d = decide_from_collected(c, max_infra_retries=3, max_walltime_s=None, live_job=False)
        passed, reason, report = trial_verdict(d, c)
        assert passed is True and report["trajectory_evidence"]["incomplete"] == 1, reason


@pytest.mark.parametrize(
    "config,expected",
    [
        (None, None),
        ("[]", None),
        ("checkpoint: [bad]", None),
        ("{}", False),
        ("checkpoint: {enabled: false}", False),
        ("checkpoint: {enabled: true, control_auth_token: fixture}", True),
    ],
)
def test_reader_checkpoint_fact_comes_from_bound_saved_config(tmp_path, config, expected):
    from nemo_gym.eval.recovery.evidence import select_managed_evidence
    from tests.helpers.recovery_store_runs import collect_isolated, save_store_run

    save_store_run(tmp_path, "healthy")
    path = tmp_path / "artifacts/rollouts_resolved_config.yaml"
    if config is not None:
        path.write_text(config)
    selected = select_managed_evidence(collect_isolated(tmp_path), tmp_path)
    assert selected.managed_reader_error is None
    assert selected.checkpoint_enabled is expected


@pytest.mark.parametrize(
    "task_input,expected_id",
    [({"question": "example"}, "original-task"), ([], None)],
)
def test_reader_uses_the_store_input_for_native_session_identity(tmp_path, task_input, expected_id):
    config = b"{}"
    config_name = "rollouts_resolved_config.yaml"
    (tmp_path / config_name).write_bytes(config)
    config_digests = {config_name: hashlib.sha256(config).hexdigest()}

    class Store:
        def inputs_for(self, results):
            assert results == [row]
            yield {
                "task_id": {"taskset": "example", "task_id": "original-task"},
                "task_input": task_input,
            }

    row = {"_ng_result_type": "single_agent_turn", "ng_trial_observations": {"task_id": "observed-task"}}
    result, checkpoint_enabled = _managed_trial_metadata(tmp_path, config_digests, None, [row], Store())

    assert row == {"_ng_result_type": "single_agent_turn", "ng_trial_observations": {"task_id": "observed-task"}}
    assert result[0]["ng_trial_observations"] == row["ng_trial_observations"]
    assert result[0].get("materialized_task_id") == expected_id
    assert checkpoint_enabled is (False if expected_id else None)
