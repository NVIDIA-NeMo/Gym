# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefix pass@K on TB4: per-test grading and the sandbox settings a row may carry."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from resources_servers.terminal_bench_4 import lifecycle
from resources_servers.terminal_bench_4.app import NO_TEST_REPORT, _RowSettingsLoader, ctrf_test_statuses
from resources_servers.terminal_bench_4.environment import Environment
from resources_servers.terminal_bench_4.models import TaskRowSettings
from resources_servers.terminal_bench_4.tests.test_environment import PUBLIC_NETWORK, make_environment
from resources_servers.terminal_bench_4.tests.test_resources_sessions import Harness


def _ctrf(**statuses: str) -> str:
    return json.dumps({"results": {"tests": [{"name": name, "status": status} for name, status in statuses.items()]}})


def _grading(harness: Harness, monkeypatch, *, reward: float | None = 0.0, report: str | None = None, source=None):
    """Grade every session with an official `reward` and, if given, a CTRF `report`, as the verifier writes them."""

    async def finalize(session, *, grade):
        if grade:
            if report is not None:
                (session.directory / "verifier").mkdir(parents=True, exist_ok=True)
                (session.directory / "verifier" / "ctrf.json").write_text(report)
            if reward is not None:
                session.result["verifier_result"] = {"rewards": {"reward": reward}} | (
                    {"source": source} if source else {}
                )
        await lifecycle.cleanup(session)

    monkeypatch.setattr(lifecycle, "finalize_session", finalize)


def _verify(harness: Harness, **row) -> dict:
    harness.row |= {"target_tests": ["t::a"], "no_break_tests": ["t::b"]} | row
    with TestClient(harness.server.setup_webserver()) as client:
        seeded = client.post("/seed_session", json=harness.seed().model_dump(mode="json"))
        assert seeded.status_code == 200, seeded.text
        verified = client.post("/verify", json=harness.verify_body())
        assert verified.status_code == 200, verified.text
        return verified.json()


@pytest.fixture
def per_test(tmp_path, monkeypatch) -> Harness:
    return Harness(tmp_path, monkeypatch, sandbox_provider_ref="task_sandbox", per_test_reward=True)


@pytest.mark.parametrize(
    "statuses, reward",
    [
        ({"t::a": "passed", "t::b": "passed", "t::other": "failed"}, 1.0),
        ({"t::a": "passed", "t::b": "failed"}, 0.0),
        ({"t::a": "failed", "t::b": "passed"}, 0.0),
        ({"t::b": "passed"}, 0.0),
    ],
    ids=["targets-pass-other-fails", "no-break-test-broke", "target-fails", "target-missing"],
)
def test_the_rows_tests_decide_the_reward_not_the_official_one(per_test, monkeypatch, statuses, reward) -> None:
    _grading(per_test, monkeypatch, reward=0.0, report=_ctrf(**statuses))
    result = _verify(per_test)
    assert (result["reward"], result["evaluation_completed"], result["mask_sample"]) == (reward, True, False)
    assert (result["tests"], result["task_reward"]) == (statuses, 0.0)


def test_a_row_naming_no_tests_never_passes(per_test, monkeypatch) -> None:
    _grading(per_test, monkeypatch, reward=1.0, report=_ctrf(**{"t::a": "passed"}))
    assert _verify(per_test, target_tests=[], no_break_tests=None)["reward"] == 0.0


@pytest.mark.parametrize("official, reward", [(1.0, 1.0), (0.5, 0.0)])
def test_a_task_level_row_passes_on_a_full_official_reward(per_test, monkeypatch, official, reward) -> None:
    _grading(per_test, monkeypatch, reward=official)
    result = _verify(per_test, target_tests=[], no_break_tests=[], task_level_reward=True)
    assert (result["reward"], result["task_reward"], result["mask_sample"]) == (reward, official, False)


def test_a_reward_without_a_report_is_masked_by_default(per_test, monkeypatch) -> None:
    _grading(per_test, monkeypatch, reward=1.0, report="not json")
    result = _verify(per_test)
    assert (result["reward"], result["mask_sample"], result["failure_kind"]) == (0.0, True, "verifier_error")
    assert result["evaluation_completed"] is False


def test_missing_report_is_failure_scores_it_zero(tmp_path, monkeypatch) -> None:
    harness = Harness(
        tmp_path,
        monkeypatch,
        sandbox_provider_ref="task_sandbox",
        per_test_reward=True,
        missing_report_is_failure=True,
    )
    _grading(harness, monkeypatch, reward=1.0)
    result = _verify(harness)
    assert (result["reward"], result["mask_sample"], result["failure_kind"]) == (0.0, False, NO_TEST_REPORT)
    assert (result["evaluation_completed"], result["task_reward"]) == (True, 1.0)


def test_a_zero_decided_without_the_verifier_stands(per_test, monkeypatch) -> None:
    # A sandbox resource limit is scored 0 before any test runs; a stale passing report changes nothing.
    _grading(per_test, monkeypatch, reward=0.0, report=_ctrf(**{"t::a": "passed", "t::b": "passed"}), source="x")
    result = _verify(per_test)
    assert (result["reward"], result["tests"], result["task_reward"]) == (0.0, None, None)


def test_an_ungraded_attempt_stays_masked(per_test, monkeypatch) -> None:
    _grading(per_test, monkeypatch, reward=None, report=_ctrf(**{"t::a": "passed", "t::b": "passed"}))
    result = _verify(per_test)
    assert (result["reward"], result["mask_sample"], result["tests"]) == (0.0, True, None)


def test_without_per_test_reward_the_official_reward_stands(tmp_path, monkeypatch) -> None:
    harness = Harness(tmp_path, monkeypatch, sandbox_provider_ref="task_sandbox")
    _grading(harness, monkeypatch, reward=0.0, report=_ctrf(**{"t::a": "passed", "t::b": "passed"}))
    result = _verify(harness)
    assert result["reward"] == 0.0
    assert "tests" not in result and "task_reward" not in result


def test_a_test_reported_twice_keeps_its_failure(tmp_path) -> None:
    report = {"results": {"tests": [{"name": "t", "status": "passed"}, {"name": "t", "status": "failed"}]}}
    (tmp_path / "ctrf.json").write_text(json.dumps(report))
    assert ctrf_test_statuses(tmp_path / "ctrf.json") == {"t": "failed"}
    assert ctrf_test_statuses(tmp_path / "missing.json") is None


async def test_invalid_row_settings_are_refused_at_seed(per_test) -> None:
    per_test.row["sandbox_resources"] = {"cpu": 0, "memory_mib": 1, "disk_gib": 1}
    with pytest.raises(HTTPException) as error:
        await per_test.server.seed_session(SimpleNamespace(session={}), per_test.seed())
    assert error.value.status_code == 422
    assert per_test.prepared == 0


async def test_the_rows_settings_reach_the_session(per_test) -> None:
    per_test.row |= {"target_tests": ["t::a"], "network_policy": {"defaultAction": "deny", "egress": []}}
    await per_test.server.seed_session(SimpleNamespace(session={}), per_test.seed())
    (session,) = per_test.server._sessions.values()
    assert (session.row.target_tests, session.row.network_policy) == (
        ["t::a"],
        {"defaultAction": "deny", "egress": []},
    )


async def test_the_row_replaces_images_and_limits(tmp_path, monkeypatch) -> None:
    env, *_ = make_environment(tmp_path, monkeypatch)
    row = TaskRowSettings(
        docker_image="row/agent@sha256:a",
        verifier_docker_image="row/verifier@sha256:b",
        sandbox_resources={"cpu": 1, "memory_mib": 2048, "disk_gib": 4},
        verifier_sandbox_resources={"cpu": 1, "memory_mib": 4096, "disk_gib": 12},
    )
    task = await _RowSettingsLoader(SimpleNamespace(load=AsyncMock(return_value=env.task)), row).load("n", "r")
    agent, verifier = (Environment(task, env.config, "s", tmp_path, verifier=v).build_spec() for v in (False, True))
    assert (agent.image, agent.resources.cpu, agent.resources.memory_mib, agent.resources.disk_gib) == (
        "row/agent@sha256:a",
        1,
        2048,
        4,
    )
    assert (verifier.image, verifier.resources.cpu, verifier.resources.disk_gib) == ("row/verifier@sha256:b", 1, 12)


async def test_verifier_settings_need_a_verifier_environment(tmp_path, monkeypatch) -> None:
    env, *_ = make_environment(tmp_path, monkeypatch)
    env.task.config.verifier.environment = None
    row = TaskRowSettings(verifier_docker_image="row/verifier")
    with pytest.raises(ValueError, match="no separate verifier environment"):
        await _RowSettingsLoader(SimpleNamespace(load=AsyncMock(return_value=env.task)), row).load("n", "r")


def test_the_rows_egress_policy_applies_unless_the_role_is_offline(per_test, tmp_path, monkeypatch) -> None:
    policy = {"defaultAction": "deny", "egress": [{"action": "allow", "target": "pypi.org"}]}
    config = per_test.server._session_config(TaskRowSettings(network_policy=policy))
    assert per_test.server._session_config(TaskRowSettings()) is per_test.server.config
    assert "network_policy" not in per_test.server.config.environment.sandbox_provider_options
    env, *_ = make_environment(tmp_path, monkeypatch, config={"sandbox_provider_options": {}})
    assert env.build_spec().provider_options["network_policy"] == PUBLIC_NETWORK
    env.config = config.environment
    assert env.build_spec().provider_options["network_policy"] == policy
    env.settings = env.settings.model_copy(update={"network_mode": "no-network"})
    assert env.build_spec().provider_options["network_policy"] == {"defaultAction": "deny", "egress": []}


def test_explicit_scheduling_requests_never_exceed_the_sandboxs_limits(tmp_path, monkeypatch) -> None:
    requests = {"cpu": 1, "memory_mib": 8192, "disk_gib": 6}
    env, *_ = make_environment(
        tmp_path,
        monkeypatch,
        config={"sandbox_provider_options": {"resource_requests": requests}},
        task_config={"environment": {"storage_mb": 4096}},
    )
    assert env.build_spec().provider_options["resource_requests"] == {"cpu": 1, "memory_mib": 4096, "disk_gib": 4}
    assert env.config.sandbox_provider_options["resource_requests"] == requests
