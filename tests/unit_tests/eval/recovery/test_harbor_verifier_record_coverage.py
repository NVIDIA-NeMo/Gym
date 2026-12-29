# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor environment server runs the task's own verifier, so it owns the verification of its rows.

It binds no resources server, and its rows are observed through the grading record it saves with a graded episode,
which names the environment server. A record naming anyone else leaves the trial unobserved, as before. The test
script grades the sandbox the agent left, not its final answer, so that record also grades an empty answer cut at the
agent's time limit, which a resources server's record of an early zero does not.

The Harbor server's own tests run a real episode through rollout collection with ``_collect_episode`` and check the
saved row with ``_check_cut_answer_recorded``; they live there so this suite does not import the Harbor server.
"""

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf

from nemo_gym.core.failure_kinds import EMPTY_ANSWER
from nemo_gym.eval.recovery.evidence import select_managed_evidence
from nemo_gym.eval.recovery.grading import _empty_answer, _incomplete_answer
from nemo_gym.eval.recovery.trials import _answer_fault, _recorded_by_verifier, _verification_owner
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, RolloutCollectionHelper
from nemo_gym.rollouts.rollout_health import run_health_checks
from tests.helpers.recovery_evidence import collect_with_score
from tests.helpers.recovery_health import fixture
from tests.unit_tests.eval.recovery.test_verifier_recorded_trial_coverage import _gate, _in_process
from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, install_fake_server_client


HARBOR = "harbor_terminal_bench_environment"


def _harbor_run(case="repeats", *, verifier=HARBOR, agent_ref=False):
    """The fixture as a Harbor run saves it: the environment server binds the agent and no resources server, and
    each row carries the grading record the environment server saved (``verifier`` names its owner)."""
    collected = fixture(case)
    servers = collected.quality["provenance"]["servers"]
    del servers["simple_env"], servers["mcqa"]
    servers["simple"]["resources_server"] = None
    servers[HARBOR] = {"kind": "environment_servers", "implementation": "harbor", "agent_server": "simple"}
    for row in collected.results:
        row.update(_ng_environment_server=HARBOR, _ng_result_type="harbor")
        if not agent_ref:
            row.pop("agent_ref", None)
        [invocation] = row["ng_trial_observations"]["verifier_invocations"]
        invocation["grading_operations"] = None
        invocation["grading_record"] = {
            "verifier": verifier,
            "score": row["reward"],
            "verdict": "scored",
            "result_binding_sha256": row["_ng_collected_grading_binding"],
        }
    return collected


@pytest.mark.parametrize("agent_ref", [False, True])
@pytest.mark.parametrize("case", ["repeats", "wrong"])
def test_the_harbor_environments_own_record_observes_its_trials(case, agent_ref):
    collected = _harbor_run(case, agent_ref=agent_ref)
    passed, reason, counts, covered = _gate(collected)
    assert covered is True and passed is True, reason
    assert counts["unobserved"] == 0 and counts["verifier_recorded"] == len(collected.results)


@pytest.mark.parametrize("verifier", ["simple", "mcqa"])
def test_a_record_that_does_not_name_the_harbor_environment_stays_unobserved(verifier):
    passed, reason, counts, covered = _gate(_harbor_run(verifier=verifier))
    assert covered is False and passed is None, reason
    assert counts["verifier_recorded"] == 0 and counts["unobserved"] == 2


def test_another_environment_that_binds_no_resources_server_stays_unowned():
    collected = _harbor_run()
    servers = collected.quality["provenance"]["servers"]
    servers[HARBOR]["implementation"] = "legacy_agent"
    row = collected.results[0] | {"_ng_result_type": "legacy_agent"}
    assert _verification_owner(row, servers) is None


def test_a_harbor_row_saved_by_another_environment_type_is_unowned():
    collected = _harbor_run()
    row = collected.results[0] | {"_ng_result_type": "single_agent_turn"}
    assert _verification_owner(row, collected.quality["provenance"]["servers"]) is None


def _cut_at_time_limit(collected):
    """Each row as an agent cut at its own time limit leaves it: the answer is incomplete and holds no assistant
    message, the agent invocation ended on its wall-time limit, and the verifier still ran and graded the sandbox."""
    for row in collected.results:
        row["response"] |= {"status": "incomplete", "output": row["response"]["output"][:2]}
        [invocation] = row["ng_trial_observations"]["invocations"]
        invocation |= {"status": "incomplete", "error_type": "timeout", "stop_reason": "wall_time"}
    return collected


def test_an_empty_answer_cut_at_the_agents_time_limit_is_graded_by_the_harbor_environments_record():
    collected = _cut_at_time_limit(_harbor_run("wrong"))
    [row] = collected.results
    assert _incomplete_answer(row) and _empty_answer(row) and row["reward"] == 0
    assert _answer_fault(row, collected) is None
    passed, reason, counts, covered = _gate(collected)
    assert covered is True and passed is True, reason
    assert counts["unobserved"] == 0 and counts["verifier_recorded"] == 1


@pytest.mark.parametrize(
    "ending",
    [
        # An operator's rollout stop: the agent server marks the response and the invocation ends as stopped.
        ({"metadata": {"ng_rollout_stop": '{"reason":"budget"}'}}, {"error_type": "cancelled", "stop_reason": "stop"}),
        # A cancellation of the agent's turn.
        ({}, {"error_type": "cancelled", "stop_reason": "cancelled"}),
    ],
)
def test_an_empty_answer_ended_by_a_stop_or_cancellation_is_graded_by_the_harbor_environments_record(ending):
    # The test script grades the sandbox whatever ended the agent's turn, so the record is the grade here too.
    response_update, invocation_update = ending
    collected = _cut_at_time_limit(_harbor_run("wrong"))
    [row] = collected.results
    row["response"] |= response_update
    row["ng_trial_observations"]["invocations"][0] |= invocation_update
    assert _incomplete_answer(row) and _empty_answer(row) and row["reward"] == 0
    assert _answer_fault(row, collected) is None
    passed, reason, counts, covered = _gate(collected)
    assert covered is True and passed is True, reason


@pytest.mark.parametrize("verifier", ["simple", "mcqa"])
def test_an_empty_answer_with_a_record_not_naming_the_harbor_environment_stays_an_empty_answer(verifier):
    collected = _cut_at_time_limit(_harbor_run("wrong", verifier=verifier))
    assert _answer_fault(collected.results[0], collected) == EMPTY_ANSWER


def test_a_resources_servers_record_still_does_not_grade_an_empty_answer():
    # A resources server's verifier reads the answer: its record of an early zero does not show it was judged.
    collected = _cut_at_time_limit(_in_process("wrong"))
    assert _answer_fault(collected.results[0], collected) == EMPTY_ANSWER
    passed, reason, _, covered = _gate(collected)
    assert covered is False and passed is None, reason


async def _collect_episode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    run: Callable[[dict], Awaitable[dict]],
    task_row: str,
    environment_server: str,
) -> Path:
    """One episode as a run saves and projects it: collection sends the episode request it builds from ``task_row`` to
    ``run`` (the environment server named ``environment_server``, JSON in and out), persists the result, and the health
    check runs on the saved rows. Returns the rollouts file."""
    config = {
        "observability_enabled": True,
        "model_call_capture_dir": str(tmp_path / "captures"),
        "agent": {"responses_api_agents": {"test": {}}},
        # The instance the server's grading record names.
        environment_server: {
            "environment_servers": {"harbor": {"agent_server": {"type": "responses_api_agents", "name": "agent"}}}
        },
    }
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    source, output = tmp_path / "input.jsonl", artifacts / "rollouts.jsonl"
    source.write_text(task_row + "\n")

    async def post(**kwargs):
        return FakeResponse(200, await run(kwargs["json"]))

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create(config)
    monkeypatch.setattr(
        "nemo_gym.rollouts.rollout_collection.get_global_config_dict", lambda: client.global_config_dict
    )
    await RolloutCollectionHelper().run_from_config(
        RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            environment_server_routes={"ds": environment_server},
            route_failures_to_sidecar=True,
            disable_aggregation=True,
            disable_health_check=True,
        )
    )
    OmegaConf.save(OmegaConf.create(config), artifacts / "rollouts_resolved_config.yaml")
    run_health_checks(output, workers=1)
    return output


def _check_cut_answer_recorded(tmp_path: Path, output: Path, *, reward: float) -> None:
    """The saved row of an episode its agent's own deadline cut keeps the empty answer and the verifier's grade, and
    the collector observes it through the environment server's grading record only while the saved answer is the one
    that record graded."""
    [saved] = [json.loads(line) for line in output.read_text().splitlines()]
    assert saved["reward"] == reward and saved["response"]["status"] == "incomplete"
    assert saved["response"]["metadata"]["stop_reason"] == "wall_time"
    [invocation] = saved["ng_trajectory"]["verifier_invocations"]
    collected = select_managed_evidence(collect_with_score(tmp_path, "[]"), tmp_path)
    [row] = collected.results
    assert _incomplete_answer(row) and _empty_answer(row)
    assert invocation["grading_record"]["result_binding_sha256"] == row["_ng_collected_grading_binding"]
    assert _recorded_by_verifier(row, collected)
    assert _answer_fault(row, collected) is None

    # The record binds the answer it graded: a saved answer changed after grading no longer matches it.
    saved["response"]["status"] = "completed"
    output.write_text(json.dumps(saved) + "\n")
    collected = select_managed_evidence(collect_with_score(tmp_path, "[]"), tmp_path)
    [row] = collected.results
    assert invocation["grading_record"]["result_binding_sha256"] != row["_ng_collected_grading_binding"]
    assert not _recorded_by_verifier(row, collected)
