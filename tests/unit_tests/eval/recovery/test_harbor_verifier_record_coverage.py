# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor environment server runs the task's own verifier, so it owns the verification of its rows.

It binds no resources server, and its rows are observed through the grading record it saves with a graded episode,
which names the environment server. A record naming anyone else leaves the trial unobserved, as before. The test
script grades the sandbox the agent left, not its final answer, so that record also grades an empty answer cut at the
agent's time limit, which a resources server's record of an early zero does not.
"""

import json
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf

from environment_servers.harbor.app import HarborEpisodeRequest
from environment_servers.harbor.tests.conftest import FakeSandbox, agent_response, episode, make_server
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


async def _collect_harbor_episode(tmp_path, monkeypatch, *, reward: float):
    """A Harbor episode whose agent its own deadline cut, run by the environment server and saved and projected as a run
    saves and projects it: collection persists the result, the health check runs and the collector reads the row."""
    sandbox = FakeSandbox(verifier_files={"reward.txt": f"{reward:g}\n"})
    server, task, _, _ = make_server(tmp_path / "environment", monkeypatch, sandbox)
    # The agent ran out of its own time: an incomplete answer with no assistant message.
    cut = agent_response().model_dump(mode="json")
    cut |= {"status": "incomplete", "output": [], "metadata": {"stop_reason": "wall_time"}}
    server.server_client.turn_response = cut

    config = {
        "observability_enabled": True,
        "model_call_capture_dir": str(tmp_path / "captures"),
        "agent": {"responses_api_agents": {"test": {}}},
        # The instance the server's grading record names.
        server.config.name: {
            "environment_servers": {"harbor": {"agent_server": {"type": "responses_api_agents", "name": "agent"}}}
        },
    }
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    source, output = tmp_path / "input.jsonl", artifacts / "rollouts.jsonl"
    source.write_text(episode(task).task.model_dump_json() + "\n")

    async def post(**kwargs):
        # The episode request collection built from the saved task, run by the environment server.
        response = await server.run_request(HarborEpisodeRequest.model_validate(kwargs["json"]))
        return FakeResponse(200, response.model_dump(mode="json"))

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create(config)
    monkeypatch.setattr(
        "nemo_gym.rollouts.rollout_collection.get_global_config_dict", lambda: client.global_config_dict
    )
    await RolloutCollectionHelper().run_from_config(
        RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            environment_server_routes={"ds": server.config.name},
            route_failures_to_sidecar=True,
            disable_aggregation=True,
            disable_health_check=True,
        )
    )
    OmegaConf.save(OmegaConf.create(config), artifacts / "rollouts_resolved_config.yaml")
    run_health_checks(output, workers=1)
    return output


@pytest.mark.parametrize("reward", [0.0, 1.0])
async def test_a_harbor_episode_cut_at_its_deadline_is_recorded_for_the_answer_it_saved(tmp_path, monkeypatch, reward):
    output = await _collect_harbor_episode(tmp_path, monkeypatch, reward=reward)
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
