# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A sandbox the provider kills at its memory limit during the agent's turn scores 0; other OOM kills do not."""

import json

import pytest

from environment_servers.harbor.tests.conftest import FakeSandbox, agent_response, make_server, run_episode
from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, AgentOutcomePolicyConfig, OutcomeAction
from nemo_gym.core import FailureBoundary, FailureEvent, FailureReport, is_policy_counted_zero
from nemo_gym.sandbox import sandbox_failure
from nemo_gym.trajectory import NG_AGENT_SANDBOX_OBSERVATION_KEY, SandboxObservation


def oom_turn(case: str = "confirmed") -> dict:
    """The failed reply a harness with ``report_agent_sandbox_oom`` sends for a sandbox killed at its memory limit,
    or one that does not confirm that kill as the agent's (``case``)."""
    event = FailureEvent(
        boundary=FailureBoundary.HARNESS if case == "not-sandbox" else FailureBoundary.SANDBOX,
        failure_kind="provider_oom_killed",
        stage="agent",
    )
    observation = SandboxObservation(
        role="verifier" if case == "verifier-role" else "agent",
        outcome="oom",
        stage="seed" if case == "seed-stage" else "agent",
        failure_id="another-event" if case == "other-event" else event.event_id,
    )
    report = FailureReport(
        events={event.event_id: event},
        failure_id=event.event_id if case == "selected" else None,
        omitted=1 if case == "omitted" else 0,
    )
    response = agent_response().model_dump(mode="json")
    response.update(
        status="failed",
        output=[],
        metadata={
            AGENT_OUTCOME_METADATA_KEY: json.dumps({"failure_kind": "provider_oom_killed"}),
            **({} if case == "no-observation" else {NG_AGENT_SANDBOX_OBSERVATION_KEY: observation.model_dump_json()}),
        },
        failure_report=report.model_dump(mode="json"),
    )
    return response


def ran_test_sh(sandbox: FakeSandbox) -> bool:
    return any("test.sh" in call["command"] for call in sandbox.execs)


async def test_a_confirmed_agent_oom_scores_zero_without_the_verifier(tmp_path, monkeypatch):
    server, task, sandbox, _ = make_server(tmp_path, monkeypatch)
    server.server_client.turn_response = oom_turn()
    server.server_client.observations = {"source": "harness", "records": [], "gaps": []}

    response = await run_episode(server, task)

    assert response.failure is None, response.failure
    row = response.result.model_dump(mode="json")
    assert (row["reward"], row["mask_sample"], row["failure_kind"]) == (0.0, False, "provider_oom_killed")
    assert (row["failure_outcome_action"], row["failure_outcome_attribution"]) == ("count_as_zero", "model")
    # A saved row that rollout collection, `gym eval inspect` and the health gate read as the model's counted zero.
    assert is_policy_counted_zero(row)
    assert row["verifier_rewards"] is None and row["verifier_return_code"] is None
    # The dead sandbox is never handed to test.sh; the session is closed for its evidence and the sandbox stopped.
    assert not ran_test_sh(sandbox)
    assert server.server_client.paths()[-1] == "/v1/agent_sessions/close"
    assert response.result.ng_agent_observations is not None
    assert sandbox.stopped and not server._sandboxes
    # The reply keeps the provider's failure as the evidence of the kill.
    [event] = response.result.response.model_extra["failure_report"]["events"].values()
    assert event["failure_kind"] == "provider_oom_killed"


@pytest.mark.parametrize(
    "case", ["verifier-role", "seed-stage", "selected", "omitted", "not-sandbox", "other-event", "no-observation"]
)
async def test_an_oom_report_that_does_not_confirm_the_agents_kill_keeps_the_policy_action(
    tmp_path, monkeypatch, case
):
    """Without the confirmation the default policy still verifies a `provider_oom_killed` reply, as before."""
    server, task, sandbox, _ = make_server(tmp_path, monkeypatch)
    server.server_client.turn_response = oom_turn(case)

    response = await run_episode(server, task)

    assert response.failure is None, response.failure
    assert response.result.failure_outcome_action is None
    assert ran_test_sh(sandbox)


@pytest.mark.parametrize("case", ["confirmed", "omitted"])
async def test_a_policy_that_retries_an_oom_kill_still_wins(tmp_path, monkeypatch, case):
    server, task, sandbox, _ = make_server(tmp_path, monkeypatch)
    server.config.agent_outcome_policy = AgentOutcomePolicyConfig(
        by_failure_kind={"provider_oom_killed": OutcomeAction.RETRY}
    )
    server.server_client.turn_response = oom_turn(case)

    response = await run_episode(server, task)

    assert response.result is None
    assert response.failure.stage == "agent" and not response.failure.terminal
    assert not ran_test_sh(sandbox)


async def test_an_oom_kill_while_the_sandbox_starts_stays_a_retryable_seed_failure(tmp_path, monkeypatch):
    server, task, _, _ = make_server(tmp_path, monkeypatch)

    async def killed(task, workdir, *, episode_key):
        raise sandbox_failure(operation="create", failure_kind="provider_oom_killed", reason="OOM-killed at start")

    monkeypatch.setattr(server, "_create_sandbox", killed)

    response = await run_episode(server, task)

    assert response.result is None
    assert response.failure.stage == "seed" and not response.failure.terminal
    assert server.server_client.calls == []


async def test_an_oom_kill_while_test_sh_runs_stays_masked(tmp_path, monkeypatch):
    class KilledVerifier(FakeSandbox):
        async def exec(self, command, *, cwd=None, env=None, timeout_s=None, user=None):
            if "test.sh" in command and "timeout" in command:
                raise sandbox_failure(operation="exec", failure_kind="provider_oom_killed", reason="OOM-killed")
            return await super().exec(command, cwd=cwd, env=env, timeout_s=timeout_s, user=user)

    server, task, _, _ = make_server(tmp_path, monkeypatch, KilledVerifier())

    response = await run_episode(server, task)

    result = response.result
    assert result.mask_sample is True and result.failure_outcome_action is None
    assert not is_policy_counted_zero(result.model_dump(mode="json"))
