# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A single-turn episode whose ``test.sh`` wrote a valid reward returns the verifier's grading record.

The Harbor environment server runs the task's own verifier, so it records the grade the way the shared verify path
records a resources server's: one completed verifier invocation whose grading record names this server, carries the
score and binds the graded response and score as the saved row holds them.
"""

import json

import pytest

from environment_servers.harbor.tests.conftest import (
    SEPARATE_IN_TASK_IMAGE_TOML,
    TASK_TOML,
    AgentSandbox,
    FakeSandbox,
    make_server,
    run_episode,
)
from nemo_gym.sandbox import SandboxExecResult
from nemo_gym.trajectory import grading_result_binding


async def _graded(tmp_path, monkeypatch, sandbox, **kwargs):
    server, task, _, _ = make_server(tmp_path, monkeypatch, sandbox, **kwargs)
    response = await run_episode(server, task)
    assert response.failure is None
    return server, response


@pytest.mark.parametrize(
    ("files", "exit_code", "reward"),
    [
        ({"reward.txt": "1\n"}, 0, 1.0),
        ({"reward.txt": "0\n"}, 1, 0.0),
        ({"reward.json": json.dumps({"a": 0.75, "b": 0.25})}, 0, 1.0),
    ],
)
async def test_a_graded_episode_records_the_grade_bound_to_the_saved_row(
    tmp_path, monkeypatch, files, exit_code, reward
):
    sandbox = FakeSandbox(
        verifier_files=files, test_result=SandboxExecResult(stdout="", stderr="", return_code=exit_code)
    )
    server, response = await _graded(tmp_path, monkeypatch, sandbox)
    result = response.result
    assert result.reward == reward and result.failure_kind is None and result.verifier_return_code == exit_code
    (invocation,) = result.ng_verifier_invocations
    assert invocation.status == "completed" and invocation.failure_kind is None and invocation.model_calls == []
    record = invocation.grading_record
    assert record.verifier == server.config.name and record.score == reward and record.verdict == "scored"
    # The binding is the one rollout collection computes from the row it saves (``_ng_collected_grading_binding``):
    # the result's JSON form on the wire, reward components included.
    saved = response.model_dump(mode="json")["result"]
    assert record.result_binding_sha256 == grading_result_binding(saved)
    assert saved["ng_verifier_invocations"][0]["grading_record"]["result_binding_sha256"] == grading_result_binding(
        saved
    )


@pytest.mark.parametrize(
    ("sandbox", "kind"),
    [
        # test.sh wrote no reward, or one that is not a number: a measured 0 with a failure kind, no grade.
        (
            FakeSandbox(
                verifier_files={"test-stdout.txt": "pytest exploded"},
                test_result=SandboxExecResult(stdout="", stderr="", return_code=1),
            ),
            "harbor:missing_reward",
        ),
        (FakeSandbox(verifier_files={"reward.txt": "maybe"}), "harbor:invalid_reward"),
        # The verifier wrapper did not run to its end: the sample is masked.
        (
            FakeSandbox(
                verifier_files={},
                test_result=SandboxExecResult(stdout="", stderr="", return_code=127),
                wrapper_ran=False,
            ),
            None,
        ),
    ],
)
async def test_an_episode_test_sh_did_not_grade_records_no_grade(tmp_path, monkeypatch, sandbox, kind):
    _, response = await _graded(tmp_path, monkeypatch, sandbox)
    result = response.result
    assert result.reward == 0.0
    assert result.mask_sample if kind is None else result.failure_kind == kind
    assert result.ng_verifier_invocations == []
    assert "ng_verifier_invocations" not in response.model_dump(mode="json")["result"]


@pytest.mark.parametrize("table", ["verifier.env", "environment.env"])
async def test_a_verifier_handed_a_host_or_secret_value_records_no_grade(tmp_path, monkeypatch, table):
    # A judge's API key reaches test.sh through a template, in its own table or one its sandbox inherits: the
    # server cannot see whether it asked a model.
    toml = TASK_TOML + f'\n[{table}]\nJUDGE_API_KEY = "${{JUDGE_API_KEY:-unset}}"\n'
    _, response = await _graded(tmp_path, monkeypatch, FakeSandbox(), toml=toml)
    assert response.result.reward == 1.0 and response.result.ng_verifier_invocations == []
    # A literal value is the task's own and hands the verifier nothing from outside.
    toml = TASK_TOML + '\n[verifier.env]\nCHECK = "strict"\n'
    _, response = await _graded(tmp_path / "literal", monkeypatch, FakeSandbox(), toml=toml)
    (invocation,) = response.result.ng_verifier_invocations
    assert invocation.grading_record.score == 1.0


@pytest.mark.parametrize(("value", "recorded"), [("${JUDGE_API_KEY:-unset}", False), ("strict", True)])
async def test_a_separate_verifier_records_no_grade_for_a_template_in_its_environment(
    tmp_path, monkeypatch, value, recorded
):
    toml = SEPARATE_IN_TASK_IMAGE_TOML + '\n[verifier.environment]\ndocker_image = "org/verifier:1"\n'
    toml += f'\n[verifier.environment.env]\nJUDGE_API_KEY = "{value}"\n'
    server, task, _, _ = make_server(tmp_path, monkeypatch, AgentSandbox(), toml=toml)

    async def create_verifier(task, *, episode_key=None):
        server._sandboxes[f"{episode_key}/verifier"] = verifier = FakeSandbox()
        return verifier

    monkeypatch.setattr(server, "_create_verifier_sandbox", create_verifier)
    result = (await run_episode(server, task)).result
    assert result.verifier_mode == "separate" and result.reward == 1.0
    assert len(result.ng_verifier_invocations) == int(recorded)
