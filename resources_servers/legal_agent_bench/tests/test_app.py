# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LAB policy adds to shared Harbor execution without replacing its lifecycle."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from environment_servers.harbor.app import HarborEnvironmentServer
from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse
from nemo_gym.sandbox.providers.base import SandboxExecResult
from resources_servers.legal_agent_bench.app import LegalAgentBenchEnvironmentConfig, LegalAgentBenchEnvironmentServer


def server(tmp_path, **overrides):
    mapping = tmp_path / "tasks.json"
    mapping.write_text(
        json.dumps({"legal_agent_bench": {"folder": str(tmp_path / "tasks"), "tasks": {"one": "digest"}}})
    )
    config = LegalAgentBenchEnvironmentConfig(
        name="lab",
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        agent_server={"type": "responses_api_agents", "name": "agent"},
        prepared_tasksets_file=str(mapping),
        artifacts_dir=tmp_path / "artifacts",
        judges=[{"model_name": "gpt-5.5", "api_key": "test-only-judge-key"}],
        **overrides,
    )
    return LegalAgentBenchEnvironmentServer(config=config, server_client=MagicMock(spec=ServerClient))


def test_prepared_mapping_and_secrets_are_loaded_without_rewriting_task_files(tmp_path):
    app = server(tmp_path)
    assert app.config.tasksets["legal_agent_bench"].tasks == {"one": "digest"}
    assert "test-only-judge-key" in app.config.secrets["LAB_JUDGES"]
    assert "test-only-judge-key" not in (tmp_path / "tasks.json").read_text()
    assert app.config.reward_mode == "full_task"
    assert app.config.judge_parallelism == 6
    assert app._seed.__func__ is HarborEnvironmentServer._seed


@pytest.mark.parametrize("reward", [0.0, 0.5, 1.0])
async def test_successful_rewards_are_preserved(tmp_path, reward):
    app = server(tmp_path)
    result = app._score(
        SimpleNamespace(task_id="one"),
        SimpleNamespace(network_mode="public"),
        SandboxExecResult(return_code=0, stdout="", stderr=""),
        tmp_path,
        asyncio.get_running_loop().time(),
        timed_out=False,
        rewards={"reward": reward, "judge_error_count": 0},
        problem=None,
        separate=True,
    )
    assert result["reward"] == reward
    assert not result.get("mask_sample", False)


@pytest.mark.parametrize("failure_field", ["verifier_error", "judge_error_count"])
async def test_grading_errors_are_masked_in_the_verifier_result(tmp_path, failure_field):
    app = server(tmp_path)
    result = app._score(
        SimpleNamespace(task_id="one"),
        SimpleNamespace(network_mode="public"),
        SandboxExecResult(return_code=1, stdout="", stderr=""),
        tmp_path,
        asyncio.get_running_loop().time(),
        timed_out=False,
        rewards={"reward": 0, failure_field: 1},
        problem=None,
        separate=True,
    )
    assert result["mask_sample"] is True
    assert result["failure_kind"] == "lab_judge_failed"


async def test_masked_verification_uses_operational_failure_boundary(tmp_path, monkeypatch):
    app = server(tmp_path)
    monkeypatch.setattr(
        HarborEnvironmentServer,
        "_verified_outcome",
        AsyncMock(
            return_value={
                "reward": 0,
                "mask_sample": True,
                "failure_reason": "judge unavailable",
                "verifier_logs_dir": "/reports/task",
            }
        ),
    )
    with pytest.raises(HTTPException, match="judge unavailable") as error:
        await app._verified_outcome(None, None, None)
    assert error.value.status_code == 503
    assert "/reports/task" in error.value.detail


@pytest.mark.parametrize(
    ("rewards", "timed_out", "masked", "reward"),
    [
        (None, False, True, 0),
        ({}, False, True, 0),
        ({"judge_error_count": 0}, False, True, 0),
        (None, True, False, 0),
        ({"reward": 0.5}, True, False, 0.5),
    ],
)
async def test_missing_grades_fail_but_measured_timeouts_remain_scoreable(
    tmp_path, rewards, timed_out, masked, reward
):
    app = server(tmp_path)
    outcome = app._score(
        SimpleNamespace(task_id="one"),
        SimpleNamespace(network_mode="public", timeout_sec=30),
        SandboxExecResult(return_code=124 if timed_out else 1, stdout="", stderr=""),
        tmp_path,
        asyncio.get_running_loop().time(),
        timed_out=timed_out,
        rewards=rewards,
        problem="No reward written",
        separate=True,
    )
    assert bool(outcome.get("mask_sample")) is masked
    assert outcome["reward"] == reward
    if masked:
        assert outcome["failure_kind"] == "lab_judge_failed"


async def test_staging_copies_only_public_inputs_using_shared_transfer(tmp_path):
    import io
    import tarfile

    from environment_servers.harbor.tests.conftest import FakeSandbox

    app = server(tmp_path)
    root = tmp_path / "task"
    for name, text in (
        ("environment/vdr/source.txt", "public document"),
        ("environment/skills/docx/SKILL.md", "public skill"),
        ("tests/task.json", "private criteria"),
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    sandbox = FakeSandbox()
    task = SimpleNamespace(path=root, config=SimpleNamespace(environment=SimpleNamespace(skills_dir=None)))
    await app._upload_task_skills(sandbox, task, "/workspace")
    contents = {}
    for payload in sandbox.uploaded_archives:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in archive:
                if member.isfile():
                    contents[member.name] = archive.extractfile(member).read().decode()
    assert sorted(contents.values()) == ["public document", "public skill"]
    assert all("private criteria" not in item for item in contents.values())
    commands = "\n".join(call["command"] for call in sandbox.execs)
    assert "/workspace/vdr" in commands and "/workspace/skills" in commands
    assert not sandbox.stopped
    await app.shutdown()


async def test_verifier_provenance_comes_from_server_settings(tmp_path, monkeypatch):
    from resources_servers.legal_agent_bench import app as module

    app = server(tmp_path)
    app._gym_commit = "tested-source-commit"
    monkeypatch.setattr(
        module,
        "get_global_config_dict",
        lambda: {"agent": {"responses_api_agents": {"legal_agent_bench_native": {"max_turns": 60}}}},
    )
    response = NeMoGymResponse(
        id="response",
        created_at=0,
        model="policy",
        object="response",
        output=[],
        status="completed",
        tools=[],
        tool_choice="auto",
        parallel_tool_calls=False,
        metadata={"lab_harness_provenance": '{"gym_commit":"forged"}', "lab_finish_reason": "no_tool_calls"},
    )
    parent = AsyncMock(return_value={"reward": 1.0})
    monkeypatch.setattr(HarborEnvironmentServer, "_run_verifier", parent)
    await app._run_verifier(None, b"trajectory", response=response)
    sent = parent.call_args.kwargs["response"]
    assert json.loads(sent.metadata["lab_harness_provenance"]) == {
        "agent_id": "legal_agent_bench_native",
        "harness_pin": {"max_turns": 60},
        "gym_commit": "tested-source-commit",
    }
    assert sent.metadata["lab_finish_reason"] == "no_tool_calls"
    assert "forged" in response.metadata["lab_harness_provenance"]


@pytest.mark.parametrize("separate", [True, False])
async def test_verifier_unavailable_retains_the_shared_trust_boundary(tmp_path, separate):
    from environment_servers.harbor.verifier import EXIT_RECORD_NAME, VERIFIER_UNAVAILABLE_KIND

    app = server(tmp_path)
    (tmp_path / EXIT_RECORD_NAME).write_text("75 100 101")
    outcome = app._score(
        SimpleNamespace(task_id="one"),
        SimpleNamespace(network_mode="public", timeout_sec=30),
        SandboxExecResult(return_code=75, stdout="", stderr=""),
        tmp_path,
        asyncio.get_running_loop().time(),
        timed_out=False,
        rewards=None,
        problem="No reward written",
        separate=separate,
    )
    assert outcome["mask_sample"] is True
    assert outcome["failure_kind"] == (VERIFIER_UNAVAILABLE_KIND if separate else "lab_judge_failed")
    assert outcome["verifier_return_code"] == 75


def judge_failed(logs_dir):
    return {
        "reward": 0.0,
        "mask_sample": True,
        "failure_kind": "lab_judge_failed",
        "failure_reason": "LAB grading did not complete; inspect verifier reports",
        "verifier_logs_dir": str(logs_dir),
    }


def separate_verification(tmp_path, monkeypatch, outcomes, **overrides):
    """A LAB server whose Harbor verifier pass returns ``outcomes`` in order, and one collected archive."""
    app = server(tmp_path, **overrides)
    archive = tmp_path / "00.tar.gz"
    archive.write_bytes(b"collected output")
    restored_contents = []
    logs_dirs = []

    async def verify(self, session, task, settings, trajectory, logs_dir, restored, *, started, **kwargs):
        logs_dirs.append(logs_dir)
        for copy, *_ in restored:
            restored_contents.append(copy.read_bytes())
            copy.unlink()
        return outcomes.pop(0)

    monkeypatch.setattr(HarborEnvironmentServer, "_verify_separately", verify)
    args = (
        SimpleNamespace(deadline=None),
        SimpleNamespace(task_id="one"),
        SimpleNamespace(timeout_sec=30),
        b"trajectory",
        tmp_path / "first",
        [(archive, "dir", "/workspace/output")],
    )
    return app, args, logs_dirs, archive, restored_contents


async def test_transient_grading_failure_is_graded_again_from_the_collected_artifacts(tmp_path, monkeypatch):
    graded = {"reward": 1.0, "mask_sample": False}
    app, args, logs_dirs, archive, restored = separate_verification(
        tmp_path, monkeypatch, [judge_failed(tmp_path / "first"), graded]
    )
    outcome = await app._verify_separately(*args, started=0.0)
    assert outcome == graded
    assert restored == [b"collected output", b"collected output"]
    assert logs_dirs[0] == tmp_path / "first"
    assert logs_dirs[1].is_dir() and logs_dirs[1].parent == app._artifacts_dir
    assert not archive.exists()


@pytest.mark.parametrize("retries", [0, 2])
async def test_persistent_grading_failure_fails_the_episode_after_every_attempt(tmp_path, monkeypatch, retries):
    app, args, logs_dirs, archive, _ = separate_verification(
        tmp_path,
        monkeypatch,
        [judge_failed(tmp_path / f"attempt-{n}") for n in range(retries + 1)],
        grading_retries=retries,
    )

    async def harbor_outcome(self, session, request, agent_response, turn=None):
        return await self._verify_separately(*args, started=0.0)

    monkeypatch.setattr(HarborEnvironmentServer, "_verified_outcome", harbor_outcome)
    with pytest.raises(HTTPException, match="LAB grading did not complete") as error:
        await app._verified_outcome(None, None, None)
    assert error.value.status_code == 503
    assert f"attempt-{retries}" in error.value.detail
    assert len(logs_dirs) == retries + 1
    assert not archive.exists()


@pytest.mark.parametrize("kind", ["harbor:entrypoint_failed", "provider_unavailable", "verifier_error"])
async def test_other_verification_failures_are_not_graded_again(tmp_path, monkeypatch, kind):
    masked = {"reward": 0.0, "mask_sample": True, "failure_kind": kind, "failure_reason": "lost"}
    app, args, logs_dirs, archive, _ = separate_verification(tmp_path, monkeypatch, [masked], grading_retries=2)
    assert await app._verify_separately(*args, started=0.0) == masked
    assert len(logs_dirs) == 1
    assert not archive.exists()


async def test_grading_is_not_retried_past_the_task_deadline(tmp_path, monkeypatch):
    app, args, logs_dirs, _, _ = separate_verification(tmp_path, monkeypatch, [judge_failed(tmp_path / "first")])
    session = SimpleNamespace(deadline=asyncio.get_running_loop().time() + 10)
    outcome = await app._verify_separately(session, *args[1:], started=0.0)
    assert outcome["failure_kind"] == "lab_judge_failed"
    assert len(logs_dirs) == 1


def test_grading_retries_default_to_one(tmp_path):
    assert server(tmp_path).config.grading_retries == 1
