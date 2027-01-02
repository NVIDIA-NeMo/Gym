# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A judge failure keeps its submission with the run, and ``/verify`` judges that saved answer again."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from environment_servers.swe_together import app, submission
from environment_servers.swe_together.app import SWETEnvironmentServer
from environment_servers.swe_together.evaluation import JudgeMeasurementError
from environment_servers.swe_together.tests.test_environment import activation, server, state
from nemo_gym.config import AggregateMetricsRequest
from nemo_gym.core import accepted_evaluation_exclusion
from nemo_gym.trajectory import VerifierInvocation


ARCHIVE = b"frozen task state"
SHA = hashlib.sha256(ARCHIVE).hexdigest()
MANIFEST = {"roots": ["/workspace"], "archive_sha256": SHA, "bytes": len(ARCHIVE)}
POLICY = {"packages": ["left-pad"], "task_allow": [], "ttl_seconds": 100}
ANSWER = {"id": "saved-answer", "output": []}
CLOSE = {
    "agent_session_id": "judge-1",
    "cleanup_confirmed": True,
    "agent_observations": {
        "source": "claude_code",
        "records": [
            {
                "kind": "agent_invocation",
                "invocation_id": "judge-root",
                "status": "completed",
                "model_calls": [{"model_call_id": "call-1"}, {"model_call_id": "call-2"}],
            }
        ],
    },
}


def kept_runtime(target_bytes: bytes = ARCHIVE) -> SimpleNamespace:
    async def keep(session_id: str, target: Path) -> None:
        target.write_bytes(target_bytes)

    return SimpleNamespace(keep_submission=AsyncMock(side_effect=keep))


def sealing(restore_error: Exception | None = None):
    """``replicate_submission`` that seals the archive, then restores it or fails to."""

    async def replicate(*args, sealed: dict, **kwargs) -> dict:
        sealed.update(MANIFEST)
        if restore_error is not None:
            raise restore_error
        return {"archive_sha256": SHA}

    return replicate


@pytest.mark.asyncio
@pytest.mark.parametrize("judge_error", [None, JudgeMeasurementError("judge_no_verdict", "401 from the judge model")])
async def test_only_a_judge_failure_after_the_seal_keeps_the_archive_with_the_run(tmp_path, monkeypatch, judge_error):
    value, _ = state(tmp_path, [])
    value.snapshots = SimpleNamespace(capture=AsyncMock(), final_patch="x" * 100, baseline=[])
    value.task_metadata = {"judge_timeout": 100}
    value.runtime = kept_runtime()
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace()
    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", AsyncMock())
    monkeypatch.setattr(app, "replicate_submission", sealing())
    verdict = {"judge_score": 1.0}
    monkeypatch.setattr(app, "run_judge", AsyncMock(side_effect=judge_error, return_value=verdict))
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "AuxiliaryModel", lambda *args, **kwargs: SimpleNamespace(calls=[]))
    initial = app.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])

    result = await environment._verify(value, initial, [activation()])

    kept = tmp_path / "submission" / "state.tar.gz"
    if judge_error is None:
        assert result["reward"] == 1.0 and not kept.exists()
        value.runtime.keep_submission.assert_not_awaited()
    else:
        assert result["failure_kind"] == app.JUDGE_FAILED and "submission_keep_error" not in result
        assert kept.read_bytes() == ARCHIVE


@pytest.mark.asyncio
async def test_a_restore_that_fails_after_the_seal_still_keeps_the_archive(tmp_path, monkeypatch):
    value, _ = state(tmp_path, [])
    value.snapshots = SimpleNamespace(capture=AsyncMock(), final_patch="x" * 100, baseline=[])
    value.runtime = kept_runtime()
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace()
    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", AsyncMock())
    restore = JudgeMeasurementError("submission_killed", "restore killed")
    monkeypatch.setattr(app, "replicate_submission", sealing(restore_error=restore))
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "AuxiliaryModel", lambda *args, **kwargs: SimpleNamespace(calls=[]))
    initial = app.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])

    result = await environment._verify(value, initial, [activation()])

    assert result["failure_kind"] == app.JUDGE_FAILED and "submission" not in result
    assert (tmp_path / "submission" / "state.tar.gz").read_bytes() == ARCHIVE


@pytest.mark.asyncio
async def test_replication_reports_the_seal_before_a_restore_fails(tmp_path, monkeypatch):
    async def transfer(sandbox, command, *, action, artifact_dir):
        if action == "restore":
            raise JudgeMeasurementError("submission_killed", "restore killed")

    monkeypatch.setattr(submission, "run_transfer", transfer)
    monkeypatch.setattr(submission, "read_text", AsyncMock(return_value=json.dumps(MANIFEST)))
    sandbox = SimpleNamespace(upload=AsyncMock(), exec=AsyncMock(side_effect=RuntimeError("no cleanup")))
    storage = SimpleNamespace(seal_submission=AsyncMock())
    sealed = {}

    with pytest.raises(JudgeMeasurementError):
        await submission.replicate_submission(
            sandbox,
            sandbox,
            roots=MANIFEST["roots"],
            artifact_dir=tmp_path,
            storage=storage,
            session_id="session",
            sealed=sealed,
        )

    storage.seal_submission.assert_awaited_once_with("session", MANIFEST)
    assert sealed == MANIFEST


@pytest.mark.asyncio
async def test_a_judge_failure_before_the_seal_keeps_nothing(tmp_path, monkeypatch):
    value, _ = state(tmp_path, [])
    value.snapshots = SimpleNamespace(capture=AsyncMock(), final_patch="x" * 100, baseline=[])
    value.runtime = kept_runtime()
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace()
    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", AsyncMock())
    failure = JudgeMeasurementError("submission_killed", "freeze killed")
    monkeypatch.setattr(app, "replicate_submission", AsyncMock(side_effect=failure))
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "AuxiliaryModel", lambda *args, **kwargs: SimpleNamespace(calls=[]))
    initial = app.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])

    result = await environment._verify(value, initial, [activation()])

    assert result["judge_failure_cause"] == "submission_killed"
    value.runtime.keep_submission.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_kept_archive_that_differs_from_the_seal_is_not_kept(tmp_path, monkeypatch):
    value, _ = state(tmp_path, [])
    value.snapshots = SimpleNamespace(capture=AsyncMock(), final_patch="x" * 100, baseline=[])
    value.task_metadata = {"judge_timeout": 100}
    value.runtime = kept_runtime(b"truncated")
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace()
    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", AsyncMock())
    monkeypatch.setattr(app, "replicate_submission", sealing())
    monkeypatch.setattr(app, "run_judge", AsyncMock(side_effect=JudgeMeasurementError("judge_no_verdict", "none")))
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "AuxiliaryModel", lambda *args, **kwargs: SimpleNamespace(calls=[]))
    initial = app.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])

    result = await environment._verify(value, initial, [activation()])

    assert "checksum differs" in result["submission_keep_error"]
    assert not (tmp_path / "submission" / "state.tar.gz").exists()
    assert result["judge_failure_cause"] == "judge_no_verdict"


def saved_episode(tmp_path: Path, *, kept: bool = True) -> tuple[Path, dict]:
    """The artifact directory a judge failure left, and the /verify body reverification builds from its row."""
    task = {
        "task_id": "task",
        "image": "image",
        "image_digest": "sha256:" + "1" * 64,
        "workdir": "/workspace",
        "source_revision": app.SOURCE_REVISION,
    }
    episode = tmp_path / "artifacts" / "0-1-a1"
    (episode / "submission").mkdir(parents=True)
    (episode / "patches").mkdir()
    (episode / "provenance.json").write_text(json.dumps({"task": task}))
    (episode / "submission" / "manifest.json").write_text(json.dumps(MANIFEST))
    if kept:
        (episode / "submission" / "state.tar.gz").write_bytes(ARCHIVE)
    (episode / "patches" / "final.patch").write_text("diff --git a/x b/x\n")
    (episode / "dependency-policy.json").write_text(json.dumps(POLICY))
    (episode / "judge-close.json").write_text("the first judge's receipt")
    body = task | {"response": ANSWER, "artifact_directory": str(episode), "_ng_task_index": 0}
    return episode, body


def rejudge_server(tmp_path: Path, monkeypatch, *, judge, **config) -> tuple[SWETEnvironmentServer, SimpleNamespace]:
    environment = server(tmp_path, dependency_proxy_url="http://10.0.0.3:3128", **config)
    environment.server_client = SimpleNamespace(global_config_dict={})
    calls = SimpleNamespace(
        runtime=SimpleNamespace(prepare=AsyncMock(), restore_submission=AsyncMock(), release=AsyncMock()),
        access=SimpleNamespace(lease=AsyncMock(), revoke=AsyncMock()),
        stop=AsyncMock(),
        restore=AsyncMock(return_value={"archive_sha256": SHA, "members": 3}),
    )
    environment._runtime = calls.runtime

    async def new_sandbox(self, episode, *, judge=False):
        assert judge and episode.runtime is calls.runtime
        episode.dependency_access = calls.access
        episode.judge_sandbox = SimpleNamespace(name="judge sandbox")
        return episode.judge_sandbox

    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", new_sandbox)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", calls.stop)
    monkeypatch.setattr(app, "load_task", lambda directory, task: {"judge_timeout": 100})
    monkeypatch.setattr(app, "restore_submission", calls.restore)
    monkeypatch.setattr(app, "run_judge", judge)
    monkeypatch.setattr(app, "collect_judge_evidence", AsyncMock())
    return environment, calls


@pytest.mark.asyncio
async def test_verify_judges_the_saved_answer_again_from_the_kept_archive(tmp_path, monkeypatch):
    episode, body = saved_episode(tmp_path)
    judged = {}

    async def judge(**kwargs):
        judged.update(kwargs)
        kwargs["evidence"].update(judge_capture_episode="0-1-a1-judge-1", judge_close=CLOSE)
        return {"judge_score": 0.9}

    environment, calls = rejudge_server(tmp_path, monkeypatch, judge=judge)

    result = await environment.verify(body)

    assert result["response"] == ANSWER
    assert result["reward"] == 1.0 and result["judge_score"] == 0.9 and result["evaluation_completed"] is True
    assert result["mask_sample"] is False and result["failure_kind"] is None and result["judge_failure_cause"] is None
    assert "_ng_failure_id" not in result
    # The kept archive is sealed into a fresh session's judge mount and restored on a fresh judge sandbox.
    session = calls.runtime.prepare.await_args.args[0]
    calls.runtime.restore_submission.assert_awaited_once_with(session, episode / "submission/state.tar.gz", MANIFEST)
    assert calls.restore.await_args.kwargs["manifest"] == MANIFEST
    calls.access.lease.assert_awaited_once_with(calls.access.lease.await_args.args[0], POLICY)
    assert judged["patch"] == "diff --git a/x b/x" and judged["episode"].capture_key == "0-1-a1"
    # Its own folder: the first judge's evidence stays as it was.
    assert (
        judged["artifact_dir"] == Path(result["rejudge_artifact_directory"])
        and judged["artifact_dir"].parent == episode
    )
    assert (episode / "judge-close.json").read_text() == "the first judge's receipt"
    # A settled row keeps none of the fresh judge's calls, so its invocation names none; they stay in its folder.
    invocation = VerifierInvocation.model_validate(result["ng_verifier_invocations"][0])
    assert invocation.status == "completed" and invocation.model_calls == []
    calls.stop.assert_awaited_once()
    calls.runtime.release.assert_awaited_once_with(session)
    calls.access.revoke.assert_awaited_once()
    assert json.loads((judged["artifact_dir"] / "verification.json").read_text())["reward"] == 1.0


@pytest.mark.asyncio
async def test_reverification_aggregates_the_rejudged_reply_by_its_task(tmp_path, monkeypatch):
    # Reverification aggregates the /verify replies themselves, not the settled rows.
    _, body = saved_episode(tmp_path)
    environment, _ = rejudge_server(tmp_path, monkeypatch, judge=AsyncMock(return_value={"judge_score": 0.9}))

    reply = await environment.verify(body)
    metrics = await environment.aggregate_metrics(AggregateMetricsRequest(verify_responses=[reply]))

    assert reply["task_id"] == "task"
    assert metrics.agent_metrics["graded"] == 1 and metrics.agent_metrics["MeanJudge"] == 0.9


@pytest.mark.asyncio
async def test_a_rejudged_reply_carries_the_episodes_interaction_metrics(tmp_path, monkeypatch):
    # Reverification writes the reply as the row, so the aggregate must still count the episode's measurements.
    episode, body = saved_episode(tmp_path)
    saved = {"n_simulator_messages": 2, "user_correction": 1.0, "intent_coverage": {"overall_score": 0.5}}
    (episode / "interaction.json").write_text(json.dumps(saved))
    environment, _ = rejudge_server(tmp_path, monkeypatch, judge=AsyncMock(return_value={"judge_score": 0.9}))
    other = {"task_id": "task", "_ng_task_index": 1, "reward": 1.0, "judge_score": 0.8, "user_correction": 0.0}
    other["intent_coverage"] = {"overall_score": 1.0}

    reply = await environment.verify(body)
    metrics = await environment.aggregate_metrics(AggregateMetricsRequest(verify_responses=[other, reply]))

    assert {key: reply[key] for key in saved} == saved
    assert metrics.agent_metrics["tagged_episodes"] == 2 and metrics.agent_metrics["user_correction"] == 0.5
    assert metrics.agent_metrics["coverage_episodes"] == 2 and metrics.agent_metrics["intent_coverage"] == 0.75


@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [True, False], ids=["accepted", "not_accepted"])
async def test_a_rejudged_refusal_follows_the_refusal_policy_as_in_the_episode(tmp_path, monkeypatch, accept):
    episode, body = saved_episode(tmp_path)
    refusal = JudgeMeasurementError("judge_refused", "the judge refused to grade")
    environment, calls = rejudge_server(
        tmp_path, monkeypatch, judge=AsyncMock(side_effect=refusal), accept_judge_refusals=accept
    )

    result = await environment.verify(body)

    invocation = VerifierInvocation.model_validate(result["ng_verifier_invocations"][0])
    if accept:
        assert accepted_evaluation_exclusion(result).policy == "swe_together.accept_judge_refusals"
        assert "_ng_failure_class" not in result and "_ng_failure_id" not in result
        # The kept archive is the retained submission a later re-grade reads.
        assert result["retained_submission"] == MANIFEST | {"archive": "submission/state.tar.gz"}
        regrade = json.loads((episode / "regrade-task.json").read_text())
        assert regrade["submission"] == result["retained_submission"] and regrade["task"]["task_id"] == "task"
        assert invocation.status == "incomplete" and invocation.failure_kind is None
    else:
        assert result["failure_kind"] == app.JUDGE_FAILED and result["_ng_failure_id"]
        assert "evaluation_exclusion" not in result and not (episode / "regrade-task.json").exists()
        assert invocation.status == "failed"
    calls.stop.assert_awaited_once()
    calls.runtime.release.assert_awaited_once()
    calls.access.revoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_rejudge_is_a_new_judge_failure_and_still_releases_everything(tmp_path, monkeypatch):
    _, body = saved_episode(tmp_path)
    environment, calls = rejudge_server(
        tmp_path, monkeypatch, judge=AsyncMock(side_effect=JudgeMeasurementError("judge_no_verdict", "401"))
    )

    result = await environment.verify(body)

    assert result["response"] == ANSWER and result["mask_sample"] is True
    assert result["failure_kind"] == app.JUDGE_FAILED and result["judge_failure_cause"] == "judge_no_verdict"
    assert result["_ng_failure_events"][result["_ng_failure_id"]]["failure_kind"] == app.JUDGE_FAILED
    assert result["ng_verifier_invocations"][0]["status"] == "failed"
    calls.stop.assert_awaited_once()
    calls.runtime.release.assert_awaited_once()
    calls.access.revoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_lease_whose_reply_was_lost_is_still_revoked(tmp_path, monkeypatch):
    """The proxy may have stored the grant before its reply failed."""
    _, body = saved_episode(tmp_path)
    judge = AsyncMock()
    environment, calls = rejudge_server(tmp_path, monkeypatch, judge=judge)
    calls.access.lease.side_effect = ConnectionResetError("reply lost")

    result = await environment.verify(body)

    assert result["failure_kind"] == app.JUDGE_FAILED
    judge.assert_not_awaited()
    calls.access.revoke.assert_awaited_once_with(calls.access.lease.await_args.args[0])


@pytest.mark.asyncio
async def test_rejudges_wait_for_the_servers_episode_slots(tmp_path, monkeypatch):
    _, body = saved_episode(tmp_path)
    judging, finish = asyncio.Event(), asyncio.Event()

    async def judge(**kwargs):
        judging.set()
        await finish.wait()
        return {"judge_score": 0.9}

    environment, calls = rejudge_server(
        tmp_path, monkeypatch, judge=judge, max_concurrent_episodes=1, queue_timeout_seconds=30
    )

    first = asyncio.create_task(environment.verify(body))
    await judging.wait()
    second = asyncio.create_task(environment.verify(body))
    await asyncio.sleep(0.05)
    assert calls.runtime.prepare.await_count == 1
    finish.set()

    assert [result["judge_score"] for result in await asyncio.gather(first, second)] == [0.9, 0.9]
    assert calls.runtime.prepare.await_count == 2


@pytest.mark.asyncio
async def test_a_rejudge_that_found_no_free_slot_is_a_judge_failure_without_a_sandbox(tmp_path, monkeypatch):
    _, body = saved_episode(tmp_path)
    environment, calls = rejudge_server(
        tmp_path, monkeypatch, judge=AsyncMock(), max_concurrent_episodes=1, queue_timeout_seconds=0.01
    )

    async with environment._admission:
        result = await environment.verify(body)

    assert result["failure_kind"] == app.JUDGE_FAILED and result["_ng_failure_id"]
    assert result["judge_failure_cause"] == "judge_error" and result["failure_reason"].startswith("TimeoutError")
    calls.runtime.prepare.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_cleanup_that_failed_after_the_verdict_is_named_in_the_reply(tmp_path, monkeypatch):
    _, body = saved_episode(tmp_path)
    environment, calls = rejudge_server(tmp_path, monkeypatch, judge=AsyncMock(return_value={"judge_score": 0.9}))
    calls.runtime.release.side_effect = RuntimeError("bundle busy")

    result = await environment.verify(body)

    assert result["judge_score"] == 0.9 and result["mask_sample"] is False and result["failure_kind"] is None
    [event] = result["rejudge_cleanup_failure_report"]["events"].values()
    assert event["failure_kind"] == "session_release_failed" and event["failure_reason"].endswith("runtime bundle")


@pytest.mark.asyncio
async def test_a_judge_sandbox_that_did_not_stop_keeps_its_bundle_for_the_shutdown_sweep(tmp_path, monkeypatch):
    _, body = saved_episode(tmp_path)
    environment, calls = rejudge_server(tmp_path, monkeypatch, judge=AsyncMock(return_value={"judge_score": 0.9}))
    calls.stop.side_effect = [TimeoutError(), TimeoutError(), None]

    result = await environment.verify(body)

    assert result["judge_score"] == 0.9
    calls.runtime.release.assert_not_awaited()
    calls.access.revoke.assert_awaited_once()

    await environment.finish_running_cleanups()

    assert calls.stop.await_count == 3
    calls.runtime.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_episode_that_kept_no_archive_fails_again_without_a_sandbox(tmp_path, monkeypatch):
    _, body = saved_episode(tmp_path, kept=False)
    environment, calls = rejudge_server(tmp_path, monkeypatch, judge=AsyncMock())

    result = await environment.verify(body)

    assert result["judge_failure_cause"] == "submission_not_kept" and result["_ng_failure_id"]
    calls.runtime.prepare.assert_not_awaited()
    calls.access.lease.assert_not_awaited()
    calls.access.revoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_kept_archive_that_differs_from_its_manifest_is_not_judged(tmp_path, monkeypatch):
    episode, body = saved_episode(tmp_path)
    (episode / "submission" / "state.tar.gz").write_bytes(b"changed")
    environment, calls = rejudge_server(tmp_path, monkeypatch, judge=AsyncMock())

    result = await environment.verify(body)

    assert result["judge_failure_cause"] == "submission_not_kept"
    calls.runtime.prepare.assert_not_awaited()


@pytest.mark.asyncio
async def test_verify_refuses_an_artifact_directory_of_another_task(tmp_path, monkeypatch):
    _, body = saved_episode(tmp_path)
    environment, _ = rejudge_server(tmp_path, monkeypatch, judge=AsyncMock())

    with pytest.raises(ValueError, match="another task"):
        await environment.verify(body | {"task_id": "other-task"})


def test_swe_together_serves_verify(tmp_path):
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace(global_config_dict={})
    assert "/verify" in {route.path for route in environment.setup_webserver().routes}
