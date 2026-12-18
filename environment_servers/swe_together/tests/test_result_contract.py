# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The saved verification states whether the judge measured the patch (gym-p0/v1 TE-6)."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from environment_servers.swe_together import app
from environment_servers.swe_together.evaluation import JudgeMeasurementError
from environment_servers.swe_together.schemas import SWETResult
from environment_servers.swe_together.tests.test_environment import activation, server, state
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming


LONG_PATCH = "diff --git a/x b/x\n" + "+line\n" * 40


async def verify(tmp_path, monkeypatch, *, patch=LONG_PATCH, judge=None, accept_refusals=False, retain=None):
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace()
    environment.config.accept_judge_refusals = accept_refusals
    episode, _ = state(tmp_path, [])
    episode.snapshots.final_patch = patch
    episode.snapshots.baseline = {}
    episode.sandbox = SimpleNamespace()
    episode.task_metadata = {"judge_timeout": 10}
    episode.runtime = SimpleNamespace(retain_submission=retain)
    monkeypatch.setattr(app.SWETEnvironmentServer, "_new_sandbox", AsyncMock(return_value=SimpleNamespace()))
    monkeypatch.setattr(app, "replicate_submission", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "run_judge", judge or AsyncMock(side_effect=AssertionError("judge must not run")))
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    turns = [activation()]
    initial = NeMoGymResponseCreateParamsNonStreaming(input="task")
    result = await environment._verify(episode, initial, turns)
    saved = json.loads((tmp_path / "verification.json").read_text())
    return SWETResult.model_validate(result).model_dump(mode="json"), saved


@pytest.mark.parametrize("score,reward", [(0.9, 1.0), (0.0, 0.0)])
async def test_judged_patch_is_a_completed_measurement(tmp_path, monkeypatch, score, reward):
    record, saved = await verify(tmp_path, monkeypatch, judge=AsyncMock(return_value={"judge_score": score}))
    for value in (record, saved):
        assert value["evaluation_completed"] is True and value["mask_sample"] is False
        assert value["judge_score"] == score and value["reward"] == reward
        assert value["failure_kind"] is None


async def test_short_patch_zero_is_a_completed_measurement(tmp_path, monkeypatch):
    record, saved = await verify(tmp_path, monkeypatch, patch="tiny")
    for value in (record, saved):
        assert value["evaluation_completed"] is True and value["mask_sample"] is False
        assert value["judge_score"] == 0.0 and value["reward"] == 0.0
        assert value["verdict"]["reason"] == "short_patch"


async def test_failed_judge_is_an_incomplete_masked_measurement(tmp_path, monkeypatch):
    judge = AsyncMock(side_effect=RuntimeError("no readable verdict"))
    record, saved = await verify(tmp_path, monkeypatch, judge=judge)
    for value in (record, saved):
        assert value["evaluation_completed"] is False and value["mask_sample"] is True
        assert value["judge_score"] is None
        assert value["failure_kind"] == "judge_failed"
        assert "no readable verdict" in value["failure_reason"]


def test_result_without_completion_status_is_rejected():
    response = activation().response
    with pytest.raises(ValidationError, match="evaluation_completed"):
        SWETResult.model_validate(
            {"responses_create_params": {"input": "x"}, "response": response, "reward": 0.0, "task_id": "task"}
        )


async def test_judge_refusal_is_accepted_only_after_retaining_submission(tmp_path, monkeypatch):
    retained = {"archive": "submission/state.tar.gz", "archive_sha256": "a" * 64, "bytes": 123, "roots": ["/app"]}
    retain = AsyncMock(return_value=retained)
    judge = AsyncMock(side_effect=JudgeMeasurementError("judge_refused", "explicit refusal"))
    record, saved = await verify(tmp_path, monkeypatch, judge=judge, accept_refusals=True, retain=retain)
    judge.assert_awaited_once()
    retain.assert_awaited_once()
    for value in (record, saved):
        assert value["reward"] == 0 and value["mask_sample"] is True
        assert value["evaluation_completed"] is False and value["judge_score"] is None
        assert value["failure_kind"] is None and "_ng_failure_class" not in value
        assert value["evaluation_exclusion"] == {
            "reason": "judge_refused",
            "policy": "swe_together.accept_judge_refusals",
        }
        assert value["retained_submission"] == retained
    assert json.loads((tmp_path / "regrade-task.json").read_text())["submission"] == retained


@pytest.mark.parametrize(
    "cause,accept",
    [
        ("judge_refused", False),
        ("judge_transport_error", True),
        ("judge_verdict_invalid", True),
        ("judge_timeout", True),
    ],
)
async def test_other_judge_failures_and_opted_out_refusals_stay_recoverable(tmp_path, monkeypatch, cause, accept):
    retain = AsyncMock(side_effect=AssertionError("must not accept this failure"))
    judge = AsyncMock(side_effect=JudgeMeasurementError(cause, "grading failed"))
    record, _ = await verify(tmp_path, monkeypatch, judge=judge, accept_refusals=accept, retain=retain)
    assert record["failure_kind"] == "judge_failed" and record["mask_sample"] is True
    assert "evaluation_exclusion" not in record
    retain.assert_not_awaited()


async def test_retention_failure_does_not_accept_a_refusal(tmp_path, monkeypatch):
    judge = AsyncMock(side_effect=JudgeMeasurementError("judge_refused", "explicit refusal"))
    retain = AsyncMock(side_effect=OSError("archive unavailable"))
    record, saved = await verify(tmp_path, monkeypatch, judge=judge, accept_refusals=True, retain=retain)
    for value in (record, saved):
        assert value["failure_kind"] == "judge_failed"
        assert value["judge_failure_cause"] == "submission_retention_failed"
        assert "archive unavailable" in value["refusal_retention_error"]
        assert "evaluation_exclusion" not in value
