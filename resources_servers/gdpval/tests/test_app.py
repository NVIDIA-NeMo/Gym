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
import base64
import errno
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.core import (
    AGENT_LIMIT,
    JUDGE_FAILED,
    MODEL_CONTEXT_LIMIT,
    SESSION_LOST,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NgFailureEvent,
)
from nemo_gym.verification import judge_failsafe
from resources_servers.gdpval import persisted_layout
from resources_servers.gdpval.app import (
    _NO_READABLE_SUBMISSION_TEXT,
    GDPValResourcesServer,
    GDPValResourcesServerConfig,
    GDPValVerifyRequest,
    _judge_usage_metrics,
    _strict_comparison_trial_failure,
)
from resources_servers.gdpval.judge_usage import empty_usage, merge_usage
from resources_servers.gdpval.scoring import SCORING_ERROR_KEY


# A request without a seeded session, as reverify and multistage reuse send.
_NO_SESSION = SimpleNamespace(session={})


def _server(reward_mode: str = "rubric", **extra) -> GDPValResourcesServer:
    kwargs = dict(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        reward_mode=reward_mode,
        judge_model_server={"type": "responses_api_models", "name": "judge"},
        tavily_api_key="test-key",  # pragma: allowlist secret
        sandbox_provider="test",
        sandbox_config={},
        persist_deliverables_dir="unused",
        # Default off in tests: avoids triggering the host-libreoffice install
        # check in model_post_init. Tests that exercise the preconvert path
        # set this back to True explicitly.
        preconvert_office_to_pdf=False,
    )
    kwargs.update(extra)
    config = GDPValResourcesServerConfig(**kwargs)
    return GDPValResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def test_deliverables_follow_the_run_output(tmp_path, monkeypatch) -> None:
    output = tmp_path / "artifacts" / "rollouts.jsonl"
    monkeypatch.setattr(GDPValResourcesServer, "_global_config", lambda self: {"output_jsonl_fpath": str(output)})
    server = _server(persist_deliverables_dir=None)
    assert server.config.persist_deliverables_dir == str(output.parent / "gdpval" / output.name / "deliverables_cache")


# A submission with no files: /verify needs a deliverables directory, and the empty one leaves the transcript to judge.
_NO_FILES = tempfile.TemporaryDirectory()


def _verify_request(**fields) -> GDPValVerifyRequest:
    deliverable_text = fields.pop("deliverable_text", "A text deliverable.")
    fields.setdefault("deliverables_dir", _NO_FILES.name)
    return GDPValVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        response=NeMoGymResponse(
            id="resp-1",
            created_at=0.0,
            model="model",
            object="response",
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg-1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[NeMoGymResponseOutputText(type="output_text", text=deliverable_text, annotations=[])],
                )
            ],
            status="completed",
            parallel_tool_calls=False,
            tool_choice="none",
            tools=[],
        ),
        task_id="task-1",
        prompt="Write a report on X.",
        rubric_json=fields.pop("rubric_json", None),
        rubric_pretty=fields.pop("rubric_pretty", ""),
        **fields,
    )


class TestRubricEmptyCollectedSubmission:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["structured", "binary"])
    @pytest.mark.parametrize("finish", [None, {"paths": []}, {"reason": "cannot complete"}])
    async def test_completed_collection_without_output_is_zero(self, tmp_path, mode, finish) -> None:
        (tmp_path / persisted_layout.FINISH_PARAMS_FILE).write_text(json.dumps(finish))
        (tmp_path / "metadata.json").write_text('{"status": "completed"}')
        references = tmp_path / "reference_files"
        references.mkdir()
        (references / "input.txt").write_text("Reference material is not an agent submission.")
        body = _verify_request(
            deliverables_dir=str(tmp_path),
            deliverable_text="I created Sample.xlsx with all required analysis.",
            rubric_json=[{"criterion": "Submit the completed workbook", "score": 1}],
        )
        server = _server(rubric_scoring_mode=mode)
        scorer = AsyncMock(return_value=(1.0, {}))
        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric_structured", new=scorer),
            patch("resources_servers.gdpval.scoring.score_with_rubric", new=scorer),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            response = await server.verify(_NO_SESSION, body)

        assert response.reward == 0.0
        assert response.mask_sample is False
        assert response.failure_kind is None
        assert response.judge_response == {"manual_imputation": "no_deliverable_as_zero"}
        scorer.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("stop_reason", "kind"), [("max_turns", AGENT_LIMIT), ("context_limit", MODEL_CONTEXT_LIMIT)]
    )
    async def test_model_stop_without_output_keeps_its_failure_kind(self, tmp_path, stop_reason, kind) -> None:
        (tmp_path / persisted_layout.FINISH_PARAMS_FILE).write_text("null")
        body = _verify_request(deliverables_dir=str(tmp_path), rubric_json=[{"criterion": "Submit it", "score": 1}])
        body.response.metadata = {"stop_reason": stop_reason}

        response = await _server().verify(_NO_SESSION, body)

        assert response.reward == 0.0
        assert response.mask_sample is False
        assert response.failure_kind == kind
        assert response.judge_response == {"manual_imputation": "no_deliverable_as_zero"}

    @pytest.mark.asyncio
    async def test_missing_deliverables_dir_is_masked_not_judged_on_the_message(self, tmp_path) -> None:
        body = _verify_request(
            deliverables_dir=str(tmp_path / "gone"),
            deliverable_text="I created Sample.xlsx with all required analysis.",
            rubric_json=[{"criterion": "Submit the completed workbook", "score": 1}],
        )
        scorer = AsyncMock(return_value=(1.0, {}))
        with patch("resources_servers.gdpval.scoring.score_with_rubric_structured", new=scorer):
            response = await _server(rubric_scoring_mode="structured").verify(_NO_SESSION, body)

        assert response.mask_sample is True
        assert response.failure_kind == SESSION_LOST
        assert response.reward == 0.0
        scorer.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_collected_file_without_text_is_not_replaced_by_the_message(self, tmp_path) -> None:
        openpyxl = pytest.importorskip("openpyxl")
        (tmp_path / persisted_layout.FINISH_PARAMS_FILE).write_text('{"paths": ["Sample.xlsx"]}')
        openpyxl.Workbook().save(tmp_path / "Sample.xlsx")
        claim = "I created Sample.xlsx with all required analysis."
        body = _verify_request(
            deliverables_dir=str(tmp_path),
            deliverable_text=claim,
            rubric_json=[{"criterion": "Submit the completed workbook", "score": 1}],
        )
        scorer = AsyncMock(return_value=(0.0, {}))
        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric_structured", new=scorer),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            await _server(rubric_scoring_mode="structured").verify(_NO_SESSION, body)

        scorer.assert_awaited_once()
        assert scorer.call_args.kwargs["deliverable_text"] == _NO_READABLE_SUBMISSION_TEXT

    @pytest.mark.asyncio
    @pytest.mark.parametrize("collected", [False, True])
    async def test_submitted_file_and_unmarked_text_reach_judge(self, tmp_path, collected) -> None:
        text = "Submitted policy content." if collected else "Text deliverable."
        if collected:
            (tmp_path / persisted_layout.FINISH_PARAMS_FILE).write_text('{"paths": ["policy.txt"]}')
            (tmp_path / "policy.txt").write_text(text)
        body = _verify_request(
            deliverables_dir=str(tmp_path),
            deliverable_text="I wrote a policy." if collected else text,
            rubric_json=[{"criterion": "Write the policy", "score": 1}],
        )
        server = _server(rubric_scoring_mode="structured")
        scorer = AsyncMock(return_value=(0.5, {}))
        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric_structured", new=scorer),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            response = await server.verify(_NO_SESSION, body)

        assert response.reward == 0.5
        scorer.assert_awaited_once()
        assert text in scorer.call_args.kwargs["deliverable_text"]


class TestStrictComparisonTrials:
    @staticmethod
    def _comparison_server_and_body(tmp_path, *, strict: bool | None, num_references: int = 1):
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")

        reference_models = {}
        for index in range(num_references):
            ref_id = f"ref-{index}"
            ref_root = tmp_path / ref_id
            ref_dir = ref_root / "task_task-1" / "repeat_0"
            ref_dir.mkdir(parents=True)
            (ref_dir / "finish_params.json").write_text("{}")
            reference_models[ref_id] = {"deliverables_dir": str(ref_root), "elo": 1200.0}

        extra = {}
        if strict is not None:
            extra["strict_comparison_trials"] = strict
        server = _server(
            reward_mode="comparison",
            reference_models=reference_models,
            preconvert_office_to_pdf=False,
            num_comparison_trials=4,
            **extra,
        )
        return server, _verify_request(deliverables_dir=str(eval_dir))

    @staticmethod
    def _missing_artifact_server_and_body(tmp_path, *, missing: str, strict: bool | None):
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        ref_root = tmp_path / "ref"
        ref_dir = ref_root / "task_task-1" / "repeat_0"
        if missing != "eval":
            eval_dir.mkdir(parents=True)
            (eval_dir / "finish_params.json").write_text("{}")
        if missing != "reference":
            ref_dir.mkdir(parents=True)
            (ref_dir / "finish_params.json").write_text("{}")

        extra = {}
        if strict is not None:
            extra["strict_comparison_trials"] = strict
        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            **extra,
        )
        return server, _verify_request(deliverables_dir=str(eval_dir))

    @staticmethod
    def _fail_stat(monkeypatch, marker: Path) -> None:
        real_stat = os.stat

        def stat(path, *args, **kwargs):
            if path == str(marker):
                raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), path)
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(os, "stat", stat)

    @staticmethod
    async def _verify_with_trials(server, body, side_effect):
        run_trials = MagicMock()
        if isinstance(side_effect, dict):
            run_trials.return_value = side_effect
        else:
            run_trials.side_effect = side_effect
        with (
            patch("resources_servers.gdpval.comparison.run_trials", new=run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            return await server.verify(_NO_SESSION, body)

    @pytest.mark.asyncio
    async def test_complete_contract_passes_when_enabled(self, tmp_path) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True)
        complete = {
            "winner": "[[B]]",
            "win_count_a": 0,
            "win_count_b": 4,
            "tie_count": 0,
            "task_count": 4,
            "invalid_count": 0,
        }

        response = await self._verify_with_trials(server, body, complete)

        assert response.total_wins == 4
        assert response.judge_response["total_judged"] == 4
        assert response.judge_response["total_invalid"] == 0

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (
                {
                    "winner": "[[B]]",
                    "win_count_a": 0,
                    "win_count_b": 3,
                    "tie_count": 0,
                    "task_count": 3,
                    "invalid_count": 0,
                },
                "matchups=1 judged=3/4 invalid=0 reference_errors=0",
            ),
            (
                {
                    "winner": "[[B]]",
                    "win_count_a": 0,
                    "win_count_b": 3,
                    "tie_count": 0,
                    "task_count": 3,
                    "invalid_count": 1,
                },
                "matchups=1 judged=3/4 invalid=1 reference_errors=0",
            ),
        ],
        ids=["incomplete-judged", "invalid-trial"],
    )
    @pytest.mark.asyncio
    async def test_incomplete_contract_fails_when_enabled(self, tmp_path, result, expected) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True)

        with pytest.raises(RuntimeError, match=expected):
            await self._verify_with_trials(server, body, result)

    @pytest.mark.asyncio
    async def test_reference_error_fails_when_enabled(self, tmp_path) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True, num_references=2)
        complete = {
            "winner": "[[B]]",
            "win_count_a": 0,
            "win_count_b": 4,
            "tie_count": 0,
            "task_count": 4,
            "invalid_count": 0,
        }

        with pytest.raises(
            RuntimeError,
            match="matchups=2 judged=4/8 invalid=0 reference_errors=1",
        ):
            await self._verify_with_trials(server, body, [RuntimeError("judge timeout"), complete])

    def test_zero_matchups_is_incomplete(self) -> None:
        assert (
            _strict_comparison_trial_failure(
                attempted_matchups=0,
                num_trials=4,
                total_judged=0,
                total_invalid=0,
                ref_errors={},
            )
            == "matchups=0 judged=0/0 invalid=0 reference_errors=0"
        )

    @pytest.mark.asyncio
    async def test_a_missing_eval_deliverable_fails_when_enabled(self, tmp_path) -> None:
        # Unlike a gap in the reference set, running the agent again can produce it, so it stays retryable.
        server, body = self._missing_artifact_server_and_body(tmp_path, missing="eval", strict=True)

        with pytest.raises(
            RuntimeError, match="strict comparison trial contract failed for task task-1: eval_missing"
        ):
            await server.verify(_NO_SESSION, body)

    @pytest.mark.parametrize("missing", ["reference", "eval"])
    @pytest.mark.asyncio
    async def test_missing_artifact_keeps_legacy_response_by_default(self, tmp_path, missing) -> None:
        server, body = self._missing_artifact_server_and_body(tmp_path, missing=missing, strict=None)

        response = await server.verify(_NO_SESSION, body)

        assert server.config.strict_comparison_trials is False
        assert response.reward == 0.0
        assert response.judge_response == {"error": f"{missing}_missing"}

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.asyncio
    async def test_a_missing_reference_is_a_terminal_failure_that_names_it(self, tmp_path, strict) -> None:
        server, body = self._missing_artifact_server_and_body(tmp_path, missing="reference", strict=strict)

        with patch("resources_servers.gdpval.comparison.run_trials") as judge:
            response = await server.verify(_NO_SESSION, body)

        judge.assert_not_called()
        dumped = response.model_dump()
        assert dumped["_ng_failure_class"] == "reference_missing"
        assert dumped["_ng_failure_terminal"] is True
        assert (dumped["failure_kind"], dumped["mask_sample"]) == ("gdpval:reference_missing", True)
        assert dumped["failure_reason"] == "No finished reference deliverable for task task-1 from: reference"

    @pytest.mark.parametrize(
        ("row_ids", "default_ids", "named"),
        [
            (["ref-1"], None, "ref-1"),
            (["unknown"], None, "unknown"),
            ([], None, "no reference requested"),
            (None, None, "ref-0, ref-1"),
            (None, ["ref-1"], "ref-1"),
            (["ref-1"], ["ref-0"], "ref-1"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_missing_reference_failure_names_only_the_references_it_looked_for(
        self, tmp_path, row_ids, default_ids, named
    ) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True, num_references=2)
        for ref_id in ("ref-0", "ref-1"):
            (tmp_path / ref_id / "task_task-1" / "repeat_0" / "finish_params.json").unlink()
        server.config.default_reference_ids = default_ids
        body.reference_ids = row_ids

        response = await server.verify(_NO_SESSION, body)

        assert response.failure_kind == "gdpval:reference_missing"
        assert response.failure_reason.endswith(f"from: {named}")

    @pytest.mark.parametrize("requested", [None, ["ref-0", "ref-1", "typo"]])
    @pytest.mark.asyncio
    async def test_strict_mode_fails_a_row_with_some_references_missing_before_judging(
        self, tmp_path, requested
    ) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True, num_references=3)
        if requested is None:
            (tmp_path / "ref-1" / "task_task-1" / "repeat_0" / "finish_params.json").unlink()
        body.reference_ids = requested

        with patch("resources_servers.gdpval.comparison.run_trials") as judge:
            response = await server.verify(_NO_SESSION, body)

        judge.assert_not_called()
        dumped = response.model_dump()
        assert (dumped["_ng_failure_class"], dumped["_ng_failure_terminal"]) == ("reference_missing", True)
        assert dumped["mask_sample"] is True
        assert dumped["failure_reason"].endswith("from: ref-1" if requested is None else "from: typo")

    @pytest.mark.parametrize(
        ("finish", "stage", "attempt"),
        [(None, 0, 1), ({"reason": "abandoned"}, 0, 1), ({"reason": "done", "paths": []}, 1, None)],
    )
    @pytest.mark.asyncio
    async def test_repaired_reference_judges_the_saved_empty_submission(
        self, tmp_path, finish, stage, attempt
    ) -> None:
        server, body = self._missing_artifact_server_and_body(tmp_path, missing="reference", strict=True)
        server.config.persist_deliverables_dir = str(tmp_path / "eval")
        (Path(body.deliverables_dir) / "finish_params.json").write_text(json.dumps(finish))
        assert (await server.verify(_NO_SESSION, body)).failure_kind == "gdpval:reference_missing"

        ref = persisted_layout.repeat_dir(tmp_path / "ref", body.task_id, 0)
        ref.mkdir(parents=True)
        (ref / "finish_params.json").write_text("{}")
        retry = _verify_request(
            deliverables_dir=None, reuse_cached_deliverable=True, stage_index=stage, _ng_attempt_index=attempt
        )
        votes = {"winner": "[[A]]", "win_count_a": 4, "win_count_b": 0, "tie_count": 0}

        response = await self._verify_with_trials(server, retry, votes)

        assert response.deliverables_dir == body.deliverables_dir
        assert response.total_losses == 4

    @pytest.mark.asyncio
    async def test_strict_reuse_does_not_dispatch_the_policy_on_a_marker_storage_error(self, tmp_path) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True)
        server.config.persist_deliverables_dir = str(tmp_path / "eval")
        marker = Path(body.deliverables_dir) / "finish_params.json"
        marker.unlink()
        marker.symlink_to(marker.name)
        retry = _verify_request(
            deliverables_dir=None, reuse_cached_deliverable=True, stage_index=0, _ng_attempt_index=1
        )
        with pytest.raises(OSError) as error:
            await server.verify(_NO_SESSION, retry)
        assert error.value.errno == errno.ELOOP

    @pytest.mark.asyncio
    async def test_a_missing_submitted_file_is_not_a_saved_empty_submission(self, tmp_path) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True)
        server.config.persist_deliverables_dir = str(tmp_path / "eval")
        (Path(body.deliverables_dir) / "finish_params.json").write_text('{"reason":"done","paths":["lost.txt"]}')
        retry = _verify_request(
            deliverables_dir=None, reuse_cached_deliverable=True, stage_index=0, _ng_attempt_index=1
        )
        with pytest.raises(HTTPException) as error:
            await server.verify(_NO_SESSION, retry)
        assert error.value.status_code == 404

    @pytest.mark.parametrize("relative_path", ["task_task-1", "task_task-1/repeat_0"])
    @pytest.mark.asyncio
    async def test_strict_mode_does_not_settle_an_unreadable_reference_directory_as_missing(
        self, tmp_path: Path, relative_path: str
    ) -> None:
        server, body = self._missing_artifact_server_and_body(tmp_path, missing="reference", strict=True)
        directory = tmp_path / "ref" / relative_path
        directory.parent.mkdir(parents=True)
        directory.symlink_to(directory.name, target_is_directory=True)

        with pytest.raises(OSError) as error:
            await server.verify(_NO_SESSION, body)

        assert error.value.errno == errno.ELOOP

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.asyncio
    async def test_strict_mode_raises_on_a_storage_error_instead_of_reporting_a_missing_reference(
        self, tmp_path, monkeypatch, strict
    ) -> None:
        """The reference may well exist, so a strict row must not fail as a missing one."""
        server, body = self._comparison_server_and_body(tmp_path, strict=strict, num_references=2)
        self._fail_stat(monkeypatch, tmp_path / "ref-0" / "task_task-1" / "repeat_0" / "finish_params.json")
        votes = {"winner": "[[B]]", "win_count_a": 0, "win_count_b": 4, "tie_count": 0}

        if strict:
            with pytest.raises(OSError, match="finish_params.json"):
                await self._verify_with_trials(server, body, votes)
        else:
            response = await self._verify_with_trials(server, body, votes)
            assert list(response.per_reference) == ["ref-1"]
            assert response.judge_response["ref_errors"] == {"ref-0": ["no finished deliverable"]}

    @pytest.mark.asyncio
    async def test_strict_mode_does_not_score_a_loss_for_an_answer_it_could_not_read(
        self, tmp_path, monkeypatch
    ) -> None:
        """A model that hit its context limit loses only if it left no answer, not if the storage failed."""
        server, body = self._comparison_server_and_body(tmp_path, strict=True)
        body.response.metadata = {"stop_reason": "context_limit"}
        self._fail_stat(monkeypatch, tmp_path / "eval" / "task_task-1" / "repeat_0" / "finish_params.json")

        with pytest.raises(OSError, match="finish_params.json"):
            await server.verify(_NO_SESSION, body)

    @pytest.mark.parametrize("answered", [True, False])
    @pytest.mark.asyncio
    async def test_without_strict_mode_a_missing_reference_is_skipped_and_listed(self, tmp_path, answered) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=False, num_references=3)
        (tmp_path / "ref-1" / "task_task-1" / "repeat_0" / "finish_params.json").unlink()
        votes = {"winner": "[[B]]", "win_count_a": 1, "win_count_b": 3, "tie_count": 0, "task_count": 4}
        model_failure = None if answered else {"failure_kind": "agent_timeout"}

        with (
            patch("resources_servers.gdpval.comparison.run_trials", return_value=votes),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            response = await server._verify_comparison(body, model_failure=model_failure)

        assert set(response.per_reference) == {"ref-0", "ref-2"}
        assert response.judge_response["total_judged"] == 8
        assert response.judge_response["ref_errors"] == {"ref-1": ["no finished deliverable"]}

    @pytest.mark.parametrize("existing_dir", [False, True])
    @pytest.mark.parametrize(
        "stage,enabled,task_ids,missing,expected_loss",
        [
            (1, True, ["task-1"], "eval", True),
            (0, True, ["task-1"], "eval", False),
            (None, True, ["task-1"], "eval", False),
            (2, True, ["task-1"], "eval", False),
            (1, False, ["task-1"], "eval", False),
            (1, True, [], "eval", False),
            (1, True, ["different-task"], "eval", False),
            (1, True, ["task-1"], "reference", False),
        ],
    )
    @pytest.mark.asyncio
    async def test_missing_eval_loss_requires_stage_one_and_explicit_task(
        self, tmp_path, stage, enabled, task_ids, missing, expected_loss, existing_dir
    ) -> None:
        server, body = self._missing_artifact_server_and_body(tmp_path, missing=missing, strict=False)
        if existing_dir:
            Path(body.deliverables_dir).mkdir(parents=True, exist_ok=True)
        server.config.count_eval_missing_as_loss = enabled
        server.config.missing_eval_task_ids = task_ids
        body.stage_index = stage
        with patch("resources_servers.gdpval.comparison.run_trials") as judge:
            response = await server.verify(_NO_SESSION, body)
        judge.assert_not_called()
        if expected_loss:
            assert response.total_losses == 4
            assert response.total_wins == response.total_ties == 0
            assert response.loss is True
            assert response.reward == 0.0
            assert response.judge_response["manual_imputation"] == "eval_missing_as_loss"
            assert response.per_reference["reference"]["losses"] == 4
            assert "_ng_failure_class" not in response.model_dump()
        else:
            assert response.model_dump()["_ng_failure_class"] == f"{missing}_missing"
            assert response.model_dump()["_ng_failure_terminal"] is True
            assert "manual_imputation" not in response.judge_response

    @pytest.mark.asyncio
    async def test_an_agent_timeout_is_a_lost_battle_not_a_masked_row(self, tmp_path) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=False)
        body.response.metadata = {"stop_reason": "wall_time"}
        with patch("resources_servers.gdpval.comparison.run_trials") as judge:
            response = await server.verify(_NO_SESSION, body)
        judge.assert_not_called()
        dumped = response.model_dump()
        assert "_ng_failure_class" not in dumped
        assert response.mask_sample is False and response.reward == 0.0
        assert response.failure_kind == "agent_timeout"
        assert response.failure_outcome_attribution == "model"
        assert (response.total_wins, response.total_losses, response.total_ties) == (0, 4, 0)
        assert response.loss is True
        assert response.judge_response["manual_imputation"] == "model_failure_as_loss"
        assert [counts["losses"] for counts in response.per_reference.values()] == [4]

    @pytest.mark.parametrize(
        ("stop_reason", "kind"),
        [("context_limit", "model_context_limit"), ("max_iterations", "agent_limit"), ("max_turns", "agent_limit")],
    )
    @pytest.mark.asyncio
    async def test_a_model_limit_without_a_deliverable_is_a_counted_loss(self, tmp_path, stop_reason, kind) -> None:
        server, body = self._missing_artifact_server_and_body(tmp_path, missing="eval", strict=False)
        body.response.metadata = {"stop_reason": stop_reason}
        response = await server.verify(_NO_SESSION, body)
        assert response.mask_sample is False and response.loss is True and response.total_losses == 4
        assert response.failure_kind == kind
        assert (response.failure_outcome_action, response.failure_outcome_attribution) == ("count_as_zero", "model")

    @pytest.mark.parametrize("metadata", [None, {"stop_reason": "completed"}, {"stop_reason": "error"}])
    @pytest.mark.asyncio
    async def test_a_missing_deliverable_without_a_model_stop_stays_a_terminal_failure(
        self, tmp_path, metadata
    ) -> None:
        server, body = self._missing_artifact_server_and_body(tmp_path, missing="eval", strict=False)
        body.response.metadata = metadata
        response = await server.verify(_NO_SESSION, body)
        assert response.model_dump()["_ng_failure_class"] == "eval_missing"
        assert response.mask_sample is True and response.loss is None

    @pytest.mark.parametrize("marker", ["null", "{}"])
    @pytest.mark.asyncio
    async def test_existing_finish_marker_is_judged_with_loss_policy(self, tmp_path, marker) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=True)
        server.config.count_eval_missing_as_loss = True
        server.config.missing_eval_task_ids = [body.task_id]
        body.stage_index = 1

        (Path(body.deliverables_dir) / "finish_params.json").write_text(marker)
        response = await self._verify_with_trials(
            server,
            body,
            {"win_count_a": 1, "win_count_b": 3, "tie_count": 0, "task_count": 4, "invalid_count": 0},
        )
        assert response.total_wins == 3
        assert response.total_losses == 1
        assert "manual_imputation" not in response.judge_response

    @pytest.mark.parametrize("transport", [False, True])
    @pytest.mark.asyncio
    async def test_loss_policy_preserves_judge_failures(self, tmp_path, transport) -> None:
        from resources_servers.gdpval.app import TransportIneligibleError

        server, body = self._comparison_server_and_body(tmp_path, strict=False)
        server.config.count_eval_missing_as_loss = True
        server.config.missing_eval_task_ids = [body.task_id]
        body.stage_index = 1
        if transport:
            response = await self._verify_with_trials(server, body, [TransportIneligibleError("attachment limit")])
            assert response.model_dump()["_ng_failure_class"] == "transport_ineligible"
            assert response.model_dump()["_ng_failure_terminal"] is True
            assert "manual_imputation" not in response.judge_response
        else:
            with pytest.raises(NgFailureEvent, match="all 1 judge matchup") as raised:
                await self._verify_with_trials(server, body, [RuntimeError("judge API unavailable")])
            assert raised.value.failure_kind == JUDGE_FAILED

    @pytest.mark.asyncio
    async def test_a_permanent_judge_error_is_a_masked_terminal_failure(self, tmp_path) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=False)

        response = await self._verify_with_trials(
            server, body, [RuntimeError("Error code: 413 - request entity too large")]
        )

        dumped = response.model_dump()
        assert dumped["_ng_failure_class"] == "permanent_judge_error"
        assert dumped["_ng_failure_terminal"] is True
        assert (dumped["failure_kind"], dumped["mask_sample"]) == ("gdpval:permanent_judge_error", True)

    @pytest.mark.asyncio
    async def test_default_is_non_strict_for_backward_compatibility(self, tmp_path) -> None:
        server, body = self._comparison_server_and_body(tmp_path, strict=None)
        incomplete = {
            "winner": "[[B]]",
            "win_count_a": 0,
            "win_count_b": 3,
            "tie_count": 0,
            "task_count": 3,
            "invalid_count": 1,
        }

        response = await self._verify_with_trials(server, body, incomplete)

        assert server.config.strict_comparison_trials is False
        assert response.judge_response["total_judged"] == 3
        assert response.judge_response["total_invalid"] == 1


class TestRepeatDirs:
    def test_returns_all_repeats_sorted(self, tmp_path) -> None:
        td = tmp_path / "task_x"
        (td / "repeat_1").mkdir(parents=True)
        (td / "repeat_0").mkdir()
        (td / "repeat_2").mkdir()
        assert persisted_layout.repeat_dirs(td) == [
            td / "repeat_0",
            td / "repeat_1",
            td / "repeat_2",
        ]

    def test_falls_back_to_flat_layout(self, tmp_path) -> None:
        td = tmp_path / "task_x"
        td.mkdir()
        (td / "deliverable.docx").write_text("x")
        assert persisted_layout.repeat_dirs(td) == [td]

    def test_missing_dir_returns_empty(self, tmp_path) -> None:
        assert persisted_layout.repeat_dirs(tmp_path / "does-not-exist") == []


class TestApp:
    def test_sanity_rubric(self) -> None:
        _server(reward_mode="rubric")

    def test_sanity_comparison(self) -> None:
        _server(reward_mode="comparison", reference_deliverables_dir="/tmp/fork-deliverables")

    def test_comparison_requires_reference_dir(self) -> None:
        import pytest as _pytest

        with _pytest.raises(ValueError, match="reference_deliverables_dir"):
            _server(reward_mode="comparison")

    def test_comparison_fails_fast_when_libreoffice_unavailable(self) -> None:
        with patch("resources_servers.gdpval.setup_libreoffice.ensure_libreoffice", return_value=False):
            with pytest.raises(RuntimeError, match="libreoffice"):
                _server(
                    reward_mode="comparison",
                    reference_deliverables_dir="/tmp/fork-deliverables",
                    preconvert_office_to_pdf=True,
                )

    def test_rubric_does_not_fail_when_libreoffice_unavailable(self) -> None:
        with patch("resources_servers.gdpval.setup_libreoffice.ensure_libreoffice", return_value=False):
            # Rubric mode tolerates missing libreoffice; the rubric path has its own
            # text-extraction fallback. Should not raise.
            _server(reward_mode="rubric", preconvert_office_to_pdf=True)

    def test_empty_libreoffice_command_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="libreoffice_command"):
            _server(libreoffice_command=[])

    @pytest.mark.asyncio
    async def test_verify_comparison_preconverts_with_configured_command(self, tmp_path, monkeypatch) -> None:
        import fitz

        template = tmp_path / "render.pdf"
        document = fitz.open()
        document.new_page().insert_text((72, 72), "configured converter render")
        document.save(template)
        document.close()
        converter = tmp_path / "bin" / "lo-wrapper"
        converter.parent.mkdir()
        # Like LibreOffice: the last two arguments are --outdir's value and the source.
        converter.write_text(
            "#!/bin/sh\nPATH=/usr/bin:/bin\n"
            '[ "$1" = "--version" ] && exit 0\n'
            "while [ $# -gt 2 ]; do shift; done\n"
            f'base=$(basename "$2"); cp "{template}" "$1/${{base%.*}}.pdf"\n'
        )
        converter.chmod(0o755)
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        ref_root = tmp_path / "ref"
        ref_dir = ref_root / "task_task-1" / "repeat_0"
        for directory in (eval_dir, ref_dir):
            directory.mkdir(parents=True)
            (directory / "finish_params.json").write_text("{}")
            (directory / "report.docx").write_bytes(b"office source")
        empty = tmp_path / "empty-path"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))  # no host libreoffice can do the work
        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            preconvert_office_to_pdf=True,
            libreoffice_command=[str(converter)],
            persist_deliverables_dir=str(tmp_path / "persist"),
        )
        client = MagicMock()
        client.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(content="BOXED[B]"))]
        monkeypatch.setattr("resources_servers.gdpval.app.get_server_url", lambda _: "http://localhost:9999")
        monkeypatch.setattr("openai.OpenAI", lambda **_: client)

        response = await server.verify(_NO_SESSION, _verify_request(deliverables_dir=str(eval_dir)))

        assert response.judge_response["total_judged"] == 4
        render = base64.b64encode(template.read_bytes()).decode()
        for call in client.chat.completions.create.call_args_list:
            # Both the eval and the reference report reach the judge as the rendered PDF.
            assert json.dumps(call.kwargs["messages"]).count(render) == 2
        assert (eval_dir / "report.pdf").is_file() and (ref_dir / "report.pdf").is_file()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("strict", [False, True])
    @pytest.mark.parametrize("reference_has_pdf", [False, True])
    async def test_verify_comparison_with_sandbox_rendering_never_converts_on_the_host(
        self, tmp_path, monkeypatch, reference_has_pdf, strict
    ) -> None:
        import fitz

        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        ref_root = tmp_path / "ref"
        ref_dir = ref_root / "task_task-1" / "repeat_0"
        for directory in (eval_dir, ref_dir):
            directory.mkdir(parents=True)
            (directory / "finish_params.json").write_text("{}")
            (directory / "report.docx").write_bytes(b"office source")
        # The sandbox rendered the eval submission; the reference carries its PDF or not.
        renders = [eval_dir / "report.docx.pdf"] + ([ref_dir / "report.pdf"] if reference_has_pdf else [])
        for render in renders:
            document = fitz.open()
            document.new_page().insert_text((72, 72), "render")
            document.save(render)
            document.close()
        host_convert = AsyncMock(return_value=(0, 0, []))
        monkeypatch.setattr("resources_servers.gdpval.preconvert.preconvert_dir_async", host_convert)
        with patch("resources_servers.gdpval.setup_libreoffice.ensure_libreoffice", return_value=True):
            server = _server(
                reward_mode="comparison",
                reference_deliverables_dir=str(ref_root),
                preconvert_office_to_pdf=True,
                sandbox_libreoffice_command=["libreoffice"],
                persist_deliverables_dir=str(tmp_path / "persist"),
                strict_comparison_trials=strict,
            )
        client = MagicMock()
        client.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(content="BOXED[B]"))]
        monkeypatch.setattr("resources_servers.gdpval.app.get_server_url", lambda _: "http://localhost:9999")
        monkeypatch.setattr("openai.OpenAI", lambda **_: client)

        response = await server.verify(_NO_SESSION, _verify_request(deliverables_dir=str(eval_dir)))

        host_convert.assert_not_called()
        if reference_has_pdf:
            assert response.judge_response["total_judged"] == 4
        else:
            # Judging would have shown the judge an empty reference.
            client.chat.completions.create.assert_not_called()
            assert response.judge_response == {
                "error": "reference_unrendered",
                "unrendered": [str(ref_dir / "report.docx")],
            }
            dumped = response.model_dump()
            assert (dumped["_ng_failure_class"], dumped["_ng_failure_terminal"]) == ("reference_unrendered", True)
            assert dumped["failure_reason"] == "Reference Office files without a PDF for task task-1 from: reference"

    @pytest.mark.asyncio
    async def test_verify_rubric_renders_office_with_configured_command(self, tmp_path, monkeypatch) -> None:
        from docx import Document

        converter = tmp_path / "bin" / "lo-wrapper"
        converter.parent.mkdir()
        converter.write_text(
            "#!/bin/sh\nPATH=/usr/bin:/bin\n"
            '[ "$1" = "--version" ] && exit 0\n'
            "while [ $# -gt 2 ]; do shift; done\n"
            'base=$(basename "$2"); printf "%%PDF-1.4 configured render" > "$1/${base%.*}.pdf"\n'
        )
        converter.chmod(0o755)
        deliverables = tmp_path / "deliverables"
        deliverables.mkdir()
        document = Document()
        document.add_paragraph("Quarterly throughput rose 12 percent.")
        document.save(deliverables / "report.docx")
        empty = tmp_path / "empty-path"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))
        with patch("resources_servers.gdpval.setup_libreoffice.ensure_libreoffice", return_value=True):
            server = _server(reward_mode="rubric", libreoffice_command=[str(converter)])
        captured: dict = {}

        async def fake_visual(**kwargs):
            captured.update(kwargs)
            return 1.0, {"overall_score": 1.0}

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverables_dir=str(deliverables))
        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric_visual", side_effect=fake_visual),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            await server.verify(_NO_SESSION, body)

        blocks = json.dumps(captured["deliverable_content_blocks"])
        assert base64.b64encode(b"%PDF-1.4 configured render").decode() in blocks
        assert "text fallback" not in blocks

    def test_comparison_passes_when_libreoffice_available(self) -> None:
        with patch("resources_servers.gdpval.setup_libreoffice.ensure_libreoffice", return_value=True):
            _server(
                reward_mode="comparison",
                reference_deliverables_dir="/tmp/fork-deliverables",
                preconvert_office_to_pdf=True,
            )

    @pytest.mark.asyncio
    async def test_verify_rubric_no_rubric_returns_zero(self) -> None:
        server = _server(reward_mode="rubric")
        body = _verify_request(rubric_json=None, rubric_pretty="")
        resp = await server.verify(_NO_SESSION, body)
        assert resp.reward == 0.0
        assert resp.verify_mode == "rubric"
        assert resp.judge_response == {"scoring_error": "missing_rubric"}
        dumped = resp.model_dump()
        assert dumped["_ng_failure_class"] == "missing_rubric"
        assert dumped["_ng_failure_terminal"] is True
        assert (dumped["failure_kind"], dumped["mask_sample"]) == ("gdpval:missing_rubric", True)

    @pytest.mark.asyncio
    async def test_verify_rubric_with_canned_judge(self) -> None:
        server = _server(reward_mode="rubric")

        canned_result = {"overall_score": 0.7, "criteria_scores": [{"score": 0.7}]}

        async def fake_score_with_rubric(**_kwargs):
            return 0.7, canned_result

        body = _verify_request(
            rubric_json=[{"criterion": "clarity", "score": 1}],
            deliverable_text="Deliverable body text.",
        )

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=fake_score_with_rubric),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            resp = await server.verify(_NO_SESSION, body)

        assert resp.reward == 0.7
        assert resp.verify_mode == "rubric"
        assert "_ng_failure_class" not in resp.model_dump()
        assert resp.judge_response == canned_result

    @pytest.mark.asyncio
    async def test_verify_rubric_without_a_usable_judgement_is_a_judge_failure(self) -> None:
        server = _server(reward_mode="rubric")

        async def fake_score_with_rubric(**_kwargs):
            return 0.0, {SCORING_ERROR_KEY: "no_valid_scores"}

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverable_text="Text.")

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=fake_score_with_rubric),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            dumped = (await server.verify(_NO_SESSION, body)).model_dump()

        assert dumped["_ng_failure_class"] == "judge_failed"
        assert "_ng_failure_terminal" not in dumped
        assert (dumped["failure_kind"], dumped["mask_sample"]) == ("judge_failed", True)

    @pytest.mark.asyncio
    async def test_verify_rubric_permanent_judge_error_is_terminal(self) -> None:
        server = _server(reward_mode="rubric")
        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverable_text="Text.")
        error = RuntimeError("Error code: 413 - request entity too large")

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=error),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            dumped = (await server.verify(_NO_SESSION, body)).model_dump()

        assert dumped["_ng_failure_class"] == "permanent_judge_error"
        assert dumped["_ng_failure_terminal"] is True
        assert (dumped["failure_kind"], dumped["mask_sample"]) == ("gdpval:permanent_judge_error", True)

    @pytest.mark.asyncio
    async def test_verify_rubric_other_judge_errors_stay_retryable(self) -> None:
        server = _server(reward_mode="rubric")
        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverable_text="Text.")

        with (
            patch(
                "resources_servers.gdpval.scoring.score_with_rubric",
                side_effect=RuntimeError("500 Internal Server Error"),
            ),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            with pytest.raises(RuntimeError, match="500 Internal Server Error"):
                await server.verify(_NO_SESSION, body)

    @pytest.mark.asyncio
    async def test_verify_rubric_passes_create_overrides_through(self) -> None:
        """``judge_responses_create_params_overrides`` must reach the scoring fn.

        With no ``judge_panel`` the server resolves a single judge from
        ``judge_model_server`` + the legacy overrides: ``model`` and ``api_key``
        become the judge's own fields; everything else (``max_tokens``,
        ``temperature``, …) is its ``create_overrides``, merged into
        ``client.chat.completions.create``.
        """
        server = _server(
            reward_mode="rubric",
            judge_responses_create_params_overrides={
                "model": "custom-judge",
                "api_key": "sk-custom",  # pragma: allowlist secret
                "max_tokens": 16384,
                "temperature": 0.0,
            },
        )

        captured: dict = {}

        async def fake_score_with_rubric(**kwargs):
            captured.update(kwargs)
            return 0.5, {"overall_score": 0.5}

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}])

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=fake_score_with_rubric),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            await server.verify(_NO_SESSION, body)

        judges = captured["judges"]
        assert len(judges) == 1
        judge = judges[0]
        assert judge.model == "custom-judge"
        assert judge.api_key == "sk-custom"  # pragma: allowlist secret
        assert judge.base_url == "http://localhost:9999/v1"
        assert judge.create_overrides == {"max_tokens": 16384, "temperature": 0.0}

    @pytest.mark.asyncio
    async def test_verify_rubric_samples_from_judge_panel(self) -> None:
        """A configured ``judge_panel`` reaches the scoring fn as multiple judges.

        Each member resolves to its own model + reasoning knobs; members without
        an explicit ``model_server`` share the server-level ``judge_model_server``
        proxy (same base_url).
        """
        server = _server(
            reward_mode="rubric",
            judge_panel=[
                {
                    "name": "gpt-5.5",
                    "model": "openai/gpt-5.5",
                    "create_params_overrides": {"reasoning_effort": "medium"},
                },
                {"name": "gemini-3.1-pro", "model": "gcp/google/gemini-3.1-pro-preview"},
                {"name": "claude-opus-4.8", "model": "anthropic/claude-opus-4.8", "weight": 2.0},
            ],
        )

        captured: dict = {}

        async def fake_score_with_rubric(**kwargs):
            captured.update(kwargs)
            return 0.5, {"overall_score": 0.5}

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}])

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=fake_score_with_rubric),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            await server.verify(_NO_SESSION, body)

        judges = captured["judges"]
        assert [j.name for j in judges] == ["gpt-5.5", "gemini-3.1-pro", "claude-opus-4.8"]
        assert [j.model for j in judges] == [
            "openai/gpt-5.5",
            "gcp/google/gemini-3.1-pro-preview",
            "anthropic/claude-opus-4.8",
        ]
        assert judges[0].create_overrides == {"reasoning_effort": "medium"}
        assert judges[2].weight == 2.0
        # All share the single proxy base_url.
        assert {j.base_url for j in judges} == {"http://localhost:9999/v1"}
        # A seeded rng is threaded through for reproducible sampling.
        assert captured["rng"] is not None

    @pytest.mark.asyncio
    async def test_verify_rubric_routes_audio_video_to_capable_judge(self, tmp_path) -> None:
        """Rubric mode routes a task with audio/video deliverables to the
        AV-capable panel member(s) before scoring."""
        deliv = tmp_path / "task_task-1" / "repeat_0"
        deliv.mkdir(parents=True)
        (deliv / "narration.mp3").write_bytes(b"\x00")

        server = _server(
            reward_mode="rubric",
            judge_panel=[
                {"name": "gpt-5.5", "model": "openai/gpt-5.5"},
                {
                    "name": "gemini-3.1-pro",
                    "model": "gcp/google/gemini",
                    "handles_audio": True,
                    "handles_video": True,
                },
            ],
        )

        captured: dict = {}

        async def fake_score_with_rubric(**kwargs):
            captured.update(kwargs)
            return 0.5, {"overall_score": 0.5}

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverables_dir=str(deliv))

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=fake_score_with_rubric),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            # Avoid pulling in real file-reader conversion for the .mp3 stub.
            patch("resources_servers.gdpval.file_reader.read_deliverable_files", return_value=""),
            patch(
                "resources_servers.gdpval.file_reader.convert_deliverables_to_content_blocks",
                return_value=[],
            ),
        ):
            await server.verify(_NO_SESSION, body)

        assert [j.name for j in captured["judges"]] == ["gemini-3.1-pro"]

    @pytest.mark.asyncio
    async def test_verify_rubric_video_no_capable_judge_errors(self, tmp_path) -> None:
        """A VIDEO task with NO video-capable judge raises when
        on_missing_av_judge='error' rather than silently grading video-blind."""
        deliv = tmp_path / "task_task-1" / "repeat_0"
        deliv.mkdir(parents=True)
        (deliv / "demo.mp4").write_bytes(b"\x00")

        server = _server(
            reward_mode="rubric",
            on_missing_av_judge="error",
            judge_panel=[
                {"name": "gpt-5.5", "model": "openai/gpt-5.5"},
                {"name": "claude-opus-4.8", "model": "anthropic/claude"},
            ],
        )
        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverables_dir=str(deliv))

        with (
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            pytest.raises(ValueError, match="no configured judge can read video"),
        ):
            await server.verify(_NO_SESSION, body)

    @pytest.mark.asyncio
    async def test_verify_rubric_video_no_capable_judge_warn_falls_back(self, tmp_path) -> None:
        """With on_missing_av_judge='warn' (default) a VIDEO task still grades with
        the full (video-blind) panel instead of raising."""
        deliv = tmp_path / "task_task-1" / "repeat_0"
        deliv.mkdir(parents=True)
        (deliv / "demo.mp4").write_bytes(b"\x00")

        server = _server(
            reward_mode="rubric",
            judge_panel=[{"name": "gpt-5.5", "model": "openai/gpt-5.5"}],
        )

        captured: dict = {}

        async def fake_score_with_rubric(**kwargs):
            captured.update(kwargs)
            return 0.5, {"overall_score": 0.5}

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverables_dir=str(deliv))

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=fake_score_with_rubric),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.file_reader.read_deliverable_files", return_value=""),
            patch(
                "resources_servers.gdpval.file_reader.convert_deliverables_to_content_blocks",
                return_value=[],
            ),
        ):
            await server.verify(_NO_SESSION, body)

        assert [j.name for j in captured["judges"]] == ["gpt-5.5"]

    @pytest.mark.asyncio
    async def test_verify_rubric_audio_no_capable_judge_warns_but_grades(self, tmp_path) -> None:
        """AUDIO is always best-effort: even with on_missing_av_judge='error', an
        audio task with no audio-capable judge does NOT raise — audio is dropped
        with a warning and the rest of the deliverable is still graded."""
        deliv = tmp_path / "task_task-1" / "repeat_0"
        deliv.mkdir(parents=True)
        (deliv / "narration.mp3").write_bytes(b"\x00")

        server = _server(
            reward_mode="rubric",
            on_missing_av_judge="error",  # audio ignores this; only video is guarded
            judge_panel=[{"name": "gpt-5.5", "model": "openai/gpt-5.5"}],
        )

        captured: dict = {}

        async def fake_score_with_rubric(**kwargs):
            captured.update(kwargs)
            return 0.5, {"overall_score": 0.5}

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}], deliverables_dir=str(deliv))

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric", side_effect=fake_score_with_rubric),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.file_reader.read_deliverable_files", return_value=""),
            patch(
                "resources_servers.gdpval.file_reader.convert_deliverables_to_content_blocks",
                return_value=[],
            ),
        ):
            await server.verify(_NO_SESSION, body)

        assert [j.name for j in captured["judges"]] == ["gpt-5.5"]

    @pytest.mark.asyncio
    async def test_verify_comparison_missing_reference(self, tmp_path) -> None:
        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(tmp_path / "no-such-dir"),
        )
        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}])
        resp = await server.verify(_NO_SESSION, body)
        assert resp.reward == 0.0
        assert resp.verify_mode == "comparison"
        assert resp.judge_response == {"error": "reference_missing"}
        # Stamped as a failure, not returned as a zero-reward success:
        # a success row carrying no battle evidence is rejected outright by the
        # non-final-stage coverage gate, which no policy setting can relax.
        dumped = resp.model_dump()
        assert dumped["_ng_failure_class"] == "reference_missing"
        assert dumped["_ng_failure_terminal"] is True
        assert (dumped["failure_kind"], dumped["mask_sample"]) == ("gdpval:reference_missing", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("from_eval", [None, False, True])
    @pytest.mark.parametrize("has_inputs", [False, True])
    @pytest.mark.parametrize("media_mode", ["native_pdf", "images_and_text"])
    async def test_verify_comparison_prepared_benchmark_inputs(
        self, tmp_path, monkeypatch, from_eval, has_inputs, media_mode
    ) -> None:
        from resources_servers.gdpval import comparison

        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        ref_root = tmp_path / "ref"
        ref_dir = ref_root / "task_task-1" / "repeat_0"
        for directory, text in ((eval_dir, "candidate model output"), (ref_dir, "reference model output")):
            directory.mkdir(parents=True)
            (directory / "finish_params.json").write_text("{}")
            (directory / "submission.txt").write_text(text)
        if has_inputs:
            for directory in (eval_dir, ref_dir):
                (directory / "reference_files" / "asset").mkdir(parents=True)
            original = ref_dir / "reference_files" / "asset" / "clip.mp4"
            original.write_bytes(b"x" * 4097)
            prepared = eval_dir / "reference_files" / "asset" / "clip.mp4.mp4"
            prepared.write_bytes(b"prepared video")
            (prepared.parent / "notes.txt").write_text("original benchmark input notes")
        monkeypatch.setattr(comparison, "MAX_FILE_BYTES_FOR_JUDGE", 4096)
        extra = {} if from_eval is None else {"judge_reference_files_from_eval": from_eval}
        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            # Nested task inputs reach the judges by default.
            strict_comparison_trials=True,
            judge_panel=[{"name": "video", "handles_video": True, "media_mode": media_mode}],
            **extra,
        )
        client = MagicMock()
        client.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(content="BOXED[B]"))]
        monkeypatch.setattr("resources_servers.gdpval.app.get_server_url", lambda _: "http://localhost:9999")
        monkeypatch.setattr("openai.OpenAI", lambda **_: client)

        response = await server.verify(_NO_SESSION, _verify_request(deliverables_dir=str(eval_dir)))

        if has_inputs and not from_eval:
            assert response.model_dump()["_ng_failure_class"] == "transport_ineligible"
            assert response.model_dump()["_ng_failure_terminal"] is True
            client.chat.completions.create.assert_not_called()
            return
        assert response.judge_response["total_judged"] == 4
        assert response.judge_response["total_invalid"] == 0
        assert client.chat.completions.create.call_count == 4
        for call in client.chat.completions.create.call_args_list:
            content = call.kwargs["messages"][0]["content"]
            start = content.index({"type": "text", "text": comparison.REFERENCES_OPEN}) + 1
            end = content.index({"type": "text", "text": comparison.REFERENCES_CLOSE})
            inputs = content[start:end]
            if has_inputs:
                encoded_inputs = json.dumps(inputs)
                assert "original benchmark input notes" in encoded_inputs
                assert base64.b64encode(b"prepared video").decode() in encoded_inputs
                assert "asset/clip.mp4.mp4" in encoded_inputs
            else:
                assert inputs == [{"type": "text", "text": "None"}]
            assert "model output" not in json.dumps(inputs)
            prompt = json.dumps(content)
            assert "candidate model output" in prompt
            assert "reference model output" in prompt
            assert "attachment omitted" not in prompt
            assert "oversize:" not in prompt

    @pytest.mark.asyncio
    async def test_verify_comparison_iterates_all_ref_repeats(self, tmp_path) -> None:
        """Each eval rollout is judged against every reference repeat and the
        raw vote counts are summed — not just one matchup against repeat_0."""
        ref_root = tmp_path / "ref"
        task_dir = ref_root / "task_task-1"
        for i in range(3):
            r = task_dir / f"repeat_{i}"
            r.mkdir(parents=True)
            (r / "finish_params.json").write_text("{}")
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")

        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            preconvert_office_to_pdf=False,
            num_comparison_trials=4,
        )

        seen_ref_dirs: list[str] = []

        def fake_run_trials(*, submission_a, **_kwargs):
            # ``build_file_section`` includes a ``"role": "user"`` text block
            # whose text is "Submission:\n" followed by the dir contents — we
            # just need to record which ref dir was passed.
            seen_ref_dirs.append(str(submission_a))
            # 3 eval wins (B), 1 ref win (A), 0 ties per ref repeat.
            return {
                "winner": "[[B]]",
                "win_count_a": 1,
                "win_count_b": 3,
                "tie_count": 0,
                "task_count": 4,
            }

        body = _verify_request(deliverables_dir=str(eval_dir))

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()) as openai_ctor,
        ):
            resp = await server.verify(_NO_SESSION, body)

        # All three reference repeats must be judged.
        assert len(seen_ref_dirs) == 3
        # Vote totals: 3 ref repeats × (3 wins, 1 loss, 0 ties).
        assert resp.total_wins == 9
        assert resp.total_losses == 3
        assert resp.total_ties == 0
        assert resp.reward == 1.0
        assert resp.win is True
        assert resp.judge_response["ref_repeat_count"] == 3
        assert len(resp.judge_response["per_ref_repeat"]) == 3
        assert openai_ctor.call_args.kwargs["max_retries"] == 0

    @pytest.mark.asyncio
    async def test_verify_comparison_flat_layout_back_compat(self, tmp_path) -> None:
        """Old ``task_<id>/`` flat reference layouts still work — one matchup."""
        ref_root = tmp_path / "ref"
        task_dir = ref_root / "task_task-1"
        task_dir.mkdir(parents=True)
        (task_dir / "finish_params.json").write_text("{}")
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")

        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            preconvert_office_to_pdf=False,
            num_comparison_trials=4,
        )

        call_count = {"n": 0}

        def fake_run_trials(**_kwargs):
            call_count["n"] += 1
            return {
                "winner": "[[A]]",
                "win_count_a": 4,
                "win_count_b": 0,
                "tie_count": 0,
                "task_count": 4,
            }

        body = _verify_request(deliverables_dir=str(eval_dir))

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, body)

        assert call_count["n"] == 1
        assert resp.total_wins == 0
        assert resp.total_losses == 4
        assert resp.reward == 0.0
        assert resp.loss is True

    @pytest.mark.asyncio
    async def test_persist_raw_judge_responses_comparison(self, tmp_path) -> None:
        """When persist_raw_judge_responses=True, raw judge text per trial flows
        through ``run_trials`` and lands on ``per_ref_repeat[i].raw_responses``."""
        ref_root = tmp_path / "ref"
        task_dir = ref_root / "task_task-1" / "repeat_0"
        task_dir.mkdir(parents=True)
        (task_dir / "finish_params.json").write_text("{}")
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")

        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            preconvert_office_to_pdf=False,
            num_comparison_trials=2,
            persist_raw_judge_responses=True,
        )

        captured_kwargs: dict = {}
        canned_raw = ["Trial 0 verdict: BOXED[B]", "Trial 1 (swapped) verdict: BOXED[A]"]

        def fake_run_trials(**kwargs):
            captured_kwargs.update(kwargs)
            return {
                "winner": "[[B]]",
                "win_count_a": 1,
                "win_count_b": 1,
                "tie_count": 0,
                "task_count": 2,
                "raw_responses": canned_raw,
            }

        body = _verify_request(deliverables_dir=str(eval_dir))

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, body)

        assert captured_kwargs["return_raw_responses"] is True
        assert resp.judge_response["per_ref_repeat"][0]["raw_responses"] == canned_raw

    @pytest.mark.asyncio
    async def test_verify_comparison_panel_metadata_and_per_judge(self, tmp_path) -> None:
        """Comparison mode passes the resolved panel to ``run_trials`` and folds
        each matchup's ``per_judge`` counts into eval-perspective panel totals,
        surfacing ``judge_panel`` + ``per_judge`` on the response, and sums each
        judge's token usage with its estimated cost when the member has prices."""
        ref_root = tmp_path / "ref"
        task_dir = ref_root / "task_task-1"
        for i in range(2):
            r = task_dir / f"repeat_{i}"
            r.mkdir(parents=True)
            (r / "finish_params.json").write_text("{}")
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")

        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            preconvert_office_to_pdf=False,
            num_comparison_trials=2,
            judge_panel=[
                {
                    "name": "gpt-5.5",
                    "model": "openai/gpt-5.5",
                    "input_usd_per_mtok": 5.0,
                    "cached_input_usd_per_mtok": 0.5,
                    "output_usd_per_mtok": 30.0,
                },
                {"name": "gemini-3.1-pro", "model": "gcp/google/gemini-3.1-pro-preview"},
            ],
        )

        captured: dict = {}
        billed = {
            "gpt-5.5": {
                "calls": 2,
                "input_tokens": 1000,
                "cached_input_tokens": 200,
                "output_tokens": 100,
                "reasoning_tokens": 50,
                "token_usage_calls": 2,
                "reported_cost_calls": 0,
                "reported_cost_usd": 0.0,
            },
            "gemini-3.1-pro": {
                "calls": 1,
                "input_tokens": 500,
                "cached_input_tokens": 0,
                "output_tokens": 40,
                "reasoning_tokens": 0,
                "token_usage_calls": 1,
                "reported_cost_calls": 1,
                "reported_cost_usd": 0.25,
            },
        }

        def fake_run_trials(**kwargs):
            captured.update(kwargs)
            for name, usage in billed.items():
                merge_usage(kwargs["usage_by_judge"].setdefault(name, empty_usage()), usage)
            # eval (B) wins both trials; attribute one to each panel member.
            return {
                "winner": "[[B]]",
                "win_count_a": 0,
                "win_count_b": 2,
                "tie_count": 0,
                "task_count": 2,
                "invalid_count": 1,
                "per_judge": {
                    "gpt-5.5": {
                        "win_count_a": 0,
                        "win_count_b": 1,
                        "tie_count": 0,
                        "trials": 1,
                        "invalid_count": 1,
                    },
                    "gemini-3.1-pro": {
                        "win_count_a": 0,
                        "win_count_b": 1,
                        "tie_count": 0,
                        "trials": 1,
                        "invalid_count": 0,
                    },
                },
                "trial_judges": ["gpt-5.5", "gemini-3.1-pro"],
            }

        body = _verify_request(deliverables_dir=str(eval_dir))

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, body)

        # The panel (both members) is threaded into run_trials with a seeded rng.
        judges = captured["judges"]
        assert [j.name for j in judges] == ["gpt-5.5", "gemini-3.1-pro"]
        assert captured["rng"] is not None
        # Panel summary + pooled per-judge tally (over 2 ref repeats).
        assert [m["name"] for m in resp.judge_response["judge_panel"]] == ["gpt-5.5", "gemini-3.1-pro"]
        per_judge = resp.judge_response["per_judge"]
        assert per_judge["gpt-5.5"] == {"wins": 2, "losses": 0, "ties": 0, "trials": 2, "invalid_count": 2}
        assert per_judge["gemini-3.1-pro"] == {
            "wins": 2,
            "losses": 0,
            "ties": 0,
            "trials": 2,
            "invalid_count": 0,
        }
        assert resp.judge_response["total_invalid"] == 2
        assert resp.total_wins == 4
        assert resp.reward == 1.0
        assert resp.judge_response["av_routed"] is False
        # Usage is summed over both ref repeats; only gpt-5.5 has prices, so only it
        # (and not the total) carries an estimated cost.
        usage = resp.judge_response["judge_usage"]
        assert usage["per_judge"]["gpt-5.5"]["input_tokens"] == 2000
        assert usage["per_judge"]["gpt-5.5"]["estimated_cost_usd"] == pytest.approx(
            (1600 * 5.0 + 400 * 0.5 + 200 * 30.0) / 1_000_000
        )
        assert "estimated_cost_usd" not in usage["per_judge"]["gemini-3.1-pro"]
        assert usage["total"]["calls"] == 6
        assert usage["total"]["reported_cost_usd"] == pytest.approx(0.5)
        assert usage["total"]["reported_cost_calls"] == 2
        assert "estimated_cost_usd" not in usage["total"]

    @pytest.mark.asyncio
    async def test_verify_comparison_keeps_the_usage_of_a_failed_matchup(self, tmp_path) -> None:
        """A matchup whose responses were all invalid is dropped from the votes, but the API billed its
        responses: they stay in the rollout's judge usage and in the aggregate metrics."""
        ref_root = tmp_path / "ref"
        task_dir = ref_root / "task_task-1"
        for i in range(2):
            r = task_dir / f"repeat_{i}"
            r.mkdir(parents=True)
            (r / "finish_params.json").write_text("{}")
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")
        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            preconvert_office_to_pdf=False,
            num_comparison_trials=2,
        )
        matchups = iter(["all invalid", "judged"])

        def fake_run_trials(**kwargs):
            (judge,) = kwargs["judges"]
            billed = {**empty_usage(), "calls": 2, "input_tokens": 200, "token_usage_calls": 2}
            billed.update(reported_cost_calls=2, reported_cost_usd=0.2)
            merge_usage(kwargs["usage_by_judge"].setdefault(judge.name, empty_usage()), billed)
            if next(matchups) == "all invalid":
                raise ValueError("All 2 pairwise judge responses were invalid")
            return {
                "winner": "[[B]]",
                "win_count_a": 0,
                "win_count_b": 2,
                "tie_count": 0,
                "task_count": 2,
                "invalid_count": 0,
                "per_judge": {
                    judge.name: {"win_count_a": 0, "win_count_b": 2, "tie_count": 0, "trials": 2, "invalid_count": 0}
                },
                "trial_judges": [judge.name, judge.name],
            }

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, _verify_request(deliverables_dir=str(eval_dir)))

        # Only the judged repeat votes.
        assert (resp.total_wins, resp.judge_response["ref_repeat_count"]) == (2, 1)
        total = resp.judge_response["judge_usage"]["total"]
        assert (total["calls"], total["input_tokens"], total["reported_cost_calls"]) == (4, 400, 4)
        assert total["reported_cost_usd"] == pytest.approx(0.4)
        metrics = _judge_usage_metrics([resp.model_dump()])
        assert metrics["comparison/judge_usage/total/calls"] == 4
        assert metrics["comparison/judge_usage/total/reported_cost_usd"] == pytest.approx(0.4)

    @pytest.mark.asyncio
    async def test_verify_comparison_routes_audio_video_to_capable_judge(self, tmp_path) -> None:
        """A task with an audio/video file is graded only by the AV-capable panel
        member(s) — the whole comparison is routed to that judge subset."""
        ref_root = tmp_path / "ref"
        ref_dir = ref_root / "task_task-1" / "repeat_0"
        ref_dir.mkdir(parents=True)
        (ref_dir / "finish_params.json").write_text("{}")
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")
        # Eval deliverable contains a video file → AV routing kicks in.
        (eval_dir / "walkthrough.mp4").write_bytes(b"\x00")

        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir=str(ref_root),
            preconvert_office_to_pdf=False,
            num_comparison_trials=2,
            judge_panel=[
                {"name": "gpt-5.5", "model": "openai/gpt-5.5"},
                {
                    "name": "gemini-3.1-pro",
                    "model": "gcp/google/gemini",
                    "handles_audio": True,
                    "handles_video": True,
                },
                {"name": "claude-opus-4.8", "model": "anthropic/claude"},
            ],
        )

        captured: dict = {}

        def fake_run_trials(**kwargs):
            captured.update(kwargs)
            return {
                "winner": "[[B]]",
                "win_count_a": 0,
                "win_count_b": 2,
                "tie_count": 0,
                "task_count": 2,
                "per_judge": {"gemini-3.1-pro": {"win_count_a": 0, "win_count_b": 2, "tie_count": 0, "trials": 2}},
                "trial_judges": ["gemini-3.1-pro", "gemini-3.1-pro"],
            }

        body = _verify_request(deliverables_dir=str(eval_dir))

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, body)

        # Only the AV-capable member is passed to run_trials and recorded.
        assert [j.name for j in captured["judges"]] == ["gemini-3.1-pro"]
        assert resp.judge_response["av_routed"] is True
        assert [m["name"] for m in resp.judge_response["judge_panel"]] == ["gemini-3.1-pro"]

    @pytest.mark.asyncio
    async def test_persist_raw_judge_responses_rubric(self) -> None:
        """When persist_raw_judge_responses=True, the structured-rubric scorer
        gets ``include_raw_responses=True`` and the resulting metadata reaches
        ``judge_response``."""
        server = _server(reward_mode="rubric", rubric_scoring_mode="structured", persist_raw_judge_responses=True)

        captured_kwargs: dict = {}

        async def fake_score_structured(**kwargs):
            captured_kwargs.update(kwargs)
            return 0.7, {
                "scoring_method": "structured_rubric",
                "raw_responses": ["FINAL_SCORE[7]\nMAX_POSSIBLE_SCORE[10]"],
            }

        body = _verify_request(rubric_json=[{"criterion": "clarity", "score": 1}])

        with (
            patch("resources_servers.gdpval.scoring.score_with_rubric_structured", side_effect=fake_score_structured),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
        ):
            resp = await server.verify(_NO_SESSION, body)

        assert captured_kwargs["include_raw_responses"] is True
        assert resp.judge_response["raw_responses"] == ["FINAL_SCORE[7]\nMAX_POSSIBLE_SCORE[10]"]

    def test_aggregate_metrics_comparison_elo(self) -> None:
        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir="/tmp/fork-deliverables",
            reference_elo=1000.0,
        )

        def _row(task_idx, reward, win, loss, tie):
            return {
                "_ng_task_index": task_idx,
                "_ng_rollout_index": 0,
                "reward": reward,
                "win": win,
                "loss": loss,
                "tie": tie,
                "response": {},
            }

        responses = (
            [_row(i, 1.0, True, False, False) for i in range(7)]
            + [_row(7 + i, 0.0, False, True, False) for i in range(2)]
            + [_row(9, 0.5, False, False, True)]
        )
        import asyncio as _asyncio

        body = AggregateMetricsRequest(verify_responses=responses)
        result = _asyncio.run(server.aggregate_metrics(body))
        assert result.agent_metrics["comparison/wins"] == 7
        assert result.agent_metrics["comparison/losses"] == 2
        assert result.agent_metrics["comparison/ties"] == 1
        assert result.agent_metrics["comparison/judged"] == 10
        assert abs(result.agent_metrics["comparison/win_rate"] - 0.75) < 1e-6
        # win_rate=0.75 → ELO = 1000 - 400 * (log10(0.25) - log10(0.75)) ≈ 1190.85
        assert 1180 < result.agent_metrics["comparison/eval_elo"] < 1200

    def test_aggregate_metrics_uses_raw_vote_counts(self) -> None:
        """When verify responses carry ``total_wins``/``total_losses``/
        ``total_ties`` (multi-ref-repeat path), they're summed as raw judge
        votes rather than treated as one matchup each."""
        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_deliverables_dir="/tmp/fork-deliverables",
            reference_elo=1000.0,
        )
        # Two verify responses, each representing one eval_repeat × 3 ref
        # repeats × 4 trials = 12 judge votes.
        responses = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "reward": 1.0,
                "win": True,
                "loss": False,
                "tie": False,
                "total_wins": 9,
                "total_losses": 2,
                "total_ties": 1,
                "response": {},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "reward": 0.0,
                "win": False,
                "loss": True,
                "tie": False,
                "total_wins": 3,
                "total_losses": 8,
                "total_ties": 1,
                "response": {},
            },
        ]
        import asyncio as _asyncio

        body = AggregateMetricsRequest(verify_responses=responses)
        result = _asyncio.run(server.aggregate_metrics(body))
        assert result.agent_metrics["comparison/wins"] == 12
        assert result.agent_metrics["comparison/losses"] == 10
        assert result.agent_metrics["comparison/ties"] == 2
        assert result.agent_metrics["comparison/judged"] == 24
        # win_rate = (12 + 0.5*2) / 24 = 13/24 ≈ 0.5417
        assert abs(result.agent_metrics["comparison/win_rate"] - (13.0 / 24.0)) < 1e-6


class TestMleElo:
    def test_single_reference_matches_closed_form(self) -> None:
        """For one reference the anchored MLE reduces exactly to ``calculate_elo``."""
        from resources_servers.gdpval.comparison import calculate_elo, calculate_mle_elo

        # 7 wins, 2 losses, 1 tie vs a single reference at ELO 1000 → win_rate 0.75.
        closed_elo, closed_norm = calculate_elo(0.75, 1000.0)
        mle = calculate_mle_elo([(1000.0, 7, 2, 1)])
        assert mle is not None
        mle_elo, mle_norm = mle
        assert abs(mle_elo - closed_elo) < 0.5
        assert abs(mle_norm - closed_norm) < 1e-3

    def test_two_references_fits_midpoint(self) -> None:
        """50% win rate vs two references at 1000 and 1400 ⇒ eval ELO ≈ 1200."""
        from resources_servers.gdpval.comparison import calculate_mle_elo

        mle = calculate_mle_elo([(1000.0, 5, 5, 0), (1400.0, 5, 5, 0)])
        assert mle is not None
        eval_elo, _ = mle
        assert abs(eval_elo - 1200.0) < 1.0

    def test_stronger_eval_gets_higher_rating(self) -> None:
        from resources_servers.gdpval.comparison import calculate_mle_elo

        weak = calculate_mle_elo([(1200.0, 2, 8, 0)])
        strong = calculate_mle_elo([(1200.0, 8, 2, 0)])
        assert weak is not None and strong is not None
        assert strong[0] > 1200.0 > weak[0]

    def test_degenerate_all_wins_is_finite_and_high(self) -> None:
        from resources_servers.gdpval.comparison import calculate_mle_elo

        mle = calculate_mle_elo([(1000.0, 10, 0, 0), (1100.0, 10, 0, 0)])
        assert mle is not None
        eval_elo, _ = mle
        import math as _math

        assert _math.isfinite(eval_elo)
        assert eval_elo > 1100.0

    def test_no_games_returns_none(self) -> None:
        from resources_servers.gdpval.comparison import calculate_mle_elo

        assert calculate_mle_elo([]) is None
        assert calculate_mle_elo([(1000.0, 0, 0, 0)]) is None


class TestMultiReference:
    @pytest.mark.asyncio
    async def test_verify_judges_every_reference_model(self, tmp_path) -> None:
        """Each eval rollout is judged against every configured reference model,
        and per-reference vote tallies are recorded on the response."""
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")

        ref_roots = {}
        for ref_id in ("kimi", "gpt5"):
            root = tmp_path / ref_id
            td = root / "task_task-1"
            td.mkdir(parents=True)
            (td / "finish_params.json").write_text("{}")
            ref_roots[ref_id] = root

        server = _server(
            reward_mode="comparison",
            reference_models={
                "kimi": {"deliverables_dir": str(ref_roots["kimi"]), "elo": 1290.0},
                "gpt5": {"deliverables_dir": str(ref_roots["gpt5"]), "elo": 1320.0},
            },
            preconvert_office_to_pdf=False,
            num_comparison_trials=4,
        )

        def fake_run_trials(**_kwargs):
            # 3 eval wins (B), 1 ref win (A) per matchup.
            return {
                "winner": "[[B]]",
                "win_count_a": 1,
                "win_count_b": 3,
                "tie_count": 0,
                "task_count": 4,
            }

        body = _verify_request(deliverables_dir=str(eval_dir))

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, body)

        assert set(resp.per_reference) == {"kimi", "gpt5"}
        assert resp.per_reference["kimi"] == {
            "wins": 3,
            "losses": 1,
            "ties": 0,
            "reference_elo": 1290.0,
            "ref_repeat_count": 1,
        }
        assert resp.per_reference["gpt5"]["reference_elo"] == 1320.0
        # Totals are pooled across both references.
        assert resp.total_wins == 6
        assert resp.total_losses == 2
        assert resp.judge_response["reference_count"] == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested", [None, ["gpt5", "nonexistent"]])
    async def test_reference_ids_filter_judges_subset(self, tmp_path, requested) -> None:
        """``reference_ids`` on the verify request restricts judging to the named
        references; an unknown id is skipped and listed."""
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")

        ref_roots = {}
        for ref_id in ("kimi", "gpt5"):
            root = tmp_path / ref_id
            td = root / "task_task-1"
            td.mkdir(parents=True)
            (td / "finish_params.json").write_text("{}")
            ref_roots[ref_id] = root

        server = _server(
            reward_mode="comparison",
            reference_models={
                "kimi": {"deliverables_dir": str(ref_roots["kimi"]), "elo": 1290.0},
                "gpt5": {"deliverables_dir": str(ref_roots["gpt5"]), "elo": 1320.0},
            },
            preconvert_office_to_pdf=False,
            num_comparison_trials=4,
        )

        def fake_run_trials(**_kwargs):
            return {"winner": "[[B]]", "win_count_a": 1, "win_count_b": 3, "tie_count": 0, "task_count": 4}

        server.config.default_reference_ids = ["kimi"]
        body = _verify_request(deliverables_dir=str(eval_dir), reference_ids=requested)

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fake_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, body)

        assert set(resp.per_reference) == ({"kimi"} if requested is None else {"gpt5"})
        assert set(resp.judge_response["ref_errors"]) == (set() if requested is None else {"nonexistent"})
        assert resp.total_wins == 3
        assert resp.total_losses == 1
        assert resp.judge_response["reference_count"] == 1

    @pytest.mark.asyncio
    async def test_reference_ids_empty_yields_no_references(self, tmp_path) -> None:
        """An empty ``reference_ids`` list judges against nothing → reference_missing."""
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")
        root = tmp_path / "kimi"
        (root / "task_task-1").mkdir(parents=True)
        (root / "task_task-1" / "finish_params.json").write_text("{}")

        server = _server(
            reward_mode="comparison",
            reference_models={"kimi": {"deliverables_dir": str(root), "elo": 1290.0}},
            preconvert_office_to_pdf=False,
        )
        body = _verify_request(deliverables_dir=str(eval_dir), reference_ids=[])

        with patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"):
            resp = await server.verify(_NO_SESSION, body)

        assert resp.reward == 0.0
        assert resp.judge_response == {"error": "reference_missing"}
        dumped = resp.model_dump()
        assert dumped["_ng_failure_class"] == "reference_missing"
        assert dumped["_ng_failure_terminal"] is True
        assert (dumped["failure_kind"], dumped["mask_sample"]) == ("gdpval:reference_missing", True)

    @staticmethod
    def _two_ref_server_and_body(tmp_path):
        eval_dir = tmp_path / "eval" / "task_task-1" / "repeat_0"
        eval_dir.mkdir(parents=True)
        (eval_dir / "finish_params.json").write_text("{}")
        ref_roots = {}
        for ref_id in ("kimi", "gpt5"):
            root = tmp_path / ref_id
            td = root / "task_task-1"
            td.mkdir(parents=True)
            (td / "finish_params.json").write_text("{}")
            ref_roots[ref_id] = root
        server = _server(
            reward_mode="comparison",
            reference_models={
                "kimi": {"deliverables_dir": str(ref_roots["kimi"]), "elo": 1284.0},
                "gpt5": {"deliverables_dir": str(ref_roots["gpt5"]), "elo": 1320.0},
            },
            preconvert_office_to_pdf=False,
            num_comparison_trials=4,
        )
        return server, _verify_request(deliverables_dir=str(eval_dir))

    @pytest.mark.asyncio
    async def test_verify_skips_failed_reference_keeps_others(self, tmp_path) -> None:
        """A judge failure on one reference is isolated: that reference is
        skipped (recorded under ``ref_errors``) while the others still score."""
        server, body = self._two_ref_server_and_body(tmp_path)

        calls = {"n": 0}

        def flaky_run_trials(**_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                # First matchup (kimi) blows up the way a judge timeout would.
                raise RuntimeError("openai.APITimeoutError: Request timed out.")
            return {
                "winner": "[[B]]",
                "win_count_a": 1,
                "win_count_b": 3,
                "tie_count": 0,
                "task_count": 4,
            }

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=flaky_run_trials),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            resp = await server.verify(_NO_SESSION, body)

        # Only the surviving reference contributes votes.
        assert set(resp.per_reference) == {"gpt5"}
        assert resp.total_wins == 3
        assert resp.total_losses == 1
        assert resp.reward == 1.0
        # The failed reference is recorded but does not abort the rollout.
        assert "kimi" in resp.judge_response["ref_errors"]
        assert resp.judge_response["reference_count"] == 1

    @pytest.mark.asyncio
    async def test_verify_all_references_fail_raises(self, tmp_path) -> None:
        """When every matchup fails the rollout is genuinely unjudgeable and
        verify raises a judge_failed event rather than faking a reward."""
        server, body = self._two_ref_server_and_body(tmp_path)

        def always_fail(**_kwargs):
            raise RuntimeError("500 Internal Server Error")

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=always_fail),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            with pytest.raises(NgFailureEvent, match="all .* judge matchup") as raised:
                await server.verify(_NO_SESSION, body)
        assert raised.value.failure_kind == JUDGE_FAILED

    @pytest.mark.asyncio
    async def test_a_judge_outage_is_a_masked_judge_failed_row_that_keeps_the_answer(self, tmp_path) -> None:
        """Through the failsafe every verify call runs under, the row is typed and masked, so recovery grades
        the saved answer again instead of an HTTP 500 that reruns the whole episode."""
        server, body = self._two_ref_server_and_body(tmp_path)

        def timed_out(**_kwargs):
            raise TimeoutError("Request timed out.")

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=timed_out),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            reply = await judge_failsafe(server.verify)(_NO_SESSION, body=body)

        row = json.loads(reply.body)
        assert reply.status_code == 200
        assert (row["_ng_failure_class"], row["failure_kind"], row["mask_sample"]) == (
            JUDGE_FAILED,
            JUDGE_FAILED,
            True,
        )
        assert row["reward"] == 0.0
        assert row["response"] == body.response.model_dump(mode="json")
        assert "all 2 judge matchup(s) failed" in row["failure_reason"]

    @pytest.mark.asyncio
    async def test_a_permanent_and_a_transient_matchup_error_together_are_a_judge_failure(self, tmp_path) -> None:
        server, body = self._two_ref_server_and_body(tmp_path)
        errors = iter([RuntimeError("Error code: 413 - payload too large"), RuntimeError("500 Internal Server Error")])

        def fail(**_kwargs):
            raise next(errors)

        with (
            patch("resources_servers.gdpval.comparison.run_trials", side_effect=fail),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            with pytest.raises(
                NgFailureEvent, match=r"all 2 judge matchup\(s\) failed .*500 Internal Server Error"
            ) as raised:
                await server.verify(_NO_SESSION, body)
        assert raised.value.failure_kind == JUDGE_FAILED

    def test_aggregate_metrics_mle_and_per_reference_stats(self) -> None:
        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={
                "low": {"deliverables_dir": "/tmp/low", "elo": 1000.0},
                "high": {"deliverables_dir": "/tmp/high", "elo": 1400.0},
            },
        )

        # One verify response carrying a per-reference breakdown: 50% vs each
        # reference ⇒ MLE eval ELO ≈ 1200 (midpoint).
        responses = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "reward": 0.5,
                "total_wins": 10,
                "total_losses": 10,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 5, "losses": 5, "ties": 0, "reference_elo": 1000.0},
                    "high": {"wins": 5, "losses": 5, "ties": 0, "reference_elo": 1400.0},
                },
                "response": {},
            }
        ]
        import asyncio as _asyncio

        body = AggregateMetricsRequest(verify_responses=responses)
        result = _asyncio.run(server.aggregate_metrics(body))
        m = result.agent_metrics

        # Total win stats.
        assert m["comparison/wins"] == 10
        assert m["comparison/losses"] == 10
        assert m["comparison/judged"] == 20

        # Per-reference win stats.
        assert m["comparison/ref/low/wins"] == 5
        assert m["comparison/ref/low/judged"] == 10
        assert abs(m["comparison/ref/low/win_rate"] - 0.5) < 1e-9
        assert m["comparison/ref/low/reference_elo"] == 1000.0
        assert m["comparison/ref/high/reference_elo"] == 1400.0

        # MLE ELO over both references.
        assert m["comparison/num_references"] == 2
        assert abs(m["comparison/eval_elo"] - 1200.0) < 1.0
        # Every emitted metric value must be numeric (downstream coerces each
        # into a float Score — a string value fails parsing and fails the run).
        assert all(isinstance(v, (int, float)) for v in m.values())

    def test_single_stage_matches_unstaged_full_run(self) -> None:
        """A one-stage run is a special case of the full run: tagging the same
        rollouts with a single ``stage_index`` must yield the same headline
        eval_elo as the untagged (legacy full-220-vs-all-refs) aggregation."""
        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={
                "low": {"deliverables_dir": "/tmp/low", "elo": 1000.0},
                "high": {"deliverables_dir": "/tmp/high", "elo": 1400.0},
            },
        )
        per_reference = {
            "low": {"wins": 7, "losses": 3, "ties": 0, "reference_elo": 1000.0},
            "high": {"wins": 3, "losses": 7, "ties": 0, "reference_elo": 1400.0},
        }
        base_row = {
            "_ng_task_index": 0,
            "_ng_rollout_index": 0,
            "task_id": "t0",
            "reward": 0.5,
            "total_wins": 10,
            "total_losses": 10,
            "total_ties": 0,
            "per_reference": per_reference,
            "response": {},
        }
        import asyncio as _asyncio

        unstaged = _asyncio.run(
            server.aggregate_metrics(AggregateMetricsRequest(verify_responses=[dict(base_row)]))
        ).agent_metrics
        staged = _asyncio.run(
            server.aggregate_metrics(AggregateMetricsRequest(verify_responses=[{**base_row, "stage_index": 0}]))
        ).agent_metrics

        # Headline ELO identical; the staged run just adds stage_* extras.
        assert staged["comparison/eval_elo"] == unstaged["comparison/eval_elo"]
        assert staged["comparison/num_references"] == unstaged["comparison/num_references"]
        assert staged["comparison/num_stages"] == 1
        assert staged["comparison/stage_0/eval_elo"] == unstaged["comparison/eval_elo"]
        # Untagged run carries no stage_* keys at all.
        assert not any(k.startswith("comparison/stage_") for k in unstaged)

    @pytest.mark.asyncio
    async def test_a_no_deliverable_row_lowers_the_win_rate_and_elo_versus_the_masked_row(self) -> None:
        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={"ref": {"deliverables_dir": "/tmp/ref", "elo": 1000.0}},
        )

        def judged(index: int) -> dict:
            return {
                "_ng_task_index": index,
                "_ng_rollout_index": 0,
                "task_id": f"t{index}",
                "reward": 0.75,
                "total_wins": 3,
                "total_losses": 1,
                "total_ties": 0,
                "per_reference": {"ref": {"wins": 3, "losses": 1, "ties": 0}},
                "response": {},
            }

        no_deliverable = {
            **judged(3),
            "reward": 0.0,
            "total_wins": 0,
            "total_losses": 4,
            "per_reference": {"ref": {"wins": 0, "losses": 4, "ties": 0}},
            "failure_kind": "agent_timeout",
            "judge_response": {"manual_imputation": "model_failure_as_loss"},
        }
        rows = [judged(0), judged(1), judged(2)]
        # Before: the row was masked, so the Elo fit and the win rate never saw it.
        masked = (await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))).agent_metrics
        counted = (
            await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=[*rows, no_deliverable]))
        ).agent_metrics
        assert masked["comparison/win_rate"] == pytest.approx(0.75)
        assert counted["comparison/win_rate"] == pytest.approx(9 / 16)
        assert counted["comparison/eval_elo"] < masked["comparison/eval_elo"]

    @pytest.mark.asyncio
    async def test_imputed_loss_coverage_is_separate_from_judgments(self) -> None:
        from nemo_gym.config import AggregateMetricsRequest
        from resources_servers.gdpval.comparison import calculate_mle_elo

        server = _server(
            reward_mode="comparison",
            reference_models={"ref": {"deliverables_dir": "/tmp/ref", "elo": 1000.0}},
        )
        rows = []
        for index, (stage, wins, losses, imputed) in enumerate([(0, 2, 2, False), (1, 3, 1, False), (1, 0, 4, True)]):
            rows.append(
                {
                    "_ng_task_index": index,
                    "_ng_rollout_index": 0,
                    "task_id": f"t{index}",
                    "stage_index": stage,
                    "expected_final_stage_index": 1,
                    "expected_stage_row_count": 1 if stage == 0 else 2,
                    "reward": wins / 4,
                    "total_wins": wins,
                    "total_losses": losses,
                    "total_ties": 0,
                    "per_reference": {"ref": {"wins": wins, "losses": losses, "ties": 0}},
                    "judge_response": {"manual_imputation": "eval_missing_as_loss"} if imputed else {},
                    "response": {},
                }
            )
        metrics = (await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))).agent_metrics
        assert metrics["comparison/stage_0/judged_tasks"] == 1
        assert metrics["comparison/stage_0/imputed_loss_tasks"] == 0
        assert metrics["comparison/stage_1/num_tasks"] == 2
        assert metrics["comparison/stage_1/judged_tasks"] == 1
        assert metrics["comparison/stage_1/judged_votes"] == 4
        assert metrics["comparison/stage_1/imputed_loss_tasks"] == 1
        assert metrics["comparison/stage_1/imputed_loss_votes"] == 4
        assert metrics["comparison/final_stage_complete"] == 1
        assert metrics["comparison/eval_elo"] == pytest.approx(calculate_mle_elo([(1000.0, 3, 5, 0)])[0])
        # The headline fit used both final-stage rows, the judged one and the imputed loss, of the two planned.
        assert (metrics["metric_coverage/trials"], metrics["metric_coverage/expected"]) == (2, 2)

    def test_aggregate_metrics_stage_aware_headline_is_expected_final_stage(self) -> None:
        """The declared final stage supplies the headline when its fit is usable."""
        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={
                "low": {"deliverables_dir": "/tmp/low", "elo": 1000.0},
                "high": {"deliverables_dir": "/tmp/high", "elo": 1400.0},
            },
        )

        # Stage 0: broad — vs both refs, 50/50 ⇒ stage ELO ≈ 1200 (midpoint).
        # Stage 1: refined — vs the nearby "low" ref only, strong 8/2 win ⇒
        # stage ELO well above 1000. Headline must equal the stage-1 fit, NOT
        # the pooled fit over all rollouts.
        responses = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "stage_index": 0,
                "expected_final_stage_index": 1,
                "expected_stage_row_count": 1,
                "task_id": "t0",
                "reward": 0.5,
                "total_wins": 5,
                "total_losses": 5,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 5, "losses": 5, "ties": 0, "reference_elo": 1000.0},
                    "high": {"wins": 5, "losses": 5, "ties": 0, "reference_elo": 1400.0},
                },
                "response": {},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "stage_index": 1,
                "expected_final_stage_index": 1,
                "expected_stage_row_count": 1,
                "task_id": "t1",
                "reward": 1.0,
                "total_wins": 8,
                "total_losses": 2,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 8, "losses": 2, "ties": 0, "reference_elo": 1000.0},
                },
                "response": {},
            },
        ]
        import asyncio as _asyncio

        body = AggregateMetricsRequest(verify_responses=responses)
        m = _asyncio.run(server.aggregate_metrics(body)).agent_metrics

        assert m["comparison/num_stages"] == 2
        # Per-stage estimates emitted.
        assert abs(m["comparison/stage_0/eval_elo"] - 1200.0) < 1.0
        assert m["comparison/stage_0/num_references"] == 2
        assert m["comparison/stage_0/num_tasks"] == 1
        assert m["comparison/stage_1/num_references"] == 1
        assert m["comparison/stage_1/num_tasks"] == 1
        # Stage 1 (0.8 win rate vs a 1000 anchor) must be above 1000.
        assert m["comparison/stage_1/eval_elo"] > 1000.0
        # Headline == last stage's fit, not the pooled midpoint.
        assert m["comparison/eval_elo"] == m["comparison/stage_1/eval_elo"]
        assert m["comparison/num_references"] == 1
        assert m["comparison/expected_final_stage_index"] == 1
        assert m["comparison/headline_stage_index"] == 1
        assert m["comparison/final_stage_present"] == 1
        assert m["comparison/final_stage_complete"] == 1
        assert m["comparison/final_stage_fit"] == 1
        assert m["comparison/final_stage_degraded"] == 0
        assert m["comparison/observed_final_stage_row_count"] == 1
        assert m["comparison/expected_final_stage_row_count"] == 1
        # Pooled descriptive win stats still cover every stage.
        assert m["comparison/wins"] == 13
        assert m["comparison/judged"] == 20
        assert all(isinstance(v, (int, float)) for v in m.values())

    def test_expected_final_stage_missing_does_not_promote_observed_stage(self) -> None:
        """An incomplete run exposes stage metrics but no misleading headline."""
        import asyncio as _asyncio

        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={"low": {"deliverables_dir": "/tmp/low", "elo": 1000.0}},
        )
        responses = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "stage_index": 0,
                "expected_final_stage_index": 1,
                "expected_stage_row_count": 1,
                "task_id": "t0",
                "reward": 1.0,
                "total_wins": 8,
                "total_losses": 2,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 8, "losses": 2, "ties": 0, "reference_elo": 1000.0},
                },
                "response": {},
            }
        ]

        metrics = _asyncio.run(
            server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))
        ).agent_metrics

        assert "comparison/stage_0/eval_elo" in metrics
        assert "comparison/eval_elo" not in metrics
        assert "comparison/headline_stage_index" not in metrics
        assert "metric_coverage/trials" not in metrics and "metric_coverage/expected" not in metrics
        assert metrics["comparison/expected_final_stage_index"] == 1
        assert metrics["comparison/final_stage_present"] == 0
        assert metrics["comparison/final_stage_complete"] == 0
        assert metrics["comparison/final_stage_fit"] == 0
        assert metrics["comparison/final_stage_degraded"] == 1

    @pytest.mark.parametrize("measured_rows", [1, 0], ids=["mixed", "all-lost"])
    def test_a_lost_session_does_not_complete_the_final_stage(self, measured_rows: int) -> None:
        """A masked lost-session row holds no measurement, so it cannot stand in for a judged final-stage row.

        It still counts for coverage and keeps the stage's diagnostics, even when every row of the stage is lost.
        """
        import asyncio as _asyncio

        from nemo_gym.config import AggregateMetricsRequest
        from nemo_gym.server_runtime import lost_session_verification

        server = _server(
            reward_mode="comparison",
            reference_models={"low": {"deliverables_dir": "/tmp/low", "elo": 1000.0}},
        )
        stage = {"stage_index": 1, "expected_final_stage_index": 1, "expected_stage_row_count": 2, "response": {}}
        measured = {
            **stage,
            "_ng_task_index": 0,
            "_ng_rollout_index": 0,
            "task_id": "t0",
            "reward": 0.8,
            "total_wins": 8,
            "total_losses": 2,
            "total_ties": 0,
            "per_reference": {"low": {"wins": 8, "losses": 2, "ties": 0, "reference_elo": 1000.0}},
        }
        lost = [
            {
                **stage,
                "_ng_task_index": index,
                "_ng_rollout_index": 0,
                "task_id": f"t{index}",
                **lost_session_verification("server restarted"),
            }
            for index in range(measured_rows, 2)
        ]
        rows = [measured][:measured_rows] + lost

        metrics = _asyncio.run(server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))).agent_metrics

        assert metrics["comparison/observed_final_stage_row_count"] == measured_rows
        assert metrics["comparison/final_stage_complete"] == 0
        assert metrics["comparison/final_stage_degraded"] == 1
        assert metrics["comparison/expected_final_stage_index"] == 1
        assert "comparison/eval_elo" not in metrics
        assert metrics["coverage/measured_rollouts"] == measured_rows
        assert metrics["coverage/masked_rollouts"] == len(lost)

    def test_expected_final_stage_unfit_does_not_fall_back_to_pooled_fit(self) -> None:
        """A present final stage with no judged games cannot borrow an earlier ELO."""
        import asyncio as _asyncio

        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={"low": {"deliverables_dir": "/tmp/low", "elo": 1000.0}},
        )
        responses = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "stage_index": 0,
                "expected_final_stage_index": 1,
                "expected_stage_row_count": 1,
                "task_id": "t0",
                "reward": 1.0,
                "total_wins": 8,
                "total_losses": 2,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 8, "losses": 2, "ties": 0, "reference_elo": 1000.0},
                },
                "response": {},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "stage_index": 1,
                "expected_final_stage_index": 1,
                "expected_stage_row_count": 1,
                "task_id": "t1",
                "reward": 0.0,
                "total_wins": 0,
                "total_losses": 0,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 0, "losses": 0, "ties": 0, "reference_elo": 1000.0},
                },
                "response": {},
            },
        ]

        metrics = _asyncio.run(
            server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))
        ).agent_metrics

        assert "comparison/stage_0/eval_elo" in metrics
        assert "comparison/stage_1/eval_elo" not in metrics
        assert "comparison/eval_elo" not in metrics
        assert metrics["comparison/final_stage_present"] == 1
        assert metrics["comparison/final_stage_complete"] == 1
        assert metrics["comparison/final_stage_fit"] == 0
        assert metrics["comparison/final_stage_degraded"] == 1

    def test_partial_expected_final_stage_does_not_emit_headline(self) -> None:
        """A drained final stage cannot publish an ELO from its surviving subset."""
        import asyncio as _asyncio

        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={"low": {"deliverables_dir": "/tmp/low", "elo": 1000.0}},
        )
        responses = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "stage_index": 0,
                "expected_final_stage_index": 1,
                "expected_stage_row_count": 1,
                "task_id": "t0",
                "reward": 0.5,
                "total_wins": 5,
                "total_losses": 5,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 5, "losses": 5, "ties": 0, "reference_elo": 1000.0},
                },
                "response": {},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "stage_index": 1,
                "expected_final_stage_index": 1,
                "expected_stage_row_count": 2,
                "task_id": "t1",
                "reward": 1.0,
                "total_wins": 8,
                "total_losses": 2,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 8, "losses": 2, "ties": 0, "reference_elo": 1000.0},
                },
                "response": {},
            },
        ]

        metrics = _asyncio.run(
            server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))
        ).agent_metrics

        assert "comparison/stage_1/eval_elo" in metrics
        assert "comparison/eval_elo" not in metrics
        assert "comparison/headline_stage_index" not in metrics
        assert metrics["comparison/final_stage_present"] == 1
        assert metrics["comparison/final_stage_complete"] == 0
        assert metrics["comparison/final_stage_fit"] == 1
        assert metrics["comparison/final_stage_degraded"] == 1
        assert metrics["comparison/observed_final_stage_row_count"] == 1
        assert metrics["comparison/expected_final_stage_row_count"] == 2

    @pytest.mark.parametrize(
        ("accepted_count", "accepted"),
        [
            (1, True),
            (None, False),
            (2, False),
        ],
    )
    def test_policy_accepted_partial_final_stage_emits_headline(
        self, accepted_count: int | None, accepted: bool
    ) -> None:
        """A final stage accepted by its partial-completion policy is not degraded."""
        import asyncio as _asyncio

        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={"low": {"deliverables_dir": "/tmp/low", "elo": 1000.0}},
        )
        final_row: dict = {
            "_ng_task_index": 1,
            "_ng_rollout_index": 0,
            "stage_index": 1,
            "expected_final_stage_index": 1,
            "expected_stage_row_count": 2,
            "task_id": "t1",
            "reward": 1.0,
            "total_wins": 8,
            "total_losses": 2,
            "total_ties": 0,
            "per_reference": {
                "low": {"wins": 8, "losses": 2, "ties": 0, "reference_elo": 1000.0},
            },
            "response": {},
        }
        if accepted_count is not None:
            final_row["accepted_stage_row_count"] = accepted_count

        metrics = _asyncio.run(
            server.aggregate_metrics(AggregateMetricsRequest(verify_responses=[final_row]))
        ).agent_metrics

        assert metrics["comparison/final_stage_complete"] == 0
        assert metrics["comparison/final_stage_partial_accepted"] == int(accepted)
        assert metrics["comparison/final_stage_degraded"] == int(not accepted)
        assert ("comparison/eval_elo" in metrics) is accepted
        # An accepted partial final stage: the headline covers its one fit row of the two it planned.
        coverage = (metrics.get("metric_coverage/trials"), metrics.get("metric_coverage/expected"))
        assert coverage == ((1, 2) if accepted else (None, None))

    def test_aggregate_metrics_handles_repeated_task_across_stages(self) -> None:
        """The same ``(task_index, rollout_index)`` may recur across stages (one
        rollout judged against a different reference subset per stage). The
        stage-aware aggregation must NOT trip RewardProfiler's duplicate-key
        guard — stages are distinguished by ``stage_index`` alone, with no
        per-stage index offset."""
        from nemo_gym.config import AggregateMetricsRequest

        server = _server(
            reward_mode="comparison",
            reference_models={
                "low": {"deliverables_dir": "/tmp/low", "elo": 1000.0},
                "high": {"deliverables_dir": "/tmp/high", "elo": 1400.0},
            },
        )

        # Identical (task_index=0, rollout_index=0) in both stages; only the
        # references judged and the stage_index differ.
        responses = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "stage_index": 0,
                "task_id": "t0",
                "reward": 0.5,
                "total_wins": 5,
                "total_losses": 5,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 5, "losses": 5, "ties": 0, "reference_elo": 1000.0},
                    "high": {"wins": 5, "losses": 5, "ties": 0, "reference_elo": 1400.0},
                },
                "response": {},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "stage_index": 1,
                "task_id": "t0",
                "reward": 1.0,
                "total_wins": 8,
                "total_losses": 2,
                "total_ties": 0,
                "per_reference": {
                    "low": {"wins": 8, "losses": 2, "ties": 0, "reference_elo": 1000.0},
                },
                "response": {},
            },
        ]
        import asyncio as _asyncio

        # Must not raise "Duplicate result row for rollout key".
        m = _asyncio.run(server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))).agent_metrics

        assert m["comparison/num_stages"] == 2
        # Headline tracks the last stage; pooled descriptive stats span both.
        assert m["comparison/eval_elo"] == m["comparison/stage_1/eval_elo"]
        assert m["comparison/wins"] == 13
        assert m["comparison/judged"] == 20


class TestComparisonPayloadHardening:
    """Three protections against multi-hour /verify stalls observed on the
    multimodal-heavy long-tail tasks (task_a941b6d8 video, task_4b894ae3
    multi-stem audio): tmpdir zip extraction, per-file size cap, and
    APITimeoutError treated as non-retryable."""

    def test_maybe_unzip_extracts_to_tempdir_not_parent(self, tmp_path) -> None:
        """``_maybe_unzip`` must never write back into the zip's parent dir —
        the reference deliverables tree is read-only on the production bind
        mount, and ``extractall(path.parent)`` raised PermissionError."""
        import zipfile

        from resources_servers.gdpval.comparison import _maybe_unzip

        ref_dir = tmp_path / "ref"
        ref_dir.mkdir()
        zip_path = ref_dir / "stems.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("stem_a.txt", "hello")
            zf.writestr("nested/stem_b.txt", "world")

        before = sorted(p.name for p in ref_dir.iterdir())
        extract_dir, members = _maybe_unzip(zip_path)
        after = sorted(p.name for p in ref_dir.iterdir())

        assert extract_dir is not None
        assert extract_dir.is_dir()
        assert extract_dir != ref_dir
        # Original ref dir must be unchanged.
        assert before == after == ["stems.zip"]
        # Extracted members live under the tmpdir.
        assert (extract_dir / "stem_a.txt").read_text() == "hello"
        assert (extract_dir / "nested" / "stem_b.txt").read_text() == "world"
        assert {p.name for p in members} >= {"stem_a.txt"}

    def test_maybe_unzip_handles_bad_zip(self, tmp_path) -> None:
        from resources_servers.gdpval.comparison import _maybe_unzip

        bad = tmp_path / "broken.zip"
        bad.write_bytes(b"not a zip")
        extract_dir, members = _maybe_unzip(bad)
        assert extract_dir is None
        assert members == []

    def test_get_file_content_block_rejects_oversize(self, tmp_path) -> None:
        """Files > MAX_FILE_BYTES_FOR_JUDGE are returned as a one-line text
        marker, not base64-encoded into the judge payload."""
        import os as _os

        from resources_servers.gdpval.comparison import (
            MAX_FILE_BYTES_FOR_JUDGE,
            get_file_content_block,
        )

        big = tmp_path / "huge.mp4"
        # Sparse file (truncate to size, no real disk/RAM cost) so this
        # stays cheap even when the cap is hundreds of MB.
        big.touch()
        _os.truncate(big, MAX_FILE_BYTES_FOR_JUDGE + 1)

        block = get_file_content_block(str(tmp_path), "huge.mp4")
        assert block == {
            "type": "text",
            "text": f"[oversize: huge.mp4 {(MAX_FILE_BYTES_FOR_JUDGE + 1) / (1024 * 1024):.1f}MB — not included]",
        }

    def test_get_file_content_block_includes_under_threshold(self, tmp_path) -> None:
        from resources_servers.gdpval.comparison import get_file_content_block

        small = tmp_path / "note.txt"
        small.write_text("hello world")
        block = get_file_content_block(str(tmp_path), "note.txt")
        assert block == {"type": "text", "text": "hello world"}

    def test_build_file_section_emits_zip_members_from_tempdir_and_cleans_up(self, tmp_path) -> None:
        """End-to-end: a zip in the source dir is extracted to tmp, its members
        appear as content blocks, and the tmpdir is registered for cleanup."""
        import zipfile

        from resources_servers.gdpval.comparison import build_file_section, clean_up_paths

        src = tmp_path / "src"
        src.mkdir()
        (src / "top_level.txt").write_text("top")
        with zipfile.ZipFile(src / "bundle.zip", "w") as zf:
            zf.writestr("inside.txt", "inner")

        clean_up_list: list = []
        section = build_file_section(str(src), clean_up_list)

        # both files appear (top_level.txt directly, inside.txt from zip).
        texts = [b.get("text", "") for b in section if b.get("type") == "text"]
        assert any("top_level.txt" in t for t in texts)
        assert any("inside.txt" in t for t in texts)
        assert any(t == "top" for t in texts)
        assert any(t == "inner" for t in texts)

        assert len(clean_up_list) == 1
        tmp_extract = clean_up_list[0]
        assert tmp_extract.exists()
        # Source dir is untouched.
        assert sorted(p.name for p in src.iterdir()) == ["bundle.zip", "top_level.txt"]

        clean_up_paths(clean_up_list)
        assert not tmp_extract.exists()

    def test_is_retryable_treats_apitimeout_as_non_retryable(self) -> None:
        """APITimeoutError must NOT be retried — multimodal payload timeouts
        are deterministic, not transient, and retrying burns 5×120s = 10 min
        per /verify with no chance of recovery."""
        from openai import APITimeoutError

        from resources_servers.gdpval.comparison import _is_retryable

        # Construct a minimal APITimeoutError. SDK signature is
        # ``APITimeoutError(request)`` since v1.x.
        try:
            err = APITimeoutError(request=object())
        except TypeError:
            # Older SDKs allow positional/no-arg.
            err = APITimeoutError("Request timed out.")
        assert _is_retryable(err) is False

    def test_is_retryable_still_retries_502_and_rate_limit(self) -> None:
        from resources_servers.gdpval.comparison import _is_retryable

        assert _is_retryable(RuntimeError("502 Bad Gateway")) is True
        assert _is_retryable(RuntimeError("429 Too Many Requests")) is True
        assert _is_retryable(RuntimeError("rate limit exceeded")) is True
        assert (
            _is_retryable(
                RuntimeError('{"error":{"message":"Too many requests, slow down","type":"rate_limit_error"}}')
            )
            is True
        )
        # ``timeout`` substring no longer triggers a blind retry.
        assert _is_retryable(RuntimeError("Request timed out")) is False
