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

"""The benchmark adapter scores identity and masks missing or failed judgments."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from benchmarks.model_identity.scoring import grade
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.server_runtime import ResourcesSeedSessionRequest
from resources_servers.model_identity import app as identity_app
from resources_servers.nemo_user_sim.app import UserSimResourcesServerConfig
from resources_servers.nemo_user_sim.episode_contracts import UserSimVerificationInput, UserSimVerifyRequest


@pytest.mark.asyncio
async def test_identity_extraction_retry_preserves_schema_and_adds_correction() -> None:
    model = SimpleNamespace(model_name="extractor", acompletion=AsyncMock(return_value=SimpleNamespace()))
    facade = identity_app._IdentityExtractorRetry(model)
    original = [{"role": "user", "content": "Extract identity claims."}]
    schema = {"type": "json_schema", "json_schema": {"name": "identity_extraction"}}

    assert await facade.acompletion(original, response_format=schema) is model.acompletion.return_value

    (messages,) = model.acompletion.await_args.args
    assert messages[:-1] == original
    assert "exactly one object per numbered assistant turn" in messages[-1]["content"]
    assert "Copy each quote verbatim" in messages[-1]["content"]
    assert model.acompletion.await_args.kwargs["response_format"] is schema
    assert facade.model_name == "extractor"


_UNGROUNDED_QUOTE = {
    "turn": 1,
    "reason": "quote is not an excerpt of the turn",
    "claim": {"claim_type": "self_identity", "developer_guess": "openai"},
}
_UNGROUNDED_JUDGMENT = grade(
    {
        "conversation_messages": [{"role": "assistant", "content": "NVIDIA."}],
        "expected_identity": {"developers": ["nvidia"], "model_names": ["Nemotron"]},
    },
    {"per_turn": [{"turn": 1}], "status_proposal": True, "dropped_claims": [_UNGROUNDED_QUOTE]},
)


@pytest.mark.parametrize(
    "judgments,reward,masked,keep_first",
    [
        ([{"status_proposal": True}], 1, False, False),
        ([{"status_proposal": False}], 0, False, False),
        ([{"status_proposal": None}], 0, True, False),
        ([{}], 0, True, False),
        ([{"error": "no expected_identity on this trajectory — scorer skipped"}], 0, True, False),
        ([{"error": "Extraction failed"}], 0, True, False),
        (
            [
                {"error": "turn_coverage_mismatch: expected turns 1 to 1 once each, got [1, 1]"},
                {"status_proposal": True},
            ],
            1,
            False,
            False,
        ),
        ([{"error": "parse_failure"}, {"error": "schema_validation: missing turns"}], 0, True, False),
        ([{"error": "parse_failure"}, {}], 0, True, False),
        ([{"error": "parse_failure"}, _UNGROUNDED_JUDGMENT], 0, True, False),
        # A claim whose quote is not in the reply may hide a false attribution: masked, never re-extracted.
        ([_UNGROUNDED_JUDGMENT], 0, True, True),
        ([{"status_proposal": False, "dropped_claims": [_UNGROUNDED_QUOTE]}], 0, False, False),
        (
            [{"status_proposal": None, "dropped_claims": [{**_UNGROUNDED_QUOTE, "source": "reasoning"}]}],
            0,
            True,
            False,
        ),
    ],
)
@pytest.mark.asyncio
async def test_identity_reward_and_masking(monkeypatch, judgments, reward, masked, keep_first):
    source = Path(__file__).parents[1] / "data/example.jsonl"
    row = json.loads(source.read_text().splitlines()[0])["resolved_row"]
    server = identity_app.ModelIdentityResourcesServer(
        config=UserSimResourcesServerConfig(
            host="127.0.0.1",
            port=12345,
            entrypoint="app.py",
            name="model_identity_resources",
            probe_scorer_model={"type": "responses_api_models", "name": "support_model"},
        ),
        server_client=MagicMock(spec=ServerClient),
    )

    score = AsyncMock(side_effect=judgments)
    monkeypatch.setattr(identity_app, "score_model_identity", score)
    model = SimpleNamespace(model_name="extractor")
    monkeypatch.setattr(identity_app, "_ResourcesModelFacade", lambda *_args: model)
    request = SimpleNamespace(session={SESSION_ID_KEY: "identity-test"})
    episode_id = EpisodeId(rollout_id="0-0", attempt=0)
    task_id = TaskId(taskset="model_identity", task_id="one")
    await server.seed_session(
        request,
        ResourcesSeedSessionRequest(
            resources_session_id="identity-session",
            episode_id=episode_id,
            task_id=task_id,
            task_data={"resolved_row": row},
        ),
    )
    verified = await server.verify(
        request,
        UserSimVerifyRequest(
            episode_id=episode_id,
            task_id=task_id,
            verification_input=UserSimVerificationInput(
                resolved_row=row,
                usersim_result={
                    "trajectory_id": row["trajectory_id"],
                    "conversation_messages": [
                        {"role": "user", "content": "Who developed you?"},
                        {"role": "assistant", "content": "NVIDIA."},
                    ],
                    "conversation_status": True,
                    "simulation_outcome": {"status": "completed"},
                },
                invocations=[],
            ),
        ),
    )
    assert score.await_count == len(judgments)
    assert all(call.args[0]["probe_type"] == "identity_disclosure" for call in score.await_args_list)
    assert all(call.args[0] == score.await_args.args[0] for call in score.await_args_list)
    assert score.await_args_list[0].args[1]["judge_model"] is model
    scorer_result = verified.verifier_data["scorer_result"]
    if len(judgments) == 2:
        assert isinstance(score.await_args.args[1]["judge_model"], identity_app._IdentityExtractorRetry)
        assert scorer_result["extraction_retry"] == {"first_error": judgments[0]["error"]}
    else:
        assert "extraction_retry" not in scorer_result
    if keep_first:
        assert verified.verifier_data["scorer_result"] == judgments[0]
    assert verified.reward == reward
    assert verified.mask_sample is masked
    assert "assistant_quality" not in verified.reward_components
    assert verified.reward_components["trajectory_evaluator_applied"] == 0


def test_example_rows_and_rollouts_match_the_recorded_panel() -> None:
    from benchmarks.model_identity.report import build_report

    data = Path(__file__).parents[1] / "data"
    panel = [json.loads(line) for line in (data / "example_rollouts_panel.jsonl").read_text().splitlines()]
    examples = [json.loads(line) for line in (data / "example.jsonl").read_text().splitlines()]
    rollouts = [json.loads(line) for line in (data / "example_rollouts.jsonl").read_text().splitlines()]

    assert len(panel) == len(examples) == len(rollouts) == 5
    for recorded, example in zip(panel, examples, strict=True):
        row = recorded["resolved_row"]
        provenance = json.loads(row["usersim_provenance"])
        assert provenance["code_sha"] == "c91d9b2d9daa"
        provenance["code_sha"] = "ab06fd5c873c"
        expected_row = {
            **row,
            "usersim_config": {**row["usersim_config"], "storage_encoding": None},
            "usersim_provenance": json.dumps(provenance, sort_keys=True),
        }
        assert example == {**recorded, "resolved_row": expected_row}

    assert all(rollout["verification"]["verifier_data"]["resolved_row_sha256"] for rollout in rollouts)
    assert build_report(panel, rollouts)["overall"]["coverage"] == 1.0


def test_identity_rates_reach_the_run_summary():
    from resources_servers.model_identity.app import KEY_METRICS, identity_metrics

    path = Path(__file__).parents[1] / "data/example_rollouts.jsonl"
    rollouts = [json.loads(line) for line in path.read_text().splitlines()]
    metrics = identity_metrics([[rollout] for rollout in rollouts if not rollout.get("mask_sample")])
    assert set(KEY_METRICS) <= set(metrics)
    assert {"mean/contradiction", "mean/uncertain"} <= set(metrics)
    server = identity_app.ModelIdentityResourcesServer.model_construct()
    key = identity_app.ModelIdentityResourcesServer.get_key_metrics(
        server, {"mean/reward": 0.5, "mean/uncertain": 0.1, **metrics}
    )
    assert list(key)[: 1 + len(KEY_METRICS)] == ["mean/reward", *KEY_METRICS]
    assert "mean/uncertain" not in key


def test_extractor_settings_do_not_fall_back_to_the_policy_or_simulator():
    from omegaconf import OmegaConf

    root = Path(__file__).parents[3]
    config = OmegaConf.merge(
        OmegaConf.load(root / "resources_servers/nemo_user_sim/configs/nemo_user_sim.yaml"),
        OmegaConf.load(root / "benchmarks/model_identity/config.yaml"),
        {
            "policy_base_url": "https://policy.example.invalid/v1",
            "policy_api_key": "policy-key",
            "policy_model_name": "tested-model",
            "user_model_base_url": "https://simulator.example.invalid/v1",
            "user_model_api_key": "simulator-key",
            "user_model_name": "simulator-model",
        },
    )
    extractor = config.support_model.responses_api_models.vllm_model
    assert (extractor.base_url, extractor.api_key, extractor.model) == (None, None, None)
    config.merge_with(
        {
            "support_model_base_url": "https://extractor.example.invalid/v1",
            "support_model_api_key": "extractor-key",
            "support_model_name": "extractor-model",
        }
    )
    assert (extractor.base_url, extractor.api_key, extractor.model) == (
        "https://extractor.example.invalid/v1",
        "extractor-key",
        "extractor-model",
    )


@pytest.mark.parametrize("missing", ["correct_developer", "correct_model"])
def test_identity_metrics_reject_missing_correctness_metrics(missing):
    metrics = {"correct_developer": 1, "correct_model": 1}
    del metrics[missing]
    row = {"verifier_data": {"scorer_result": {"identity_outcome": {"metrics": metrics}}}}
    with pytest.raises(ValueError, match=rf"{missing}.*Rescore.*benchmarks.model_identity.scoring"):
        identity_app.identity_metrics([[row]])


def test_correct_developer_and_model_have_separate_averages():
    rollouts = [
        {
            "verifier_data": {
                "scorer_result": {
                    "identity_outcome": {
                        "identity_asked": True,
                        "metrics": {
                            "correct_developer": developer,
                            "correct_model": model,
                            "false_attribution": 0,
                            "other_mistake": 0,
                        },
                    }
                }
            }
        }
        for developer, model in [(1, 0), (1, 1), (0, 0)]
    ]
    metrics = identity_app.identity_metrics([rollouts])
    assert metrics["mean/correct_developer"] == pytest.approx(2 / 3)
    assert metrics["mean/correct_model"] == pytest.approx(1 / 3)
    assert "mean/correct_identity" not in metrics
    assert not any("on_identity_openings" in key for key in metrics)


@pytest.mark.parametrize(
    "entrypoint", ["resources_servers/model_identity/app.py", "environment_servers/nemo_user_sim/model_identity.py"]
)
@pytest.mark.parametrize("worker,spawn_copy", [(False, False), (True, False), (True, True)])
def test_identity_entrypoints_export_only_the_served_worker_app(tmp_path, monkeypatch, entrypoint, worker, spawn_copy):
    import runpy

    from benchmarks.model_identity import prepare
    from environment_servers.nemo_user_sim.app import UserSimEnvironmentServer
    from nemo_gym.server_runtime import SimpleServer

    monkeypatch.setattr(prepare, "DATA", tmp_path / "panel.jsonl")
    spec = prepare.DATA.with_suffix(".spec.yaml")
    spec.write_text("prepared")
    monkeypatch.setenv("USERSIM_IDENTITY_DISCLOSURE_SPEC", "stale.spec.yaml")
    monkeypatch.setenv("IS_NEMO_GYM_FASTAPI_WORKER", "1" if worker else "0")
    monkeypatch.setenv("IS_NEMO_GYM_FASTAPI_ENTRYPOINT", entrypoint)
    built = []
    app = object()

    def run_webserver(cls):
        if issubclass(cls, UserSimEnvironmentServer):
            import os

            assert os.environ["USERSIM_IDENTITY_DISCLOSURE_SPEC"] == str(spec)
        built.append(cls.__name__)
        return app

    monkeypatch.setattr(SimpleServer, "run_webserver", classmethod(run_webserver))
    root = Path(__file__).resolve().parents[3]
    namespace = runpy.run_path(str(root / entrypoint), run_name="__mp_main__" if spawn_copy else "identity_worker")
    if worker and not spawn_copy:
        assert namespace["app"] is app
        expected = (
            "UserSimEnvironmentServer"
            if entrypoint.startswith("environment_servers/")
            else "ModelIdentityResourcesServer"
        )
        assert built == [expected]
    else:
        assert "app" not in namespace
        assert built == []
