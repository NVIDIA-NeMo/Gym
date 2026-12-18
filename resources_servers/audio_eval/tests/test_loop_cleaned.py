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
"""Original-text primary scores and the optional loop-cleaned auxiliary group (``report_loop_cleaned``)."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.config import AggregateMetricsRequest
from resources_servers.audio_eval import score
from resources_servers.audio_eval._scoring.evaluation.metrics.audio_metrics import AudioMetrics
from resources_servers.audio_eval.app import AudioEvalConfig, AudioEvalResourcesServer, AudioEvalVerifyRequest
from resources_servers.audio_eval.profiles import source_hash
from resources_servers.audio_eval.score import evaluator_settings, flatten_metrics, loop_options, score_rows


# Twenty repeats of one word is the smallest run the cleanup collapses: the cleaned text is the reference.
LOOPED = "profit " * 20 + "rose"
AUX = "++eval_config.report_loop_cleaned=true"
CLEANUP = "++eval_config.cleanup_generation_loops=true"
SOURCE = {"task_type": "ASR", "expected_answer": "profit rose"}


def contract_with(*extra: str) -> dict:
    return {"skills": {"EVAL_ARGS": " ".join(["++eval_type=audio", *extra]), "METRICS_TYPE": "audio"}}


def asr_rows(generations: list[str], subsets: list[str] | None = None) -> list[dict]:
    return [
        SOURCE | {"generation": text} | ({"subset_for_metrics": subsets[i]} if subsets else {})
        for i, text in enumerate(generations)
    ]


def primary(results: dict, group: str = "p") -> dict:
    return results[group]["pass@1"]


# --- scoring --------------------------------------------------------------------------------------------------------


def test_default_scoring_counts_the_repeated_words_as_insertions():
    """19 inserted words against a 2-word reference: 950% WER, because loop cleanup is off by default."""
    _, results = score_rows(asr_rows([LOOPED]), profile="p", contract=contract_with())
    assert list(results) == ["p"]
    assert primary(results)["wer"] == pytest.approx(950.0)
    assert primary(results)["insertions"] == 19


def test_report_loop_cleaned_keeps_the_original_primary_and_adds_the_cleaned_group():
    scored, results = score_rows(asr_rows([LOOPED]), profile="p", contract=contract_with(AUX))
    assert list(results) == ["p", "p.loop_cleaned"]
    assert primary(results)["wer"] == pytest.approx(950.0)
    assert primary(results)["insertions"] == 19 and primary(results, "p.loop_cleaned")["insertions"] == 0
    assert primary(results, "p.loop_cleaned")["wer"] == pytest.approx(0.0)
    assert primary(results).keys() == primary(results, "p.loop_cleaned").keys()
    assert primary(results)["num_entries"] == primary(results, "p.loop_cleaned")["num_entries"] == 1
    # The returned rows are the original-text rows; the cleaned text rides along.
    assert scored[0]["generation"] == LOOPED and scored[0]["generation_loop_cleaned"] == "profit rose"


def test_primary_values_are_identical_with_and_without_the_option():
    rows = asr_rows([LOOPED, "profit rose", "profit"])
    _, plain = score_rows(rows, profile="p", contract=contract_with())
    _, aux = score_rows(rows, profile="p", contract=contract_with(AUX))
    assert aux["p"] == plain["p"] and set(aux) - set(plain) == {"p.loop_cleaned"}
    _, off = score_rows(rows, profile="p", contract=contract_with(AUX.replace("true", "false")))
    assert off == plain


def test_flattened_keys_of_both_groups_and_of_subsets_are_distinct():
    _, results = score_rows(asr_rows([LOOPED, "profit rose"], ["a", "b"]), profile="p", contract=contract_with(AUX))
    flat = flatten_metrics(results)
    assert {key.split("/")[1] for key in flat} == {
        "p",
        "p-a",
        "p-b",
        "p.loop_cleaned",
        "p.loop_cleaned-a",
        "p.loop_cleaned-b",
    }
    assert flat["audio/p-a/pass@1/wer"] == pytest.approx(950.0)
    assert flat["audio/p.loop_cleaned-a/pass@1/wer"] == pytest.approx(0.0)
    assert flat["audio/p/pass@1/num_entries"] == flat["audio/p.loop_cleaned/pass@1/num_entries"] == 2
    assert all(isinstance(value, (int, float)) for value in flat.values())


def test_cleanup_generation_loops_keeps_working_as_the_only_cleaned_group():
    scored, results = score_rows(asr_rows([LOOPED]), profile="p", contract=contract_with(CLEANUP))
    assert list(results) == ["p"] and primary(results)["wer"] == pytest.approx(0.0)
    assert scored[0]["generation_raw"] == LOOPED and scored[0]["generation"] == "profit rose"


def test_the_auxiliary_group_also_goes_through_a_batch_evaluator(monkeypatch):
    seen = []

    def batch(config):
        seen.append([json.loads(line)["generation"] for line in open(config["input_file"])])

    monkeypatch.setattr(score, "resolve", lambda kind, name: batch if kind == "evaluators" else AudioMetrics)
    score_rows(asr_rows([LOOPED]), profile="p", contract=contract_with(AUX))
    assert seen == [[LOOPED], ["profit rose"]]


@pytest.mark.parametrize("value", ["maybe", "1", "null", "[true]"])
@pytest.mark.parametrize("key", ["report_loop_cleaned", "cleanup_generation_loops"])
def test_loop_options_reject_values_that_are_not_booleans(key, value):
    with pytest.raises(ValueError, match=f"{key} must be true or false"):
        loop_options(evaluator_settings(contract_with(f"++eval_config.{key}={value}"))[1])


def test_loop_options_accept_one_setting_and_reject_both():
    assert loop_options({}) == (False, False)
    assert loop_options({"cleanup_generation_loops": True}) == (True, False)
    assert loop_options({"report_loop_cleaned": True}) == (False, True)
    with pytest.raises(ValueError, match="exclude each other"):
        loop_options({"cleanup_generation_loops": True, "report_loop_cleaned": True})


# --- the server -----------------------------------------------------------------------------------------------------

JUDGE_SERVER = {"type": "responses_api_models", "name": "judge_model"}


def make_server(tmp_path: Path, profiles: dict, **config) -> AudioEvalResourcesServer:
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"profiles": profiles}))
    server_client = MagicMock(spec=ServerClient)
    server_client.post = AsyncMock()
    return AudioEvalResourcesServer(
        config=AudioEvalConfig(
            name="audio_eval", host="127.0.0.1", port=1, entrypoint="app.py", profile_contracts=str(path), **config
        ),
        server_client=server_client,
    )


def verify_request(profile: str, index: int, generated: str) -> AudioEvalVerifyRequest:
    message = {
        "id": "m1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": generated, "annotations": []}],
    }
    response = {
        "id": "r",
        "created_at": 0,
        "model": "m",
        "object": "response",
        "output": [message],
        "status": "completed",
        "metadata": None,
        "incomplete_details": None,
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }
    return AudioEvalVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Transcribe."}]},
            "response": response,
            "benchmark_profile": profile,
            "sample_id": f"{profile}:{index}",
            "ng_source_row": SOURCE,
            "ng_source_row_sha256": source_hash(SOURCE),
            **SOURCE,
        }
    )


def test_the_server_scores_the_original_text_and_publishes_the_auxiliary_group(tmp_path):
    server = make_server(
        tmp_path, {"plain": contract_with(), "both": contract_with(AUX), "cleaned": contract_with(CLEANUP)}
    )
    generations = [LOOPED, "profit rose"]
    rows = []
    for profile in ("plain", "both", "cleaned"):
        for index, text in enumerate(generations):
            verified = asyncio.run(server.verify(verify_request(profile, index, text))).model_dump(mode="json")
            assert verified["generation"] == text  # verify keeps the model's text for every profile
            rows.append(verified | {"_ng_task_index": len(rows), "_ng_rollout_index": 0})
    key = asyncio.run(server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))).key_metrics
    # Mean of 950 and 0 for the original text, 0 for the cleaned text.
    assert key["audio/plain/pass@1/wer"] == pytest.approx(475.0)
    assert key["audio/both/pass@1/wer"] == pytest.approx(475.0)
    assert key["audio/both.loop_cleaned/pass@1/wer"] == pytest.approx(0.0)
    assert key["audio/both.loop_cleaned/pass@1/num_entries"] == 2
    assert key["audio/cleaned/pass@1/wer"] == pytest.approx(0.0)
    assert not [name for name in key if name.startswith(("audio/plain.", "audio/cleaned."))]


# --- startup validation -----------------------------------------------------------------------------------------------


def test_startup_rejects_both_loop_settings(tmp_path):
    with pytest.raises(ValueError, match=r"Profile bad is invalid: .*exclude each other"):
        make_server(tmp_path, {"bad": contract_with(AUX, CLEANUP)})


@pytest.mark.parametrize("setting", ["report_loop_cleaned", "cleanup_generation_loops"])
def test_startup_rejects_a_value_that_is_not_a_boolean(tmp_path, setting):
    with pytest.raises(ValueError, match=rf"Profile bad is invalid: .*{setting} must be true or false"):
        make_server(tmp_path, {"bad": contract_with(f"++eval_config.{setting}=maybe")})


def test_startup_rejects_a_misspelled_option_name(tmp_path):
    with pytest.raises(ValueError, match="Profile bad is invalid: .*report_loop_clened"):
        make_server(tmp_path, {"bad": contract_with("++eval_config.report_loop_clened=true")})


def test_startup_rejects_the_auxiliary_group_on_a_judged_profile(tmp_path):
    judged = {
        "skills": {"METRICS_TYPE": "audio", "EVAL_ARGS": AUX},
        "judge_prompt_template": {"user": "{generation}"},
    }
    with pytest.raises(ValueError, match="Profile j is judged, so .*report_loop_cleaned is not supported"):
        make_server(tmp_path, {"j": judged}, judge_model_server=JUDGE_SERVER)
    make_server(tmp_path, {"j": judged | {"skills": {"METRICS_TYPE": "audio"}}}, judge_model_server=JUDGE_SERVER)


def test_startup_rejects_a_profile_name_inside_the_auxiliary_namespace(tmp_path):
    profiles = {"p": contract_with(AUX), "p.loop_cleaned-x": contract_with()}
    with pytest.raises(ValueError, match="collides with the loop-cleaned groups"):
        make_server(tmp_path, profiles)
    make_server(tmp_path, {"p": contract_with(), "p.loop_cleaned": contract_with()})
