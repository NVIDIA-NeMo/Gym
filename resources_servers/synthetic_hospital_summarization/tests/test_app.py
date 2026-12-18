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

import asyncio
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.data import apply_prompt_to_row, load_prompt_config
from nemo_gym.verification import exercise_verifier_fixture, load_verifier_fixture
from resources_servers.synthetic_hospital_summarization.app import (
    VERIFIER_FIXTURE,
    SyntheticHospitalSummarizationResourcesServer,
    SyntheticHospitalSummarizationResourcesServerConfig,
    SyntheticHospitalSummarizationVerifier,
    SyntheticHospitalSummarizationVerifyRequest,
)
from resources_servers.synthetic_hospital_summarization.verification import EMPTY_ANSWER


SERVER_DIR = Path(__file__).resolve().parents[1]
ROOT = SERVER_DIR.parents[1]
FULL_SUMMARY = (
    "A 52-year-old man presented with polyuria and an elevated hemoglobin A1c. Hypertension persisted at both "
    "visits, and albuminuria was found at follow-up."
)


def request(text=None, **fields):
    data = copy.deepcopy(load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request) | fields
    if text is not None:
        data["response"]["output"][0]["content"][0]["text"] = text
    return SyntheticHospitalSummarizationVerifyRequest.model_validate(data)


def verify(body):
    return asyncio.run(SyntheticHospitalSummarizationVerifier().verify(body))


def test_onboarding_fixture():
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="stochastic",
        )
    )


def test_the_reward_is_the_share_of_must_include_findings_mentioned():
    full = verify(request(json.dumps({"summary": FULL_SUMMARY})))
    assert full.reward == full.finding_recall == 1.0 and full.omission_rate == 0.0
    assert (full.findings_present, full.findings_total) == (4, 4)
    assert full.summary == FULL_SUMMARY and full.summary_words == len(FULL_SUMMARY.split())
    assert full.failure_kind is None and full.mask_sample is False and full.evaluation_completed is True
    half = verify(request(json.dumps({"summary": "Polyuria and hypertension were noted at the first visit."})))
    assert half.reward == 0.5 and half.omission_rate == 0.5 and half.findings_present == 2


def test_an_answer_without_json_is_scored_as_the_summary():
    plain = verify(request(FULL_SUMMARY))
    assert plain.reward == 1.0 and plain.summary == FULL_SUMMARY


@pytest.mark.parametrize("wrapper", ["{answer}", "Here is the summary: {answer} That is all."])
def test_an_answer_with_a_number_too_long_to_convert_is_scored_as_the_summary_itself(wrapper):
    answer = wrapper.format(answer='{"summary": "' + FULL_SUMMARY + '", "unused": ' + "9" * 5000 + "}")
    result = verify(request(answer))
    assert result.summary == answer and result.reward == 1.0
    assert result.failure_kind is None and result.evaluation_completed is True


def test_reasoning_left_in_the_answer_is_not_scored():
    hidden = verify(request(f"<think>{FULL_SUMMARY}</think>" + json.dumps({"summary": "Seen twice in clinic."})))
    assert hidden.reward == 0.0 and hidden.summary == "Seen twice in clinic."


@pytest.mark.parametrize(
    "text", ["", "  \n", "<think>only reasoning, no summary</think>", "<think>cut off before the summary"]
)
def test_an_empty_answer_scores_zero_and_is_named(text):
    empty = verify(request(text))
    assert empty.reward == 0.0 and empty.finding_recall == 0.0 and empty.omission_rate == 1.0
    assert empty.rouge_l == 0.0 and empty.summary_words == 0 and empty.summary == ""
    assert empty.failure_kind == EMPTY_ANSWER and empty.mask_sample is False


@pytest.mark.parametrize(
    "incomplete, flagged",
    [({"reason": "max_output_tokens"}, True), ({"reason": "content_filter"}, False), (None, False)],
)
def test_a_cut_off_answer_is_scored_and_flagged(incomplete, flagged):
    data = request(json.dumps({"summary": FULL_SUMMARY})).model_dump()
    data["response"]["incomplete_details"] = incomplete
    result = verify(SyntheticHospitalSummarizationVerifyRequest.model_validate(data))
    assert result.answer_truncated is flagged and result.reward == 1.0


def test_reverify_replaces_the_scores_and_clears_an_earlier_failure():
    first = verify(request("")).model_dump()
    assert first["failure_kind"] == EMPTY_ANSWER
    first["response"]["output"][0]["content"][0]["text"] = json.dumps({"summary": FULL_SUMMARY})
    second = verify(SyntheticHospitalSummarizationVerifyRequest.model_validate(first))
    assert second.reward == 1.0 and second.failure_kind is None and second.failure_reason is None
    assert second.summary == FULL_SUMMARY


@pytest.mark.parametrize("field", ["gt_id", "patient_id", "clinical_question", "ehr_text", "must_include_findings"])
def test_task_fields_are_required(field):
    data = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)[0].request
    with pytest.raises(ValidationError, match=field):
        SyntheticHospitalSummarizationVerifyRequest.model_validate({k: v for k, v in data.items() if k != field})


def test_a_task_needs_a_finding_with_a_name():
    with pytest.raises(ValidationError, match="no finding with a name"):
        request(must_include_findings=[{"finding_type": "symptom"}])
    with pytest.raises(ValidationError, match="must_include_findings"):
        request(must_include_findings=[])


def test_server_metrics_are_the_empty_share_and_the_mean_finding_recall():
    config = SyntheticHospitalSummarizationResourcesServerConfig(
        host="127.0.0.1", port=11000, entrypoint="app.py", name="synthetic_hospital_summarization"
    )
    server = SyntheticHospitalSummarizationResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    tasks = [[{"failure_kind": None}], [{"failure_kind": EMPTY_ANSWER}], [{"failure_kind": None, "mask_sample": True}]]
    assert server.compute_metrics(tasks) == {"empty_answer_rate": 0.5}
    assert server.compute_repeat_metrics(tasks) == {"empty_answer_rate": 0.5}
    assert server.get_key_metrics({"mean/finding_recall": 0.4, "mean/reward": 0.4}) == {"mean/finding_recall": 0.4}


def test_shipped_configs_declare_the_source_sampling_and_the_primary_metric():
    benchmark = ROOT / "benchmarks" / "synthetic_hospital_summarization"
    config = yaml.safe_load((benchmark / "config.yaml").read_text(encoding="utf-8"))
    assert config["responses_create_params"] == {"temperature": 0.0, "max_output_tokens": 16384}
    manifest = yaml.safe_load((benchmark / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["primary_metric"] == "mean/finding_recall" and manifest["canonical_split"] == "public"
    server = yaml.safe_load(
        (SERVER_DIR / "configs" / "synthetic_hospital_summarization.yaml").read_text(encoding="utf-8")
    )
    block = server["synthetic_hospital_summarization_resources_server"]["resources_servers"]
    assert block["synthetic_hospital_summarization"]["verified"] is False


def test_example_rows_are_valid_tasks_with_the_benchmark_prompt():
    prompt_config = load_prompt_config(str(ROOT / "benchmarks" / "synthetic_hospital_summarization" / "prompt.yaml"))
    rows = [
        json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 5 and len({row["gt_id"] for row in rows}) == 5
    for row in rows:
        task = {key: value for key, value in row.items() if key != "responses_create_params"}
        assert apply_prompt_to_row(task, prompt_config)["responses_create_params"] == row["responses_create_params"]
        messages = row["responses_create_params"]["input"]
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"].startswith(row["structured_hints"] + "CLINICAL QUESTION: ")
        # The scored findings and the reference narrative are not shown to the policy model as such.
        assert row["reference_summary"] not in messages[1]["content"]


@pytest.mark.parametrize("worker", [False, True])
def test_worker_entrypoint_exports_app_only_for_workers(worker):
    env = os.environ.copy()
    env["NEMO_GYM_EXTRA_ROOTS"] = str(ROOT)
    env["IS_NEMO_GYM_FASTAPI_ENTRYPOINT"] = "resources_servers/synthetic_hospital_summarization/app.py"
    env["NEMO_GYM_FASTAPI_NUM_WORKERS"] = "2"
    if worker:
        env["IS_NEMO_GYM_FASTAPI_WORKER"] = "1"
    else:
        env.pop("IS_NEMO_GYM_FASTAPI_WORKER", None)
    code = """
from nemo_gym.server_runtime import SimpleResourcesServer
SimpleResourcesServer.run_webserver = classmethod(lambda cls: 'worker-app')
import resources_servers.synthetic_hospital_summarization.app as module
assert getattr(module, 'app', None) == ('worker-app' if WORKER else None)
""".replace("WORKER", str(worker))
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
