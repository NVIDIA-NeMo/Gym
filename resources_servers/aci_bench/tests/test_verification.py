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

"""The scoring module on its own: no server, no judge, no model call."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from resources_servers.aci_bench.verification import (
    CRITERIA,
    EMPTY_ANSWER,
    KEY_METRICS,
    ROUGE_TYPES,
    aggregate_metrics,
    answer_text,
    empty_answer_scores,
    jury_prompt,
    key_metrics,
    last_assistant_text,
    parse_json_object,
    score_grades,
    unscored,
)


def message(content, role="assistant"):
    return SimpleNamespace(type="message", role=role, content=content)


def grade(judge, accuracy, completeness, clarity):
    scores = {"accuracy": accuracy, "completeness": completeness, "clarity": clarity}
    return {
        "judge": judge,
        **{criterion: {"score": score, "explanation": "ok"} for criterion, score in scores.items()},
    }


def test_the_module_imports_without_the_server_runtime():
    root = Path(__file__).resolve().parents[3]
    code = """
import sys
import resources_servers.aci_bench.verification as verification
loaded = [name for name in ("fastapi", "uvicorn", "nemo_gym.server_runtime", "resources_servers.aci_bench.app") if name in sys.modules]
assert not loaded, loaded
assert verification.parse_ratings('{"accuracy": {"score": 4, "explanation": "a"}, "completeness": {"score": 4, "explanation": "b"}, "clarity": {"score": 5, "explanation": "c"}}')["clarity"]["score"] == 5
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_score_grades_is_the_flat_mean_of_all_ratings_and_maps_it_onto_the_reward():
    scores = score_grades([grade("a", 5, 4, 5), grade("b", 4, 4, 5), grade("c", 3, 2, 4)])
    assert scores["jury_score"] == pytest.approx(36 / 9)
    assert scores["reward"] == pytest.approx((36 / 9 - 1) / 4)
    assert (scores["jury_accuracy"], scores["jury_completeness"], scores["jury_clarity"]) == pytest.approx(
        (4, 10 / 3, 14 / 3)
    )
    assert scores["judge_scores"] == pytest.approx({"a": 14 / 3, "b": 13 / 3, "c": 3})


@pytest.mark.parametrize("rating, reward", [(1, 0.0), (3, 0.5), (5, 1.0)])
def test_the_reward_spans_zero_to_one(rating, reward):
    assert score_grades([grade("a", rating, rating, rating)])["reward"] == reward


def test_an_empty_answer_takes_the_lowest_rating_and_an_unrated_row_takes_none():
    empty, masked = empty_answer_scores(), unscored()
    assert empty["jury_score"] == 1.0 and empty["reward"] == 0.0 and empty["judge_scores"] == {}
    assert all(empty[f"jury_{criterion}"] == 1.0 for criterion in CRITERIA)
    assert all(empty[name] == 0.0 for name in ROUGE_TYPES)
    assert masked["jury_score"] is None and masked["reward"] == 0.0 and masked["judge_scores"] == {}
    assert all(masked[f"jury_{criterion}"] is None for criterion in CRITERIA)
    assert all(masked[name] is None for name in ROUGE_TYPES)
    assert empty.keys() == masked.keys()


def test_the_answer_is_the_last_assistant_message_without_reasoning():
    parts = [
        SimpleNamespace(type="output_text", text="<think>plan</think>NOTE "),
        {"type": "refusal", "refusal": "no"},
    ]
    response = SimpleNamespace(output=[message("first"), SimpleNamespace(type="reasoning"), message(parts)])
    assert last_assistant_text(response) == "<think>plan</think>NOTE no"
    assert answer_text(response) == "NOTE no"
    assert answer_text(SimpleNamespace(output=[message("a string answer")])) == "a string answer"
    assert answer_text(SimpleNamespace(output=[message("from the user", role="user")])) == ""
    assert answer_text(SimpleNamespace(output=[message("reasoning that never closed</think>NOTE")])) == "NOTE"
    assert answer_text(SimpleNamespace(output=[message("NOTE<thinking>cut off")])) == "NOTE"


def test_a_judge_reply_nested_too_deeply_to_read_is_no_json_object():
    for reply in ("[" * 20000, '{"a": ' * 20000):
        with pytest.raises(ValueError, match="did not contain a JSON object"):
            parse_json_object(reply)


def test_the_jury_prompt_carries_the_three_inputs_once_each():
    prompt = jury_prompt("DIALOGUE {RESPONSE}", "ANSWER {GOLD_RESPONSE}", "REFERENCE")
    assert prompt.count("DIALOGUE {RESPONSE}") == 1
    assert prompt.count("ANSWER {GOLD_RESPONSE}") == 1
    assert prompt.count("REFERENCE") == 1


def test_aggregate_metrics_and_key_metrics():
    rated = {"judge_scores": {"a": 4.0, "b": 5.0}, "failure_kind": None}
    empty = {"judge_scores": {}, "failure_kind": EMPTY_ANSWER}
    masked = {"judge_scores": {"a": 1.0}, "failure_kind": "judge_failed", "mask_sample": True}
    metrics = aggregate_metrics([[rated, empty], [rated, masked]])
    assert metrics == {"jury_score/a": 4.0, "jury_score/b": 5.0, "empty_answer_rate": pytest.approx(1 / 3)}
    assert aggregate_metrics([[masked]]) == {}
    agent_metrics = {key: 4.0 for key in KEY_METRICS} | {"mean/reward": 0.75}
    assert key_metrics(agent_metrics) == {key: 4.0 for key in KEY_METRICS}
    assert key_metrics({"mean/reward": 0.75}) == {}
