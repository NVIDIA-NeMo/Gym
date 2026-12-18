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
"""A failure row is saved with references in place of its inline media, and with its saved answer exactly."""

import base64
import copy
import hashlib

import pytest

from nemo_gym.artifacts.rollout_rows import _without_inline_media


IMAGE = base64.b64encode(bytes(range(256)) * 20).decode()  # 5,120 bytes
DATA_URL = f"data:image/png;base64,{IMAGE}"
REFERENCE = f"<omitted image/png: 5120 bytes, sha256 {hashlib.sha256(IMAGE.encode()).hexdigest()}>"


def request_with(*images: str) -> dict:
    """A Responses API request whose user message holds ``images``."""
    return {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": url} for url in images]}]}


def test_every_copy_of_an_image_outside_the_answer_becomes_a_reference():
    # A trajectory repeats an image in each model request after the one that added it.
    calls = [{"model_call_id": f"call-{i}", "request": request_with(*[DATA_URL] * (i + 1))} for i in range(3)]
    row = {
        "_ng_failure_class": "judge_failed",
        "ng_trajectory": {"model_calls": calls},
        "ng_agent_observations": {"records": [{"conversation": [{"content": [{"image_url": {"url": DATA_URL}}]}]}]},
        "responses_create_params": request_with(DATA_URL),
    }

    saved = _without_inline_media(row)

    assert [call["request"] for call in saved["ng_trajectory"]["model_calls"]] == [
        request_with(*[REFERENCE] * (i + 1)) for i in range(3)
    ]
    assert saved["ng_agent_observations"]["records"][0]["conversation"][0]["content"][0] == {
        "image_url": {"url": REFERENCE}
    }
    assert saved["responses_create_params"] == request_with(REFERENCE)
    assert [call["model_call_id"] for call in saved["ng_trajectory"]["model_calls"]] == ["call-0", "call-1", "call-2"]


def test_a_saved_answer_keeps_its_media_at_any_depth():
    answer = {"output": [{"type": "message", "content": []}], "_ng_trajectory": request_with(DATA_URL)}
    row = {
        "_ng_failure_class": "judge_failed",
        "response": answer,
        "_ng_failure_response": answer,
        "_ng_failure_partial_response": answer,
        "_ng_rejudged_failure_observations": {"_ng_failure_partial_response": answer, "evidence": DATA_URL},
    }

    saved = _without_inline_media(row)

    assert saved == row | {
        "_ng_rejudged_failure_observations": {"_ng_failure_partial_response": answer, "evidence": REFERENCE}
    }


def test_short_media_text_data_urls_and_other_values_are_kept():
    row = {
        "_ng_failure_class": "agent_run_error",
        "values": ["data:image/png;base64,iVBORw0KGgo=", "data:text/plain," + "a" * 2000, "x" * 5000, 7, None, True],
    }

    assert _without_inline_media(row) == row


@pytest.mark.parametrize("size", [3000, 3001, 3002], ids=["no padding", "two pad characters", "one pad character"])
def test_the_reference_names_the_decoded_size_and_the_payload_digest(size):
    payload = base64.b64encode(b"\0" * size).decode()

    saved = _without_inline_media({"image": f"data:image/jpeg;base64,{payload}"})

    assert saved == {
        "image": f"<omitted image/jpeg: {size} bytes, sha256 {hashlib.sha256(payload.encode()).hexdigest()}>"
    }


def test_the_row_given_is_not_changed():
    row = {
        "_ng_failure_class": "agent_run_error",
        "ng_trajectory": {"model_calls": [{"request": request_with(DATA_URL)}]},
    }
    before = copy.deepcopy(row)

    _without_inline_media(row)

    assert row == before
