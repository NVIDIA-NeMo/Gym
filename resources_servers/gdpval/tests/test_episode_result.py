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

import pytest

from nemo_gym.rollouts.rollout_collection import _episode_record
from resources_servers.gdpval.app import GDPValVerifyRequest, GDPValVerifyResponse


def _response(**indices):
    request = GDPValVerifyRequest.model_validate(
        {
            "task_id": "document-task",
            "responses_create_params": {"input": []},
            "response": {
                "id": "resp",
                "created_at": 0,
                "model": "model",
                "object": "response",
                "output": [],
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
            **indices,
        }
    )
    return GDPValVerifyResponse(**request.model_dump(), reward=0.75)


def test_unset_indices_do_not_invalidate_a_typed_episode_result():
    # FastAPI serializes response aliases; the collector owns these index keys.
    payload = _response().model_dump(mode="json", by_alias=True)
    record = _episode_record(
        {
            "episode_id": {"rollout_id": "run", "attempt": 0},
            "task_id": {"taskset": "gdpval", "task_id": "document-task"},
            "result": payload,
            "failure": None,
        }
    )
    assert record["reward"] == 0.75
    for key in ("_ng_task_index", "_ng_rollout_index", "_ng_attempt_index"):
        assert key not in payload


@pytest.mark.parametrize("index", [0, 7])
def test_explicit_indices_still_round_trip(index):
    # A relayed /run row carries the collector's indices into /verify, and the reply echoes them back.
    indices = {key: index for key in ("_ng_task_index", "_ng_rollout_index", "_ng_attempt_index")}
    payload = _response(**indices).model_dump(mode="json", by_alias=True)
    assert {key: payload[key] for key in indices} == indices
