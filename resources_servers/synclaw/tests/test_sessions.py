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

from fastapi.testclient import TestClient

from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.server_runtime import ResourcesSeedSessionRequest, check_resources_session_contract
from resources_servers.synclaw.tests.test_app import _make_server


def _seed(resources_session_id: str) -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=resources_session_id,
        episode_id=EpisodeId(rollout_id="0-0"),
        task_id=TaskId(taskset="synclaw:example", task_id="enamine-0249"),
        task_data={"task_id": "enamine-0249", "target_smiles": "CCO", "system_prompt": "s", "question": "q"},
    )


def test_episode_sessions_follow_the_resources_session_contract(tmp_path) -> None:
    # Tool calls and verify read the task from each request, so an episode session holds nothing.
    check_resources_session_contract(_make_server(tmp_path).setup_webserver(), _seed("contract"), keeps_state=False)


def test_episode_seed_binds_the_session_cookie_and_returns_no_prompt(tmp_path) -> None:
    with TestClient(_make_server(tmp_path).setup_webserver()) as client:
        response = client.post("/seed_session", json=_seed("episode").model_dump(mode="json"))
    assert response.status_code == 200
    assert response.json()["resources_session_id"] == "episode"
    assert "input" not in response.json()
    assert response.cookies
