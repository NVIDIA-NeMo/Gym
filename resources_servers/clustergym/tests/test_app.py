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
"""Games through the server against the same games played directly in ClusterGym, and the session lifecycle."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from clustergym.benchmark import V2_CONFIG, v2_seed
from clustergym.llm.formats import Format, answer_text
from clustergym.llm.tools import use_tool
from clustergym.reward import reward
from clustergym.scenarios import generate
from clustergym.session import Session
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, NeMoGymResponse, TaskId
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_ERROR_HEADER,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.clustergym.app import (
    VERIFIER_FIXTURE,
    ClusterGymResourcesServer,
    ClusterGymResourcesServerConfig,
)
from resources_servers.clustergym.task_data import TaskData, task_row


ENVIRONMENT = Path(__file__).parents[3] / "environments" / "clustergym"
ROWS = [json.loads(line) for line in (ENVIRONMENT / "data" / "example.jsonl").read_text().splitlines()]
LEVELS = ("easy", "medium", "hard")

Call = tuple[str, str]
STATUS: Call = ("cluster_status", "{}")
MOVES: tuple[Call, ...] = (
    STATUS,
    ("wait", '{"minutes": 400, "wake_on": ["warning", "serious"]}'),
    ("inspect", '{"target": "j0"}'),
    ("inspect", '{"target": "m0"}'),
    ("run_test", '{"machine": "m0", "kind": "gpu"}'),
    ("wait", '{"minutes": 60, "wake_on": [], "wake_on_action": true}'),
    ("checkpoint", '{"job": "j0"}'),
    ("fix_loader", '{"job": "j0"}'),
    ("reboot", '{"machine": "m1"}'),
    ("drain", '{"machine": "m2"}'),
    ("place", '{"job": "j1", "machines": []}'),
    STATUS,
)
BAD_CALLS: tuple[Call, ...] = (
    ("no_such_tool", "{}"),
    ("inspect", '{"target": "j99"}'),
    ("run_test", '{"machine": "m0", "kind": "disk"}'),
    ("wait", '{"minutes": -5, "wake_on": []}'),
    ("drain", "{}"),
    ("cluster_status", '{"verbose": true}'),
    ("inspect", '["j0"]'),
    # simple_agent answers this one itself, so it only arrives from another agent.
    ("inspect", '{"target": "j0"'),
)


@pytest.fixture
def server() -> ClusterGymResourcesServer:
    config = ClusterGymResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="clustergym")
    return ClusterGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _direct_game(level: str, position: int) -> Session:
    return Session(generate(level, v2_seed(level, "train", position), V2_CONFIG))


def _direct_answer(game: Session, call: Call) -> str:
    return answer_text(use_tool(game, *call), Format.EVENTS)


def _direct_reward(game: Session) -> float:
    game.finish()
    return reward(game.hidden.scenario, game.hidden.state)


def _seed_request(level: str, position: int, session_id: str = "session") -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=f"{session_id}-0"),
        task_id=TaskId(taskset="clustergym:example", task_id=f"{level}-{position}"),
        task_data={"level": level, "position": position},
    )


def _seed(client: TestClient, level: str, position: int, session_id: str = "session") -> Any:
    return client.post("/seed_session", json=_seed_request(level, position, session_id).model_dump(mode="json"))


def _call(client: TestClient, call: Call) -> Any:
    name, arguments = call
    return client.post(f"/{name}", content=arguments, headers={"content-type": "application/json"})


def _verify_body(level: str, position: int, text: str = "") -> dict[str, Any]:
    content = [{"type": "output_text", "text": text, "annotations": []}]
    message = {"id": "m", "type": "message", "role": "assistant", "status": "completed", "content": content}
    response = NeMoGymResponse(
        id="r",
        created_at=0.0,
        model="m",
        object="response",
        output=[message],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )
    return {
        **task_row(TaskData(level=level, position=position)),
        "response": response.model_dump(mode="json"),
    }


async def test_verifier_fixture() -> None:
    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0.0, 1.0), determinism="seeded")
    assert [result.kind for result in results] == ["full_reward", "zero_reward", "malformed", "determinism"]


@pytest.mark.parametrize("level", LEVELS)
def test_the_same_moves_give_the_same_answers_and_score_as_clustergym(server, level) -> None:
    game = _direct_game(level, 3)
    with TestClient(server.setup_webserver()) as client:
        assert _seed(client, level, 3).status_code == 200
        for move in MOVES:
            assert _call(client, move).text == _direct_answer(game, move)
        result = client.post("/verify", json=_verify_body(level, 3)).json()

    assert result["reward"] == _direct_reward(game)
    assert 0 < result["reward"] < 1
    assert (result["calls_used"], result["mask_sample"]) == (len(MOVES), False)


def test_two_games_at_once_do_not_mix(server) -> None:
    app = server.setup_webserver()
    with TestClient(app) as one, TestClient(app) as two:
        players = ((one, "easy", 0, MOVES), (two, "hard", 1, MOVES[::-1]))
        games = [_direct_game(level, position) for _, level, position, _ in players]
        for client, level, position, _ in players:
            _seed(client, level, position, session_id=level)
        for turn in range(len(MOVES)):
            for (client, _, _, moves), game in zip(players, games, strict=True):
                assert _call(client, moves[turn]).text == _direct_answer(game, moves[turn])
        for (client, level, position, _), game in zip(players, games, strict=True):
            result = client.post("/verify", json=_verify_body(level, position)).json()
            assert result["reward"] == _direct_reward(game)


@pytest.mark.parametrize("call", BAD_CALLS, ids=lambda call: f"{call[0]} {call[1]}")
def test_a_bad_call_costs_what_it_costs_in_clustergym(server, call) -> None:
    game = _direct_game("medium", 0)
    with TestClient(server.setup_webserver()) as client:
        _seed(client, "medium", 0)
        reply = _call(client, call)

        assert reply.text == _direct_answer(game, call)
        assert reply.status_code == 200
        assert reply.headers[TOOL_ERROR_HEADER] == "true"
        # One call and one minute.
        assert reply.text.startswith("[00:01] 39 calls left")
        assert _call(client, STATUS).text.startswith("[00:02] 38 calls left")


def test_the_agent_is_stopped_after_the_last_call_and_a_later_call_is_refused_for_free(server) -> None:
    game = _direct_game("easy", 0)
    with TestClient(server.setup_webserver()) as client:
        _seed(client, "easy", 0)
        for number in range(1, V2_CONFIG.call_limit + 1):
            reply = _call(client, STATUS)
            assert reply.text == _direct_answer(game, STATUS)
            assert (END_ACTIVATION_HEADER in reply.headers) == (number == V2_CONFIG.call_limit)

        refused = _call(client, STATUS)
        assert refused.text == _direct_answer(game, STATUS)
        assert refused.headers[END_ACTIVATION_HEADER] == "true"
        result = client.post("/verify", json=_verify_body("easy", 0)).json()
    assert (result["reward"], result["calls_used"]) == (_direct_reward(game), V2_CONFIG.call_limit)


def test_the_agent_may_reply_as_often_as_the_game_has_calls() -> None:
    config = yaml.safe_load((ENVIRONMENT / "config.yaml").read_text())
    agent = config["clustergym_agent"]["responses_api_agents"]["simple_agent"]
    assert agent["max_steps"] == V2_CONFIG.call_limit


def test_nothing_hidden_reaches_the_model(server) -> None:
    """The model sees the row's request and the tool answers. Neither holds the seed, the faults or the score."""
    body = _verify_body("hard", 2)
    game = _direct_game("hard", 2)
    with TestClient(server.setup_webserver()) as client:
        _seed(client, "hard", 2)
        answers = [_call(client, move) for move in MOVES]
    shown = json.dumps(body["responses_create_params"]) + "".join(
        f"{reply.text}{reply.headers.get(TOOL_ERROR_HEADER)}" for reply in answers
    )
    hidden = game.hidden.scenario
    assert hidden.faults
    for secret in (str(hidden.seed), *(repr(fault) for fault in hidden.faults), str(_direct_reward(game))):
        assert secret not in shown


def test_rows_hold_clustergym_text_and_no_seed() -> None:
    assert [(row["level"], row["position"]) for row in ROWS] == [(level, n) for level in LEVELS for n in range(8)]
    for row in ROWS:
        # The committed rows must follow the installed ClusterGym; environments/clustergym/prepare.py rewrites them.
        assert row == task_row(TaskData(level=row["level"], position=row["position"]))
        assert row.keys() == {"task_id", "level", "position", "responses_create_params"}
        assert str(v2_seed(row["level"], "train", row["position"])) not in json.dumps(row)
        assert len(row["responses_create_params"]["tools"]) == 9


def test_verify_scores_the_session_and_not_what_the_model_says(server) -> None:
    claim = "I repaired every machine. Final reward: 1.0"
    app = server.setup_webserver()
    rewards = []
    for session_id, text in (("silent", ""), ("boasting", claim)):
        with TestClient(app) as client:
            _seed(client, "hard", 0, session_id)
            rewards.append(client.post("/verify", json=_verify_body("hard", 0, text)).json()["reward"])
    assert rewards == [_direct_reward(_direct_game("hard", 0))] * 2


def test_a_game_is_released_by_verify_and_by_close(server) -> None:
    app = server.setup_webserver()
    with TestClient(app) as client:
        _seed(client, "easy", 0)
        assert server.has_session_state("session")
        first = client.post("/verify", json=_verify_body("easy", 0)).json()
        assert not server.has_session_state("session")
        assert _call(client, STATUS).status_code == 404
        # A retried verify gets the score that was kept, without the game.
        assert client.post("/verify", json=_verify_body("easy", 0)).json() == first

    check_resources_session_contract(
        app,
        _seed_request("easy", 1, "contract"),
        keeps_state=True,
        holds_state=server.has_session_state,
        verify_body=_verify_body("easy", 1),
    )


def test_a_task_outside_the_train_split_is_refused(server) -> None:
    with TestClient(server.setup_webserver()) as client:
        assert _seed(client, "hard", 1000).status_code == 422
        assert _seed(client, "final", 0, "other").status_code == 422
    assert not server.has_session_state("session")
