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
"""ClusterGym resources server.

Each session holds one ClusterGym version 2 game, built by ``/seed_session`` from the task's level and position. The
model's calls go through ``POST /{tool_name}`` to ClusterGym's own tool layer, which judges and charges them and writes
the text of every answer. ``/verify`` runs the cluster on to the end of the episode and returns ClusterGym's reward. It
reads the session, never the model's reply.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from clustergym import engine
from clustergym.benchmark import V2_CONFIG, v2_seed
from clustergym.engine.jobs import resume_running
from clustergym.engine.workspace import Workspace
from clustergym.llm.formats import Format, answer_text
from clustergym.llm.tools import use_tool
from clustergym.reward import reward
from clustergym.scenario import JobSpec, Priority, Scenario
from clustergym.scenarios import generate
from clustergym.session import Session
from clustergym.state import JobStatus
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_ERROR_HEADER,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.clustergym.task_data import SPLIT, TaskData


NO_SESSION = "No seeded ClusterGym session"


class ClusterGymResourcesServerConfig(BaseResourcesServerConfig):
    # The score is the state of the session, which a stored rollout does not hold.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED


class ClusterGymSeedRequest(TaskData, BaseSeedSessionRequest):
    pass


class ClusterGymVerifyRequest(TaskData, BaseVerifyRequest):
    pass


class ClusterGymVerifyResponse(ClusterGymVerifyRequest, BaseVerifyResponse):
    # None when the session was lost.
    calls_used: int | None = None


def new_game(task: TaskData) -> Session:
    return Session(generate(task.level, v2_seed(task.level, SPLIT, task.position), V2_CONFIG))


def final_reward(game: Session) -> float:
    """Run the cluster on to the end of the episode and score it with ClusterGym's reward."""
    game.finish()
    return reward(game.hidden.scenario, game.hidden.state)


class ClusterGymResourcesServer(SimpleResourcesServer):
    config: ClusterGymResourcesServerConfig
    seed_request_model = ClusterGymSeedRequest

    _games: dict[str, Session] = PrivateAttr(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        # Every name reaches ClusterGym, which charges a call to a tool that does not exist. Last, so that the routes
        # registered above win.
        app.post("/{tool_name}")(self.call_tool)
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._games

    async def initialize_session_state(self, session_id: str, body: ClusterGymSeedRequest) -> None:
        self._games[session_id] = new_game(body)

    async def release_session_state(self, session_id: str) -> None:
        self._games.pop(session_id, None)

    async def call_tool(self, request: Request, tool_name: str) -> PlainTextResponse:
        """Make one call. ClusterGym gets the body as raw text, so it also judges and charges a malformed one."""
        session_id = request.session[SESSION_ID_KEY]
        arguments = (await request.body()).decode("utf-8", errors="replace")
        async with self.session_lock(session_id):
            game = self._games.get(session_id)
            if game is None:
                raise ResourcesSessionLostError(f"{NO_SESSION} for this tool call")
            result = use_tool(game, tool_name, arguments)
            headers = {}
            if result.error is not None:
                headers[TOOL_ERROR_HEADER] = "true"
            if game.is_over:
                # No calls or no time left: the agent stops here instead of asking the model again.
                headers[END_ACTIVATION_HEADER] = "true"
            return PlainTextResponse(answer_text(result, Format.EVENTS), headers=headers)

    async def verify(self, request: Request, body: ClusterGymVerifyRequest) -> ClusterGymVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                outcome: dict[str, Any] = dict(lost_session_verification(f"{NO_SESSION} for this verify"))
            elif verification.is_live:
                game = self._games[session_id]
                calls_used = V2_CONFIG.call_limit - game.calls_left
                outcome = {"reward": final_reward(game), "calls_used": calls_used}
                verification.retain(outcome)
            else:
                outcome = verification.retained
        return ClusterGymVerifyResponse(**(body.model_dump() | outcome))


# --- Verifier fixture: not a task, and never served to a model ---


def fixture_game() -> Session:
    """A FIXTURE world in which ClusterGym's reward can reach both ends of its range.

    One high-priority job fills the whole cluster, nothing breaks, and there are no automatic saves. The job is already
    loaded at minute 0, because no played game can reach 1.0: a job must load for at least a minute before it starts.
    The start state is made as ClusterGym's own test of the reward's upper end makes it. Left alone, the world is worth
    1.0. Holding the job, which has no save, loses all its work and is worth 0.0.
    """
    machines = tuple(range(max(V2_CONFIG.job_machine_counts)))
    config = replace(V2_CONFIG, machine_count=len(machines), autosave_interval_minutes=None)
    job = JobSpec(id=0, machines=len(machines), size_minutes=2 * config.episode_minutes, priority=Priority.HIGH)
    scenario = Scenario(config=config, seed=0, level="fixture", jobs=(job,), faults=())
    world = Workspace(scenario, engine.initial_state(scenario))
    world.jobs[job.id] = world.jobs[job.id]._replace(status=JobStatus.RUNNING, machines=machines)
    for machine in machines:
        world.machines[machine] = world.machines[machine]._replace(job=job.id)
    resume_running(world, job.id)
    return Session(scenario, world.freeze())


class _FixtureToolCall(BaseModel):
    name: str
    arguments: str


class _FixtureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A scenario of the train split, or None for the fixture world.
    task: TaskData | None
    tool_calls: list[_FixtureToolCall]


class _FixtureVerifier:
    """Play the calls with the production tools and score the session with the production reward."""

    def __init__(self) -> None:
        self._game: Session | None = None

    def seed(self, body: _FixtureRequest) -> None:
        self._game = fixture_game() if body.task is None else new_game(body.task)

    def verify(self, body: _FixtureRequest) -> float:
        if self._game is None:
            self.seed(body)
        for call in body.tool_calls:
            use_tool(self._game, call.name, call.arguments)
        return final_reward(self._game)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_FixtureVerifier,
    request_model=_FixtureRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    reseed=_FixtureVerifier.seed,
)


if __name__ == "__main__":
    ClusterGymResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = ClusterGymResourcesServer.run_webserver()  # noqa: F401
