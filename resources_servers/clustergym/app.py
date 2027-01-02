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
the text of every answer. ``/verify`` runs the cluster on to the end of the episode and returns ClusterGym's reward,
next to the reward of the same scenario left to its autopilot. It reads the session, never the model's reply.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path
from time import monotonic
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
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import SESSION_EXPIRED, SESSION_LOST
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


logger = logging.getLogger(__name__)

NO_GAME = (
    "This session has no ClusterGym game: it was never seeded, has ended, or was dropped after an error or idling"
)
TOOL_FAILED = "The ClusterGym server failed on this call and dropped the game"
LONGEST_SWEEP_INTERVAL_SECONDS = 600.0


class ClusterGymResourcesServerConfig(BaseResourcesServerConfig):
    # The score is the state of the session, which a stored rollout does not hold.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED

    session_ttl_seconds: float = Field(
        default=21600,
        gt=0,
        allow_inf_nan=False,
        description="A game without a call for this long is dropped. Keep it above the episode timeout.",
    )


class ClusterGymSeedRequest(TaskData, BaseSeedSessionRequest):
    pass


class ClusterGymVerifyRequest(TaskData, BaseVerifyRequest):
    pass


class ClusterGymVerifyResponse(ClusterGymVerifyRequest, BaseVerifyResponse):
    # All None when the session was lost.
    calls_used: int | None = None
    # ClusterGym's reward for the same scenario when nobody makes a call, and the reward minus that.
    autopilot_reward: float | None = None
    gain_over_autopilot: float | None = None


def new_game(task: TaskData) -> Session:
    return Session(generate(task.level, v2_seed(task.level, SPLIT, task.position), V2_CONFIG))


def final_reward(game: Session) -> float:
    """Run the cluster on to the end of the episode and score it with ClusterGym's reward."""
    game.finish()
    return reward(game.hidden.scenario, game.hidden.state)


def score(game: Session, untouched: Session) -> dict[str, float]:
    """The reward of the game, next to that of the same world without a single call."""
    earned, autopilot = final_reward(game), final_reward(untouched)
    return {"reward": earned, "autopilot_reward": autopilot, "gain_over_autopilot": earned - autopilot}


class ClusterGymResourcesServer(SimpleResourcesServer):
    config: ClusterGymResourcesServerConfig
    seed_request_model = ClusterGymSeedRequest

    _games: dict[str, Session] = PrivateAttr(default_factory=dict)
    # When each game was last used, and until when a dropped idle game is reported as expired rather than lost.
    _last_used: dict[str, float] = PrivateAttr(default_factory=dict)
    _expired: dict[str, float] = PrivateAttr(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            sweep = asyncio.create_task(self._sweep_idle_games())
            try:
                async with parent_lifespan(app):
                    yield
            finally:
                sweep.cancel()
                with suppress(asyncio.CancelledError):
                    await sweep

        app.router.lifespan_context = lifespan
        # Every name reaches ClusterGym, which charges a call to a tool that does not exist. Last, so that the routes
        # registered above win.
        app.post("/{tool_name}")(self.call_tool)
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._games

    async def initialize_session_state(self, session_id: str, body: ClusterGymSeedRequest) -> None:
        self._games[session_id] = new_game(body)
        self._last_used[session_id] = monotonic()
        self._expired.pop(session_id, None)

    async def release_session_state(self, session_id: str) -> None:
        self._games.pop(session_id, None)
        self._last_used.pop(session_id, None)

    async def _sweep_idle_games(self) -> None:
        while True:
            await asyncio.sleep(min(LONGEST_SWEEP_INTERVAL_SECONDS, self.config.session_ttl_seconds))
            try:
                await self.drop_idle_games()
            except Exception:
                logger.exception("The sweep of idle ClusterGym games failed and will run again")

    async def drop_idle_games(self) -> None:
        """Drop the games of sessions that were seeded and then abandoned without a verify or a close."""
        ttl = self.config.session_ttl_seconds
        for session_id in list(self._games):
            async with self.session_lock(session_id):
                if monotonic() - self._last_used.get(session_id, monotonic()) > ttl:
                    await self.release_session_state(session_id)
                    self._expired[session_id] = monotonic() + ttl
                    logger.warning("Dropped an idle ClusterGym game (session %s)", session_id)
        now = monotonic()
        self._expired = {session_id: until for session_id, until in self._expired.items() if until > now}

    def _lost_kind(self, session_id: str) -> str:
        return SESSION_EXPIRED if session_id in self._expired else SESSION_LOST

    async def call_tool(self, request: Request, tool_name: str) -> PlainTextResponse:
        """Make one call. ClusterGym gets the body as raw text, so it also judges and charges a malformed one."""
        session_id = request.session[SESSION_ID_KEY]
        arguments = (await request.body()).decode("utf-8", errors="replace")
        async with self.session_lock(session_id):
            game = self._games.get(session_id)
            if game is None:
                raise ResourcesSessionLostError(NO_GAME, failure_kind=self._lost_kind(session_id))
            self._last_used[session_id] = monotonic()
            try:
                result = use_tool(game, tool_name, arguments)
                text = answer_text(result, Format.EVENTS)
            except Exception as error:
                # The agent goes on after a failed call, so a game that may be half changed would still be scored.
                # Without the game, its verify is masked. The reply holds no detail, because the model reads it.
                await self.release_session_state(session_id)
                logger.exception("ClusterGym failed on a call to %r (session %s)", tool_name, session_id)
                raise HTTPException(500, TOOL_FAILED) from error
            headers = {}
            if result.error is not None:
                headers[TOOL_ERROR_HEADER] = "true"
            if game.is_over:
                # No calls or no time left: the agent stops here instead of asking the model again.
                headers[END_ACTIVATION_HEADER] = "true"
            return PlainTextResponse(text, headers=headers)

    async def verify(self, request: Request, body: ClusterGymVerifyRequest) -> ClusterGymVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                outcome: dict[str, Any] = dict(
                    lost_session_verification(NO_GAME, failure_kind=self._lost_kind(session_id))
                )
            elif verification.is_live:
                game = self._games[session_id]
                calls_used = V2_CONFIG.call_limit - game.calls_left
                outcome = score(game, Session(game.hidden.scenario)) | {"calls_used": calls_used}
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
        self._game = self._start(body)

    def verify(self, body: _FixtureRequest) -> dict[str, float]:
        if self._game is None:
            self.seed(body)
        for call in body.tool_calls:
            use_tool(self._game, call.name, call.arguments)
        return score(self._game, self._start(body))

    @staticmethod
    def _start(body: _FixtureRequest) -> Session:
        return fixture_game() if body.task is None else new_game(body.task)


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
