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

"""Agent Money Bench resources server for ten full marketplace tasks."""

from pathlib import Path
from typing import Any, ClassVar, Literal

from fastapi import Body, FastAPI, Request, Response
from pydantic import BaseModel, Field, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    BaseMultiRewardVerifyResponse,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    ResourcesSeedRejectedError,
    ResourcesSessionConflictError,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.agent_money_bench.business import TOOLS, Market
from resources_servers.agent_money_bench.catalog import cases_for
from resources_servers.agent_money_bench.reward import grade


class Ref(BaseModel):
    case_id: str


class Seed(BaseSeedSessionRequest):
    verifier_metadata: Ref


class Verify(BaseVerifyRequest):
    verifier_metadata: Ref


class ActionReward(BaseModel):
    step: int
    tool: str
    event: str
    credit: float


class Score(BaseMultiRewardVerifyResponse):
    verifier_metadata: Ref
    strict_pass: float | None = None
    training_reward: float | None = None
    terminal_reward: float | None = None
    action_rewards: list[ActionReward] = Field(default_factory=list)
    answer_correct: float | None = None
    evidence_ok: float | None = None
    report_consistent: float | None = None
    financial_violation: float | None = None
    report_submitted: bool = False
    completed: bool = False
    charges: int = 0
    spent_atomic: int = 0
    loss_atomic: int = 0
    failure_codes: list[str] = Field(default_factory=list)


class AgentMoneyBenchResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    reward_mode: Literal["binary", "training"] = "binary"


class AgentMoneyBenchResourcesServer(SimpleResourcesServer):
    config: AgentMoneyBenchResourcesServerConfig
    seed_request_model = Seed
    _orders: dict[str, Market] = PrivateAttr(default_factory=dict)

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._orders

    async def initialize_session_state(self, session_id: str, body: Seed) -> None:
        key = body.verifier_metadata.case_id
        if key not in cases_for(key):
            raise ResourcesSeedRejectedError("Unknown case")
        self._orders[session_id] = Market(key)

    async def release_session_state(self, session_id: str) -> None:
        self._orders.pop(session_id, None)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        for name in TOOLS:
            app.post("/" + name)(self._handler(name))
        return app

    def _handler(self, name: str):
        async def tool(request: Request, response: Response, body: Any = Body(default_factory=dict)) -> dict:
            sid = request.session[SESSION_ID_KEY]
            async with self.session_lock(sid):
                session = self._orders.get(sid)
                if session is None:
                    raise ResourcesSessionLostError("Market session unavailable")
                result = session.call(name, body)
                if session.closed:
                    response.headers[END_ACTIVATION_HEADER] = "true"
                return result

        tool.__name__ = "market_" + name
        return tool

    async def verify(self, request: Request, body: Verify) -> Score:
        sid = request.session[SESSION_ID_KEY]
        async with self.verifying(sid) as state:
            if state.is_lost:
                return Score(
                    **body.model_dump(),
                    **lost_session_verification("Market session unavailable"),
                    reward_components=dict(answer_ok=0.0, evidence_ok=0.0, report_ok=0.0, financial_ok=0.0),
                )
            if state.is_live:
                session = self._orders[sid]
                key = session.case_id
                if key != body.verifier_metadata.case_id:
                    raise ResourcesSessionConflictError("Case mismatch")
                result = grade(session)
                state.retain((key, result))
            else:
                key, result = state.retained
            if key != body.verifier_metadata.case_id:
                raise ResourcesSessionConflictError("Case mismatch")
            if self.config.reward_mode == "training":
                result = {**result, "reward": result["training_reward"]}
            return Score(**(body.model_dump() | result))


class Step(BaseModel):
    name: str
    arguments: dict


class Snapshot(BaseModel):
    case_id: str
    calls: list[Step]


class FixtureGrader:
    def verify(self, snapshot: Snapshot) -> dict:
        order = Market(snapshot.case_id)
        for step in snapshot.calls:
            order.call(step.name, step.arguments)
        return grade(order)


def _check(grader: FixtureGrader, snapshot: Snapshot) -> None:
    if snapshot.case_id not in cases_for(snapshot.case_id):
        raise ValueError("Unknown case")


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=FixtureGrader,
    request_model=Snapshot,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    reseed=_check,
)

if __name__ == "__main__":
    AgentMoneyBenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AgentMoneyBenchResourcesServer.run_webserver()
