# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, PrivateAttr, ValidationError, model_validator

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSessionLostError,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


MemoryKey = Annotated[str, Field(min_length=1, max_length=96)]
MemoryValue = Annotated[str, Field(min_length=1, max_length=320)]


class Scenario(BaseModel):
    events: list[str] = Field(min_length=1, max_length=24)
    budget: int = Field(ge=1, le=16)
    initial_memory: dict[MemoryKey, MemoryValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_capacity(self):
        if len(self.initial_memory) > self.budget:
            raise ValueError("Initial records exceed the episode memory budget")
        return self


class SeedRequest(BaseSeedSessionRequest):
    scenario: Scenario


class Decision(BaseModel, extra="forbid"):
    action: Literal["apply", "clarify", "abstain"]
    value: str


class VerifyRequest(BaseVerifyRequest):
    scenario: Scenario
    expected_memory: dict[MemoryKey, MemoryValue]
    expected_decision: Decision
    expected_checkpoints: dict[int, dict[MemoryKey, MemoryValue]] = Field(default_factory=dict)


class WriteRequest(BaseModel, extra="forbid"):
    key: MemoryKey
    value: MemoryValue


class DeleteRequest(BaseModel, extra="forbid"):
    key: MemoryKey


class Episode(BaseModel):
    scenario: Scenario
    cursor: int = 0
    memory: dict[MemoryKey, MemoryValue]
    snapshots: dict[int, dict[MemoryKey, MemoryValue]] = Field(default_factory=dict)

    def advance(self) -> dict:
        if self.cursor >= len(self.scenario.events):
            return {"done": True}
        self.snapshots[self.cursor] = dict(self.memory)
        event = self.scenario.events[self.cursor]
        self.cursor += 1
        return {"event": event, "remaining": len(self.scenario.events) - self.cursor}

    def write(self, body: WriteRequest) -> dict:
        if body.key not in self.memory and len(self.memory) >= self.scenario.budget:
            return {"error": "Memory budget exceeded. Delete a record first."}
        self.memory[body.key] = body.value
        return {"stored": body.key}

    def delete(self, body: DeleteRequest) -> dict:
        self.memory.pop(body.key, None)
        return {"deleted": body.key}


def score(body: VerifyRequest, episode: Episode) -> float:
    try:
        decision = Decision.model_validate_json(body.response.output_text)
    except ValidationError:
        return 0.0
    checkpoints_match = all(
        episode.snapshots.get(index) == memory for index, memory in body.expected_checkpoints.items()
    )
    complete = episode.cursor == len(episode.scenario.events)
    return float(
        complete
        and checkpoints_match
        and decision == body.expected_decision
        and episode.memory == body.expected_memory
    )


def result_fields(body: VerifyRequest) -> dict:
    return body.model_dump(exclude={"expected_memory", "expected_decision", "expected_checkpoints", "operations"})


class MemoryResourcesConfig(BaseResourcesServerConfig):
    pass


class MemoryResourcesServer(SimpleResourcesServer):
    config: MemoryResourcesConfig
    seed_request_model = SeedRequest
    _episodes: dict[str, Episode] = PrivateAttr(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/next_event")(self.next_event)
        app.post("/read_memory")(self.read_memory)
        app.post("/write_memory")(self.write_memory)
        app.post("/delete_memory")(self.delete_memory)
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._episodes

    async def initialize_session_state(self, session_id: str, body: SeedRequest) -> None:
        self._episodes[session_id] = Episode(scenario=body.scenario, memory=dict(body.scenario.initial_memory))

    def episode(self, request: Request) -> Episode:
        episode = self._episodes.get(request.session[SESSION_ID_KEY])
        if episode is None:
            raise ResourcesSessionLostError("Memory episode was not seeded or has expired")
        return episode

    async def next_event(self, request: Request) -> dict:
        return self.episode(request).advance()

    async def read_memory(self, request: Request) -> dict:
        episode = self.episode(request)
        return {"records": dict(episode.memory), "capacity": episode.scenario.budget}

    async def write_memory(self, request: Request, body: WriteRequest) -> dict:
        return self.episode(request).write(body)

    async def delete_memory(self, request: Request, body: DeleteRequest) -> dict:
        return self.episode(request).delete(body)

    async def release_session_state(self, session_id: str) -> None:
        self._episodes.pop(session_id, None)

    async def verify(self, request: Request, body: VerifyRequest) -> BaseVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                fields = lost_session_verification("Memory episode state is unavailable.")
            else:
                if verification.is_live:
                    reward = score(body, self._episodes[session_id])
                    verification.retain(reward)
                else:
                    reward = verification.retained
                fields = {"reward": reward}
            return BaseVerifyResponse(**(result_fields(body) | fields))


class FixtureRequest(VerifyRequest):
    operations: list[WriteRequest | DeleteRequest | Literal["next_event"]]


class FixtureVerifier:
    async def verify(self, body: FixtureRequest) -> BaseVerifyResponse:
        episode = Episode(scenario=body.scenario, memory=dict(body.scenario.initial_memory))
        for operation in body.operations:
            if operation == "next_event":
                episode.advance()
            elif isinstance(operation, WriteRequest):
                episode.write(operation)
            else:
                episode.delete(operation)
        return BaseVerifyResponse(**result_fields(body), reward=score(body, episode))


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=FixtureVerifier,
    request_model=FixtureRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    MemoryResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = MemoryResourcesServer.run_webserver()  # noqa: F401
