# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BTF-3 open: forecasts of resolved yes/no questions, researched in a frozen corpus and scored with the Brier score.

The tools are upstream's own: each call runs through `futuresearch_btf.Release.call_tool` for the episode's question,
so `search` and `read_page` see only the pages captured in that question's window, and the model gets exactly the text
the reference agent would show it. A row in the closed-book entry is offered `submit_forecast` alone.

The episode is run by the `btf_forecast` Environment Server, which follows the reference agent's turn rule. Before the
last turn it posts `/end_research`, after which the research tools answer with the reference agent's refusal. Once a
forecast is accepted, `GET /task_state` reports that the task has ended.

Evaluation only: BTF-3 open's licence forbids using its questions, resolutions or run files to train a model.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from fastapi import Body, FastAPI, Request, Response
from futuresearch_btf import Release
from futuresearch_btf.agent import OUT_OF_BUDGET
from pydantic import BaseModel, ConfigDict, PrivateAttr

from nemo_gym import PARENT_DIR
from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
from nemo_gym.core import ENVIRONMENT_SERVER_FAILED
from nemo_gym.server_runtime import (
    RESOURCES_TASK_STATE_PATH,
    TOOL_ERROR_HEADER,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSessionLostError,
    ResourcesTaskState,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.btf3_open.scoring import (
    average_repeats,
    brier,
    count_calls,
    first_accepted_forecast,
    summarize,
)


LOGGER = logging.getLogger(__name__)

TOOLSET = 3
RESEARCH_TOOLS = ("search", "read_page")
END_RESEARCH_PATH = "/end_research"
FORECAST_ALREADY_RECORDED = "A forecast has already been recorded for this question."
# The response metadata key under which the btf_forecast Environment Server records the episode's model turns.
TURNS_METADATA_KEY = "btf_turns"

KEY_METRICS = (
    "brier",
    "brier/ci95_low",
    "brier/ci95_high",
    "brier/failed_as_0.25",
    "scored",
    "failed",
    "missing",
    "searches_per_question",
    "reads_per_question",
    "turns_per_question",
)


class Btf3OpenResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    # The downloaded release: questions.parquet, and for research also corpus/ with its built index. Unset, every tool
    # call is refused as an infrastructure failure, which masks the row (verifier fixtures need no release).
    release_dir: str | None = None
    # Open the corpus index at startup. Preparation builds it; a missing index is built here, which takes minutes.
    research: bool = False


class Btf3OpenMetadata(BaseModel):
    question_id: str
    resolution: float
    present_date: str
    closed_book: bool
    # Questions in the release, so the metrics can count the ones missing from a run.
    release_questions: int


class Btf3OpenSeedRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: Btf3OpenMetadata


class Btf3OpenVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: Btf3OpenMetadata


class Btf3OpenVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    status: str
    probability: float | None
    brier: float | None
    searches: int
    reads: int
    turns: int | None


def tool_faults(output: list[Any]) -> list[str]:
    """The errors of tool calls the server could not serve (a corpus or index fault), as their outputs report them."""
    faults = []
    for item in output:
        if getattr(item, "type", None) != "function_call_output" or not isinstance(item.output, str):
            continue
        try:
            payload = json.loads(item.output)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("failure_kind") == ENVIRONMENT_SERVER_FAILED:
            faults.append(str(payload.get("error")))
    return faults


def score_response(body: Btf3OpenVerifyRequest) -> dict[str, Any]:
    """Score the episode's first accepted forecast. An episode without one is the model's failure: reward 0, unmasked."""
    output = body.response.output
    probability = first_accepted_forecast(output)
    score = None if probability is None else brier(probability, body.verifier_metadata.resolution)
    turns = (body.response.metadata or {}).get(TURNS_METADATA_KEY)
    return {
        "reward": 0.0 if score is None else 1.0 - score,
        "status": "failed" if score is None else "scored",
        "probability": probability,
        "brier": score,
        "searches": count_calls(output, "search"),
        "reads": count_calls(output, "read_page"),
        "turns": int(turns) if turns is not None else None,
    }


def run_metrics(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Upstream's scorer summary, with each question's repeats averaged and each repeat's own mean."""
    if not rollouts:
        return {}
    expected = rollouts[0]["verifier_metadata"]["release_questions"]
    # In the release's order (the rows' task index), as upstream's scorer resamples them: the bootstrap's draws
    # depend on the order, and a resumed run collects rollouts out of it.
    rollouts = sorted(rollouts, key=lambda rollout: rollout.get(TASK_INDEX_KEY_NAME, 0))
    records = [
        {
            "question_id": rollout["verifier_metadata"]["question_id"],
            "brier": rollout.get("brier"),
            "searches": rollout.get("searches", 0),
            "reads": rollout.get("reads", 0),
            "repeat": rollout.get(ROLLOUT_INDEX_KEY_NAME, 0),
        }
        for rollout in rollouts
    ]
    metrics = summarize(average_repeats(records), expected_questions=expected)
    turns = [rollout["turns"] for rollout in rollouts if rollout.get("turns") is not None]
    if turns:
        metrics["turns_per_question"] = sum(turns) / len(turns)
    repeats = sorted({record["repeat"] for record in records})
    if len(repeats) > 1:
        for repeat in repeats:
            one_pass = [record for record in records if record["repeat"] == repeat]
            metrics[f"brier/repeat_{repeat}"] = summarize(one_pass, expected_questions=expected)["brier"]
    return metrics


class Btf3OpenVerifier:
    async def verify(self, body: Btf3OpenVerifyRequest) -> Btf3OpenVerifyResponse:
        """Score the reply, or mask it when a tool call in it could not be served."""
        faults = tool_faults(body.response.output)
        if faults:
            failure = lost_session_verification(
                f"{len(faults)} tool call(s) could not be served: {faults[0]}", failure_kind=ENVIRONMENT_SERVER_FAILED
            )
            return Btf3OpenVerifyResponse(
                **(body.model_dump() | failure),
                status="masked",
                probability=None,
                brier=None,
                searches=0,
                reads=0,
                turns=None,
            )
        return observe_programmatic_grading(
            lambda: Btf3OpenVerifyResponse(**body.model_dump(), **score_response(body))
        )


@dataclass
class _QuestionSession:
    question_id: str
    closed_book: bool
    research_ended: bool = False
    forecast_accepted: bool = False


def _tool_reply(text: str, *, is_error: bool) -> Response:
    # The body is the tool output the model sees, as upstream renders it (ToolResult.text).
    return Response(
        content=text, media_type="text/plain", headers={TOOL_ERROR_HEADER: "true" if is_error else "false"}
    )


class Btf3OpenResourcesServer(Btf3OpenVerifier, SimpleResourcesServer):
    config: Btf3OpenResourcesServerConfig
    seed_request_model: ClassVar[type[BaseSeedSessionRequest]] = Btf3OpenSeedRequest
    # Keyed by the session cookie's SESSION_ID_KEY, which a typed seed binds to its resources_session_id.
    _sessions: dict[str, _QuestionSession] = PrivateAttr(default_factory=dict)
    _release: Release | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.config.release_dir is None:
            return
        # A relative path is under the repository root, as the benchmark config writes it.
        release_dir = PARENT_DIR / self.config.release_dir
        if not (release_dir / "questions.parquet").exists():
            raise ValueError(
                f"{release_dir} has no questions.parquet: run `gym eval prepare --benchmark btf3_open` "
                "(or btf3_open/closed_book) first"
            )
        self._release = Release(release_dir)
        if self.config.research:
            LOGGER.info(
                "Opening the BTF-3 open search index in %s (building it takes minutes if it is missing)", release_dir
            )
            self._release.build_index()

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/search")(self.search)
        app.post("/read_page")(self.read_page)
        app.post("/submit_forecast")(self.submit_forecast)
        app.post(END_RESEARCH_PATH)(self.end_research)
        app.get(RESOURCES_TASK_STATE_PATH)(self.task_state)
        return app

    def run_token_routes(self) -> frozenset[str]:
        # Only the Environment Server ends the research phase; the model's tool calls cannot reach it.
        return super().run_token_routes() | {END_RESEARCH_PATH}

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def initialize_session_state(self, session_id: str, body: BaseSeedSessionRequest) -> None:
        metadata = Btf3OpenSeedRequest.model_validate(body.model_dump()).verifier_metadata
        self._sessions[session_id] = _QuestionSession(
            question_id=metadata.question_id, closed_book=metadata.closed_book
        )

    async def release_session_state(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _session(self, request: Request) -> _QuestionSession:
        session_id = request.session.get(SESSION_ID_KEY)
        session = self._sessions.get(session_id) if session_id else None
        if session is None:
            raise ResourcesSessionLostError(f"btf3_open has no session {session_id!r}")
        return session

    async def _call(self, request: Request, name: str, body: Any) -> Response:
        session = self._session(request)
        if session.forecast_accepted:
            return _tool_reply(json.dumps({"error": FORECAST_ALREADY_RECORDED}), is_error=True)
        if session.research_ended and name in RESEARCH_TOOLS and not session.closed_book:
            # The reference agent's refusal on its last turns, before the call reaches the tools.
            return _tool_reply(json.dumps({"error": OUT_OF_BUDGET}), is_error=True)
        # Upstream reads any argument value that is not an object as a JSON string, and refuses it as the model's
        # mistake.
        args = body if body is None or isinstance(body, dict) else json.dumps(body)
        try:
            if self._release is None:
                raise RuntimeError("this server has no release_dir")
            result = await asyncio.to_thread(
                self._release.call_tool,
                session.question_id,
                name,
                args,
                closed_book=session.closed_book,
                toolset=TOOLSET,
            )
        except Exception as error:  # The tool boundary: a corpus or index fault is the environment's, not the model's.
            LOGGER.exception("BTF-3 open could not serve %s for %s", name, session.question_id)
            fault = {"error": f"The {name} tool failed: {error}", "failure_kind": ENVIRONMENT_SERVER_FAILED}
            return _tool_reply(json.dumps(fault), is_error=True)
        if result.forecast is not None:
            session.forecast_accepted = True
        return _tool_reply(result.text, is_error=result.is_error)

    async def search(self, request: Request, body: Any = Body(default=None)) -> Response:
        """Search the pages captured in the question's window."""
        return await self._call(request, "search", body)

    async def read_page(self, request: Request, body: Any = Body(default=None)) -> Response:
        """Read one page the question can see."""
        return await self._call(request, "read_page", body)

    async def submit_forecast(self, request: Request, body: Any = Body(default=None)) -> Response:
        """Submit the forecast."""
        return await self._call(request, "submit_forecast", body)

    async def end_research(self, request: Request) -> dict[str, bool]:
        """Refuse the research tools from now on: the episode has reached the reference agent's last turn."""
        self._session(request).research_ended = True
        return {"research_ended": True}

    async def task_state(self, request: Request) -> ResourcesTaskState:
        """The task ends once a forecast has been accepted."""
        return ResourcesTaskState(task_ended=self._session(request).forecast_accepted)

    async def verify(self, request: Request, body: Btf3OpenVerifyRequest) -> Btf3OpenVerifyResponse:
        session_id = request.session.get(SESSION_ID_KEY)
        if session_id is None:
            return await Btf3OpenVerifier.verify(self, body)
        async with self.verifying(session_id, allow_missing=True) as verification:
            if verification.is_lost:
                return Btf3OpenVerifyResponse(
                    **(body.model_dump() | lost_session_verification(f"btf3_open session {session_id} is closed")),
                    status="masked",
                    probability=None,
                    brier=None,
                    searches=0,
                    reads=0,
                    turns=None,
                )
            # The request holds the reply and everything that scores it.
            verification.retain(None)
            return await Btf3OpenVerifier.verify(self, body)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return run_metrics([rollout for task in tasks for rollout in task])

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return self.compute_metrics(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        return {name: agent_metrics[name] for name in KEY_METRICS if name in agent_metrics}


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=Btf3OpenVerifier,
    request_model=Btf3OpenVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    Btf3OpenResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # One worker: each worker would load the corpus index again.
    app = Btf3OpenResourcesServer.run_webserver()  # noqa: F401
