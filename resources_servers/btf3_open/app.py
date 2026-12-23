# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BTF-3 open: forecasts of resolved yes/no questions, researched in a frozen corpus and scored with the Brier score.

The tools are upstream's own: each call runs through `futuresearch_btf.Release.call_tool` for the episode's question,
so `search` and `read_page` see only the pages captured in that question's window, and the model gets exactly the text
the reference agent would show it. A row in the closed-book entry is offered `submit_forecast` alone, and a call of
any other tool name gets upstream's "unknown tool" refusal.

The episode is run by the `btf_forecast` Environment Server, which follows the reference agent's turn rule. Before the
last turn it posts `/episode/end_research`, after which the research tools answer with the reference agent's refusal.
Once a forecast is accepted, `GET /task_state` reports that the task has ended.

Evaluation only: BTF-3 open's licence forbids using its questions, resolutions or run files to train a model.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from fastapi import Body, FastAPI, Request, Response
from futuresearch_btf import Release
from futuresearch_btf.agent import OUT_OF_BUDGET
from pydantic import ConfigDict, PrivateAttr

from nemo_gym import PARENT_DIR
from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, AggregateMetrics, AggregateMetricsRequest
from nemo_gym.core import ENVIRONMENT_SERVER_FAILED, SESSION_LOST
from nemo_gym.metrics import compute_aggregate_metrics
from nemo_gym.server_runtime import (
    RESOURCES_TASK_STATE_PATH,
    TOOL_CALL_ID_HEADER,
    TOOL_ERROR_HEADER,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedRejectedError,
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
    ACCEPTED_FORECAST,
    RolloutRecord,
    brier,
    count_calls,
    first_accepted_forecast,
    summarize,
    tool_calls,
)
from resources_servers.btf3_open.task_data import QuestionMetadata


LOGGER = logging.getLogger(__name__)

TOOLSET = 3
RESEARCH_TOOLS = ("search", "read_page")
# Posted by the Environment Server before the last turn. It is a run-token route: with the benchmark's
# `require_run_token: true`, a model's tool call, which carries no run token, cannot reach it.
END_RESEARCH_PATH = "/episode/end_research"
FORECAST_ALREADY_RECORDED = "A forecast has already been recorded for this question."
# Response metadata the btf_forecast Environment Server sets: the episode's model turns, and "true" when it found
# the resources session gone (a server restart) between tool calls, which no tool output shows.
TURNS_METADATA_KEY = "btf_turns"
SESSION_LOST_METADATA_KEY = "btf_session_lost"
# Tool outputs refused before the call reached the tools, which the reference agent does not count as searches or
# reads: its own refusals, arguments that are not JSON (simple_agent's message, or btf_forecast's for a call a cut-off
# reply made, which repeats upstream's), and btf_forecast's answer to a cut-off reply's call with whole arguments.
REFUSED_BEFORE_TOOLS = (
    json.dumps({"error": OUT_OF_BUDGET}),
    json.dumps({"error": FORECAST_ALREADY_RECORDED}),
)
REFUSED_PREFIXES = (
    '{"error": "Invalid tool call arguments',
    '{"error": "arguments are not valid JSON',
    '{"error": "The reply was cut off',
)
# Tool outputs that say the server could not serve the call, so the episode is masked rather than scored.
SERVER_FAULT_KINDS = (ENVIRONMENT_SERVER_FAILED, SESSION_LOST)
# Where `hf download` records the commit each file came from (the first line of the file).
QUESTIONS_REVISION_FILE = Path(".cache/huggingface/download/questions.parquet.metadata")
CORPUS_REVISION_FILE = Path("corpus/.cache/huggingface/download/pages.parquet.metadata")

KEY_METRICS = (
    "brier",
    "brier/ci95_low",
    "brier/ci95_high",
    "brier/no_forecast_as_0.25",
    "forecast/accepted_total",
    "forecast/none_total",
    "forecast/missing_total",
    "searches_per_question",
    "reads_per_question",
    "turns_per_question",
)


class Btf3OpenResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    # The downloaded release, relative to the repository root unless absolute: questions.parquet, and for research also
    # corpus/ with its built index. Unset, every tool call is an infrastructure failure, which masks the row (verifier
    # fixtures need no release).
    release_dir: str | None = None
    # Open the corpus index at startup. Preparation builds it; a missing index is built here, which takes minutes.
    research: bool = False


class Btf3OpenSeedRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: QuestionMetadata


class Btf3OpenVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: QuestionMetadata


class Btf3OpenVerifyResponse(BaseVerifyResponse):
    """The verify response, with the question's forecast and the research the episode did."""

    model_config = ConfigDict(extra="allow")

    # accepted: the tool accepted a forecast, which is scored. none: the model gave no accepted forecast (reward 0,
    # unmasked). masked: the server could not serve a tool call, so the episode is not scored.
    forecast_status: Literal["accepted", "none", "masked"]
    probability: float | None
    brier: float | None
    searches: int
    reads: int
    turns: int | None


def _ran(text: str | None) -> bool:
    """Whether a tool call reached the tools, as the reference agent counts searches and reads."""
    return text is not None and text not in REFUSED_BEFORE_TOOLS and not text.startswith(REFUSED_PREFIXES)


def _fault(text: str | None) -> tuple[str, str] | None:
    """The failure a tool output reports when the server could not serve the call: a corpus or index fault
    (`environment_server_failed` in the output), or a session the server no longer holds (its 404 body)."""
    try:
        payload = json.loads(text) if text else None
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    detail = payload.get("detail") if isinstance(payload.get("detail"), dict) else {}
    kind = payload.get("failure_kind") or detail.get("failure_kind")
    return (kind, str(payload.get("error") or detail.get("message"))) if kind in SERVER_FAULT_KINDS else None


def unserved(body: Btf3OpenVerifyRequest) -> tuple[str, str] | None:
    """Why the episode cannot be scored, or None. A tool call the server could not serve before the first accepted
    forecast means the forecast was made without it. A session lost with no accepted forecast (a tool call answered
    404, or the Environment Server's record of finding it gone) means the episode was cut short. A forecast already
    accepted is scored whatever happened after it."""
    accepted = False
    for call, text in tool_calls(body.response.output):
        if call.name == "submit_forecast" and text == ACCEPTED_FORECAST:
            accepted = True
            break
        fault = _fault(text)
        if fault is not None:
            return fault
    if not accepted and (body.response.metadata or {}).get(SESSION_LOST_METADATA_KEY) == "true":
        return SESSION_LOST, "the resources session was lost before a forecast was accepted"
    return None


def score_response(body: Btf3OpenVerifyRequest) -> dict[str, Any]:
    """Score the episode's first accepted forecast. An episode without one is the model's failure: reward 0, unmasked."""
    output = body.response.output
    metadata = body.verifier_metadata
    probability = first_accepted_forecast(output)
    score = None if probability is None else brier(probability, metadata.resolution)
    turns = (body.response.metadata or {}).get(TURNS_METADATA_KEY)
    research = not metadata.closed_book
    return {
        "reward": 0.0 if score is None else 1.0 - score,
        "forecast_status": "none" if score is None else "accepted",
        "probability": probability,
        "brier": score,
        "searches": count_calls(output, "search", ran=_ran) if research else 0,
        "reads": count_calls(output, "read_page", ran=_ran) if research else 0,
        "turns": int(turns) if turns is not None else None,
    }


def run_metrics(rollouts: list[dict[str, Any]], *, repeats: list[int] | None = None) -> dict[str, Any]:
    """Upstream's scorer summary over a run's verified rollouts (see `scoring.summarize`). `repeats` are the run's
    repeat ids, masked rollouts' included; without them, the repeats present among `rollouts`."""
    if not rollouts:
        return {}
    records = [
        RolloutRecord(
            question_id=rollout["verifier_metadata"]["question_id"],
            release_index=rollout["verifier_metadata"]["release_index"],
            repeat=rollout.get(ROLLOUT_INDEX_KEY_NAME, 0),
            brier=rollout.get("brier"),
            searches=rollout.get("searches", 0),
            reads=rollout.get("reads", 0),
            turns=rollout.get("turns"),
        )
        for rollout in rollouts
    ]
    return summarize(records, release_questions=rollouts[0]["verifier_metadata"]["release_questions"], repeats=repeats)


def _masked(body: Btf3OpenVerifyRequest, failure: dict[str, Any]) -> "Btf3OpenVerifyResponse":
    return Btf3OpenVerifyResponse(
        **(body.model_dump() | failure),
        forecast_status="masked",
        probability=None,
        brier=None,
        searches=0,
        reads=0,
        turns=None,
    )


class Btf3OpenVerifier:
    async def verify(self, body: Btf3OpenVerifyRequest) -> Btf3OpenVerifyResponse:
        """Score the reply, or mask it when the episode was not served in full (see `unserved`)."""
        reason = unserved(body)
        if reason is not None:
            kind, message = reason
            return _masked(body, dict(lost_session_verification(message, failure_kind=kind)))
        return observe_programmatic_grading(
            lambda: Btf3OpenVerifyResponse(**body.model_dump(), **score_response(body))
        )


@dataclass
class _QuestionSession:
    question_id: str
    closed_book: bool
    research_ended: bool = False
    forecast_accepted: bool = False
    # The tool call that the forecast was accepted for, so a resend of that call after a dropped connection gets the
    # same answer.
    accepted_call_id: str | None = None


def _tool_reply(text: str, *, is_error: bool) -> Response:
    # The body is the tool output the model sees, as upstream renders it (ToolResult.text).
    return Response(
        content=text, media_type="text/plain", headers={TOOL_ERROR_HEADER: "true" if is_error else "false"}
    )


def _recorded_revision(path: Path) -> str | None:
    """The revision `hf download` recorded for a file (the first line of its metadata file), or None when the file is
    missing or empty."""
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return (lines[0].strip() or None) if lines else None


class Btf3OpenResourcesServer(Btf3OpenVerifier, SimpleResourcesServer):
    config: Btf3OpenResourcesServerConfig
    seed_request_model: ClassVar[type[BaseSeedSessionRequest]] = Btf3OpenSeedRequest
    # Keyed by the session cookie's SESSION_ID_KEY, which an episode seed binds to its resources_session_id.
    _sessions: dict[str, _QuestionSession] = PrivateAttr(default_factory=dict)
    _release: Release | None = PrivateAttr(default=None)
    _revisions: dict[str, str | None] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.config.release_dir is None:
            return
        release_dir = PARENT_DIR / self.config.release_dir
        if not (release_dir / "questions.parquet").exists():
            raise ValueError(
                f"{release_dir} has no questions.parquet: run `gym eval prepare --benchmark btf3_open` "
                "(or btf3_open/closed_book) first"
            )
        self._revisions = {
            "questions": _recorded_revision(release_dir / QUESTIONS_REVISION_FILE),
            "corpus": _recorded_revision(release_dir / CORPUS_REVISION_FILE),
        }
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
        # Registered last, so every route above wins: a call of any other tool name gets upstream's refusal.
        app.post("/{tool_name}")(self.other_tool)
        return app

    def run_token_routes(self) -> frozenset[str]:
        return super().run_token_routes() | {END_RESEARCH_PATH}

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def initialize_session_state(self, session_id: str, body: BaseSeedSessionRequest) -> None:
        metadata = Btf3OpenSeedRequest.model_validate(body.model_dump()).verifier_metadata
        for dataset, prepared, record in (
            ("questions", metadata.questions_revision, QUESTIONS_REVISION_FILE),
            ("corpus", metadata.corpus_revision, CORPUS_REVISION_FILE),
        ):
            if not prepared:
                continue  # An unpinned row, such as a made-up fixture, names no revision to check.
            on_disk = self._revisions.get(dataset)
            if on_disk is None:
                raise ResourcesSeedRejectedError(
                    f"The row was prepared from {dataset} revision {prepared}, but the release has no record of its "
                    f"{dataset} revision ({record}): prepare the benchmark again, or copy the release with its .cache "
                    "folders"
                )
            if on_disk != prepared:
                raise ResourcesSeedRejectedError(
                    f"The row was prepared from {dataset} revision {prepared}, but the release holds {on_disk}: "
                    "prepare the benchmark again"
                )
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
        call_id = request.headers.get(TOOL_CALL_ID_HEADER)
        if session.forecast_accepted:
            if name == "submit_forecast" and call_id is not None and call_id == session.accepted_call_id:
                # A resend of the accepted call, after its answer was lost in transit.
                return _tool_reply(ACCEPTED_FORECAST, is_error=False)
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
            session.accepted_call_id = call_id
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

    async def other_tool(self, tool_name: str, request: Request, body: Any = Body(default=None)) -> Response:
        """A call of a tool this benchmark does not offer, answered with upstream's refusal."""
        return await self._call(request, tool_name, body)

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
        # The request holds the reply and everything that scores it, so an unseeded call (a re-verification) is scored
        # from it. A session lost during the episode shows in the reply: a tool call answered 404, or the Environment
        # Server's record of finding it gone (`unserved`).
        async with self.verifying(session_id, allow_missing=True) as verification:
            if verification.is_lost:
                return _masked(body, dict(lost_session_verification(f"btf3_open session {session_id} is closed")))
            verification.retain(None)
            return await Btf3OpenVerifier.verify(self, body)

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        """Gym's aggregation, with the run's repeat ids taken from every verify response: the metrics hook sees only
        unmasked rollouts, and a repeat whose rollouts were all masked still counts its questions as missing."""
        repeats = sorted({response.get(ROLLOUT_INDEX_KEY_NAME, 0) for response in body.verify_responses})
        return compute_aggregate_metrics(
            body.verify_responses,
            compute_metrics_fn=lambda tasks: run_metrics(
                [rollout for task in tasks for rollout in task], repeats=repeats
            ),
            get_key_metrics_fn=self.get_key_metrics,
            compute_repeat_metrics_fn=self.compute_repeat_metrics,
        )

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
