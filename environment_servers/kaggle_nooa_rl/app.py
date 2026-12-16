# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Window-level RL for NOOA on Kaggle tasks: one ``/run`` result per window of a long episode.

An episode is one NOOA run on one Kaggle task. It is cut into windows at each change of the task's submission
file, and each window is graded and returned as its own result while the episode keeps running. This server owns
the episode: it seeds the resources session (which lends the task sandbox) and one agent window session, activates
the agent once per window, grades every cut with the resources server and computes window rewards
(``windows.WindowCutter``). Episodes live in this process; ``/run`` with ``{episode, after}`` returns window
``after + 1``, waiting for it if needed.
"""

import asyncio
import contextvars
import logging
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

from fastapi import FastAPI
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    PositiveFloat,
    field_validator,
    model_validator,
)

from environment_servers.kaggle_nooa_rl.windows import MAX_Q, Grade, Window, WindowCutter
from nemo_gym.agents import (
    AGENT_ACTIVATION_HEADER,
    AgentCloseSessionRequest,
    AgentCloseSessionResponse,
    AgentContinuationRequirements,
    AgentSeedSessionRequest,
)
from nemo_gym.client import get_response_json, raise_boundary_failure
from nemo_gym.config import (
    TOKEN_CAPTURE_BLOCK,
    TOKEN_CAPTURE_PATH_SEGMENT,
    AgentServerRef,
    AggregateMetrics,
    AggregateMetricsRequest,
    ResourcesServerRef,
    get_first_server_config_dict,
)
from nemo_gym.core import (
    BaseEpisodeRequest,
    BaseEpisodeResponse,
    EpisodeFailure,
    EpisodeId,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    model_sampling_path_segment,
    rollout_context,
)
from nemo_gym.metrics import compute_aggregate_metrics
from nemo_gym.server_runtime import (
    BaseEnvironmentServer,
    BaseEnvironmentServerConfig,
    BaseVerifyResponse,
    CleanupContext,
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
)
from nemo_gym.trajectory import AgentInvocation, AgentObservationBundle
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


LOGGER = logging.getLogger(__name__)
# The file key of a cut whose grade the resources server could not give; the window is masked.
HASH_UNAVAILABLE = "<unavailable>"
# The agent reply field that says why an activation ended (see responses_api_agents/nooa_agent).
AGENT_WINDOW_KEY = "nooa_window"


class WindowRequest(BaseModel):
    """Which window of which episode a ``/run`` request asks for."""

    model_config = ConfigDict(extra="forbid")

    episode: str = Field(description="Stable episode key; the agent's model calls are captured under it.")
    after: NonNegativeInt = Field(default=0, description="Windows already taken; the reply is window after + 1.")
    end: bool = Field(default=False, description="Stop the episode now and return its remaining windows.")

    @field_validator("episode")
    @classmethod
    def validate_episode_key(cls, episode: str) -> str:
        # The key is the agent session's rollout id, so it follows the rollout id rules.
        return EpisodeId(rollout_id=episode).rollout_id


class KaggleNOOARLTaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    task_data: dict[str, JsonValue]
    window: WindowRequest

    @model_validator(mode="before")
    @classmethod
    def accept_flat_task_input(cls, value: object) -> object:
        """Accept a flat dataset row plus ``window``: every other field goes to ``task_data``."""
        if not isinstance(value, Mapping) or "task_data" in value:
            return value
        fields = dict(value)
        return {
            "responses_create_params": fields.pop("responses_create_params", None),
            "window": fields.pop("window", None),
            "task_data": fields,
        }


class WindowInfo(BaseModel):
    """What a window result is: which calls it trains, and how its reward was found."""

    episode: str
    index: int
    final: bool
    masked: bool
    # The rollout key every model call of the episode is captured under, and this window's calls in it.
    capture_key: str
    call_ids: list[str]
    first_turn: int
    last_turn: int
    value: float | None
    # The raw grade of the file that closed the window (None: not graded, as for the final tail).
    q: float | None = None
    grade_status: str | None = None
    grade_reason: str | None = None
    # Raw q above the cap: audit these for leaks.
    capped_high: bool = False
    cheat: bool = False
    # Why the episode ended; set on the final window only.
    end_reason: str | None = None


class KaggleNOOARLWindowResult(BaseVerifyResponse):
    ng_window: WindowInfo


class KaggleNOOARLRequest(BaseEpisodeRequest[KaggleNOOARLTaskInput]):
    """One window request."""


class KaggleNOOARLResponse(BaseEpisodeResponse[KaggleNOOARLWindowResult]):
    """One window, or a failure."""


class KaggleNOOARLEnvironmentServerConfig(BaseEnvironmentServerConfig):
    model_config = ConfigDict(extra="forbid")

    resources_server: ResourcesServerRef
    agent_server: AgentServerRef
    idle_timeout_seconds: PositiveFloat = Field(
        default=3600,
        description="An episode no /run asked for in this long is ended (if running) or forgotten (if done).",
    )
    level_weight: float = Field(default=0.0, ge=0, description="Window level bonus weight; 0 is off.")
    level_min_turns: int = Field(default=5, ge=1)
    level_max_windows: int = Field(default=8, ge=0)


@dataclass(eq=False)
class _Episode:
    key: str
    request: KaggleNOOARLRequest
    windows: list[KaggleNOOARLWindowResult] = field(default_factory=list)
    done: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    end: asyncio.Event = field(default_factory=asyncio.Event)
    end_reason: str | None = None
    last_seen: float = field(default_factory=monotonic)
    driver: asyncio.Task[None] | None = None
    # Response ids of the episode's policy calls, in order; a window's turns index this list.
    calls: list[str] = field(default_factory=list)
    resources_session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    resources_cookies: dict[str, str] | None = None
    agent_session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    agent_cookies: dict[str, str] | None = None
    agent_closed: bool = False
    resources_closed: bool = False
    params: NeMoGymResponseCreateParamsNonStreaming | None = None
    final_response: NeMoGymResponse | None = None

    @property
    def episode_id(self) -> EpisodeId:
        return EpisodeId(rollout_id=self.key)

    def same_task(self, request: KaggleNOOARLRequest) -> bool:
        first, task = self.request.task, request.task
        return first.task_id == task.task_id and first.task_input.model_dump(
            exclude={"window"}
        ) == task.task_input.model_dump(exclude={"window"})

    def stop(self, reason: str) -> None:
        if not self.end.is_set():
            self.end_reason = reason
            self.end.set()

    def notify(self) -> None:
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()


class KaggleNOOARLEnvironmentServer(BaseEnvironmentServer[KaggleNOOARLRequest, KaggleNOOARLResponse]):
    """Run NOOA episodes on Kaggle tasks and return one result per window."""

    config: KaggleNOOARLEnvironmentServerConfig
    request_model = KaggleNOOARLRequest
    response_model = KaggleNOOARLResponse
    # The agent is the policy the training framework trains, so its model calls carry the episode's values.
    applies_model_sampling = True

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._episodes: dict[str, _Episode] = {}

    def multiple_workers_unsupported_reason(self) -> str | None:
        return "episodes live in this process, and every window request of an episode must reach it"

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(inner_app: FastAPI) -> AsyncIterator[Any]:
            sweeper = asyncio.create_task(self._sweep_idle(), context=contextvars.Context())
            try:
                async with parent_lifespan(inner_app) as state:
                    yield state
            finally:
                sweeper.cancel()
                await self.end_all_episodes()

        app.router.lifespan_context = lifespan
        return app

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        # A row is a window, not an episode, so the resources server's per-task metrics do not apply.
        return compute_aggregate_metrics(body.verify_responses)

    async def run(self, request: KaggleNOOARLRequest, cleanup: CleanupContext) -> KaggleNOOARLResponse:
        window = request.task.task_input.window
        episode = self._episodes.get(window.episode)
        if episode is None:
            if window.after > 0:
                return self._terminal(request, f"Episode {window.episode} is unknown to this server; start it again")
            episode = _Episode(key=window.episode, request=request)
            self._episodes[episode.key] = episode
            episode.driver = asyncio.create_task(self._drive(episode), context=contextvars.Context())
        elif not episode.same_task(request):
            return self._terminal(request, f"Episode {window.episode} runs another task")
        episode.last_seen = monotonic()
        if window.end:
            episode.stop("end_requested")
        while len(episode.windows) <= window.after and not episode.done:
            await episode.changed.wait()
        episode.last_seen = monotonic()
        if window.after >= len(episode.windows):
            return self._terminal(
                request,
                f"Episode {window.episode} ended with {len(episode.windows)} windows; none after {window.after}",
            )
        return KaggleNOOARLResponse(
            episode_id=request.episode_id, task_id=request.task.task_id, result=episode.windows[window.after]
        )

    def _terminal(self, request: KaggleNOOARLRequest, reason: str) -> KaggleNOOARLResponse:
        return self.failure_response(request, EpisodeFailure(failure_reason=reason, terminal=True, stage="admission"))

    def sweep_idle(self, now: float) -> None:
        """End running episodes and forget finished ones that no /run asked for within ``idle_timeout_seconds``."""
        for key, episode in list(self._episodes.items()):
            if now - episode.last_seen < self.config.idle_timeout_seconds:
                continue
            if episode.done:
                del self._episodes[key]
            else:
                episode.stop("idle_timeout")

    async def _sweep_idle(self) -> None:
        while True:
            await asyncio.sleep(min(60.0, self.config.idle_timeout_seconds / 4))
            self.sweep_idle(monotonic())

    async def end_all_episodes(self) -> None:
        """Stop every running episode and release its sessions; the server runs this when it shuts down."""
        drivers = [episode.driver for episode in self._episodes.values() if episode.driver is not None]
        for driver in drivers:
            driver.cancel()
        if drivers:
            # Each driver releases its two sessions, each within cleanup_timeout_seconds.
            await asyncio.wait(drivers, timeout=2 * self.config.cleanup_timeout_seconds)

    # The episode.

    async def _drive(self, episode: _Episode) -> None:
        with rollout_context(episode.key):
            try:
                await self._run_episode(episode)
            except Exception:
                # A bug here must not leave pollers waiting: the episode ends with a masked final window.
                LOGGER.exception("Window episode %s failed", episode.key)
                if not episode.done:
                    self._publish(episode, [self._end_marker(episode)], end_reason="environment_error")
            finally:
                await asyncio.shield(self._release(episode))
                if not episode.done:
                    episode.done = True
                    episode.notify()

    async def _run_episode(self, episode: _Episode) -> None:
        cutter = WindowCutter(
            level_weight=self.config.level_weight,
            level_min_turns=self.config.level_min_turns,
            level_max_windows=self.config.level_max_windows,
        )
        failure: str | None = None
        try:
            await self._seed(episode)
            # Activation 1 stops before the first policy call: the start file is graded, and closes no window.
            if await self._activate(episode, 1) is not None:
                start = await self._grade(episode)
                cutter.seed(start[0], lambda: start[1])
            index = 2
            while (reply := await self._activate(episode, index)) is not None:
                window = getattr(reply, AGENT_WINDOW_KEY, None) or {}
                if window.get("end") != "cut":
                    episode.final_response = reply
                    episode.stop("finished")
                    break
                episode.calls += [str(call_id) for call_id in window.get("call_ids", [])]
                file_hash, grade = await self._grade(episode)
                closed = cutter.after_turn(len(episode.calls) - 1, file_hash, lambda: grade)
                if closed is not None:
                    self._publish(episode, [closed])
                index += 1
        except Exception as error:  # noqa: BLE001 - an agent or seed failure masks the open windows
            LOGGER.warning("Window episode %s interrupted: %s: %s", episode.key, type(error).__name__, error)
            failure = f"{type(error).__name__}: {error}"[:500]
        await self._close_agent(episode)
        last_turn = len(episode.calls) - 1
        windows: list[Window] = []
        if failure is None:
            file_hash, grade = await self._verify(episode)
            # Only calls since the last cut can have changed the file.
            if last_turn >= cutter.first_turn and (closed := cutter.after_turn(last_turn, file_hash, lambda: grade)):
                windows.append(closed)
        else:
            cutter.flag_infra()
        if (tail := cutter.finish(last_turn)) is not None:
            windows.append(tail)
        await self._close_resources(episode)
        self._publish(
            episode,
            windows or [self._end_marker(episode)],
            end_reason=f"agent_failed: {failure}" if failure else episode.end_reason or "finished",
        )

    @staticmethod
    def _end_marker(episode: _Episode) -> Window:
        """A masked final window with the calls no window took, for an episode that ends without one."""
        return Window(first_turn=len(episode.calls), last_turn=len(episode.calls) - 1, value=None, reward=None)

    def _publish(self, episode: _Episode, windows: list[Window], *, end_reason: str | None = None) -> None:
        """Add ``windows`` to the episode's results; with ``end_reason`` the last is final and the episode ends."""
        params = episode.params or episode.request.task.task_input.responses_create_params
        for position, window in enumerate(windows):
            final = end_reason is not None and position == len(windows) - 1
            index = len(episode.windows) + 1
            call_ids = episode.calls[window.first_turn : window.last_turn + 1]
            grade = window.grade
            response = (
                episode.final_response
                if final and episode.final_response is not None
                else _window_response(call_ids[-1] if call_ids else f"{episode.key}-window-{index}")
            )
            episode.windows.append(
                KaggleNOOARLWindowResult(
                    responses_create_params=params,
                    response=response,
                    reward=0.0 if window.reward is None else window.reward,
                    mask_sample=window.reward is None,
                    ng_window=WindowInfo(
                        episode=episode.key,
                        index=index,
                        final=final,
                        masked=window.reward is None,
                        capture_key=episode.episode_id.capture_key,
                        call_ids=call_ids,
                        first_turn=window.first_turn,
                        last_turn=window.last_turn,
                        value=window.value,
                        q=grade.q if grade is not None else None,
                        grade_status=grade.status if grade is not None else None,
                        grade_reason=grade.reason if grade is not None else None,
                        capped_high=grade is not None and grade.q is not None and grade.q > MAX_Q,
                        cheat=window.cheat_attempt,
                        end_reason=end_reason if final else None,
                    ),
                )
            )
        if end_reason is not None:
            episode.done = True
        episode.notify()

    # Calls to the resources and agent servers.

    async def _seed(self, episode: _Episode) -> None:
        task = episode.request.task
        reply = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=ResourcesSeedSessionRequest(
                resources_session_id=episode.resources_session_id,
                episode_id=episode.episode_id,
                task_id=task.task_id,
                task_data=task.task_input.task_data,
                responses_create_params=task.task_input.responses_create_params.model_dump(
                    mode="json", exclude_unset=True
                ),
            ).model_dump(mode="json"),
        )
        episode.resources_cookies = _cookies(reply)
        await raise_boundary_failure(reply)
        seed = ResourcesSeedSessionResponse.model_validate(await get_response_json(reply))
        params = task.task_input.responses_create_params
        if seed.observation:
            items = params.input
            if isinstance(items, str):
                items = [NeMoGymEasyInputMessage(role="user", content=items)] if items else []
            params = params.model_copy(
                update={"input": [*items, NeMoGymEasyInputMessage(role="user", content=seed.observation)]}
            )
        episode.params = params
        reply = await self.server_client.post(
            server_name=self.config.agent_server.name,
            url_path="/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id=episode.agent_session_id,
                episode_id=episode.episode_id,
                task_id=task.task_id,
                sandbox_access=seed.sandbox_access,
                continuation=AgentContinuationRequirements(observations=[]),
            ).model_dump(mode="json"),
        )
        episode.agent_cookies = _cookies(reply)
        await raise_boundary_failure(reply)

    async def _activate(self, episode: _Episode, index: int) -> NeMoGymResponse | None:
        """Activation ``index`` of the agent session, or None once the episode is asked to stop."""
        if episode.end.is_set():
            return None
        call = asyncio.ensure_future(self._post_activation(episode, index))
        stop = asyncio.ensure_future(episode.end.wait())
        await asyncio.wait({call, stop}, return_when=asyncio.FIRST_COMPLETED)
        stop.cancel()
        if call.done():
            return call.result()
        # Closing the agent session stops the run; the calls of this activation come from its close evidence.
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        return None

    async def _post_activation(self, episode: _Episode, index: int) -> NeMoGymResponse:
        reply = await self.server_client.post(
            server_name=self.config.agent_server.name,
            url_path=self._agent_responses_path(episode.request),
            json=episode.params,
            cookies=episode.agent_cookies,
            headers={AGENT_ACTIVATION_HEADER: str(index)},
        )
        await raise_boundary_failure(reply)
        return NeMoGymResponse.model_validate(await get_response_json(reply))

    def _agent_responses_path(self, request: KaggleNOOARLRequest) -> str:
        block = self.server_client.global_config_dict.get(TOKEN_CAPTURE_BLOCK) or {}
        agent_config = get_first_server_config_dict(
            self.server_client.global_config_dict, self.config.agent_server.name
        )
        token_capture = (
            not request.skip_token_capture
            and bool(block.get("enabled", False))
            and (bool(block.get("all_agents", False)) or bool(agent_config.get("token_id_capture", False)))
        )
        capture_segment = f"/{TOKEN_CAPTURE_PATH_SEGMENT}" if token_capture else ""
        sampling_segment = model_sampling_path_segment(self.model_sampling_segment(request, trained=True))
        key = request.task.task_input.window.episode
        return f"/ng-rollout/{key}{capture_segment}{sampling_segment}/v1/responses"

    async def _grade(self, episode: _Episode) -> tuple[str | None, Grade]:
        """The current file's hash and grade; a failed grade is an infra error under a hash no file has."""
        try:
            reply = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/grade_submission",
                json={},
                cookies=episode.resources_cookies,
            )
            await raise_boundary_failure(reply)
            return _graded(await get_response_json(reply))
        except Exception as error:  # noqa: BLE001 - a grading outage masks the window
            LOGGER.warning("Window episode %s: grade unavailable: %s: %s", episode.key, type(error).__name__, error)
            return HASH_UNAVAILABLE, Grade("infra_error", reason=f"{type(error).__name__}: {error}"[:200])

    async def _verify(self, episode: _Episode) -> tuple[str | None, Grade]:
        """The final file's grade from /verify, which also stops the task sandbox."""
        task_input = episode.request.task.task_input
        response = episode.final_response or _window_response(f"{episode.key}-final")
        try:
            reply = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/verify",
                json={
                    **task_input.task_data,
                    "responses_create_params": (episode.params or task_input.responses_create_params).model_dump(
                        mode="json", exclude_unset=True
                    ),
                    "response": response.model_dump(mode="json"),
                },
                cookies=episode.resources_cookies,
            )
            await raise_boundary_failure(reply)
            body = await get_response_json(reply)
        except Exception as error:  # noqa: BLE001 - a grading outage masks the final windows
            LOGGER.warning("Window episode %s: verify failed: %s: %s", episode.key, type(error).__name__, error)
            return HASH_UNAVAILABLE, Grade("infra_error", reason=f"{type(error).__name__}: {error}"[:200])
        grade = body.get("grade") if isinstance(body, dict) else None
        if not isinstance(grade, dict):
            reason = str(body.get("failure_reason") if isinstance(body, dict) else "")[:200]
            return HASH_UNAVAILABLE, Grade("infra_error", reason=reason or "verify returned no grade")
        return _graded(grade)

    async def _close_agent(self, episode: _Episode) -> None:
        """Close the agent session; calls no cut reported (the last activation's) are added from its evidence."""
        if episode.agent_cookies is None or episode.agent_closed:
            return
        try:
            async with asyncio.timeout(self.config.cleanup_timeout_seconds):
                reply = await self.server_client.post(
                    server_name=self.config.agent_server.name,
                    url_path="/v1/agent_sessions/close",
                    json=AgentCloseSessionRequest(
                        agent_session_id=episode.agent_session_id, episode_id=episode.episode_id
                    ).model_dump(mode="json"),
                    cookies=episode.agent_cookies,
                )
                await raise_boundary_failure(reply)
                close = AgentCloseSessionResponse.model_validate(await get_response_json(reply))
        except Exception as error:  # noqa: BLE001 - logged; the sweep at shutdown tries again
            LOGGER.warning("Window episode %s: agent close failed: %s: %s", episode.key, type(error).__name__, error)
            return
        episode.agent_closed = True
        known = set(episode.calls)
        episode.calls += [call_id for call_id in _call_ids(close.agent_observations) if call_id not in known]

    async def _close_resources(self, episode: _Episode) -> None:
        if episode.resources_cookies is None or episode.resources_closed:
            return
        try:
            async with asyncio.timeout(self.config.cleanup_timeout_seconds):
                reply = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/close_session",
                    json=ResourcesCloseSessionRequest(
                        resources_session_id=episode.resources_session_id, episode_id=episode.episode_id
                    ).model_dump(mode="json"),
                    cookies=episode.resources_cookies,
                )
                await raise_boundary_failure(reply)
        except Exception as error:  # noqa: BLE001 - logged; the resources server stops its sandboxes at shutdown
            LOGGER.warning(
                "Window episode %s: resources close failed: %s: %s", episode.key, type(error).__name__, error
            )
            return
        episode.resources_closed = True

    async def _release(self, episode: _Episode) -> None:
        """Close whatever session the episode still holds, after a failure or at shutdown."""
        await self._close_agent(episode)
        await self._close_resources(episode)


def _cookies(response: Any) -> dict[str, str]:
    return {str(name): str(morsel.value) for name, morsel in response.cookies.items()}


def _graded(body: dict[str, Any]) -> tuple[str | None, Grade]:
    grade = Grade(str(body["status"]), body.get("q"), str(body.get("reason") or ""), body.get("content"))
    # A file the server could not read has no hash; it must not read as "no file".
    return (HASH_UNAVAILABLE if grade.status == "infra_error" else body.get("hash")), grade


def _call_ids(observations: AgentObservationBundle | None) -> list[str]:
    """Response ids of every model call the agent's close evidence lists, in the order found."""
    if observations is None:
        return []
    ids: list[str] = []
    for record in observations.records:
        if isinstance(record, AgentInvocation):
            ids += [
                call.response_id for call in record.model_calls if call.response_id and call.response_id not in ids
            ]
    return ids


def _window_response(response_id: str) -> NeMoGymResponse:
    """The response of a window: its policy calls are named in ng_window.call_ids, not repeated here."""
    return NeMoGymResponse(
        id=response_id,
        created_at=0,
        model="nooa",
        object="response",
        output=[],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        status="completed",
    )


if __name__ == "__main__":
    KaggleNOOARLEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = KaggleNOOARLEnvironmentServer.run_webserver()  # noqa: F401
