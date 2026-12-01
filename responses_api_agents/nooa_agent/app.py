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

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar
from uuid import uuid4

from fastapi import Body, FastAPI, HTTPException, Request
from pydantic import ConfigDict, Field

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    SimpleResponsesAPIAgent,
)
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.core import (
    MODEL_REQUEST_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    maybe_rollout_id_from_run_body,
    rollout_context,
)
from nemo_gym.models.token_capture.delivery import TERMINAL_RESPONSE_ID_KEY
from nemo_gym.sandbox import AsyncSandbox, create_provider, resolve_provider_config
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse, DirectHTTPToolAccess
from nemo_gym.trajectory import AgentInvocation, AgentObservationBundle
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.nooa_agent.config import NOOAAgentConfig
from responses_api_agents.nooa_agent.episode_registry import EpisodeRegistry
from responses_api_agents.nooa_agent.local_sandbox_runner import SandboxedNOOARunner
from responses_api_agents.nooa_agent.observability import finalize_observation_gaps
from responses_api_agents.nooa_agent.result import finalize_run_result, is_transient_infrastructure_error
from responses_api_agents.nooa_agent.runner import (
    InProcessNOOARunner,
    NOOARunFailure,
    NOOARunner,
    NOOARunRequest,
    NOOARunResult,
)
from responses_api_agents.nooa_agent.sandbox_runner import SandboxNOOARunner
from responses_api_agents.nooa_agent.sandbox_runtime import prepare_nooa_runtime
from responses_api_agents.nooa_agent.termination import NOOATerminationReason
from responses_api_agents.nooa_agent.windows import ClosedWindow, WindowCutter, WindowRecorder


NOOA_TERMINATION_REASON_KEY = "nooa_termination_reason"
NOOA_TERMINATION_ERROR_KEY = "nooa_termination_error"
LOGGER = logging.getLogger(__name__)


@dataclass
class NOOASessionState(AgentSessionState):
    tool_access: DirectHTTPToolAccess | None = None
    resources_cookies: dict[str, str] = field(default_factory=dict)
    model_cookies: dict[str, str] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closing: bool = False
    activation_key: tuple[NeMoGymResponseCreateParamsNonStreaming, str] | None = None
    execution: asyncio.Task[NeMoGymResponse] | None = None
    result: NOOARunResult | None = None
    runner: NOOARunner | None = None


@dataclass(slots=True)
class _Episode:
    """A window-RL episode: ``state`` is what the registry persists."""

    state: dict[str, Any]
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    recorder: WindowRecorder | None = None

    def notify(self) -> None:
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()


class _EpisodeTimeoutExceeded(TimeoutError):
    """Marks expiration of the window-RL episode budget (``window_episode_timeout_secs``)."""

    def __init__(self, result: NOOARunResult | None = None) -> None:
        super().__init__("NOOA episode timed out")
        self.result = result


class NOOAAgentRunRequest(BaseRunRequest):
    """Window-RL /run request; keeps the task row's fields and ``episode_id``/``after``."""

    model_config = ConfigDict(extra="allow")


class NOOAAgentVerifyResponse(BaseVerifyResponse):
    """One window-RL window: the task row, the window's response, reward and ``ng_window``."""

    model_config = ConfigDict(extra="allow")

    ng_agent_observations: AgentObservationBundle | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


def _identity(body: NOOAAgentRunRequest) -> dict[str, str]:
    row = body.model_dump()
    task_id = next(
        (
            str(row[key])
            for key in ("task_id", "problem_id", "instance_id", "_ng_task_index")
            if row.get(key) is not None
        ),
        "unknown",
    )
    rollout_id = maybe_rollout_id_from_run_body(body)
    if rollout_id is None and row.get("_ng_task_index") is not None and row.get("_ng_rollout_index") is not None:
        rollout_id = f"{row['_ng_task_index']}-{row['_ng_rollout_index']}"
    return {"task_id": task_id, "rollout_id": rollout_id or uuid4().hex}


def _evidence(result: NOOARunResult, observations: AgentObservationBundle) -> dict[str, Any]:
    fields: dict[str, Any] = {"ng_agent_observations": observations.model_dump(mode="json")}
    if result.trajectory is not None:
        fields["ng_trajectory"] = result.trajectory.model_copy(update={"gaps": observations.gaps}).model_dump(
            mode="json"
        )
    return fields


def _placeholder_response() -> NeMoGymResponse:
    return NeMoGymResponse(
        id="nooa_agent_failure",
        created_at=0.0,
        model="nooa",
        object="response",
        output=[
            {
                "id": "nooa_failure_message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "", "annotations": []}],
            }
        ],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


def _end_marker_window(record: dict[str, Any], index: int) -> dict[str, Any]:
    """A masked final window with no policy calls; it only tells the caller the episode ended."""
    return record | {
        "response": _placeholder_response().model_dump(mode="json"),
        "reward": 0.0,
        TERMINAL_RESPONSE_ID_KEY: None,
        "ng_window": {
            "index": index,
            "first_call_id": None,
            "last_call_id": None,
            "call_ids": [],
            "first_turn": None,
            "last_turn": None,
            "value": None,
            "reward": None,
            "masked": True,
            "cheat": False,
            "final": True,
            "segment": 0,
        },
    }


def _merge_cookies(current: dict[str, str], response: Any) -> None:
    current.update({name: morsel.value for name, morsel in response.cookies.items()})


class NOOAAgent(SimpleResponsesAPIAgent):
    """Run one NOOA activation per Environment Server-owned episode.

    With ``window_rl`` it also serves window-level RL through a long-poll ``/run`` (see README).
    """

    config: NOOAAgentConfig
    # Window RL only.
    window_runner: Any = None
    registry: Any = None
    episodes: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(arbitrary_types_allowed=True)
    # Sandboxed mode runs NOOA inside the task sandbox, which calls the model server from there. Embedded mode
    # calls it from this host, which reaches the advertised node address as well.
    calls_model_from_sandbox: ClassVar[bool] = True

    def classify_outcome(self, native_result: Mapping[str, object]) -> AgentOutcome:
        """Report a trusted model rejection; the environment owns grading and retry policy."""
        status = native_result.get("model_status_code")
        if (
            native_result.get("termination_reason") == NOOATerminationReason.MODEL_REJECTED
            and type(status) is int
            and 400 <= status <= 599
        ):
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)
        return AgentOutcome(failure_kind="unknown")

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> NOOASessionState:
        accesses = self.effective_tool_accesses(body)
        if any(access.required and not isinstance(access, DirectHTTPToolAccess) for access in accesses):
            raise HTTPException(422, "NOOA supports direct HTTP tool grants only")
        direct = [access for access in accesses if isinstance(access, DirectHTTPToolAccess)]
        if len(direct) > 1:
            raise HTTPException(422, "NOOA supports at most one direct HTTP tool grant")
        access = direct[0] if direct else None
        state = NOOASessionState(
            request=body,
            tool_access=access,
            resources_cookies=dict(access.cookies) if access else {},
        )
        if self.config.nooa.execution_mode == "embedded":
            state.runner = InProcessNOOARunner(
                invocation=self.config.nooa,
                server_client=self.server_client,
                model_server_name=self.config.model_server.name,
                max_policy_calls=self.config.max_policy_calls,
                context_window=self.config.context_window,
            )
        else:
            if body.sandbox_access is None:
                raise HTTPException(422, "Sandboxed NOOA requires Resources-provided sandbox_access")
            model_base_url = self.resolve_model_base_url(self.config.model_server.name).removesuffix("/v1")
            connection = body.sandbox_access.connection
            provider = create_provider(
                resolve_provider_config(connection.provider_config_ref, self.server_client.global_config_dict)
            )
            try:
                sandbox = await AsyncSandbox.connect(connection.descriptor, provider=provider)
            except BaseException:
                await provider.aclose()
                raise
            runner = SandboxNOOARunner(
                sandbox=sandbox,
                workdir=body.sandbox_access.workdir,
                python="",
                invocation=self.config.nooa,
                model_base_url=model_base_url,
                model_server_name=self.config.model_server.name,
                timeout=self.config.sandbox_runner_timeout_seconds,
                close_timeout=self.config.session_close_timeout_seconds,
                max_policy_calls=self.config.max_policy_calls,
                context_window=self.config.context_window,
            )
            state.runner = runner
            try:
                runner.python = await prepare_nooa_runtime(
                    sandbox,
                    wheelhouse_path=self.config.runtime_wheelhouse,
                )
                await runner.prepare()
            except BaseException as error:
                # Main retains this state for close while rejecting activation
                # and seed retries against an incompletely initialized runtime.
                raise AgentSessionSetupError(state, error=error) from error
        return state

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("NOOA requires an agent session")
        state = self._require_agent_session(session_id)
        assert isinstance(state, NOOASessionState)
        if request.path_params.get("rollout_id") != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("Agent session does not match the rollout route")
        if body.tools and state.tool_access is None:
            raise HTTPException(422, "Resource tools require a direct HTTP grant")
        route = self.url_path_for_request("/v1/responses", request)
        async with state.lock:
            if state.closing:
                raise AgentSessionConflictError("Agent session is closing")
            key = (body.model_copy(deep=True), route)
            if state.activation_key is not None and state.activation_key != key:
                raise AgentSessionConflictError("Session already has another activation")
            if state.execution is None:
                state.activation_key = key
                state.execution = asyncio.create_task(self._execute_session(state, body, route))
            execution = state.execution
        try:
            return await asyncio.shield(execution)
        except asyncio.CancelledError:
            request_task = asyncio.current_task()
            if state.closing and request_task is not None and not request_task.cancelling():
                raise AgentSessionConflictError("Agent session is closing") from None
            raise

    async def _execute_session(
        self, state: NOOASessionState, body: NeMoGymResponseCreateParamsNonStreaming, route: str
    ) -> NeMoGymResponse:
        assert state.runner is not None
        try:
            with rollout_context(state.request.episode_id.capture_key):
                state.result = await state.runner.run(
                    NOOARunRequest(
                        responses_create_params=body,
                        model_url_path=route,
                        model_cookies=state.model_cookies,
                        resource_cookies=state.resources_cookies,
                        tool_access=state.tool_access,
                        task_id=state.request.task_id.task_id,
                        rollout_id=state.request.episode_id.capture_key,
                    )
                )
        except asyncio.CancelledError as error:
            state.result = getattr(error, "nooa_result", None)
            if state.result is not None:
                state.result.termination_reason = NOOATerminationReason.CANCELLED
            raise
        except Exception as error:
            if isinstance(error, NOOARunFailure):
                state.result = error.result
                state.result.termination_reason = NOOATerminationReason.INFRASTRUCTURE_ERROR
                state.result.termination_error = str(error)
            if is_transient_infrastructure_error(error):
                raise HTTPException(503, "NOOA dependency request failed") from error
            raise
        return self.report_outcome(
            finalize_run_result(state.result)[0],
            {
                "termination_reason": state.result.termination_reason,
                "model_status_code": state.result.model_status_code,
            },
        )

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        assert isinstance(state, NOOASessionState)
        async with state.lock:
            state.closing = True
            execution = state.execution
        if isinstance(state.runner, SandboxNOOARunner):
            # Stop the worker and capture its final evidence before cancelling
            # the controller task that may still be waiting for provider I/O.
            # An unconfirmed stop raises here and leaves this state retryable.
            await state.runner.close()
        if execution is not None:
            if not execution.done():
                execution.cancel()
                done, _ = await asyncio.wait({execution}, timeout=self.config.session_close_timeout_seconds)
                if not done:
                    raise TimeoutError(
                        "NOOA activation did not stop within the session close timeout; close must retry"
                    )
            await asyncio.gather(execution, return_exceptions=True)
        if isinstance(state.runner, SandboxNOOARunner):
            recovered = state.runner.artifact or state.runner.checkpoint
            if recovered is not None:
                state.resources_cookies.update(recovered.resource_cookies)
                state.model_cookies.update(recovered.model_cookies)
                if state.result is None and recovered.response is not None:
                    state.result = recovered.run_result()
                    # Late evidence cannot turn a failed activation into a
                    # successful or gradable result.
                    if execution is not None and execution.cancelled():
                        state.result.termination_reason = NOOATerminationReason.CANCELLED
                    elif execution is not None and (error := execution.exception()) is not None:
                        state.result.termination_reason = NOOATerminationReason.INFRASTRUCTURE_ERROR
                        state.result.termination_error = str(error)
                if state.result is not None:
                    state.result.resource_cookies.update(recovered.resource_cookies)
                    state.result.model_cookies.update(recovered.model_cookies)
        return self._session_evidence(state)

    def _session_evidence(self, state: NOOASessionState) -> AgentCloseSessionResponse:
        observations = state.runner.observations if isinstance(state.runner, SandboxNOOARunner) else None
        if state.result is not None:
            _, finalized = finalize_run_result(state.result)
            if observations is None:
                observations = finalized
            else:
                # The runner may have captured newer records and cleanup gaps
                # after the activation produced its result. Keep both sets of
                # gaps, including the normalized activation failure.
                observations = observations.model_copy(
                    update={
                        "records": list(
                            {
                                ("invocation", record.invocation_id)
                                if isinstance(record, AgentInvocation)
                                else ("record", record.model_dump_json()): record
                                for record in [*finalized.records, *observations.records]
                            }.values()
                        ),
                        "gaps": list(
                            {gap.model_dump_json(): gap for gap in [*observations.gaps, *finalized.gaps]}.values()
                        ),
                    }
                )
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=observations,
            resources_cookies=dict(
                state.result.resource_cookies if state.result is not None else state.resources_cookies
            )
            if state.tool_access is not None
            else None,
        )

    # ---- window-level RL (config.window_rl) ----

    def model_post_init(self, context: Any) -> None:
        if self.config.window_rl:
            self._setup_window_rl()
        super().model_post_init(context)

    def _setup_window_rl(self) -> None:
        self.registry = EpisodeRegistry(self.config.episode_registry_dir)
        # With carry-over, an unfinished episode is resumed or closed when the trainer polls it
        # (_episode), so nothing is read at startup: the registry holds every finished episode
        # too, and reading it all can take minutes before the server listens.
        if not self.config.carry_over_episodes:
            for state in self.registry.iter_all():
                if not state["done"]:
                    self._close_interrupted(state)
        if self.config.nooa.sandbox is not None:
            self.window_runner = SandboxedNOOARunner(
                sandbox=self.config.nooa.sandbox,
                server_client=self.server_client,
                model_server_name=self.config.model_server.name,
                max_policy_calls=self.config.max_policy_calls,
                # Other episodes' windows and grades must stay out of every sandbox.
                hide_paths=[self.config.episode_registry_dir] if self.config.episode_registry_dir else [],
            )
        else:
            self.window_runner = InProcessNOOARunner(
                invocation=self.config.nooa,
                server_client=self.server_client,
                model_server_name=self.config.model_server.name,
                max_policy_calls=self.config.max_policy_calls,
                context_window=self.config.context_window,
            )

    def multiple_workers_unsupported_reason(self) -> str | None:
        if self.config.window_rl:
            return "window-RL episodes live in this process, and a long-poll /run must reach the worker that holds its episode"
        return None

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        if self.config.window_rl:
            app.post("/suspend_all")(self.suspend_all)
            app.post("/resume_all")(self.resume_all)
            app.post("/end_all")(self.end_all)
        return app

    async def run(self, request: Request, body: NOOAAgentRunRequest) -> NOOAAgentVerifyResponse:
        if not self.config.window_rl:
            return await super().run(body)
        return await self._poll_window(request, body)

    async def _seed_and_run(
        self,
        body: NOOAAgentRunRequest,
        record: dict[str, Any],
        model_cookies: dict[str, str],
        resource_cookies: dict[str, str],
        windows: WindowRecorder,
        on_seed: Callable[[dict[str, Any]], None],
        resume_state_path: str | None,
    ) -> NOOARunResult:
        """Seed the resources session (updating ``resource_cookies``) and run the episode."""
        seed = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=record,
            cookies=resource_cookies,
        )
        await raise_for_status(seed)
        _merge_cookies(resource_cookies, seed)
        seed_info = await get_response_json(seed)
        seed_info = seed_info if isinstance(seed_info, dict) else {}
        on_seed(seed_info)

        try:
            async with asyncio.timeout(self.config.window_episode_timeout_secs) as episode_timeout:
                windows.episode_timeout = episode_timeout
                return await self.window_runner.run(
                    NOOARunRequest(
                        responses_create_params=body.responses_create_params,
                        model_url_path=self.url_path_for_run("/v1/responses", body),
                        model_cookies=model_cookies,
                        resource_cookies=resource_cookies,
                        windows=windows,
                        seed=seed_info,
                        resume_state_path=resume_state_path,
                        **_identity(body),
                    )
                )
        except TimeoutError as error:
            if not episode_timeout.expired():
                raise
            raise _EpisodeTimeoutExceeded(getattr(error.__cause__, "nooa_result", None)) from error

    def _live_recorders(self) -> list[tuple[str, WindowRecorder]]:
        return [
            (episode_id, episode.recorder)
            for episode_id, episode in self.episodes.items()
            if episode.recorder is not None and not episode.state["done"]
        ]

    async def suspend_all(self) -> dict[str, list[str]]:
        """Before a trainer checkpoint: pause every running episode at its next policy call.

        Returns once each episode's in-flight policy call finished, so everything it
        generated is staged. Tools already running keep running; ``resume_all`` lets the
        episodes go on, with their open windows still open.
        """
        live = self._live_recorders()
        await asyncio.gather(*(recorder.suspend() for _, recorder in live))
        return {"suspended": [episode_id for episode_id, _ in live]}

    async def resume_all(self) -> dict[str, list[str]]:
        """After a trainer checkpoint: let every paused episode continue."""
        live = [(episode_id, recorder) for episode_id, recorder in self._live_recorders() if recorder.suspended]
        await asyncio.gather(*(recorder.resume() for _, recorder in live))
        return {"resumed": [episode_id for episode_id, _ in live]}

    async def end_all(self) -> dict[str, list[str]]:
        """Before the job's last trainer checkpoint: end every running episode with graded windows.

        Each episode is paused (its in-flight policy call finishes), then stopped like an
        expired run_timeout (reason ``link_end``): the file is graded, and the open window
        gets its real reward if the file changed in it. With no change it is the final tail:
        masked if the file changed earlier in the episode, else reward 0. Returns once the
        episodes' last windows are emitted. An episode still starting is left paused; the
        trainer saves it as before, and the next server ends it with a masked
        ``agent_restarted`` window.
        """
        live = self._live_recorders()
        # Keep the episodes: one whose last window is taken during the pause leaves self.episodes.
        episodes = {episode_id: self.episodes[episode_id] for episode_id, _ in live}
        await asyncio.gather(*(recorder.suspend() for _, recorder in live))
        # Carry-over: these stay paused; the trainer saves them as live episodes and the next
        # job's server continues them (see _episode).
        carried = [episode_id for episode_id, _ in live if self._resumable(episodes[episode_id].state)]
        ended = [episode_id for episode_id, recorder in live if episode_id not in carried and recorder.end()]
        tasks = [task for episode_id in ended if (task := episodes[episode_id].task) is not None]
        if tasks:
            await asyncio.wait(tasks)  # not gather: a dropped request must not cancel the episodes
        return {"ended": ended, "carried": carried} if self.config.carry_over_episodes else {"ended": ended}

    def _resumable(self, state: dict[str, Any]) -> bool:
        """Carry-over is on, the episode was seeded (its workspace exists) and has turns left to carry."""
        return (
            self.config.carry_over_episodes
            and not state.get("done")
            and "seed" in state
            and "resource_cookies" in state
            and state.get("carry_overs", 0) < self.config.max_carry_overs
        )

    async def _poll_window(self, request: Request, body: NOOAAgentRunRequest) -> NOOAAgentVerifyResponse:
        """Long-poll: return window ``after + 1`` of the episode, starting the episode if new.

        Asking again with the same ``after`` returns the same window, so a lost response is
        recovered by re-polling.
        """
        extra = body.model_extra or {}
        episode_id = extra.get("episode_id")
        if not episode_id:
            raise HTTPException(status_code=400, detail="window_rl /run needs an episode_id")
        after = int(extra.get("after", 0))
        episode = self._episode(str(episode_id), request, body)
        windows = episode.state["windows"]
        while len(windows) <= after and not episode.state["done"]:
            await episode.changed.wait()
        if after >= len(windows):
            raise HTTPException(
                status_code=404,
                detail=f"episode {episode_id} ended with {len(windows)} windows; none after {after}",
            )
        if windows[after]["ng_window"]["final"] and self.config.episode_registry_dir:
            # Finished episodes are re-read from the registry if this response is lost.
            self.episodes.pop(episode_id, None)
        return NOOAAgentVerifyResponse.model_validate(windows[after])

    def _episode(self, episode_id: str, request: Request, body: NOOAAgentRunRequest) -> _Episode:
        if (episode := self.episodes.get(episode_id)) is not None:
            return episode
        if (state := self.registry.load(episode_id)) is not None:
            episode = _Episode(state)
            if not state["done"]:
                if self._resumable(state):
                    # Carried over from the previous trainer job: continue it.
                    state["carry_overs"] = state.get("carry_overs", 0) + 1
                    self.registry.save(state)
                    episode.task = asyncio.create_task(self._run_window_episode(episode, request, body, resume=True))
                else:
                    self._close_interrupted(state)
        elif int((body.model_extra or {}).get("after", 0)) > 0:
            # The caller already took windows of this episode, but this server no
            # longer has it (restarted without a registry): it cannot continue.
            raise HTTPException(status_code=404, detail=f"episode {episode_id} is unknown to this server")
        else:
            record = body.model_dump(mode="json")
            record.pop("after", None)
            episode = _Episode({"episode_id": episode_id, "record": record, "windows": [], "done": False})
            self.registry.save(episode.state)
            episode.task = asyncio.create_task(self._run_window_episode(episode, request, body))
        self.episodes[episode_id] = episode
        return episode

    def _close_interrupted(self, state: dict[str, Any]) -> None:
        """An episode the previous server process did not finish: end it with a masked window.

        Not resumed: the in-process NOOA run (CodeAct session, its message history and
        Python namespace) lives only in that process's running coroutine, and NOOA's
        agent snapshots do not capture an in-flight strategy call.
        """
        state["windows"].append(
            _end_marker_window(state["record"], len(state["windows"]) + 1)
            | {NOOA_TERMINATION_REASON_KEY: "agent_restarted", NOOA_TERMINATION_ERROR_KEY: None}
        )
        state["done"] = True
        self.registry.save(state)

    async def _run_window_episode(
        self, episode: _Episode, request: Request, body: NOOAAgentRunRequest, resume: bool = False
    ) -> None:
        """Run the episode; if this task itself crashes, end it with a masked window so polls never hang."""
        try:
            await self._window_episode_body(episode, request, body, resume)
        except Exception as error:  # noqa: BLE001 -- any bug here would otherwise hang every poller
            LOGGER.exception("window episode %s crashed", episode.state["episode_id"])
            state = episode.state
            if not (state["windows"] and state["windows"][-1]["ng_window"]["final"]):
                state["windows"].append(
                    _end_marker_window(state["record"], len(state["windows"]) + 1)
                    | {
                        NOOA_TERMINATION_REASON_KEY: "episode_crashed",
                        NOOA_TERMINATION_ERROR_KEY: f"{type(error).__name__}: {error}",
                    }
                )
            state["done"] = True
            try:
                self.registry.save(state)
            except Exception:  # noqa: BLE001 -- pollers are still answered from memory
                LOGGER.exception("could not persist crashed episode %s", state["episode_id"])
            episode.notify()

    async def _window_episode_body(
        self, episode: _Episode, request: Request, body: NOOAAgentRunRequest, resume: bool = False
    ) -> None:
        state = episode.state
        record = state["record"]
        # A carried-over episode re-seeds with its saved resources session: same workspace.
        resource_cookies = dict(state["resource_cookies"]) if resume else dict(request.cookies)

        def emit(window: ClosedWindow, extra: dict[str, Any] | None = None) -> None:
            state["windows"].append(self._window_result(record, recorder, window) | (extra or {}))
            state["cutter"] = vars(recorder.cutter).copy()
            state["call_ids"] = recorder.call_ids
            self.registry.save(state)
            episode.notify()

        def save_seed(seed: dict[str, Any]) -> None:
            # The episode's workspace (NOOA snapshot, submission history) for a later restart.
            state["seed"] = seed
            state["resource_cookies"] = dict(resource_cookies)  # the session, for a carry-over
            self.registry.save(state)

        def save_turn() -> None:
            # After every policy call, so a restart sees the cutter as it was.
            state["cutter"] = vars(recorder.cutter).copy()
            state["call_ids"] = recorder.call_ids
            self.registry.save(state)

        recorder = WindowRecorder(
            server_client=self.server_client,
            resources_server_name=self.config.resources_server.name,
            cookies=resource_cookies,
            on_window=emit,
            on_turn=save_turn,
            cutter=WindowCutter(
                level_weight=self.config.window_level_weight,
                level_min_turns=self.config.window_level_min_turns,
                level_max_windows=self.config.window_level_max_windows,
            ),
        )
        if resume:
            # The worker restarts from its NOOA snapshot and the relay from its saved chain;
            # the recorder continues the saved cutter, call ids and window count.
            for key, value in (state.get("cutter") or {}).items():
                setattr(recorder.cutter, key, value)
            recorder.restore(
                [
                    _placeholder_response().model_copy(update={"id": call_id})
                    for call_id in state.get("call_ids") or []
                ],
                closed_windows=len(state["windows"]),
            )
        episode.recorder = recorder
        run_result: NOOARunResult | None = None
        error: str | None = None
        transient = False
        try:
            run_result = await self._seed_and_run(
                body,
                record,
                dict(request.cookies),
                resource_cookies,
                recorder,
                save_seed,
                # In the registry dir, which every sandbox hides.
                resume_state_path=self.registry.resume_state_path(state["episode_id"]),
            )
            reason, error = run_result.termination_reason, run_result.termination_error
            status = run_result.model_status_code
            if (
                reason is NOOATerminationReason.MODEL_REJECTED
                and status is not None
                and (status in {408, 425, 429} or status >= 500)
            ):
                # The model server failed, not the policy: like any transient infrastructure failure.
                transient = True
                reason = "infra_error"
        except _EpisodeTimeoutExceeded as timeout:
            # keep_reward: the episode budget ran out, or the trainer's job ends (end_all);
            # the file is graded below like any end.
            run_result = timeout.result
            if recorder.ended:
                reason, error = "link_end", "the trainer job ended the episode at its last checkpoint"
            else:
                reason = "run_timeout"
                error = f"NOOA episode exceeded window_episode_timeout_secs={self.config.window_episode_timeout_secs}s"
        except Exception as failure:  # noqa: BLE001 -- the episode ends; its file is still graded
            run_result = failure.result if isinstance(failure, NOOARunFailure) else None
            transient = is_transient_infrastructure_error(failure)
            reason = "infra_error" if transient else "agent_error"
            error = f"{type(failure).__name__}: {failure}"

        closed = await recorder.close()
        # None: NOOA returned its result normally.
        final: dict[str, Any] = {NOOA_TERMINATION_REASON_KEY: reason or "completed", NOOA_TERMINATION_ERROR_KEY: error}
        if run_result is not None:
            observations = finalize_observation_gaps(
                run_result.episode.observations, termination_reason=reason, termination_error=error
            )
            final.update(_evidence(run_result, observations))
        state["done"] = True
        if not closed:
            state["windows"].append(_end_marker_window(record, len(recorder.windows) + 1) | final)
            self.registry.save(state)
            episode.notify()
            return
        closed[-1].final = True
        for window in closed:
            if transient:
                # Not the policy's fault: the cut-short tail gets no reward.
                window.window = replace(window.window, reward=None)
            emit(window, final if window.final else None)

    @staticmethod
    def _window_result(record: dict[str, Any], recorder: WindowRecorder, window: ClosedWindow) -> dict[str, Any]:
        response = recorder.responses[window.window.last_turn]
        return record | {
            "response": response.model_dump(mode="json"),
            "reward": 0.0 if window.masked else window.window.reward,
            TERMINAL_RESPONSE_ID_KEY: window.last_call_id,
            "ng_window": window.to_json(),
        }


if __name__ == "__main__":
    NOOAAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = NOOAAgent.run_webserver()  # noqa: F401
