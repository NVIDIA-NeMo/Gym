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
"""Toolathlon-Verified: one task container per rollout, graded by the task's own evaluation script.

Seeding a session starts a sandbox from the Toolathlon task image, copies the Toolathlon checkout and the
operator's account set into it, runs the task's preprocess and starts a tool bridge. The agent's tool calls are relayed to that
bridge. Verify runs the task's evaluation script in the same container and stops it.

A rollout whose container, account set or tools failed is masked with a ``toolathlon_verified:<kind>``
failure kind. A rollout the policy lost (a wrong result, no steps left, no time left) scores 0 unmasked.
"""

import asyncio
import copy
import logging
import shutil
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any, ClassVar

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, field_validator
from tenacity import AsyncRetrying, retry_if_result, stop_after_attempt, wait_chain, wait_fixed

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.sandbox import AsyncSandbox, create_provider, resolve_provider_config, resolve_provider_metadata
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_ERROR_HEADER,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedRejectedError,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.toolathlon_verified.account_lock import AccountLock, AccountLockTimeout
from resources_servers.toolathlon_verified.checkout import (
    CheckoutError,
    ToolathlonCheckout,
    binary_for_this_machine,
)
from resources_servers.toolathlon_verified.sandbox import (
    BRIDGE_LOG,
    PREPROCESS_LOG,
    TaskSandbox,
    TaskSandboxError,
    new_scratch_dir,
    task_sandbox_spec,
)
from resources_servers.toolathlon_verified.task_data import TaskData
from resources_servers.toolathlon_verified.trajectory import (
    CLAIM_DONE_TOOL,
    STATUS_MAX_TURNS,
    STATUS_SUCCESS,
    agent_status,
    trajectory_log,
)


LOGGER = logging.getLogger(__name__)
SERVER_NAME = "toolathlon_verified"
TIME_LIMIT_MESSAGE = "Error: the task's time limit is reached; no further tool calls run."
UNAVAILABLE_MESSAGE = "Error: the task environment is unavailable."


# What a rate-limited Google or HTTP API call leaves in an evaluation script's failure reason.
DEFAULT_EVALUATION_RATE_LIMIT_MARKERS = [
    "Quota exceeded",
    "RATE_LIMIT_EXCEEDED",
    "rateLimitExceeded",
    "RESOURCE_EXHAUSTED",
    "Too Many Requests",
]


class AccountErrorMarker(BaseModel):
    """Text in a tool's output that shows the account set failed, not the policy."""

    kind: str = Field(description="Reported as toolathlon_verified:<kind>.")
    tool_prefix: str = Field(description="Only outputs of tools whose name starts with this are searched.")
    text: str


DEFAULT_ACCOUNT_ERROR_MARKERS = [
    AccountErrorMarker(kind="google_oauth_expired", tool_prefix="google", text="invalid_grant"),
    AccountErrorMarker(kind="search_credits_exhausted", tool_prefix="local_web_search", text="Not enough credits"),
    AccountErrorMarker(kind="github_rate_limited", tool_prefix="github", text="secondary rate limit"),
]


class ToolathlonVerifiedResourcesServerConfig(BaseResourcesServerConfig):
    toolathlon_checkout: str = Field(
        default="",
        description="A Toolathlon checkout at the pinned commit. Empty: Gym clones the pinned commit on first use.",
    )
    account_set_dir: str = Field(
        default="",
        description="The run's account set: a folder whose files go into the task container's configs/. "
        "Empty: the configs/ of toolathlon_checkout.",
    )
    github_mcp_server_binaries: dict[str, str] = Field(
        default_factory=dict,
        description="A GitHub MCP server binary per machine architecture of this host (platform.machine()), "
        "replacing the checkout's, which upstream ships for x86_64 only.",
    )
    task_image: str = Field(description="The Toolathlon task image: an OCI reference, or a .sqsh file for enroot.")
    require_pinned_commit: bool = True
    sandbox_provider: str = "sandbox"
    sandbox_config: dict[str, JsonValue] = Field(default_factory=dict)
    max_active_sandboxes: int = Field(default=8, ge=1)
    sandbox_queue_timeout_s: float = Field(default=7200, gt=0)
    sandbox_ready_timeout_s: float = Field(default=600, gt=0)
    sandbox_start_attempts: int = Field(
        default=3, ge=1, description="Starts of a task sandbox before the rollout is masked as sandbox_start_failed."
    )
    sandbox_start_retry_delay_s: float = Field(default=15, ge=0)
    setup_timeout_s: float = Field(default=600, gt=0)
    preprocess_timeout_s: float = Field(default=1800, gt=0)
    bridge_ready_timeout_s: float = Field(default=600, gt=0)
    tool_call_timeout_s: float = Field(default=600, gt=0)
    evaluation_timeout_s: float = Field(default=1800, gt=0)
    cleanup_timeout_s: float = Field(default=120, gt=0)
    task_time_limit_s: float = Field(
        default=5400, gt=0, description="From the end of setup; later tool calls are refused and the rollout scores 0."
    )
    max_steps: int = Field(default=100, ge=1, description="The step limit the checkout's task config records.")
    account_lock_dir: str | None = Field(
        default=None,
        description="A directory every run on this account set can reach. Unset: only this server's own rollouts "
        "of a shared-account task wait for each other.",
    )
    account_lock_timeout_s: float = Field(default=14400, gt=0)
    account_lock_stale_after_s: float = Field(default=600, gt=0)
    account_error_markers: list[AccountErrorMarker] = Field(
        default_factory=lambda: list(DEFAULT_ACCOUNT_ERROR_MARKERS)
    )
    mask_account_errors: bool = True
    evaluation_rate_limit_markers: list[str] = Field(
        default_factory=lambda: list(DEFAULT_EVALUATION_RATE_LIMIT_MARKERS),
        description="Texts in a failed evaluation's reason that show an account refused the evaluation script's "
        "own requests. The script then checked nothing, so with mask_account_errors the rollout is masked.",
    )
    evaluation_rate_limit_backoff_s: list[float] = Field(
        default_factory=lambda: [15, 30, 60, 60, 60, 60],
        description="Waits before each rerun of an evaluation that was rate limited: one rerun per entry, so the "
        "reruns outlast a per-minute quota window. The rollout is masked only if the last rerun is rate limited "
        "too. Empty: no rerun.",
    )
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED

    @field_validator("sandbox_config")
    @classmethod
    def read_sandbox_config_keys(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        unknown = sorted(set(value) - {"provider_options", "metadata", "env"})
        if unknown:
            raise ValueError(f"sandbox_config supports only provider_options, metadata and env, not {unknown}")
        return value


async def _wait_before_rerun(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _evaluation_details(result: dict[str, Any]) -> object:
    return result.get("failure") if result.get("failure") is not None else result.get("details")


# One schema for a prepared row's task fields: what collation validates is what seed and verify parse.
ToolathlonTask = TaskData


class ToolathlonSeedRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: ToolathlonTask


class ToolathlonVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: ToolathlonTask


class ToolathlonVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    evaluation_completed: bool
    agent_status: str | None = None
    evaluation_pass: bool | None = None
    evaluation_details: str | None = None
    tool_calls: int = 0
    account_errors: list[str] = Field(default_factory=list)
    setup_s: float = 0
    elapsed_s: float = 0


@dataclass
class _Session:
    task: ToolathlonTask
    box: TaskSandbox | None = None
    scratch: Path | None = None
    lock: AccountLock | None = None
    local_lock: asyncio.Lock | None = None
    owns_slot: bool = False
    failure: tuple[str, str] | None = None
    tool_calls: int = 0
    account_errors: list[str] = field(default_factory=list)
    timed_out: bool = False
    created_at: float = field(default_factory=monotonic)
    ready_at: float | None = None
    # Tool calls the server accepted and has not answered. Verify and release wait for them, then refuse new ones.
    tool_calls_running: int = 0
    no_tool_call_running: asyncio.Event = field(default_factory=asyncio.Event)
    closing: bool = False


def _task_prompt(body: ToolathlonVerifyRequest) -> str:
    items = body.responses_create_params.input
    if isinstance(items, str):
        return items
    for item in reversed(items):
        role = item.get("role") if isinstance(item, dict) else getattr(item, "role", None)
        if role == "user":
            content = item.get("content") if isinstance(item, dict) else item.content
            return content if isinstance(content, str) else ""
    return ""


class ToolathlonVerifiedResourcesServer(SimpleResourcesServer):
    config: ToolathlonVerifiedResourcesServerConfig
    seed_request_model: ClassVar[type[BaseSeedSessionRequest]] = ToolathlonSeedRequest
    _sessions: dict[str, _Session] = PrivateAttr(default_factory=dict)
    _sandbox_slots: asyncio.Semaphore = PrivateAttr()
    _local_locks: dict[str, asyncio.Lock] = PrivateAttr(default_factory=dict)
    _checkout: ToolathlonCheckout | None = PrivateAttr(default=None)
    _project_archive: Path | None = PrivateAttr(default=None)
    _code_archive: Path | None = PrivateAttr(default=None)
    _pack_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    _archive_dir: Path | None = PrivateAttr(default=None)

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        self._sandbox_slots = asyncio.Semaphore(self.config.max_active_sandboxes)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(inner_app: FastAPI):
            # Fail at startup, not on the first rollout, when the checkout or the account set is unusable.
            # This is also where the pinned commit is cloned on first use.
            await asyncio.to_thread(self._get_checkout)
            try:
                async with parent_lifespan(inner_app) as value:
                    yield value
            finally:
                results = await asyncio.gather(
                    *(self.release_session_state(key) for key in list(self._sessions)), return_exceptions=True
                )
                if self._archive_dir is not None:
                    shutil.rmtree(self._archive_dir, ignore_errors=True)
                failures = [result for result in results if isinstance(result, BaseException)]
                if failures:
                    raise BaseExceptionGroup("Toolathlon task sandbox shutdown failed", failures)

        app.router.lifespan_context = lifespan
        # Registered last, so the protocol routes above match first.
        app.post("/{tool_name}")(self.call_tool)
        return app

    def _get_checkout(self) -> ToolathlonCheckout:
        if self._checkout is None:
            self._checkout = ToolathlonCheckout(
                self.config.toolathlon_checkout or None,
                account_set=self.config.account_set_dir or None,
                github_mcp_server=binary_for_this_machine(self.config.github_mcp_server_binaries),
                require_pinned_commit=self.config.require_pinned_commit,
            )
        return self._checkout

    async def _get_archives(self) -> tuple[Path, Path]:
        """Pack what every rollout uploads, once per server: the harness code with the account set, and the
        harness code alone, which replaces the container's copy before grading."""
        async with self._pack_lock:
            if self._project_archive is None or self._code_archive is None:
                self._archive_dir = new_scratch_dir()
                checkout = self._get_checkout()
                self._code_archive = await asyncio.to_thread(checkout.pack_code, self._archive_dir / "code.tar")
                self._project_archive = await asyncio.to_thread(
                    checkout.pack_project, self._archive_dir / "project.tar"
                )
        return self._project_archive, self._code_archive

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def initialize_session_state(self, session_id: str, body: ToolathlonSeedRequest) -> None:
        task = body.verifier_metadata
        try:
            self._get_checkout().task_dir(task.task_id)
        except CheckoutError as error:
            raise ResourcesSeedRejectedError(str(error)) from error
        commit = self._get_checkout().commit
        if task.checkout_commit and commit and task.checkout_commit != commit:
            # The row's prompt and tools would be one revision's and the grading another's.
            raise ResourcesSeedRejectedError(
                f"the row of task {task.task_id!r} was prepared from Toolathlon commit {task.checkout_commit}, and "
                f"this server's checkout is at {commit}; prepare the rows again from this checkout"
            )
        state = _Session(task)
        self._sessions[session_id] = state  # published before the first await, so release can reach it
        try:
            await self._start_task(state)
        except TaskSandboxError as error:
            state.failure = (error.kind, error.detail)
        except AccountLockTimeout as error:
            state.failure = ("account_lock_timeout", str(error))
        except TimeoutError:
            state.failure = ("sandbox_queue_timeout", "no account lock or sandbox slot became free in time")
        except Exception as error:
            # A failed seed would end the whole collection run; the rollout is masked at verify instead.
            LOGGER.exception("Toolathlon task %s could not start", task.task_id)
            state.failure = ("sandbox_start_failed", f"{type(error).__name__}: {error}")
        if state.failure is not None:
            state.failure = (state.failure[0], state.failure[1][:4000])
            LOGGER.warning("Toolathlon task %s is masked: %s: %s", task.task_id, *state.failure)
            # Free the container and the lock now; the masked verify needs neither.
            try:
                await self._release_resources(state)
            except Exception:
                # The container, its slot and its lock stay owned; the release after verify stops it again.
                LOGGER.exception("Toolathlon task %s: the failed task container did not stop", task.task_id)
        else:
            state.ready_at = monotonic()

    async def _start_task(self, state: _Session) -> None:
        config, task = self.config, state.task
        if task.account_lock:
            local_lock = self._local_locks.setdefault(task.account_lock, asyncio.Lock())
            async with asyncio.timeout(config.account_lock_timeout_s):
                await local_lock.acquire()
            state.local_lock = local_lock
            if config.account_lock_dir:
                lock = AccountLock(
                    config.account_lock_dir, task.account_lock, stale_after_s=config.account_lock_stale_after_s
                )
                await lock.acquire(owner={"task": task.task_id}, timeout_s=config.account_lock_timeout_s)
                state.lock = lock
        async with asyncio.timeout(config.sandbox_queue_timeout_s):
            await self._sandbox_slots.acquire()
        state.owns_slot = True

        checkout = self._get_checkout()
        project_archive, code_archive = await self._get_archives()
        state.scratch = new_scratch_dir()
        task_archive = await asyncio.to_thread(checkout.pack_task, task.task_id, state.scratch / "task.tar")

        global_config = self.server_client.global_config_dict
        provider_config = copy.deepcopy(resolve_provider_config(config.sandbox_provider, global_config))
        metadata = (
            resolve_provider_metadata(config.sandbox_provider, global_config)
            | dict(config.sandbox_config.get("metadata", {}))
            | {"toolathlon-task": task.task_id[:63]}
        )
        lifetime_s = (
            config.sandbox_ready_timeout_s
            + config.setup_timeout_s
            + config.preprocess_timeout_s
            + config.bridge_ready_timeout_s
            + config.task_time_limit_s
            + config.evaluation_timeout_s * (1 + len(config.evaluation_rate_limit_backoff_s))
            + sum(config.evaluation_rate_limit_backoff_s)
            + config.cleanup_timeout_s
        )
        spec = task_sandbox_spec(
            image=config.task_image,
            ttl_s=lifetime_s,
            ready_timeout_s=config.sandbox_ready_timeout_s,
            env=dict(config.sandbox_config.get("env", {})),
            provider_options=copy.deepcopy(config.sandbox_config.get("provider_options", {})),
            metadata=metadata,
        )
        # A start can fail for reasons a moment's wait clears, such as a host that briefly runs out of file
        # handles while it unpacks the image. Nothing of the task has run yet, so a fresh sandbox is safe.
        for attempt in range(1, config.sandbox_start_attempts + 1):
            sandbox = AsyncSandbox(create_provider(provider_config))
            state.box = TaskSandbox(sandbox=sandbox, task=task.task_id, scratch=state.scratch)
            try:
                await sandbox.start(spec)
                break
            except Exception as error:
                # A failed start can leave a container behind, for example when it was created and the upload of
                # its files failed. Until that one is stopped, the session owns it and starts no other.
                try:
                    await sandbox.stop(timeout_s=config.cleanup_timeout_s)
                except Exception as stop_error:
                    raise TaskSandboxError(
                        "sandbox_start_failed",
                        f"start {attempt} failed ({type(error).__name__}: {error}) and its sandbox did not stop "
                        f"({type(stop_error).__name__}: {stop_error})",
                    ) from error
                state.box = None
                if attempt == config.sandbox_start_attempts:
                    raise
                LOGGER.warning("Toolathlon task %s: sandbox start %d failed: %s", task.task_id, attempt, error)
                await asyncio.sleep(config.sandbox_start_retry_delay_s * attempt)
        await state.box.copy_checkout(
            project_archive, task_archive, code_archive=code_archive, timeout_s=config.setup_timeout_s
        )
        try:
            await state.box.preprocess(max_steps=config.max_steps, timeout_s=config.preprocess_timeout_s)
        except TaskSandboxError as error:
            # Preprocess resets the task's external accounts, so this is where an expired token shows first.
            log = await state.box.log_tail(PREPROCESS_LOG)
            marker = next((m for m in config.account_error_markers if m.text in log), None)
            raise TaskSandboxError(marker.kind if marker else error.kind, error.detail) from error
        await state.box.stash_grading_files(timeout_s=config.setup_timeout_s)
        await state.box.start_bridge(timeout_s=config.bridge_ready_timeout_s)
        served = {tool["name"] for tool in state.box.tools}
        missing = sorted(set(task.tools) - served)
        if missing:
            log = await state.box.log_tail(BRIDGE_LOG, limit=2000)
            raise TaskSandboxError("tools_unavailable", f"the task container does not serve {missing}\n{log}")

    def _rate_limit_marker(self, result: dict[str, Any]) -> str | None:
        """The text that shows a failed evaluation was refused by an account, so it checked nothing."""
        if result.get("pass") is True:
            return None
        details = str(_evaluation_details(result))
        return next((marker for marker in self.config.evaluation_rate_limit_markers if marker in details), None)

    async def _evaluate(self, state: _Session, trajectory: dict[str, Any]) -> dict[str, Any]:
        """Run the task's evaluation, and run it again after each backoff wait while it is rate limited.

        Returns the last result, which is still rate limited when every rerun was.
        """
        assert state.box is not None
        waits = self.config.evaluation_rate_limit_backoff_s
        reruns = AsyncRetrying(
            retry=retry_if_result(lambda result: self._rate_limit_marker(result) is not None),
            wait=wait_chain(*(wait_fixed(seconds) for seconds in waits)) if waits else wait_fixed(0),
            stop=stop_after_attempt(len(waits) + 1),
            retry_error_callback=lambda retry_state: retry_state.outcome.result(),
            sleep=_wait_before_rerun,
            before_sleep=lambda retry_state: LOGGER.warning(
                "The evaluation of %s was rate limited; rerun %d of %d in %.0f s",
                state.task.task_id,
                retry_state.attempt_number,
                len(waits),
                retry_state.next_action.sleep,
            ),
        )
        return await reruns(
            state.box.evaluate, trajectory, agent_succeeded=True, timeout_s=self.config.evaluation_timeout_s
        )

    async def _release_resources(self, state: _Session) -> None:
        if state.box is not None:
            await state.box.sandbox.stop(timeout_s=self.config.cleanup_timeout_s)
            state.box = None
        if state.scratch is not None:
            await asyncio.to_thread(shutil.rmtree, state.scratch, True)
            state.scratch = None
        if state.owns_slot:
            self._sandbox_slots.release()
            state.owns_slot = False
        if state.lock is not None:
            await state.lock.release()
            state.lock = None
        if state.local_lock is not None:
            state.local_lock.release()
            state.local_lock = None

    async def release_session_state(self, session_id: str) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            return
        await self._finish_tool_calls(state)
        await self._release_resources(state)
        self._sessions.pop(session_id, None)

    async def _finish_tool_calls(self, state: _Session) -> None:
        """Refuse further tool calls and wait for the accepted ones, so none runs into grading or a stopped box."""
        state.closing = True
        if state.tool_calls_running:
            try:
                async with asyncio.timeout(self.config.tool_call_timeout_s + 60):
                    await state.no_tool_call_running.wait()
            except TimeoutError:
                LOGGER.warning("Toolathlon task %s: a tool call did not end before release", state.task.task_id)

    async def call_tool(self, tool_name: str, request: Request) -> PlainTextResponse:
        """Relay one tool call to the session's task container."""
        session_id = request.session.get(SESSION_ID_KEY, "")
        state = self._sessions.get(session_id)
        if state is None or state.closing:
            raise ResourcesSessionLostError(f"no Toolathlon session for tool call {tool_name!r}")
        # Counted before the first await, so a verify or release that starts now waits for this call.
        state.tool_calls_running += 1
        state.no_tool_call_running.clear()
        try:
            return await self._relay_tool_call(state, tool_name, request)
        finally:
            state.tool_calls_running -= 1
            if not state.tool_calls_running:
                state.no_tool_call_running.set()

    async def _relay_tool_call(self, state: _Session, tool_name: str, request: Request) -> PlainTextResponse:
        ends_rollout = {TOOL_ERROR_HEADER: "true", END_ACTIVATION_HEADER: "true"}
        if state.failure is not None or state.box is None:
            # The rollout is masked whatever the model does, so stop it instead of spending model calls.
            return PlainTextResponse(UNAVAILABLE_MESSAGE, headers=ends_rollout)
        if tool_name not in state.task.tools:
            return PlainTextResponse(
                f"Error: tool {tool_name!r} is not available for this task.", headers={TOOL_ERROR_HEADER: "true"}
            )
        if state.ready_at is not None and monotonic() - state.ready_at > self.config.task_time_limit_s:
            state.timed_out = True
            return PlainTextResponse(TIME_LIMIT_MESSAGE, headers=ends_rollout)
        try:
            arguments = await request.json()
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            return PlainTextResponse(
                "Error: tool arguments must be a JSON object.", headers={TOOL_ERROR_HEADER: "true"}
            )
        state.tool_calls += 1
        try:
            result = await state.box.call_tool(tool_name, arguments, timeout_s=self.config.tool_call_timeout_s)
        except TaskSandboxError as error:
            state.failure = (error.kind, f"{tool_name}: {error.detail}"[:4000])
            LOGGER.warning("Toolathlon task %s lost its container: %s", state.task.task_id, state.failure[1])
            return PlainTextResponse(UNAVAILABLE_MESSAGE, headers=ends_rollout)
        for marker in self.config.account_error_markers:
            if tool_name.startswith(marker.tool_prefix) and marker.text in result.output:
                state.account_errors.append(marker.kind)
        headers = {TOOL_ERROR_HEADER: "true"} if result.is_error else {}
        if tool_name == CLAIM_DONE_TOOL:
            headers[END_ACTIVATION_HEADER] = "true"
        return PlainTextResponse(result.output, headers=headers)

    async def verify(self, request: Request, body: ToolathlonVerifyRequest) -> ToolathlonVerifyResponse:
        session_id = request.session.get(SESSION_ID_KEY, "")
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                outcome: dict[str, Any] = lost_session_verification("no Toolathlon session at verify") | {
                    "evaluation_completed": False
                }
            elif verification.is_live:
                outcome = await self._score(self._sessions[session_id], body)
                verification.retain(outcome)
            else:
                outcome = verification.retained
        return ToolathlonVerifyResponse.model_validate(body.model_dump() | outcome)

    async def _score(self, state: _Session, body: ToolathlonVerifyRequest) -> dict[str, Any]:
        now = monotonic()
        await self._finish_tool_calls(state)
        outcome: dict[str, Any] = {
            "reward": 0.0,
            "evaluation_completed": False,
            "tool_calls": state.tool_calls,
            "account_errors": sorted(set(state.account_errors)),
            "setup_s": (state.ready_at or now) - state.created_at,
            "elapsed_s": now - (state.ready_at or now),
        }

        def masked(kind: str, reason: str) -> dict[str, Any]:
            return outcome | {
                "mask_sample": True,
                "failure_kind": f"{SERVER_NAME}:{kind}",
                "failure_reason": reason[:4000],
            }

        if state.task.task_id != body.verifier_metadata.task_id:
            return masked("task_mismatch", "verify names another task than the seed")
        if state.failure is not None:
            return masked(*state.failure)
        if state.account_errors and self.config.mask_account_errors:
            kinds = sorted(set(state.account_errors))
            return masked(kinds[0], f"tool outputs reported account failures: {', '.join(kinds)}")
        status = agent_status(body.response)
        outcome["agent_status"] = status
        # The limit covers the model's last reply too: a rollout whose final answer arrives after it has no
        # later tool call to be refused, so the clock is read here as well.
        if state.timed_out or outcome["elapsed_s"] > self.config.task_time_limit_s:
            return outcome | {
                "evaluation_completed": True,
                "failure_kind": f"{SERVER_NAME}:task_time_limit",
                "failure_reason": f"the task ran past its {self.config.task_time_limit_s:g}s limit",
            }
        if status != STATUS_SUCCESS:
            # As in the upstream harness, only an agent that ended the task itself is evaluated.
            return outcome | {"evaluation_completed": True}
        try:
            result = await self._evaluate(state, trajectory_log(_task_prompt(body), body.response, status=status))
        except TaskSandboxError as error:
            return masked(error.kind, error.detail)
        passed = result.get("pass") is True
        details = _evaluation_details(result)
        marker = self._rate_limit_marker(result)
        if marker is not None and self.config.mask_account_errors:
            return masked("evaluation_rate_limited", f"the evaluation was rate limited ({marker}): {details}")
        return outcome | {
            "reward": float(passed),
            "evaluation_completed": True,
            "evaluation_pass": passed,
            "evaluation_details": None if details is None else str(details)[:4000],
        }

    def compute_metrics(self, tasks: list[list[dict[str, JsonValue]]]) -> dict[str, JsonValue]:
        """Pass rate and how rollouts ended. Gym passes only unmasked rows and reports the masked ones as coverage."""
        rows = [row for task in tasks for row in task]
        time_limit_kind = f"{SERVER_NAME}:task_time_limit"
        return {
            f"{SERVER_NAME}/scored_rollouts": len(rows),
            f"{SERVER_NAME}/pass_rate": sum(float(row["reward"]) for row in rows) / len(rows) if rows else None,
            f"{SERVER_NAME}/ran_out_of_steps": sum(row.get("agent_status") == STATUS_MAX_TURNS for row in rows),
            f"{SERVER_NAME}/ran_out_of_time": sum(row.get("failure_kind") == time_limit_kind for row in rows),
        }

    def get_key_metrics(self, agent_metrics: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {key: value for key, value in agent_metrics.items() if key.startswith(f"{SERVER_NAME}/")}


def _fixture_server() -> ToolathlonVerifiedResourcesServer:
    config = ToolathlonVerifiedResourcesServerConfig(
        host="127.0.0.1",
        port=9000,
        name="toolathlon_verified_fixture",
        entrypoint="app.py",
        toolathlon_checkout="fixture",
        task_image="fixture",
    )
    return ToolathlonVerifiedResourcesServer.model_construct(config=config)


class _FixtureRequest(ToolathlonVerifyRequest):
    """A verify request plus what the fixture's stand-in task container reports."""

    fixture_evaluation: dict[str, JsonValue] | None = Field(default=None, exclude=True)
    fixture_failure: list[str] | None = Field(default=None, exclude=True)


class _FixtureBox:
    def __init__(self, evaluation: dict[str, JsonValue] | None) -> None:
        self.evaluation = evaluation
        self.sandbox = self

    async def evaluate(self, trajectory: dict[str, Any], **_: Any) -> dict[str, Any]:
        if self.evaluation is None:
            raise TaskSandboxError("evaluation_failed", "no evaluation result")
        return dict(self.evaluation)

    async def stop(self, **_: Any) -> None:
        return None


async def _invoke_fixture(
    server: ToolathlonVerifiedResourcesServer, body: _FixtureRequest
) -> ToolathlonVerifyResponse:
    session_id = "fixture-session"
    state = _Session(body.verifier_metadata, box=_FixtureBox(body.fixture_evaluation), ready_at=monotonic())
    if body.fixture_failure is not None:
        state.failure = (body.fixture_failure[0], body.fixture_failure[1])
    server._sessions[session_id] = state
    server._verification_receipts.pop(session_id, None)
    return await server.verify(SimpleNamespace(session={SESSION_ID_KEY: session_id}), body)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=_FixtureRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    invoke=_invoke_fixture,
)


if __name__ == "__main__":
    ToolathlonVerifiedResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = ToolathlonVerifiedResourcesServer.run_webserver()  # noqa: F401
