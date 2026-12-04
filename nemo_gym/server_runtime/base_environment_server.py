# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared lifecycle for environment servers, and the base for those that serve each episode's tools."""

import asyncio
import dataclasses
import json
import logging
import re
import shlex
from abc import abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field, replace
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Optional, TypeVar

from aiohttp import ClientConnectionError, ClientPayloadError, ClientResponseError
from anyio import CancelScope
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import (
    ConfigDict,
    Field,
    JsonValue,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)
from starlette.datastructures import Headers
from typing_extensions import Self

from nemo_gym.client.http_client import format_exception_with_response_body
from nemo_gym.config.config_types import (
    AggregateMetrics,
    AggregateMetricsRequest,
    BaseRunServerInstanceConfig,
    ConfigError,
)
from nemo_gym.core.episode_context import rollout_context
from nemo_gym.core.episode_types import BaseEpisodeRequest, BaseEpisodeResponse, EpisodeId
from nemo_gym.core.failure_kinds import EPISODE_FAILED, PROVIDER_SETUP_FAILED, SESSION_RELEASE_FAILED, FailureStage
from nemo_gym.core.failure_records import EpisodeFailure, FailureBoundary, FailureReport
from nemo_gym.core.failure_transport import reply_failure_report, report_for_current_request
from nemo_gym.core.model_call_sampling import MODEL_SAMPLING_NULL, encode_model_sampling
from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.config import resolve_provider_config, resolve_provider_metadata
from nemo_gym.sandbox.providers.base import (
    SandboxProviderOptionTypeError,
    SandboxSpec,
    SupportsSandboxSidecars,
    SupportsSandboxSnapshot,
)
from nemo_gym.sandbox.providers.local.provider import LocalProvider
from nemo_gym.sandbox.utils import cpu_cap_env
from nemo_gym.server_runtime._checkpoint.control import CheckpointMode
from nemo_gym.server_runtime._checkpoint.environment import EnvironmentParticipant
from nemo_gym.server_runtime._checkpoint.errors import ControlError
from nemo_gym.server_runtime._checkpoint.participant_workers import install_server_participant
from nemo_gym.server_runtime._checkpoint.settings import checkpoint_settings
from nemo_gym.server_runtime._checkpoint.steps import StepType
from nemo_gym.server_runtime.attempt_sandbox import (
    AttemptSandbox,
    AttemptSandboxConfig,
    SandboxGroupSpec,
    VerifierMode,
    VerifierSandboxConfig,
    verifier_group_key,
)
from nemo_gym.server_runtime.base_server import SimpleServer
from nemo_gym.server_runtime.episode_tokens import (
    EPISODE_TOKEN_HEADER,
    EpisodeTokenClaims,
    EpisodeTokens,
    episode_token_secret,
)
from nemo_gym.server_runtime.episode_tools import EpisodeToolset, ToolArgumentsError, ToolCallRecord, ToolSpec
from nemo_gym.server_runtime.owned_sandboxes import OwnedSandboxes, check_network_rule
from nemo_gym.server_runtime.request_handling.rollout_context import RolloutContextMiddleware
from nemo_gym.server_runtime.request_handling.session_routing import SessionKind, SessionOwners
from nemo_gym.server_runtime.tool_access import (
    END_ACTIVATION_HEADER,
    TOOL_CALL_ID_HEADER,
    TOOL_ERROR_HEADER,
    DirectHTTPToolAccess,
    MCPStreamableHTTPConnection,
    MCPToolAccess,
    ToolAccess,
)
from nemo_gym.telemetry.concurrency import MeteredSemaphore


if TYPE_CHECKING:
    import mcp.types


LOGGER = logging.getLogger(__name__)
# An environment server either records boundaries or restarts its episodes; it has no stateless mode.
_ENVIRONMENT_CHECKPOINT_MODES = ("restart_only", "exported")

EpisodeRequestT = TypeVar("EpisodeRequestT", bound=BaseEpisodeRequest[Any])
EpisodeResponseT = TypeVar("EpisodeResponseT", bound=BaseEpisodeResponse[Any])
CleanupCallback = Callable[[], Awaitable[None]]
# Provider label values stay within the common 63-character limit.
_LABEL_LIMIT = 63
# The owned sandbox block of a server whose base class starts attempt sandboxes: its sandbox_config, started on its
# sandbox_provider. Such a server lists it in owned_sandbox_blocks and sets lends_sandboxes.
ATTEMPT_SANDBOX_BLOCKS: Mapping[str, str] = MappingProxyType(
    {"sandbox_config": "sandbox_provider", "verifier_sandbox": "verifier_sandbox.provider"}
)


class BaseEnvironmentServerConfig(BaseRunServerInstanceConfig):
    """Configure protocol-neutral episode limits."""

    model_config = ConfigDict(extra="forbid")

    max_concurrent_episodes: PositiveInt | None = None
    queue_timeout_seconds: PositiveFloat | None = None
    default_episode_timeout_seconds: PositiveFloat | None = None
    cleanup_timeout_seconds: PositiveFloat = Field(
        description="Timeout for each cleanup callback; total final cleanup may take this limit per registered owner."
    )

    @model_validator(mode="after")
    def validate_queue_timeout(self) -> Self:
        if self.max_concurrent_episodes is not None and self.queue_timeout_seconds is None:
            raise ValueError("queue_timeout_seconds is required when max_concurrent_episodes is enabled")
        return self


class AttemptSandboxEnvironmentServerConfig(BaseEnvironmentServerConfig):
    """Configure an Environment Server whose base class starts, lends and stops each attempt's sandbox group.

    ``sandbox_provider`` names a top-level sandbox provider block and ``sandbox_config`` the group's settings; set both
    or neither. Together they start a group at seed for the agent on every attempt. For a checked model-only
    agent, ``verifier_sandbox`` starts just the separate verifier's group at verification.
    The Resources Server's seed declares where verification runs (``VerifierMode``). Each group starts from
    ``sandbox_config`` with the Resources Server's overrides (``SandboxGroupSpec``), and stops once nothing
    borrows it. Unset, the server starts no sandbox, as before, and refuses a Resources Server whose declaration needs
    one. Size ``ttl_s`` to cover the episode, cleanup and any checkpoint pauses.
    """

    sandbox_provider: str | None = None
    sandbox_config: AttemptSandboxConfig | None = None
    verifier_sandbox: VerifierSandboxConfig | None = None
    checkpoint_workspace: bool | Literal["when_supported"] = Field(
        default=False,
        description="Snapshot the attempt workspace and rebind the restored agent to its fork on continuation.",
    )

    @model_validator(mode="after")
    def _sandbox_provider_and_config_together(self) -> Self:
        if (
            self.sandbox_config is not None
            and self.sandbox_config.only_declared_groups
            and (
                self.sandbox_config.network != "inherit"
                or self.verifier_sandbox is not None
                or self.checkpoint_workspace
            )
        ):
            raise ValueError(
                "Mixed task placement requires inherited networking and no environment checkpoint or dedicated grader"
            )
        if self.checkpoint_workspace and self.sandbox_config is None:
            raise ValueError("checkpoint_workspace requires an agent sandbox_config")
        if (self.sandbox_provider is None) != (self.sandbox_config is None):
            raise ValueError("set sandbox_provider and sandbox_config together, or neither")
        for block, config in (("sandbox_config", self.sandbox_config), ("verifier_sandbox", self.verifier_sandbox)):
            if config is None or self.default_episode_timeout_seconds is None:
                continue
            lifetime = self.default_episode_timeout_seconds + self.cleanup_timeout_seconds
            if config.ttl_s <= lifetime:
                raise ValueError(
                    f"{block}.ttl_s ({config.ttl_s}) must exceed default_episode_timeout_seconds "
                    f"plus cleanup_timeout_seconds ({lifetime}), with additional time for checkpoint pauses"
                )
        return self


@dataclass
class _CleanupEntry:
    name: str
    callback: CleanupCallback
    active: bool = True
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def close(self) -> None:
        async with self.lock:
            if not self.active:
                return
            await self.callback()
            self.active = False


@dataclass
class CleanupHandle:
    """Close one registered participant at a protocol boundary."""

    entry: _CleanupEntry
    timeout_seconds: float

    async def close(self) -> None:
        """Run this idempotent callback once.

        The episode timeout bounds calls made during the protocol. The context's
        cleanup timeout bounds callbacks left for final unwinding.
        """
        async with asyncio.timeout(self.timeout_seconds):
            await self.entry.close()


@dataclass
class CleanupContext:
    """Hold bounded process-local cleanup callbacks for one episode.

    Callbacks:
    - are process-local Python objects, although they may issue remote close requests;
    - run sequentially in LIFO order, each with its own cleanup timeout;
    - must be idempotent because a timed-out remote request may have succeeded;
    - are lost on process or host failure, so remote owners need expiry or reaping.

    Callback failures or timeouts do not prevent later owners from tearing down
    their resources. Total cleanup is bounded by the number of registered callbacks
    times the per-callback timeout. Cleanup has no
    durable retry after this context is discarded.
    """

    episode_id: EpisodeId
    cleanup_timeout_seconds: float
    _cleanups: list[_CleanupEntry] = field(default_factory=list)
    failure_report: FailureReport = field(default_factory=FailureReport)

    def register_cleanup(self, name: str, callback: CleanupCallback) -> CleanupHandle:
        entry = _CleanupEntry(name=name, callback=callback)
        self._cleanups.append(entry)
        return CleanupHandle(entry, self.cleanup_timeout_seconds)

    async def aclose(self) -> None:
        for entry in reversed(self._cleanups):
            try:
                async with asyncio.timeout(self.cleanup_timeout_seconds):
                    await entry.close()
            except TimeoutError as error:
                self._observe_failure(entry, error)
                # The owner's expiry or reaping takes over; the earlier-registered callbacks still run.
                LOGGER.error(f"Episode cleanup timed out: {entry.name} episode_id={self.episode_id}")
            except Exception as error:
                self._observe_failure(entry, error)
                LOGGER.exception(f"Episode cleanup failed: {entry.name}")

    def _observe_failure(self, entry: _CleanupEntry, error: Exception) -> None:
        observed = NgFailureEvent(
            boundary=FailureBoundary.ENVIRONMENT,
            failure_kind=SESSION_RELEASE_FAILED,
            failure_reason=f"Episode cleanup failed: {entry.name}"[:2000],
            stage="cleanup",
            operation="episode.cleanup",
        )
        observed.__cause__ = error
        # Cleanup is an observation, never a replacement for the episode's result or primary failure.
        self.failure_report = self.failure_report.merged(failure_report_for(observed))


def handled_episode_failure(
    *,
    terminal: bool,
    evidence: dict[str, object] | None = None,
    failure_kind: str | None = None,
    **event_fields: Any,
) -> NgFailureEvent:
    """The environment's handled episode failure: one ``NgFailureEvent`` with the local policy kept apart.

    ``terminal`` and ``evidence`` are runtime outcome data for the response adapter, never event fields; the
    adapter builds the protocol's ``EpisodeFailure`` after cleanup. ``failure_kind`` is the outcome's kind and
    may stay unset; the event then records the registered ``episode_failed``.
    """
    boundary = event_fields.pop("boundary", FailureBoundary.ENVIRONMENT)
    if FailureBoundary(boundary) is not FailureBoundary.ENVIRONMENT:
        raise ValueError("a handled episode failure is an environment failure")
    failure = NgFailureEvent(
        boundary=FailureBoundary.ENVIRONMENT, failure_kind=failure_kind or EPISODE_FAILED, **event_fields
    )
    failure.episode_terminal = terminal
    failure.episode_evidence = evidence if evidence is not None else {}
    failure.episode_failure_kind = failure_kind
    return failure


def is_handled_episode_failure(error: BaseException) -> bool:
    """Whether ``error`` is an environment failure built by ``handled_episode_failure``."""
    return (
        isinstance(error, NgFailureEvent)
        and error.boundary == FailureBoundary.ENVIRONMENT
        and hasattr(error, "episode_terminal")
    )


# Request Timeout, Too Early and Too Many Requests clear on a later attempt.
# Any other 4xx faults the request itself, so a retry is refused the same way.
_RETRYABLE_CLIENT_ERROR_STATUSES = frozenset({408, 425, 429})


def is_retryable_dependency_status(status: int) -> bool:
    """Return whether an HTTP error status from another server is worth another episode attempt.

    408, 425, 429 and every 5xx are retried; every other 4xx is terminal.
    """
    return status in _RETRYABLE_CLIENT_ERROR_STATUSES or status >= 500


def is_retryable_dependency_error(error: BaseException) -> bool:
    """Return whether a failed call to another server is worth another episode attempt.

    An HTTP error is classified by its status (see ``is_retryable_dependency_status``). A refused or dropped
    connection and a timeout are transient. Any other error, such as a reply that fails validation, would fail the
    same way again.
    """
    if isinstance(error, NgFailureEvent) and error.http_error is not None:
        error = error.http_error
    if isinstance(error, ClientResponseError):
        return is_retryable_dependency_status(error.status)
    # A dropped connection mid-body raises ClientPayloadError, which is transient like a refused connection.
    return isinstance(error, (ClientConnectionError, ClientPayloadError, TimeoutError))


def dependency_failure(
    error: BaseException,
    *,
    stage: FailureStage,
    terminal: bool | None = None,
    failure_kind: str | None = None,
    name_error_type: bool = False,
    **fields: Any,
) -> NgFailureEvent:
    """Turn a failed call to another server into the episode's failure.

    ``failure_reason`` keeps the dependency's own explanation from its response body
    (see ``format_exception_with_response_body``), prefixed with the error's class name when ``name_error_type`` is set,
    and bounded to the failure's 2000 characters. ``terminal`` defaults to
    ``not is_retryable_dependency_error(error)``; pass it only where the stage decides on its own.
    ``fields`` retain partial evidence for the response adapter, such as a partial response.
    """
    description_error = (
        error.http_error if isinstance(error, NgFailureEvent) and error.http_error is not None else error
    )
    failure_reason = format_exception_with_response_body(description_error)
    if name_error_type:
        failure_reason = f"{type(description_error).__name__}: {failure_reason}"
    handled = handled_episode_failure(
        boundary=FailureBoundary.ENVIRONMENT,
        stage=stage,
        operation="episode",
        failure_reason=failure_reason[:2000],
        terminal=not is_retryable_dependency_error(error) if terminal is None else terminal,
        failure_kind=failure_kind,
        evidence=fields,
    )
    # The dependency's error is this failure's explicit cause, whether or not the caller writes ``from``.
    handled.__cause__ = error
    return handled


class BaseEnvironmentServer(SimpleServer, Generic[EpisodeRequestT, EpisodeResponseT]):
    """Expose a typed episode protocol with shared limits and cleanup.

    A subclass implements ``run`` and registers the release of each resource it holds, such as a sandbox, in the
    episode's ``CleanupContext``. When the server shuts down, it finishes the cleanups of every episode still
    running (see ``finish_running_cleanups``).

    The server owns each attempt's sandbox groups. With an ``AttemptSandboxEnvironmentServerConfig``, a subclass's
    ``run`` takes them through three calls: it registers ``stop_attempt_sandbox`` in the episode's cleanup, calls
    ``seed_attempt_sandbox`` with the Resources seed reply's declaration and the agent's capabilities and lends the
    access it returns, if any, to the agent, then, after the agent closes, lends ``verifier_sandbox_access`` to
    ``/verify`` and calls ``release_attempt_sandbox`` once ``/verify`` replies. Such a subclass sets
    ``lends_sandboxes`` and lists ``ATTEMPT_SANDBOX_BLOCKS`` in ``owned_sandbox_blocks``. The Resources Server and the
    agent only borrow the groups.
    """

    config: BaseEnvironmentServerConfig
    request_model: ClassVar[type[EpisodeRequestT]]
    response_model: ClassVar[type[EpisodeResponseT]]
    _admission: asyncio.Semaphore | None = None
    _checkpoint: EnvironmentParticipant | None = None
    # Each episode's cleanups until all of them have finished, for the shutdown sweep. Keyed by id(): two attempts
    # of one episode can run at once without checkpointing.
    _running_cleanups: dict[int, CleanupContext] | None = None
    # How this server's episodes take part in partial-rollout checkpoints.
    # A protocol whose ``run`` records checkpoint boundaries declares "exported".
    # Its episodes continue after a restore.
    # The default fails closed: episodes of a protocol that records no boundaries cannot be continued.
    # They are restarts, which never hold up a checkpoint and start over from their input after a crash.
    checkpoint_mode: ClassVar[CheckpointMode] = "restart_only"
    # Whether this protocol puts a training framework's sampling values (the request's ``model_sampling``) in the
    # model URLs of the agents the framework trains, and ``null`` in every other participant's
    # (``model_sampling_segment``). The default fails closed: such an episode is refused, because the agents it trains
    # would sample with other values.
    applies_model_sampling: ClassVar[bool] = False
    # Whether this protocol grants the agent the HTTP tools a sandbox group's sidecar serves on its tools_port, and
    # brings their state to /verify. The default fails closed: a group whose sidecar serves tools is refused, since
    # its agent would never reach them and its verifier would grade an untouched state.
    grants_tool_sidecars: ClassVar[bool] = False

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._admission = (
            MeteredSemaphore(
                self.config.max_concurrent_episodes,
                component="environment_server",
                limit_name="episodes",
                server_name=self.config.name,
                admission_timeout_s=self.config.queue_timeout_seconds,
            )
            if self.config.max_concurrent_episodes is not None
            else None
        )
        self._running_cleanups = {}

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        self.setup_environment_checkpoint(app)
        self.setup_shutdown_sweep(app)

        async def run_endpoint(body: Any) -> Any:
            return await self.run_request(body)

        run_endpoint.__annotations__["body"] = self.request_model
        run_endpoint.__annotations__["return"] = self.response_model
        app.post("/run", response_model=self.response_model)(run_endpoint)

        async def aggregate_metrics_endpoint(body: Any) -> Any:
            return await self.aggregate_metrics(body)

        aggregate_metrics_endpoint.__annotations__["body"] = AggregateMetricsRequest
        aggregate_metrics_endpoint.__annotations__["return"] = AggregateMetrics
        app.post("/aggregate_metrics", response_model=AggregateMetrics)(aggregate_metrics_endpoint)
        return app

    async def episode_timeout_seconds(self, request: EpisodeRequestT) -> float | None:
        """The wall-clock bound of this episode: ``default_episode_timeout_seconds`` (``None`` is no bound).

        A protocol whose tasks carry their own budgets may derive a longer one per episode (the Harbor server
        does for a multi-step task whose steps add up to more than the default); it must never raise here, as
        nothing of the episode has started yet.
        """
        return self.config.default_episode_timeout_seconds

    @staticmethod
    def model_sampling_segment(request: BaseEpisodeRequest[Any], *, trained: bool) -> str | None:
        """The ``/ng-sampling/`` value for one participant's model calls in this episode, or ``None`` for none.

        A participant the training framework trains samples with the values the episode carries. Every other
        participant gets ``null``: it keeps its own sampling, or its Model Server's ``sampling_overrides``. An episode
        without values, as in Gym-only evaluation, gives every participant none, so its URLs stay as they are.
        """
        if request.model_sampling is None:
            return None
        return encode_model_sampling(request.model_sampling) if trained else MODEL_SAMPLING_NULL

    async def run_request(self, request: EpisodeRequestT) -> EpisodeResponseT:
        if request.model_sampling is not None and not self.applies_model_sampling:
            return self.failure_response(
                request,
                EpisodeFailure(
                    failure_reason=(
                        f"{type(self).__name__} does not apply a training framework's sampling values, but this "
                        "episode carries them (model_sampling), so the agents the framework trains would sample with "
                        "other values. Run this environment without them, or make it apply them "
                        "(BaseEnvironmentServer.applies_model_sampling)."
                    ),
                    terminal=True,
                    stage="admission",
                ),
            )
        acquired = False
        if self._admission is not None:
            try:
                # The semaphore applies queue_timeout_seconds and counts the timeout.
                await self._admission.acquire()
            except TimeoutError as error:
                return self.failure_response(
                    request,
                    EpisodeFailure(
                        failure_reason="Episode admission timed out",
                        terminal=False,
                        stage="admission",
                    ),
                    report=reply_failure_report(error),
                )
            acquired = True

        cleanup = CleanupContext(
            episode_id=request.episode_id,
            cleanup_timeout_seconds=float(self.config.cleanup_timeout_seconds),
        )
        self._running_cleanups[id(cleanup)] = cleanup
        response: EpisodeResponseT
        handled: NgFailureEvent | None = None
        cancelled: asyncio.CancelledError | None = None
        # Set once this request owns its episode's checkpoint state.
        # A begin refused as a duplicate or a retired attempt owns nothing,
        # so it must not end the live episode with the same key.
        begun = False
        # Opened inside the guard below: a protocol's bound may await a lookup (the Harbor server resolves the
        # task's snapshot), and a request cancelled or failing during it must still release its admission slot.
        deadline: asyncio.Timeout | None = None
        # Every downstream call of this episode, including final cleanup, carries its attempt-qualified
        # rollout id, so Resources and Model Server calls stay correlated with the rollout.
        with rollout_context(request.episode_id.capture_key):
            try:
                try:
                    deadline = asyncio.timeout(await self.episode_timeout_seconds(request))
                    async with deadline:
                        if self._checkpoint is not None:
                            await self._checkpoint.admit(
                                request.episode_id,
                                request.task.model_dump(mode="json"),
                                deadline,
                                restart=self.checkpoint_mode_in_effect() == "restart_only",
                                workspace_key=self.restored_workspace_key,
                            )
                            begun = True
                        response = await self.run(request, cleanup)
                        failure = self._recorded_episode_failure(request)
                        if failure is not None:
                            raise failure
                except TimeoutError as error:
                    if deadline is not None and deadline.expired():
                        response = self.failure_response(
                            request,
                            EpisodeFailure(
                                failure_reason="Episode timed out",
                                terminal=False,
                            ),
                            report=reply_failure_report(error),
                        )
                    else:
                        response = self._unhandled_failure_response(request, error)
                except ControlError:
                    # A checkpoint refused this episode before it started; the caller retries it later.
                    raise
                except NgFailureEvent as error:
                    if not is_handled_episode_failure(error):
                        response = self._unhandled_failure_response(request, error)
                    else:
                        handled = error
                except asyncio.CancelledError as error:
                    cancelled = error
                except Exception as error:
                    response = self._unhandled_failure_response(request, error)
            finally:
                if begun:
                    # The shield below holds against anyio cancellation, not a retire's native task.cancel().
                    self._checkpoint.finishing(request.episode_id)
                try:
                    with CancelScope(shield=True):
                        try:
                            await cleanup.aclose()
                            # A cleanup that failed, such as a sandbox stop that got a provider error, or that a
                            # cancellation interrupted, stays tracked, so the shutdown sweep tries it again.
                            if not any(entry.active for entry in cleanup._cleanups):
                                self._running_cleanups.pop(id(cleanup), None)
                        finally:
                            # Even a native cancel landing in cleanup must not leave the episode tracked.
                            if begun:
                                await self._checkpoint.end(request.episode_id)
                finally:
                    if acquired and self._admission is not None:
                        self._admission.release()

        if cancelled is not None:
            raise cancelled
        if handled is not None:
            response = self.failure_response(request, handled)
        response = self.response_model.model_validate(response)
        if cleanup.failure_report.events:
            response = response.model_copy(
                update={"failure_report": (response.failure_report or FailureReport()).merged(cleanup.failure_report)}
            )
        self.validate_response_identity(request, response)
        return response

    def setup_environment_checkpoint(self, app: FastAPI) -> None:
        """Take part in partial-rollout checkpoints when they are enabled.

        Every episode is tracked.
        A protocol that records boundaries (``checkpoint_mode = "exported"``) continues after a restore;
        the episodes of a protocol that records none are restarts,
        which never hold up a checkpoint and start over from their input after a crash.
        Call this from any ``setup_webserver`` that builds its own app.
        """
        # The declaration is a class attribute nothing else checks: a typo would act as a mode of its own.
        if self.checkpoint_mode not in _ENVIRONMENT_CHECKPOINT_MODES:
            raise ValueError(
                f"{type(self).__name__} declares checkpoint_mode={self.checkpoint_mode!r}; "
                f"expected one of {_ENVIRONMENT_CHECKPOINT_MODES}"
            )
        settings = checkpoint_settings(getattr(self.server_client, "global_config_dict", None))
        if settings is None:
            return
        mode = self.checkpoint_mode_in_effect()
        if mode not in _ENVIRONMENT_CHECKPOINT_MODES:
            raise ValueError(f"{type(self).__name__}.checkpoint_mode_in_effect() returned {mode!r}")
        self._checkpoint = EnvironmentParticipant(
            mode=mode,
            sandbox_owner=(lambda: self.sandboxes) if self.checkpoints_attempt_workspace else None,
            legacy_workspace_owner=self._sandbox_checkpoint_name(self._primary_sandbox_provider_field)
            if self.checkpoints_attempt_workspace
            else None,
        )
        install_server_participant(
            app,
            self._checkpoint,
            num_workers=self.config.num_workers or 1,
            auth_token=settings.control_auth_token,
            lease_grace_seconds=settings.lease_grace_seconds,
            instance_name=self.config.name,
        )

    def setup_shutdown_sweep(self, app: FastAPI) -> None:
        """Finish the cleanups of every episode still running when ``app`` shuts down.

        Call this from any ``setup_webserver`` that builds its own app.
        """
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[Any]:
            try:
                async with parent_lifespan(app) as state:
                    yield state
            finally:
                await self.finish_running_cleanups()

        app.router.lifespan_context = lifespan

    async def finish_running_cleanups(self) -> None:
        """Finish the cleanups of every episode still running; the server runs this when it shuts down.

        Shutdown cancels the running ``/run`` requests and does not wait for them, so a second cancellation can
        interrupt an episode's cleanup partway. Cleanups are idempotent, so this runs each one that has not
        finished, under its episode's rollout. They all start at once, so a sandbox stop does not wait behind a
        call to a Gym server that is shutting down too; a cleanup that needs another one to finish first awaits that
        one's ``CleanupHandle``. The sweep waits ``cleanup_timeout_seconds`` in all, and logs each episode whose
        cleanup it could not confirm.
        """

        async def finish(cleanup: CleanupContext, entry: _CleanupEntry) -> None:
            with rollout_context(cleanup.episode_id.capture_key):
                await entry.close()

        tasks = {
            asyncio.ensure_future(finish(cleanup, entry)): cleanup.episode_id
            for cleanup in list(self._running_cleanups.values())
            for entry in cleanup._cleanups
            if entry.active
        }
        if not tasks:
            return
        await asyncio.wait(tasks, timeout=self.config.cleanup_timeout_seconds)
        unconfirmed: set[EpisodeId] = set()
        for task, episode_id in tasks.items():
            if not task.done():
                task.cancel()
                unconfirmed.add(episode_id)
            elif task.cancelled() or task.exception() is not None:
                unconfirmed.add(episode_id)
            # Consume a failure that lands after the sweep stops waiting.
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        for episode_id in sorted(unconfirmed, key=lambda episode_id: episode_id.capture_key):
            LOGGER.error(f"Episode cleanup unconfirmed at shutdown: episode_id={episode_id.capture_key}")

    def checkpoint_mode_in_effect(self) -> CheckpointMode:
        """How this instance's episodes take part in checkpoints; the class's ``checkpoint_mode`` unless an override
        knows better, such as a protocol whose configuration runs steps between which it records no boundary."""
        return self.checkpoint_mode

    @abstractmethod
    async def run(self, request: EpisodeRequestT, cleanup: CleanupContext) -> EpisodeResponseT:
        """Run one concrete environment protocol."""

    def _recorded_episode_failure(self, request: EpisodeRequestT) -> NgFailureEvent | None:
        """A handled failure that this episode met outside ``run``; the episode fails with it when ``run`` returns."""
        return None

    def restored_workspace_key(self, boundary: object) -> str:
        """Identify the sandbox the saved protocol boundary assigns to this attempt."""
        raise ControlError(f"{type(self).__name__} cannot recover a workspace from an episode boundary")

    def checkpoint_continuation(self, request: EpisodeRequestT) -> dict[str, JsonValue] | None:
        """Return the protocol state this attempt continues from a checkpoint, once, or ``None``."""
        return self._checkpoint.continuation(request.episode_id) if self._checkpoint is not None else None

    async def checkpoint_boundary(
        self,
        request: EpisodeRequestT,
        state: dict[str, JsonValue] | Callable[[], dict[str, JsonValue]],
    ) -> None:
        """Record that a protocol step completed; ``state`` names the next step and what it needs.

        While a checkpoint is open the episode parks here until resume.
        A replacement attempt
        that continues a checkpoint receives the latest recorded ``state`` from ``checkpoint_continuation``.
        Pass a function when building ``state`` costs something: it is called only with checkpointing on.
        """
        if self._checkpoint is not None:
            await self._checkpoint.boundary(request.episode_id, state() if callable(state) else state)

    async def checkpoint_restart(self, request: EpisodeRequestT) -> None:
        """Mark this episode as a restart: a server it uses cannot capture its part, such as a restart-only agent.

        Call it when a seed reply says so (``nemo_gym.server_runtime._checkpoint.steps.seed_restarts``).
        The episode then never holds up a checkpoint and is never exported; after a crash,
        the controller starts it over from its input.
        """
        if self._checkpoint is not None:
            await self._checkpoint.mark_restart(request.episode_id)

    def checkpoint_step(self, request: EpisodeRequestT, step_type: StepType) -> AbstractAsyncContextManager[None]:
        """Run one protocol step as a ``wait`` or ``replay`` step (see ``nemo_gym.server_runtime._checkpoint.steps``).

        Use ``replay`` only for a step that is safe to run again after a crash
        and does not change checkpointed state; everything else waits.
        """
        if self._checkpoint is None:
            return nullcontext()
        return self._checkpoint.step(request.episode_id, step_type)

    def _unhandled_failure_response(self, request: EpisodeRequestT, error: Exception) -> EpisodeResponseT:
        LOGGER.exception(f"Unhandled environment server error: episode_id={request.episode_id}")
        failure_reason = f"Unhandled environment server error: {type(error).__name__}: {error}"
        reported = handled_episode_failure(
            boundary=FailureBoundary.ENVIRONMENT,
            failure_reason=failure_reason[:2000],
            operation="episode",
            terminal=True,
        )
        reported.__cause__ = error
        return self.failure_response(request, reported)

    def failure_response(
        self,
        request: EpisodeRequestT,
        failure: EpisodeFailure | NgFailureEvent,
        *,
        report: FailureReport | None = None,
    ) -> EpisodeResponseT:
        """Adapt runtime event, local policy and evidence to the protocol's wire failure model.

        The failure's ``FailureReport`` goes in the reply's ``failure_report``, beside the failure.
        """
        if is_handled_episode_failure(failure):
            report = report_for_current_request(failure)
            fields = failure.episode_evidence | {
                "failure_reason": failure.failure_reason,
                "failure_kind": failure.episode_failure_kind,
                "stage": failure.stage,
                "terminal": failure.episode_terminal,
            }
        else:
            # A protocol may still return a wire failure directly instead of raising a runtime failure.
            fields = failure.model_dump(mode="json")
        reply = {"episode_id": request.episode_id, "task_id": request.task.task_id, "failure": fields}
        if report is not None and (report.events or report.omitted):
            reply["failure_report"] = report.model_dump(mode="json")
        return self.response_model.model_validate(reply)

    @staticmethod
    def validate_response_identity(request: EpisodeRequestT, response: EpisodeResponseT) -> None:
        if response.episode_id != request.episode_id:
            raise ValueError("response episode_id does not match request")
        if response.task_id != request.task.task_id:
            raise ValueError("response task_id does not match request")

    def _attempt_sandbox_settings(self) -> AttemptSandboxEnvironmentServerConfig | None:
        """The config, if it is one whose server starts attempt sandboxes; ``None`` for any other server."""
        return self.config if isinstance(self.config, AttemptSandboxEnvironmentServerConfig) else None

    @property
    def checkpoints_attempt_workspace(self) -> bool:
        """Whether the deployment checkpoints its Environment Server's attempt workspace."""
        settings = self._attempt_sandbox_settings()
        if settings is None or not settings.checkpoint_workspace:
            return False
        if settings.checkpoint_workspace == "when_supported":
            return isinstance(self.sandboxes.provider, SupportsSandboxSnapshot)
        return True

    @property
    def starts_attempt_sandboxes(self) -> bool:
        """Whether this server owns an agent or verifier sandbox group for the attempt."""
        settings = self._attempt_sandbox_settings()
        return settings is not None and (settings.sandbox_config is not None or settings.verifier_sandbox is not None)

    @property
    def _primary_sandbox_provider_field(self) -> str:
        settings = self._attempt_sandbox_settings()
        if settings is not None and settings.sandbox_config is None and settings.verifier_sandbox is not None:
            return "verifier_sandbox.provider"
        return super()._primary_sandbox_provider_field

    @property
    def _verifier_sandboxes(self) -> OwnedSandboxes:
        settings = self._attempt_sandbox_settings()
        if settings is not None and settings.verifier_sandbox is not None:
            return self._sandboxes_on("verifier_sandbox.provider")
        return self.sandboxes

    def check_verifier_only_agent(self, request: EpisodeRequestT) -> None:
        """Refuse verifier-only placement unless this protocol verifies the agent is model-only."""
        raise self._attempt_sandbox_refusal(
            f"{type(self).__name__} cannot verify a model-only agent for verifier_sandbox"
        )

    def check_sandbox_provider(self) -> None:
        """Refuse at startup what the server's sandbox providers cannot do (``SimpleServer.check_sandbox_provider``).

        A server that starts attempt sandboxes must also declare that it owns and lends them, and its provider is
        built now, so a bad provider block fails startup instead of every attempt. ``sandbox_config.network`` is the
        rule of the group the agent borrows. A separate verifier's group needs ``no_network``, which is checked at
        seed, where the Resources Server declares it.

        Raises:
            ValueError: Naming the first need the configuration or the provider cannot meet.
        """
        starts = self.starts_attempt_sandboxes
        provider_field = self._primary_sandbox_provider_field
        block = "sandbox_config" if provider_field == "sandbox_provider" else "verifier_sandbox"
        if starts and (self.owned_sandbox_blocks.get(block) != provider_field or not self.lends_sandboxes):
            raise ValueError(
                f"{type(self).__name__} starts attempt sandboxes from {block}, so it sets "
                "lends_sandboxes = True and lists ATTEMPT_SANDBOX_BLOCKS in owned_sandbox_blocks"
            )
        super().check_sandbox_provider()
        if starts:
            self.sandboxes  # noqa: B018 - building the provider raises for a bad provider block

        if self.checkpoints_attempt_workspace and not isinstance(self.sandboxes.provider, SupportsSandboxSnapshot):
            raise ValueError("checkpoint_workspace requires a provider that can snapshot and restore a workspace")

    def plan_attempt_sandbox(
        self,
        *,
        key: str,
        lent: SandboxAccess | None = None,
        group: SandboxGroupSpec | None = None,
        verifier_group: SandboxGroupSpec | None = None,
        verifier_mode: VerifierMode = "none",
        resources_server: str = "the Resources Server",
    ) -> AttemptSandbox | None:
        """Decide at seed, from the Resources seed reply, which sandbox groups this server starts for the attempt.

        ``key`` names the agent's group in ``self.sandboxes`` and must be unique to the attempt. ``lent`` is a sandbox
        the Resources seed lent itself: without ``sandbox_provider`` it is lent on and this server starts none; with
        it, the attempt fails because the Environment Server owns the sandbox. An agent sandbox starts at seed.
        A verifier-only pairing requires a separate group, started just before grading. ``group`` describes its contents and ``verifier_mode`` selects where verification
        runs. Without a configured provider this server starts no group and refuses declarations that require one.

        Raises:
            NgFailureEvent: A terminal seed failure for a declaration without a configured provider, a separate
                verifier on a provider that cannot apply ``no_network``, a group without an image or a working
                directory, sidecars on a provider that cannot start them, a sidecar that serves tools on a server that
                does not grant them (``grants_tool_sidecars``), or a Resources Server that lends a sandbox although
                this server owns the attempt's.
        """
        settings = self._attempt_sandbox_settings()
        if settings is None:
            raise TypeError(f"{type(self).__name__} has no AttemptSandboxEnvironmentServerConfig")
        config = settings.sandbox_config or settings.verifier_sandbox
        if verifier_group is not None and (
            verifier_mode != "separate"
            or not verifier_group.image
            or not verifier_group.workdir
            or verifier_group.sidecars
            or verifier_group.prepare
        ):
            raise self._attempt_sandbox_refusal(
                "verifier_group requires verifier_mode 'separate', an image and workdir, and no sidecars or prepare"
            )
        if settings.verifier_sandbox is not None and (
            verifier_mode != "separate"
            or lent is not None
            or (settings.sandbox_config is None and group and (group.sidecars or group.prepare))
        ):
            raise self._attempt_sandbox_refusal(
                "verifier_sandbox requires verifier_mode 'separate' and a seed with no agent sandbox, "
                "task preparation or sidecars"
            )
        if (
            config is not None
            and config.only_declared_groups
            and group is None
            and verifier_mode == "none"
            and settings.verifier_sandbox is None
        ):
            return None
        if lent is not None and config is not None:
            # One attempt has one sandbox owner, and with sandbox_provider set it is this server.
            raise self._attempt_sandbox_refusal(
                f"Resources Server {resources_server} lent a sandbox, but Environment Server {self.config.name!r} "
                "starts the attempt's sandbox itself (sandbox_provider is set); a Resources Server only borrows "
                "the sandbox the Environment Server lends"
            )
        if config is None:
            needs = [
                *(["a sandbox group"] if group is not None else []),
                *([f"verifier_mode {verifier_mode!r}"] if verifier_mode != "none" else []),
            ]
            if needs:
                raise self._attempt_sandbox_refusal(
                    f"{resources_server} declares {' and '.join(needs)} at seed, but {self.config.name} sets no "
                    "sandbox_provider and sandbox_config to start a group; nothing falls back to a host"
                )
            return None
        declared = (verifier_group if settings.sandbox_config is None else None) or group or SandboxGroupSpec()
        image, workdir = declared.image or config.image, declared.workdir or config.workdir
        if (image is None or (workdir is None and not declared.use_image_workdir)) and not isinstance(
            self.sandboxes.provider, LocalProvider
        ):
            missing = " or ".join(name for name, value in (("image", image), ("workdir", workdir)) if value is None)
            raise self._attempt_sandbox_refusal(
                f"the attempt's sandbox group has no {missing}: set it in sandbox_config or declare it in the seed's "
                "sandbox_group"
            )
        if settings.verifier_sandbox is not None and settings.sandbox_config is not None and verifier_group is None:
            grader = settings.verifier_sandbox
            if not grader.image or not grader.workdir:
                raise self._attempt_sandbox_refusal("A separate verifier needs its own image and workdir")
            verifier_group = SandboxGroupSpec(image=grader.image, workdir=grader.workdir)
        if declared.verifier_only and verifier_mode != "shared":
            raise self._attempt_sandbox_refusal("A private task workspace requires shared verifier placement")
        if verifier_mode == "separate":
            try:
                check_network_rule(self._verifier_sandboxes.provider, "no_network")
            except ValueError as error:
                raise self._attempt_sandbox_refusal(
                    f"{resources_server} declares verifier_mode 'separate', whose group starts with no_network, but "
                    f"{error}"
                ) from error
        if self.checkpoints_attempt_workspace and declared.sidecars:
            raise self._attempt_sandbox_refusal("checkpoint_workspace cannot restore mutable sidecar state")
        if declared.sidecars and not isinstance(self.sandboxes.provider, SupportsSandboxSidecars):
            raise self._attempt_sandbox_refusal(
                "the seed's sandbox_group declares sidecars, which provider "
                f"{type(self.sandboxes.provider).__name__} of {settings.sandbox_provider!r} cannot start"
            )
        for sidecar in declared.sidecars:
            try:
                check_network_rule(self.sandboxes.provider, sidecar.network)
            except ValueError as error:
                raise self._attempt_sandbox_refusal(
                    f"sidecar {sidecar.name!r} reaches only its own hosts, but {error}"
                ) from error
        serving = [sidecar.name for sidecar in declared.sidecars if sidecar.tools_port is not None]
        if serving and not self.grants_tool_sidecars:
            raise self._attempt_sandbox_refusal(
                f"sidecars {serving} serve tools on a tools_port, but {type(self).__name__} does not grant a "
                "sidecar's tools to the agent (grants_tool_sidecars), so the verifier would grade an untouched "
                "state"
            )
        return AttemptSandbox(
            key=key,
            verifier_mode=verifier_mode,
            group=group,
            verifier_group=verifier_group,
            image=image,
            workdir=workdir,
        )

    async def seed_attempt_sandbox(
        self,
        request: EpisodeRequestT,
        *,
        key: str,
        lent: SandboxAccess | None = None,
        group: SandboxGroupSpec | None = None,
        verifier_group: SandboxGroupSpec | None = None,
        verifier_mode: VerifierMode = "none",
        resources_server: str = "the Resources Server",
        provider_options: Mapping[str, Any] | None = None,
        prepare: Callable[[SandboxAccess], Awaitable[SandboxAccess | None]] | None = None,
    ) -> tuple[AttemptSandbox | None, SandboxAccess | None]:
        """Plan the attempt's sandbox groups at seed (``plan_attempt_sandbox``) and start the agent's.

        Returns the plan, which the episode keeps for ``verifier_sandbox_access``, and the access this server lends.
        A deployment with checkpoint_workspace snapshots the workspace at the episode boundary and reconnects
        the restored agent to its fork. Other attempts with a group replay from their original input.
        Register stop_attempt_sandbox with the key before seeding so an interrupted start is cleaned up.
        """
        attempt = self.plan_attempt_sandbox(
            key=key,
            lent=lent,
            group=group,
            verifier_group=verifier_group,
            verifier_mode=verifier_mode,
            resources_server=resources_server,
        )
        if attempt is None:
            return None, None
        settings = self._attempt_sandbox_settings()
        verifier_only = settings is not None and settings.sandbox_config is None
        if settings is not None and settings.verifier_sandbox is not None:
            self.check_verifier_only_agent(request)
        if self.checkpoints_attempt_workspace:
            if self._checkpoint is not None:
                self._checkpoint.track_sandbox(request.episode_id, key)
        else:
            await self.checkpoint_restart(request)
        if verifier_only:
            return attempt, None
        access = await self.start_attempt_sandbox(
            request, attempt, stage="seed", prepare=prepare, provider_options=provider_options
        )
        return attempt, None if group is not None and group.verifier_only else access

    async def verifier_sandbox_access(
        self,
        request: EpisodeRequestT,
        attempt: AttemptSandbox | None,
        **evidence: Any,
    ) -> SandboxAccess | None:
        """The access ``/verify`` is lent once the agent has closed, or ``None`` for a verifier lent none.

        ``shared`` lends the group the agent borrowed. ``separate`` releases the agent's group, then starts
        a fresh group for the verifier alone, with ``no_network``, and lends that: the verifier gets the response, not
        the agent's files. ``none`` lends nothing and releases the agent's group before ``/verify`` runs. Release the
        groups once ``/verify`` has replied (``release_attempt_sandbox``). A group that cannot start or be described
        fails the attempt as a retryable infrastructure failure at verification, with ``evidence`` kept.
        """
        if attempt is None:
            return None
        if attempt.verifier_mode == "shared":
            return await self.attempt_sandbox_access(attempt, stage="verification", **evidence)
        if attempt.verifier_mode == "none":
            await self.release_attempt_sandbox(attempt.key)
            return None
        try:
            await self.sandboxes.stop(attempt.key)
        except Exception as error:
            raise dependency_failure(
                error, stage="verification", terminal=False, name_error_type=True, **evidence
            ) from error
        return await self.start_attempt_sandbox(request, attempt, stage="verification", for_verifier=True, **evidence)

    async def start_attempt_sandbox(
        self,
        request: EpisodeRequestT,
        attempt: AttemptSandbox,
        *,
        stage: FailureStage,
        for_verifier: bool = False,
        provider_options: Mapping[str, Any] | None = None,
        prepare: Callable[[SandboxAccess], Awaitable[SandboxAccess | None]] | None = None,
        **evidence: Any,
    ) -> SandboxAccess:
        """Start one of the attempt's sandbox groups, wait until it is ready, let the Resources Server prepare it, and
        return the operate-scope access a borrower takes it with.

        The agent's group is ``attempt.key``; with ``for_verifier``, a separate verifier's group is
        ``attempt.verifier_key``. It uses ``no_network`` and the declared files and environment, without the sidecars.

        The group starts from ``sandbox_config`` with the declared image, working directory, environment variables,
        files and sidecars over it. Each sidecar starts with its own rule (``SandboxGroupSidecar.network``), never the
        main container's. Its working directory is
        created before anyone borrows it, since not every provider creates it. Register ``stop_attempt_sandbox`` in
        the episode's cleanup first, so a cancelled start still stops what it created. ``prepare`` runs when the seed
        declared ``prepare``: it asks the Resources Server to prepare the task through the access. There is no host
        fallback. Invalid configuration or a missing dependency fails the attempt permanently. Provisioning failures
        preserve the turn evidence and can be retried. A failed prepare is retried when the Resources
        Server's error is.
        """
        settings = self._attempt_sandbox_settings()
        assert settings is not None
        config = (settings.verifier_sandbox if for_verifier else None) or settings.sandbox_config
        assert config is not None  # The plan has a configuration for the group being started.
        if provider_options:
            config = config.model_copy(update={"provider_options": config.provider_options | dict(provider_options)})
        group = attempt.group or SandboxGroupSpec()
        image, workdir = attempt.image, attempt.workdir
        if for_verifier and attempt.verifier_group is not None:
            group = attempt.verifier_group
            assert group.image and group.workdir  # Checked at seed.
            image, workdir = group.image, group.workdir
            if settings.verifier_sandbox is None:
                # A separately declared grader receives only its own environment and files. Agent provider options
                # can include mounts or runtime settings specific to the harness.
                config = config.model_copy(
                    update={"env": {}, "files": {}, "user": None, "provider_options": {}, "entrypoint": None}
                )
        key = attempt.verifier_key if for_verifier else attempt.key
        if for_verifier:
            # A separate verifier's group runs only the verifier, which needs no egress and no tool sidecars.
            config = type(config).model_validate(
                config.model_dump()
                | {"network": "no_network", "model_server": None, "tool_servers": [], "allowed_hosts": []}
            )
        owner = self._verifier_sandboxes if for_verifier else self.sandboxes
        try:
            provider = owner.provider
            sidecars = tuple(
                sidecar.spec(provider_options=provider.network_options(sidecar.network, sidecar.egress_hosts, {}))
                for sidecar in ([] if for_verifier else group.sidecars)
            )
            spec = owner.spec(
                config,
                image=image,
                workdir=workdir,
                metadata={
                    "task_id": request.task.task_id.task_id[:_LABEL_LIMIT],
                    "rollout_id": request.episode_id.capture_key[:_LABEL_LIMIT],
                },
                files=config.files | group.files,
            )
            if group.minimum_memory_mib is not None and (spec.resources.memory_mib or 0) < group.minimum_memory_mib:
                spec = dataclasses.replace(
                    spec, resources=dataclasses.replace(spec.resources, memory_mib=group.minimum_memory_mib)
                )
            if group.request_full_resources:
                limits = {
                    key: value
                    for key in ("cpu", "memory_mib", "disk_gib")
                    if (value := getattr(spec.resources, key)) is not None
                }
                spec = dataclasses.replace(
                    spec, provider_options={**spec.provider_options, "resource_requests": limits}
                )
            cpu_env = cpu_cap_env(spec.resources.cpu) if config.derive_cpu_env else {}
            spec = dataclasses.replace(
                spec,
                env=cpu_env | spec.env | group.env,
                entrypoint=config.entrypoint,
                user=config.user,
                ports=() if for_verifier else tuple(config.ports),
                sidecars=sidecars,
            )
            sandbox = await owner.create(key, spec)
            # Every borrower runs its commands in the working directory, and a provider need not create the one it
            # starts a sandbox with; where it does, this is a no-op.
            if workdir is None and group.use_image_workdir and not isinstance(provider, LocalProvider):
                result = await sandbox.exec("pwd -P", timeout_s=30)
                workdir = (result.stdout or "").strip()
                if result.error_type or result.return_code != 0 or not workdir.startswith("/") or "\n" in workdir:
                    raise RuntimeError("Cannot determine the task image's absolute working directory")
                if not for_verifier:
                    attempt.workdir = workdir
            elif not isinstance(provider, LocalProvider):
                assert workdir is not None
                made = await sandbox.exec(f"mkdir -p {shlex.quote(workdir)}", cwd="/")
                if made.error_type is not None or made.return_code != 0:
                    output = (made.stderr or made.stdout or "").strip()[:500]
                    raise RuntimeError(
                        f"the working directory {workdir!r} could not be created "
                        f"(return code {made.return_code}, {made.error_type or 'no error type'}): {output}"
                    )
            access = await owner.access(key, workdir=workdir)
        except Exception as error:
            raise dependency_failure(
                error,
                stage=stage,
                terminal=isinstance(error, (ConfigError, ValueError, ImportError, SandboxProviderOptionTypeError)),
                failure_kind=error.failure_kind if isinstance(error, NgFailureEvent) else PROVIDER_SETUP_FAILED,
                name_error_type=True,
                **evidence,
            ) from error
        if prepare is not None and group.prepare and not for_verifier:
            try:
                prepared = await prepare(access)
                if prepared is not None:
                    if prepared.connection != access.connection:
                        raise ValueError("Task preparation changed the environment-owned workspace connection")
                    attempt.agent_workdir = prepared.workdir
                    attempt.agent_user = prepared.user
                    attempt.agent_env = prepared.env
                    access = attempt.agent_access(access)
            except Exception as error:
                raise dependency_failure(error, stage=stage, **evidence) from error
        return access

    async def attempt_sandbox_access(
        self, attempt: AttemptSandbox, *, stage: FailureStage, **evidence: Any
    ) -> SandboxAccess:
        """Operate-scope access to the attempt's started group for another borrower, such as ``/verify``.

        A group that cannot be described any more is an infrastructure failure: the attempt is retried, never graded
        without it.
        """
        try:
            return await self.sandboxes.access(attempt.key, workdir=attempt.workdir)
        except Exception as error:
            raise dependency_failure(error, stage=stage, terminal=False, name_error_type=True, **evidence) from error

    async def stop_attempt_sandbox(self, key: str) -> None:
        """Stop the attempt's groups, the agent's and a separate verifier's; a no-op for one never started, so cleanup
        may repeat it.

        It never builds the provider, so an episode whose Resources Server lent the sandbox builds none here.
        """
        owned = self._owned_sandboxes.get(self._primary_sandbox_provider_field)
        verifier = self._owned_sandboxes.get("verifier_sandbox.provider", owned)
        try:
            if verifier is not None:
                await verifier.stop(verifier_group_key(key))
        finally:
            if owned is not None:
                await owned.stop(key)

    async def release_attempt_sandbox(self, key: str) -> None:
        """Stop the group as soon as nothing borrows it any more, before the episode ends.

        A failed stop is logged and left to the episode's cleanup, which stops it again.
        """
        try:
            await self.stop_attempt_sandbox(key)
        except Exception as error:
            LOGGER.warning("The attempt sandbox %s was not stopped yet; the episode's cleanup retries: %r", key, error)

    def _attempt_sandbox_refusal(self, reason: str, *, stage: FailureStage = "seed") -> NgFailureEvent:
        """A terminal failure for an attempt sandbox the configuration cannot give: every attempt would fail alike."""
        return handled_episode_failure(
            boundary=FailureBoundary.ENVIRONMENT,
            stage=stage,
            operation="episode",
            failure_reason=reason[:2000],
            terminal=True,
        )

    @abstractmethod
    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Aggregate per-rollout scores into task-level metrics."""


# An episode's tool calls name it only by the episode token header; no cookie, seed or close names it.
EPISODE_TOOL_SESSIONS = SessionKind(
    cookie_key=None,
    id_field=None,
    seed_path=None,
    close_path=None,
    cookie_session=False,
)

ToolTransport = Literal["direct_http", "mcp"]
# The path ``nemo_gym.server_runtime.mcp_auto_exposure.mount_mcp_endpoint`` serves. Kept here so that a server without MCP never
# imports the MCP SDK.
_MCP_PATH = "/mcp"
# MCP clients reject tool names outside this alphabet, such as a name with a dot.
_MCP_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")


class BaseEnvironmentServerWithToolsConfig(BaseEnvironmentServerConfig):
    """Configure how a ``BaseEnvironmentServerWithTools`` grants and serves its episodes' tools."""

    tool_transports: list[ToolTransport] = Field(
        default_factory=lambda: ["direct_http"],
        min_length=1,
        description=(
            "The transports serve_tools grants, in order. direct_http calls POST /<tool name>, for agents such as "
            "simple_agent. mcp serves the episode's tools at /mcp, for agents that take only MCP grants, such as "
            "Codex, Pi and Hermes. With both, each grant is optional, so each agent takes the one it supports."
        ),
    )

    tool_call_timeout_seconds: PositiveFloat | None = Field(
        default=None,
        description=(
            "How long one tool call may run before the server cancels it and answers 504. Calls to one episode run "
            "one at a time, so this also bounds how long a hung call, or one whose client disconnected, makes the "
            "episode's next calls wait. None lets a call run until it returns or the episode ends."
        ),
    )

    sandbox_provider: str | dict[str, Any] = Field(
        description=(
            "Where the episodes' data plane runs: a sandbox provider block name, such as `sandbox`, or an inline "
            "mapping like `{docker: {}}`. `local` runs it as host subprocesses, with no isolation, and the server "
            "logs a warning at startup."
        )
    )

    @field_validator("tool_transports")
    @classmethod
    def validate_unique_transports(cls, transports: list[ToolTransport]) -> list[ToolTransport]:
        if len(set(transports)) != len(transports):
            raise ValueError("tool_transports must not repeat a transport")
        return transports


@dataclass
class ServedTools:
    """The grants that give the agent one episode's tools, and the calls it has made so far."""

    tool_accesses: list[ToolAccess]
    calls: list[ToolCallRecord]


@dataclass
class _OpenEpisode:
    claims: EpisodeTokenClaims
    toolset: EpisodeToolset
    specs: dict[str, ToolSpec]
    calls: list[ToolCallRecord]
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # The call that holds the lock, so the end of the episode can stop it.
    running: Optional[asyncio.Task] = None
    # The first handled episode failure a tool raised, such as a crashed sandbox; the episode fails with it.
    failure: Optional[NgFailureEvent] = None


@dataclass(frozen=True)
class _Refusal:
    status: int
    detail: str


@dataclass(frozen=True)
class _ToolOutcome:
    status: int
    output: JsonValue
    is_error: bool
    ends_activation: bool = False


class _EpisodeTokensOpenOnlyTools:
    """Refuse a request that carries an episode token anywhere but the episode's tools.

    The agent sends the token with every call it makes through the grant, so this stops a model's call named
    ``run`` (or ``../run``) from starting another episode on this server.
    """

    def __init__(self, app: Any, is_tool_path: Callable[[str], bool]) -> None:
        self._app = app
        self._is_tool_path = is_tool_path

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") == "http"
            and EPISODE_TOKEN_HEADER in Headers(scope=scope)
            and not self._is_tool_path(scope["path"])
        ):
            response = JSONResponse(
                status_code=403, content={"detail": "An episode token grants only the episode's tools"}
            )
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)


class BaseEnvironmentServerWithTools(BaseEnvironmentServer[EpisodeRequestT, EpisodeResponseT]):
    """An Environment Server that serves each episode's tools itself, so it needs no Resources Server.

    Each episode has a control plane and a data plane. The control plane is this server: it decides which operation
    a tool call runs and with which limits, records the call and answers. The data plane is the episode's sandbox:
    it holds the episode's world, such as a database, and runs every operation on it, the grader's included. The
    control plane never runs such an operation in its own process; it starts the sandbox with
    ``start_episode_sandbox`` and sends the operation there. ``sandbox_provider`` says where the data plane runs.

    ``run`` holds the episode's state, and ``serve_tools`` grants the agent the episode's tools until the episode
    ends, over each transport in ``tool_transports``. Every call carries the episode token in the
    ``X-NeMo-Gym-Episode-Token`` header:

    - direct HTTP: a separate request to ``POST /<tool name>`` at the server's root, as on a Resources Server;
    - MCP: ``tools/call`` on ``/mcp``, where ``tools/list`` shows only the episode's own tools.

    Both transports check the token the same way. A request with an episode token reaches only the tools. Calls to
    one episode run one at a time, whatever their transport, each under the episode's rollout, and each is
    recorded in ``ServedTools.calls``. When the episode ends, a call still running is cancelled. A call that runs
    longer than ``tool_call_timeout_seconds`` is cancelled and answered 504. A client that disconnects
    cancels its call, which is recorded.

    The tool route takes every one-segment ``POST`` path that the server does not route when ``setup_webserver``
    returns, so a subclass that adds its own routes gives them more than one path segment.

    An agent may send the model's ``call_id`` in ``X-NeMo-Gym-Tool-Call-Id``; the record keeps it, to join the call
    to the agent's trajectory. Every call runs, as on a Resources Server: an agent's client that resends a call after
    a dropped connection runs it again.

    The base refuses ``checkpoint_mode = "exported"``: a restored attempt has a new episode ID, and the agent's
    grant still names the old one.

    A tool that raises a handled episode failure (``handled_episode_failure``), such as for a crashed sandbox,
    fails the episode with it when ``run`` returns; the agent sees that call fail meanwhile.

    With several workers, the worker that runs the episode owns it (see ``session_routing``), so a tool call that
    reaches another worker, over either transport, is forwarded there, by the episode its token names.
    """

    config: BaseEnvironmentServerWithToolsConfig

    routes_sessions_to_owner = True
    _episode_tokens: Optional[EpisodeTokens] = None
    _open_episodes: Optional[dict[EpisodeId, _OpenEpisode]] = None
    _reserved_tool_names: frozenset[str] = frozenset()
    # With several workers, which worker runs each episode (see nemo_gym.server_runtime.request_handling.session_routing).
    _session_owners: Optional[SessionOwners] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.checkpoint_mode == "exported":
            raise TypeError(
                f"{cls.__name__} sets checkpoint_mode='exported', which BaseEnvironmentServerWithTools does not "
                "support: an agent's grant names the episode attempt that a restore replaces"
            )

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._episode_tokens = EpisodeTokens(episode_token_secret())
        self._open_episodes = {}

    def setup_webserver(self) -> FastAPI:
        global_config = getattr(self.server_client, "global_config_dict", None)
        provider_config = resolve_provider_config(self.config.sandbox_provider, global_config)
        if "local" in provider_config:
            LOGGER.warning(
                f"{self.config.name}: sandbox_provider is local, so the data plane runs as host subprocesses with no "
                "isolation. Use a container provider, such as docker."
            )
        app = super().setup_webserver()
        if "mcp" in self.config.tool_transports:
            self._mount_mcp_endpoint(app)
        # Added before RolloutContextMiddleware, so it runs inside it and sees the path without a rollout prefix.
        app.add_middleware(_EpisodeTokensOpenOnlyTools, is_tool_path=self._is_tool_path)
        # A tool call under /ng-rollout/<id>/ (an agent that correlates its calls with the rollout) routes as bare.
        app.add_middleware(RolloutContextMiddleware)
        # A tool cannot take the name of the server's own routes; the catch-all below comes after them.
        self._reserved_tool_names = frozenset(
            route.path.strip("/").split("/")[0] for route in app.routes if getattr(route, "path", "/") != "/"
        )
        app.post("/{tool_name}")(self._tool_call_endpoint)
        return app

    def _is_tool_path(self, path: str) -> bool:
        segments = path.strip("/").split("/")
        if segments[0] == _MCP_PATH.strip("/") and "mcp" in self.config.tool_transports:
            return True
        return len(segments) == 1 and segments[0] not in self._reserved_tool_names

    def _recorded_episode_failure(self, request: EpisodeRequestT) -> NgFailureEvent | None:
        # A tool met a failure the episode cannot recover from; the agent saw the call fail.
        episode = self._open_episodes.get(request.episode_id)
        return episode.failure if episode is not None else None

    def owned_session_routing(self) -> dict[str, Any]:
        return {
            "kind": EPISODE_TOOL_SESSIONS,
            "session_header": EPISODE_TOKEN_HEADER,
            "session_from_header": self._episode_session_id,
            "session_holder": self,
        }

    def _episode_session_id(self, token: str) -> Optional[str]:
        # Routing needs only the episode the token names; the worker that runs the episode checks its nonce.
        claims = self._episode_tokens.read(token)
        return claims.episode_id.capture_key if claims is not None else None

    def holds_session(self, session_id: str) -> bool:
        try:
            return EpisodeId.from_capture_key(session_id) in self._open_episodes
        except (ValueError, ValidationError):
            return False

    def use_session_owners(self, owners: SessionOwners) -> None:
        self._session_owners = owners

    async def start_episode_sandbox(
        self,
        request: EpisodeRequestT,
        cleanup: CleanupContext,
        spec: SandboxSpec,
        setup: Callable[[AsyncSandbox], Awaitable[None]],
        *,
        name: str = "sandbox",
    ) -> AsyncSandbox:
        """Start a sandbox for this episode's data plane, run ``setup`` in it, and stop it with the episode.

        The stop is registered in ``cleanup`` before the sandbox starts, so the episode's cleanup, or the shutdown
        sweep, also stops a sandbox whose start or first stop failed. ``spec.ttl_s`` is required: the provider
        reclaims a sandbox that a crashed server never stopped. Some providers ignore it: Docker when the spec sets
        an ``entrypoint``, Apptainer, Enroot and ``local``. With them, a crashed server leaves its sandboxes running
        until they are removed by hand. The spec's metadata goes over the provider's defaults, and the server's name
        and the episode's rollout label the sandbox. A ``setup`` that fails stops the sandbox, within the cleanup
        timeout, before its error propagates. Call it again for a second sandbox or a fresh one.
        """
        if spec.ttl_s is None:
            raise ValueError(
                f"{self.config.name}: an episode sandbox needs ttl_s, so the provider reclaims it if the server dies"
            )
        global_config = getattr(self.server_client, "global_config_dict", None)
        spec = replace(
            spec,
            metadata=resolve_provider_metadata(self.config.sandbox_provider, global_config)
            | spec.metadata
            | {
                "nemo_gym_environment": self.config.name[:63],
                "rollout_id": request.episode_id.capture_key[:63],
            },
        )
        sandbox = AsyncSandbox(resolve_provider_config(self.config.sandbox_provider, global_config))
        stop = cleanup.register_cleanup(name, sandbox.stop)
        await sandbox.start(spec)
        try:
            await setup(sandbox)
        except BaseException:
            try:
                # Through the handle: the cleanup timeout bounds it, and the episode's cleanup does not stop it again.
                await stop.close()
            except Exception:
                LOGGER.exception(
                    f"Could not stop the {name} whose setup failed: episode_id={request.episode_id.capture_key}; "
                    "the episode's cleanup tries again"
                )
            raise
        return sandbox

    async def serve_tools(
        self, request: EpisodeRequestT, toolset: EpisodeToolset, cleanup: CleanupContext
    ) -> ServedTools:
        """Grant the agent ``toolset`` for this episode, until the episode's cleanup runs.

        Returns one grant for each of ``tool_transports``, for the agent's seed
        (``AgentSeedSessionRequest.tool_accesses``), and the list that records each call. A call after the episode
        ends is refused. Declare the tools to the model with ``ToolSpec.function_tool``.
        """
        episode_id = request.episode_id
        if episode_id in self._open_episodes:
            raise ValueError(f"Episode {episode_id.capture_key} already serves its tools")
        listed = list(toolset.specs())
        specs = {spec.name: spec for spec in listed}
        if len(specs) != len(listed):
            raise ValueError("Episode tool names must be unique")
        reserved = sorted(specs.keys() & self._reserved_tool_names)
        if reserved:
            raise ValueError(f"Episode tools cannot take the names of the server's routes: {', '.join(reserved)}")
        if "mcp" in self.config.tool_transports:
            unnamable = sorted(name for name in specs if not _MCP_TOOL_NAME.fullmatch(name))
            if unnamable:
                raise ValueError(f"MCP tool names may use only letters, digits, _ and -: {', '.join(unnamable)}")

        session_owners = self._session_owners
        if session_owners is not None and session_owners.acquire(episode_id.capture_key) != session_owners.routing_id:
            # Another worker owns this attempt, or did: a worker that died leaves its owner file. A /run resent after
            # a crash starts over, so the attempt budget retries the episode under a new attempt key.
            raise handled_episode_failure(
                terminal=False,
                stage="seed",
                operation="episode.serve_tools",
                failure_reason=f"Episode {episode_id.capture_key} already serves its tools on another worker",
            )

        token, claims = self._episode_tokens.mint(episode_id)
        episode = _OpenEpisode(claims=claims, toolset=toolset, specs=specs, calls=[])
        self._open_episodes[episode_id] = episode

        async def stop_serving() -> None:
            if self._open_episodes.get(episode_id) is episode:
                del self._open_episodes[episode_id]
                if session_owners is not None:
                    session_owners.release(episode_id.capture_key)
            # A call still running would change state that the episode no longer owns, such as a stopped sandbox.
            running = episode.running
            if running is not None and not running.done():
                running.cancel()
                await asyncio.wait({running})

        cleanup.register_cleanup("episode tools", stop_serving)
        base_url = self.server_client._resolve_base_url(self.config.name).rstrip("/")
        headers = {EPISODE_TOKEN_HEADER: token}
        # An agent refuses a required grant it cannot use, so with both transports each grant is optional.
        required = len(self.config.tool_transports) == 1
        grants: dict[ToolTransport, ToolAccess] = {
            "direct_http": DirectHTTPToolAccess(
                name=f"{self.config.name}.direct_http", required=required, base_url=base_url, headers=headers
            ),
            "mcp": MCPToolAccess(
                name=self.config.name,
                required=required,
                connection=MCPStreamableHTTPConnection(url=f"{base_url}{_MCP_PATH}", headers=headers),
            ),
        }
        return ServedTools(
            tool_accesses=[grants[transport] for transport in self.config.tool_transports], calls=episode.calls
        )

    async def _tool_call_endpoint(self, tool_name: str, request: Request) -> JSONResponse:
        episode = self._episode_for_token(request.headers.get(EPISODE_TOKEN_HEADER))
        if isinstance(episode, _Refusal):
            return JSONResponse(status_code=episode.status, content={"detail": episode.detail})
        try:
            arguments = await request.json()
        except ValueError:
            arguments = None
        outcome = await self._run_tool(episode, tool_name, arguments, request.headers.get(TOOL_CALL_ID_HEADER) or None)
        headers = {}
        if outcome.is_error:
            headers[TOOL_ERROR_HEADER] = "true"
        if outcome.ends_activation:
            headers[END_ACTIVATION_HEADER] = "true"
        return JSONResponse(status_code=outcome.status, content=outcome.output, headers=headers or None)

    def _mount_mcp_endpoint(self, app: FastAPI) -> None:
        # Imported here, so the MCP SDK loads only in a server that grants MCP.
        import mcp.types as types

        from nemo_gym.server_runtime.mcp_auto_exposure import mount_mcp_endpoint, to_call_tool_result

        def episode_for(request: Optional[Request]) -> "_OpenEpisode | _Refusal":
            return self._episode_for_token(request.headers.get(EPISODE_TOKEN_HEADER) if request is not None else None)

        async def list_tools(request: Optional[Request]) -> list["mcp.types.Tool"]:
            episode = episode_for(request)
            if isinstance(episode, _Refusal):
                # An error, not an empty list: an MCP-only harness that checks only that its server connected
                # would otherwise run the episode with no tools.
                # The SDK answers an exception from a handler with a JSON-RPC error, in versions 1 and 2.
                raise PermissionError(episode.detail)
            return [
                types.Tool(name=spec.name, description=spec.description, inputSchema=spec.parameters)
                for spec in episode.specs.values()
            ]

        async def call_tool(request: Optional[Request], name: str, arguments: dict) -> "mcp.types.CallToolResult":
            episode = episode_for(request)
            if isinstance(episode, _Refusal):
                return to_call_tool_result(episode.detail, is_error=True)
            outcome = await self._run_tool(episode, name, arguments)
            return to_call_tool_result(outcome.output, is_error=outcome.is_error)

        mount_mcp_endpoint(app, self.config.name, list_tools, call_tool)

    def _episode_for_token(self, token: Optional[str]) -> "_OpenEpisode | _Refusal":
        """The open episode an episode token was granted for, or why the call is refused."""
        claims = self._episode_tokens.read(token or "")
        if claims is None:
            return _Refusal(401, f"A tool call needs a valid {EPISODE_TOKEN_HEADER} header")
        episode = self._open_episodes.get(claims.episode_id)
        if episode is None:
            return _Refusal(410, f"Episode {claims.episode_id.capture_key} is not running on this server")
        if not episode.claims.matches(claims):
            return _Refusal(403, "The episode token was not granted for this episode")
        return episode

    async def _run_tool(
        self, episode: _OpenEpisode, name: str, arguments: Any, call_id: Optional[str] = None
    ) -> _ToolOutcome:
        """Run one tool call on the episode, after the calls before it, whatever its transport."""
        capture_key = episode.claims.episode_id.capture_key
        async with episode.lock:
            # The episode can end while this call waits for its body or for the calls before it.
            if self._open_episodes.get(episode.claims.episode_id) is not episode:
                detail = f"Episode {capture_key} is not running on this server"
                return _ToolOutcome(status=410, output={"detail": detail}, is_error=True)
            episode.running = asyncio.ensure_future(self._call_tool(episode, name, arguments, call_id))
            try:
                return await episode.running
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                # The end of the episode cancelled the call, not the caller.
                detail = f"Episode {capture_key} ended while the call ran"
                return _ToolOutcome(status=410, output={"detail": detail}, is_error=True)
            finally:
                episode.running = None

    async def _call_tool(
        self, episode: _OpenEpisode, name: str, arguments: Any, call_id: Optional[str] = None
    ) -> _ToolOutcome:
        """Run one call, under the episode's rollout, and record it, including a call to a tool it does not have."""
        started = perf_counter()
        status, is_error, ends_activation = 200, False, False

        def record(output: JsonValue) -> None:
            episode.calls.append(
                ToolCallRecord(
                    name=name,
                    arguments=arguments,
                    output=output,
                    is_error=is_error,
                    duration_seconds=perf_counter() - started,
                    call_id=call_id,
                )
            )

        try:
            with rollout_context(episode.claims.episode_id.capture_key):
                if name not in episode.specs:
                    detail = f"Episode {episode.claims.episode_id.capture_key} has no tool {name!r}"
                    status, is_error, output = 404, True, {"detail": detail}
                elif not isinstance(arguments, dict):
                    raise ToolArgumentsError("Tool arguments must be a JSON object")
                else:
                    timeout = self.config.tool_call_timeout_seconds
                    deadline = asyncio.timeout(timeout)
                    try:
                        async with deadline:
                            result = await episode.toolset.call(name, arguments)
                    except TimeoutError:
                        # A TimeoutError the tool raises itself is a failure of the tool, handled below.
                        if not deadline.expired():
                            raise
                        status, is_error = 504, True
                        output = {"detail": f"Tool {name!r} did not finish within {timeout} seconds"}
                    else:
                        output, is_error, ends_activation = result.output, result.is_error, result.ends_activation
        except ToolArgumentsError as error:
            status, is_error, output = 422, True, {"detail": str(error)}
        except asyncio.CancelledError:
            is_error = True
            record({"detail": f"Tool {name!r} was cancelled"})
            raise
        except Exception as error:
            LOGGER.exception(f"Episode tool {name!r} failed: episode_id={episode.claims.episode_id}")
            status, is_error, output = 500, True, {"detail": f"Tool {name!r} failed: {type(error).__name__}"}
            if is_handled_episode_failure(error) and episode.failure is None:
                episode.failure = error
        if not _is_json(output):
            status, is_error, ends_activation = 500, True, False
            output = {"detail": f"Tool {name!r} returned a value that is not JSON, such as NaN or Infinity"}
        record(output)
        return _ToolOutcome(status=status, output=output, is_error=is_error, ends_activation=ends_activation)


def _is_json(value: JsonValue) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except ValueError:
        return False
    return True
