# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import asyncio
import base64
import contextvars
import inspect
import ipaddress
import json
import logging
import re
from abc import abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from time import monotonic, time
from types import UnionType
from typing import Any, Awaitable, Callable, ClassVar, Optional, Union, get_args, get_origin
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4
from warnings import warn

from aiohttp import ClientResponseError
from anyio import CancelScope
from fastapi import Body, FastAPI, HTTPException, Request, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
)

from nemo_gym.agents.agent_activation_types import (
    AgentContinuationCapabilities,
    AgentContinuationRequirements,
)
from nemo_gym.agents.agent_outcome import (
    AGENT_OUTCOME_METADATA_KEY,
    LIMIT_FAILURE_KINDS,
    AgentOutcome,
    policy_timeout_failure,
    reject_configuration_refusal,
    report_rejected_request,
)
from nemo_gym.agents.agent_tools import verification_failure_fields
from nemo_gym.agents.utils.ordered_operations import ActivationConflictError, OrderedOperationLedger
from nemo_gym.agents.utils.sandbox_session import ExpiryUnsupportedError, SandboxSession, observe_sandbox_oom
from nemo_gym.client.http_client import raise_for_status
from nemo_gym.client.server_client import SESSION_ID_KEY, apply_rollout_prefix, rollout_path_prefix
from nemo_gym.config.config_types import (
    ROLLOUT_PATH_PREFIX,
    TOKEN_CAPTURE_PATH_SEGMENT,
    ModelServerRef,
    ResourcesServerRef,
)
from nemo_gym.config.global_config import (
    FORWARD_CONFIGURATION_REFUSALS_KEY_NAME,
    OBSERVABILITY_ENABLED_KEY_NAME,
    ROLLOUT_CORRELATION_KEY_NAME,
    TOKEN_CAPTURE_BLOCK,
    get_first_server_config_dict,
)
from nemo_gym.core.episode_context import (
    current_rollout_skips_token_capture,
    maybe_rollout_id_from_run_body,
    rollout_context,
    skip_token_capture_context,
    skips_token_capture,
)
from nemo_gym.core.episode_types import EpisodeId, TaskId
from nemo_gym.core.failure_kinds import (
    MODEL_CONTEXT_LIMIT,
    MODEL_REQUEST_REJECTED,
    PROVIDER_OOM_KILLED,
    FailureStage,
)
from nemo_gym.core.failure_records import FailureBoundary, FailureReport
from nemo_gym.core.model_call_sampling import (
    MODEL_SAMPLING_NULL,
    current_model_call_reasoning_effort,
    current_model_sampling_segment,
    encode_model_sampling,
    model_sampling_context,
    model_sampling_from_run_body,
    model_sampling_path_segment,
)
from nemo_gym.core.responses_api_types import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.core.typed_exceptions import NgFailureEvent, agent_route_failure, find_boundary_failure
from nemo_gym.metrics.reward_profile import AggregateMetricsMixin, compute_aggregate_metrics
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.registry import builtin_provider_name
from nemo_gym.server_runtime._checkpoint.agent import (
    ActivationOutOfOrderError,
    AgentSessionParticipant,
    RestartOnlyAgentParticipant,
    RestartOnlyTrackingMiddleware,
    RestoredAgentSession,
)
from nemo_gym.server_runtime._checkpoint.control import CheckpointMode
from nemo_gym.server_runtime._checkpoint.errors import StaleAttemptError
from nemo_gym.server_runtime._checkpoint.participant_workers import install_server_participant
from nemo_gym.server_runtime._checkpoint.settings import checkpoint_settings
from nemo_gym.server_runtime._checkpoint.steps import (
    CHECKPOINT_REBINDS_TOOL_ACCESSES_HEADER,
    CHECKPOINT_RESOURCES_SESSION_ID_HEADER,
    CHECKPOINT_RESTART_HEADER,
    seed_resources_session_id,
)
from nemo_gym.server_runtime.agent_context import AgentContext, AgentContextArtifact
from nemo_gym.server_runtime.base_resources_server import (
    AggregateMetrics,
    AggregateMetricsRequest,
    BaseRunRequest,
    BaseVerifyResponse,
    ResourcesCloseSessionRequest,
)
from nemo_gym.server_runtime.base_server import (
    BaseRunServerInstanceConfig,
    BaseServer,
    SimpleServer,
    uses_run_session_secret,
)
from nemo_gym.server_runtime.request_handling.model_sampling import ModelSamplingContextMiddleware
from nemo_gym.server_runtime.request_handling.session_routing import SessionKind, SessionOwners
from nemo_gym.server_runtime.tool_access import ToolAccess
from nemo_gym.telemetry.endpoints import traced_endpoint, traced_rollout_endpoint
from nemo_gym.telemetry.span_groups import GymSpanGroup
from nemo_gym.trajectory.trajectory_record import (
    NG_AGENT_SANDBOX_OBSERVATION_KEY,
    AgentInvocation,
    AgentObservationBundle,
    SandboxObservation,
    TrajectoryRecord,
)


LOG = logging.getLogger(__name__)


# Session cookie key that binds later activation and close requests to their agent session.
AGENT_SESSION_COOKIE_KEY = "agent_session_id"
# With several workers, the worker running a rollout's open session also owns this prefix plus the rollout id,
# the path its stop names, so a stop without the session cookie reaches that worker.
ROLLOUT_KEY_PREFIX = "/rollouts/"
# An agent session is named by agent_session_id, in its seed and close bodies and in the cookie after its seed
# (see nemo_gym.server_runtime.request_handling.session_routing).
AGENT_SESSIONS = SessionKind(
    cookie_key=AGENT_SESSION_COOKIE_KEY,
    id_field="agent_session_id",
    seed_path="/v1/agent_sessions",
    close_path="/v1/agent_sessions/close",
    cookie_session=False,
    path_key=re.compile(rf"(?P<key>{re.escape(ROLLOUT_KEY_PREFIX)}[^/]+)/stop"),
)
# Request header with an activation's index: its 1-based count within its agent session.
# With checkpointing,
# an agent that supports it answers an activation it already completed with the reply it gave,
# without running it again.
# An environment server that can invoke an activation again after a restore must send it:
# its checkpoint may precede the agent's reply while the agent's checkpoint follows it.
# Multi-turn continuation sessions use this same header without checkpointing.
# Other adapters may treat requests without the header as new activations.
AGENT_ACTIVATION_HEADER = "x-ng-agent-activation"
# Request header an environment server sends with each activation when it drives an agent session one step per
# activation: the episode's step limit, which the environment server owns (single_agent_turn's max_episode_steps).
# An agent whose own step limit ends an activation records that step as completed, not as an incomplete run, unless
# the activation's index reaches the episode's limit; and it keeps one record of the episode's invocation, which each
# step extends, as when it runs its own loop.
AGENT_EPISODE_STEP_LIMIT_HEADER = "x-ng-agent-episode-step-limit"
# A seed response identifies the isolated sandbox this agent started for its supervised harness.
AGENT_OWNED_SANDBOX_ID_HEADER = "x-ng-agent-owned-sandbox-id"
# Bounds the sandbox command that asks a running harness's supervisor to end it.
ROLLOUT_STOP_TIMEOUT_SECONDS = 60.0
# Response metadata that marks a run POST /rollouts/{rollout_id}/stop ended: a JSON object with the caller's
# reason. It is not a failure: the run keeps a timeout's ``incomplete`` status and is verified like one. A stop with
# ``completed`` (a run whose task has ended) answers as completed instead, and the object says ``"completed": true``.
ROLLOUT_STOP_METADATA_KEY = "ng_rollout_stop"
_LEGACY_RUN_SESSION_PREFIX = "run:"
LOG = logging.getLogger(__name__)


def cookie_values(cookies: Any) -> dict[str, str]:
    """Flatten a plain dict or an aiohttp cookie jar of morsels into name-to-value pairs."""
    if not isinstance(cookies, Mapping):
        return {}
    return {str(name): str(getattr(value, "value", value)) for name, value in cookies.items()}


def _session_id_from_cookies(cookies: Mapping[str, str]) -> str | None:
    """Decode the Gym session ID from a Starlette SessionMiddleware cookie payload, if present."""
    for value in cookies.values():
        if not isinstance(value, str) or "." not in value:
            continue
        payload = value.split(".", 1)[0]
        if not payload:
            continue
        try:
            padded = payload + "=" * (-len(payload) % 4)
            altchars = b"-_" if ("-" in payload or "_" in payload) else None
            decoded = base64.b64decode(padded, altchars=altchars)
            data = json.loads(decoded.decode("utf-8"))
        except Exception:
            continue
        if isinstance(data, Mapping):
            session_id = data.get(SESSION_ID_KEY)
            if isinstance(session_id, str) and session_id:
                return session_id
    return None


class AgentSeedSessionRequest(BaseModel):
    """Idempotently initialize agent-server state under a caller-assigned identifier.

    Repeating the same identifier and episode must return the existing session.
    Closing an unknown identifier must prevent a racing seed within the close retry window.
    The shared implementation fences each closed session and keeps its close's saved reply for
    session_close_retry_window_seconds, so callers must use unique IDs and finish retries within that window.
    External resources should use provider TTLs when available; there is no active-session expiry timer.
    """

    model_config = ConfigDict(extra="forbid")

    agent_session_id: str = Field(min_length=1)
    episode_id: EpisodeId
    task_id: TaskId
    tool_accesses: list[ToolAccess] = Field(default_factory=list)
    sandbox_access: SandboxAccess | None = None
    continuation: AgentContinuationRequirements | None = Field(
        default=None,
        description=(
            "Opt into continuation by resuming the harness's saved session and require these observations at seed time. "
            "Omitted for ordinary sessions."
        ),
    )
    # The task's own time budget for the harness's work, in seconds (Harbor's ``[agent].timeout_sec``).
    # The environment server enforces it; a harness that reads it can stop cleanly and return a partial turn.
    agent_timeout_sec: float | None = Field(default=None, gt=0)
    agent_context: AgentContext | None = Field(
        default=None,
        description=(
            "Task data the environment prepares for this agent session beyond its initial model input. "
            "The agent refuses a seed whose context it does not declare. Omitted when the session has none."
        ),
    )

    @field_validator("tool_accesses")
    @classmethod
    def require_unique_tool_names(cls, tool_accesses: list[ToolAccess]) -> list[ToolAccess]:
        names = [access.name for access in tool_accesses]
        if len(names) != len(set(names)):
            raise ValueError("tool access names must be unique within an agent session")
        return tool_accesses

    @field_validator("agent_context")
    @classmethod
    def omit_empty_agent_context(cls, agent_context: AgentContext | None) -> AgentContext | None:
        """An empty context is no context, so the seed goes out as one without the key, as older agents accept."""
        return agent_context if agent_context is not None and agent_context.fields() else None

    # Keep the model schema; a serializer return annotation would replace it.
    @model_serializer(mode="wrap")
    def _serialize_optional_metadata(self, handler: SerializerFunctionWrapHandler):
        result = handler(self)
        for key in ("continuation", "agent_context"):
            if getattr(self, key) is None:
                result.pop(key, None)
        return result


class AgentSeedSessionResponse(BaseModel):
    """Confirm the caller-assigned agent session identifier and declare what the harness can use."""

    model_config = ConfigDict(extra="forbid")

    agent_session_id: str
    # Whether the harness drives the task's own tool declarations (Harbor's ``[[environment.mcp_servers]]``
    # and ``skills_dir``). An environment server refuses such a task to a harness that does not, instead of
    # running it without its tools.
    supports_task_tool_context: bool = False
    capabilities: AgentContinuationCapabilities | None = Field(
        default=None,
        description=(
            "Continuation mode and observations supported by this adapter. "
            "Returned only when continuation was requested."
        ),
    )

    # Keep the model schema; a serializer return annotation would replace it.
    @model_serializer(mode="wrap")
    def _serialize_optional_metadata(self, handler: SerializerFunctionWrapHandler):
        result = handler(self)
        if self.capabilities is None:
            result.pop("capabilities", None)
        return result


class AgentSessionCapabilitiesResponse(BaseModel):
    """What this adapter's sessions can do, asked before any session is seeded.

    An environment server reads it to refuse a run before provisioning anything: a multi-step task whose turns
    must continue one harness session needs ``continuation``, as Harbor's multi-step trial refuses
    ``resume_trajectory`` for an agent without ``SUPPORTS_RESUME`` before any environment spend.
    """

    model_config = ConfigDict(extra="forbid")

    supports_task_tool_context: bool = False
    continuation: AgentContinuationCapabilities | None = None


class AgentCloseSessionRequest(BaseModel):
    """Close agent-server state."""

    model_config = ConfigDict(extra="forbid")

    agent_session_id: str
    episode_id: EpisodeId


class AgentCloseSessionResponse(BaseModel):
    """Confirm closure and return captured observations."""

    model_config = ConfigDict(extra="forbid")

    agent_session_id: str
    agent_observations: AgentObservationBundle | None = None
    cleanup_confirmed: bool | None = Field(
        default=None,
        description=(
            "True means no harness was launched, termination was confirmed, or an owned sandbox was stopped. "
            "False means a final negative termination receipt. None is omitted when the adapter does not report "
            "confirmation. Connection release can succeed with false; the activation remains ungradable."
        ),
    )
    resources_cookies: dict[str, str] | None = Field(
        default=None,
        description=(
            "The Resources Server cookie jar after the agent's tool calls. "
            "None or an empty jar leaves the Environment Server's jar from the Resources seed unchanged."
        ),
    )

    trajectory: TrajectoryRecord | None = Field(
        default=None,
        description=(
            "The harness's own account of the run's decisions: the turns it took and the model calls behind "
            "each. Without it rollout collection rebuilds turns from every captured model call, so helper calls "
            "(context recovery, summarization) count as decisions and the step counts are lost. Cumulative "
            "across a continuation session's activations. Omitted when not reported."
        ),
    )

    # Keep the model schema; a serializer return annotation would replace it.
    @model_serializer(mode="wrap")
    def _serialize_optional_metadata(self, handler: SerializerFunctionWrapHandler):
        result = handler(self)
        for key in ("cleanup_confirmed", "trajectory"):
            if getattr(self, key) is None:
                result.pop(key, None)
        return result


class RolloutStopRequest(BaseModel):
    """Body of ``POST /rollouts/{rollout_id}/stop``; the reason is recorded on the stopped run's response."""

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=200)
    completed: bool = Field(
        default=False,
        description=(
            "The run's task has ended, so the run stops as completed rather than as a timeout: an environment server "
            "that ends an episode once its task has ended (single_agent_turn's end_on_task_state) stops it so"
        ),
    )


class RolloutStopResponse(BaseModel):
    """``stopped`` is false when the rollout's run already ended or a stop was already requested."""

    rollout_id: str
    stopped: bool


@dataclass(frozen=True)
class ModelEndpoint:
    """The OpenAI-compatible endpoint a harness sends its model calls to.

    ``base_url`` ends in the API version (for example ``/v1``).
    ``model`` is set only when the endpoint dictates the model name; otherwise the harness keeps its own.
    """

    base_url: str
    model: str | None = None


class BaseResponsesAPIAgentConfig(BaseRunServerInstanceConfig):
    session_close_timeout_seconds: float = Field(
        default=60,
        gt=0,
        allow_inf_nan=False,
        description="Per-phase session close timeout, and total shutdown session-drain budget.",
    )
    session_close_retry_window_seconds: float = Field(
        default=300,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Keep each closed session's fence and saved reply this many seconds after its close; "
            "cover the caller's retry horizon."
        ),
    )
    skip_verification: bool = False
    skip_verification_reward: float = 0.0
    report_agent_sandbox_oom: bool = Field(
        default=False,
        description=(
            "Answer the activation of an agent session whose sandbox the provider reports killed at its memory "
            "limit while the harness ran with a `failed` response of the failure kind `provider_oom_killed`, on "
            "which the environment server's `agent_outcome_policy` acts. The setting acts for an agent whose "
            "sandbox session the base class finds (`_find_sandbox_session`): the session that the agent returns for "
            "rollout stops, or the `session` of its session state when its class declares "
            "`calls_model_from_sandbox`. It also acts for an agent that reports the kill itself. Any other agent "
            "raises the failure. False raises the provider's failure as the activation's error, and the episode "
            "is not verified."
        ),
    )
    # Resources servers, such as a search server, whose MCP tools each episode grants this agent besides its own
    # Resources server's. A single_agent_turn Environment Server seeds them; one may also set its own list.
    tool_servers: list[ResourcesServerRef] = Field(default_factory=list)
    # Whether this agent's rollouts participate in training token capture.
    # Native agents already receive token ids inline and normally leave this disabled.
    # Opaque external harnesses enable it because their returned output has no token ids.
    # The run-level ``token_id_capture.enabled`` setting gates the capture infrastructure.
    # The run-level ``token_id_capture.all_agents`` setting overrides this agent-level choice.
    token_id_capture: bool = False
    tool_accesses: list[ToolAccess] = Field(default_factory=list)

    @field_validator("tool_accesses")
    @classmethod
    def require_unique_tool_names(cls, tool_accesses: list[ToolAccess]) -> list[ToolAccess]:
        names = [access.name for access in tool_accesses]
        if len(names) != len(set(names)):
            raise ValueError("configured tool access names must be unique")
        return tool_accesses


class BaseResponsesAPIAgent(BaseServer):
    """An agent server: the harness Gym runs against the model for each task.

    ``calls_model_from_sandbox``: declare ``True`` on the class the entrypoint runs when the harness calls the
    model server from inside the task sandbox, where the loopback address is the container itself. A Harbor run
    (``gym eval run <target> --agent <name>``) reads that literal from the entrypoint source, as Gym reads
    ``ray_enabled``, and advertises a reachable host (``use_absolute_ip``) by default for such a harness. It is
    not read through inheritance: each such class declares it itself.
    """

    config: BaseResponsesAPIAgentConfig
    calls_model_from_sandbox: ClassVar[bool] = False
    # Declare on each concrete agent: a subclass may replace the solver loop or its CLI defaults.
    supports_row_reasoning_effort: ClassVar[bool] = False
    # The agent_context keys this agent accepts, as a model of them; None accepts none.
    agent_context_model: ClassVar[type[BaseModel] | None] = None


@dataclass
class AgentSessionState:
    """Harness-owned session state with the immutable caller-assigned seed binding."""

    request: AgentSeedSessionRequest


class AgentSeedRejectedError(HTTPException, ValueError):
    """Refuse an agent session seed this agent cannot serve, such as a grant or sandbox it does not support.

    FastAPI answers it with HTTP 422, which an Environment Server treats as terminal, so a configuration error
    fails the episode once with this message instead of being retried as if it were transient. It is also a
    ``ValueError``, so code that validates a seed outside a request (a checkpoint restore, a direct call in a test)
    keeps catching it as before.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(422, detail)


class AgentSessionConflictError(HTTPException, ValueError):
    """Refuse an agent session request that conflicts with what this agent recorded for the session.

    Examples: an ``agent_session_id`` already bound to another seed request, a close that names another episode,
    a seed for a closed session, or an activation on another rollout route than the seed's. FastAPI answers it with
    HTTP 409, which an environment server treats as terminal. It is also a ``ValueError`` for direct callers.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(409, detail)


def _log_seed_refusal(agent_session_id: str, error: AgentSeedRejectedError) -> None:
    # FastAPI answers an HTTPException inside the router, so no exception middleware logs the refusal.
    LOG.warning("Refused agent session seed %s: %s", agent_session_id, error.detail)


def _has_exception_handler(app: FastAPI, error: BaseException) -> bool:
    """Whether ``app`` registers a handler for ``error``'s type or a base of it, as Starlette dispatches."""
    return any(cls in app.exception_handlers for cls in type(error).__mro__)


def _agent_boundary(
    endpoint: Callable[..., Awaitable[Any]], *, app: FastAPI, operation: str, stage: FailureStage | None = None
):
    """``endpoint`` with its failures raised as one agent route failure caused by them.

    A model reply that confirms a policy response timeout makes ``agent.responses`` raise the typed
    ``model_policy_response_timeout`` failure instead.

    The reply body and status stay those of the original error. ``HTTPException``, cancellation and any error
    ``app`` has a handler for (such as a checkpoint ``ControlError``, answered 409) pass through to that
    handler. A failure an agent boundary already reported (``/run`` calling this server's ``/v1/responses``)
    is not wrapped again.
    """

    @wraps(endpoint)
    async def bounded(*args: Any, **kwargs: Any) -> Any:
        try:
            return await endpoint(*args, **kwargs)
        except HTTPException:
            raise
        except Exception as error:
            reported = find_boundary_failure(error)
            if (reported is not None and reported.boundary is FailureBoundary.AGENT) or _has_exception_handler(
                app, error
            ):
                raise
            if operation == "agent.responses" and isinstance(error, ClientResponseError):
                # The model call this route makes is the policy's: a confirmed response timeout keeps its kind.
                timeout = policy_timeout_failure(error)
                if timeout is not None:
                    raise timeout from error
            raise agent_route_failure(error, operation=operation, stage=stage) from error

    return bounded


def _without_token_capture(endpoint: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """``endpoint`` with token capture off for the model calls it makes.

    It serves a rollout path without the training tag. The caller that built the path decided not to capture
    this rollout's calls (an Environment Server, or a ``/run`` whose rollout skips capture), so the agent's
    own ``token_id_capture`` setting does not turn it back on.
    """

    @wraps(endpoint)
    async def without_capture(*args: Any, **kwargs: Any) -> Any:
        with skip_token_capture_context(True):
            return await endpoint(*args, **kwargs)

    return without_capture


class AgentSessionSetupError(Exception):
    """Retain incomplete setup for close while propagating the original setup error."""

    def __init__(self, state: AgentSessionState, *, error: BaseException) -> None:
        super().__init__(str(error))
        self.state: AgentSessionState = state
        self.error: BaseException = error


@dataclass
class _AgentSessionRecord:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    state: AgentSessionState | None = None
    closing: bool = False
    episode_id: EpisodeId | None = None
    close_response: AgentCloseSessionResponse | None = None
    expires_at: float = float("inf")
    activations: OrderedOperationLedger[NeMoGymResponse] = field(default_factory=OrderedOperationLedger)
    close_task: asyncio.Task[AgentCloseSessionResponse] | None = None
    # A rollout stop that arrived while the session was still seeding, the caller's reason, and whether it said the
    # run's task had ended.
    stop_requested: bool = False
    stop_reason: str | None = None
    stop_completed: bool = False
    # Installed by a checkpoint restore and not yet seeded again by its replacement attempt.
    restored: bool = False
    # The reply that reported the sandbox of the session's harness killed at its memory limit
    # (report_agent_sandbox_oom). A retried request gets it again, and the close reports its observation.
    oom_response: NeMoGymResponse | None = None


# Sandbox providers whose processes share the host network namespace, so a loopback model URL still resolves
# to the host. Docker only does so when the daemon runs on the host and the container uses host networking.
_HOST_NETWORK_SANDBOX_PROVIDERS = frozenset({"local"})
_LOCAL_DOCKER_SANDBOX_PROVIDERS = frozenset({"docker"})
# An agent either exports its sessions or restarts its rollouts; it has no stateless mode.
_AGENT_CHECKPOINT_MODES = ("restart_only", "exported")


def is_loopback_host(url: str) -> bool:
    """Whether ``url`` points at the caller's own loopback interface (127.0.0.0/8, ::1, localhost)."""
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host.lower() == "localhost" or host.lower().endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def assert_model_url_reachable_from_sandbox(url: str, *, provider_name: str | None) -> None:
    """Refuse a model URL that a sandboxed agent could not reach.

    Agents that run inside a sandbox (Hermes, mini-SWE) hand the Model Server URL to code in the
    container. Inside a container on a remote provider (OpenSandbox, E2B, Daytona, ...), a loopback
    host is the container itself, so every model call fails and the episode silently scores 0.

    Raises:
        ValueError: when ``url`` is loopback and ``provider_name`` is not a host-network or local
            Docker provider. Local Docker only logs a warning: loopback works there only when the
            daemon shares the host network.
    """
    if not is_loopback_host(url):
        return
    if provider_name in _HOST_NETWORK_SANDBOX_PROVIDERS:
        return
    if provider_name in _LOCAL_DOCKER_SANDBOX_PROVIDERS:
        LOG.warning(
            "Model Server URL %s is a loopback address; a %s sandbox reaches it only when the container shares "
            "the host network. Set ++use_absolute_ip=true or configure a reachable model URL otherwise.",
            url,
            provider_name,
        )
        return
    raise ValueError(
        f"Model Server URL {url} is a loopback address, which the {provider_name or 'remote'} sandbox cannot "
        "reach: inside the container, 127.0.0.1 is the container itself. Set ++use_absolute_ip=true so the "
        "agent advertises the host's network address, or configure a reachable model URL."
    )


class SimpleResponsesAPIAgent(BaseResponsesAPIAgent, AggregateMetricsMixin, SimpleServer):
    config: BaseResponsesAPIAgentConfig
    routes_sessions_to_owner = True
    _session_records: dict[str, _AgentSessionRecord] = PrivateAttr(default_factory=dict)
    _fenced_session_records: OrderedDict[str, _AgentSessionRecord] = PrivateAttr(default_factory=OrderedDict)
    # Seeds whose setup failed, kept for the caller's close until session_close_retry_window_seconds passes.
    _failed_seed_records: OrderedDict[str, _AgentSessionRecord] = PrivateAttr(default_factory=OrderedDict)
    _failed_seed_releases: set[asyncio.Task] = PrivateAttr(default_factory=set)
    # With several workers, which worker owns each agent_session_id (see nemo_gym.server_runtime.request_handling.session_routing).
    _agent_session_owners: Optional[SessionOwners] = PrivateAttr(default=None)

    @classmethod
    def supports_agent_sessions(cls) -> bool:
        """Whether the agent implements session seed and close, directly or by inheritance."""
        # Every agent exposes the session routes, including ones whose handlers raise NotImplementedError.
        # Check implementations, not route presence.
        return all(
            getattr(cls, handler) is not getattr(SimpleResponsesAPIAgent, handler)
            or getattr(cls, hook) is not getattr(SimpleResponsesAPIAgent, hook)
            for handler, hook in (
                ("seed_agent_session", "_seed_agent_session_state"),
                ("close_agent_session", "_close_agent_session_state"),
            )
        )

    def owned_session_routing(self) -> dict[str, Any]:
        return {"kind": AGENT_SESSIONS, "agent_sessions": self}

    def holds_agent_session(self, agent_session_id: str) -> bool:
        """Whether this worker keeps any record of the session: open, failed and awaiting close, or closed.

        For a rollout's key, ``/rollouts/<rollout id>``, whether this worker runs the rollout's open session.
        """
        if agent_session_id.startswith(ROLLOUT_KEY_PREFIX):
            return self._open_rollout_record(agent_session_id.removeprefix(ROLLOUT_KEY_PREFIX)) is not None
        return agent_session_id in self._session_records

    def use_agent_session_owners(self, owners: SessionOwners) -> None:
        """Release ownership of a session when this worker drops its last record.

        See nemo_gym.server_runtime.request_handling.session_routing.
        """
        self._agent_session_owners = owners

    def _release_agent_session_ownership(self, agent_session_id: str) -> None:
        if self._agent_session_owners is not None:
            self._agent_session_owners.release(agent_session_id)

    def _acquire_rollout_ownership(self, episode_id: EpisodeId) -> None:
        """Own the rollout's key on this worker, so a stop that names only the rollout reaches its session."""
        owners = self._agent_session_owners
        if owners is not None and owners.acquire(ROLLOUT_KEY_PREFIX + episode_id.capture_key) != owners.routing_id:
            LOG.warning(
                "Rollout %s has an open session on another worker, which gets its stops", episode_id.capture_key
            )

    def _release_rollout_ownership(self, record: _AgentSessionRecord) -> None:
        """Release ownership of the rollout's key once its session is no longer open here; a no-op while it is."""
        if self._agent_session_owners is not None and record.episode_id is not None:
            self._agent_session_owners.release(ROLLOUT_KEY_PREFIX + record.episode_id.capture_key)

    def _open_rollout_record(self, rollout_id: str) -> _AgentSessionRecord | None:
        """The record of the open session, seeded or still seeding, that runs the rollout."""
        return next(
            (
                record
                for record in self._session_records.values()
                if record.episode_id is not None
                and record.episode_id.capture_key == rollout_id
                and record.close_response is None
                and not record.closing
            ),
            None,
        )

    def expire_agent_session_records(self) -> None:
        """Drop the fences that expired, and release the failed seeds nobody closed."""
        now = monotonic()
        while self._fenced_session_records:
            key, record = next(iter(self._fenced_session_records.items()))
            if record.expires_at > now:
                break
            self._fenced_session_records.pop(key)
            # A retire may have released the session, and a new one may have taken its ID since.
            if self._session_records.get(key) is record:
                del self._session_records[key]
                self._release_agent_session_ownership(key)
        while self._failed_seed_records:
            key, record = next(iter(self._failed_seed_records.items()))
            if record.expires_at > now:
                break
            self._failed_seed_records.pop(key)
            if self._session_records.get(key) is record and record.close_response is None:
                # Nobody closed the failed seed within the close retry window, so release what its setup left.
                # A fresh context: the task must not run under the rollout of the request that found it expired.
                task = asyncio.create_task(self._release_failed_seed(key, record), context=contextvars.Context())
                self._failed_seed_releases.add(task)
                task.add_done_callback(self._failed_seed_releases.discard)

    @asynccontextmanager
    async def _locked_agent_session(self, session_id: str) -> AsyncIterator[_AgentSessionRecord]:
        self.expire_agent_session_records()
        while True:
            record = self._session_records.setdefault(session_id, _AgentSessionRecord())
            async with record.lock:
                # A waiter can outlive a failed seed or expired fence. Never use its old lock
                # to access a replacement record for the same ID.
                if self._session_records.get(session_id) is not record:
                    continue
                try:
                    yield record
                finally:
                    if (
                        record.state is None
                        and record.close_response is None
                        and self._session_records.get(session_id) is record
                    ):
                        del self._session_records[session_id]
                        self._release_agent_session_ownership(session_id)
                        self._release_rollout_ownership(record)
                return

    def _keep_failed_seed(self, agent_session_id: str, record: _AgentSessionRecord) -> None:
        """Keep a failed seed's state for the caller's close, for as long as a fence lasts."""
        record.closing = True
        record.expires_at = monotonic() + self.config.session_close_retry_window_seconds
        self._failed_seed_records.pop(agent_session_id, None)
        self._failed_seed_records[agent_session_id] = record
        self._release_rollout_ownership(record)

    async def _undo_seed(self, agent_session_id: str, record: _AgentSessionRecord) -> None:
        """Release a seeded session's state with the close hook, or keep it as a failed seed if the hook fails."""
        try:
            await self._close_agent_session_state(record.state)
        except Exception:
            LOG.exception("Could not release agent session %r after its seed failed", agent_session_id)
            self._keep_failed_seed(agent_session_id, record)
            return
        record.state = None

    async def _release_failed_seed(self, agent_session_id: str, record: _AgentSessionRecord) -> None:
        """Run the close hook on a failed seed's state that no close reached, then drop the record.

        The hook runs under the session's own rollout, as it would for the caller's close.
        If it fails, the record keeps its state for a later close, and the release is tried again a window later.
        """
        task = asyncio.current_task()
        cancellations_at_entry = task.cancelling()
        async with self._locked_agent_session(agent_session_id) as current:
            if current is not record or record.close_response is not None or record.state is None:
                return
            episode_id = record.episode_id
            try:
                with rollout_context(episode_id.capture_key if episode_id is not None else None):
                    await self._close_agent_session_state(record.state)
            except Exception:
                LOG.exception(
                    "Could not release agent session %r, whose seed failed and was never closed; retrying in %s s",
                    agent_session_id,
                    self.config.session_close_retry_window_seconds,
                )
                record.expires_at = monotonic() + self.config.session_close_retry_window_seconds
                self._failed_seed_records[agent_session_id] = record
                return
            # The lock's exit drops the record, now that it holds no state.
            if task.cancelling() > cancellations_at_entry:
                raise asyncio.CancelledError
            record.state = None

    @staticmethod
    def _agent_session_id_from_request(request: Request | None) -> str | None:
        if request is None:
            return None
        try:
            session = request.session
        except (AssertionError, AttributeError):
            return None
        if not isinstance(session, Mapping) or AGENT_SESSION_COOKIE_KEY not in session:
            return None
        marker = session[AGENT_SESSION_COOKIE_KEY]
        if not isinstance(marker, str) or not marker:
            raise AgentSessionConflictError("Invalid agent session marker")
        return marker

    def _require_agent_session(self, agent_session_id: str) -> AgentSessionState:
        record = self._session_records.get(agent_session_id)
        if record is None or record.state is None or record.closing:
            raise AgentSessionConflictError("Unknown or closing agent_session_id")
        return record.state

    # How this agent takes part in partial-rollout checkpoints.
    # Agents that implement the AgentSessionHooks methods declare "exported".
    # The default fails closed: unfinished rollouts are restarts, which start over from their input after a crash.
    checkpoint_mode: ClassVar[CheckpointMode] = "restart_only"
    # Whether a restored session takes the tool grants its replacement attempt's seed carries,
    # such as a new MCP session token, in ``_rebind_restored_agent_session_state``.
    # The seed reply says so, and an environment server then continues an episode with tool grants after a restore
    # instead of starting it over.
    rebinds_tool_accesses: ClassVar[bool] = False
    _checkpoint_participant: Optional[AgentSessionParticipant] = PrivateAttr(default=None)
    _restart_only: Optional[RestartOnlyAgentParticipant] = PrivateAttr(default=None)

    def checkpoint_mode_in_effect(self) -> CheckpointMode:
        """How this instance takes part in checkpoints; the class's ``checkpoint_mode`` unless an override knows better.

        Status, discovery and seed replies report it. An agent whose capture depends on its configuration,
        such as on a sandbox provider that can snapshot, overrides it. An agent that signs its sessions with the run's
        secret takes part as ``restart_only`` whatever this returns (``setup_agent_checkpoint``).
        """
        return self.checkpoint_mode

    @property
    def checkpoint_participant(self) -> Optional[AgentSessionParticipant]:
        """The checkpoint participant, or ``None`` when checkpointing is off for this agent."""
        return self._checkpoint_participant

    def setup_checkpoint_participant(self, app: FastAPI) -> None:
        # An agent whose setup_webserver builds its own app still takes part, as restart-only if it has no hooks.
        self.setup_agent_checkpoint(app)

    def setup_agent_checkpoint(self, app: FastAPI) -> None:
        """Install this agent's checkpoint participant on ``app``, once."""
        if getattr(app.state, "nemo_gym_agent_checkpoint_installed", False):
            return
        app.state.nemo_gym_agent_checkpoint_installed = True
        # The declaration is a class attribute nothing else checks: a typo would act as a mode of its own.
        if self.checkpoint_mode not in _AGENT_CHECKPOINT_MODES:
            raise ValueError(
                f"{type(self).__name__} declares checkpoint_mode={self.checkpoint_mode!r}; "
                f"expected one of {_AGENT_CHECKPOINT_MODES}"
            )
        settings = checkpoint_settings(getattr(self.server_client, "global_config_dict", None))
        if settings is None:
            return
        mode = self.checkpoint_mode_in_effect()
        if mode not in _AGENT_CHECKPOINT_MODES:
            raise ValueError(f"{type(self).__name__}.checkpoint_mode_in_effect() returned {mode!r}")
        if mode != "restart_only" and uses_run_session_secret(self):
            # A restart replaces the run's secret, so the cookie a restored session arrives with would not decode.
            LOG.warning(
                "%s signs its sessions with the run's secret, which a restart replaces, so it takes part in "
                "checkpoints as restart_only, not %s",
                self.config.name,
                mode,
            )
            mode = "restart_only"
        if mode == "restart_only":
            # Fail closed: in-flight work is reported as restarts,
            # which never hold up a checkpoint and start over after a crash.
            self._restart_only = RestartOnlyAgentParticipant(self.retire_agent_session)
            participant = self._restart_only
            app.add_middleware(RestartOnlyTrackingMiddleware, participant=self._restart_only)
        else:
            if self.rebinds_tool_accesses and not self._rebinds_restored_sessions():
                # Its seed replies would let MCP episodes continue after a restore, and the re-seed would refuse them.
                raise ValueError(
                    f"{type(self).__name__} declares rebinds_tool_accesses but does not override "
                    "_rebind_restored_agent_session_state, so a restored session could not take new tool grants"
                )
            self._checkpoint_participant = AgentSessionParticipant(self)
            self._checkpoint_participant.keeps_external_state = (
                type(self).delete_external_state is not SimpleResponsesAPIAgent.delete_external_state
            )
            participant = self._checkpoint_participant
        install_server_participant(
            app,
            participant,
            num_workers=self.config.num_workers or 1,
            auth_token=settings.control_auth_token,
            lease_grace_seconds=settings.lease_grace_seconds,
            instance_name=self.config.name,
        )

    async def export_agent_sessions(
        self, session_keys: list[str], *, checkpoint_id: str
    ) -> dict[str, dict[str, JsonValue]]:
        """Return the state of every session in ``session_keys`` for checkpoint ``checkpoint_id``."""
        raise NotImplementedError

    async def restore_agent_sessions(self, sessions: list[RestoredAgentSession]) -> None:
        """Validate every session, then install all of them; never install a partial set."""
        raise NotImplementedError

    async def retire_agent_session(self, session_key: str) -> None:
        """Discard a session whose attempt was retired.

        The default releases the session with the agent's close hook, without a fence,
        so a restart-only agent's retire stops the sandbox a seed started.
        """
        async with self._locked_agent_session(session_key) as record:
            if record.state is None or record.close_response is not None:
                return
            if type(self)._close_agent_session_state is not SimpleResponsesAPIAgent._close_agent_session_state:
                if record.state.request.continuation is not None:
                    record.closing = True
                    await self._close_continuation_session(record)
                else:
                    await self._close_agent_session_state(record.state)
            record.state = None

    async def delete_external_state(self, kept: frozenset[str]) -> None:
        """Delete what exports of checkpoints outside ``kept`` kept outside Gym, such as snapshots of sandboxes the
        agent owns. The default keeps nothing outside Gym.

        Called after the controller published a checkpoint and pruned old ones, only in the ``exported`` mode;
        an empty ``kept`` means nothing will be restored again.

        - It holds the control lock: no prepare, commit, or restore runs meanwhile, and no checkpoint is open.
        - It is cancelled at the release request's deadline, and the controller releases again later,
          so it must tolerate state an earlier call already deleted and resume a deletion one left half done.
        - Admission stays open: activations keep running, so it must not touch what live sessions use.
        - With several workers every worker runs it, so deleting what another worker already deleted must not fail.
        - Keep by reference, not by age: keep whatever a checkpoint in ``kept`` refers to, and delete the rest.
        """

    def _seed_restarts(self, body: AgentSeedSessionRequest) -> bool:
        """Whether this agent cannot capture the session ``body`` seeds, so its episode starts over after a crash.

        An exported agent whose session state lives where no checkpoint reaches it, such as a sandbox it owns
        without a snapshot, says so here. The seed reply then carries the restart header,
        and the session is never exported nor waited for.
        It only adds restarts: whatever it returns, ``_seed_must_restart`` restarts a session the agent could
        not continue after a restore. The default adds none.
        """
        return False

    def _seed_must_restart(self, body: AgentSeedSessionRequest) -> bool:
        """Whether the session ``body`` seeds could not continue after a restore, whatever ``_seed_restarts`` says.

        - A session granted MCP tools, unless the agent declares ``rebinds_tool_accesses``: its MCP session token
          names the seeding attempt, and the Resources Server refuses it once a restore replaces that attempt.
        - A session lent a sandbox, unless the agent re-binds restored sessions: the replacement attempt seeds it
          with another sandbox, and the default ``_rebind_restored_agent_session_state`` refuses that seed.

        Deciding it at the seed, before the session exists, keeps every checkpoint from exporting it.
        """
        if body.sandbox_access is not None and not self._rebinds_restored_sessions():
            return True
        return not self.rebinds_tool_accesses and any(access.kind == "mcp" for access in body.tool_accesses)

    async def _rebind_restored_agent_session_state(
        self, state: AgentSessionState, body: AgentSeedSessionRequest
    ) -> AgentSessionState:
        """Re-bind a restored session to the seed of the attempt that continues it, and return its state.

        After a restore the environment server seeds the session again under the replacement attempt, with that
        attempt's sandbox access and tool grants, which differ from the restored request.
        An agent whose session borrows a sandbox overrides this to connect the new sandbox, and to take the new
        grants if it declares ``rebinds_tool_accesses``. The base sets ``state.request`` to ``body`` afterwards.
        The default refuses, as for any other seed that conflicts with the bound one.
        """
        raise AgentSessionConflictError("agent_session_id is already bound to another seed request")

    def effective_tool_accesses(self, request: AgentSeedSessionRequest) -> list[ToolAccess]:
        """Overlay episode-scoped tool access onto configured declarations by name."""
        accesses = {access.name: access for access in self.config.tool_accesses}
        accesses.update((access.name, access) for access in request.tool_accesses)
        return list(accesses.values())

    def run_token_routes(self) -> frozenset[str]:
        """The run, agent session and stop routes, which only the run's own servers and clients call (``SimpleServer``).

        ``/v1/responses`` and an agent's own routes are not among them: code in a sandbox may call them.
        """
        return super().run_token_routes() | {
            "/run",
            "/aggregate_metrics",
            "/v1/agent_sessions",
            "/v1/agent_sessions/close",
            "/v1/agent_sessions/capabilities",
            "/rollouts/{rollout_id}/stop",
        }

    def setup_webserver(self) -> FastAPI:
        app = FastAPI(lifespan=self._drain_sessions_on_shutdown)

        self.setup_session_middleware(app)
        self.setup_agent_checkpoint(app)

        agent_attributes = {"nemo.gym.server.name": self.config.name}
        responses = self._with_sandbox_oom_report(self.responses)

        @wraps(responses)
        async def checked_responses(*args: Any, **kwargs: Any) -> NeMoGymResponse:
            self._check_row_reasoning_effort(current_model_call_reasoning_effort())
            return await responses(*args, **kwargs)

        traced_responses = _agent_boundary(
            traced_endpoint(GymSpanGroup.AGENT, "gym.agent.responses", checked_responses, agent_attributes),
            app=app,
            operation="agent.responses",
        )
        app.post("/v1/responses")(traced_responses)
        # A self-call made with ``url_path_for_run`` lands on a prefixed twin.
        # ``responses`` recovers the rollout id from the path.
        # The same handler serves prefixed and unprefixed calls.
        # Only the training-tagged twin captures: the caller that built the path decided.
        app.post(f"/{ROLLOUT_PATH_PREFIX}/{{rollout_id}}/v1/responses")(_without_token_capture(traced_responses))
        app.post(f"/{ROLLOUT_PATH_PREFIX}/{{rollout_id}}/{TOKEN_CAPTURE_PATH_SEGMENT}/v1/responses")(traced_responses)

        # Traced *inside* rollout_context, not outside it. The span reads
        # `current_rollout_id()` when it starts, so wrapping the other way round would
        # start the span before the ContextVar is set and every rollout span would be
        # missing its `nemo.gym.rollout.id` — which is exactly what a first run on real
        # hardware showed.
        run = traced_rollout_endpoint(self.run, agent_attributes)

        @wraps(run)
        async def run_with_rollout_context(*args: Any, **kwargs: Any) -> BaseVerifyResponse:
            body = kwargs.get("body")
            if body is None:
                body = next((arg for arg in args if isinstance(arg, BaseRunRequest)), None)
            # The run's own rollout setting applies first, so its rollout id and model URLs follow it.
            with (
                skip_token_capture_context(skips_token_capture(body)),
                rollout_context(self.rollout_id_from_run(body)),
                model_sampling_context(self.model_sampling_segment_for_run(body)),
            ):
                return await run(*args, **kwargs)

        app.post("/run")(_agent_boundary(run_with_rollout_context, app=app, operation="agent.run", stage="agent"))
        app.post("/aggregate_metrics")(self.aggregate_metrics)
        app.post("/v1/agent_sessions")(
            _agent_boundary(self.seed_agent_session, app=app, operation="agent.seed_session", stage="seed")
        )
        app.post("/v1/agent_sessions/close")(self.close_agent_session)
        app.post("/rollouts/{rollout_id}/stop")(self.stop_rollout)
        app.get("/v1/agent_sessions/capabilities")(self.agent_session_capabilities)

        # Outermost, so the session and checkpoint middleware route an activation without its sampling segment.
        app.add_middleware(ModelSamplingContextMiddleware)
        return app

    @asynccontextmanager
    async def _drain_sessions_on_shutdown(self, app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            records = {
                session_id: record
                for session_id, record in list(self._session_records.items())
                if record.episode_id is not None and record.close_response is None
            }
            closes = {
                asyncio.create_task(self._close_agent_session_id(session_id, record.episode_id)): session_id
                for session_id, record in records.items()
            }
            owned = set(closes) | set(self._failed_seed_releases)
            try:
                if owned:
                    await asyncio.wait(owned, timeout=self.config.session_close_timeout_seconds)
            finally:
                # Continuation closes are shielded from their callers; cancel those children too.
                owned.update(self._failed_seed_releases)
                owned.update(record.close_task for record in records.values() if record.close_task is not None)
                for task in owned:
                    if not task.done() and not task.cancelling():
                        task.cancel()
                    # Consume failures even if an adapter suppresses cancellation and finishes later.
                    task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
                for task, session_id in closes.items():
                    if not task.done() or task.cancelled() or task.exception() is not None:
                        LOG.error("Agent session %s cleanup unconfirmed at shutdown", session_id)
                # Let cooperative cancellation settle without extending the drain with an unbounded gather.
                await asyncio.sleep(0)

    async def agent_session_capabilities(self) -> AgentSessionCapabilitiesResponse:
        """Declare the session capabilities a seed would confirm, without seeding: the task-tool context and the
        multi-turn continuation this adapter supports (``None`` for one-activation adapters and for agents that
        implement no sessions at all)."""
        return AgentSessionCapabilitiesResponse(
            supports_task_tool_context=self.supports_task_tool_context(),
            continuation=self._agent_continuation_capabilities(),
        )

    async def seed_agent_session(
        self,
        request: Request,
        body: AgentSeedSessionRequest,
        response: Response = None,
    ) -> AgentSeedSessionResponse:
        """Seed once per caller ID; identical retries reuse the same harness state."""
        if type(self)._seed_agent_session_state is SimpleResponsesAPIAgent._seed_agent_session_state:
            error = AgentSeedRejectedError("This agent does not implement episode sessions")
            _log_seed_refusal(body.agent_session_id, error)
            raise error
        try:
            self.parse_agent_context(body)
        except AgentSeedRejectedError as error:
            _log_seed_refusal(body.agent_session_id, error)
            raise
        restarts = self._restart_only is not None or (
            self._checkpoint_participant is not None and (self._seed_restarts(body) or self._seed_must_restart(body))
        )
        if restarts and response is not None:
            # This agent cannot capture the session, so the episode that seeds it starts over after a crash.
            response.headers[CHECKPOINT_RESTART_HEADER] = "1"
        capabilities = self._agent_continuation_capabilities() if body.continuation is not None else None
        if body.continuation is not None:
            if capabilities is None or capabilities.mode != body.continuation.mode:
                raise HTTPException(422, "Agent does not support the required multi-turn continuation mode")
            missing = set(body.continuation.observations) - set(capabilities.observations)
            if missing:
                raise HTTPException(422, f"Agent lacks required continuation observations: {sorted(missing)}")
        current = self._agent_session_id_from_request(request)
        if current is not None and current != body.agent_session_id:
            raise AgentSessionConflictError("agent_session_id does not match the session cookie")
        participant = self._checkpoint_participant
        # With checkpointing, a seed waits out an open checkpoint and is refused for a retired attempt.
        # One in progress holds up prepare, and a retire waits for it.
        seeding = participant or self._restart_only
        async with (
            seeding.seeding(body.agent_session_id, body.episode_id) if seeding else nullcontext(),
            self._locked_agent_session(body.agent_session_id) as record,
        ):
            if record.close_response is not None:
                raise AgentSessionConflictError("Agent session is already closed")
            if record.closing:
                raise AgentSessionConflictError("Agent session is closing")
            if record.state is None:
                if current is not None:
                    raise AgentSessionConflictError("Agent session cookie names a session that is no longer available")
                record.episode_id = body.episode_id
                # Before setup, so a stop that arrives during it reaches this worker's seeding record.
                self._acquire_rollout_ownership(body.episode_id)
                try:
                    record.state = await self._seed_agent_session_state(body.model_copy(deep=True))
                except AgentSessionSetupError as error:
                    record.state = error.state
                    self._keep_failed_seed(body.agent_session_id, record)
                    # Raise the setup error itself with its own cause; only the wrapper's context is hidden.
                    setup_error = error.error
                    setup_error.__suppress_context__ = True
                    raise setup_error
                except AgentSeedRejectedError as error:
                    _log_seed_refusal(body.agent_session_id, error)
                    raise
                try:
                    if participant is not None:
                        participant.open_session(body.agent_session_id, body.episode_id, seed=True, restart=restarts)
                    elif self._restart_only is not None:
                        self._restart_only.open_session(body.agent_session_id, body.episode_id)
                except Exception:
                    # Nothing tracks the session, so undo the seed: release its state now,
                    # so the lock's exit drops the record and, with several workers, this worker's ownership.
                    await self._undo_seed(body.agent_session_id, record)
                    raise
                if record.stop_requested and (session := self._rollout_sandbox_session(record.state)) is not None:
                    await session.expire(
                        timeout=ROLLOUT_STOP_TIMEOUT_SECONDS,
                        reason=record.stop_reason,
                        completed=record.stop_completed,
                    )
            elif record.state.request != body or (record.restored and self._rebinds_restored_sessions()):
                # An agent that re-binds restored sessions does so even for an unchanged seed:
                # its restore installed the session without a connection to the sandbox the seed names.
                if not self._rebinds(record, body):
                    raise AgentSessionConflictError("agent_session_id is already bound to another seed request")
                record.state = await self._rebind_restored_agent_session_state(
                    record.state, body.model_copy(deep=True)
                )
                record.state.request = body.model_copy(deep=True)
                record.restored = False
            if participant is not None and self.rebinds_tool_accesses and response is not None:
                response.headers[CHECKPOINT_REBINDS_TOOL_ACCESSES_HEADER] = "1"
            if response is not None and body.sandbox_access is None:
                session = self._find_sandbox_session(record.state)
                if session is not None and session.owns_sandbox:
                    sandbox = session.sandbox
                    if (
                        isinstance(sandbox, AsyncSandbox)
                        and not session.sandbox_stopped
                        and sandbox.sandbox_id
                        and builtin_provider_name(sandbox.provider) not in (None, "local")
                    ):
                        response.headers[AGENT_OWNED_SANDBOX_ID_HEADER] = quote(sandbox.sandbox_id, safe="")
            request.session[AGENT_SESSION_COOKIE_KEY] = body.agent_session_id
            return AgentSeedSessionResponse(
                agent_session_id=body.agent_session_id,
                capabilities=capabilities,
                supports_task_tool_context=self.supports_task_tool_context(),
            )

    async def close_agent_session(
        self,
        request: Request,
        body: AgentCloseSessionRequest,
    ) -> AgentCloseSessionResponse:
        """Fence the session and keep the close's saved reply, observations included, for the close retry window.

        Failed release keeps state for retry. Closing an unknown ID prevents a delayed seed
        within the same window. No timer cancels active sessions: the environment server that drives the episode
        and the sandbox provider retain responsibility for normal and crash cleanup.
        """
        if type(self)._close_agent_session_state is SimpleResponsesAPIAgent._close_agent_session_state:
            raise NotImplementedError("This agent does not implement episode sessions")
        current = self._agent_session_id_from_request(request)
        if current is not None and current != body.agent_session_id:
            raise AgentSessionConflictError("agent_session_id does not match the session cookie")
        result, fenced = await self._close_agent_session_id(body.agent_session_id, body.episode_id, current=current)
        if fenced:
            # A stale /responses request must not fall back to the non-session path.
            request.session[AGENT_SESSION_COOKIE_KEY] = body.agent_session_id
        return result

    async def _close_agent_session_id(
        self, session_id: str, episode_id: EpisodeId, *, current: str | None = None
    ) -> tuple[AgentCloseSessionResponse, bool]:
        # A caller may already be handling cancellation while running its final cleanup.
        task = asyncio.current_task()
        cancellations_at_entry = task.cancelling()
        async with self._locked_agent_session(session_id) as record:
            if record.episode_id is not None and record.episode_id != episode_id:
                raise AgentSessionConflictError("episode_id does not match the seeded agent session")
            if record.close_response is not None:
                return record.close_response.model_copy(deep=True), False
            if record.state is None:
                if current is not None:
                    raise AgentSessionConflictError("Agent session is no longer available")
                result = AgentCloseSessionResponse(agent_session_id=session_id)
            else:
                result = await self._close_session_state(session_id, record)
            if task.cancelling() > cancellations_at_entry:
                raise asyncio.CancelledError
            record.state = None
            record.episode_id = episode_id
            record.close_response = result.model_copy(deep=True)
            record.expires_at = monotonic() + self.config.session_close_retry_window_seconds
            self._failed_seed_records.pop(session_id, None)
            self._fenced_session_records[session_id] = record
            self._release_rollout_ownership(record)
            return result, True

    async def _close_session_state(
        self, agent_session_id: str, record: _AgentSessionRecord
    ) -> AgentCloseSessionResponse:
        """Stop the session's activation, then release its state with the close hook.

        A close cancelled while it stops the activation leaves the hook to its retry, so the hook runs once.
        A retire can release the session while the close awaits.
        The close then stops there and leaves the session to the retire.
        """
        participant = self._checkpoint_participant
        if participant is not None and not record.closing:
            # The close waits out an open checkpoint, as a seed does, and only then marks the session closing.
            # The commit then exports the session as it was before the close,
            # which is where the environment server's checkpoint continues it.
            # A close that waited after marking the session would hold up prepare instead.
            await participant.wait_open()
            self._require_current_session(agent_session_id, record)
        record.closing = True
        if participant is not None and not await participant.close_session(agent_session_id):
            raise StaleAttemptError(f"agent session {agent_session_id!r} was retired while it closed")
        self._require_current_session(agent_session_id, record)
        sandbox_session = self._rollout_sandbox_session(record.state)
        if record.state.request.continuation is None:
            result = await self._close_agent_session_state(record.state)
        else:
            result = await self._close_continuation_session(record)
        self._require_current_session(agent_session_id, record)
        # A run a stop ended as completed closes as completed (report_completed_rollout_stop), as it answered.
        if getattr(sandbox_session, "expired", False) and getattr(sandbox_session, "expire_completed", False):
            result = report_completed_rollout_stop(result)
        # A run whose reply reported its sandbox killed at its memory limit closes with that reply's observation.
        if record.oom_response is not None:
            result = report_sandbox_oom_close(
                result,
                SandboxObservation.model_validate_json(record.oom_response.metadata[NG_AGENT_SANDBOX_OBSERVATION_KEY]),
            )
        if self._restart_only is not None and record.episode_id is not None:
            self._restart_only.close_session(agent_session_id, record.episode_id)
        return result

    async def _close_continuation_session(self, record: _AgentSessionRecord) -> AgentCloseSessionResponse:
        if record.close_task is None or (
            record.close_task.done() and (record.close_task.cancelled() or record.close_task.exception() is not None)
        ):
            record.close_task = asyncio.create_task(self._close_agent_session_record(record))
            record.close_task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return await asyncio.shield(record.close_task)

    def _rebinds_restored_sessions(self) -> bool:
        """Whether this agent re-binds restored sessions, by overriding ``_rebind_restored_agent_session_state``."""
        return (
            type(self)._rebind_restored_agent_session_state
            is not SimpleResponsesAPIAgent._rebind_restored_agent_session_state
        )

    def _rebinds(self, record: _AgentSessionRecord, body: AgentSeedSessionRequest) -> bool:
        """Whether ``body`` is the replacement attempt's seed of a restored session that nothing has used yet."""
        participant = self._checkpoint_participant
        state = record.state
        return (
            participant is not None
            and record.restored
            and participant.restored_episode(body.agent_session_id) == body.episode_id
            and state.request.task_id == body.task_id
            and state.request.continuation == body.continuation
        )

    def _require_current_session(self, agent_session_id: str, record: _AgentSessionRecord) -> None:
        if self._session_records.get(agent_session_id) is not record:
            raise StaleAttemptError(f"agent session {agent_session_id!r} was retired while it closed")

    def _activation_index(self, request: Request) -> Optional[int]:
        """Read the existing 1-based header for checkpointed or multi-turn continuation sessions."""
        session_id = self._agent_session_id_from_request(request)
        state = self._session_state(session_id) if session_id is not None else None
        continuation = state is not None and state.request.continuation is not None
        if self._checkpoint_participant is None and not continuation:
            return None
        raw = request.headers.get(AGENT_ACTIVATION_HEADER)
        if raw is None:
            return None
        try:
            index = int(raw)
        except ValueError:
            index = 0
        if index < 1:
            raise ActivationOutOfOrderError(f"{AGENT_ACTIVATION_HEADER} must be a positive integer, got {raw!r}")
        return index

    def _session_state(self, agent_session_id: str) -> Optional[AgentSessionState]:
        """The open state of a session, or ``None``; checkpoint hooks export it."""
        record = self._session_records.get(agent_session_id)
        return record.state if record is not None and not record.closing else None

    def _install_restored_session(self, agent_session_id: str, state: AgentSessionState) -> None:
        """Install a session restored from a checkpoint, as its replacement attempt's seed would have."""
        self._session_records[agent_session_id] = _AgentSessionRecord(
            state=state, episode_id=state.request.episode_id, restored=True
        )
        self._acquire_rollout_ownership(state.request.episode_id)

    def _release_retired_session(self, agent_session_id: str) -> None:
        """Release a retired session that has no fence: its episode's close then finds nothing to release."""
        record = self._session_records.get(agent_session_id)
        if record is not None and record.close_response is None:
            self._session_records.pop(agent_session_id, None)
            self._release_agent_session_ownership(agent_session_id)
            self._release_rollout_ownership(record)

    def _agent_continuation_capabilities(self) -> AgentContinuationCapabilities | None:
        """Opt into multi-turn continuation; existing one-activation adapters stay unchanged."""
        return None

    async def activate_agent_session(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> NeMoGymResponse:
        """Run or replay one header-indexed delta in a seeded harness session."""
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("Activation requires the seeded agent session cookie")
        async with self._locked_agent_session(session_id) as record:
            state = self._require_agent_session(session_id)
            if state.request.continuation is None:
                raise HTTPException(422, "Session was not seeded for multi-turn continuation")
            rollout_id = request.path_params.get("rollout_id")
            if rollout_id is not None and rollout_id != state.request.episode_id.capture_key:
                raise AgentSessionConflictError("Activation rollout does not match the seeded session")
            try:
                index = self._activation_index(request)
            except ActivationOutOfOrderError as error:
                raise AgentSessionConflictError(str(error)) from error
            if index is None:
                raise HTTPException(422, f"Multi-turn continuation requires {AGENT_ACTIVATION_HEADER}")
            params = body.model_copy(deep=True)
            # Reject malformed inputs before binding an activation index, including on retries.
            self._validate_agent_activation(state, params)

        try:
            return await record.activations.execute(
                index=index,
                request=params,
                operation=lambda: self._activate_agent_session_state(state, params, activation_id=index),
            )
        except ActivationConflictError as error:
            raise AgentSessionConflictError(str(error)) from error

    def _validate_agent_activation(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> None:
        """Validate a delta without mutating the session or consuming its index."""
        raise NotImplementedError("This agent does not implement multi-turn continuation")

    async def _activate_agent_session_state(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming, *, activation_id: int
    ) -> NeMoGymResponse:
        """Run one input delta with the retained harness session and sandbox."""
        raise NotImplementedError("This agent does not implement multi-turn continuation")

    def _continuation_close_timeout(self) -> float:
        """Return the adapter's configured bound for stopping an active continuation."""
        raise NotImplementedError("This agent does not implement multi-turn continuation")

    async def _close_agent_session_record(self, record: _AgentSessionRecord) -> AgentCloseSessionResponse:
        await record.activations.close(timeout=self._continuation_close_timeout())
        assert record.state is not None
        # The adapter may release a borrowed connection after a final negative
        # termination receipt. Preserve that receipt; release errors still raise.
        return await self._close_agent_session_state(record.state)

    def parse_agent_context(self, request: AgentSeedSessionRequest) -> BaseModel | None:
        """The seed's agent context as ``agent_context_model``, or None for an agent that declares no model.

        Raise AgentSeedRejectedError when the seed carries a key the model does not declare, misses a required one,
        or carries a value of the wrong type, and when an agent without a model is sent any context. The seed then
        answers a terminal 422, so an episode never runs without task data it was given.
        """
        fields = request.agent_context.fields() if request.agent_context is not None else {}
        model = type(self).agent_context_model
        if model is None:
            if fields:
                raise AgentSeedRejectedError(f"This agent does not accept agent_context; it was sent {sorted(fields)}")
            return None
        if unknown := sorted(fields.keys() - model.model_fields.keys()):
            raise AgentSeedRejectedError(f"This agent does not accept agent_context keys {unknown}")
        context = request.agent_context
        for name in fields:
            annotation = model.model_fields[name].annotation
            variants = get_args(annotation) if get_origin(annotation) in (Union, UnionType) else (annotation,)
            variants = tuple(variant for variant in variants if variant is not type(None))
            artifact_variants = tuple(
                isinstance(variant, type) and issubclass(variant, AgentContextArtifact) for variant in variants
            )
            is_artifact = any(artifact_variants)
            if is_artifact and not all(artifact_variants):
                raise AgentSeedRejectedError(
                    f"agent_context field {name!r} cannot mix artifact and value types; declare separate fields"
                )
            if is_artifact != (name in context.artifacts):
                channel = "artifacts" if is_artifact else "values"
                raise AgentSeedRejectedError(f"agent_context field {name!r} must be supplied through {channel}")
        try:
            # Any fields and custom validators can retain or mutate input objects. Keep the saved seed unchanged.
            return model.model_validate(deepcopy(fields))
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}" for problem in error.errors()
            )
            raise AgentSeedRejectedError(f"agent_context does not satisfy {model.__name__}: {problems}") from None

    def supports_task_tool_context(self) -> bool:
        """Whether this harness uses the task's own tool declarations.

        Harbor tasks declare ``[[environment.mcp_servers]]`` and ``skills_dir``. A harness that drives them
        from inside the sandbox answers True, and the seed response carries the answer to the environment
        server, which refuses such a task to a harness that would run it without its tools.
        """
        return False

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
        """Validate grants and initialize harness state.

        Raise AgentSeedRejectedError for a seed this agent cannot serve, such as a sandbox or a required grant it
        does not support: the seed answers a terminal 422 and binds nothing. An HTTPException keeps its explicit status;
        any other, unexpected exception answers 500, which an Environment Server retries as transient.
        If setup fails and cleanup cannot finish, raise AgentSessionSetupError with the
        partial state and original error. The base retains it for close, never activation.
        """
        raise NotImplementedError("This agent does not implement episode sessions")

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        """Release harness state, or raise without losing the handle needed for another close."""
        raise NotImplementedError("This agent does not implement episode sessions")

    def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession | None:
        """The sandbox session that runs ``state``'s harness; an agent returns it to support rollout stops."""
        return None

    def _find_sandbox_session(self, state: AgentSessionState) -> SandboxSession | None:
        """The sandbox session that runs ``state``'s harness, or None when the base finds none.

        It is the session the agent returns for rollout stops. Otherwise it is ``state.session``, when the agent's
        class declares ``calls_model_from_sandbox`` and that attribute holds a ``SandboxSession``.

        The seed reads it to name a sandbox that the agent owns in its reply (``AGENT_OWNED_SANDBOX_ID_HEADER``),
        and the base looks in it for an OOM kill of the sandbox (``report_agent_sandbox_oom``). Rollout stops read
        ``_rollout_sandbox_session`` alone.
        """
        session = self._rollout_sandbox_session(state)
        if session is None and self.calls_model_from_sandbox:
            # BrowseComp and other sandbox harnesses keep this controller on their seeded state
            # without implementing rollout stops. Its live provider handle also identifies their sandbox.
            session = getattr(state, "session", None)
        return session if isinstance(session, SandboxSession) else None

    async def stop_rollout(self, rollout_id: str, body: RolloutStopRequest | None = None) -> RolloutStopResponse:
        """End a rollout's harness as at its time limit, so the episode is verified and graded as a timeout.

        For a caller that enforces its own budget (agent time, tokens, cost) or an operator's cancel. With
        ``completed`` the run's task has ended, and the run answers as completed (``report_rollout_stop``).
        ``rollout_id`` is the id in ``/ng-rollout/<id>``. A stop that arrives while the session is still
        seeding takes effect when the harness would launch. With several workers, the request reaches the
        worker running the rollout without the session cookie (see nemo_gym.server_runtime.request_handling.session_routing).
        """
        if type(self)._rollout_sandbox_session is SimpleResponsesAPIAgent._rollout_sandbox_session:
            raise HTTPException(501, "This agent cannot stop a rollout")
        record = self._open_rollout_record(rollout_id)
        if record is None:
            raise HTTPException(404, f"No open agent session runs rollout {rollout_id}")
        reason = body.reason if body else None
        completed = bool(body and body.completed)
        if record.state is None:
            stopped = not record.stop_requested
            if stopped:
                record.stop_requested, record.stop_reason, record.stop_completed = True, reason, completed
        else:
            session = self._rollout_sandbox_session(record.state)
            try:
                stopped = session is not None and await session.expire(
                    timeout=ROLLOUT_STOP_TIMEOUT_SECONDS, reason=reason, completed=completed
                )
            except ExpiryUnsupportedError as error:
                raise HTTPException(501, f"Cannot stop rollout {rollout_id}: {error}") from error
            except RuntimeError as error:
                raise HTTPException(502, f"Could not stop rollout {rollout_id}: {error}") from error
        LOG.info("Rollout %s stop (stopped=%s, reason=%s, completed=%s)", rollout_id, stopped, reason, completed)
        return RolloutStopResponse(rollout_id=rollout_id, stopped=stopped)

    def _capture_correlation_enabled(self) -> bool:
        """Return whether this agent needs rollout correlation.

        Evaluation uses ``/ng-rollout/<id>/...`` for every agent.
        Training capture uses ``/ng-rollout/<id>/training-token-capture/...``.
        ``rollout_correlation`` adds the prefix without any capture, e.g. so a model server can route by rollout.
        Training capture requires ``token_id_capture.enabled``.
        It also requires the static agent flag or run-level ``all_agents``.
        A rollout that skips capture keeps its correlation and drops only the training tag.
        Partial-rollout checkpointing also needs it for this agent.
        Missing global configuration disables correlation.
        """
        return (
            self._model_call_capture_enabled()
            or self._rollout_correlation_enabled()
            or self._token_id_capture_configured()
            # Checkpointing keys a legacy /run by its rollout, so its self-dispatch must carry the rollout.
            or self._checkpoint_participant is not None
            or self._restart_only is not None
        )

    def _model_call_capture_enabled(self) -> bool:
        """Whether evaluation model-call observability is enabled."""
        global_config = getattr(self.server_client, "global_config_dict", None)
        if not isinstance(global_config, Mapping):
            return False
        return bool(global_config.get(OBSERVABILITY_ENABLED_KEY_NAME, False))

    def _rollout_correlation_enabled(self) -> bool:
        """Whether the run asked for rollout prefixes without capture."""
        global_config = getattr(self.server_client, "global_config_dict", None)
        if not isinstance(global_config, Mapping):
            return False
        return bool(global_config.get(ROLLOUT_CORRELATION_KEY_NAME, False))

    def _token_id_capture_enabled(self) -> bool:
        """Whether this agent captures training tokens for the request it is handling.

        The agent must opt in (or the run sets ``all_agents``), and the request's rollout must not skip capture:
        a ``/run`` with ``_ng_skip_token_capture: true``, or an activation on a rollout path without the training tag.
        """
        return not current_rollout_skips_token_capture() and self._token_id_capture_configured()

    def _token_id_capture_configured(self) -> bool:
        """Whether the run's configuration has this agent capture training tokens, whatever the request."""
        global_config = getattr(self.server_client, "global_config_dict", None)
        if not isinstance(global_config, Mapping):
            return False
        block = global_config.get(TOKEN_CAPTURE_BLOCK) or {}
        if not isinstance(block, Mapping) or not block.get("enabled", False):
            return False
        return bool(block.get("all_agents", False)) or bool(
            getattr(getattr(self, "config", None), "token_id_capture", False)
        )

    def rollout_id_from_run(self, body: Any) -> Optional[str]:
        """Return the capture id for a run request.

        Return ``None`` when capture is disabled.
        Return ``None`` when the body has no usable identity.
        """
        if not self._capture_correlation_enabled():
            return None
        return maybe_rollout_id_from_run_body(body)

    def _check_row_reasoning_effort(self, effort: str | None) -> None:
        if effort is not None and not type(self).__dict__.get("supports_row_reasoning_effort", False):
            raise HTTPException(
                409,
                f"{type(self).__name__} does not support per-row reasoning_effort. "
                "Omit the row effort or use an agent that supports it.",
            )

    def model_sampling_segment_for_run(self, body: Any, *, trained: bool = True) -> Optional[str]:
        """Return the sampling segment for a run's model calls: the run's own values, else the current request's.

        A run carries values when a training framework trains this agent (``nemo_gym.core.model_call_sampling``).
        A role the agent runs that the framework does not train (``trained=False``), such as a simulated user or a
        judge, gets ``null`` wherever the run carries a segment, so it keeps its own sampling.
        """
        sampling = model_sampling_from_run_body(body)
        if trained:
            self._check_row_reasoning_effort(
                sampling.reasoning_effort if sampling is not None else current_model_call_reasoning_effort()
            )
        segment = encode_model_sampling(sampling) if sampling is not None else current_model_sampling_segment()
        return segment if trained or segment is None else MODEL_SAMPLING_NULL

    def url_path_for_run(self, url_path: str, body: Any, *, trained: bool = True) -> str:
        """Apply this run's capture path and sampling segment to a downstream URL path.

        Evaluation uses ``/ng-rollout/<id>/...``.
        Training capture uses ``/ng-rollout/<id>/training-token-capture/...``, unless the run's rollout skips capture
        with ``_ng_skip_token_capture: true``.
        A run with sampling values adds ``/ng-sampling/<values>`` after the rollout prefix, or ``null`` for a role the
        framework does not train (``trained=False``).
        Calls without a rollout id or values remain unchanged.
        """
        return (
            f"{rollout_path_prefix(self.rollout_id_from_run(body), token_capture=self._run_captures(body))}"
            f"{model_sampling_path_segment(self.model_sampling_segment_for_run(body, trained=trained))}"
            f"{url_path}"
        )

    def base_url_for_run(self, base_url: str, body: Any, *, trained: bool = True) -> str:
        """Apply this run's capture path and sampling segment to a model-server root URL.

        Append the API-version suffix after this method returns. While traces export, the URL also
        names this run's current span, so the model server parents calls that arrive without a
        ``traceparent`` header (a harness in a sandbox) to it. A role the framework does not train
        (``trained=False``) gets ``null`` instead of the run's values.
        """
        return apply_rollout_prefix(
            base_url,
            self.rollout_id_from_run(body),
            token_capture=self._run_captures(body),
            model_sampling=self.model_sampling_segment_for_run(body, trained=trained),
        )

    def _run_captures(self, body: Any) -> bool:
        """Whether a run's model calls carry the training tag.

        The run's own ``_ng_skip_token_capture`` applies even for an agent whose ``/run`` route does not set the
        rollout's capture context.
        """
        return self._token_id_capture_enabled() and not skips_token_capture(body)

    def url_path_for_request(self, url_path: str, request: Optional[Request]) -> str:
        """Carry an inbound capture path and sampling segment onto a downstream URL path.

        Prefixed self-calls expose the rollout id as a path parameter.
        Training-capture requests preserve their dedicated path segment.
        A request that arrived with a sampling segment passes it on after the rollout prefix.
        Unprefixed requests remain unchanged.
        """
        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        request_path = getattr(getattr(request, "url", None), "path", "")
        token_capture = f"/{TOKEN_CAPTURE_PATH_SEGMENT}/" in request_path
        return (
            f"{rollout_path_prefix(rollout_id, token_capture=token_capture)}"
            f"{model_sampling_path_segment(current_model_sampling_segment())}"
            f"{url_path}"
        )

    def resolve_model_base_url(
        self,
        model_server_name: str,
        rollout_id: Optional[str] = None,
        *,
        trace_context: bool = True,
        trained: bool = True,
    ) -> str:
        """Resolve a model-server URL with an optional rollout prefix (and trace context and sampling segment, as
        ``base_url_for_run``).

        Pass ``trace_context=False`` for a URL that a client cached across rollouts will keep using, and
        ``trained=False`` for a role the training framework does not train, which keeps its own sampling.
        """
        server_config = get_first_server_config_dict(self.server_client.global_config_dict, model_server_name)
        base_url = self.server_client._build_server_base_url(server_config)
        untrained = not trained and trace_context and current_model_sampling_segment() is not None
        prefixed = apply_rollout_prefix(
            base_url,
            rollout_id,
            token_capture=self._token_id_capture_enabled(),
            trace_context=trace_context,
            model_sampling=MODEL_SAMPLING_NULL if untrained else None,
        )
        return f"{prefixed}/v1"

    def model_endpoint(
        self,
        *,
        model_server: ModelServerRef | None,
        rollout_id: Optional[str] = None,
        base_url: Optional[str] = None,
        session_endpoint: ModelEndpoint | None = None,
    ) -> ModelEndpoint:
        """Choose the endpoint for a harness's model calls.

        In order: ``session_endpoint``, an endpoint the episode's session supplies (for example a component
        that records model calls from inside the task sandbox); the Gym model server, with this rollout's
        capture prefix; the agent's configured ``base_url``, used verbatim because it has no prefix routing.
        """
        if session_endpoint is not None:
            return session_endpoint
        if model_server is not None:
            return ModelEndpoint(base_url=self.resolve_model_base_url(model_server.name, rollout_id))
        if base_url:
            return ModelEndpoint(base_url=base_url)
        raise ValueError("No model endpoint: configure model_server or a model base URL")

    # TODO: right now there is no validation on the TypedDict NeMoGymResponseCreateParamsNonStreaming
    # We should explicitly add validation at this server level or we should explicitly not validate so that there is flexibility in this API.
    @abstractmethod
    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        pass

    async def run(self, body: BaseRunRequest = Body()) -> BaseVerifyResponse:
        """Run a whole episode in the agent, including the resources server's ``seed_session`` and ``verify``.

        Deprecated: rollout collection reaches an agent's own ``/run`` only through the ``legacy_agent`` environment
        server. Agents implement agent sessions (``/v1/agent_sessions``) and need not override ``run()``, so that an
        environment server drives the episode. To customize how an episode runs, implement an environment server on
        ``BaseEnvironmentServer`` instead of overriding ``run()``.

        The default answers 422, not a 5xx: environment servers and rollout recovery retry every 5xx, and a missing
        ``/run`` does not go away on retry.
        """
        raise HTTPException(
            422,
            f"{type(self).__name__} does not implement /run; "
            "drive it through agent sessions from an environment server",
        )

    _cookie_values = staticmethod(cookie_values)

    @staticmethod
    def _seed_header_session_id(seed_response: Any) -> str | None:
        headers = getattr(seed_response, "headers", None)
        if not isinstance(headers, Mapping):
            return None
        session_id = seed_resources_session_id(headers)
        if session_id is not None:
            return session_id
        for key, value in headers.items():
            if (
                isinstance(key, str)
                and key.lower() == CHECKPOINT_RESOURCES_SESSION_ID_HEADER
                and isinstance(value, str)
                and value
            ):
                return unquote(value)
        return None

    @classmethod
    def _resources_session_id_from_seed_sync(
        cls,
        seed_response: Any,
        *,
        seed_json: Any = None,
        cookies: Mapping[str, str] | None = None,
    ) -> str | None:
        """Synchronously resolve the resources session ID from seed headers, decoded JSON, or session cookie."""
        if session_id := cls._seed_header_session_id(seed_response):
            return session_id
        if isinstance(seed_json, Mapping):
            session_id = seed_json.get("resources_session_id")
            if isinstance(session_id, str) and session_id:
                return session_id
        seed_cookies = cookie_values(cookies if cookies is not None else getattr(seed_response, "cookies", None))
        return _session_id_from_cookies(seed_cookies)

    @classmethod
    async def resources_session_id_from_seed(
        cls,
        seed_response: Any,
        *,
        seed_json: Any = None,
        cookies: Mapping[str, str] | None = None,
    ) -> str | None:
        """Resolve the resources session ID bound to a `/seed_session` reply.

        Checks the checkpoint resources-session header, the JSON body's ``resources_session_id`` (reading the
        response body if ``seed_json`` was not already decoded), and the Starlette session cookie payload.
        """
        if session_id := cls._seed_header_session_id(seed_response):
            return session_id
        if seed_json is None:
            read = getattr(seed_response, "read", None)
            if callable(read):
                try:
                    raw = read()
                    if inspect.isawaitable(raw):
                        raw = await raw
                    if isinstance(raw, (bytes, bytearray)) and raw:
                        seed_json = json.loads(raw)
                except Exception:
                    seed_json = None
        return cls._resources_session_id_from_seed_sync(seed_response, seed_json=seed_json, cookies=cookies)

    async def close_resources_session_for_run(
        self,
        *,
        resources_server_name: str,
        body: Any,
        cookies: Any,
        resources_session_id: str | None = None,
        fallback_rollout_id: str | None = None,
        extra_post_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Close the resources session a `/run` seeded without masking the run's result, error, or cancellation.

        The close request carries the seeded session's ID and cookies, runs shielded from enclosing cancellation
        within ``session_close_timeout_seconds``, and logs any close failure cleanly.
        """
        rollout_id = self.rollout_id_from_run(body) or maybe_rollout_id_from_run_body(body) or fallback_rollout_id
        try:
            episode_id = (
                EpisodeId.from_capture_key(rollout_id) if rollout_id else EpisodeId(rollout_id=f"run-{uuid4().hex}")
            )
        except ValidationError:
            episode_id = EpisodeId(rollout_id=f"run-{uuid4().hex}")
        cookie_map = cookie_values(cookies)
        resolved_session_id = (
            resources_session_id
            or _session_id_from_cookies(cookie_map)
            or f"{_LEGACY_RUN_SESSION_PREFIX}{episode_id.capture_key}"
        )
        post_kwargs: dict[str, Any] = {
            "server_name": resources_server_name,
            "url_path": "/close_session",
            "json": ResourcesCloseSessionRequest(
                resources_session_id=resolved_session_id,
                episode_id=episode_id,
            ).model_dump(mode="json"),
            "cookies": cookie_map,
        }
        if extra_post_kwargs:
            post_kwargs.update(extra_post_kwargs)

        async def _close() -> None:
            with CancelScope(shield=True):
                try:
                    async with asyncio.timeout(self.config.session_close_timeout_seconds):
                        close_response = await self.server_client.post(**post_kwargs)
                        await raise_for_status(close_response)
                except Exception:
                    LOG.warning("could not close the resources session of %s", episode_id.capture_key, exc_info=True)

        cancelled: asyncio.CancelledError | None = None
        with CancelScope(shield=True):
            cleanup_task = asyncio.create_task(_close())
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError as exc:
                    cancelled = exc
        if cancelled is not None:
            raise cancelled

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Default: same RewardProfiler aggregation as resources server. Override to proxy."""
        if self.config.skip_verification:
            warn(
                "Skipping aggregate metrics because skip_verification=True; "
                "use disable_aggregation=True to avoid writing aggregate metric files.",
                RuntimeWarning,
                stacklevel=2,
            )
            return AggregateMetrics()

        return compute_aggregate_metrics(
            body.verify_responses,
            compute_metrics_fn=self.compute_metrics,
            get_key_metrics_fn=self.get_key_metrics,
            compute_repeat_metrics_fn=self.compute_repeat_metrics,
        )

    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Override to classify native failures; the environment decides grading and retry eligibility."""
        return AgentOutcome(failure_kind="unknown")

    def report_outcome(self, response: NeMoGymResponse, native_result: Mapping[str, Any]) -> NeMoGymResponse:
        """Attach validated evidence through the existing string-valued response metadata.

        A failed response reports its cause. An incomplete response reports only the limit that ended the run
        (``LIMIT_FAILURE_KINDS``), so a reader of the results finds it in the same place whether the harness calls
        such a run incomplete or failed.

        On a run that sets ``forward_configuration_refusals`` (a task-folder run of a harness that reports such a
        refusal), an HTTP 400 whose message says the run's own settings are invalid, such as an output limit above the
        model's cap, is reported as ``model_request_rejected`` (see ``reject_configuration_refusal``). When the reply
        carries the Model Server's ``failure_report``, the rejection is selected there too, caused by that 400.
        """
        if response.status not in ("failed", "incomplete"):
            return response
        outcome = AgentOutcome.model_validate(self.classify_outcome(native_result))
        if response.status == "incomplete":
            # An incomplete response names only the limit that ended the run; any other cause belongs to a failure.
            if outcome.failure_kind not in LIMIT_FAILURE_KINDS:
                return response
            return response.model_copy(
                update={
                    "metadata": {
                        **(response.metadata or {}),
                        AGENT_OUTCOME_METADATA_KEY: outcome.model_dump_json(exclude_none=True),
                    }
                }
            )
        update: dict[str, Any] = {}
        if self._configuration_refusals_forwarded():
            # ``model_copy(update=...)`` keeps an ``error`` given as a dict unvalidated.
            error = response.error
            message = error.get("message") if isinstance(error, Mapping) else getattr(error, "message", None)
            outcome = reject_configuration_refusal(outcome, error_message=message or "")
            report = (response.model_extra or {}).get("failure_report")
            if outcome.failure_kind == MODEL_REQUEST_REJECTED and report is not None:
                # A malformed report stays as it is: the Environment Server fails it closed.
                try:
                    parsed = FailureReport.model_validate(report)
                except ValidationError:
                    parsed = None
                rejected = report_rejected_request(parsed) if parsed is not None else None
                if rejected is not None and rejected is not parsed:
                    update["failure_report"] = rejected.model_dump(mode="json")
        update["metadata"] = {
            **(response.metadata or {}),
            AGENT_OUTCOME_METADATA_KEY: outcome.model_dump_json(exclude_none=True),
        }
        return response.model_copy(update=update)

    def _configuration_refusals_forwarded(self) -> bool:
        """Whether the run reports a refusal of its own settings as a rejected request (``report_outcome``)."""
        global_config = getattr(self.server_client, "global_config_dict", None)
        if not isinstance(global_config, Mapping):
            return False
        return bool(global_config.get(FORWARD_CONFIGURATION_REFUSALS_KEY_NAME, False))

    def report_context_limit(self, response: NeMoGymResponse) -> NeMoGymResponse:
        """``response`` with ``model_context_limit`` as the agent's outcome.

        An adapter calls it on the reply of a turn that ended because a model request exceeded the model's context
        window. The adapter returns such a turn ``incomplete`` and without an error, so the Environment Server
        verifies its partial work. ``report_outcome`` states the cause of a ``failed`` response only. The adapter
        decides from the harness's own evidence that the turn ended this way.
        """
        return response.model_copy(
            update={
                "metadata": {
                    **(response.metadata or {}),
                    AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT).model_dump_json(
                        exclude_none=True
                    ),
                }
            }
        )

    def report_rollout_stop(self, response: NeMoGymResponse, session: SandboxSession) -> NeMoGymResponse:
        """Mark the response of a run that ``POST /rollouts/{rollout_id}/stop`` ended.

        The response keeps a timeout's ``incomplete`` status, so it is verified like one, and gains the
        ``ng_rollout_stop`` marker that tells it apart from a timeout or a cancellation. A stop is not a
        failure, so the response carries no failure kind. A stop that said the run's task had ended
        (``completed``) answers as completed, with no incomplete details, and its marker says so.
        """
        if not session.expired or response.status != "incomplete":
            return response
        marker = {"reason": session.expire_reason}
        update: dict[str, Any] = {}
        if session.expire_completed:
            marker["completed"] = True
            update = {"status": "completed", "incomplete_details": None}
        return response.model_copy(
            update={
                **update,
                "metadata": {
                    **(response.metadata or {}),
                    ROLLOUT_STOP_METADATA_KEY: json.dumps(marker, separators=(",", ":")),
                },
            }
        )

    def report_sandbox_oom(self, response: NeMoGymResponse, observation: SandboxObservation) -> NeMoGymResponse:
        """``response`` as the failed reply of a run whose sandbox the provider reports killed at its memory limit.

        ``observation`` is the sandbox's ``oom`` observation from ``observe_sandbox_oom``, which also recorded the
        provider's failure for the request being served. The reply's metadata gains that observation and the failure
        kind ``provider_oom_killed`` as the agent's outcome, on which the environment server's ``agent_outcome_policy``
        acts. The reply's ``failure_report`` holds the failures observed for the request, the provider's among them,
        and selects none of them.

        The base builds such a reply for every agent whose sandbox session it finds (``_sandbox_oom_response``). An
        adapter that builds its own reply to such a run calls this method on it.
        """
        update: dict[str, Any] = {
            "metadata": {
                **(response.metadata or {}),
                NG_AGENT_SANDBOX_OBSERVATION_KEY: observation.model_dump_json(exclude_none=True),
                AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind=PROVIDER_OOM_KILLED).model_dump_json(
                    exclude_none=True
                ),
            }
        }
        fields = verification_failure_fields()
        if fields["failure_report"] is not None:
            update.update(fields)
        return response.model_copy(update=update)

    def _with_sandbox_oom_report(
        self, responses: Callable[..., Awaitable[NeMoGymResponse]]
    ) -> Callable[..., Awaitable[NeMoGymResponse]]:
        """``responses`` that answers a sandbox killed at its memory limit instead of raising it.

        An activation of an agent session raises the provider's failure when an OOM kill took the whole sandbox while
        the harness ran. With ``report_agent_sandbox_oom``, the route answers that activation with
        ``_sandbox_oom_response``. Every other failure, and every failure without the setting, is raised unchanged.
        """

        @wraps(responses)
        async def reporting(*args: Any, **kwargs: Any) -> NeMoGymResponse:
            try:
                return await responses(*args, **kwargs)
            except NgFailureEvent as failure:
                response = self._sandbox_oom_response(failure, (*args, *kwargs.values()))
                if response is None:
                    raise
                return response

        return reporting

    def _sandbox_oom_response(self, failure: NgFailureEvent, arguments: tuple[object, ...]) -> NeMoGymResponse | None:
        """The reply to the activation that ``failure`` ended, or None when ``failure`` is no kill to report.

        ``arguments`` are those of ``responses``, which hold the request and its body. ``failure`` is reported when
        ``report_agent_sandbox_oom`` is set and the sandbox session of the request's agent session recorded it as
        the OOM kill that took its whole sandbox while the harness ran (``SandboxSession.execution_oom``).

        The harness's events and usage were lost with the sandbox, so the reply is ``failed`` with no output and no
        usage. It names the request's tools and the request's model, which is empty when the request names none, and
        ``report_sandbox_oom`` adds the outcome. The session's record keeps the reply: a retried request gets the
        same one, and the close reports its observation.
        """
        if not self.config.report_agent_sandbox_oom:
            return None
        request = next((argument for argument in arguments if isinstance(argument, Request)), None)
        body = next(
            (argument for argument in arguments if isinstance(argument, NeMoGymResponseCreateParamsNonStreaming)), None
        )
        session_id = self._agent_session_id_from_request(request)
        record = self._session_records.get(session_id) if session_id is not None else None
        if body is None or record is None or record.state is None:
            return None
        session = self._find_sandbox_session(record.state)
        if session is None or session.execution_oom is not failure:
            return None
        if record.oom_response is None:
            # Recorded first, so that the reply's failure_report holds the kill.
            observation = observe_sandbox_oom(failure)
            record.oom_response = self.report_sandbox_oom(
                NeMoGymResponse(
                    id=f"resp_{uuid4().hex}",
                    created_at=int(time()),
                    model=body.model or "",
                    object="response",
                    output=[],
                    status="failed",
                    tool_choice=body.tool_choice,
                    tools=body.tools,
                    parallel_tool_calls=body.parallel_tool_calls,
                ),
                observation,
            )
        else:
            # The failure header of a retried request carries the reply's failure events too.
            verification_failure_fields(record.oom_response)
        return record.oom_response.model_copy(deep=True)


def report_completed_rollout_stop(result: AgentCloseSessionResponse) -> AgentCloseSessionResponse:
    """The close of a run that a stop ended as completed, its task having ended: its top-level invocations that the
    stop left ``incomplete`` say ``completed``, as ``report_rollout_stop`` makes its response say. The sandbox's own
    records keep the supervisor's timeout, and an invocation that a top-level one started keeps its status."""
    observations = result.agent_observations
    if observations is None:
        return result
    records = [
        record.model_copy(update={"status": "completed", "error_type": None})
        if isinstance(record, AgentInvocation)
        and record.parent_invocation_id is None
        and record.status == "incomplete"
        else record
        for record in observations.records
    ]
    return result.model_copy(update={"agent_observations": observations.model_copy(update={"records": records})})


def report_sandbox_oom_close(
    result: AgentCloseSessionResponse, observation: SandboxObservation
) -> AgentCloseSessionResponse:
    """The close of a run whose reply reported its sandbox killed at its memory limit (``report_sandbox_oom``).

    Its top-level invocations that the kill left ``incomplete`` say ``failed`` with the error type ``server_error``,
    as the reply says of the run, and an invocation that a top-level one started keeps its status. Its observations
    gain ``observation``, the sandbox's ``oom`` observation of that reply, unless they already report that outcome of
    the agent's sandbox.
    """
    observations = result.agent_observations
    if observations is None:
        return result
    records = [
        record.model_copy(update={"status": "failed", "error_type": "server_error"})
        if isinstance(record, AgentInvocation)
        and record.parent_invocation_id is None
        and record.status == "incomplete"
        else record
        for record in observations.records
    ]
    if not any(
        isinstance(record, SandboxObservation) and record.role == "agent" and record.outcome == "oom"
        for record in records
    ):
        records.append(observation)
    return result.model_copy(update={"agent_observations": observations.model_copy(update={"records": records})})


# Serves the names this module had before token_id_capture was renamed token_capture, with a warning.
from nemo_gym._moved_paths import moved_names_getattr  # noqa: E402


__getattr__ = moved_names_getattr(__name__)
