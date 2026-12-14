# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resources-backed single-agent environment server."""

import asyncio
import functools
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Any, ClassVar, Literal
from uuid import uuid4

from aiohttp import ClientConnectorError, ConnectionTimeoutError
from fastapi import Body
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter, ValidationError, model_validator

from nemo_gym import PARENT_DIR
from nemo_gym.agents import (
    AGENT_ACTIVATION_HEADER,
    AGENT_EPISODE_STEP_LIMIT_HEADER,
    AGENT_OUTCOME_METADATA_KEY,
    AGENT_OWNED_SANDBOX_ID_HEADER,
    AgentCloseSessionRequest,
    AgentCloseSessionResponse,
    AgentOutcomePolicyConfig,
    AgentSeedSessionRequest,
    AgentSeedSessionResponse,
    OutcomeAction,
    RolloutStopRequest,
    RolloutStopResponse,
    agent_outcome_credentials_rejected,
    agent_outcome_policy,
    confirmed_policy_response_timeout,
    reported_agent_outcome,
    verification_failure_fields,
)
from nemo_gym.client import get_response_json, raise_boundary_failure, rollout_path_prefix
from nemo_gym.config import (
    AGENT_SESSION_AGENT_TYPES,
    ROLLOUT_STOP_AGENT_TYPES,
    SKIP_VERIFICATION_KEY_NAME,
    SKIP_VERIFICATION_REWARD_KEY_NAME,
    STEP_DRIVEN_AGENT_TYPES,
    TOKEN_CAPTURE_BLOCK,
    TOKEN_CAPTURE_PATH_SEGMENT,
    AgentServerRef,
    AggregateMetrics,
    AggregateMetricsRequest,
    ConfigError,
    ResourcesServerRef,
    get_first_server_config_dict,
    resolve_server_dir,
)
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_RUN_ERROR,
    MODEL_POLICY_RESPONSE_TIMEOUT,
    MODEL_REQUEST_ERROR,
    PROVIDER_OOM_KILLED,
    SAVED_FAILURE_REPORT_KEY,
    SESSION_LOST,
    VERIFIER_TIMEOUT,
    FailureBoundary,
    FailureReport,
    FailureReportRow,
    ModelFailureDetails,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NgFailureEvent,
    OutcomeDecision,
    RequestFailureLog,
    StageOutcomePolicyConfig,
    VerifierTimeoutDetails,
    accumulate_response_usage,
    choose_stage_outcome,
    failure_report_for,
    model_sampling_path_segment,
    observe_scored_despite_failure,
    rebuild_failure,
    restore_saved_failure_report,
    with_saved_failure_report,
)
from nemo_gym.core.failure_kinds import PROVIDER_CREDENTIALS_REJECTED
from nemo_gym.metrics import add_perf_metrics
from nemo_gym.sandbox import SandboxAccess
from nemo_gym.server_runtime import (
    ATTEMPT_SANDBOX_BLOCKS,
    CHECKPOINT_CLOSE_FOLLOWS_HEADER,
    NG_SANDBOX_ACCESS_KEY,
    PREPARE_SANDBOX_PATH,
    RESOURCES_TASK_STATE_PATH,
    RESOURCES_TASK_STATE_RELEASE_PATH,
    TOOL_SIDECAR_IMPORT_STATE_PATH,
    TOOL_STATE_IMPORTED_HEADER,
    VERIFIER_TIMEOUT_RETRIES_HEADER,
    AttemptSandbox,
    AttemptSandboxEnvironmentServerConfig,
    BaseEnvironmentServer,
    CheckpointMode,
    CleanupContext,
    CleanupHandle,
    DirectHTTPToolAccess,
    MCPStreamableHTTPConnection,
    MCPToolAccess,
    ResourcesCloseSessionRequest,
    ResourcesPrepareSandboxRequest,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesTaskState,
    SingleAgentTurnRequest,
    SingleAgentTurnResponse,
    SingleAgentTurnResult,
    StepType,
    ToolAccess,
    ToolSidecarConfig,
    ToolSidecarGrantError,
    ToolSidecarImportStateRequest,
    dependency_failure,
    handled_episode_failure,
    is_handled_episode_failure,
    seed_rebinds_tool_accesses,
    seed_restarts,
    seed_verify_step_type,
    tool_sidecar_address,
    tool_sidecar_config_of,
)
from nemo_gym.trajectory import (
    NG_AGENT_OBSERVATIONS_KEY,
    NG_AGENT_SANDBOX_OBSERVATION_KEY,
    NG_TRAJECTORY_KEY,
    NG_VERIFIER_INVOCATIONS_KEY,
    AgentObservationBundle,
    SandboxObservation,
    TrajectoryRecord,
    VerifierInvocation,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


LOGGER = logging.getLogger(__name__)

# end_on_task_state for an agent that runs its own loop: how long one watching read of the task state waits for the
# task to end (GET /task_state's wait_s), and the least time between two reads, for a resources server that answers at
# once. Once the run of an ended task is stopped, how long its activation is waited for, from the time the stop is
# sent, before the call that ended the task is answered anyway: the stop's own bound (ROLLOUT_STOP_TIMEOUT_SECONDS)
# and the harness's grace after it.
TASK_STATE_WAIT_SECONDS = 30.0
TASK_STATE_POLL_SECONDS = 1.0
RUN_STOP_WAIT_SECONDS = 120.0
# The reply metadata of a run whose stop was not confirmed: its activation still ran when the call that ended its task
# was answered, RUN_STOP_WAIT_SECONDS after the stop was sent, so the run may have gone on after its task ended.
TASK_END_STOP_METADATA_KEY = "ng_task_end_stop"
TASK_END_STOP_UNCONFIRMED = "unconfirmed"


# These entrypoints perform inference and deterministic control flow without executing a task operation.
_MODEL_ONLY_ENTRYPOINTS = {
    "simple_agent": {"app.py"},
    "langgraph_agent": {
        "orchestrator_agent.py",
        "parallel_thinking_agent.py",
        "reflection_agent.py",
        "rewoo_agent.py",
    },
}


def _reviewed_agent_entrypoint(
    agent_type: str | None, entrypoint: str | None, reviewed: Mapping[str, set[str]]
) -> bool:
    if agent_type is None or entrypoint is None or entrypoint not in reviewed.get(agent_type, ()):
        return False
    component = Path("responses_api_agents", agent_type)
    try:
        path = (resolve_server_dir(component) / entrypoint).resolve(strict=True)
        return path == (PARENT_DIR / component / entrypoint).resolve()
    except (ConfigError, OSError, RuntimeError):
        return False


def _model_only_overrides(options: object) -> bool:
    """Check provider request overrides that are merged after the typed Responses request."""
    if not isinstance(options, Mapping):
        return False
    # Input, stored context or a second request envelope could introduce tools unseen by the agent.
    if any(
        key in options
        for key in ("input", "messages", "extra_body", "metadata", "prompt", "conversation", "previous_response_id")
    ):
        return False
    return (
        not any(options.get(key) for key in ("tools", "functions", "tool_resources", "mcp_servers"))
        and options.get("tool_choice") in (None, "auto", "none")
        and options.get("function_call") in (None, "auto", "none")
    )


class ToolSession(BaseModel):
    """An episode's session on a tool server, a Resources server whose MCP tools the agent is granted."""

    session_id: str
    cookies: dict[str, str] = Field(default_factory=dict)


class SessionHandles(BaseModel):
    """The sessions an episode owns: enough to reuse them after a restore and to close them."""

    resources_session_id: str
    resources_cookies: dict[str, str] = Field(default_factory=dict)
    agent_session_id: str
    agent_cookies: dict[str, str] = Field(default_factory=dict)
    # Whether a checkpoint may replay the resources server's /verify, as its seed reply reported.
    resources_verify_step_type: StepType = "wait"
    observation: str | None = None
    # Keyed by tool server name.
    tool_sessions: dict[str, ToolSession] = Field(default_factory=dict)
    # Whether the agent borrows a sandbox the resources server lent in its seed reply.
    # A restore rebuilds that sandbox under a new id, so the replacement attempt seeds both sessions again.
    borrowed_sandbox: bool = False
    # The agent's group and verifier placement when this Environment Server owns the attempt sandbox.
    attempt_sandbox: AttemptSandbox | None = None
    # Where the agent was granted the Resources Server's tools in the group's tool sidecar, if it was.
    tool_sidecar_url: str | None = None
    tool_sidecar_name: str | None = None
    collect_tool_sidecar_state: bool = True

    @classmethod
    def new(cls, tool_servers: Sequence[str] = ()) -> "SessionHandles":
        # Every session ID is assigned before seeding, so a lost seed reply cannot hide one from cleanup.
        return cls(
            resources_session_id=f"resources-session-{uuid4().hex}",
            agent_session_id=f"agent-session-{uuid4().hex}",
            tool_sessions={name: ToolSession(session_id=f"tool-session-{uuid4().hex}") for name in tool_servers},
        )


class SingleAgentTurnEnvironmentServerConfig(AttemptSandboxEnvironmentServerConfig):
    """Bind Resources and Agent Servers for one agent turn.

    Set both ``sandbox_provider`` and ``sandbox_config`` to start a sandbox group and lend it to the agent on every turn.
    """

    model_config = ConfigDict(extra="forbid")

    resources_server: ResourcesServerRef
    agent_server: AgentServerRef
    require_agent_owned_sandbox: bool = False
    agent_outcome_policy: AgentOutcomePolicyConfig = Field(default_factory=AgentOutcomePolicyConfig)
    verifier_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    verifier_retries: int = Field(default=1, ge=0)
    outcome_policy: StageOutcomePolicyConfig = Field(default_factory=StageOutcomePolicyConfig)

    resources_tool_transports: list[Literal["direct_http", "mcp"]] = Field(default_factory=list)
    # Resources servers, such as a search server, whose MCP tools every episode grants the agent besides its own
    # Resources server's. Unset, the bound agent's own `tool_servers`, so an agent moved off the legacy_agent relay
    # keeps the tool servers its /run seeded.
    tool_servers: list[ResourcesServerRef] | None = None
    forward_agent_evidence: bool = False
    # Unset, each falls back to the bound agent's own setting, which also carries the global flag.
    # A pairing moved off the legacy_agent relay then keeps skipping as its agent's /run did.
    skip_verification: bool | None = None
    skip_verification_reward: float | None = None
    seed_observation: Literal["append_to_input", "replace_input"] = Field(
        default="append_to_input",
        description=(
            "What the agent receives when the resources seed returns an observation. append_to_input: the row's input "
            "(responses_create_params.input), then the observation as one more user message. replace_input: the "
            "observation alone, as one user message, for a resources server that builds the episode's whole prompt at "
            "the seed while its rows carry an input of their own. The resources seed and /verify receive the row's "
            "input either way, and so does the agent when the seed returns no observation."
        ),
    )
    max_episode_steps: PositiveInt | None = Field(
        default=None,
        description=(
            "Drive the agent one step per activation (one model call and the tool calls it makes), up to this many "
            "steps in the episode. The agent must be of a type that takes one step per such activation, whatever its "
            "own step limit (STEP_DRIVEN_AGENT_TYPES: the simple agent), and run the tools it calls; the server "
            "checks at startup. The episode ends after the first step in which the model called no tool or that did "
            "not complete, and with end_on_task_state once the resources server reports that the task ended. Its "
            "episodes take part in checkpoints as restarts. Unset, the agent runs its own loop in one activation."
        ),
    )
    end_on_task_state: bool = Field(
        default=False,
        description=(
            "End the episode once the resources session reports that its task has ended "
            f"(GET {RESOURCES_TASK_STATE_PATH}, ResourcesTaskState), before the next model call. With "
            "max_episode_steps the state is read after each step. Without it the agent runs its own loop, so the "
            "server watches the session while the agent runs and stops the run once the task has ended "
            "(POST /rollouts/{rollout_id}/stop, as completed); the resources server answers the call that ended the "
            f"task only after the run has stopped ({RESOURCES_TASK_STATE_RELEASE_PATH}), so no model call follows it. "
            "The agent must then be of a type whose run can be stopped in flight (ROLLOUT_STOP_AGENT_TYPES), which "
            "the server checks at startup. For a resources server whose task ends through its state rather than "
            "through one tool's call"
        ),
    )

    @model_validator(mode="after")
    def _agent_owns_its_group(self) -> "SingleAgentTurnEnvironmentServerConfig":
        if self.require_agent_owned_sandbox and self.verifier_sandbox is None:
            raise ValueError("require_agent_owned_sandbox needs a separate verifier_sandbox")
        return self

    def verifier_timeout_decision(self) -> OutcomeDecision:
        return choose_stage_outcome(
            failure_kind=VERIFIER_TIMEOUT, http_status=None, stage="verification", config=self.outcome_policy
        )

    @model_validator(mode="after")
    def validate_verifier_timeout_action(self):
        if self.verifier_timeout_decision().action == OutcomeAction.VERIFY:
            raise ValueError("verifier_timeout supports retry, fail or count_as_zero")
        return self


class SingleAgentTurnEnvironmentServer(BaseEnvironmentServer[SingleAgentTurnRequest, SingleAgentTurnResponse]):
    """Run one agent turn followed by Resources verification and cleanup."""

    config: SingleAgentTurnEnvironmentServerConfig
    request_model = SingleAgentTurnRequest
    checkpoint_mode = "exported"
    applies_model_sampling = True
    response_model = SingleAgentTurnResponse
    # With sandbox_provider set, it lends the attempt's sandbox to the agent and to the Resources Server, so startup
    # refuses a provider no other process can connect to, such as the local provider that runs commands on this host.
    lends_sandboxes: ClassVar[bool] = True
    # It grants the agent the tools a Resources Server serves from a sidecar of the group, and brings their state to
    # /verify (_grant_tool_sidecar, _import_tool_sidecar_state).
    grants_tool_sidecars: ClassVar[bool] = True
    # The base class starts the attempt sandbox from sandbox_config through self.sandboxes, so startup checks that
    # block's network rule against sandbox_provider.
    owned_sandbox_blocks: ClassVar[Mapping[str, str]] = ATTEMPT_SANDBOX_BLOCKS

    def check_sandbox_provider(self) -> None:
        """Refuse at startup an attempt sandbox the provider cannot start, apply the rule to, or lend.

        Beyond the base checks, the network rule must allow every server whose tools an episode grants, since a harness
        in the sandbox calls them from there.

        Raises:
            ValueError: Naming the first need the configuration or the provider cannot meet.
        """
        super().check_sandbox_provider()
        self._check_tool_sidecar()
        config = self.config.sandbox_config
        if config is None:
            return
        # The Resources Server's tools run in the group's tool sidecar when it declares one, so the sandbox need not
        # reach its host.
        serves_resources_tools = self.config.resources_tool_transports and self.tool_sidecar is None
        granted = {*([self.config.resources_server.name] if serves_resources_tools else [])}
        granted.update(self.tool_server_names)
        # inherit leaves egress open, and hosts_only names hosts rather than servers, so neither can be checked here.
        missing = sorted(granted - set(config.tool_servers))
        if missing and config.network in ("no_network", "model_only", "model_and_tools"):
            raise ValueError(
                f"sandbox_config network {config.network!r} does not allow {missing}, whose tools the episode grants; "
                "use network: model_and_tools with these servers in tool_servers"
            )

    @functools.cached_property
    def tool_sidecar(self) -> ToolSidecarConfig | None:
        """The sidecar the Resources Server's tools run in, as its config declares; None when they run in its process,
        or when this process's config holds no block for that server."""
        if self.server_client.global_config_dict.get(self.config.resources_server.name) is None:
            return None
        return tool_sidecar_config_of(
            get_first_server_config_dict(self.server_client.global_config_dict, self.config.resources_server.name)
        )

    def _check_tool_sidecar(self) -> None:
        """Refuse a pairing whose Resources Server serves its tools from a sidecar this server cannot run or grant."""
        if self.tool_sidecar is None:
            return
        server = f"Environment Server {self.config.name!r}"
        resources = self.config.resources_server.name
        if self.config.sandbox_config is None:
            raise ValueError(
                f"{resources!r} serves its tools from a sidecar of the attempt's sandbox group, which {server} starts "
                "only with sandbox_provider and sandbox_config set"
            )
        if self.config.resources_tool_transports != ["direct_http"]:
            raise ValueError(
                f"{server} grants the tool sidecar of {resources!r} over direct_http only; "
                f"set resources_tool_transports: [direct_http], not {self.config.resources_tool_transports}"
            )
        self._check_tool_sidecar_agent()
        sandbox = self.config.sandbox_config
        self.tool_sidecar.check_provider(
            self.sandboxes.provider,
            main_has_network_policy=sandbox.network not in (None, "inherit")
            or sandbox.provider_options.get("network_policy") is not None,
        )

    def _check_tool_sidecar_agent(self) -> None:
        """Allow the stock Simple Agent with remote tools only. Its local Python tools run model-written code."""
        name = self.config.agent_server.name
        agent_type = self._bound_agent_type()
        if agent_type == "simple_agent":
            config = get_first_server_config_dict(self.server_client.global_config_dict, name)
            if config.get("entrypoint") == "app.py" and not config.get("tools"):
                return
        raise ToolSidecarGrantError(
            f"Tool sidecars require the stock simple_agent (app.py) with no agent-local tools; "
            f"check agent {name!r} (type {agent_type!r}). Model-written code in the main container "
            "can reach the sidecar's management interface. Use the HTTP tool grant or remove the tool sidecar."
        )

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        # Fail at startup, not on the first episode, when a tool server cannot serve its tools.
        for name in self.tool_server_names:
            self._check_tool_server(name, self.config.resources_server.name)
        self._check_mcp_server_names()
        if self.config.max_episode_steps is not None:
            self._check_step_driven_agent()
        elif self.config.end_on_task_state:
            self._check_stoppable_agent()

    def checkpoint_mode_in_effect(self) -> CheckpointMode:
        # The step loop records no boundary between steps, so an episode it drives starts over after a crash.
        return "restart_only" if self.config.max_episode_steps is not None else self.checkpoint_mode

    def _check_step_driven_agent(self) -> None:
        """Refuse to drive an agent one step per activation that cannot take its steps so: its type must take one step
        per activation that names the episode's step limit (``STEP_DRIVEN_AGENT_TYPES``, which keep an agent session),
        and it must run the tools it calls, or a step taken after the task ended, within the same activation, would
        count. ``execute_tools`` is read as the agent's config reads it, so a string ``"false"`` is false."""
        name = self.config.agent_server.name
        agent_type = self._bound_agent_type()
        config = get_first_server_config_dict(self.server_client.global_config_dict, name) if agent_type else {}
        problems = []
        if agent_type not in AGENT_SESSION_AGENT_TYPES:
            problems.append(f"its type {agent_type!r} keeps no agent session")
        elif agent_type not in STEP_DRIVEN_AGENT_TYPES:
            problems.append(
                f"its type {agent_type!r} does not take one step per activation "
                f"(STEP_DRIVEN_AGENT_TYPES: {', '.join(sorted(STEP_DRIVEN_AGENT_TYPES))})"
            )
        if not TypeAdapter(bool).validate_python(config.get("execute_tools", True)):
            problems.append("it does not run the tools it calls (execute_tools: false)")
        if problems:
            raise ValueError(
                f"Environment Server {self.config.name!r} drives {name!r} one step per activation "
                f"(max_episode_steps: {self.config.max_episode_steps}), but " + "; ".join(problems)
            )
        if config.get("max_steps") is not None:
            # The agent's own step limit loads but bounds nothing here, so an override that raises it says so.
            LOGGER.warning(
                "Environment Server %r drives %r one step per activation, so its max_steps (%s) is not used: "
                "max_episode_steps (%s) bounds the episode",
                self.config.name,
                name,
                config.get("max_steps"),
                self.config.max_episode_steps,
            )

    def _check_stoppable_agent(self) -> None:
        """Refuse to end on the task state an agent that runs its own loop whose run cannot be stopped in flight: its
        type must be one whose run ``POST /rollouts/{rollout_id}/stop`` ends (``ROLLOUT_STOP_AGENT_TYPES``), or the run
        would go on after its task has ended."""
        agent_type = self._bound_agent_type()
        if agent_type not in ROLLOUT_STOP_AGENT_TYPES:
            raise ValueError(
                f"Environment Server {self.config.name!r} ends {self.config.agent_server.name!r}'s run once its task "
                f"has ended (end_on_task_state without max_episode_steps), but its type {agent_type!r} cannot stop a "
                f"run in flight (ROLLOUT_STOP_AGENT_TYPES: {', '.join(sorted(ROLLOUT_STOP_AGENT_TYPES))})"
            )

    def _bound_agent_type(self) -> str | None:
        """The type of the agent server this server binds, as its config names it (None if it names no one type)."""
        instance = self.server_client.global_config_dict.get(self.config.agent_server.name)
        agents = instance.get("responses_api_agents") if isinstance(instance, (dict, DictConfig)) else None
        return next(iter(agents), None) if isinstance(agents, (dict, DictConfig)) and len(agents) == 1 else None

    def check_verifier_only_agent(self, request: SingleAgentTurnRequest) -> None:
        """Allow host model calls only for reviewed built-in entrypoints with no task or server tool capabilities."""
        agent_type = self._bound_agent_type()
        instances = self.server_client.global_config_dict
        agent = instances.get(self.config.agent_server.name)
        config = agent["responses_api_agents"][agent_type] if agent_type else {}
        entrypoint = config.get("entrypoint")
        reviewed = (
            {"opencode_agent": {"app.py"}, "pi_agent": {"app.py"}}
            if self.config.require_agent_owned_sandbox
            else _MODEL_ONLY_ENTRYPOINTS
        )
        role = "sandbox-owning" if self.config.require_agent_owned_sandbox else "model-only"
        if not _reviewed_agent_entrypoint(agent_type, entrypoint, reviewed):
            raise self._attempt_sandbox_refusal(
                f"verifier_sandbox requires a reviewed built-in {role} agent entrypoint"
            )
        if self.config.require_agent_owned_sandbox:
            if not config.get("sandbox_provider"):
                raise self._attempt_sandbox_refusal(
                    "require_agent_owned_sandbox needs a configured agent sandbox_provider"
                )
            return  # _seed_agent checks the live sandbox ID before allowing an activation.

        task = request.task.task_input
        params = task.responses_create_params
        if (
            params.tools
            or task.agent_seed_context is not None
            or self.config.resources_tool_transports
            or self.tool_server_names
            or any(config.get(field) for field in ("tools", "tool_accesses", "tool_servers", "sandbox_provider"))
        ):
            raise self._attempt_sandbox_refusal(
                "verifier_sandbox requires a model-only agent with no tools, grants, agent context or agent sandbox"
            )

        if (
            params.tool_choice not in ("auto", "none")
            or params.prompt is not None
            or params.conversation is not None
            or params.previous_response_id is not None
            or (isinstance(params.input, list) and any(item.type != "message" for item in params.input))
        ):
            raise self._attempt_sandbox_refusal(
                "verifier_sandbox requires inline messages without tool or saved context"
            )
        extra_body = (params.metadata or {}).get("extra_body")
        if extra_body is not None:
            try:
                options = json.loads(extra_body)
            except (TypeError, ValueError) as error:
                raise self._attempt_sandbox_refusal("verifier_sandbox requires valid metadata.extra_body") from error
            if not _model_only_overrides(options):
                raise self._attempt_sandbox_refusal("verifier_sandbox requires model-only metadata.extra_body")

        # Native Responses and Chat adapters can supply tools even when no task declared them. Inspect only the
        # configuration of the model actually bound to this agent, without resolving unrelated credentials or servers.
        model_ref = config.get("model_server")
        model_name = model_ref.get("name") if isinstance(model_ref, Mapping) else None
        model = instances.get(model_name) if isinstance(model_name, str) else None
        bindings = model.get("responses_api_models") if isinstance(model, Mapping) else None
        model_config = next(iter(bindings.values())) if isinstance(bindings, Mapping) and len(bindings) == 1 else None
        if not isinstance(model_config, Mapping):
            raise self._attempt_sandbox_refusal("verifier_sandbox requires a configured model server")
        for key in ("extra_body", "request_overrides", "sampling_overrides"):
            overrides = model_config.get(key)
            if overrides is not None and not _model_only_overrides(overrides):
                raise self._attempt_sandbox_refusal(f"verifier_sandbox requires model-only {model_name}.{key}")

    def _check_mcp_server_names(self) -> None:
        """Refuse a pairing that grants two MCP endpoints listed under one name: every harness names a tool after
        the endpoint that serves it (Pi ``mcp__<name>__<tool>``, OpenCode ``<name>_<tool>``), so the two endpoints'
        tools would collide. Each endpoint lists itself under its ``mcp_server_name``, else its server's name.
        Names that collide only in one harness's naming are that harness's agent's to refuse."""
        granted = [self.config.resources_server.name] if "mcp" in self.config.resources_tool_transports else []
        granted += self.tool_server_names
        listed: dict[str, str] = {}
        for name in granted:
            config = get_first_server_config_dict(self.server_client.global_config_dict, name)
            listed_as = config.get("mcp_server_name") or name
            if listed_as in listed:
                raise ValueError(
                    f"Environment Server {self.config.name!r} grants the MCP tools of {listed[listed_as]!r} and "
                    f"{name!r}, which both list themselves as {listed_as!r}, so their tools' names would collide; "
                    "give one of them another mcp_server_name"
                )
            listed[listed_as] = name

    def _check_tool_server(self, name: str, resources_server_name: str) -> None:
        server = f"Environment Server {self.config.name!r}"
        instance = self.server_client.global_config_dict.get(name)
        if instance is None:
            raise ValueError(f"{server} grants tools of an unknown server {name!r}")
        if not isinstance(instance, (dict, DictConfig)) or "resources_servers" not in instance:
            raise ValueError(f"{server} grants tools of {name!r}, which is not a Resources server")
        if name == resources_server_name:
            raise ValueError(
                f"{server} lists its Resources server {name!r} as a tool server; "
                "grant its tools with resources_tool_transports: [mcp] instead"
            )
        if not get_first_server_config_dict(self.server_client.global_config_dict, name).get("expose_tools_over_mcp"):
            raise ValueError(
                f"{server} grants the MCP tools of {name!r}, which does not serve them; "
                "set expose_tools_over_mcp: true on that server"
            )

    @property
    def tool_server_names(self) -> list[str]:
        """The tool servers each episode seeds and grants: this server's own setting, or else its agent's."""
        servers = self.config.tool_servers
        if servers is None:
            agent_config = get_first_server_config_dict(
                self.server_client.global_config_dict,
                self.config.agent_server.name,
            )
            raw = agent_config.get("tool_servers") or []
            servers = TypeAdapter(list[ResourcesServerRef]).validate_python(
                OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else raw
            )
        return [server.name for server in servers]

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Combine the resources server's benchmark metrics with performance metrics for the whole batch.

        Rollout collection derives each row's ``ng_perf`` from agent observations and model-call captures.
        Performance metrics count every supplied rollout, including masked and unverified ones.
        The resources server owns scoring, task-specific weighting, and headline metric selection.
        """
        metrics = AggregateMetrics()
        if self._skipped_verification_reward() is None:
            # Keep benchmark evidence (including response.usage) intact. The reserved
            # performance summary is reduced here once, independently of resources server filtering.
            benchmark_body = body.model_copy(
                update={
                    "verify_responses": [
                        {key: value for key, value in row.items() if key != "ng_perf"} for row in body.verify_responses
                    ]
                }
            )
            response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/aggregate_metrics",
                json=benchmark_body,
            )
            await raise_boundary_failure(response)
            metrics = AggregateMetrics.model_validate(await get_response_json(response))
        # The reduction is CPU-bound over every row, so keep it off the server's event loop.
        return await asyncio.to_thread(add_perf_metrics, metrics, body.verify_responses)

    async def run(
        self,
        request: SingleAgentTurnRequest,
        cleanup: CleanupContext,
    ) -> SingleAgentTurnResponse:
        # Steps: seed → invoke the agent → close the agent → verify → return.
        # A boundary before each step names the next step, the sessions to reuse, and what that step needs,
        # so a replacement attempt that continues a checkpoint resumes at that step.
        continuation = self.checkpoint_continuation(request) or {}
        stage = continuation.get("next", "seed")
        handles = (
            SessionHandles.model_validate(continuation["handles"])
            if "handles" in continuation
            else SessionHandles.new(self.tool_server_names)
        )
        agent_response = (
            NeMoGymResponse.model_validate(continuation["response"]) if continuation.get("response") else None
        )
        observations = (
            AgentObservationBundle.model_validate(continuation["observations"])
            if continuation.get("observations")
            else None
        )
        trajectory = (
            TrajectoryRecord.model_validate(continuation["trajectory"]) if continuation.get("trajectory") else None
        )
        verification = (
            SingleAgentTurnResult.model_validate(continuation["result"]) if continuation.get("result") else None
        )

        # A verify boundary is written after the unclassified-failure event below is observed, so a continuation
        # that saved a report already holds it.
        saved_before_verify = stage == "verify" and SAVED_FAILURE_REPORT_KEY in continuation
        if stage in ("close_agent", "verify", "return"):
            # The diagnostics observed before this boundary (the agent's own, carried by its reply) were not
            # observed by this replacement request. Their events keep their ids, so a replay adds each once, and
            # no failure is selected. An event raised after the boundary is raised again by the step that raises it.
            restore_saved_failure_report(dict(continuation))

        # Register cleanup before seeding so a lost seed reply cannot hide the caller-assigned session ID.
        # Final cleanup runs after run() returns, outside the episode deadline.
        resources_cleanup = cleanup.register_cleanup(
            "resources session", lambda: self._close_resources(request, handles)
        )
        for name in handles.tool_sessions:
            cleanup.register_cleanup(
                f"{name} tool session", lambda name=name: self._close_tool_session(request, handles, name)
            )
        if self.starts_attempt_sandboxes:
            # Before the agent's cleanup, so cleanup closes the agent session before it stops the sandbox the agent
            # borrows; and before the seed, so a cancelled start still stops what it created.
            cleanup.register_cleanup(
                "attempt sandbox", lambda: self.stop_attempt_sandbox(self._attempt_sandbox_key(handles))
            )
        closed_agent: list[AgentCloseSessionResponse] = []

        async def close_agent() -> None:
            closed_agent.append(await self._close_agent(request, handles))

        # Register the agent cleanup before seeding the agent,
        # so cancellation can close a remotely created session even if its reply is lost;
        # a continuation past seeding registers it at once.
        agent_cleanup = (
            cleanup.register_cleanup("agent session", close_agent)
            if stage in ("invoke_agent", "close_agent")
            else None
        )

        if stage == "seed":
            await self.checkpoint_boundary(request, {"next": "seed", "handles": handles.model_dump()})
            # Seeds are idempotent for a caller-assigned session ID, so a checkpoint need not wait for them.
            async with self.checkpoint_step(request, "replay"):
                agent_cleanup = await self.seed_episode_sessions(
                    request,
                    handles,
                    register_agent_cleanup=lambda: cleanup.register_cleanup("agent session", close_agent),
                )
            stage = "invoke_agent"
        elif continuation and stage in ("invoke_agent", "close_agent"):
            # Restored before the agent's work ended: the sandbox the agent borrowed was rebuilt under a new id.
            # Re-seeding is idempotent, so a checkpoint need not wait for it, and a crash during it re-seeds again.
            async with self.checkpoint_step(request, "replay"):
                await self.reseed_after_restore(request, handles)

        if stage == "invoke_agent":
            await self.checkpoint_boundary(request, {"next": "invoke_agent", "handles": handles.model_dump()})
            # The agent parks at its own boundaries and continues from them after a restore.
            try:
                async with self.checkpoint_step(request, "replay"):
                    agent_response = await self._invoke_agent(request, handles)
            except NgFailureEvent as failure:
                if not is_handled_episode_failure(failure):
                    raise
                # The agent's evidence of the failed turn arrives with its session close.
                # The close runs after the failed step, which parks until resume while a checkpoint is open.
                try:
                    await agent_cleanup.close()
                except Exception:
                    pass  # Final unwind retries the close and logs its failure.
                if closed_agent:
                    failure.episode_evidence["agent_observations"] = closed_agent[-1].agent_observations
                    failure.episode_evidence["trajectory"] = closed_agent[-1].trajectory
                raise
            stage = "close_agent"

        if stage == "close_agent":
            # Park before the close, never inside it:
            # a checkpoint that counted this episode before the activation never finds it inside a wait step,
            # and a replacement restored here closes nothing before resume.
            await self.checkpoint_boundary(
                request,
                lambda: (
                    {
                        "next": "close_agent",
                        "handles": handles.model_dump(),
                        "response": agent_response.model_dump(mode="json"),
                    }
                    | with_saved_failure_report({})
                ),
            )
            # Closing returns the agent's observations and final resources cookies exactly once,
            # so a checkpoint waits for it and records them.
            async with self.checkpoint_step(request, "wait"):
                try:
                    await agent_cleanup.close()
                    close = closed_agent[-1]
                except Exception as error:
                    raise dependency_failure(
                        error,
                        stage="cleanup",
                        partial_response=agent_response,
                    ) from error
            observations = close.agent_observations
            trajectory = close.trajectory
            stage = "verify"

        def dumped_observations() -> dict | None:
            return observations.model_dump(mode="json") if observations else None

        def dumped_trajectory() -> dict | None:
            return trajectory.model_dump(mode="json") if trajectory else None

        if stage == "verify":
            action = agent_outcome_policy(agent_response, config=self.config.agent_outcome_policy)
            cause = self._agent_failure(agent_response)
            if (
                agent_response.status == "failed"
                and AGENT_OUTCOME_METADATA_KEY not in (agent_response.metadata or {})
                and not saved_before_verify
            ):
                # An agent that reports failure without a classified outcome is verified like any other reply. The
                # rollout is recorded as scored despite that failure, so it is not mistaken for a normal run.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_RUN_ERROR,
                    failure_reason=(agent_response.error.message if agent_response.error else None)
                    or "The agent reported failure without a classified outcome",
                    stage="agent",
                )
            if agent_response.status == "failed" and AGENT_OUTCOME_METADATA_KEY in (agent_response.metadata or {}):
                extra = agent_response.model_extra or {}
                report = extra.get("failure_report")
                # A report that selects nothing (e.g. a provider 400 without a Gym failure) keeps the policy action.
                unselected = (
                    isinstance(report, dict) and report.get("failure_id") is None and not report.get("omitted")
                )
                if cause is None and "failure_report" in extra and not unselected:
                    action = OutcomeAction.FAIL
                elif cause is not None and cause.failure_kind == MODEL_POLICY_RESPONSE_TIMEOUT:
                    action = self._timeout_action(action)
                elif cause is not None and cause.failure_kind == MODEL_REQUEST_ERROR and cause.http_status is None:
                    # An enclosing HTTP 500 is not a provider verdict or evidence of an unexecuted request.
                    action = action if self._model_request_not_sent(agent_response) else OutcomeAction.FAIL
            if action == OutcomeAction.COUNT_AS_ZERO:
                # Explicit policy completion is not a verifier execution.
                report = FailureReport.model_validate(agent_response.model_extra["failure_report"])
                verification = SingleAgentTurnResult.model_validate(
                    self._verify_body(request, agent_response)
                    | {
                        "reward": 0.0,
                        "_ng_failure_class": cause.failure_kind,
                        "failure_kind": cause.failure_kind,
                        "_ng_failure_terminal": True,
                        "_ng_failure_counts_as_zero": True,
                        **FailureReportRow.fields(report),
                    }
                )
                stage = "return"
            elif action != OutcomeAction.VERIFY:
                raise self._failure(
                    stage="agent",
                    failure_reason=agent_response.error.message if agent_response.error else "Agent reported failure",
                    terminal=action == OutcomeAction.FAIL,
                    failure_kind=(
                        PROVIDER_CREDENTIALS_REJECTED
                        if agent_outcome_credentials_rejected(agent_response)
                        else cause.failure_kind
                        if cause
                        else None
                    ),
                    partial_response=agent_response,
                    agent_observations=observations,
                    trajectory=trajectory,
                ) from cause
        if stage == "verify":
            await self.checkpoint_boundary(
                request,
                lambda: (
                    {
                        "next": "verify",
                        "handles": handles.model_dump(),
                        "response": agent_response.model_dump(mode="json"),
                        "observations": dumped_observations(),
                        "trajectory": dumped_trajectory(),
                    }
                    | with_saved_failure_report({})
                ),
            )
            skipped_reward = self._skipped_verification_reward()
            if skipped_reward is None:
                async with self.checkpoint_step(request, handles.resources_verify_step_type):
                    try:
                        verification = await self._verify(request, handles, agent_response, observations, trajectory)
                    finally:
                        # Nothing borrows the attempt's sandbox group once /verify has replied; cleanup stops it too.
                        if handles.attempt_sandbox is not None:
                            await self.release_attempt_sandbox(handles.attempt_sandbox.key)
            else:
                # The flag marks the fixed reward, so anything reading the result can tell it from a measured one.
                verification = SingleAgentTurnResult.model_validate(
                    self._verify_body(request, agent_response)
                    | {"reward": skipped_reward, "verification_skipped": True}
                )
            stage = "return"

        # Every path ends here, at the return stage.
        # Record the result so a restore never runs a state-changing verification twice,
        # and park before the final cleanup, so a replacement restored here does not end before resume.
        await self.checkpoint_boundary(
            request,
            lambda: (
                {
                    "next": "return",
                    "handles": handles.model_dump(),
                    "result": verification.model_dump(mode="json"),
                    "observations": dumped_observations(),
                    "trajectory": dumped_trajectory(),
                }
                # Kept outside the result, which collection rejects reserved diagnostic keys in.
                | with_saved_failure_report({})
            ),
        )

        # Keep one bounded retry in final unwind without erasing a completed verdict.
        cleanup.register_cleanup("post-verification resources session", resources_cleanup.close)
        final_zero_report = (
            FailureReportRow.report(verification.model_dump(mode="json"))
            if (verification.model_extra or {}).get("_ng_failure_counts_as_zero") is True
            else None
        )
        return SingleAgentTurnResponse(
            episode_id=request.episode_id,
            failure_report=final_zero_report or verification.failure_report,
            task_id=request.task.task_id,
            result=verification.model_copy(
                update={NG_AGENT_OBSERVATIONS_KEY: observations, NG_TRAJECTORY_KEY: trajectory}
            ),
        )

    async def seed_episode_sessions(
        self,
        request: SingleAgentTurnRequest,
        handles: "SessionHandles",
        *,
        register_agent_cleanup: Callable[[], CleanupHandle] | None = None,
    ) -> CleanupHandle | None:
        """Seed the episode's resources and tool server sessions, then its agent session with what they lent.

        With ``sandbox_provider`` set, the base class starts a sandbox group for every attempt and lends it to
        the agent. The Resources Server can prepare the group before the agent is seeded. If that server lends
        its own sandbox while a provider is configured, the attempt fails. Otherwise the agent can borrow
        a Resources-owned sandbox.
        ``register_agent_cleanup`` runs before the agent seed, so a lost agent seed reply is still closed;
        its result is returned.
        An episode whose agent holds resources MCP grants restarts after a crash
        unless the agent borrows a sandbox the resources seed lent and re-binds them;
        one that grants a tool server's MCP tools, or borrows a sandbox this server started, always does.
        """
        seed = await self._seed_resources(request, handles)
        # A Resources Server can declare a tool sidecar per task, without a tool_sidecar startup config.
        if seed.sandbox_group is not None and any(sidecar.tools_port for sidecar in seed.sandbox_group.sidecars):
            try:
                self._check_tool_sidecar_agent()
            except ToolSidecarGrantError as error:
                raise self._attempt_sandbox_refusal(str(error)) from error
        if (
            self.starts_attempt_sandboxes or seed.sandbox_access is not None
        ) and self._bound_agent_type() == "nooa_agent":
            agent_config = get_first_server_config_dict(
                self.server_client.global_config_dict, self.config.agent_server.name
            )
            if agent_config.get("nooa", {}).get("execution_mode", "embedded") == "embedded":
                raise self._attempt_sandbox_refusal(
                    "Embedded NOOA cannot borrow a sandbox. Set nooa.execution_mode to sandboxed."
                )
        # A model-only verifier pairing opens no tool sessions. Sandboxed agents can receive grants.
        tool_accesses = (
            []
            if self.config.verifier_sandbox is not None and not self.config.require_agent_owned_sandbox
            else await self._seed_tool_servers(request, handles)
        )
        handles.attempt_sandbox, sandbox_access = await self.seed_attempt_sandbox(
            request,
            key=self._attempt_sandbox_key(handles),
            lent=seed.sandbox_access,
            group=seed.sandbox_group,
            verifier_group=seed.verifier_group,
            verifier_mode=seed.verifier_mode,
            resources_server=repr(self.config.resources_server.name),
            prepare=lambda access: self._prepare_resources_sandbox(request, handles, access),
        )
        await self._grant_tool_sidecar(handles, seed)
        registered = register_agent_cleanup() if register_agent_cleanup is not None else None
        await self._seed_agent(
            request,
            handles,
            seed,
            tool_accesses,
            sandbox_access=sandbox_access,
        )
        return registered

    async def _grant_tool_sidecar(self, handles: "SessionHandles", seed: ResourcesSeedSessionResponse) -> None:
        """Grant the agent the Resources Server's tools in the sidecar its seed declared with a ``tools_port``, once
        the main container reaches the tool host there (``tool_sidecar_address``).

        A tool sidecar no retry can grant fails the attempt for good; a tool host the main container cannot reach
        fails it as an infrastructure failure. No tool call falls back to the Resources Server process.
        """
        attempt = handles.attempt_sandbox
        try:
            handles.tool_sidecar_url = await tool_sidecar_address(
                seed.sandbox_group,
                self.sandboxes.get(attempt.key) if attempt is not None else None,
                resources_server=self.config.resources_server.name,
                configured=self.tool_sidecar is not None,
                transports=self.config.resources_tool_transports,
            )
            if handles.tool_sidecar_url and seed.sandbox_group:
                [member] = [s for s in seed.sandbox_group.sidecars if s.tools_port]
                handles.tool_sidecar_name = member.name
                handles.collect_tool_sidecar_state = member.collect_tool_state
        except ToolSidecarGrantError as refusal:
            raise self._failure(stage="seed", failure_reason=str(refusal), terminal=True) from refusal
        except Exception as error:
            raise dependency_failure(error, stage="seed", terminal=False, name_error_type=True) from error

    async def _import_tool_sidecar_state(self, handles: "SessionHandles", access: SandboxAccess) -> None:
        """Have the Resources Server copy the session's tool state out of the sidecar, before ``/verify`` grades it."""
        collected = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path=TOOL_SIDECAR_IMPORT_STATE_PATH,
            json=ToolSidecarImportStateRequest(sandbox_access=access).model_dump(mode="json"),
            cookies=handles.resources_cookies,
        )
        await raise_boundary_failure(collected)

    async def _prepare_resources_sandbox(
        self, request: SingleAgentTurnRequest, handles: "SessionHandles", access: SandboxAccess
    ) -> None:
        """Ask the Resources Server to prepare the task in the attempt's started group, as its seed declared."""
        response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path=PREPARE_SANDBOX_PATH,
            json=ResourcesPrepareSandboxRequest(
                resources_session_id=handles.resources_session_id,
                episode_id=request.episode_id,
                task_id=request.task.task_id,
                task_data=request.task.task_input.task_data,
                sandbox_access=access,
            ).model_dump(mode="json"),
            cookies=handles.resources_cookies,
        )
        await raise_boundary_failure(response)

    @staticmethod
    def _attempt_sandbox_key(handles: "SessionHandles") -> str:
        # The agent session is unique to the attempt and assigned before seeding, as the sandbox's key must be.
        return f"attempt/{handles.agent_session_id}"

    async def reseed_after_restore(self, request: SingleAgentTurnRequest, handles: "SessionHandles") -> None:
        """Seed both sessions again for a replacement attempt that continues a checkpoint before the agent closed.

        The resources server returns the sandbox its restore forked, without setting the task up again;
        the agent re-binds its restored session to that sandbox and to this attempt's tool grants.
        Without a borrowed sandbox nothing changed hands, and nothing is seeded.
        """
        if not handles.borrowed_sandbox:
            return
        LOGGER.info(
            "Re-seeding the sessions of %s after a restore: the agent's sandbox was rebuilt",
            request.episode_id.capture_key,
        )
        await self.seed_episode_sessions(request, handles)

    async def _seed_resources(
        self, request: SingleAgentTurnRequest, handles: "SessionHandles"
    ) -> ResourcesSeedSessionResponse:
        task_input = request.task.task_input
        try:
            seed_http_response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/seed_session",
                json=ResourcesSeedSessionRequest(
                    resources_session_id=handles.resources_session_id,
                    episode_id=request.episode_id,
                    task_id=request.task.task_id,
                    task_data=task_input.task_data,
                    # As _verify_body sends them: a server whose session is built from the task's history or tools
                    # reads them at seed. Tool servers' seeds do not get them.
                    responses_create_params=task_input.responses_create_params.model_dump(
                        mode="json", exclude_unset=True
                    ),
                ).model_dump(mode="json"),
            )
            await raise_boundary_failure(seed_http_response)
            handles.resources_cookies = _cookies(seed_http_response)
            handles.resources_verify_step_type = seed_verify_step_type(seed_http_response.headers)
            if seed_restarts(seed_http_response.headers):
                await self.checkpoint_restart(request)
            if not handles.resources_cookies:
                raise ValueError("Resources seed did not establish a session cookie")
            seed = ResourcesSeedSessionResponse.model_validate(await get_response_json(seed_http_response))
            if seed.resources_session_id != handles.resources_session_id:
                raise ValueError("Resources seed returned a different resources_session_id")
            handles.borrowed_sandbox = seed.sandbox_access is not None
        except Exception as error:
            raise dependency_failure(
                error,
                stage="seed",
            ) from error
        handles.observation = seed.observation
        return seed

    async def _seed_tool_servers(self, request: SingleAgentTurnRequest, handles: "SessionHandles") -> list[ToolAccess]:
        """Seed the episode's session on each tool server and grant the agent its MCP tools."""
        task_input = request.task.task_input
        tool_accesses: list[ToolAccess] = []
        for name, session in handles.tool_sessions.items():
            try:
                seed_http_response = await self.server_client.post(
                    server_name=name,
                    url_path="/seed_session",
                    json=ResourcesSeedSessionRequest(
                        resources_session_id=session.session_id,
                        episode_id=request.episode_id,
                        task_id=request.task.task_id,
                        task_data=task_input.task_data,
                    ).model_dump(mode="json"),
                )
                await raise_boundary_failure(seed_http_response)
                session.cookies = _cookies(seed_http_response)
                seed = ResourcesSeedSessionResponse.model_validate(await get_response_json(seed_http_response))
                if seed.resources_session_id != session.session_id:
                    raise ValueError(f"Tool server {name!r} seed returned a different resources_session_id")
            except Exception as error:
                raise dependency_failure(
                    error,
                    stage="seed",
                ) from error
            tool_accesses.append(self._mcp_tool_access(name, seed))
        if tool_accesses:
            # As for the Resources Server's own MCP grant: each token names this attempt.
            await self.checkpoint_restart(request)
        return tool_accesses

    def _mcp_tool_access(self, server_name: str, seed: ResourcesSeedSessionResponse) -> MCPToolAccess:
        """The required MCP grant for a seeded session on `server_name`."""
        if seed.resources_tools is None:
            raise self._failure(
                stage="seed",
                failure_reason=f"Seed of {server_name!r} did not return requested MCP metadata",
                terminal=True,
            )
        if seed.resources_tools.transport != "http":
            raise self._failure(
                stage="seed",
                failure_reason=f"Unsupported MCP transport of {server_name!r}: {seed.resources_tools.transport}",
                terminal=True,
            )
        base_url = self.server_client._resolve_base_url(server_name).rstrip("/")
        return MCPToolAccess(
            name=seed.resources_tools.server_name,
            required=True,
            connection=MCPStreamableHTTPConnection(
                url=f"{base_url}/{seed.resources_tools.url_path.lstrip('/')}",
                headers=seed.resources_tools.headers,
            ),
        )

    async def _seed_agent(
        self,
        request: SingleAgentTurnRequest,
        handles: "SessionHandles",
        seed: ResourcesSeedSessionResponse,
        tool_server_accesses: Sequence[ToolAccess] = (),
        *,
        sandbox_access: SandboxAccess | None = None,
    ) -> None:
        """Seed the agent session with the episode's tool grants and a sandbox to borrow.

        The sandbox is ``sandbox_access``, the one this server started, or else the one the resources seed lent.
        """
        sandbox_access = sandbox_access or seed.sandbox_access
        resources_base_url = self.server_client._resolve_base_url(self.config.resources_server.name).rstrip("/")
        resources_tool_transports = self.config.resources_tool_transports
        tool_accesses: list[ToolAccess] = []
        if handles.tool_sidecar_url is not None:
            # The tools run in the group's tool sidecar, which the main container reaches by its name. The tool host
            # reads the Resources session's cookies as its own. The group cannot be rebuilt after a crash, so the
            # episode restarts and the grant carries no rollout prefix.
            tool_accesses.append(
                DirectHTTPToolAccess(
                    name=f"{self.config.resources_server.name}.direct_http",
                    required=True,
                    base_url=handles.tool_sidecar_url,
                    sandbox_sidecar=handles.tool_sidecar_name,
                    cookies=handles.resources_cookies,
                )
            )
        elif "direct_http" in resources_tool_transports:
            # With checkpointing on, the Resources Server refuses a tool call that does not name its attempt,
            # so the grant carries this attempt's rollout prefix.
            # An agent that continues the session after a restore sends its calls under the replacement's prefix.
            tools_base_url = (
                f"{resources_base_url}{rollout_path_prefix(request.episode_id.capture_key)}"
                if self._checkpoint is not None
                else resources_base_url
            )
            tool_accesses.append(
                DirectHTTPToolAccess(
                    name=f"{self.config.resources_server.name}.direct_http",
                    required=True,
                    base_url=tools_base_url,
                    cookies=handles.resources_cookies,
                )
            )
        if "mcp" in resources_tool_transports:
            tool_accesses.append(self._mcp_tool_access(self.config.resources_server.name, seed))
            if sandbox_access is None:
                # The MCP session token names this attempt, and only a restore's re-seed hands the agent the token
                # of the attempt that replaces it. A restore re-seeds only an episode whose agent borrows a sandbox,
                # so without one the agent would keep a token the Resources Server refuses, whatever it declares:
                # the episode restarts from its input after a crash.
                # Marked before the agent seed, so no checkpoint exports the agent session it creates.
                await self.checkpoint_restart(request)
        tool_accesses.extend(tool_server_accesses)

        try:
            agent_create_http_response = await self.server_client.post(
                server_name=self.config.agent_server.name,
                url_path="/v1/agent_sessions",
                json=AgentSeedSessionRequest(
                    agent_session_id=handles.agent_session_id,
                    episode_id=request.episode_id,
                    task_id=request.task.task_id,
                    tool_accesses=tool_accesses,
                    sandbox_access=sandbox_access,
                    agent_context=request.task.task_input.agent_seed_context,
                ).model_dump(mode="json"),
            )
            await raise_boundary_failure(agent_create_http_response)
            agent_session = AgentSeedSessionResponse.model_validate(
                await get_response_json(agent_create_http_response)
            )
            if agent_session.agent_session_id != handles.agent_session_id:
                raise ValueError("Agent seed returned a different agent_session_id")
            handles.agent_cookies = _cookies(agent_create_http_response)
            # The agent cannot capture its session, or holds an MCP session token it cannot exchange for the one a
            # restore's re-seed carries: the Resources Server refuses the token once a restore replaces this attempt,
            # so the episode restarts from its input after a crash.
            # Such an agent reports the restart on its own seed reply, so no checkpoint exports its session;
            # the MCP check covers an agent whose own check misses that case.
            if seed_restarts(agent_create_http_response.headers) or (
                "mcp" in resources_tool_transports
                and not seed_rebinds_tool_accesses(agent_create_http_response.headers)
            ):
                await self.checkpoint_restart(request)
        except Exception as error:
            raise dependency_failure(
                error,
                stage="agent",
            ) from error

        if self.config.require_agent_owned_sandbox and not agent_create_http_response.headers.get(
            AGENT_OWNED_SANDBOX_ID_HEADER
        ):
            raise self._attempt_sandbox_refusal(
                "Executing tools requires a sandbox. The agent's seed did not identify an isolated sandbox "
                "it started for this session's harness. This check accepts only Gym's built-in non-local providers."
            )

    async def _invoke_agent(self, request: SingleAgentTurnRequest, handles: "SessionHandles") -> NeMoGymResponse:
        params = request.task.task_input.responses_create_params
        if handles.observation:
            input_items = [] if self.config.seed_observation == "replace_input" else params.input
            if isinstance(input_items, str):
                input_items = [NeMoGymEasyInputMessage(role="user", content=input_items)] if input_items else []
            params = params.model_copy(
                update={"input": [*input_items, NeMoGymEasyInputMessage(role="user", content=handles.observation)]}
            )
        if self.config.max_episode_steps is not None:
            return await self._run_steps(request, handles, params)
        if self.config.end_on_task_state:
            return await self._run_to_task_end(request, handles, params)
        # The episode's only activation.
        # A restore before its reply invokes it again, and the agent gives the reply it already gave.
        return await self._activate_agent(request, handles, params, activation=1)

    async def _run_steps(
        self, request: SingleAgentTurnRequest, handles: "SessionHandles", params: Any
    ) -> NeMoGymResponse:
        """Drive the agent one step per activation, up to ``max_episode_steps``.

        Each activation continues the conversation with every step before it. The episode ends after the first step
        in which the model called no tool or that did not complete, as the agent's own loop ends, and with
        ``end_on_task_state`` once the resources session reports that its task ended. The reply carries every step's
        output and their summed usage, as one activation's would; each step's failure report is saved as it arrives.
        An episode that runs out of steps says so in its reply's metadata (``ng_termination_reason``), and a failure
        after a step completed keeps the steps before it as its partial response.
        """
        limit = self.config.max_episode_steps
        conversation = (
            ([NeMoGymEasyInputMessage(role="user", content=params.input)] if params.input else [])
            if isinstance(params.input, str)
            else list(params.input)
        )
        outputs: list[Any] = []
        usage = None
        response = None
        try:
            for step in range(1, limit + 1):
                response = await self._activate_agent(
                    request,
                    handles,
                    params.model_copy(update={"input": [*conversation, *outputs]}),
                    activation=step,
                    # The agent then takes one step, counts it as completed below the limit, and keeps one record of
                    # the episode's invocation.
                    headers={AGENT_EPISODE_STEP_LIMIT_HEADER: str(limit)},
                )
                outputs.extend(response.output)
                usage = accumulate_response_usage(usage, response.usage)
                # A step that did not complete ends the episode, as a step without a tool call does. A reply may omit
                # its status (a model server may send none, and the simple agent passes that on), so only a status
                # other than completed, or truncation, counts as not completing.
                if (
                    response.status not in (None, "completed")
                    or response.incomplete_details is not None
                    or not any(item.type == "function_call" for item in response.output)
                ):
                    break
                # The episode ends after its last step either way, so the task state is not read after that one.
                if step < limit and self.config.end_on_task_state and await self._task_ended(handles):
                    break
            else:
                # Every step called a tool and none ended the episode: it stopped at its step limit. Only the metadata
                # says so, as the simple agent marks how its own loop ended. The status stays the last step's, since
                # an incomplete reply would read as malformed to rollout recovery, and incomplete_details names only
                # the model's own cutoffs.
                response = response.model_copy(
                    update={"metadata": {**(response.metadata or {}), "ng_termination_reason": "max_episode_steps"}}
                )
                # The agent leaves this limit to its caller and records nothing at it, so the episode's one record
                # is made here, once. The reward and the response sent to verification are unchanged.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_LIMIT,
                    failure_reason=f"The episode reached max_episode_steps ({limit}) with tool calls still pending",
                    stage="agent",
                )
        except NgFailureEvent as error:
            # A failure after a step completed keeps the steps before it, with their usage, as its partial response.
            # A failure before the first reply has none, and a partial response the failure already carries is newer.
            if (
                is_handled_episode_failure(error)
                and response is not None
                and error.episode_evidence.get("partial_response") is None
            ):
                error.episode_evidence["partial_response"] = response.model_copy(
                    update={"output": outputs, "usage": usage}
                )
            raise
        return response.model_copy(update={"output": outputs, "usage": usage})

    async def _run_to_task_end(
        self, request: SingleAgentTurnRequest, handles: "SessionHandles", params: Any
    ) -> NeMoGymResponse:
        """Run the agent's own loop in the episode's one activation, and stop the run once its task has ended.

        The resources session is watched before the agent runs (``GET /task_state?watch=true``), so the resources
        server answers the call that ends the task only once this server releases it. Once the task has ended, the run
        is stopped as completed (``POST /rollouts/{rollout_id}/stop``), and the call is released only after the
        activation has answered, the run over: the agent never reads that call's answer while its run could go on, so
        no model call follows the call that ended the task. A run that ends first leaves nothing to stop. A failed read
        or stop fails the episode, as a failed read fails a step-driven one.

        A task that has already ended, or a session the resources server no longer holds, when the session is first
        watched starts no run: the episode goes on to verification with a reply that has no output. The call is
        released at most ``RUN_STOP_WAIT_SECONDS`` after the stop is sent; a run still going then is logged, and its
        reply's metadata says the stop was not confirmed (``TASK_END_STOP_METADATA_KEY``).
        """
        if await self._read_task_state(handles, watch=True):
            await self._release_task_end(handles)
            return _reply_without_run(params)
        activation = asyncio.create_task(self._activate_agent(request, handles, params, activation=1))
        watcher = asyncio.create_task(self._wait_for_task_end(handles, activation))
        released = False
        unconfirmed = False
        try:
            await asyncio.wait({activation, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if not activation.done() and watcher.result():
                try:
                    async with asyncio.timeout(RUN_STOP_WAIT_SECONDS):
                        if await self._stop_run(request):
                            # Cancelling this wait at the deadline must leave the activation alive to return its reply.
                            await asyncio.wait({activation})
                except TimeoutError:
                    unconfirmed = not activation.done()
                    if unconfirmed:
                        LOGGER.warning(
                            "The run of rollout %s still runs %ss after its stop was sent; the call that ended its "
                            "task is answered anyway, so the run may go on",
                            request.episode_id.capture_key,
                            RUN_STOP_WAIT_SECONDS,
                        )
                finally:
                    released = True
                    await self._release_task_end(handles)
            response = await activation
            if unconfirmed:
                response = response.model_copy(
                    update={
                        "metadata": {
                            **(response.metadata or {}),
                            TASK_END_STOP_METADATA_KEY: TASK_END_STOP_UNCONFIRMED,
                        }
                    }
                )
            return response
        finally:
            for task in (watcher, activation):
                task.cancel()
            await asyncio.gather(watcher, activation, return_exceptions=True)
            if not released:
                await self._release_task_end(handles)

    async def _wait_for_task_end(self, handles: "SessionHandles", activation: "asyncio.Task[Any]") -> bool:
        """Watch the resources session while the activation runs: True once its task has ended, False if the
        activation ends first. A server that answers a read at once is read again no sooner than
        TASK_STATE_POLL_SECONDS later."""
        loop = asyncio.get_running_loop()
        while not activation.done():
            started = loop.time()
            if await self._read_task_state(handles, watch=True, wait_s=TASK_STATE_WAIT_SECONDS):
                return True
            await asyncio.sleep(max(0.0, TASK_STATE_POLL_SECONDS - (loop.time() - started)))
        return False

    async def _stop_run(self, request: SingleAgentTurnRequest) -> bool:
        """Stop the agent's run of the episode as completed, its task having ended (``POST /rollouts/{rollout_id}/stop``
        with the episode's rollout): whether the agent server holds a run of the rollout, which the caller then waits
        for. A run it did not stop (``stopped: false``, such as one a stop already ends) is still waited for.

        A 404, no run of the rollout open there any more, stops nothing. A 501, a sandbox whose provider cannot stop a
        running harness, fails the episode for good, since every attempt would fail the same way; any other failure
        fails the episode. The stop goes over the reserved control pool, so it never waits for a connection that a
        running activation holds.
        """
        stop_http_response = None
        try:
            stop_http_response = await self.server_client.post(
                server_name=self.config.agent_server.name,
                url_path=f"/rollouts/{request.episode_id.capture_key}/stop",
                json=RolloutStopRequest(reason="task_ended", completed=True),
                _control=True,
            )
            content = await stop_http_response.read()
            if stop_http_response.status == 404:
                return False
            await raise_boundary_failure(stop_http_response, content=content)
            RolloutStopResponse.model_validate_json(content)
            return True
        except Exception as error:
            unsupported = stop_http_response is not None and stop_http_response.status == 501
            raise dependency_failure(error, stage="agent", terminal=True if unsupported else None) from error

    async def _release_task_end(self, handles: "SessionHandles") -> None:
        """Release the call that ended the task, if one waits, and stop watching the session
        (``RESOURCES_TASK_STATE_RELEASE_PATH``), over the reserved control pool, as the stop goes. A failure is logged:
        verification and close release it too."""
        try:
            release_http_response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path=RESOURCES_TASK_STATE_RELEASE_PATH,
                cookies=handles.resources_cookies,
                _control=True,
            )
            content = await release_http_response.read()
            await raise_boundary_failure(release_http_response, content=content)
        except Exception:
            LOGGER.warning(
                "Could not release the task end of resources session %s", handles.resources_session_id, exc_info=True
            )

    async def _task_ended(self, handles: "SessionHandles") -> bool:
        """Whether the episode's task has ended, as its resources session reports it (``RESOURCES_TASK_STATE_PATH``)."""
        return await self._read_task_state(handles)

    async def _read_task_state(self, handles: "SessionHandles", *, watch: bool = False, wait_s: float = 0.0) -> bool:
        """Whether the episode's task has ended, as its resources session reports it (``RESOURCES_TASK_STATE_PATH``):
        with ``watch`` as the server that stops the session's run once it has, and waiting up to ``wait_s`` for it.

        A session the resources server no longer holds (404 with ``failure_kind: session_lost``) ends the episode too:
        it goes on to ``/verify``, which masks it, as when a tool call finds the session gone. Any other failed read
        fails the episode.
        """
        query = {**({"watch": "true"} if watch else {}), **({"wait_s": f"{wait_s:g}"} if wait_s else {})}
        try:
            state_http_response = await self.server_client.get(
                server_name=self.config.resources_server.name,
                url_path=RESOURCES_TASK_STATE_PATH,
                cookies=handles.resources_cookies,
                **({"_long_poll": True} if watch else {}),
                **({"params": query} if query else {}),
            )
            content = await state_http_response.read()
            if state_http_response.status == 404 and _names_lost_session(content):
                return True
            await raise_boundary_failure(state_http_response, content=content)
            return ResourcesTaskState.model_validate_json(content).task_ended
        except Exception as error:
            # Read during the agent's turn, between its steps.
            raise dependency_failure(error, stage="agent") from error

    async def _activate_agent(
        self,
        request: SingleAgentTurnRequest,
        handles: "SessionHandles",
        params: Any,
        *,
        activation: int,
        headers: dict[str, str] | None = None,
    ) -> NeMoGymResponse:
        """One activation of the agent session, number ``activation``; the failure report its reply carries is saved."""
        try:
            agent_http_response = await self.server_client.post(
                server_name=self.config.agent_server.name,
                url_path=self._agent_responses_path(request),
                json=params,
                cookies=handles.agent_cookies,
                headers={AGENT_ACTIVATION_HEADER: str(activation), **(headers or {})},
            )
            await raise_boundary_failure(agent_http_response)
            response_cookies = _cookies(agent_http_response)
            if response_cookies:
                handles.agent_cookies = response_cookies
            response = NeMoGymResponse.model_validate(await get_response_json(agent_http_response))
            # Capture body-carried observations before close or outcome policy can bypass verification.
            # They are diagnostics, not a selection of the episode's terminal failure.
            saved = (response.model_extra or {}).get("failure_report")
            log = RequestFailureLog.current()
            if saved is not None and log is not None:
                log.add_saved(saved)
            return response
        except Exception as error:
            raise dependency_failure(
                error,
                stage="agent",
            ) from error

    async def _close_agent(
        self, request: SingleAgentTurnRequest, handles: "SessionHandles"
    ) -> AgentCloseSessionResponse:
        close_http_response = await self.server_client.post(
            server_name=self.config.agent_server.name,
            url_path="/v1/agent_sessions/close",
            json=AgentCloseSessionRequest(
                agent_session_id=handles.agent_session_id,
                episode_id=request.episode_id,
            ).model_dump(mode="json"),
            cookies=handles.agent_cookies,
        )
        await raise_boundary_failure(close_http_response)
        close = AgentCloseSessionResponse.model_validate(await get_response_json(close_http_response))
        if close.agent_session_id != handles.agent_session_id:
            raise ValueError("Agent close returned a different agent_session_id")
        # Verify identifies the episode by the Resources session cookie.
        # An agent that held no Resources cookie jar returns None or an empty jar.
        # Neither may replace the cookie from the Resources seed.
        if close.resources_cookies:
            handles.resources_cookies = close.resources_cookies
        return close

    async def _close_resources(self, request: SingleAgentTurnRequest, handles: "SessionHandles") -> None:
        await self._close_session(
            request, self.config.resources_server.name, handles.resources_session_id, handles.resources_cookies
        )

    async def _close_tool_session(self, request: SingleAgentTurnRequest, handles: "SessionHandles", name: str) -> None:
        session = handles.tool_sessions[name]
        await self._close_session(request, name, session.session_id, session.cookies)

    async def _close_session(
        self, request: SingleAgentTurnRequest, server_name: str, session_id: str, cookies: dict[str, str]
    ) -> None:
        close_response = await self.server_client.post(
            server_name=server_name,
            url_path="/close_session",
            json=ResourcesCloseSessionRequest(
                resources_session_id=session_id,
                episode_id=request.episode_id,
            ).model_dump(mode="json"),
            cookies=cookies,
        )
        await raise_boundary_failure(close_response)

    async def _verify(
        self,
        request: SingleAgentTurnRequest,
        handles: "SessionHandles",
        agent_response: NeMoGymResponse,
        observations: AgentObservationBundle | None,
        trajectory: TrajectoryRecord | None = None,
    ) -> SingleAgentTurnResult:
        grade_fields = self._verify_body(request, agent_response)
        agent_evidence = dict(partial_response=agent_response, agent_observations=observations, trajectory=trajectory)
        body, headers = await self._prepare_verification(
            request, grade_fields, handles, agent_response, observations, trajectory
        )
        attempts = _VerificationAttempts(agent_evidence)

        policy = self.config.verifier_timeout_decision()
        budget = self.config.verifier_retries if policy.action == OutcomeAction.RETRY else 0
        replay = handles.resources_verify_step_type == "replay"
        # Spend the budget once. A verifier may safely repeat its tests even when its HTTP call cannot be replayed.
        http_retries = budget if replay else 0
        delegated_retries = 0 if replay else budget
        while True:
            outcome = await attempts.observe(
                self._request_verification(body, handles.resources_cookies, headers, delegated_retries)
            )
            if isinstance(outcome, SingleAgentTurnResult):
                return outcome
            result = outcome.apply_policy(policy, grade_fields, retries_remaining=http_retries)
            if result is not OutcomeAction.RETRY:
                return result
            http_retries -= 1

    async def _prepare_verification(
        self,
        request: SingleAgentTurnRequest,
        grade_fields: dict[str, Any],
        handles: SessionHandles,
        agent_response: NeMoGymResponse,
        observations: AgentObservationBundle | None,
        trajectory: TrajectoryRecord | None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        body = grade_fields | verification_failure_fields(agent_response)
        attempt = handles.attempt_sandbox
        verify_headers = {CHECKPOINT_CLOSE_FOLLOWS_HEADER: "1"}
        if handles.tool_sidecar_url is not None and handles.collect_tool_sidecar_state and attempt is not None:
            # The tool state the agent's calls left lives in the group's tool sidecar: copy it to the Resources Server
            # before /verify grades it, and before the group is released, whether or not the verifier borrows it.
            # State that cannot be copied is an infrastructure failure: the attempt is retried, never graded without it.
            evidence = {
                "partial_response": agent_response,
                "agent_observations": observations,
                "trajectory": trajectory,
            }
            tools_access = await self.attempt_sandbox_access(attempt, stage="verification", **evidence)
            try:
                await self._import_tool_sidecar_state(handles, tools_access)
                verify_headers[TOOL_STATE_IMPORTED_HEADER] = "1"
            except Exception as error:
                raise dependency_failure(
                    error, stage="verification", terminal=False, name_error_type=True, **evidence
                ) from error
        # The attempt's sandbox group, lent to the verifier now that the agent has closed (NG_SANDBOX_ACCESS_KEY): the
        # one the agent borrowed (shared), or one started now for the verifier alone (separate).
        access = await self.verifier_sandbox_access(
            request,
            handles.attempt_sandbox,
            partial_response=agent_response,
            agent_observations=observations,
            trajectory=trajectory,
        )
        if access is not None:
            body[NG_SANDBOX_ACCESS_KEY] = access.model_dump(mode="json")
        if self.config.forward_agent_evidence:
            if trajectory is not None:
                body[NG_TRAJECTORY_KEY] = trajectory.model_dump(mode="json")
            if observations is not None:
                body[NG_AGENT_OBSERVATIONS_KEY] = observations.model_dump(mode="json")
        return body, verify_headers

    async def _request_verification(
        self, body: dict[str, Any], cookies: dict[str, str], headers: dict[str, str], delegated_retries: int
    ) -> SingleAgentTurnResult:
        limit = self.config.verifier_timeout_seconds
        timer = asyncio.timeout(limit)
        try:
            async with timer:
                response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/verify",
                    json=body,
                    cookies=cookies,
                    headers=headers | {VERIFIER_TIMEOUT_RETRIES_HEADER: str(delegated_retries)},
                )
                content = await response.read()
                await raise_boundary_failure(response, content=content)
                payload = json.loads(content)
                if isinstance(payload, dict):
                    payload.pop(NG_SANDBOX_ACCESS_KEY, None)
                return SingleAgentTurnResult.model_validate(payload)
        except TimeoutError:
            if not timer.expired():
                raise
            raise NgFailureEvent(
                boundary=FailureBoundary.ENVIRONMENT,
                stage="verification",
                operation="verify",
                failure_kind=VERIFIER_TIMEOUT,
                failure_reason=f"Verification exceeded the environment server limit of {limit:g}s",
                details=VerifierTimeoutDetails(
                    limit="verifier_timeout_seconds",
                    enforcer=self.config.name,
                    configured_s=limit,
                ),
            ) from None

    @staticmethod
    def _verify_body(request: SingleAgentTurnRequest, agent_response: NeMoGymResponse) -> dict[str, Any]:
        """The Resources Server's own flat verify body, as an Agent's /run sends it."""
        task_input = request.task.task_input
        body = task_input.task_data | {
            "responses_create_params": task_input.responses_create_params.model_dump(mode="json", exclude_unset=True),
            "response": agent_response.model_dump(mode="json"),
        }
        # Only the attempt's owner can supply verifier access, after the task fields have been assembled.
        body.pop(NG_SANDBOX_ACCESS_KEY, None)
        return body

    @staticmethod
    def _agent_failure(response: NeMoGymResponse) -> NgFailureEvent | None:
        """Rebuild only the cause selected by this failed reply and matching its outcome.

        A confirmed OOM of the agent's sandbox selects nothing, since its report is diagnostic. Its sandbox observation
        names the canonical event instead, and that event is the cause.
        """
        if response.status != "failed":
            return None
        outcome = reported_agent_outcome(response)
        try:
            report = FailureReport.model_validate((response.model_extra or {}).get("failure_report"))
        except (ValidationError, TypeError):
            return None
        if outcome is None or report.omitted:
            return None
        if report.failure_id is None:
            oom_id = _agent_sandbox_oom_id(response, report)
            if oom_id is None:
                return None
            report = report.model_copy(update={"failure_id": oom_id})
        selected = report.events[report.failure_id]
        if selected.failure_kind != outcome.failure_kind:
            return None
        if selected.http_status is not None and selected.http_status != outcome.status_code:
            return None
        if selected.failure_kind == MODEL_POLICY_RESPONSE_TIMEOUT:
            if (
                selected.boundary != FailureBoundary.AGENT
                or selected.operation != "agent.policy_request"
                or not selected.operation_id
                or selected.cause_id is None
                or report.events[selected.cause_id].operation_id != selected.operation_id
                or not confirmed_policy_response_timeout(report.model_copy(update={"failure_id": selected.cause_id}))
            ):
                return None
        return rebuild_failure(report)

    @staticmethod
    def _model_request_not_sent(response: NeMoGymResponse) -> bool:
        """A selected connector failure is safe only if every attempt of that operation never connected.

        A connection that was refused and one that timed out connecting were both never made.
        """
        report = FailureReport.model_validate(response.model_extra["failure_report"])
        selected = report.events[report.failure_id]
        if (
            selected.boundary != FailureBoundary.MODEL
            or selected.operation != "model_request"
            or not selected.operation_id
            or not selected.attempt_id
        ):
            return False
        observed = [
            event
            for event in report.events.values()
            if event.boundary == FailureBoundary.MODEL and event.operation == "model_request"
        ]
        if any(not event.operation_id or not event.attempt_id for event in observed):
            return False
        attempts = [event for event in observed if event.operation_id == selected.operation_id]
        unconnected_types = {
            f"{error_type.__module__}.{error_type.__qualname__}"
            for error_type in (ClientConnectorError, ConnectionTimeoutError)
        }
        return len({event.attempt_id for event in attempts}) == len(attempts) and all(
            isinstance(event.details, ModelFailureDetails)
            and event.details.request_upload_complete is False
            and event.foreign_error is not None
            and event.foreign_error.exception_type in unconnected_types
            for event in attempts
        )

    def _timeout_action(self, fallback: OutcomeAction) -> OutcomeAction:
        """Keep the migrated agent's explicit timeout rule unless the environment overrides policy."""
        policy = self.config.agent_outcome_policy
        if MODEL_POLICY_RESPONSE_TIMEOUT in policy.by_failure_kind or "default_action" in policy.model_fields_set:
            return fallback
        agent = get_first_server_config_dict(self.server_client.global_config_dict, self.config.agent_server.name)
        rules = (agent.get("outcome_policy") or {}).get("by_failure_kind") or {}
        if MODEL_POLICY_RESPONSE_TIMEOUT in rules:
            return OutcomeAction(rules[MODEL_POLICY_RESPONSE_TIMEOUT])
        if "final_on_model_timeout" in agent:
            return (
                OutcomeAction.COUNT_AS_ZERO
                if TypeAdapter(bool).validate_python(agent["final_on_model_timeout"])
                else OutcomeAction.RETRY
            )
        # The migrated SimpleAgent /run boundary defaults confirmed timeouts to retry.
        return OutcomeAction((agent.get("outcome_policy") or {}).get("default_action", OutcomeAction.RETRY))

    def _skipped_verification_reward(self) -> float | None:
        """The fixed reward that replaces /verify, or None to verify.

        This server's own setting wins; otherwise the bound agent's applies.
        The agent's raw values are parsed as the agent's own config parses them, so a string "false" stays false.
        """
        agent_config = get_first_server_config_dict(
            self.server_client.global_config_dict,
            self.config.agent_server.name,
        )
        skip = self.config.skip_verification
        if skip is None:
            skip = TypeAdapter(bool).validate_python(agent_config.get(SKIP_VERIFICATION_KEY_NAME, False))
        if not skip:
            return None
        reward = self.config.skip_verification_reward
        if reward is None:
            reward = TypeAdapter(float).validate_python(agent_config.get(SKIP_VERIFICATION_REWARD_KEY_NAME, 0.0))
        return reward

    def _agent_responses_path(self, request: SingleAgentTurnRequest) -> str:
        block = self.server_client.global_config_dict.get(TOKEN_CAPTURE_BLOCK) or {}
        agent_config = get_first_server_config_dict(
            self.server_client.global_config_dict,
            self.config.agent_server.name,
        )
        # A request whose rollout skips capture (a validation rollout) activates the agent without the tag.
        token_capture = (
            not request.skip_token_capture
            and bool(block.get("enabled", False))
            and (bool(block.get("all_agents", False)) or bool(agent_config.get("token_id_capture", False)))
        )
        capture_segment = f"/{TOKEN_CAPTURE_PATH_SEGMENT}" if token_capture else ""
        # The agent is the one the training framework trains, so its model calls carry the episode's values.
        sampling_segment = model_sampling_path_segment(self.model_sampling_segment(request, trained=True))
        return f"/ng-rollout/{request.episode_id.capture_key}{capture_segment}{sampling_segment}/v1/responses"

    @staticmethod
    def _failure(
        *,
        stage: str,
        failure_reason: str,
        terminal: bool,
        failure_kind: str | None = None,
        partial_response: Any = None,
        agent_observations: Any = None,
        trajectory: Any = None,
        verifier_invocations: list[VerifierInvocation] | None = None,
    ) -> NgFailureEvent:
        # The harness's evidence of a failed turn (its observations and the decisions it took before the failure)
        # travels with the failure row, as it travels with a result.
        return handled_episode_failure(
            boundary=FailureBoundary.ENVIRONMENT,
            stage=stage,
            operation="episode",
            failure_reason=failure_reason[:2000],
            terminal=terminal,
            failure_kind=failure_kind,
            evidence={
                "partial_response": partial_response,
                "agent_observations": agent_observations,
                "trajectory": trajectory,
                "verifier_invocations": verifier_invocations,
            },
        )


@dataclass(frozen=True)
class _VerifierTimeout:
    cause: NgFailureEvent
    reply: SingleAgentTurnResult | None
    report: FailureReport
    invocations: list[VerifierInvocation]
    agent_evidence: dict[str, Any]

    def apply_policy(
        self, policy: OutcomeDecision, grade_fields: dict[str, Any], *, retries_remaining: int
    ) -> SingleAgentTurnResult | Literal[OutcomeAction.RETRY]:
        """Honor a settled verifier decision. Apply the environment policy to an unresolved timeout."""
        action, attribution = policy.action, policy.attribution
        reply = self.reply
        if reply is not None and reply.failure_outcome_action in (OutcomeAction.FAIL, OutcomeAction.COUNT_AS_ZERO):
            action, attribution = reply.failure_outcome_action, reply.failure_outcome_attribution

        if action == OutcomeAction.RETRY and retries_remaining > 0:
            return OutcomeAction.RETRY
        if action == OutcomeAction.COUNT_AS_ZERO:
            fields = reply.model_dump() if reply is not None else grade_fields
            return SingleAgentTurnResult.counted_timeout(
                fields, attribution, self.report, self.cause.failure_reason, self.invocations
            )
        # FAIL stops the episode. Exhausted RETRY delegates a fresh rollout to collection.
        raise handled_episode_failure(
            stage="verification",
            operation="episode",
            failure_kind=self.cause.failure_kind,
            failure_reason=self.cause.failure_reason,
            terminal=action == OutcomeAction.FAIL,
            evidence=self.agent_evidence
            | {
                "verifier_invocations": self.invocations,
                "failure_outcome_action": action,
                "failure_outcome_attribution": attribution,
            },
        ) from self.cause


class _VerificationAttempts:
    """Retain the evidence from every call to /verify in this episode."""

    def __init__(self, agent_evidence: dict[str, Any]) -> None:
        self.agent_evidence = agent_evidence
        self.log = RequestFailureLog.current() or RequestFailureLog()
        self.by_id: dict[str, VerifierInvocation] = {}
        self.had_timeout = False

    def _retain(self, invocations: list[VerifierInvocation]) -> None:
        for invocation in invocations:
            self.by_id.setdefault(invocation.invocation_id, invocation)

    async def observe(self, request: Awaitable[SingleAgentTurnResult]) -> SingleAgentTurnResult | _VerifierTimeout:
        """Return the grade or confirmed timeout. Other errors raise the episode's dependency failure."""
        try:
            result = await request
        except Exception as error:
            self._retain(_failed_verifier_invocations(error))
            if not isinstance(error, NgFailureEvent) or not error.event.is_verifier_timeout:
                raise dependency_failure(
                    error,
                    stage="verification",
                    verifier_invocations=list(self.by_id.values()) or None,
                    **self.agent_evidence,
                ) from error
            cause, report, result = error, failure_report_for(error), None
        else:
            self._retain(result.ng_verifier_invocations)
            report = result.failure_report or FailureReport()
            cause = rebuild_failure(report)
            if cause is None or not cause.event.is_verifier_timeout:
                if self.had_timeout:
                    return result.model_copy(
                        update={
                            "failure_report": report.merged(self.log.report),
                            NG_VERIFIER_INVOCATIONS_KEY: list(self.by_id.values()),
                        }
                    )
                return result
        self.log.add(report)
        self.had_timeout = True
        return _VerifierTimeout(
            cause, result, report.merged(self.log.report), list(self.by_id.values()), self.agent_evidence
        )


def _failed_verifier_invocations(error: Exception) -> list[VerifierInvocation]:
    """Recover typed verifier observations carried in an unsuccessful HTTP reply."""
    http_error = error.http_error if isinstance(error, NgFailureEvent) else error
    content = getattr(http_error, "response_content", None)
    if not content:
        return []
    try:
        payload = json.loads(content)
        values = payload.get(NG_VERIFIER_INVOCATIONS_KEY, []) if isinstance(payload, dict) else []
        return TypeAdapter(list[VerifierInvocation]).validate_python(values)
    except (ValueError, TypeError):
        return []


def _agent_sandbox_oom_id(response: NeMoGymResponse, report: FailureReport) -> str | None:
    """The event id of the agent sandbox OOM this reply's sandbox observation names, if the report holds it."""
    raw = (response.metadata or {}).get(NG_AGENT_SANDBOX_OBSERVATION_KEY)
    if raw is None:
        return None
    try:
        observation = SandboxObservation.model_validate_json(raw)
    except ValidationError:
        return None
    event = report.events.get(observation.failure_id) if observation.failure_id else None
    if (
        observation.role != "agent"
        or observation.outcome != "oom"
        or event is None
        or event.boundary != FailureBoundary.SANDBOX
        or event.failure_kind != PROVIDER_OOM_KILLED
    ):
        return None
    return observation.failure_id


def _cookies(response: Any) -> dict[str, str]:
    return {str(name): str(morsel.value) for name, morsel in response.cookies.items()}


def _reply_without_run(params: Any) -> NeMoGymResponse:
    """The reply of an episode whose task ended, or whose resources session was lost, before its run started: no
    output, and metadata that says why (``ng_termination_reason: task_ended_before_run``)."""
    return NeMoGymResponse(
        id=f"resp_{uuid4().hex}",
        created_at=int(time()),
        object="response",
        model=params.model or "",
        output=[],
        status="completed",
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        metadata={"ng_termination_reason": "task_ended_before_run"},
    )


def _names_lost_session(content: bytes) -> bool:
    """Whether a reply's body is a ``ResourcesSessionLostError`` naming a lost session (``session_lost``)."""
    try:
        body = json.loads(content)
    except ValueError:
        return False
    detail = body.get("detail") if isinstance(body, dict) else None
    return isinstance(detail, dict) and detail.get("failure_kind") == SESSION_LOST


if __name__ == "__main__":
    SingleAgentTurnEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SingleAgentTurnEnvironmentServer.run_webserver()  # noqa: F401
