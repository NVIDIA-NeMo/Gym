# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stirrup agent that runs each episode inside the task sandbox it borrows from the environment, or one it starts.

The agent server installs Stirrup in the sandbox, stages ``sandbox_runner.py`` and runs it under Gym's process
supervisor. The runner reaches the episode's direct HTTP and MCP tools from inside the sandbox.
"""

import asyncio
import json
import time
from asyncio import Semaphore
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Mapping, Optional
from uuid import uuid4

from fastapi import HTTPException, Request
from openai.types.responses import ResponseError
from pydantic import ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_core import InitErrorDetails, PydanticCustomError

from nemo_gym.agents import (
    AGENT_TIMEOUT_METADATA_KEY,
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    Body,
    ModelSidecarConfig,
    SandboxSession,
    SimpleResponsesAPIAgent,
    resolve_agent_timeout,
    sandbox_server_url,
    start_model_sidecar,
)
from nemo_gym.config import ModelServerRef, get_global_config_dict
from nemo_gym.core import (
    AGENT_INVALID_OUTPUT,
    MODEL_REQUEST_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseUsage,
    accumulate_response_usage,
)
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxSpec,
    create_provider,
    resolve_provider_config,
)
from nemo_gym.server_runtime import (
    DirectHTTPToolAccess,
    MCPToolAccess,
    mcp_grants_over,
    unusable_required_grants,
)
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRef,
    ObservationGap,
    SandboxObservation,
    ToolCallObservation,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.stirrup_agent.sandbox import StirrupSessionState
from responses_api_agents.stirrup_agent.stirrup_utils import messages_from_input
from responses_api_agents.stirrup_agent.web_tools import WebToolsSettings, mismatched_web_tools


def _usage(usages: list[dict[str, Any]]) -> Optional[NeMoGymResponseUsage]:
    """Sum the chat-completions usage of the episode's model calls; calls that reported none are left out."""
    total = None
    for usage in usages:
        total = accumulate_response_usage(
            total,
            NeMoGymResponseUsage(
                input_tokens=usage["prompt_tokens"],
                input_tokens_details=NeMoGymResponseInputTokensDetails(
                    cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                ),
                output_tokens=usage["completion_tokens"],
                output_tokens_details=NeMoGymResponseOutputTokensDetails(
                    reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                ),
                total_tokens=usage["total_tokens"],
            ),
        )
    return total


def _zero_usage() -> NeMoGymResponseUsage:
    """The usage of an episode whose only model request was rejected, so nothing was processed."""
    return NeMoGymResponseUsage(
        input_tokens=0,
        input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=None),
        output_tokens=0,
        output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=None),
        total_tokens=0,
    )


def _observations(output: Optional[dict[str, Any]], model_server: ModelServerRef) -> AgentObservationBundle:
    """Validate the evidence the sandbox runner reported into an observation bundle.

    Each part is validated on its own, so a part that fails becomes an ``observation_capture_failed`` gap naming
    it and the rest is kept.
    """
    raw = (output or {}).get("observations")
    if output is None or not isinstance(raw, dict):
        gap = ObservationGap(code="observation_capture_failed", detail="the runner reported no observations")
        return AgentObservationBundle(source="stirrup", gaps=[gap])
    records: list[AgentInvocation | ToolCallObservation | ContextCompactionObservation | SandboxObservation] = []
    gaps = [ObservationGap(code="mcp_server_skipped", detail=server) for server in raw.get("skipped_mcp_servers", [])]

    def failed(part: str, error: Exception) -> None:
        detail = f"{part}: {type(error).__name__}"
        gaps.append(
            ObservationGap(code="observation_capture_failed", invocation_id=raw.get("invocation_id"), detail=detail)
        )

    try:
        invocation = AgentInvocation(
            invocation_id=raw["invocation_id"],
            status=raw["status"],
            # Every call goes to the configured model server, so a response ID identifies the call.
            model_calls=[ModelCallRef(model_ref=model_server, response_id=r) for r in raw["model_response_ids"]],
        )
    except Exception as error:
        failed("invocation", error)
    else:
        try:
            conversation = output.get("input_items", []) + output.get("output_items", [])
            invocation = AgentInvocation.model_validate({**invocation.model_dump(), "conversation": conversation})
        except Exception as error:
            failed("conversation", error)
        records.append(invocation)
    for index, tool in enumerate(raw.get("tool_calls") or []):
        try:
            records.append(ToolCallObservation.model_validate(tool))
        except Exception as error:
            failed(f"tool_calls[{index}]", error)
    for index, compaction in enumerate(raw.get("compactions") or []):
        try:
            event = ContextCompactionObservation.model_validate(
                {
                    **compaction,
                    "model_calls": [{**ref, "model_ref": model_server} for ref in compaction.get("model_calls", [])],
                }
            )
            records.append(event)
        except Exception as error:
            failed(f"compactions[{index}]", error)
    return AgentObservationBundle(source="stirrup", records=records, gaps=gaps)


# The MCP transport of the sandbox runner's client (mcp_tools.py).
STIRRUP_MCP_TRANSPORTS = frozenset({"streamable_http"})

_REMOVED_OPTIONS = [
    "judge_only",
    "execute_only",
    "rerun_incomplete",
    "persist_deliverables_dir",
    "tavily_api_key",
    "tavily_max_sweeps",
    "gdpval_container_path",
    "system_prompt_template",
    "user_prompt_template",
    "model_id",
    "task",
]
_REMOVED_OPTION_MESSAGE = (
    "Stirrup config includes removed options that are no longer supported: `{name}`\n"
    "See migration guide for details: benchmarks/gdpval/README.md"
)


class StirrupWebToolsConfig(WebToolsSettings):
    """``web_tools``: the request's web search and page fetch tools, answered by the runner over an Exa-shaped API."""

    exclusions_fpath: Optional[str] = Field(
        default=None,
        description="An exclusion file in the format of benchmarks/hle/search_exclusions.json. Its domain rules add to "
        "exclude_domains and its url_substring rules to blocked_url_substrings.",
    )

    def runner_settings(self) -> Dict[str, Any]:
        """The runner's settings, with the exclusion file's rules added."""
        domains, substrings = list(self.exclude_domains), list(self.blocked_url_substrings)
        if self.exclusions_fpath:
            notices = json.loads(Path(self.exclusions_fpath).read_text())["notices"]
            rules = [rule for notice in notices for rule in notice["properties"]]
            unknown = {rule["type"] for rule in rules} - {"domain", "url_substring"}
            if unknown:
                raise ValueError(f"Unsupported web exclusion types in {self.exclusions_fpath}: {sorted(unknown)}")
            domains += [rule["value"].lower().rstrip(".") for rule in rules if rule["type"] == "domain"]
            substrings += [rule["value"].lower() for rule in rules if rule["type"] == "url_substring"]
        update = {"exclude_domains": domains, "blocked_url_substrings": substrings}
        return self.model_copy(update=update).model_dump(exclude={"exclusions_fpath"})


class StirrupAgentWrapperConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_options(cls, data: Any) -> Any:
        removed = [name for name in _REMOVED_OPTIONS if name in (data or {})]
        if removed:
            # One error per option, located at its own key, so a config check names the exact field to delete.
            raise ValidationError.from_exception_data(
                cls.__name__,
                [
                    InitErrorDetails(
                        type=PydanticCustomError("removed_option", _REMOVED_OPTION_MESSAGE, {"name": name}),
                        loc=(name,),
                        input=data[name],
                    )
                    for name in removed
                ],
            )
        return data

    agent_max_turns: int = Field(default=250, description="Maximum turns for the Stirrup agent")
    concurrency: int = Field(default=32, description="Maximum concurrent runs")
    temperature: float = Field(default=0.6, description="Sampling temperature for the agent model")
    system_prompt: str | None = Field(
        default=None,
        description="Additional instructions after Stirrup's base prompt and before request instructions.",
    )

    completion_token_buffer: int = Field(
        default=1000,
        description="Token budget reserved on top of input_tokens when computing per-call "
        "max_completion_tokens. Absorbs the residual gap between our estimate "
        "(messages + tool-schema JSON) and the exact prompt the server sees after chat-template "
        "rendering. See ``nemo_client.DynamicMaxTokensChatCompletionsClient``.",
    )
    image_token_estimate: int = Field(
        default=1536,
        ge=0,
        description="Prompt tokens counted for each image when sizing per-call max_completion_tokens; the image's "
        "base64 bytes are not counted. A model that spends more than this on an image takes the difference out of "
        "``completion_token_buffer``, so the buffer has to cover n_images * (real tokens per image - this estimate). "
        "Raise this value to the model's real per-image cost (or raise the buffer) for high-resolution images.",
    )
    context_window_tokens: int = Field(
        default=262144,
        ge=1,
        description="Model context-window size used for dynamic per-call completion budgeting. "
        "This is independent of the Responses API request's max_output_tokens, which limits "
        "output rather than describing model capacity.",
    )
    top_p: float = Field(
        default=0.95,
        description="Top-p sampling cutoff for the policy model. Forwarded to the LLM client.",
    )
    enable_thinking: bool = Field(
        default=True,
        description="Whether to enable reasoning tokens (sets "
        "``extra_body.chat_template_kwargs.enable_thinking``). Reasoning-trained models default to True.",
    )
    max_completion_tokens_cap: int = Field(
        default=64000,
        ge=1,
        description="Hard ceiling on per-call ``max_completion_tokens``. Dynamic sizing computes "
        "context_window - input_tokens - completion_token_buffer, then caps to this value. "
        "Set to match the training-side response-length budget for RL.",
    )
    min_completion_tokens: int = Field(
        default=1024,
        ge=1,
        description="Target minimum per-call ``max_completion_tokens``. The hard cap always applies; "
        "the approximate estimate preserves this floor even when it exceeds context. "
        "Long-horizon benchmarks can opt into a larger usable floor.",
    )
    prompt_estimator_truncate_history_thinking: Optional[bool] = Field(
        default=None,
        description="Optional prompt-estimator setting for checkpoints whose template omits historical "
        "reasoning before the last user turn. This is never forwarded to the model request.",
    )
    truncation_recovery: bool = Field(
        default=False,
        description="When a model call spends its entire completion budget without emitting a "
        "tool call, run the next call with thinking disabled plus a transient instruction not to "
        "restart the analysis. Targets a measured failure mode where the model loops on unbounded "
        "reasoning: on a 200-task GDPVal run these turns burned 15.8% of all model time. The token "
        "budget is deliberately NOT reduced, because recovery turns are usually large single-shot "
        "deliverable writes (median 34.6k tokens). The instruction is sent to the server but not "
        "recorded in the trajectory, so it is off by default to keep rollouts unsteered; the GDPVal "
        "benchmark config opts in.",
    )
    context_overflow_recovery: bool = Field(
        default=False,
        description="When the model server rejects a request with HTTP 400 or 413 and the structured error "
        "code `context_length_exceeded`, let Stirrup drop the latest completed turn and send the request "
        "again instead of ending the episode on the rejection. A dropped turn no longer counts against "
        "`agent_max_turns`, so only `sandbox_runner_timeout_seconds` bounds repeated recovery. It changes "
        "which turns a rollout keeps, so it is off by default; a benchmark config opts in. Pair it with the "
        "model server settings the README lists, so that the code means the prompt alone fills the window.",
    )
    min_compaction_summary_words: int = Field(
        default=1,
        ge=1,
        description="Minimum whitespace-delimited word count accepted from context compaction. "
        "The generic default rejects only empty output; long-horizon benchmarks can require a "
        "more complete summary.",
    )
    context_summarization_cutoff: float | None = Field(
        default=0.7,
        gt=0,
        le=1,
        description="Fraction of the context window (above 0, at most 1) at which Stirrup replaces the history with a "
        "summary (Stirrup's own default, 0.7). None never summarizes: training on recorded tokens needs one unbroken "
        "history, so an episode at the context limit ends there.",
    )
    strip_unparsed_tool_blocks: bool = Field(
        default=True,
        description="Remove a tool-call block the provider's parser left in an assistant turn's text from the history "
        "sent back to the model (stirrup_utils.restore_tool_messages_for_model). Off for training: each call must "
        "continue the previous one as the model wrote it.",
    )
    finish_tool_names: Optional[List[str]] = Field(
        default=None,
        description="Request tools that end the episode when they succeed. None uses Stirrup's own finish tool.",
    )
    web_tools: Optional[StirrupWebToolsConfig] = Field(
        default=None,
        description="Answer the request's web search and page fetch tools in the runner through an API with Exa's "
        "/search and /contents routes, instead of the resources server's routes. The API takes no key from the runner, "
        "so no search key reaches the sandbox. None keeps the resources server's routes.",
    )
    finish_reason_as_answer: bool = Field(
        default=False,
        description="Use the built-in finish tool's accepted reason as the last assistant message for verification.",
    )
    mcp_tools: bool = Field(
        default=False,
        description="Discover and call the session's streamable HTTP MCP tools from inside the sandbox.",
    )
    code_exec: bool = Field(
        default=True,
        description="Give the model the code_exec shell tool. Off for tasks whose only tools are the request's.",
    )
    view_image: bool = Field(
        default=False,
        description="Give the model the view_image tool, which shows it an image file in the working directory (by "
        "a relative path, or an absolute one inside it) or in a directory view_image_roots adds, with or without "
        "code_exec. It needs the session's working directory: without one, the run stops before it starts. Stirrup "
        "sends the image in a user message after the tool's answer, as a PNG of at most one "
        "megapixel, and the trajectory keeps it as an input_image part. For vision models; a text-only model refuses "
        "the image. Harbor and gym eval export atif save viewed images alongside the trajectory. The reward-hacking "
        "judge masks its verdict when the transcript contains an inline image.",
    )
    view_image_roots: List[str] = Field(
        default_factory=list,
        description="Absolute paths of directories, besides the working directory, whose image files view_image may "
        "read; '/' allows any path, as the view_image of Stirrup's E2B backend reads. A relative path the model gives "
        "is still taken from the working directory, and every other check applies there too. Empty keeps view_image "
        "to the working directory.",
    )
    sandbox_provider: Optional[str] = Field(
        default=None, description="Sandbox provider config to start a sandbox from when the session lends none."
    )
    sandbox_config: Dict[str, Any] = Field(
        default_factory=dict, description="SandboxSpec fields for a sandbox started from sandbox_provider."
    )
    model_sidecar: Optional[ModelSidecarConfig] = Field(
        default=None,
        description="Serve the policy model from a sidecar of the task sandbox, so the runner calls the model inside "
        "the sandbox. A lent sandbox must declare the sidecar, and a sandbox Stirrup starts declares it itself.",
    )
    sandbox_install_timeout_seconds: float = Field(default=900, gt=0, allow_inf_nan=False)
    sandbox_runner_timeout_seconds: float = Field(default=12600, gt=0, allow_inf_nan=False)
    session_close_timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_config(self) -> "StirrupAgentWrapperConfig":
        if self.finish_reason_as_answer and self.finish_tool_names:
            raise ValueError("finish_reason_as_answer requires Stirrup's built-in finish tool")
        if self.model_sidecar is not None and self.model_server.name != "policy_model":
            raise ValueError("model_sidecar requires the policy_model vLLM model server")
        if self.model_sidecar is not None and (
            self.model_sidecar.max_lifetime_s
            < self.sandbox_runner_timeout_seconds + self.session_close_timeout_seconds
        ):
            raise ValueError("model_sidecar.max_lifetime_s must cover the run and the session close")
        return self

    @field_validator("view_image_roots")
    @classmethod
    def _absolute_view_image_roots(cls, roots: List[str]) -> List[str]:
        relative = [root for root in roots if not root.startswith("/")]
        if relative:
            raise ValueError(f"view_image_roots must be absolute paths, not {relative}")
        return roots


class StirrupAgentWrapper(SimpleResponsesAPIAgent):
    config: StirrupAgentWrapperConfig
    # The runner runs inside the sandbox and calls the model server from there.
    calls_model_from_sandbox: ClassVar[bool] = True
    sem: Semaphore = Field(default_factory=lambda data: Semaphore(data["config"].concurrency))
    # The runner's web_tools settings, read once at startup.
    web_tools_settings: Optional[Dict[str, Any]] = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        if self.config.web_tools is not None:
            self.web_tools_settings = self.config.web_tools.runner_settings()

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> StirrupSessionState:
        owns_sandbox = body.sandbox_access is None
        if self.config.model_sidecar is not None and self._token_id_capture_configured():
            raise AgentSeedRejectedError("Stirrup model_sidecar cannot export training-token capture")
        if body.sandbox_access is None:
            if self.config.sandbox_provider is None:
                raise HTTPException(422, "Stirrup requires sandbox_access or a configured sandbox_provider")
            provider_ref = self.config.sandbox_provider
            workdir = self.config.sandbox_config.get("workdir")
        else:
            connection = body.sandbox_access.connection
            if not isinstance(connection, DirectSandboxConnection):
                raise HTTPException(422, "Stirrup supports only direct sandbox connections")
            provider_ref = connection.provider_config_ref
            workdir = body.sandbox_access.workdir
        accesses = self.effective_tool_accesses(body)
        mcp_accesses = [access for access in accesses if isinstance(access, MCPToolAccess)]
        if not self.config.mcp_tools:
            if required := [access.name for access in mcp_accesses if access.required]:
                raise AgentSeedRejectedError(
                    f"Stirrup does not support required MCP tool access: {', '.join(required)}. Set mcp_tools: true"
                )
            mcp_accesses = []
        elif unusable := unusable_required_grants(mcp_accesses, STIRRUP_MCP_TRANSPORTS):
            raise AgentSeedRejectedError(
                "Stirrup takes MCP tool access over streamable HTTP only; required grants it cannot use: "
                + ", ".join(unusable)
            )
        else:
            # An optional grant over another transport is left out.
            mcp_accesses = mcp_grants_over(mcp_accesses, STIRRUP_MCP_TRANSPORTS)
        direct_accesses = [access for access in accesses if isinstance(access, DirectHTTPToolAccess)]
        if len(direct_accesses) > 1:
            raise HTTPException(422, "Stirrup supports at most one direct HTTP tool access")
        tool_access = direct_accesses[0] if direct_accesses else None

        global_config = get_global_config_dict()
        provider = create_provider(resolve_provider_config(provider_ref, global_config))
        try:
            if provider.name != "local" and self.config.model_sidecar is None:
                # The runner calls the model server from the sandbox, which cannot reach a loopback address.
                sandbox_server_url(self.config.model_server.name, require_reachable=True)
            if owns_sandbox:
                sandbox = AsyncSandbox(provider)
                sandbox_config = self.config.sandbox_config.copy()
                # Provider TTLs outlive this server; reserve ten minutes for setup/cleanup overhead.
                sandbox_config.setdefault(
                    "ttl_s",
                    self.config.sandbox_install_timeout_seconds + self.config.sandbox_runner_timeout_seconds + 600,
                )
                if self.config.model_sidecar is not None:
                    # A lender declares the sidecar in its own spec; a sandbox started here declares it with the rest.
                    sandbox_config["sidecars"] = [
                        *sandbox_config.get("sidecars", []),
                        *self.config.model_sidecar.sidecars(),
                    ]
                await sandbox.start(SandboxSpec(**sandbox_config))
            else:
                sandbox = await AsyncSandbox.connect(connection.descriptor, provider=provider)
        except BaseException:
            await provider.aclose()
            raise
        state = StirrupSessionState(
            request=body,
            session=SandboxSession(
                sandbox=sandbox,
                workdir=workdir,
                session_dir=f"/tmp/nemo-gym-stirrup-sessions/{uuid4().hex}",
                owns_sandbox=owns_sandbox,
                harness="Stirrup",
            ),
            tool_access=tool_access,
            mcp_accesses=mcp_accesses,
            resources_cookies=dict(tool_access.cookies) if tool_access else {},
        )
        try:
            await state.install_runtime(timeout=self.config.sandbox_install_timeout_seconds)
            if self.config.model_sidecar is not None:
                state.session.model_sidecar = await start_model_sidecar(
                    sandbox,
                    global_config,
                    self.config.model_sidecar,
                    rollout_id=body.episode_id.capture_key,
                    on_launch=state.session.hold_model_sidecar,
                )
        except BaseException as error:
            try:
                await state.close(self.config.session_close_timeout_seconds)
            except BaseException:
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return state

    def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession | None:
        # A rollout stop (POST /rollouts/{rollout_id}/stop) ends the runner under its supervisor, as at the deadline;
        # the runner reports the run so far, with the turn that was running.
        return state.session if isinstance(state, StirrupSessionState) else None

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, StirrupSessionState):
            raise TypeError("Expected Stirrup session state")
        await state.close(self.config.session_close_timeout_seconds)
        observations = _observations(state.session.artifacts, self.config.model_server)
        if (gap := state.session.model_sidecar_gap()) is not None:
            observations.gaps.append(gap)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=observations,
            resources_cookies=state.resources_cookies,
        )

    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Use the SDK HTTP status retained by the sandbox runner; never infer it from error text."""
        status = native_result.get("model_error_status")
        if native_result.get("model_error") and type(status) is int and 400 <= status <= 599:
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)
        if native_result.get("invalid_output"):
            # Output of the policy model the harness cannot use: graded as the model's result, never retried.
            return AgentOutcome(failure_kind=AGENT_INVALID_OUTPUT)
        return super().classify_outcome(native_result)

    async def _run_sandbox_episode(
        self, body: NeMoGymResponseCreateParamsNonStreaming, state: StirrupSessionState
    ) -> NeMoGymResponse:
        params = body.model_dump(mode="json")
        # The web tools the runner answers need no tool access, unless their API is a resources server route.
        web = self.config.web_tools
        answered_here = {web.search_tool, web.fetch_tool} if web and not web.base_url.startswith("/") else set()
        if {tool.get("name") for tool in params["tools"] or []} - answered_here and state.tool_access is None:
            raise HTTPException(422, "The request has tools, but the session grants no tool access to call them")
        mismatched = mismatched_web_tools(web, params["tools"] or []) if web else []
        if mismatched:
            raise HTTPException(
                422,
                f"web_tools cannot answer {mismatched}: the runner reads only query for search and url for fetch, "
                "and these tools take other parameters",
            )
        # Checked here, before the runner starts, so a request that can never run is a terminal 422 and not a
        # retryable 500 that re-seeds a sandbox and installs the runtime again.
        try:
            messages_from_input(params["input"], params["instructions"])
        except (ValueError, NotImplementedError) as error:
            raise HTTPException(422, str(error)) from error
        missing = set(self.config.finish_tool_names or []) - {tool["name"] for tool in params["tools"] or []}
        if missing:
            raise HTTPException(422, f"Finish tools {sorted(missing)} are not among the request's tools")
        max_completion_tokens_cap = self.config.max_completion_tokens_cap
        if body.max_output_tokens is not None:
            max_completion_tokens_cap = min(max_completion_tokens_cap, body.max_output_tokens)
        model_name = body.model or "default"
        model_base_url = self.resolve_model_base_url(
            self.config.model_server.name, state.request.episode_id.capture_key
        )
        if state.session.model_sidecar is not None:
            model_base_url = state.session.model_sidecar.local_url(model_base_url)
        payload = {
            "input": params["input"],
            "instructions": "\n\n".join(filter(None, [self.config.system_prompt, params["instructions"]])) or None,
            "tools": params["tools"],
            "finish_tool_names": self.config.finish_tool_names,
            "web_tools": self.web_tools_settings,
            "finish_reason_as_answer": self.config.finish_reason_as_answer,
            "mcp_accesses": [
                access.model_dump(mode="json", include={"name", "required", "connection"})
                for access in state.mcp_accesses
            ],
            "code_exec": self.config.code_exec,
            "view_image": self.config.view_image,
            "view_image_roots": self.config.view_image_roots,
            "tool_access": state.tool_access.model_dump(mode="json") if state.tool_access else None,
            "workdir": state.session.workdir,
            "stop_request_path": state.session.stop_request_path,
            "max_turns": self.config.agent_max_turns,
            "min_compaction_summary_words": self.config.min_compaction_summary_words,
            "context_summarization_cutoff": self.config.context_summarization_cutoff,
            "client": {
                "model": model_name,
                # The sandbox reaches the Model Server, or its sidecar; the rollout prefix keeps its calls correlated.
                "base_url": model_base_url,
                "max_tokens": self.config.context_window_tokens,
                "completion_token_buffer": self.config.completion_token_buffer,
                "image_token_estimate": self.config.image_token_estimate,
                "temperature": self.config.temperature if body.temperature is None else body.temperature,
                "top_p": self.config.top_p if body.top_p is None else body.top_p,
                "enable_thinking": self.config.enable_thinking,
                "max_completion_tokens_cap": max_completion_tokens_cap,
                "min_completion_tokens": self.config.min_completion_tokens,
                "prompt_estimator_truncate_history_thinking": self.config.prompt_estimator_truncate_history_thinking,
                "truncation_recovery": self.config.truncation_recovery,
                "context_overflow_recovery": self.config.context_overflow_recovery,
                "strip_unparsed_tool_blocks": self.config.strip_unparsed_tool_blocks,
            },
        }
        # A task row's own budget shortens the run; it never extends the configured one.
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.sandbox_runner_timeout_seconds)
        try:
            output = await state.execute(
                payload,
                timeout=timeout,
                close_timeout=self.config.session_close_timeout_seconds,
            )
        except TimeoutError:
            # The runner normally stops at the deadline (or on a rollout stop, which ends it as at the deadline) and
            # writes its partial report. If the supervisor overran too, the episode is still a timeout when that
            # report is there, and an infrastructure failure when not.
            artifacts = state.session.artifacts
            if not (isinstance(artifacts, dict) and artifacts.get("stop_reason") == "wall_time"):
                raise
            state.resources_cookies = artifacts["resources_cookies"]
            output = artifacts
        stop_reason = output["stop_reason"]
        if stop_reason == "wall_time" and state.session.expired:
            # The supervisor ends a run a rollout stop asked for as at its deadline; ng_rollout_stop says so instead.
            stop_reason = None
        usage = _usage(output["usages"])
        if usage is None and output.get("model_error") and not output["observations"]["model_response_ids"]:
            # The only request was rejected before any processing: a known zero. A request killed in flight may
            # have used tokens, so that case stays unknown.
            usage = _zero_usage()
        response = NeMoGymResponse(
            id=f"stirrup-{state.request.episode_id.capture_key}",
            created_at=int(time.time()),
            model=model_name,
            object="response",
            output=output["input_items"] + output["output_items"],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            metadata={
                "elapsed_seconds": str(output["elapsed_seconds"]),
                AGENT_TIMEOUT_METADATA_KEY: str(timeout),
                **({"stop_reason": stop_reason} if stop_reason else {}),
                # A stop after the finish tool accepted an answer whose acknowledgement the output lacks; graders must
                # not score the episode as a no-answer.
                **({"finish_accepted_unreported": "true"} if output.get("finish_accepted") else {}),
            },
            status=output["observations"]["status"],
            error=ResponseError(code="server_error", message=output["model_error"])
            if output.get("model_error")
            else None,
            usage=usage,
        )
        # A run a rollout stop ended keeps its incomplete status (a stop once the task has ended: completed) and
        # carries the stop's marker.
        return self.report_rollout_stop(self.report_outcome(response, output), state.session)

    # FastAPI injects the request carrying the session id in addition to the base agent's body.
    async def responses(  # type: ignore[override]
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        agent_session_id = self._agent_session_id_from_request(request)
        if agent_session_id is None:
            raise AgentSessionConflictError("Stirrup runs only in agent sessions; use an environment server")
        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        state = self._require_agent_session(agent_session_id)
        if not isinstance(state, StirrupSessionState):
            raise TypeError("Expected Stirrup session state")
        if state.request.episode_id.capture_key != rollout_id:
            raise AgentSessionConflictError("Agent-session episode_id does not match the rollout route")
        if state.task is None:
            # No await until the task and its request binding are installed.
            state.activation_request = body.model_copy(deep=True)

            async def activate() -> NeMoGymResponse:
                async with self.sem:
                    return await self._run_sandbox_episode(body, state)

            state.task = asyncio.create_task(activate())
        elif body != state.activation_request:
            raise AgentSessionConflictError("Stirrup sandbox sessions support one activation; retry the same request")
        # Session close owns cancellation; a disconnected waiter must not cancel the activation.
        return (await asyncio.shield(state.task)).model_copy(deep=True)


if __name__ == "__main__":
    StirrupAgentWrapper.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = StirrupAgentWrapper.run_webserver()  # noqa: F401
