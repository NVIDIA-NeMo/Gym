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

"""CVDP simple and sandboxed-harness agent."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping
from pathlib import Path
from time import time
from typing import Any, Dict, List, Literal, Optional

from fastapi import Request, Response
from pydantic import ConfigDict, Field, ValidationError

from nemo_gym import PARENT_DIR
from nemo_gym.agents import (
    BaseResponsesAPIAgentConfig,
    Body,
    SimpleResponsesAPIAgent,
)
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import (
    TASK_INDEX_KEY_NAME,
    AggregateMetrics,
    AggregateMetricsRequest,
    ModelServerRef,
    ResourcesServerRef,
    get_first_server_config_dict,
)
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_ROUTE_FAILED,
    FailureBoundary,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseUsage,
    NgFailureEvent,
    RequestFailureLog,
    accumulate_response_usage,
    observe_scored_despite_failure,
)
from nemo_gym.data.task_materialization import TASK_ID_FIELDS
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxSpec,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import (
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
)
from nemo_gym.trajectory import (
    AgentInvocation,
    ModelCallRef,
    ObservationGap,
    TrajectoryRecord,
    TrajectoryTurn,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.utils.install_lock import async_install_lock, install_lock
from resources_servers.cvdp.repository_workspace import resolve_archive


_DEFAULT_HARVEST_GLOBS = ["docs/**/*", "rtl/**/*", "verif/**/*"]
_GENERATED_WORKSPACE_DIRS = {"rundir", "__pycache__", ".cache", ".pytest_cache"}

_RUNNER_SOURCE_PATH = Path(__file__).with_name("sandbox_entrypoint.py")
# Carries the model-call evidence of one /v1/responses self-call back to /run, which removes it before /verify.
_INTERNAL_TRAJECTORY_KEY = "_ng_trajectory"
# False on a /v1/responses reply whose usage is a partial sum over its calls; /run removes it before /verify.
_INTERNAL_USAGE_COMPLETE_KEY = "_ng_usage_complete"

DEPS_ROOT = Path(__file__).parent / "deps"
# With num_workers > 1, every worker builds the runtime on its first rollout, into the same paths under DEPS_ROOT.
# The build steps take this lock file in the directory they write to,
# so one worker builds while the others wait and then reuse its result.
DEPS_LOCK_NAME = ".setup.lock"

_ARCHES = {
    "amd64": ("amd64", "x86_64-unknown-linux-gnu", "linux-x64"),
    "x64": ("amd64", "x86_64-unknown-linux-gnu", "linux-x64"),
    "x86-64": ("amd64", "x86_64-unknown-linux-gnu", "linux-x64"),
    "x86_64": ("amd64", "x86_64-unknown-linux-gnu", "linux-x64"),
    "arm64": ("arm64", "aarch64-unknown-linux-gnu", "linux-arm64"),
    "aarch64": ("arm64", "aarch64-unknown-linux-gnu", "linux-arm64"),
}


def agent_key(agent_server_module: str) -> str:
    """responses_api_agents.hermes_agent.app maps to hermes_agent, the deps-script key."""
    parts = agent_server_module.split(".")
    return parts[-2] if len(parts) >= 2 else agent_server_module


def _agent_route_failed(reason: str, operation: str) -> NgFailureEvent:
    return NgFailureEvent(
        boundary="agent",
        failure_kind=AGENT_ROUTE_FAILED,
        failure_reason=reason,
        operation=operation,
        stage="agent",
    )


def load_runner_source() -> str:
    """Return the guest entrypoint source."""
    return _RUNNER_SOURCE_PATH.read_text(encoding="utf-8")


def normalize_deps_arch(arch: str) -> tuple[str, str, str]:
    """Return cache label, python-build-standalone arch, and Node arch."""
    key = arch.lower().replace("_", "-")
    if "/" in key:
        key = key.rsplit("/", 1)[-1]
    if key not in _ARCHES:
        raise ValueError(f"unsupported sandbox target architecture for agent deps: {arch!r}")
    return _ARCHES[key]


def host_deps_arch_label() -> str:
    return normalize_deps_arch(os.uname().machine)[0]


def deps_recipe_key(*paths: Path, values: tuple[str, ...] = ()) -> str:
    """stable hash of the deps-install inputs so a prefix is reused until its recipe changes."""
    blob = b"".join(p.read_bytes() for p in paths if p.exists()) or b"no-script"
    if values:
        blob += b"\0" + b"\0".join(value.encode("utf-8") for value in values)
    return hashlib.sha256(blob).hexdigest()


def agent_pin_files(key: str) -> tuple[Path, ...]:
    """The agent's own pins and build scripts that its deps script reads, e.g. Hermes' source pin in pyproject.toml.

    A pin bump must rebuild the prefix: Hermes refuses a prefix built from another source.
    """
    agent_dir = Path(__file__).resolve().parents[1] / key
    return (agent_dir / "pyproject.toml", *sorted((agent_dir / "scripts").glob("*.py")))


def deps_build_env(deps_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Give dependency installers private state outside the archived runtime."""
    build_dir = deps_dir.parent / f".{deps_dir.name}-build"
    cache_dir = build_dir / "cache"
    temp_dir = build_dir / "tmp"
    home_dir = build_dir / "home"
    for path in (cache_dir, temp_dir, home_dir):
        path.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "DEPS_DIR": str(deps_dir),
            "NEMO_GYM_ROOT": str(PARENT_DIR),
            "HOME": str(home_dir),
            "PYTHONPATH": "",
            "PIP_CACHE_DIR": str(cache_dir / "pip"),
            "NPM_CONFIG_CACHE": str(cache_dir / "npm"),
            "UV_CACHE_DIR": str(cache_dir / "uv"),
            "XDG_CACHE_HOME": str(cache_dir),
            "TMPDIR": str(temp_dir),
        }
    )
    if extra:
        env.update(extra)
    return env


def harvest(workdir: Path, globs: list[str], *, seeded: dict[str, str] | None = None) -> dict[str, str]:
    """Collect changed text files under workdir that match any glob."""
    workdir = Path(workdir)
    seeded = seeded or {}
    produced: dict[str, str] = {}
    for pattern in globs:
        for fpath in sorted(workdir.glob(pattern)):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(workdir).as_posix()
            if _is_harness_path(rel) or any(
                part in _GENERATED_WORKSPACE_DIRS for part in fpath.relative_to(workdir).parts
            ):
                continue
            if fpath.is_symlink() or not fpath.resolve().is_relative_to(workdir.resolve()):
                continue
            if rel in produced:
                continue
            try:
                content = fpath.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if seeded.get(rel) == content:
                continue  # unchanged context file
            produced[rel] = content
    return produced


def _is_harness_path(rel: str) -> bool:
    """True for paths that belong to the hidden grading harness and must never be
    seeded into the agent workspace (the test scripts in ``src/`` and the compose
    file)."""
    norm = rel.replace("\\", "/").strip("/")
    return (
        norm == "src"
        or norm.startswith("src/")
        or norm == "docker-compose.yml"
        or norm.endswith("/docker-compose.yml")
    )


def _safe_rel(rel: str) -> bool:
    """reject absolute paths or ones that escape the workspace via ..."""
    if rel.startswith("/"):
        return False
    parts = Path(rel).parts
    return ".." not in parts


class CVDPAgentConfig(BaseResponsesAPIAgentConfig):
    """Configuration for simple or agentic CVDP execution."""

    # flavor selector: simple (model emits code directly) vs agentic (harness in a sandbox).
    simple_agent: bool = False

    resources_server: ResourcesServerRef
    # required for the simple flavor; optional for agentic (a harness may bring its own model
    # endpoint, e.g. claude_code via anthropic_base_url/api_key in agent_kwargs). When set for
    # agentic, its URL is passed into the sandbox as NV_MODEL_URL.
    model_server: Optional[ModelServerRef] = None

    # --- simple flavor ---
    max_steps: Optional[int] = None
    llm_parse_retries: int = 3  # Retry model+verify on parse failure or model error (mirrors CVDP LLM_RETRY_COUNT)

    # --- agentic flavor ---
    concurrency: int = 8
    system_prompt: Optional[str] = None
    timeout: int = 1800

    agent_server_module: str = "responses_api_agents.claude_code_agent.app"
    agent_server_class: str = "ClaudeCodeAgent"
    agent_config_class: str = "ClaudeCodeAgentConfig"
    agent_kwargs: Dict[str, Any] = Field(default_factory=dict)

    image: str = "nvidia/cvdp-sim:v1.0.0"
    sandbox_provider: str | Dict[str, Any] = Field(default_factory=lambda: {"apptainer": {}})
    sandbox_spec: Dict[str, Any] = Field(default_factory=dict)
    container_workdir: str = "/code"
    harvest_globs: list[str] = _DEFAULT_HARVEST_GLOBS
    deps_provision: Literal["archive", "baked"] = "archive"
    prepared_repository_dir: str = ""


class CVDPAgentRunRequest(BaseRunRequest):
    # extra="allow" so verifier_metadata (and any other task fields) survive parsing and are
    # carried through to /verify. BaseRunRequest drops unknown fields, which would 422 /verify.
    model_config = ConfigDict(extra="allow")


class CVDPAgentVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class CVDPAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


class CVDPAgent(SimpleResponsesAPIAgent):
    """CVDP agent for simple and agentic execution."""

    config: CVDPAgentConfig
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # agentic-flavor runtime state (unused in the simple flavor)
    sem: Any = None
    _deps_dir: Any = None
    _deps_archive: Any = None
    _image: Any = None
    _sandbox_provider: Any = None
    _sandbox_metadata: Any = None
    _setup_lock: Any = None

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        self.sem = asyncio.Semaphore(self.config.concurrency)
        self._deps_dir = None
        self._deps_archive = None
        self._image = None
        self._sandbox_provider = resolve_provider_config(
            self.config.sandbox_provider,
            getattr(self.server_client, "global_config_dict", None),
        )
        self._sandbox_metadata = resolve_provider_metadata(
            self.config.sandbox_provider,
            getattr(self.server_client, "global_config_dict", None),
        )
        self._setup_lock = asyncio.Lock()
        if not self.config.simple_agent and not self.config.prepared_repository_dir:
            # Heavy-agentic repository tasks (prepared_repository_dir) have no session replacement yet.
            logging.getLogger(__name__).warning(
                "cvdp_agent's sandboxed-harness flavor (simple_agent: false) is deprecated. Run the same tasks "
                "through agent sessions with resources_servers/cvdp/configs/cvdp_agentic_{hermes,opencode,"
                'claude_code}.yaml; resources_servers/cvdp/README.md, "Migrating from cvdp_agent_generic_*", maps '
                "each legacy config and command to its replacement."
            )

    async def run(self, request: Request, body: CVDPAgentRunRequest):
        if self.config.simple_agent:
            return await self._run_simple(request, body)
        return await self._run_agentic(request, body)

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Proxy aggregate_metrics to the resources server, which owns the CVDP metrics."""
        if self.config.skip_verification:
            return await super().aggregate_metrics(body)
        response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/aggregate_metrics",
            json=body,
        )
        await raise_for_status(response)
        return AggregateMetrics.model_validate(await get_response_json(response))

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        # the simple flavor drives the model directly; the agentic flavor never calls this
        # (its run() boots a harness whose own responses() does the work).
        if not self.config.simple_agent:
            raise NotImplementedError("agentic CVDPAgent is driven via /run, not /responses")
        if self.config.model_server is None:
            raise RuntimeError("simple_agent mode requires model_server to be configured")

        body = body.model_copy(deep=True)

        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        collect_trajectory = self._model_call_capture_enabled() and isinstance(rollout_id, str)
        turns: list[TrajectoryTurn] = []
        gaps: list[ObservationGap] = []

        new_outputs = []
        usage = None
        usage_complete = True
        step = 0
        stop_reason = None
        model_server_cookies = None  # update the cookies on every model response
        resources_server_cookies = request.cookies  # update the cookies on every resources server response

        while True:
            step += 1
            new_body = body.model_copy(update={"input": body.input + new_outputs})

            turn_timestamp = time()
            model_response = await self.server_client.post(
                server_name=self.config.model_server.name,
                url_path=self.url_path_for_request("/v1/responses", request),
                json=new_body,
                cookies=model_server_cookies,
            )
            # We raise for status here since we expect model calls to always work.
            await raise_for_status(model_response)
            model_response_json = await get_response_json(model_response)
            model_server_cookies = model_response.cookies
            try:
                model_response = NeMoGymResponse.model_validate(model_response_json)
            except ValidationError as e:
                raise RuntimeError(
                    f"Received an invalid response from model server: {json.dumps(model_response_json)}"
                ) from e

            output = model_response.output
            new_outputs.extend(output)
            if collect_trajectory:
                try:
                    # The id the model server returned is the call this agent made; a call without one stays unowned.
                    refs = (
                        [ModelCallRef(model_ref=self.config.model_server, response_id=model_response.id)]
                        if model_response.id
                        else []
                    )
                    if not refs:
                        gaps.append(
                            ObservationGap(
                                code="model_call_reference_unavailable", invocation_id="root", detail=f"turn:{step}"
                            )
                        )
                    turns.append(
                        TrajectoryTurn(
                            invocation_id="root",
                            task_id="unscoped",
                            rollout_id=rollout_id,
                            turn_no=step,
                            timestamp=turn_timestamp,
                            question=new_body.input,
                            answer=[item for item in output if item.type != "reasoning"],
                            reasoning_content=[
                                item.model_dump(mode="json") for item in output if item.type == "reasoning"
                            ]
                            or None,
                            step_count=step,
                            model_calls=refs,
                        )
                    )
                except Exception as error:
                    # Evidence never changes the episode: an unrecordable turn is a gap, not a failed call.
                    gaps.append(
                        ObservationGap(
                            code="agent_observations_invalid",
                            invocation_id="root",
                            detail=f"turn:{step}:{type(error).__name__}",
                        )
                    )

            usage_complete = usage_complete and model_response.usage is not None
            usage = accumulate_response_usage(usage, model_response.usage)

            if model_response.incomplete_details and model_response.incomplete_details.reason == "max_output_tokens":
                stop_reason = "max_output_tokens"
                break

            all_fn_calls: List[NeMoGymResponseFunctionToolCall] = [o for o in output if o.type == "function_call"]
            all_output_messages: List[NeMoGymResponseOutputMessage] = [
                o for o in output if o.type == "message" and o.role == "assistant"
            ]
            if not all_fn_calls and all_output_messages:
                break

            if collect_trajectory and all_fn_calls:
                gaps.append(
                    ObservationGap(code="tool_timing_unavailable", invocation_id="root", detail=f"turn:{step}")
                )
            for output_function_call in all_fn_calls:
                api_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path=f"/{output_function_call.name}",
                    json=json.loads(output_function_call.arguments),
                    cookies=resources_server_cookies,
                    # The model named this path: without the run's token it reaches no route that requires it.
                    send_run_token=False,
                )
                # We don't raise for status here since it's a valid return for the API to error e.g. if the model outputs an invalid call or something.
                resources_server_cookies = api_response.cookies

                tool_response = NeMoGymFunctionCallOutput(
                    type="function_call_output",
                    call_id=output_function_call.call_id,
                    output=(await api_response.content.read()).decode(),
                )
                new_outputs.append(tool_response)

            # Check if max steps is not None and if we have exhausted it.
            if self.config.max_steps and step >= self.config.max_steps:
                stop_reason = "max_iterations"
                # The reward and the response sent to verification are unchanged; the cap is recorded as a limit that
                # ended the run, so the rollout is not mistaken for one that finished.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_LIMIT,
                    failure_reason=f"The run reached max_steps ({self.config.max_steps}) with tool calls still pending",
                    stage="agent",
                )
                break

        # Propogate any extra cookies necessary for downstream verification
        for k, v in (*resources_server_cookies.items(), *model_server_cookies.items()):
            response.set_cookie(k, v)

        model_response.output = new_outputs
        model_response.usage = usage
        evidence = {}
        if usage is not None and not usage_complete:
            # Only a partial sum needs the flag; a reply without usage already reports it as unknown.
            evidence[_INTERNAL_USAGE_COMPLETE_KEY] = False
        if collect_trajectory:
            # Record why this invocation ended without changing the model response sent to verification.
            if model_response.status == "failed" or model_response.error:
                status = "failed"
            elif stop_reason or model_response.incomplete_details or model_response.status == "incomplete":
                status = "incomplete"
            else:
                status = "completed" if model_response.status in (None, "completed") else "unknown"
            if stop_reason is None and model_response.incomplete_details:
                stop_reason = model_response.incomplete_details.reason
            evidence[_INTERNAL_TRAJECTORY_KEY] = TrajectoryRecord(
                task_id="unscoped",
                rollout_id=rollout_id,
                invocations=[AgentInvocation(invocation_id="root", status=status, stop_reason=stop_reason)],
                turns=turns,
                gaps=gaps,
            ).model_dump(mode="json")
        return model_response.model_copy(update=evidence) if evidence else model_response

    async def _run_simple(self, request: Request, body: CVDPAgentRunRequest) -> CVDPAgentVerifyResponse:
        cookies = request.cookies

        seed_session_response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=body.model_dump(),
            cookies=cookies,
        )
        await raise_for_status(seed_session_response)
        cookies = seed_session_response.cookies

        # Retry loop — mirrors CVDP's LLM_RETRY_COUNT in dataset_processor.py.
        # Re-calls the model and re-verifies on:
        #   1. Parse failure (resource server returns parse_failed=True)
        #   2. Model call exception (vllm/network error)
        task_id = (
            (body.verifier_metadata or {}).get("task_id")
            if isinstance(body.verifier_metadata, dict)
            else getattr(body.verifier_metadata, "task_id", None)
        )
        retries_left = self.config.llm_parse_retries
        # Evidence of every attempt, so the record owns the calls of retried attempts as well as the last one.
        rollout_id = self.rollout_id_from_run(body)
        collect_trajectory = self._model_call_capture_enabled() and rollout_id is not None
        turns: list[TrajectoryTurn] = []
        gaps: list[ObservationGap] = []
        attempt_usages: list[Optional[NeMoGymResponseUsage]] = []
        invocation: Optional[AgentInvocation] = None
        attempt = 0
        failure_log = RequestFailureLog.current()
        while True:
            attempt += 1
            replied = False
            # What this attempt swallows is told apart from what earlier attempts left in the request's log.
            known_events = set(failure_log.report.events) if failure_log is not None else set()
            try:
                response = await self.server_client.post(
                    server_name=self.config.name,
                    url_path=self.url_path_for_run("/v1/responses", body),
                    json=body.responses_create_params,
                    cookies=cookies,
                )
                await raise_for_status(response)
                cookies = response.cookies

                response_json = await get_response_json(response)
                # Removed before /verify, so the verifier receives the bytes it received without evidence.
                raw_trajectory = response_json.pop(_INTERNAL_TRAJECTORY_KEY, None)
                usage_complete = response_json.pop(_INTERNAL_USAGE_COMPLETE_KEY, True) is not False
                replied = True
                invocation = self._record_attempt(
                    attempt,
                    response_json.get("usage") if usage_complete else None,
                    raw_trajectory if collect_trajectory else None,
                    turns=turns,
                    gaps=gaps,
                    attempt_usages=attempt_usages,
                    collect_trajectory=collect_trajectory,
                )

                verify_request = CVDPAgentVerifyRequest.model_validate(body.model_dump() | {"response": response_json})

                verify_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/verify",
                    json=verify_request.model_dump(),
                    cookies=cookies,
                )
                await raise_for_status(verify_response)
                result = CVDPAgentVerifyResponse.model_validate(await get_response_json(verify_response))

                # Check for parse failure — resource server signals this when the
                # model produced output but RTL/code extraction failed.
                if getattr(result, "parse_failed", False) and retries_left > 0:
                    retries_left -= 1
                    print(f"[RETRY] parse_failed for task_id={task_id}, retries_left={retries_left}")
                    # This attempt's result is discarded, so what it swallowed (a step limit) must not mark the
                    # result of the attempt that is scored.
                    if failure_log is not None:
                        failure_log.discard_scored_despite_failures(known_events)
                    continue

                # Accounted outside the retry handler, so recording evidence can never start another attempt.
                break

            except Exception as e:
                if collect_trajectory and not replied:
                    gaps.append(
                        ObservationGap(
                            code="model_call_reference_unavailable", invocation_id="root", detail=f"attempt:{attempt}"
                        )
                    )
                if retries_left > 0:
                    retries_left -= 1
                    print(f"[RETRY] exception for task_id={task_id}, retries_left={retries_left}, error={e}")
                    if failure_log is not None:
                        failure_log.discard_scored_despite_failures(known_events)
                    continue
                raise
        return self._with_attempt_evidence(result, body, rollout_id, turns, gaps, attempt_usages, invocation)

    @staticmethod
    def _record_attempt(
        attempt: int,
        usage_json: Any,
        raw_trajectory: Any,
        *,
        turns: list[TrajectoryTurn],
        gaps: list[ObservationGap],
        attempt_usages: list[Optional[NeMoGymResponseUsage]],
        collect_trajectory: bool,
    ) -> Optional[AgentInvocation]:
        """Keep one replied attempt's usage and turns, and return its observed invocation outcome."""
        try:
            attempt_usages.append(NeMoGymResponseUsage.model_validate(usage_json) if usage_json is not None else None)
        except Exception:
            attempt_usages.append(None)
        if not collect_trajectory:
            return
        if not isinstance(raw_trajectory, dict):
            gaps.append(
                ObservationGap(
                    code="model_call_reference_unavailable", invocation_id="root", detail=f"attempt:{attempt}"
                )
            )
            return
        try:
            attempt_trajectory = TrajectoryRecord.model_validate(raw_trajectory)
        except Exception as error:
            gaps.append(
                ObservationGap(
                    code="agent_observations_invalid",
                    invocation_id="root",
                    detail=f"attempt:{attempt}:{type(error).__name__}",
                )
            )
            return
        offset = len(turns)
        turns.extend(
            turn.model_copy(update={"turn_no": offset + n, "step_count": offset + n})
            for n, turn in enumerate(attempt_trajectory.turns, start=1)
        )
        gaps.extend(attempt_trajectory.gaps)
        return next((item for item in attempt_trajectory.invocations if item.invocation_id == "root"), None)

    def _with_attempt_evidence(
        self,
        result: CVDPAgentVerifyResponse,
        body: CVDPAgentRunRequest,
        rollout_id: Optional[str],
        turns: list[TrajectoryTurn],
        gaps: list[ObservationGap],
        attempt_usages: list[Optional[NeMoGymResponseUsage]],
        invocation: Optional[AgentInvocation],
    ) -> CVDPAgentVerifyResponse:
        """Account the verified result for every attempt that reached a reply, after verification ran.

        The response stays the last attempt's. With retries, its usage becomes the episode total that rollout health
        compares against the owned calls; it is unknown when any finished call's usage is missing.
        """
        if len(attempt_usages) > 1 or None in attempt_usages:
            total: Optional[NeMoGymResponseUsage] = None
            if None not in attempt_usages:
                for usage in attempt_usages:
                    total = accumulate_response_usage(total, usage)
            result.response.usage = total
        if rollout_id is None or not self._model_call_capture_enabled():
            return result
        try:
            return result.model_copy(
                update={
                    "ng_trajectory": self._trajectory(body, rollout_id, invocation, turns, gaps).model_dump(
                        mode="json"
                    )
                }
            )
        except Exception:
            # Without a valid trajectory the record keeps no ownership evidence, as before this agent reported any.
            return result

    @staticmethod
    def _trajectory(
        body: CVDPAgentRunRequest,
        rollout_id: str,
        invocation: Optional[AgentInvocation],
        turns: list[TrajectoryTurn],
        gaps: list[ObservationGap],
    ) -> TrajectoryRecord:
        fields = body.model_dump()
        task_id = next(
            (str(fields[key]) for key in TASK_ID_FIELDS if fields.get(key) is not None),
            str(fields.get(TASK_INDEX_KEY_NAME, "unknown")),
        )
        invocation = (invocation or AgentInvocation(invocation_id="root")).model_copy(
            update={"model_calls": [ref for turn in turns for ref in turn.model_calls]}
        )
        return TrajectoryRecord(
            task_id=task_id,
            rollout_id=rollout_id,
            invocations=[invocation],
            turns=[turn.model_copy(update={"task_id": task_id, "rollout_id": rollout_id}) for turn in turns],
            gaps=gaps,
        )

    def _provision_deps(self) -> Path:
        """Install the configured agent's portable dependency prefix once."""
        key = agent_key(self.config.agent_server_module)
        scripts_dir = Path(__file__).parent / "setup_scripts"
        target, python_arch, node_arch = self._deps_target_arch()
        deps_dir = DEPS_ROOT / f"{key}-{target}"
        script = scripts_dir / f"{key}_deps.sh"
        sentinel = deps_dir / ".installed"
        # fingerprint the per-harness script AND the shared helper it sources, so editing
        # either one invalidates cached prefixes and forces a rebuild.
        arch_env = {"ARCH": python_arch, "NODE_ARCH": node_arch}
        recipe = deps_recipe_key(
            script,
            scripts_dir / "_portable_python.sh",
            *agent_pin_files(key),
            values=(
                *(f"{name}={value}" for name, value in sorted(arch_env.items())),
                f"HERMES_SPEC={os.environ.get('HERMES_SPEC', '')}",
            ),
        )
        if sentinel.exists() and sentinel.read_text().strip() == recipe:
            return deps_dir
        if not script.exists():
            raise RuntimeError(f"no setup script for {key!r} at {script}")
        with install_lock(DEPS_ROOT / DEPS_LOCK_NAME):
            # Another worker may have finished the install while this one waited.
            if sentinel.exists() and sentinel.read_text().strip() == recipe:
                return deps_dir
            # The sentinel is written last,
            # so a prefix without a matching one is left from an interrupted or outdated install.
            # The setup scripts skip steps whose output already exists, so start again from an empty prefix.
            shutil.rmtree(deps_dir, ignore_errors=True)
            deps_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["bash", str(script)], env=deps_build_env(deps_dir, arch_env), check=True)
            sentinel.write_text(recipe)
        return deps_dir

    def _deps_target_arch(self) -> tuple[str, str, str]:
        """Return the runtime arch for the sandbox where the deps archive executes."""
        provider_options = self.config.sandbox_spec.get("provider_options", {}) or {}
        platform = provider_options.get("platform", {}) if isinstance(provider_options, dict) else {}
        arch = platform.get("arch") if isinstance(platform, dict) else None
        if arch is None and isinstance(self._sandbox_provider, dict) and "opensandbox" in self._sandbox_provider:
            # OpenSandbox defaults to linux/amd64 for these OCI images, even when the
            # scheduler host launching Gym is arm64.
            arch = "amd64"
        if arch is None:
            arch = os.uname().machine
        return normalize_deps_arch(str(arch))

    def _deps_needs_sandbox_build(self) -> bool:
        target, _python_arch, _node_arch = self._deps_target_arch()
        return (
            isinstance(self._sandbox_provider, dict)
            and "opensandbox" in self._sandbox_provider
            and target != host_deps_arch_label()
        )

    def _deps_recipe(self, key: str) -> tuple[Path, str]:
        scripts_dir = Path(__file__).parent / "setup_scripts"
        script = scripts_dir / f"{key}_deps.sh"
        if not script.exists():
            raise RuntimeError(f"no setup script for {key!r} at {script}")
        target, python_arch, node_arch = self._deps_target_arch()
        recipe = deps_recipe_key(
            script,
            scripts_dir / "_portable_python.sh",
            *agent_pin_files(key),
            values=(
                f"target={target}",
                f"ARCH={python_arch}",
                f"NODE_ARCH={node_arch}",
                f"HERMES_SPEC={os.environ.get('HERMES_SPEC', '')}",
            ),
        )
        return script, recipe

    def _build_nemo_gym_wheel(self, recipe: str) -> Path:
        wheel_dir = DEPS_ROOT / f".nemo-gym-wheel-{recipe[:16]}"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        wheels = sorted(wheel_dir.glob("nemo_gym-*.whl"))
        if wheels:
            return wheels[-1]
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(wheel_dir), str(PARENT_DIR)],
            check=True,
        )
        wheels = sorted(wheel_dir.glob("nemo_gym-*.whl"))
        if not wheels:
            raise RuntimeError(f"building nemo-gym wheel produced no wheel in {wheel_dir}")
        return wheels[-1]

    def _deps_build_spec(self, image: str) -> SandboxSpec:
        extra = dict(self.config.sandbox_spec)
        provider_options = dict(extra.pop("provider_options", {}) or {})
        metadata = dict(self._sandbox_metadata)
        metadata.update(extra.pop("metadata", {}) or {})
        return SandboxSpec(
            image=image,
            workdir="/tmp",
            metadata=metadata,
            provider_options=provider_options,
            **extra,
        )

    async def _provision_deps_in_sandbox(self, image: str) -> Path:
        """Build the portable runtime inside OpenSandbox when host and sandbox arch differ."""
        key = agent_key(self.config.agent_server_module)
        if key == "hermes_agent":
            # Its deps script builds the Hermes runtime with uv from the Gym checkout, which a task sandbox lacks.
            raise RuntimeError(
                "Hermes deps cannot be built inside a sandbox of another architecture; run CVDP on a host of the "
                f"sandbox's architecture ({self._deps_target_arch()[0]})"
            )
        script, recipe = self._deps_recipe(key)
        target, _python_arch, _node_arch = self._deps_target_arch()
        DEPS_ROOT.mkdir(parents=True, exist_ok=True)
        archive = DEPS_ROOT / f".{key}-{target}-{recipe[:16]}.tar.gz"
        if archive.exists():
            return archive
        async with async_install_lock(DEPS_ROOT / DEPS_LOCK_NAME):
            # Another worker may have built the archive while this one waited.
            if archive.exists():
                return archive
            await self._build_deps_archive_in_sandbox(image, script, recipe, archive)
        return archive

    async def _build_deps_archive_in_sandbox(self, image: str, script: Path, recipe: str, archive: Path) -> None:
        wheel = await asyncio.to_thread(self._build_nemo_gym_wheel, recipe)
        scripts_dir = script.parent
        remote_root = "/tmp/nemo-gym-agent-deps-build"
        remote_deps = "/tmp/nemo-gym-agent-deps"
        remote_archive = f"{remote_root}/agent-deps.tar.gz"
        spec = self._deps_build_spec(image)
        temporary = archive.with_suffix(".tmp")

        async with AsyncSandbox(self._sandbox_provider, spec) as box:
            await box.start()
            await box.exec(
                f"rm -rf {shlex.quote(remote_root)} {shlex.quote(remote_deps)} "
                f"&& mkdir -p {shlex.quote(remote_root)}/setup_scripts {shlex.quote(remote_deps)}",
                timeout_s=60,
            )
            await box.upload(scripts_dir / "_portable_python.sh", f"{remote_root}/setup_scripts/_portable_python.sh")
            await box.upload(script, f"{remote_root}/setup_scripts/{script.name}")
            await box.upload(wheel, f"{remote_root}/{wheel.name}")
            install = await box.exec(
                " ".join(
                    [
                        f"DEPS_DIR={shlex.quote(remote_deps)}",
                        "NEMO_GYM_ROOT=/tmp",
                        f"NEMO_GYM_WHEEL={shlex.quote(f'{remote_root}/{wheel.name}')}",
                        "bash",
                        shlex.quote(f"{remote_root}/setup_scripts/{script.name}"),
                    ]
                ),
                cwd="/tmp",
                timeout_s=max(self.config.timeout, 1800),
            )
            if install.return_code != 0:
                details = (install.stderr or install.stdout or "")[-2000:]
                raise RuntimeError(f"sandbox agent deps build failed with code {install.return_code}: {details}")
            pack = await box.exec(
                f"tar -czf {shlex.quote(remote_archive)} -C {shlex.quote(remote_deps)} .",
                timeout_s=600,
            )
            if pack.return_code != 0:
                details = (pack.stderr or pack.stdout or "")[-1000:]
                raise RuntimeError(f"sandbox agent deps archive failed with code {pack.return_code}: {details}")
            await box.download(remote_archive, temporary)
        temporary.replace(archive)

    def _resolve_image(self) -> str:
        """Validate and normalize the configured image reference."""
        image = self.config.image.strip()
        is_apptainer = "apptainer" in self._sandbox_provider
        if image.endswith(".sif") or image.startswith(("/", ".")):
            if not is_apptainer:
                raise ValueError("local or .sif images require the Apptainer sandbox provider")
            return image
        if "://" in image and not image.startswith("docker://"):
            if not is_apptainer:
                raise ValueError(f"image URI {image!r} is not portable. Use a bare OCI image reference")
            return image
        return image.removeprefix("docker://")

    def _archive_deps(self, deps_dir: Path) -> Path:
        """Package the portable harness runtime once."""
        sentinel = deps_dir / ".installed"
        recipe = sentinel.read_text().strip()
        archive = deps_dir.parent / f".{deps_dir.name}-{recipe[:16]}.tar.gz"
        if archive.exists() and archive.stat().st_mtime >= sentinel.stat().st_mtime:
            return archive
        with install_lock(deps_dir.parent / DEPS_LOCK_NAME):
            # Another worker may have packed the archive while this one waited.
            if archive.exists() and archive.stat().st_mtime >= sentinel.stat().st_mtime:
                return archive
            temporary = archive.with_suffix(".tmp")
            with tarfile.open(temporary, "w:gz", compresslevel=1) as tar:
                for child in sorted(deps_dir.iterdir()):
                    tar.add(child, arcname=child.name)
            temporary.replace(archive)
        return archive

    def _model_url(self) -> str:
        if not self.config.model_server:
            return ""
        cfg = get_first_server_config_dict(self.server_client.global_config_dict, self.config.model_server.name)
        return self.server_client._build_server_base_url(cfg)

    def _seed_files(
        self, workdir: str, context_files: Dict[str, str], harness_files: Optional[dict]
    ) -> Dict[str, str]:
        """Select safe context files for the workspace."""
        forbidden = set(harness_files or {})
        out: Dict[str, str] = {}
        for rel, content in (context_files or {}).items():
            if content is None or rel in forbidden or _is_harness_path(rel) or not _safe_rel(rel):
                continue
            out[f"{workdir.rstrip('/')}/{rel}"] = content
        return out

    def _build_spec(self, body: BaseRunRequest, instruction: str, files: Dict[str, str], image: str) -> SandboxSpec:
        wd = self.config.container_workdir
        extra = dict(self.config.sandbox_spec)
        provider_options = dict(extra.pop("provider_options", {}) or {})
        metadata = dict(self._sandbox_metadata)
        metadata.update(extra.pop("metadata", {}) or {})
        traj = self._traj_dir()
        return SandboxSpec(
            image=image,
            workdir=wd,
            env={
                # The harness in the sandbox sends no traceparent: the URL carries the rollout prefix and this run's span.
                "NV_MODEL_URL": self.base_url_for_run(self._model_url(), body) if self._model_url() else "",
                # Hermes sends compression calls here, without this run's sampling values.
                "NV_UNTRAINED_MODEL_URL": (
                    self.base_url_for_run(self._model_url(), body, trained=False) if self._model_url() else ""
                ),
                "NV_MODEL_NAME": body.responses_create_params.model or "model",
                "NV_AGENT_KWARGS": json.dumps(self.config.agent_kwargs),
                "NV_AGENT_HOME": f"{wd.rstrip('/')}/.home",
                "NV_SYSTEM_PROMPT": self.config.system_prompt or "",
                "NV_TRAJ_DIR": traj,
                "NV_AGENT_MODULE": self.config.agent_server_module,
                "NV_AGENT_CLASS": self.config.agent_server_class,
                "NV_AGENT_CFG_CLASS": self.config.agent_config_class,
                "NV_AGENT_DEPS_DIR": self._agent_deps_dir(),
            },
            files={
                f"{traj}/instruction.txt": instruction,
                f"{traj}/agent_runner.py": load_runner_source(),
                **files,
            },
            metadata=metadata,
            provider_options=provider_options,
            **extra,
        )

    def _traj_dir(self) -> str:
        """Return the trajectory directory."""
        return f"{self.config.container_workdir.rstrip('/')}/.nv"

    def _agent_deps_dir(self) -> str:
        if self.config.deps_provision == "archive":
            return f"{self.config.container_workdir.rstrip('/')}/.agent_deps"
        return "/agent_deps_mount"

    def _failed_agentic_response(
        self,
        body: CVDPAgentRunRequest,
        error: str,
        *,
        return_code: int | None = None,
    ) -> CVDPAgentVerifyResponse:
        """Return a zero-reward rollout for a per-task harness failure."""
        meta = (body.model_extra or {}).get("verifier_metadata") or {}
        categories = meta.get("categories") or []
        response = NeMoGymResponse(
            id="cvdp-agent-error",
            created_at=0.0,
            model=body.responses_create_params.model or "error",
            object="response",
            output=[],
            tools=[],
            parallel_tool_calls=False,
            tool_choice="auto",
        )
        print(f"[CVDP AGENT ERROR] task_id={meta.get('task_id')}: {error}", flush=True)
        return CVDPAgentVerifyResponse(
            **body.model_dump(),
            response=response,
            reward=0.0,
            task_id=meta.get("task_id"),
            category=categories[0] if categories else None,
            difficulty=meta.get("difficulty"),
            container_exit_code=return_code,
            container_stderr=error,
        )

    async def _remote_harvest(
        self,
        box: AsyncSandbox,
        workdir: str,
        globs: list[str],
        seeded: Dict[str, str],
        mirror: Path,
    ) -> dict:
        """Download files matching the harvest globs."""
        if not globs:
            return {}
        roots = {g.split("/")[0] for g in globs}
        dirs = sorted({"." if any(char in root for char in "*?[") else root for root in roots})
        listing = await box.exec(
            f"cd {shlex.quote(workdir)} && find {' '.join(shlex.quote(d) for d in dirs)} -type f 2>/dev/null"
        )
        # find exits 1 when an optional harvest directory is absent (a genuine miss); anything else is a sandbox fault.
        if listing.error_type or listing.return_code not in (0, 1):
            raise _agent_route_failed(
                f"harvest listing failed: error_type={listing.error_type} return_code={listing.return_code}: "
                f"{(listing.stderr or '')[-500:]}",
                "agent.harvest",
            )
        rels = [line.strip().removeprefix("./") for line in (listing.stdout or "").splitlines() if line.strip()]
        for rel in rels:
            if (
                not _safe_rel(rel)
                or _is_harness_path(rel)
                or any(part in _GENERATED_WORKSPACE_DIRS for part in Path(rel).parts)
            ):
                continue
            dest = mirror / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                await box.download(f"{workdir.rstrip('/')}/{rel}", dest)
            except Exception as error:
                # The file was just listed, so a failed download is a transport fault, not an absent file.
                raise _agent_route_failed(f"harvest download of {rel} failed: {error}", "agent.harvest") from error
        return harvest(mirror, globs, seeded=seeded)

    async def _run_agentic(self, request: Request, body: CVDPAgentRunRequest) -> CVDPAgentVerifyResponse:
        meta = (body.model_extra or {}).get("verifier_metadata") or {}
        context_files = meta.get("context_files") or {}
        target_files = meta.get("target_files") or []
        wd = self.config.container_workdir
        repository_digest = meta.get("repository_workspace_sha256")
        repository_archive = None
        if repository_digest:
            try:
                repository_archive = await asyncio.to_thread(
                    resolve_archive, self.config.prepared_repository_dir, repository_digest
                )
            except (OSError, ValueError) as error:
                raise _agent_route_failed(f"Heavy repository preparation failed: {error}", "agent.setup") from error
        # Track the visible project roots, as CVDP's agentic runner does. New roots
        # absent from the initial workspace are not inferred from reference targets.
        harvest_globs = list(self.config.harvest_globs)
        for rel in context_files:
            if _safe_rel(rel) and not _is_harness_path(rel) and not rel.startswith("."):
                pattern = rel.split("/", 1)[0] + "/**/*" if "/" in rel else rel
                if pattern not in harvest_globs:
                    harvest_globs.append(pattern)

        inp = body.responses_create_params.input
        instruction = (
            inp
            if isinstance(inp, str)
            else "\n\n".join(
                m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "") for m in (inp or [])
            )
        )

        async with self.sem:
            async with self._setup_lock:
                if self._image is None:
                    self._image = await asyncio.to_thread(self._resolve_image)
                if self.config.deps_provision == "archive" and self._deps_archive is None:
                    if self._deps_needs_sandbox_build():
                        self._deps_archive = await self._provision_deps_in_sandbox(self._image)
                    else:
                        self._deps_dir = await asyncio.to_thread(self._provision_deps)
                        self._deps_archive = await asyncio.to_thread(self._archive_deps, self._deps_dir)
            deps_archive = self._deps_archive
            image = self._image
            seeded = self._seed_files(wd, context_files, meta.get("harness_files"))
            spec = self._build_spec(body, instruction, seeded, image)
            if repository_archive:
                spec.files[f"{self._traj_dir()}/repository_workspace.py"] = (
                    Path(__file__).resolve().parents[2] / "resources_servers/cvdp/repository_workspace.py"
                ).read_text()

            async with AsyncSandbox(self._sandbox_provider, spec) as box:
                traj = self._traj_dir()
                agent_deps_dir = self._agent_deps_dir()
                agent_python = shlex.quote(f"{agent_deps_dir}/bin/python")

                async def setup_runtime(sandbox: AsyncSandbox) -> None:
                    if self.config.deps_provision == "archive":
                        deps_archive_path = f"{traj}/agent-deps.tar.gz"
                        directory = await sandbox.exec(f"mkdir -p {shlex.quote(agent_deps_dir)}", timeout_s=30)
                        if directory.error_type or directory.return_code != 0:
                            raise RuntimeError(f"agent runtime directory creation failed: {directory.stderr or ''}")
                        await sandbox.upload(deps_archive, deps_archive_path)
                        unpack = await sandbox.exec(
                            f"tar -xzf {shlex.quote(deps_archive_path)} -C {shlex.quote(agent_deps_dir)}",
                            timeout_s=600,
                        )
                        if unpack.error_type or unpack.return_code != 0:
                            raise RuntimeError(f"agent runtime extraction failed: {(unpack.stderr or '')[-500:]}")
                    elif self.config.deps_provision == "baked":
                        runtime = await sandbox.exec(f"test -x {shlex.quote(agent_deps_dir)}/bin/python", timeout_s=30)
                        if runtime.error_type or runtime.return_code != 0:
                            raise RuntimeError(f"sandbox image does not contain {agent_deps_dir}/bin/python")

                if repository_archive:

                    async def setup_repository(sandbox: AsyncSandbox) -> None:
                        # Repository helpers use the same portable runtime as the harness.
                        await setup_runtime(sandbox)
                        await sandbox.upload(repository_archive, f"{traj}/repository.tar.gz")
                        command = (
                            f"{agent_python} {shlex.quote(traj + '/repository_workspace.py')} restore "
                            f"{shlex.quote(wd)} {shlex.quote(traj + '/before.json')} "
                            f"--archive {shlex.quote(traj + '/repository.tar.gz')}"
                        )
                        result = await sandbox.exec(command, timeout_s=600)
                        if result.error_type or result.return_code != 0:
                            raise _agent_route_failed(
                                f"Heavy repository setup failed: {result.stderr or result.stdout}", "agent.setup"
                            )

                    await box.start_with_setup(None, setup_repository)
                else:
                    await box.start()
                    await setup_runtime(box)
                agent_result = await box.exec(
                    f"{shlex.quote(agent_deps_dir)}/bin/python {traj}/agent_runner.py",
                    cwd=wd,
                    timeout_s=self.config.timeout,
                )
                if (
                    agent_result.error_type not in (None, "timeout")
                    or agent_result.return_code is None
                    or agent_result.return_code < 0
                ):
                    # No exit status, a provider error or a signal kill (OOM) says nothing about the model's run.
                    raise _agent_route_failed(
                        f"sandbox harness could not be run to completion: error_type={agent_result.error_type} "
                        f"return_code={agent_result.return_code}: "
                        f"{(agent_result.stderr or agent_result.stdout or '')[-500:]}",
                        "agent.sandbox_exec",
                    )
                if agent_result.return_code != 0:
                    details = (agent_result.stderr or agent_result.stdout or "")[-2000:]
                    return self._failed_agentic_response(
                        body,
                        f"sandbox harness exited with code {agent_result.return_code}: {details}",
                        return_code=agent_result.return_code,
                    )

                with tempfile.TemporaryDirectory(prefix="cvdp_agent_run_") as scratch:
                    scratch_path = Path(scratch)
                    resp_local = scratch_path / "response.json"
                    try:
                        await box.download(f"{traj}/response.json", resp_local)
                        response = NeMoGymResponse.model_validate_json(resp_local.read_text())
                    except Exception as e:
                        # The harness exited 0 but its output is missing or unreadable: a sandbox or harness fault.
                        raise _agent_route_failed(
                            f"could not load harness response.json: {e}", "agent.download"
                        ) from e

                    repository_changes = None
                    if repository_archive:
                        collect = await box.exec(
                            f"{agent_python} {shlex.quote(traj + '/repository_workspace.py')} collect "
                            f"{shlex.quote(wd)} {shlex.quote(traj + '/before.json')} "
                            f"--archive {shlex.quote(traj + '/changes.tar.gz')}",
                            timeout_s=600,
                        )
                        if collect.error_type or collect.return_code != 0:
                            raise _agent_route_failed(
                                f"Heavy collection failed: {collect.stderr or collect.stdout}", "agent.harvest"
                            )
                        await box.download(f"{traj}/changes.tar.gz", scratch_path / "changes.tar.gz")
                        await box.download(f"{traj}/changes.tar.json", scratch_path / "changes.json")
                        repository_changes = json.loads((scratch_path / "changes.json").read_text())
                        repository_changes["archive"] = base64.b64encode(
                            (scratch_path / "changes.tar.gz").read_bytes()
                        ).decode("ascii")
                        rtl_files = {}
                        remaining_context = {}
                    else:
                        rtl_files = await self._remote_harvest(
                            box,
                            wd,
                            harvest_globs,
                            context_files,
                            scratch_path / "harvest",
                        )
                        # A deleted starting file must not be silently restored by the
                        # verifier when it reconstructs the final project workspace.
                        remaining_context = {
                            rel: content
                            for rel, content in context_files.items()
                            if not _safe_rel(rel)
                            or _is_harness_path(rel)
                            or rel.startswith(".")
                            or any(part in _GENERATED_WORKSPACE_DIRS for part in Path(rel).parts)
                            or (scratch_path / "harvest" / rel).is_file()
                        }
                        # always include declared targets that exist, even outside the harvested dirs
                        for tf in target_files:
                            if tf in rtl_files or not _safe_rel(tf):
                                continue
                            dest = scratch_path / "targets" / tf
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            target = f"{wd.rstrip('/')}/{tf}"
                            present = await box.exec(f"test -f {shlex.quote(target)}", timeout_s=30)
                            if present.error_type or present.return_code not in (0, 1):
                                raise _agent_route_failed(
                                    f"could not check target file {tf}: {present.error_type} {present.return_code}",
                                    "agent.download",
                                )
                            if present.return_code != 0:
                                continue  # the agent did not write this target: a genuine miss
                            try:
                                await box.download(target, dest)
                            except Exception as error:
                                raise _agent_route_failed(
                                    f"target file download of {tf} failed: {error}", "agent.download"
                                ) from error
                            try:
                                rtl_files[tf] = dest.read_text(encoding="utf-8")
                            except UnicodeDecodeError:
                                return self._failed_agentic_response(
                                    body, f"target file {tf} is not UTF-8"
                                ).model_copy(update={"response": response})

            payload = body.model_dump() | {"response": response.model_dump()}
            payload["verifier_metadata"] = meta | {"context_files": remaining_context}
            if repository_changes is not None:
                payload["repository_changes"] = repository_changes
            if rtl_files:
                payload["rtl_files"] = rtl_files
            verify_resp = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/verify",
                json=payload,
                cookies=request.cookies,
            )
            await raise_for_status(verify_resp)
            return await get_response_json(verify_resp)


if __name__ == "__main__":
    CVDPAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = CVDPAgent.run_webserver()  # noqa: F401
