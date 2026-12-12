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
import json
import logging
import re
import shlex
import socket
import subprocess
import tempfile
from asyncio import Semaphore, timeout
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from fastapi import Request
from omegaconf import ListConfig
from pydantic import ConfigDict, Field

from nemo_gym.agents import (
    BaseResponsesAPIAgentConfig,
    Body,
    SimpleResponsesAPIAgent,
    sandbox_server_url,
)
from nemo_gym.client import get_response_json, raise_for_status, trace_context_path_segment
from nemo_gym.config import ModelServerRef, ResourcesServerRef, get_first_server_config_dict
from nemo_gym.config.harness_version import hermes_source_spec
from nemo_gym.core import (
    EpisodeId,
    FailureBoundary,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NgFailureEvent,
    failure_kinds,
    observe_failure,
)
from nemo_gym.sandbox import (
    ConnectableProvider,
    SandboxCreateError,
    SandboxSpec,
    create_provider,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import (
    NEMO_GYM_MCP_METADATA_KEY,
    BaseRunRequest,
    BaseVerifyResponse,
    ResourcesCloseSessionRequest,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint, is_nemo_gym_fastapi_worker
from nemo_gym.utils.exception_inspection import error_to_http_status, provider_error_reason, sandbox_failure_prefix


LOG = logging.getLogger(__name__)
CLOSE_SESSION_TIMEOUT_S = 30.0
_RUN_CONTEXT: ContextVar[dict[str, Any]] = ContextVar("harness_agent_run_context", default={})

DEPRECATION_WARNING = (
    "DEPRECATED: harness_agent runs each episode through its own legacy /run path and will be removed after the "
    "environment-server migration. Use the harness's own agent (claude_code_agent, codex_agent, hermes_agent, "
    "pi_agent, opencode_agent and so on) with sandbox sessions under an environment server instead, as the job_bench "
    "and workspace_bench configs do. The swe_atlas_qa and rna_design configs still run on this agent and keep "
    "working until they move. See responses_api_agents/harness_agent/README.md."
)


@cache
def _warn_deprecated_once() -> None:
    # Workers of a multi-worker server rebuild it after the main process has already logged this.
    if not is_nemo_gym_fastapi_worker():
        LOG.warning(DEPRECATION_WARNING)


_AGENTS = {
    "claude_code": ("responses_api_agents.claude_code_agent.app", "ClaudeCodeAgent", "ClaudeCodeAgentConfig"),
    "cline": ("responses_api_agents.cline_agent.app", "ClineAgent", "ClineAgentConfig"),
    "codex": ("responses_api_agents.codex_agent.app", "CodexAgent", "CodexAgentConfig"),
    "deepagents": ("responses_api_agents.nemo_fabric_agent.app", "NeMoFabricAgent", "NeMoFabricAgentConfig"),
    "hermes": ("responses_api_agents.hermes_agent.app", "HermesAgent", "HermesAgentConfig"),
    "kilocode": ("responses_api_agents.kilocode_agent.app", "KiloCodeAgent", "KiloCodeAgentConfig"),
    "mini_swe": ("responses_api_agents.nemo_fabric_agent.app", "NeMoFabricAgent", "NeMoFabricAgentConfig"),
    "openclaw": ("responses_api_agents.openclaw_agent.app", "OpenClawAgent", "OpenClawAgentConfig"),
    "opencode": ("responses_api_agents.opencode_agent.app", "OpenCodeAgent", "OpenCodeAgentConfig"),
    "pi": ("responses_api_agents.pi_agent.app", "PiAgent", "PiAgentConfig"),
    "prime": ("responses_api_agents.prime_agent.app", "PrimeAgent", "PrimeAgentConfig"),
    "simple_strands": (
        "responses_api_agents.simple_strands_agent.app",
        "SimpleStrandsAgent",
        "SimpleStrandsAgentConfig",
    ),
    "terminus_2": ("responses_api_agents.terminus_2_agent.app", "Terminus2Agent", "Terminus2AgentConfig"),
}

_FABRIC_ADAPTERS = {
    "deepagents": "nvidia.fabric.langchain.deepagents",
    "mini_swe": "nvidia.fabric.mini-swe-agent",
}

_WORKDIR_KEYS = {
    "cline": "repo_dir",
    "codex": "cwd",
    "deepagents": "cwd",
    "kilocode": "repo_dir",
    "mini_swe": "cwd",
    "opencode": "repo_dir",
    "terminus_2": "workspace_root",
}


def sandbox_infra_failure_kind(exc: BaseException) -> str | None:
    """The failure_kind when ``exc`` is the sandbox runtime failing rather than the harness or model, else None.

    Shared sandbox events retain their explicit kind. Other provider exceptions identify
    infrastructure failure but do not establish OOM from message text or exit codes.
    Runner output never decides it: the agent's own commands can exit on a signal.
    """
    if isinstance(exc, NgFailureEvent):
        return exc.failure_kind if exc.boundary == FailureBoundary.SANDBOX else None
    names = {cls.__name__ for cls in type(exc).__mro__}
    infra = (
        "SandboxApiException" in names
        or type(exc).__module__.startswith("opensandbox.")
        or isinstance(exc, (SandboxCreateError, TimeoutError, ConnectionError))
    )
    if not infra:
        return None
    return failure_kinds.PROVIDER_UNAVAILABLE


def _empty_response(params: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="harness-agent-sandbox-failure",
        created_at=0,
        model=params.model or "unknown",
        object="response",
        output=[],
        parallel_tool_calls=params.parallel_tool_calls,
        tool_choice=params.tool_choice,
        tools=[],
    )


def _masked_result(
    body: "HarnessAgentRunRequest", failure_kind: str | None, reason: str | None
) -> "HarnessAgentVerifyResponse":
    return HarnessAgentVerifyResponse.model_validate(
        body.model_dump()
        | {
            "response": _empty_response(body.responses_create_params).model_dump(mode="json"),
            "reward": 0.0,
            "mask_sample": True,
            "evaluation_completed": False,
            "failure_kind": failure_kind,
            "failure_reason": (reason or "")[:4000],
        }
    )


class SandboxEvaluationFailed(RuntimeError):
    """In-box grading failed after the harness ran. Never scored as a failed harness run."""


def resolve_agent(name: str) -> tuple[str, str, str]:
    try:
        return _AGENTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown agent: {name}") from exc


async def stage_and_run_eval(
    provider,
    handle,
    eval_files: Mapping[str, str],
    eval_command: str,
    reward_file: str,
    timeout_s: int,
) -> float:
    """Stage eval files into the sandbox, run them and get the reward."""
    if handle.provider_name == "local":
        paths = {str(parent) for path in [*eval_files, reward_file] for parent in [Path(path), *Path(path).parents]}
        for path in sorted(paths - {"/", "."}, key=len, reverse=True):
            eval_command = eval_command.replace(path, path.lstrip("/"))
        eval_files = {path.lstrip("/"): content for path, content in eval_files.items()}
        reward_file = reward_file.lstrip("/")
    with tempfile.TemporaryDirectory() as td:
        for target, content in eval_files.items():
            local = Path(td) / uuid4().hex
            local.write_text(content)
            await provider.exec(handle, f"mkdir -p {Path(target).parent}", timeout_s=30)
            await provider.upload_file(handle, local, target)
        result = await provider.exec(handle, eval_command, timeout_s=timeout_s)
        if result.return_code != 0:
            raise RuntimeError(
                f"eval command failed ({result.return_code}): {(result.stderr or result.stdout or '')[:300]}"
            )
        local = Path(td) / "reward"
        await provider.download_file(handle, reward_file, local)
        reward = local.read_text().strip()
        if not reward:
            raise RuntimeError(f"reward file {reward_file} is empty")
        return float(reward)


class HarnessAgentConfig(BaseResponsesAPIAgentConfig):
    resources_server: ResourcesServerRef
    model_server: ModelServerRef
    concurrency: int = 64
    agent: str
    agent_kwargs: dict[str, Any] = Field(default_factory=dict)

    sandbox_provider: str | dict[str, Any]
    # Only for sandboxes that cannot reach the model server's host:port: a relay or tunnel URL that forwards to it.
    sandbox_model_base_url: str | None = None
    sandbox_image: str = "python:3.12-slim"
    sandbox_spec: dict[str, Any] = Field(default_factory=dict)
    setup_commands: list[str] = Field(default_factory=list)
    sandbox_python: str = "python3"
    gym_source: str = "auto"
    # When the resources server serves its tools over MCP, hand them to the in-box agent. The box reaches the
    # server at its configured host, so Gym must bind a host the sandbox can reach (use_absolute_ip).
    forward_mcp_tools: bool = False

    eval_timeout: int = 1800
    rollout_timeout: int = 2400
    # Score a crashed harness run (sandbox OOM, runner error, context overflow) as an empty
    # response instead of failing /run, so one pathological prompt cannot end a training run.
    score_failed_runs: bool = False
    # Zero the reward of a run that made no tool call, so a direct answer that skips the harness earns nothing.
    # The verifier's own score stays in harness_pre_gate_reward.
    require_tool_call: bool = False


class HarnessAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class HarnessAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


class HarnessAgent(SimpleResponsesAPIAgent):
    config: HarnessAgentConfig
    sem: Semaphore = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        _warn_deprecated_once()
        self.sem = Semaphore(self.config.concurrency)
        global_config = self.server_client.global_config_dict
        provider_config = resolve_provider_config(
            self.config.sandbox_provider,
            global_config,
        )
        self._sandbox_metadata = resolve_provider_metadata(
            self.config.sandbox_provider,
            global_config,
        )
        self._provider = create_provider(provider_config)
        self._gym_tar = None
        self._gym_source_url = None
        if self.config.gym_source == "auto":
            self._gym_tar = self._build_gym_tar()
        elif "://" in self.config.gym_source:
            self._gym_source_url = self.config.gym_source
        else:
            self._gym_tar = Path(self.config.gym_source)

    def _build_gym_tar(self) -> Path:
        root = Path(__file__).resolve().parent.parent.parent
        agent_module, _, _ = resolve_agent(self.config.agent)
        agent_pkg = "/".join(agent_module.split(".")[:-1])
        tar_path = Path(tempfile.gettempdir()) / f"gym_src_{uuid4().hex}.tar.gz"
        subprocess.run(
            [
                "tar",
                "czf",
                str(tar_path),
                "--exclude=__pycache__",
                "--exclude=*.pyc",
                "--exclude=.*",
                "--exclude=node_modules",
                # The agent's own datasets; nemo_gym/data is library code and ships.
                f"--exclude={agent_pkg}/data",
                "--exclude=tests",
                "--exclude=outputs",
                "--exclude=workspaces",
                "-C",
                str(root),
                "nemo_gym",
                agent_pkg,
            ],
            check=True,
        )
        size_mb = tar_path.stat().st_size / 1e6
        if size_mb > 50:
            LOG.warning("gym source tar is %.0fMB, sandbox uploads will be slow", size_mb)
        return tar_path

    def _sandbox_model_url(self, request: Request) -> str:
        # Default to the Gym model server, so its request handling and capture apply to in-box calls.
        base = self.config.sandbox_model_base_url
        if not base:
            cfg = get_first_server_config_dict(self.server_client.global_config_dict, self.config.model_server.name)
            base = self.server_client._build_server_base_url(cfg)
        if isinstance(base, (list, ListConfig)):
            base = base[0]
        base = re.sub(r"/v1/?$", "", str(base))
        if not self.config.sandbox_model_base_url:
            parsed = urlsplit(base if "://" in base else f"http://{base}")
            host = parsed.hostname or ""
            if host in ("127.0.0.1", "localhost", "0.0.0.0"):
                try:
                    # loopback binds are unreachable from a sandbox
                    host = socket.gethostbyname(socket.gethostname())
                except OSError:
                    pass
            netloc = f"{host}:{parsed.port}" if parsed.port else host
            base_url = urlunsplit((parsed.scheme or "http", netloc, parsed.path, parsed.query, parsed.fragment))
            base = base_url
        prefix = _RUN_CONTEXT.get().get("url_prefix") or self.url_path_for_request("", request)
        # The harness inside the sandbox sends no traceparent; the URL names this run's span instead.
        return f"{base.rstrip('/')}{prefix}{trace_context_path_segment()}"

    def _runner(self) -> tuple[str, dict, str]:
        script = (Path(__file__).parent / "agent_runner.py").read_text()
        agent_module, agent_class, agent_config_class = resolve_agent(self.config.agent)
        runner_config = {
            "agent_module": agent_module,
            "agent_class": agent_class,
            "agent_config_class": agent_config_class,
            "token_id_capture": self._token_id_capture_enabled(),
        }
        if self.config.agent == "hermes" and (source := hermes_source_spec(self.config.agent_kwargs)):
            runner_config["hermes_source"] = source
        return script, runner_config, f"{self.config.sandbox_python} runner.py"

    @staticmethod
    def _box_path(handle, path: str) -> str:
        return path.lstrip("/") if handle.provider_name == "local" else path

    async def _upload_files(self, handle, files: Mapping[str, str]) -> None:
        with tempfile.TemporaryDirectory() as td:
            for i, (target, content) in enumerate(files.items()):
                local = Path(td) / str(i)
                local.write_text(content)
                await self._provider.upload_file(handle, local, self._box_path(handle, target))

    async def run(self, request: Request, body: HarnessAgentRunRequest) -> HarnessAgentVerifyResponse:
        async with self.sem:
            cookies = request.cookies

            seed_resp = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/seed_session",
                json=body.model_dump(),
                cookies=cookies,
            )
            await raise_for_status(seed_resp)
            cookies = cookies | seed_resp.cookies
            seed = await get_response_json(seed_resp)
            descriptor = seed.get("sandbox_descriptor")
            if not descriptor and isinstance(seed.get("sandbox_handle"), str):
                descriptor = {"sandbox_id": seed["sandbox_handle"]}
            run_context = {
                "sandbox_descriptor": descriptor,
                "url_prefix": self.url_path_for_run("", body),
            }
            token = _RUN_CONTEXT.set(run_context)
            phase = "agent"
            scored_failure = False
            try:
                if self.config.forward_mcp_tools:
                    run_context["mcp"] = self._mcp_server_entry(seed)
                try:
                    agent_resp = await self.responses(request, body.responses_create_params)
                    agent_resp_json = agent_resp.model_dump(mode="json")
                except SandboxEvaluationFailed:
                    raise
                except Exception as exc:
                    # A sandbox infra failure is masked below, never scored.
                    if not self.config.score_failed_runs or sandbox_infra_failure_kind(exc) is not None:
                        raise
                    LOG.warning("harness run failed, scoring it as an empty response", exc_info=True)
                    # a stateful verifier may still read the resource-owned sandbox, close it after /verify
                    scored_failure = True
                    agent_resp_json = _empty_response(body.responses_create_params).model_dump(mode="json")
                phase = "verify"
                verify_resp = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/verify",
                    json=body.model_dump() | {"response": agent_resp_json},
                    cookies=cookies,
                )
                await raise_for_status(verify_resp)
                verify_json = await get_response_json(verify_resp)
                if self.config.require_tool_call:
                    verify_json["harness_pre_gate_reward"] = verify_json.get("reward")
                    if not any(
                        isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call")
                        for item in agent_resp_json.get("output") or []
                    ):
                        verify_json["reward"] = 0.0
                result = HarnessAgentVerifyResponse.model_validate(verify_json)
                if scored_failure:
                    await self._close_run_sandbox(run_context)
                return result
            except Exception as exc:
                await self._close_run_sandbox(run_context)
                await self._close_resources_session(body, cookies, seed.get("resources_session_id"))
                failure_kind = sandbox_infra_failure_kind(exc)
                if failure_kind is None:
                    raise
                if isinstance(exc, NgFailureEvent):
                    observe_failure(exc)
                # A dead sandbox would otherwise fail this /run with HTTP 500 and abort the whole collection.
                LOG.warning("sandbox failed during the episode; masking this rollout: %s", exc)
                sandbox_id = (descriptor or {}).get("sandbox_id") if isinstance(descriptor, Mapping) else None
                facts = sandbox_failure_prefix(
                    phase=phase,
                    sandbox_id=sandbox_id if isinstance(sandbox_id, str) else None,
                    reason=provider_error_reason(exc),
                    http_status=error_to_http_status(exc),
                )
                return _masked_result(body, failure_kind, f"{facts}{type(exc).__name__}: {exc}")
            except BaseException:
                await self._close_run_sandbox(run_context)
                await self._close_resources_session(body, cookies, seed.get("resources_session_id"))
                raise
            finally:
                _RUN_CONTEXT.reset(token)

    async def _close_resources_session(self, body: HarnessAgentRunRequest, cookies: Any, session_id: Any) -> None:
        # A failed run never reaches /verify. A server whose seed reply names its session releases it now, not at its
        # TTL. Session routing refuses a close whose body and cookie name different sessions, so only that id works.
        if not isinstance(session_id, str) or not session_id:
            return
        try:
            # The server client retries without a deadline, so bound the close or a dead server hides the run's error.
            async with timeout(CLOSE_SESSION_TIMEOUT_S):
                episode_id = EpisodeId.from_capture_key(self.rollout_id_from_run(body) or "harness-run")
                resp = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/close_session",
                    json=ResourcesCloseSessionRequest(
                        resources_session_id=session_id, episode_id=episode_id
                    ).model_dump(mode="json"),
                    cookies=cookies,
                )
                await raise_for_status(resp)
        except Exception:
            LOG.warning("could not close the resources session of a failed run", exc_info=True)

    def _mcp_server_entry(self, seed: dict) -> dict[str, Any]:
        """This rollout's MCP server for the in-box agent, from the /seed_session response."""
        metadata = seed.get(NEMO_GYM_MCP_METADATA_KEY)
        if not isinstance(metadata, dict) or not metadata.get("headers"):
            raise ValueError(
                f"forward_mcp_tools needs {self.config.resources_server.name} to serve its tools over MCP"
            )
        url = sandbox_server_url(self.config.resources_server.name, require_reachable=True)
        name = str(metadata.get("server_name") or self.config.resources_server.name)
        return {
            name: {
                "type": metadata.get("transport") or "http",
                "url": f"{url}/{str(metadata.get('url_path') or '/mcp').lstrip('/')}",
                "headers": {str(k): str(v) for k, v in metadata["headers"].items()},
            }
        }

    async def _grade_in_box(self, handle, grade_spec: dict) -> float:
        return await stage_and_run_eval(
            self._provider,
            handle,
            eval_files=grade_spec.get("eval_files") or {},
            eval_command=grade_spec.get("eval_command") or "bash /tests/test.sh",
            reward_file=grade_spec.get("eval_reward_file") or "/logs/verifier/reward.txt",
            timeout_s=self.config.eval_timeout,
        )

    async def _provision_box(self, image: str, files: dict[str, str], model_url: str):
        descriptor = _RUN_CONTEXT.get().get("sandbox_descriptor")
        if descriptor:
            if not isinstance(self._provider, ConnectableProvider):
                raise TypeError("sandbox provider cannot connect to a resource-owned sandbox")
            handle = await self._provider.connect(descriptor)
        else:
            spec_config = dict(self.config.sandbox_spec)
            metadata = self._sandbox_metadata | dict(spec_config.pop("metadata", {}))
            handle = await self._provider.create(SandboxSpec(image=image, metadata=metadata, **spec_config))
        try:
            work_dir = self._box_path(handle, "/work")
            await self._provider.exec(handle, f"mkdir -p {shlex.quote(work_dir)}", timeout_s=60)
            await self._upload_files(handle, files)
            if self._gym_tar is not None or self._gym_source_url is not None:
                archive = self._box_path(handle, "/work/gym_src.tar.gz")
                gym_mount = self._box_path(handle, "/work/gym_mount")
                if self._gym_tar is not None:
                    await self._provider.upload_file(handle, self._gym_tar, archive)
                else:
                    r = await self._provider.exec(
                        handle,
                        f"curl -fsSL -o {shlex.quote(archive)} {shlex.quote(self._gym_source_url)}",
                        timeout_s=600,
                    )
                    if r.return_code != 0:
                        raise RuntimeError(f"gym source fetch failed: {(r.stderr or '')[:300]}")
                r = await self._provider.exec(
                    handle,
                    f"mkdir -p {shlex.quote(gym_mount)} && tar xzf {shlex.quote(archive)} -C {shlex.quote(gym_mount)}",
                    timeout_s=300,
                )
                if r.return_code != 0:
                    raise RuntimeError(f"gym source extraction failed: {(r.stderr or '')[:300]}")
            for cmd in self.config.setup_commands:
                r = await self._provider.exec(handle, cmd, timeout_s=900)
                if r.return_code != 0:
                    raise RuntimeError(f"setup failed ({r.return_code}): {cmd} | {(r.stderr or '')[:300]}")

            pm = re.match(r"https?://([^:/]+):(\d+)", model_url)
            if pm:
                net = await self._provider.exec(
                    handle,
                    f"bash -c 'echo > /dev/tcp/{pm.group(1)}/{pm.group(2)}'",
                    timeout_s=5,
                )
                if net.return_code != 0:
                    raise RuntimeError(f"model endpoint {pm.group(1)}:{pm.group(2)} unreachable from sandbox")
            return handle
        except BaseException:
            if not descriptor:
                await self._close_box(handle)
            raise

    async def _close_box(self, handle) -> None:
        try:
            await self._provider.close(handle)
        except Exception:
            LOG.warning("sandbox close failed", exc_info=True)

    async def _close_run_sandbox(self, run_context: dict[str, Any]) -> None:
        descriptor = run_context.get("sandbox_descriptor")
        if not descriptor:
            return
        if not isinstance(self._provider, ConnectableProvider):
            LOG.warning("sandbox provider cannot clean up a resource-owned sandbox")
            return
        try:
            handle = await self._provider.connect(descriptor)
        except Exception:
            LOG.warning("sandbox cleanup connect failed", exc_info=True)
            return
        await self._close_box(handle)

    async def _download_json(self, handle, path: str) -> Any:
        with tempfile.TemporaryDirectory() as td:
            local = Path(td) / "out"
            await self._provider.download_file(handle, path, local)
            # Split on "\n" only: str.splitlines() also breaks on U+2028, U+2029, U+0085 and
            # other separators that model_dump_json() leaves unescaped inside strings, so a
            # response quoting such text would look like several rows.
            lines = [line for line in local.read_text().split("\n") if line.strip()]
            if len(lines) != 1:
                raise RuntimeError(f"expected one JSON row in {path}, got {len(lines)}")
            return json.loads(lines[0])

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        meta = getattr(body, "metadata", None) or {}
        image = meta.get("docker_image") or self.config.sandbox_image

        runner_script, runner_config, runner_cmd = self._runner()
        agent_body = body.model_copy(deep=True)
        if getattr(agent_body, "metadata", None):
            agent_body.metadata = {k: v for k, v in agent_body.metadata.items() if k != "sandbox_eval"}
        agent_config = dict(self.config.agent_kwargs)
        if adapter_id := _FABRIC_ADAPTERS.get(self.config.agent):
            agent_config.setdefault("adapter_id", adapter_id)
        agent_config.setdefault("resources_server", self.config.resources_server.model_dump(mode="json"))
        agent_config.setdefault("model_server", self.config.model_server.model_dump(mode="json"))
        descriptor = _RUN_CONTEXT.get().get("sandbox_descriptor")
        workdir = meta.get("workdir") or (descriptor or {}).get("workdir")
        if workdir:
            runner_config["cwd"] = workdir
            if workdir_key := _WORKDIR_KEYS.get(self.config.agent):
                # An explicit agent_kwargs value wins, e.g. a DeepAgents filesystem root of "/".
                agent_config.setdefault(workdir_key, workdir)
        model_url = self._sandbox_model_url(request)
        files = {
            "/work/model_url.txt": model_url,
            "/work/request.json": agent_body.model_dump_json(),
            "/work/runner.py": runner_script,
        }
        if mcp := _RUN_CONTEXT.get().get("mcp"):
            # Only Claude Code takes an MCP config file. The session token in it is per rollout.
            if self.config.agent != "claude_code":
                raise ValueError(f"forward_mcp_tools supports agent claude_code, not {self.config.agent}")
            if agent_config.get("mcp_config"):
                raise ValueError("forward_mcp_tools would replace agent_kwargs.mcp_config; set only one of them")
            files["/work/mcp.json"] = json.dumps({"mcpServers": mcp})
            agent_config["mcp_config"] = "__WORK_DIR__/mcp.json"
        files["/work/agent_config.json"] = json.dumps(agent_config)
        files["/work/runner_config.json"] = json.dumps(runner_config)
        handle = await self._provision_box(image, files, model_url)
        try:
            work_dir = self._box_path(handle, "/work")
            if descriptor and not workdir:
                pwd = await self._provider.exec(handle, "pwd", timeout_s=30)
                workdir = (pwd.stdout or "").strip() if pwd.return_code == 0 else ""
                if workdir:
                    runner_config["cwd"] = workdir
                    if workdir_key := _WORKDIR_KEYS.get(self.config.agent):
                        agent_config.setdefault(workdir_key, workdir)
                    await self._upload_files(
                        handle,
                        {
                            "/work/agent_config.json": json.dumps(agent_config),
                            "/work/runner_config.json": json.dumps(runner_config),
                        },
                    )
            r = await self._provider.exec(
                handle,
                f"{runner_cmd} > runner.out 2>&1",
                cwd=work_dir,
                timeout_s=self.config.rollout_timeout,
            )
            logs = await self._provider.exec(handle, "tail -c 6000 runner.out", cwd=work_dir, timeout_s=30)
            if r.return_code != 0 or "RUNNER_DONE" not in (logs.stdout or ""):
                raise RuntimeError(
                    f"runner failed ({r.return_code}): {(logs.stdout or logs.stderr or r.stderr or '')[-6000:]}"
                )

            resp = NeMoGymResponse.model_validate(
                await self._download_json(handle, self._box_path(handle, "/work/response.json"))
            )

            try:
                grade_raw = meta.get("sandbox_eval")
                grade_spec = json.loads(grade_raw) if isinstance(grade_raw, str) else grade_raw
                if grade_spec:
                    reward = await self._grade_in_box(handle, grade_spec)
                    resp.metadata = (resp.metadata or {}) | {"sandbox_reward": str(reward)}
            except Exception as exc:
                if not self.config.score_failed_runs or sandbox_infra_failure_kind(exc) is not None:
                    raise
                raise SandboxEvaluationFailed(str(exc)) from exc
            return resp
        finally:
            if not descriptor:
                await self._close_box(handle)


if __name__ == "__main__":
    HarnessAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = HarnessAgent.run_webserver()  # noqa: F401
