# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import json
import logging
import shlex
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Body, HTTPException, Request
from pydantic import Field, SecretStr

from nemo_gym.agents import (
    ActivationConflictError,
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    OrderedOperationLedger,
    SimpleResponsesAPIAgent,
)
from nemo_gym.client import trace_context_path_segment
from nemo_gym.config import ModelServerRef, ResourcesServerRef, get_first_server_config_dict
from nemo_gym.config.harness_version import hermes_source_spec
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import AsyncSandbox, SandboxEndpoint, SupportsSandboxEndpoint
from nemo_gym.server_runtime import borrow
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.harness_agent.registry import _FABRIC_ADAPTERS, resolve_agent


LOG = logging.getLogger(__name__)

_MODEL_RELAY_PORT = 18080
_HOP_BY_HOP_HEADERS = {"connection", "content-length", "host", "transfer-encoding"}


def _filtered_headers(headers: dict[str, str]) -> dict[str, str]:
    return {name: value for name, value in headers.items() if name.lower() not in _HOP_BY_HOP_HEADERS}


async def _forward_model_request(
    session: Any,
    endpoint: SandboxEndpoint,
    upstream: str,
    payload: dict[str, Any],
) -> None:
    from aiohttp import ClientError

    request_id = payload["id"]
    try:
        async with session.request(
            payload["method"],
            f"{upstream.rstrip('/')}{payload['path']}",
            headers=_filtered_headers(payload.get("headers", {})),
            data=base64.b64decode(payload.get("body", "")),
            allow_redirects=False,
        ) as response:
            result = {
                "status": response.status,
                "headers": _filtered_headers(dict(response.headers)),
                "body": base64.b64encode(await response.read()).decode(),
            }
    except (ClientError, OSError, TimeoutError) as error:
        result = {
            "status": 502,
            "headers": {"content-type": "text/plain"},
            "body": base64.b64encode(f"model relay failed: {error}".encode()).decode(),
        }
    for attempt in range(3):
        try:
            async with session.post(
                f"{endpoint.endpoint.rstrip('/')}/__nemo_gym_model_relay/result/{request_id}",
                headers=endpoint.headers,
                json=result,
                ssl=False,
                timeout=30,
            ) as response:
                response.raise_for_status()
                return
        except (ClientError, OSError, TimeoutError):
            if attempt == 2:
                raise
            await asyncio.sleep(1)


async def _pump_model_relay(endpoint: SandboxEndpoint, upstream: str) -> None:
    from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector

    connector = TCPConnector(ssl=False)
    timeout = ClientTimeout(total=None, connect=30)
    active: set[asyncio.Task] = set()
    failures: asyncio.Queue[BaseException] = asyncio.Queue()
    stall_budget_s = 120
    last_success = asyncio.get_running_loop().time()

    def finished(task: asyncio.Task) -> None:
        active.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            failures.put_nowait(error)

    async with ClientSession(connector=connector, timeout=timeout, auto_decompress=False) as session:
        try:
            ready = False
            while True:
                if not failures.empty():
                    raise await failures.get()
                try:
                    async with session.get(
                        f"{endpoint.endpoint.rstrip('/')}/__nemo_gym_model_relay/next",
                        headers=endpoint.headers,
                        params={"timeout": "15"},
                        ssl=False,
                        timeout=45,
                    ) as response:
                        if response.status == 204:
                            ready = True
                            last_success = asyncio.get_running_loop().time()
                            continue
                        response.raise_for_status()
                        payload = await response.json()
                        ready = True
                        last_success = asyncio.get_running_loop().time()
                except asyncio.CancelledError:
                    raise
                except (ClientError, OSError, TimeoutError) as error:
                    if asyncio.get_running_loop().time() - last_success >= stall_budget_s:
                        message = (
                            "sandbox model relay did not become ready"
                            if not ready
                            else "sandbox model relay stopped responding"
                        )
                        raise RuntimeError(message) from error
                    await asyncio.sleep(1)
                    continue
                task = asyncio.create_task(_forward_model_request(session, endpoint, upstream, payload))
                active.add(task)
                task.add_done_callback(finished)
        finally:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)


class HarnessExaSearchConfig(BaseResponsesAPIAgentConfig):
    # Dataset tooling resolves row schemas on the benchmark Resources Server.
    resources_server: ResourcesServerRef | None = None
    model_server: ModelServerRef
    agent: str
    agent_kwargs: dict[str, Any] = Field(default_factory=dict)
    python: str = "python3"
    runtime_archive: Path | None = None
    setup_command: str | None = None
    sandbox_model_base_url: str | None = None
    exa_api_key: SecretStr | None = None
    # Time limit, in seconds, passed to the sandbox provider for the harness command. A harness that runs past it ends
    # the rollout as a failed sandboxed harness. None (default) keeps the provider's own timeout behavior; it does not
    # disable a provider default.
    runner_timeout_seconds: float | None = Field(default=None, gt=0)


@dataclass
class _SearchSession(AgentSessionState):
    operations: OrderedOperationLedger[NeMoGymResponse] = field(default_factory=OrderedOperationLedger)


class HarnessExaSearchAgent(SimpleResponsesAPIAgent):
    config: HarnessExaSearchConfig

    def _upstream_model_url(self, request: Request) -> str:
        """The model URL the relay forwards to, built per run.

        The relay posts with a plain aiohttp session and the harness behind it sends no traceparent,
        so the URL carries the rollout prefix and this run's span (see ``apply_rollout_prefix``).
        """
        base = (self.config.sandbox_model_base_url or self._model_url).rstrip("/")
        return f"{base}{self.url_path_for_request('', request).rstrip('/')}{trace_context_path_segment()}"

    def model_post_init(self, context: Any) -> None:
        self._agent_types = resolve_agent(self.config.agent)
        model = get_first_server_config_dict(self.server_client.global_config_dict, self.config.model_server.name)
        self._model_url = self.server_client._build_server_base_url(model)
        super().model_post_init(context)

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
        if body.sandbox_access is None:
            raise AgentSeedRejectedError("The search harness requires a sandbox from the Environment Server")
        required = [grant.name for grant in self.effective_tool_accesses(body) if grant.required]
        if required:
            raise AgentSeedRejectedError(f"The search harness does not support required tools: {', '.join(required)}")
        return _SearchSession(request=body)

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, _SearchSession):
            raise TypeError("Expected a search harness session")
        await state.operations.close(timeout=30)
        return AgentCloseSessionResponse(agent_session_id=state.request.agent_session_id)

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise HTTPException(422, "The search harness requires an Environment Server session")
        state = self._require_agent_session(session_id)
        if not isinstance(state, _SearchSession) or state.request.sandbox_access is None:
            raise TypeError("Expected a search harness session with sandbox access")
        if request.path_params.get("rollout_id") != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("Activation requires the seeded session's rollout path")
        access = state.request.sandbox_access

        async def activate() -> NeMoGymResponse:
            async with await borrow(access, named_configs=self.server_client.global_config_dict) as sandbox:
                return await self._run_in_sandbox(sandbox, request, body)

        try:
            return await state.operations.execute(index=1, request=body, operation=activate)
        except ActivationConflictError as error:
            raise AgentSessionConflictError(str(error)) from error

    async def _run_in_sandbox(
        self, sandbox: AsyncSandbox, request: Request, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> NeMoGymResponse:
        root = f"/tmp/nemo-gym-harness-exa-search-{uuid.uuid4().hex}"
        input_path, output_path = f"{root}/input.json", f"{root}/response.json"
        runner_path, config_path = f"{root}/agent_runner.py", f"{root}/runner.json"
        pi_extension_path = f"{root}/exa_pi_extension.ts"
        use_model_relay = self.config.sandbox_model_base_url is None and isinstance(
            sandbox.provider, SupportsSandboxEndpoint
        )
        upstream_model_url = self._upstream_model_url(request)
        agent_kwargs = dict(self.config.agent_kwargs)
        if adapter := _FABRIC_ADAPTERS.get(self.config.agent):
            agent_kwargs.setdefault("adapter_id", adapter)
        runner_config = {
            "agent": self.config.agent,
            "agent_module": self._agent_types[0],
            "agent_class": self._agent_types[1],
            "agent_config_class": self._agent_types[2],
            "agent_kwargs": agent_kwargs,
            "model_url": upstream_model_url,
            "model_relay_port": _MODEL_RELAY_PORT if use_model_relay else None,
            "input_path": input_path,
            "output_path": output_path,
            "exa_api_key": self.config.exa_api_key.get_secret_value() if self.config.exa_api_key else None,
            "pi_extension_path": pi_extension_path,
        }
        if self.config.agent == "hermes" and (source := hermes_source_spec(agent_kwargs)):
            runner_config["hermes_source"] = source
        with tempfile.TemporaryDirectory() as temporary:
            local = Path(temporary)
            (local / "input.json").write_text(body.model_dump_json(exclude_none=True))
            (local / "runner.json").write_text(json.dumps(runner_config))
            await sandbox.upload(Path(__file__).with_name("agent_runner.py"), runner_path)
            await sandbox.upload(Path(__file__).with_name("exa_pi_extension.ts"), pi_extension_path)
            await sandbox.upload(local / "input.json", input_path)
            await sandbox.upload(local / "runner.json", config_path)
            python = self.config.python
            if self.config.runtime_archive:
                archive_path = f"{root}/runtime.tar.gz"
                runtime_path = f"{root}/runtime"
                await sandbox.upload(self.config.runtime_archive, archive_path)
                unpack = await sandbox.exec(
                    f"mkdir -p {runtime_path} && tar -xzf {archive_path} -C {runtime_path} --strip-components=1",
                    timeout_s=None,
                )
                if unpack.return_code != 0:
                    raise RuntimeError(f"failed to unpack harness runtime: {(unpack.stderr or '')[-2000:]}")
                python = f"{runtime_path}/bin/python"
            command = (
                f"PATH={shlex.quote(str(Path(python).parent))}:$PATH {shlex.quote(python)} {runner_path} {config_path}"
            )
            if self.config.setup_command:
                setup = await sandbox.exec(self.config.setup_command, timeout_s=1200)
                if setup.return_code != 0:
                    raise RuntimeError(
                        f"sandbox dependency setup failed: {(setup.stderr or setup.stdout or '')[-2000:]}"
                    )
            runner = asyncio.create_task(sandbox.exec(command, timeout_s=self.config.runner_timeout_seconds))
            relay = None
            if use_model_relay:
                endpoint = await sandbox.endpoint(_MODEL_RELAY_PORT)
                relay = asyncio.create_task(_pump_model_relay(endpoint, upstream_model_url))
            try:
                if relay is None:
                    result = await runner
                else:
                    done, _ = await asyncio.wait({runner, relay}, return_when=asyncio.FIRST_COMPLETED)
                    if relay in done:
                        await relay
                        raise RuntimeError("model relay stopped before the harness returned")
                    result = await runner
            finally:
                if relay is not None:
                    relay.cancel()
                    await asyncio.gather(relay, return_exceptions=True)
                if not runner.done():
                    runner.cancel()
                    await asyncio.gather(runner, return_exceptions=True)
            if result.return_code != 0:
                diagnostics = "\n".join(part for part in (result.stdout, result.stderr) if part)
                raise RuntimeError(f"sandboxed harness failed: {diagnostics[-4000:]}")
            await sandbox.download(output_path, local / "response.json")
            response = NeMoGymResponse.model_validate_json((local / "response.json").read_text())
            if response.usage and response.usage.total_tokens == 0 and result.stderr:
                LOG.warning("sandboxed harness diagnostics: %s", result.stderr[-2000:])
            return response


if __name__ == "__main__":
    HarnessExaSearchAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = HarnessExaSearchAgent.run_webserver()  # noqa: F401
