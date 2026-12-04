# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gym session adapter for original-harness and OpenCode AgentVista activation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import Field, JsonValue, PrivateAttr

from nemo_gym.agents import (
    AgentSessionConflictError,
    BaseResponsesAPIAgentConfig,
)
from nemo_gym.config import ModelServerRef, ResourcesServerRef, get_first_server_config_dict
from nemo_gym.core import (
    maybe_rollout_id_from_run_body,
)
from nemo_gym.server_runtime import ResourcesSessionFences, SimpleServer
from nemo_gym.server_runtime.request_handling.model_sampling import ModelSamplingContextMiddleware
from nemo_gym.server_runtime.request_handling.rollout_context import RolloutContextMiddleware
from nemo_gym.server_runtime.workspace_trials import WORKSPACE_TRIAL_TOKEN_ENV, require_workspace_agent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.agentvista_agent.app import AgentVistaConfig
from responses_api_agents.agentvista_agent.models import AgentVistaRunRequest, WorkspaceActivation, WorkspaceClose
from responses_api_agents.agentvista_agent.runtime.paths import output_path


class AgentVistaWorkspaceConfig(BaseResponsesAPIAgentConfig):
    agent_name: str | None = None
    resources_server: ResourcesServerRef | None = None
    source_root: str
    dataset: str
    image_folder: str
    task_selector: str = "all"
    model_server: ModelServerRef
    model_name: str
    output_root: str
    worker_python: str | None = None
    code_sandbox_python: str | None = None
    harness: Literal["opencode", "default"] = "opencode"
    default_max_turns: int = Field(default=30, ge=1)
    default_max_images: int = Field(default=100, ge=1)
    command: str = "opencode"
    opencode_version: str = "1.17.11"
    concurrency: int = Field(default=1, ge=1)
    max_steps: int = Field(default=150, ge=1)
    context_tokens: int = 65536
    output_tokens: int = 8192
    temperature: float = 0.0
    top_p: float = 1.0
    mcp_timeout_ms: int = Field(default=180000, ge=1000)
    agent_timeout: int = Field(default=5400, ge=1)
    episode_timeout: int = Field(default=7200, ge=1)


class AgentVistaWorkspaces(SimpleServer):
    """Run each pinned AgentVista worker in its own process and cancel it when the session closes."""

    config: AgentVistaWorkspaceConfig
    _activations: dict[str, asyncio.Task] = PrivateAttr(default_factory=dict)
    _closed: ResourcesSessionFences[bool] = PrivateAttr()
    _semaphore: asyncio.Semaphore = PrivateAttr()
    _inflight: dict[str, asyncio.Task] = PrivateAttr(default_factory=dict)
    _fingerprints: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        self._semaphore = asyncio.Semaphore(self.config.concurrency)

        self._closed = ResourcesSessionFences(self.config.session_close_retry_window_seconds)

    def multiple_workers_unsupported_reason(self) -> str:
        return "AgentVista worker admission and in-flight episode bindings are process-local; use one server worker"

    def setup_webserver(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                yield
            finally:
                tasks = tuple(self._activations.values())
                for task in tasks:
                    if not task.cancelling():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        app = FastAPI(lifespan=lifespan, dependencies=[Depends(require_workspace_agent)])
        app.add_middleware(RolloutContextMiddleware)
        app.add_middleware(ModelSamplingContextMiddleware)
        app.post("/activate")(self.activate)
        app.post("/close")(self.close)
        return app

    async def activate(self, body: WorkspaceActivation) -> dict[str, JsonValue]:
        key = body.agent_session_id
        if key in self._closed or key in self._activations:
            raise HTTPException(409, "AgentVista session is closed or already active")
        task = asyncio.create_task(
            self._execute(
                body.episode.model_copy(update={"capture_rollout_id": body.rollout_id}), model_url=body.model_url
            )
        )
        self._activations[key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if not task.done():
                if not task.cancelling():
                    task.cancel()
                await asyncio.shield(asyncio.gather(task, return_exceptions=True))
            self._activations.pop(key, None)

    async def close(self, body: WorkspaceClose) -> dict[str, bool]:
        key = body.agent_session_id
        self._closed.fence(key, True)
        if task := self._activations.get(key):
            if not task.cancelling():
                task.cancel()
            await asyncio.shield(asyncio.gather(task, return_exceptions=True))
        return {"cleanup_confirmed": True}

    def _binding_config(self) -> dict:
        """Reconstruct the settings included in result bindings written before workspace placement."""
        settings = self.config.model_dump(exclude={"agent_name"})
        if name := self.config.agent_name:
            public = get_first_server_config_dict(self.server_client.global_config_dict, name)
            published = AgentVistaConfig(name=name, **public).model_dump()
            settings.update({key: published[key] for key in public if key in published and key in settings})
            settings["name"] = name
        return settings

    async def _execute(self, body: AgentVistaRunRequest, *, model_url: str) -> dict[str, JsonValue]:
        # Capture IDs distinguish repeats and make HTTP retries idempotent.
        rollout_id = maybe_rollout_id_from_run_body(body)
        if not rollout_id:
            raise HTTPException(400, "AgentVista Bench requires _ng_rollout_id; enable Gym observability")
        identity = hashlib.sha256(rollout_id.encode()).hexdigest()
        from responses_api_agents.agentvista_agent.runtime import HARNESS_VERSION

        requested_version = body.verifier_metadata.get("harness_version")
        if requested_version and requested_version != HARNESS_VERSION:
            raise AgentSessionConflictError(
                "Prepared dataset targets a different harness version; prepare it again",
            )
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "request": body.model_dump(),
                    "config": self._binding_config(),
                    "harness_version": HARNESS_VERSION,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        output = output_path(self.config.output_root) / identity
        if identity in self._fingerprints and self._fingerprints[identity] != fingerprint:
            raise AgentSessionConflictError("Rollout ID reused with different request")
        if identity not in self._inflight:
            self._fingerprints[identity] = fingerprint
            self._inflight[identity] = asyncio.create_task(
                self._episode(body, output, fingerprint, rollout_id, model_url=model_url)
            )
        # Duplicate requests share completion; cancelling the owning request cleans up the episode.
        task = self._inflight[identity]
        try:
            return await task
        finally:
            if task.done():
                self._inflight.pop(identity, None)
                self._fingerprints.pop(identity, None)

    async def _episode(
        self, body: AgentVistaRunRequest, output: Path, fingerprint: str, rollout_id: str, *, model_url: str
    ) -> dict[str, JsonValue]:
        async with self._semaphore:
            output.mkdir(parents=True, exist_ok=True)
            # A persisted binding prevents retries from silently changing the task.
            binding = output / "binding.json"
            try:
                with binding.open("x") as stream:
                    json.dump({"fingerprint": fingerprint, "rollout_id": rollout_id}, stream)
            except FileExistsError:
                if json.loads(binding.read_text())["fingerprint"] != fingerprint:
                    raise AgentSessionConflictError("Rollout ID reused with different request")
                result_path = output / "result.json"
                if not result_path.exists():
                    raise AgentSessionConflictError(
                        "Incomplete episode requires inspection; use a new rollout ID to retry",
                    )
                return json.loads(result_path.read_text())
            config = self.config.model_dump()
            # Row sampling controls from the public CLI override the configured defaults.
            sampling = body.responses_create_params
            for name, target in (
                ("temperature", "temperature"),
                ("top_p", "top_p"),
                ("max_output_tokens", "output_tokens"),
            ):
                value = getattr(sampling, name, None)
                if value is not None:
                    config[target] = value
            config.update(
                defer_verification=True,
                output=str(output),
                code_sandbox_python=self.config.code_sandbox_python or sys.executable,
                task_id=body.verifier_metadata["task_id"],
                source_sha256=body.verifier_metadata["source_sha256"],
                model=self.config.model_name,
                endpoint=model_url,
            )
            config_path = output / "worker.json"
            config_path.write_text(json.dumps(config, indent=2))
            env = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("VERIFIER_") and key != WORKSPACE_TRIAL_TOKEN_ENV
            }
            gym_root = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = gym_root + os.pathsep + str(Path(self.config.source_root).resolve())
            env["AGENTVISTA_ROOT"] = str(Path(self.config.source_root).resolve())
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for key, folder in {
                "HOME": "home",
                "XDG_CACHE_HOME": "cache",
                "XDG_CONFIG_HOME": "config",
                "XDG_DATA_HOME": "data",
                "XDG_STATE_HOME": "state",
                "HF_HOME": "huggingface",
                "MPLCONFIGDIR": "matplotlib",
                "IPYTHONDIR": "ipython",
                "JUPYTER_DATA_DIR": "jupyter-data",
                "JUPYTER_RUNTIME_DIR": "jupyter-runtime",
                "TMPDIR": "tmp",
            }.items():
                directory = output / "storage" / folder
                directory.mkdir(parents=True, exist_ok=True)
                env[key] = str(directory)
            process = None
            with (output / "worker.log").open("w") as log:
                try:
                    process = await asyncio.create_subprocess_exec(
                        self.config.worker_python or sys.executable,
                        "-m",
                        "responses_api_agents.agentvista_agent.runtime.default_worker"
                        if self.config.harness == "default"
                        else "responses_api_agents.agentvista_agent.runtime.worker",
                        str(config_path),
                        env=env,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                    await asyncio.wait_for(process.wait(), timeout=self.config.episode_timeout)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    if process and process.returncode is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            await asyncio.wait_for(process.wait(), timeout=45)
                        except asyncio.TimeoutError:
                            os.killpg(process.pid, signal.SIGKILL)
                            await process.wait()
                    raise
            result_path = output / "result.json"
            if not result_path.is_file():
                raise HTTPException(500, f"Worker exited without result; inspect {output}")
            return json.loads(result_path.read_text())


if __name__ == "__main__":
    AgentVistaWorkspaces.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AgentVistaWorkspaces.run_webserver()
