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
"""Start a Gym model server inside a declared task sandbox sidecar."""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import re
import shlex
import shutil
import socket
import sys
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from http.client import HTTPConnection
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import BaseModel, Field, model_validator

from nemo_gym.client.server_client import apply_rollout_prefix
from nemo_gym.config.config_types import ROLLOUT_PATH_PREFIX
from nemo_gym.config.global_config import MODEL_CALL_SAMPLING_BLOCK, ModelCallSamplingConfig
from nemo_gym.core.failure_kinds import MODEL_TRANSPORT_ERROR
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.models.model_call_capture import CaptureStore, ModelCallCaptureConfig
from nemo_gym.sandbox.api import AsyncSandbox, AsyncSandboxSidecar
from nemo_gym.sandbox.providers.base import SandboxExecResult, SandboxResources, SandboxSidecarSpec
from nemo_gym.telemetry.setup import telemetry_env


class ModelSidecarConfig(BaseModel):
    """A preinstalled Gym model server in a sandbox-owned container."""

    image: str = Field(min_length=1)
    # The task sandbox's own route to the model, provisioned independently from the framework's model endpoint.
    # The network authorizes it. Task code can read the sidecar, so the host's key and headers never go there.
    upstream_base_url: str = Field(min_length=1)
    name: str = "gym-model"
    python: str = "python"
    remote_dir: str = "/tmp/nemo-gym-model"
    # A set `port` is the sidecar port the task sandbox reaches over the network: `sidecars()` declares it and the model
    # server binds every interface. Without one (`port: null`) the model server binds the sandbox loopback on a free
    # port, for a provider whose sidecars share the task container's network namespace. A null `registry_port` is
    # likewise picked free on the loopback.
    port: int | None = Field(default=19001, ge=1024, le=65535)
    registry_port: int | None = Field(default=19000, ge=1024, le=65535)
    start_timeout_s: float = Field(default=45, gt=0, allow_inf_nan=False)
    shutdown_timeout_s: float = Field(default=15, gt=0, allow_inf_nan=False)
    capture_export_timeout_s: float = Field(default=120, gt=0, allow_inf_nan=False)
    # Bounds the whole session, including idle time and continuation activations.
    max_lifetime_s: float = Field(default=172800, gt=0, allow_inf_nan=False)
    cpu: float = Field(default=1, gt=0)
    memory_mib: int = Field(default=2048, gt=0)
    provider_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_paths(self) -> ModelSidecarConfig:
        if not PurePosixPath(self.remote_dir).is_absolute() or ".." in PurePosixPath(self.remote_dir).parts:
            raise ValueError("remote_dir must be an absolute normalized sandbox path")
        if self.port is not None and self.port == self.registry_port:
            raise ValueError("model and registry must use different ports")
        url = urlsplit(self.upstream_base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("upstream_base_url must be an HTTP(S) endpoint without credentials, query or fragment")
        return self

    def sidecars(self) -> list[SandboxSidecarSpec]:
        """Declare the model port that the task sandbox may reach, if the sidecar has one."""
        return [
            SandboxSidecarSpec(
                name=self.name,
                image=self.image,
                env=telemetry_env(),
                resources=SandboxResources(cpu=self.cpu, memory_mib=self.memory_mib),
                provider_options=self.provider_options,
                ports=() if self.port is None else (self.port,),
            )
        ]


def _block(resolved_config: Mapping[str, Any], name: str) -> Any:
    """One top-level setting of the resolved config as plain data, or None when the run sets none."""
    value = resolved_config.get(name)
    return OmegaConf.to_container(value, resolve=True) if isinstance(value, (DictConfig, ListConfig)) else value


def _capture_config(resolved_config: Mapping[str, Any]) -> ModelCallCaptureConfig:
    """The run's model-call capture settings, read without resolving the rest of the config."""
    names = (
        "observability_enabled",
        "model_call_capture_dir",
        "trajectory_schema_version",
        "model_call_capture_servers",
        "model_call_capture_sample_every",
        "model_call_capture_min_free_gib",
    )
    return ModelCallCaptureConfig.model_validate(
        {n: _block(resolved_config, n) for n in names if n in resolved_config}
    )


def _records_policy_calls(capture: ModelCallCaptureConfig) -> bool:
    """Whether the run records the calls of `policy_model`, the server the sidecar runs."""
    return capture.observability_enabled and capture.records_server("policy_model")


def _has_free_space(root: Path, min_free_gib: float) -> bool:
    """The free-space floor of the host's capture gate, for records the sidecar adds to the run's directory."""
    if not min_free_gib:
        return True
    try:
        stat = os.statvfs(root)
    except OSError:
        return False
    return stat.f_bavail * stat.f_frsize >= int(min_free_gib * 2**30)


def model_only_config(resolved_config: Mapping[str, Any], config: ModelSidecarConfig) -> dict[str, Any]:
    """Copy the resolved VLLM model, preserving sampling, conversion and failure policy.

    The input is Gym's merged config with any profile overrides applied.
    Agent/resource nodes and host registry addresses never enter the sidecar config.
    """
    try:
        node = resolved_config["policy_model"]["responses_api_models"]["vllm_model"]
    except KeyError:
        raise ValueError("model_sidecar requires policy_model.responses_api_models.vllm_model") from None
    model = (
        OmegaConf.to_container(node, resolve=True, throw_on_missing=True)
        if isinstance(node, DictConfig)
        else deepcopy(node)
    )
    if not isinstance(model, dict):
        raise ValueError("resolved policy_model.responses_api_models.vllm_model must be a mapping")
    if "${" in json.dumps(model):
        raise ValueError("model config must be resolved before staging")
    if model.get("endpoint_file") or model.get("generation_cut_control_url"):
        raise ValueError(
            "model_sidecar requires a static upstream without an endpoint file or generation-cut control URL"
        )
    # The task route uses network authorization. The framework endpoint's key and headers never reach the stage.
    model.update(base_url=config.upstream_base_url, api_key="gym", default_headers={})
    model.update(
        host="127.0.0.1" if config.port is None else "0.0.0.0",
        port=config.port,
        num_workers=1,
        entrypoint="app.py",
    )
    staged: dict[str, Any] = {
        "head_server": {"host": "127.0.0.1", "port": config.registry_port},
        "policy_model": {"responses_api_models": {"vllm_model": model}},
    }
    # A training framework's sampling arrives in the URL. With the run's block, a call without it fails on this
    # server, as on the host's; without the block the call would sample with the server's own settings.
    block = _block(resolved_config, MODEL_CALL_SAMPLING_BLOCK)
    if block is not None and "policy_model" in ModelCallSamplingConfig.model_validate(block).required_model_servers:
        staged[MODEL_CALL_SAMPLING_BLOCK] = {"required_model_servers": ["policy_model"]}
    capture = _capture_config(resolved_config)
    if _records_policy_calls(capture):
        # Records land in the sidecar; start_model_sidecar copies them to the run's capture directory at shutdown.
        # The sidecar samples by the same rollout key as the host's servers. The free-space floor guards the host's
        # disk, so the export checks it there.
        staged.update(
            observability_enabled=True,
            trajectory_schema_version=capture.trajectory_schema_version,
            model_call_capture_dir=f"{config.remote_dir}/capture",
            model_call_capture_sample_every=capture.model_call_capture_sample_every,
        )
    return staged


_ID = re.compile(r"[A-Za-z0-9._-]+\Z")
_LOG = logging.getLogger(__name__)


_PREPARE = "from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(mode=0o700, parents=True)"
_STOP = """from pathlib import Path
import sys
root = Path(sys.argv[1])
if root.is_dir():
    (root / "stop").touch()
    (root / "config.json").unlink(missing_ok=True)
"""
# A fresh exec can recover the supervisor's status after its original observation stream is lost.
# It says first that it runs, and repeats the supervisor's readiness announcement once the supervisor has
# published it, as a stream lost during startup would have carried it.
# The supervisor publishes the status only after its model and registry children have been reaped.
_WAIT_FOR_EXIT = """from pathlib import Path
import sys, time
root = Path(sys.argv[1])
print("waiting", flush=True)
announced = False
while not (root / "exit").exists():
    if not announced and (root / "ready").exists():
        print((root / "ready").read_text(), end="", flush=True)
        announced = True
    time.sleep(0.1)
raise SystemExit(int((root / "exit").read_text()))
"""
_READY = "NEMO_GYM_MODEL_SIDECAR_READY"
# A status waiter that could not start is tried again this many times, waiting 1 s, 2 s, then 4 s between tries. A
# provider connection that has just lost an exec stream can refuse the next exec for a moment although the sandbox
# is up.
_WAITER_START_ATTEMPTS = 4
_WAITER_START_DELAY_S = 1.0
# The harness calls the model from the task container, so the start checks that route from there, with python3 or,
# in an image without it, bash. Any reply but 200 from the model server's /readyz fails the check.
_ROUTE_FETCH = (
    "import http.client, sys, urllib.parse; "
    "url = urllib.parse.urlsplit(sys.argv[1]); "
    "conn = http.client.HTTPConnection(url.hostname, url.port, timeout=float(sys.argv[2])); "
    "conn.request('GET', '/readyz'); "
    "status = conn.getresponse().status; print(status); sys.exit(int(status != 200))"
)
_ROUTE_BASH = (
    'exec 3<>"/dev/tcp/$1/$2" || exit 1; '
    "printf 'GET /readyz HTTP/1.0\\r\\n\\r\\n' >&3; "
    'read -r proto status rest <&3 || exit 1; echo "$status"; [ "$status" = 200 ]'
)
_CAPTURE_PROBE = """import json, sys
from nemo_gym.models.model_call_capture import CaptureStore
store = CaptureStore(sys.argv[1], create=False)
path = store.path_for(sys.argv[2])
print(json.dumps({"path": str(path), "records": path.exists(),
                  "incomplete": store.is_incomplete(sys.argv[2]) or store.has_pending(sys.argv[2])}))
"""


class ModelSidecarError(RuntimeError):
    """The sandbox model server could not start or quiesce."""


class ModelSidecarStartTimeout(ModelSidecarError, TimeoutError):
    """The model sidecar did not announce readiness within ``start_timeout_s``."""


@dataclass
class _StartSteps:
    """The steps of a model sidecar's start and how long each took, for the start timeout and the ready line."""

    current: str = "prepare"
    began: float = field(default_factory=monotonic)
    finished: list[str] = field(default_factory=list)
    opened: float = field(init=False)

    def __post_init__(self) -> None:
        self.opened = self.began

    def enter(self, step: str) -> None:
        now = monotonic()
        self.finished.append(f"{self.current} {now - self.began:.1f}s")
        self.current, self.began = step, now

    def where(self) -> str:
        """Where the start is, such as "in server start at 41.3s, after prepare 2.4s, upload 1.3s"."""
        after = f", after {', '.join(self.finished)}" if self.finished else ""
        return f"in {self.current} at {monotonic() - self.began:.1f}s{after}"

    def took(self) -> str:
        """Every step's time, the current one's so far, such as "prepare 2.4s, upload 1.3s, server start 60.4s"."""
        return ", ".join([*self.finished, f"{self.current} {monotonic() - self.began:.1f}s"])


def _check_exec(result: SandboxExecResult, operation: str) -> None:
    if result.error_type is not None or result.return_code != 0:
        raise ModelSidecarError(f"Model sidecar {operation} failed ({result.error_type or result.return_code})")


async def _check_route(sandbox: AsyncSandbox, route: str, *, timeout_s: float) -> None:
    """Fail unless the task container reaches the model server at ``route``, the origin its harness will call."""
    url = urlsplit(route)
    probe = (
        "if command -v python3 >/dev/null; then "
        f"python3 -I -c {shlex.quote(_ROUTE_FETCH)} {shlex.quote(route)} {min(10.0, timeout_s):g}; "
        "elif command -v bash >/dev/null; then "
        f"bash -c {shlex.quote(_ROUTE_BASH)} probe {shlex.quote(url.hostname or '')} {url.port}; "
        "else exit 127; fi"
    )
    result = await sandbox.exec(probe, cwd="/", timeout_s=timeout_s)
    if result.error_type is None and result.return_code == 0:
        return
    if result.error_type is None and result.return_code == 127:
        raise ModelSidecarError(f"The task sandbox has neither python3 nor bash to check its route to {route}")
    lines = (result.stderr or result.stdout or "").strip().splitlines()
    detail = result.error_type or (lines[-1][:300] if lines else f"exit {result.return_code}")
    raise ModelSidecarError(f"The task sandbox cannot reach the model sidecar at {route} ({detail})")


@dataclass
class ModelSidecar:
    """A model listener owned by an agent session; ready once ``start_model_sidecar`` returns it."""

    _origin: str
    registry_port: int
    rollout_id: str
    _stop: Callable[[], Awaitable[None]] = field(repr=False)
    _run: asyncio.Task[SandboxExecResult] | None = field(default=None, repr=False)
    # The longest its shutdown may take by its own settings, which a session close allows it. 0 sets no budget.
    shutdown_budget_s: float = 0.0
    _shutdown_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)

    @property
    def base_url(self) -> str:
        """The sidecar API URL with the session's rollout context."""
        return f"{apply_rollout_prefix(self._origin, self.rollout_id)}/v1"

    def check_running(self, *, operation: str = "model_sidecar_activation") -> None:
        """Refuse a new activation after the model listener has exited."""
        if self._run is None or not self._run.done():
            return
        # Preserve a provider event or cancellation exactly, without inferring a task-container OOM.
        result = self._run.result()
        detail = " ".join((result.stderr or "").split())[:300]
        raise NgFailureEvent(
            boundary="model",
            failure_kind=MODEL_TRANSPORT_ERROR,
            failure_reason=(
                f"Model sidecar status unavailable ({result.error_type}{': ' + detail if detail else ''})"
                if result.error_type is not None
                else f"Model sidecar exited ({result.return_code})"
            ),
            operation=operation,
            stage="agent",
        )

    async def wait_for_activation(self, activation: asyncio.Task[SandboxExecResult]) -> None:
        """Observe the listener until the harness finishes, preserving an already settled harness outcome.

        Waiting or cancelling this waiter never cancels either session-owned execution. A restored sidecar
        without a live exec handle cannot be observed here and keeps the harness's existing wait path.
        """
        if self._run is None:
            return
        await asyncio.wait({activation, self._run}, return_when=asyncio.FIRST_COMPLETED)
        if not activation.done():
            self.check_running(operation="model_sidecar_execution")

    def local_url(self, model_base_url: str) -> str:
        """The sidecar form of ``model_base_url``, the URL the harness would call without a sidecar.

        Everything the framework puts in that URL after the server's address belongs to the activation: the rollout,
        the training-token tag, the sampling values and the trace context. The sidecar's server reads the same
        segments, so only the address changes.
        """
        path = urlsplit(model_base_url).path
        start = path.find(f"/{ROLLOUT_PATH_PREFIX}/")
        if start < 0:
            raise ModelSidecarError("The model URL carries no rollout segment to forward to the sidecar")
        return f"{self._origin}{path[start:]}"

    @property
    def stopped(self) -> bool:
        """Whether the sidecar process was seen to exit, whatever its status. Its supervisor reaps the model first."""
        run = self._run
        return (
            run is not None
            and run.done()
            and not run.cancelled()
            and run.exception() is None
            and run.result().error_type is None
        )

    async def shutdown(self) -> None:
        """Confirm sidecar shutdown once while the sandbox is still reachable."""
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.create_task(self._stop())
        await asyncio.shield(self._shutdown_task)


async def start_model_sidecar(
    sandbox: AsyncSandbox,
    resolved_config: Mapping[str, Any],
    config: ModelSidecarConfig,
    *,
    rollout_id: str,
    on_launch: Callable[[ModelSidecar], None] | None = None,
) -> ModelSidecar:
    """Stage a model-only config and wait for its model server and registry.

    ``on_launch`` receives the sidecar just before its process starts. An unsuccessful start requests the sidecar's
    shutdown before returning control to the caller, so a caller holding the sidecar learns from ``shutdown`` and
    ``stopped`` whether that stop reached the process.
    """
    if not _ID.fullmatch(rollout_id):
        raise ValueError("rollout_id must be a valid Gym correlation key")
    token = uuid4().hex
    config = config.model_copy(update={"remote_dir": f"{config.remote_dir}/{token}"})
    staged = model_only_config(resolved_config, config)
    sidecar: AsyncSandboxSidecar = sandbox.sidecar(config.name)
    origin = None if config.port is None else sidecar.url(config.port)
    run: asyncio.Task[SandboxExecResult] | None = None
    capture = _capture_config(resolved_config)
    host_store = CaptureStore(capture.model_call_capture_dir) if _records_policy_calls(capture) else None
    serving = False
    process_exited = False

    def prompt_exit_checks() -> AbstractContextManager[None]:
        # A provider that polls command status backs off over a rollout-long command. Without this scope it can see
        # the supervisor's exit long after it happened, past the shutdown budget.
        # A stopped sandbox has no commands to wake, and a sandbox double without the scope gets a no-op one.
        scope = getattr(sandbox, "checkpoint_exec_polling", None)
        return scope() if scope is not None and getattr(sandbox, "started", False) else nullcontext()

    async def quiesce() -> None:
        started = monotonic()
        try:
            async with asyncio.timeout(config.shutdown_timeout_s):
                with prompt_exit_checks():
                    result = await sidecar.exec(
                        config.python, "-c", _STOP, config.remote_dir, timeout_s=config.shutdown_timeout_s
                    )
                    _check_exec(result, "stop request")
                    _LOG.debug(
                        "Model sidecar of %s got the stop request after %.1f s", rollout_id, monotonic() - started
                    )
                    if run is not None:
                        _check_exec(await asyncio.shield(run), "shutdown")
                        _LOG.debug("Model sidecar of %s exited after %.1f s", rollout_id, monotonic() - started)
        finally:
            if run is not None:
                if run.done() and not run.cancelled():
                    run.exception()
                else:
                    # This only releases the exec waiter. A lost stop request leaves a quiescence gap.
                    run.cancel()

    async def export_capture(*, incomplete: bool = False) -> None:
        """Copy the rollout's model-call records to the run's capture directory, as the host's server would write."""
        async with asyncio.timeout(config.capture_export_timeout_s):
            probe = await sidecar.exec(
                config.python,
                "-c",
                _CAPTURE_PROBE,
                f"{config.remote_dir}/capture",
                rollout_id,
                timeout_s=config.capture_export_timeout_s,
            )
            _check_exec(probe, "capture probe")
            found = json.loads(probe.stdout or "{}")
            if found["records"] and not await asyncio.to_thread(
                _has_free_space, host_store.root, capture.model_call_capture_min_free_gib
            ):
                # As the host's servers do below the floor: no records, and the rollout's capture is incomplete.
                _LOG.warning(
                    "Model-sidecar capture of %s not exported: free space is below the %.1f GiB floor.",
                    rollout_id,
                    capture.model_call_capture_min_free_gib,
                )
                await asyncio.to_thread(host_store.mark_incomplete, rollout_id)
            elif found["records"]:
                with TemporaryDirectory(prefix="nemo-gym-model-sidecar-") as local:
                    records = Path(local) / "records.jsonl"
                    await sidecar.download(found["path"], records)

                    def append() -> None:
                        try:
                            with host_store.path_for(rollout_id).open("ab") as target, records.open("rb") as source:
                                # Serialize with the host writers, without blocking other agent sessions.
                                fcntl.flock(target.fileno(), fcntl.LOCK_EX)
                                shutil.copyfileobj(source, target, length=1024 * 1024)
                                target.flush()
                                os.fsync(target.fileno())
                            if incomplete or found["incomplete"]:
                                host_store.mark_incomplete(rollout_id)
                        except BaseException:
                            host_store.mark_incomplete(rollout_id)
                            raise

                    writer = asyncio.create_task(asyncio.to_thread(append))
                    try:
                        await asyncio.shield(writer)
                    finally:
                        # A cancelled await cannot stop filesystem IO. Keep the download until its writer exits.
                        await writer
            elif incomplete or found["incomplete"]:
                await asyncio.to_thread(host_store.mark_incomplete, rollout_id)

    async def exited_after_stop() -> bool:
        """Whether the supervisor exited after a stop whose wait gave up, so its records are whole and can be exported."""
        with prompt_exit_checks():
            result = await sidecar.exec(
                config.python, "-c", _WAIT_FOR_EXIT, config.remote_dir, timeout_s=config.shutdown_timeout_s
            )
        return result.error_type is None

    async def stop() -> None:
        nonlocal process_exited
        quiesce_error: BaseException | None = None
        try:
            await quiesce()
        except BaseException as error:
            quiesce_error = error
        try:
            if serving and host_store is not None:
                if not process_exited and isinstance(quiesce_error, Exception):
                    process_exited = await exited_after_stop()
                if process_exited:
                    # Export once the supervisor has stopped accepting calls, including a failed process exit.
                    await export_capture(incomplete=quiesce_error is not None)
                else:
                    await asyncio.to_thread(host_store.mark_incomplete, rollout_id)
        except BaseException:
            if serving and host_store is not None:
                try:
                    await asyncio.to_thread(host_store.mark_incomplete, rollout_id)
                except Exception:
                    _LOG.exception("Could not mark model-sidecar capture incomplete")
            if quiesce_error is None:
                raise
            _LOG.exception("Could not export capture after an unclean model-sidecar shutdown")
        if quiesce_error is not None:
            raise quiesce_error

    # The stop takes up to shutdown_timeout_s. With records to copy, a stop that gave up waits as long again for the
    # exit, and the export then takes up to capture_export_timeout_s.
    budget = config.shutdown_timeout_s
    if host_store is not None:
        budget += config.shutdown_timeout_s + config.capture_export_timeout_s
    handle = ModelSidecar(origin or "", config.registry_port or 0, rollout_id, stop, shutdown_budget_s=budget)
    # The announcement names the registry and model ports, which a loopback sidecar picks only as it starts.
    ready: asyncio.Future[tuple[int, int]] = asyncio.get_running_loop().create_future()
    marker = f"{_READY} {token} "
    pending = ""

    def on_stdout(text: str) -> None:
        nonlocal pending
        *lines, pending = (pending + text).split("\n")
        for line in lines:
            if line.startswith(marker) and not ready.done():
                ports = line.removeprefix(marker).split()
                if len(ports) == 2 and all(port.isascii() and port.isdecimal() for port in ports):
                    registry_port, model_port = map(int, ports)
                    if 0 < registry_port <= 65535 and 0 < model_port <= 65535:
                        ready.set_result((registry_port, model_port))

    start_window = asyncio.timeout(config.start_timeout_s)

    def on_waiter_stdout(text: str) -> None:
        waiting.set()
        on_stdout(text)

    waiting = asyncio.Event()
    steps = _StartSteps()
    try:
        async with start_window:
            result = await sidecar.exec(
                config.python, "-c", _PREPARE, config.remote_dir, timeout_s=config.start_timeout_s
            )
            _check_exec(result, "prepare")
            steps.enter("upload")
            # The stage holds the resolved model settings. Use the container's file transfer, not the exec argv.
            with TemporaryDirectory(prefix="nemo-gym-model-sidecar-") as local:
                staged_path = Path(local) / "config.json"
                staged_path.write_text(json.dumps(staged))
                await sidecar.upload(staged_path, f"{config.remote_dir}/config.json")
            steps.enter("server start")

            async def observe_process() -> SandboxExecResult:
                nonlocal process_exited
                deadline = monotonic() + config.start_timeout_s + config.max_lifetime_s + config.shutdown_timeout_s
                result = await sidecar.exec(
                    config.python,
                    "-u",
                    "-m",
                    "nemo_gym.agents.utils.model_sidecar",
                    config.remote_dir,
                    token,
                    str(config.start_timeout_s),
                    str(config.shutdown_timeout_s / 3),
                    str(config.max_lifetime_s),
                    timeout_s=config.start_timeout_s + config.max_lifetime_s + config.shutdown_timeout_s,
                    on_stdout=on_stdout,
                )
                unstarted = 0
                while result.error_type is not None and monotonic() < deadline:
                    # Losing an exec stream says nothing about whether the remote listener is still running. Wait
                    # for its status again after every lost stream, unless the waiter could not even start.
                    if not ready.done() and steps.current != "status wait":
                        steps.enter("status wait")
                    waiting.clear()
                    result = await sidecar.exec(
                        config.python,
                        "-c",
                        _WAIT_FOR_EXIT,
                        config.remote_dir,
                        timeout_s=max(0.1, deadline - monotonic()),
                        on_stdout=on_waiter_stdout,
                    )
                    if waiting.is_set() or result.error_type is None:
                        unstarted = 0
                        continue
                    unstarted += 1
                    if unstarted == _WAITER_START_ATTEMPTS:
                        break
                    await asyncio.sleep(
                        min(_WAITER_START_DELAY_S * 2 ** (unstarted - 1), max(0.0, deadline - monotonic()))
                    )
                process_exited = result.error_type is None
                return result

            if on_launch is not None:
                on_launch(handle)
            run = handle._run = asyncio.create_task(observe_process())
            await asyncio.wait({run, ready}, return_when=asyncio.FIRST_COMPLETED)
            if run.done():
                _check_exec(run.result(), "startup")
                raise ModelSidecarError("Model sidecar exited before readiness")
            handle.registry_port, model_port = ready.result()
            route = origin or f"http://127.0.0.1:{model_port}"
            # Readiness was seen inside the sidecar. A network policy or provider port setting can still block the
            # task container's route, which would otherwise fail every model call of the rollout instead.
            steps.enter(f"route check of {route}")
            await _check_route(sandbox, route, timeout_s=config.start_timeout_s)
            handle._origin = route
            serving = True
            # Every start reports its time, not only one that timed out, so start_timeout_s can be set from real
            # starts. Server processes may not set up logging, so this goes to stderr like the sidecar's own messages.
            print(
                f"Model sidecar for rollout {rollout_id} was ready in {monotonic() - steps.opened:.1f}s of "
                f"{config.start_timeout_s:g}s: {steps.took()}",
                file=sys.stderr,
                flush=True,
            )
            return handle
    except BaseException as error:
        # Read before the cleanup, which takes time of its own.
        failed_at = steps.where()
        # The stop runs once, as the sidecar's shutdown, whose outcome a caller holding the sidecar reads.
        if handle._shutdown_task is None:
            handle._shutdown_task = asyncio.create_task(stop())
        cleanup = handle._shutdown_task
        # The caller may release the sandbox as soon as this method returns or raises.
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        try:
            cleanup.result()
        except Exception:
            _LOG.exception("Could not confirm shutdown after a failed model-sidecar start")
        if isinstance(error, TimeoutError) and start_window.expired():
            raise ModelSidecarStartTimeout(
                f"Model sidecar was not ready within {config.start_timeout_s:g}s, timed out {failed_at}"
            ) from error
        raise
    finally:
        ready.cancel()


def _serve(root: Path, token: str, start_timeout_s: float, grace_s: float, max_lifetime_s: float) -> int:
    from nemo_gym.config.global_config import (
        NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME,
        NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME,
        GlobalConfigDictParserConfig,
        get_global_config_dict,
        reset_global_config_dict,
    )
    from nemo_gym.server_runtime.supervisor.server_supervisor import ServerStartupStopped, ServerSupervisor

    # A sidecar may inherit a worker's Gym config. Load only the explicitly staged config.
    os.environ.pop(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, None)
    os.environ.pop(NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME, None)
    reset_global_config_dict()
    staged_path = root / "config.json"
    stop_path = root / "stop"
    try:
        if stop_path.exists():
            return 0
        config = json.loads(staged_path.read_text())
    finally:
        staged_path.unlink(missing_ok=True)
    config.update(
        head_server_spinup_timeout_seconds=start_timeout_s,
        server_spinup_timeout_seconds=start_timeout_s,
        server_shutdown_timeout_seconds=grace_s,
        # Listener readiness only. No upstream probe or model invocation during bootstrap.
        model_endpoint_readiness_timeout_seconds=0,
    )
    if config["head_server"]["port"] is None:
        # The registry's free port is picked here. The config parser picks the model server's free port and keeps it
        # off this one.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            config["head_server"]["port"] = probe.getsockname()[1]

    supervisor = ServerSupervisor(use_current_environment=True, stop_requested=stop_path.exists)
    try:
        supervisor.start(
            GlobalConfigDictParserConfig(
                initial_global_config_dict=OmegaConf.create(config),
                skip_load_from_cli=True,
                skip_load_from_dotenv=True,
                skip_exporters=True,
            )
        )
    except ServerStartupStopped as error:
        return 0 if error.clean else 1

    expired = False
    try:
        resolved = get_global_config_dict()
        registry_port = resolved.head_server.port
        model_port = resolved.policy_model.responses_api_models.vllm_model.port
        for port in (registry_port, model_port):
            connection = HTTPConnection("127.0.0.1", port, timeout=min(1, start_timeout_s))
            try:
                connection.request("GET", "/readyz")
                if connection.getresponse().status != 200:
                    raise ModelSidecarError(f"Model sidecar listener on port {port} is not ready")
            finally:
                connection.close()
        if not stop_path.exists():
            supervisor.poll()
            announcement = f"{_READY} {token} {registry_port} {model_port}\n"
            (root / "ready.tmp").write_text(announcement)
            os.replace(root / "ready.tmp", root / "ready")
            print(announcement, end="", flush=True)
        deadline = monotonic() + max_lifetime_s
        while not stop_path.exists():
            remaining = deadline - monotonic()
            if remaining <= 0:
                expired = True
                print("Model sidecar reached max_lifetime_s", file=sys.stderr, flush=True)
                break
            supervisor.poll()
            sleep(min(0.1, remaining))
    finally:
        clean = supervisor.shutdown()
    return 0 if clean and not expired else 1


if __name__ == "__main__":
    _root, _token, _start, _grace, _run = sys.argv[1:]
    _exit = 1
    try:
        _exit = _serve(Path(_root), _token, float(_start), float(_grace), float(_run))
    except Exception as error:
        # Startup errors may contain values from the resolved model config.
        print(f"Model sidecar process failed ({type(error).__name__})", file=sys.stderr)
        _exit = 1
    finally:
        # The per-launch directory prevents a status from a previous model process being reused.
        _status = Path(_root) / "exit.tmp"
        _status.write_text(str(_exit))
        _status.replace(Path(_root) / "exit")
    raise SystemExit(_exit)
