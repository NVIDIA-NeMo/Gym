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
import asyncio
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import aiohttp
import psutil
import pytest
from aiohttp import web
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.agents.utils import model_sidecar
from nemo_gym.agents.utils.model_sidecar import (
    ModelSidecar,
    ModelSidecarConfig,
    ModelSidecarError,
    ModelSidecarStartTimeout,
    _serve,
    model_only_config,
    start_model_sidecar,
)
from nemo_gym.client.server_client import apply_rollout_prefix
from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME
from nemo_gym.core.correlation import parse_path
from nemo_gym.core.failure_kinds import MODEL_TRANSPORT_ERROR
from nemo_gym.core.model_call_sampling import ModelCallSampling, encode_model_sampling
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.models.model_call_capture import CaptureStore
from nemo_gym.sandbox.api import AsyncSandboxSidecar
from nemo_gym.sandbox.providers.base import SandboxExecResult, SandboxHandle
from nemo_gym.server_runtime.supervisor import server_supervisor
from nemo_gym.telemetry import setup as telemetry_setup


def test_resolved_sampling_is_preserved():
    model = {
        "model": "fake",
        "sampling_overrides": {"temperature": 0.61, "max_tokens": 900},
        "uses_reasoning_parser": True,
        "endpoint_connection_retries": 4,
    }
    source = {"policy_model": {"responses_api_models": {"vllm_model": model}}, "agent": {"unused": True}}
    config = ModelSidecarConfig(image="local-only", upstream_base_url="https://inference.invalid/v1")
    result = model_only_config(source, config)
    assert set(result) == {"head_server", "policy_model"}
    actual = result["policy_model"]["responses_api_models"]["vllm_model"]
    assert actual["sampling_overrides"] == model["sampling_overrides"]
    actual["sampling_overrides"]["temperature"] = 1
    assert model["sampling_overrides"]["temperature"] == 0.61
    assert result["head_server"]["host"] == "127.0.0.1"
    assert config.sidecars()[0].ports == (config.port,)


def test_a_sidecar_without_a_declared_port_serves_on_the_sandbox_loopback():
    source = {"policy_model": {"responses_api_models": {"vllm_model": {"model": "fake"}}}}
    config = ModelSidecarConfig(
        image="local-only", upstream_base_url="https://inference.invalid/v1", port=None, registry_port=None
    )
    result = model_only_config(source, config)
    model = result["policy_model"]["responses_api_models"]["vllm_model"]
    assert (model["host"], model["port"]) == ("127.0.0.1", None)
    assert result["head_server"] == {"host": "127.0.0.1", "port": None}
    assert config.sidecars()[0].ports == ()


def test_task_endpoint_replaces_framework_auth_without_replacing_sampling():
    resolved = OmegaConf.create(
        {
            "framework_endpoint": "https://framework.invalid/v1",
            "temperature": 0.42,
            "unrelated": "${unset_on_purpose}",
            "policy_model": {
                "responses_api_models": {
                    "vllm_model": {
                        "model": "same-model",
                        "base_url": "${framework_endpoint}",
                        "api_key": "synthetic-framework-key",
                        "default_headers": {"X-API-Key": "synthetic-framework-header"},
                        "sampling_overrides": {"temperature": "${temperature}"},
                        "uses_reasoning_parser": True,
                        "propagate_context_overflow_errors": True,
                    }
                }
            },
        }
    )
    config = ModelSidecarConfig(image="test/gym:sidecar", upstream_base_url="https://task-upstream.invalid/v1")

    model = model_only_config(resolved, config)["policy_model"]["responses_api_models"]["vllm_model"]

    assert model["base_url"] == config.upstream_base_url
    assert model["api_key"] == "gym" and model["default_headers"] == {}
    assert model["model"] == "same-model"
    assert model["sampling_overrides"] == {"temperature": 0.42}
    assert model["uses_reasoning_parser"] and model["propagate_context_overflow_errors"]
    assert resolved.policy_model.responses_api_models.vllm_model.api_key == "synthetic-framework-key"


def test_a_sidecar_without_its_own_upstream_route_is_refused_before_anything_is_staged():
    # Task code can read the sidecar, so the host's endpoint, key and headers are never the default.
    with pytest.raises(ValidationError, match="upstream_base_url"):
        ModelSidecarConfig(image="test/gym:sidecar")


def test_reject_unresolved_config():
    with pytest.raises(ValueError, match="resolved"):
        model_only_config(
            {"policy_model": {"responses_api_models": {"vllm_model": {"model": "${name}"}}}},
            ModelSidecarConfig(image="local-only", upstream_base_url="https://inference.invalid/v1"),
        )


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"remote_dir": "tmp/nemo-gym-model"}, "remote_dir must be an absolute normalized sandbox path"),
        ({"remote_dir": "/tmp/../etc"}, "remote_dir must be an absolute normalized sandbox path"),
        ({"port": 19000, "registry_port": 19000}, "model and registry must use different ports"),
        ({"upstream_base_url": "ftp://inference.invalid/v1"}, "upstream_base_url must be an HTTP"),
        (
            {"upstream_base_url": "https://user:key@inference.invalid/v1"},  # pragma: allowlist secret
            "without credentials",
        ),
        ({"upstream_base_url": "https://inference.invalid/v1?key=secret"}, "without credentials, query"),
    ],
)
def test_a_sidecar_config_that_cannot_run_safely_is_refused_with_its_reason(overrides, reason):
    with pytest.raises(ValidationError, match=re.escape(reason)):
        ModelSidecarConfig(image="local-only", **{"upstream_base_url": "https://inference.invalid/v1", **overrides})


@pytest.mark.parametrize(
    ("resolved", "reason"),
    [
        ({"judge_model": {}}, "model_sidecar requires policy_model.responses_api_models.vllm_model"),
        (
            {"policy_model": {"responses_api_models": {"vllm_model": "not-a-mapping"}}},
            "resolved policy_model.responses_api_models.vllm_model must be a mapping",
        ),
        (
            {"policy_model": {"responses_api_models": {"vllm_model": {"endpoint_file": "/run/endpoint"}}}},
            "requires a static upstream without an endpoint file",
        ),
    ],
)
def test_a_model_the_sidecar_cannot_serve_is_refused_before_staging(resolved, reason):
    config = ModelSidecarConfig(image="local-only", upstream_base_url="https://inference.invalid/v1")
    with pytest.raises(ValueError, match=re.escape(reason)):
        model_only_config(resolved, config)


@pytest.mark.parametrize(
    ("root", "min_free_gib", "exported"),
    [
        ("missing", 0, True),
        ("missing", 0.001, False),
        ("present", 0.001, True),
        ("present", 2**40, False),
    ],
    ids=["no-floor", "unreadable-root-fails-closed", "above-floor", "below-floor"],
)
def test_the_capture_export_free_space_gate(tmp_path, root, min_free_gib, exported):
    # The host's floor guards the run's capture directory: without one nothing is checked, and a directory whose free
    # space cannot be read counts as full.
    path = tmp_path if root == "present" else tmp_path / "missing"
    assert model_sidecar._has_free_space(path, min_free_gib) is exported


@pytest.mark.asyncio
async def test_a_task_image_without_python3_or_bash_fails_the_route_check(tmp_path):
    class TaskShell:
        """The task container: a shell whose PATH has neither python3 nor bash."""

        async def exec(self, command, *, cwd, timeout_s):
            process = await asyncio.create_subprocess_shell(
                command,
                cwd=cwd,
                env={"PATH": str(tmp_path)},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()
            return SandboxExecResult(stdout.decode(), stderr.decode(), process.returncode)

    with pytest.raises(
        ModelSidecarError, match=r"neither python3 nor bash to check its route to http://gym-model:19001"
    ):
        await model_sidecar._check_route(TaskShell(), "http://gym-model:19001", timeout_s=5)


class LocalSidecarSandbox:
    """Run provider execs as local subprocesses with a separate capture directory."""

    def __init__(
        self, *, config, hold_readiness=False, lose_observation=False, late_observation_s=0, route_host="127.0.0.1"
    ):
        self.config = config
        self.route_host = route_host
        self.late_observation_s = late_observation_s
        self.hold_readiness = hold_readiness
        self.lose_observation = lose_observation
        self.drop_stream = asyncio.Event()
        self.observation_lost = asyncio.Event()
        self.process_waiter = None
        self.ready = asyncio.Event()
        self.model_spawned = asyncio.Event()
        self.launch = None
        self.child = None
        self.results = []

    def sidecar(self, name):
        ports = () if self.config.port is None else (self.config.port,)
        return AsyncSandboxSidecar(self, SandboxHandle("local", "test", None), name, ports=ports)

    def sidecar_host(self, handle, sidecar):
        return self.route_host

    async def exec(self, command, *, cwd, timeout_s):
        # The task container: a local shell, which reaches the sidecar only at the host `sidecar_host` names.
        process = await asyncio.create_subprocess_shell(
            command, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        async with asyncio.timeout(timeout_s):
            stdout, stderr = await process.communicate()
        return SandboxExecResult(stdout.decode(), stderr.decode(), process.returncode)

    async def upload_sidecar_file(self, handle, sidecar, local, remote):
        assert sidecar == self.config.name
        assert Path(remote).parent.stat().st_mode & 0o777 == 0o700
        self.capture_dir = Path(remote).parent / "capture"
        shutil.copyfile(local, remote)

    async def download_sidecar_file(self, handle, sidecar, remote, local):
        assert sidecar == "gym-model"
        shutil.copyfile(remote, local)

    async def sidecar_exec(self, handle, sidecar, argv, *, timeout_s, on_stdout=None):
        if on_stdout is not None and self.lose_observation:
            self.lose_observation = False
            self.process_waiter = asyncio.create_task(
                self.sidecar_exec(handle, sidecar, argv, timeout_s=timeout_s, on_stdout=on_stdout)
            )
            await self.drop_stream.wait()
            self.observation_lost.set()
            return SandboxExecResult(None, "synthetic exec observation reset", -1, error_type="sandbox")
        assert sidecar == "gym-model"
        assert "fake-test-secret" not in str(argv)
        env = os.environ | {NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME: "poisoned: true"}
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=Path(__file__).resolve().parents[3],
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if on_stdout:
            self.launch = process

        async def read_stdout():
            lines = []
            while line := await process.stdout.readline():
                text = line.decode()
                lines.append(text)
                if text.startswith("Waiting for head server to spin up"):
                    children = psutil.Process(process.pid).children()
                    assert len(children) == 1
                    self.child = children[0]
                    assert self.child.cmdline() == [os.path.abspath(sys.executable), "app.py"]
                    self.model_spawned.set()
                if text.startswith("NEMO_GYM_MODEL_SIDECAR_READY"):
                    self.ready.set()
                    if self.hold_readiness:
                        continue
                if on_stdout:
                    # A streaming provider may split a marker at any byte.
                    on_stdout(text[:10])
                    on_stdout(text[10:])
            return "".join(lines)

        try:
            async with asyncio.timeout(timeout_s):
                stdout, stderr = await asyncio.gather(read_stdout(), process.stderr.read())
                await process.wait()
                if on_stdout:
                    # A provider that polls command status can see the end of a long-running command late.
                    await asyncio.sleep(self.late_observation_s)
            result = SandboxExecResult(stdout, stderr.decode(), process.returncode)
            self.results.append(result)
            return result
        finally:
            if process.returncode is None:
                # A lost exec waiter does not prove the provider killed the process.
                await process.wait()


def _local_config(tmp_path, unused_tcp_port_factory, *, start_timeout_s=12, max_lifetime_s=120, loopback=False):
    return ModelSidecarConfig(
        image="preinstalled-test-image",
        # Only the tests that call the model point this at their fake upstream.
        upstream_base_url="http://127.0.0.1:1/v1",
        python=sys.executable,
        remote_dir=str(tmp_path / "runtime"),
        port=None if loopback else unused_tcp_port_factory(),
        registry_port=None if loopback else unused_tcp_port_factory(),
        start_timeout_s=start_timeout_s,
        shutdown_timeout_s=9,
        max_lifetime_s=max_lifetime_s,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("loopback", [False, True], ids=["declared-port", "loopback"])
async def test_bootstrap_forwards_resolved_sampling_for_responses_and_stops(
    tmp_path, unused_tcp_port_factory, loopback
):
    calls = []

    async def complete(request):
        assert request.headers["Authorization"] == "Bearer gym"
        calls.append(await request.json())
        if len(calls) == 2:
            return web.json_response({"error": {"message": "synthetic rejection"}}, status=400)
        return web.json_response(
            {
                "id": "fake-completion",
                "object": "chat.completion",
                "created": 1,
                "model": "actual-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    upstream_port = runner.addresses[0][1]
    config = _local_config(tmp_path, unused_tcp_port_factory, loopback=loopback).model_copy(
        update={"upstream_base_url": f"http://127.0.0.1:{upstream_port}/v1"}
    )
    sandbox = LocalSidecarSandbox(config=config)
    staged = {
        "policy_model": {
            "responses_api_models": {
                "vllm_model": {
                    "api_key": "fake-test-secret",
                    "base_url": "http://127.0.0.1:1/v1",
                    "model": "actual-model",
                    "sampling_overrides": {"temperature": 0.61, "top_p": 0.72, "max_tokens": 19},
                    "return_token_id_information": False,
                    "uses_reasoning_parser": False,
                    "max_num_tries": 1,
                }
            }
        },
        "ignored": {"responses_api_agents": {"not_a_server": {"entrypoint": "absent.py"}}},
    }
    runtime = None
    try:
        runtime = await start_model_sidecar(sandbox, staged, config, rollout_id="ep.2")
        assert not calls
        if loopback:
            # The ports the sidecar picked as it started, announced with its readiness.
            assert urlsplit(runtime.base_url).hostname == "127.0.0.1"
            assert 0 < runtime.registry_port != urlsplit(runtime.base_url).port
        async with aiohttp.ClientSession() as client:
            async with client.get(f"http://127.0.0.1:{runtime.registry_port}/server_instances") as response:
                (instance,) = await response.json()
                assert instance["process_name"] == "policy_model"
                assert instance["name"] == "vllm_model"
                assert instance["pid"] == sandbox.child.pid
            async with client.get(f"http://127.0.0.1:{runtime.registry_port}/global_config_dict_yaml") as response:
                assert "fake-test-secret" not in await response.text()
            body = {
                "model": "caller-model",
                "input": "hello",
                "temperature": 0.11,
                "top_p": 0.12,
                "max_output_tokens": 50,
            }
            async with client.post(
                f"{runtime.base_url}/responses", json=body, headers={"x-session-id": "episode-session"}
            ) as response:
                assert response.status == 200, await response.text()
                assert (await response.json())["output"][0]["content"][0]["text"] == "hello"
            async with client.post(
                f"{runtime.base_url}/responses", json=body, headers={"x-session-id": "episode-session"}
            ) as response:
                assert response.status >= 400
        assert len(calls) == 2
        for sent in calls:
            assert sent["model"] == "actual-model"
            assert (sent["temperature"], sent["top_p"], sent["max_tokens"]) == (0.61, 0.72, 19)
        assert not list((tmp_path / "runtime").glob("*/config.json"))
    finally:
        if runtime is not None:
            await asyncio.gather(runtime.shutdown(), runtime.shutdown())
        await runner.cleanup()

    assert sandbox.launch.returncode == 0, sandbox.results
    assert not sandbox.child.is_running()
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", runtime.registry_port)) != 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["invalid-config", "cancelled-start", "readiness-timeout"])
async def test_start_failure_stops_local_supervisor(tmp_path, unused_tcp_port_factory, failure):
    config = _local_config(tmp_path, unused_tcp_port_factory)
    sandbox = LocalSidecarSandbox(config=config, hold_readiness=True)
    model = {
        "base_url": "http://127.0.0.1:1/v1",
        "model": "fake",
        "api_key": "fake-test-secret",
        "return_token_id_information": False,
        "uses_reasoning_parser": False,
    }
    if failure == "invalid-config":
        # The sidecar sets its own key, so the server refuses a model without a name instead.
        del model["model"]
    held = []

    def hold(sidecar):
        assert sandbox.launch is None, "the caller must hold the sidecar before its process starts"
        held.append(sidecar)

    task = asyncio.create_task(
        start_model_sidecar(
            sandbox,
            {"policy_model": {"responses_api_models": {"vllm_model": model}}},
            config,
            rollout_id="ep",
            on_launch=hold,
        )
    )
    if failure == "cancelled-start":
        try:
            await asyncio.wait_for(sandbox.model_spawned.wait(), timeout=10)
        finally:
            task.cancel()
        error = asyncio.CancelledError
    elif failure == "readiness-timeout":
        error = TimeoutError
    else:
        error = ModelSidecarError
    with pytest.raises(error):
        await task
    if failure == "readiness-timeout":
        assert sandbox.ready.is_set(), "the test must withhold a real readiness announcement"
    assert sandbox.launch.returncode is not None, sandbox.results
    assert sandbox.child is not None and not sandbox.child.is_running()
    assert not list((tmp_path / "runtime").glob("*/config.json"))
    # The caller held the sidecar through the failed start and saw its process exit.
    (sidecar,) = held
    assert sidecar.stopped
    if failure == "readiness-timeout":
        # Its shutdown reports the stop the failed start sent, which reached the server: it exited cleanly.
        await sidecar.shutdown()


@pytest.mark.asyncio
async def test_a_route_the_task_container_cannot_reach_fails_the_start_and_names_it(tmp_path, unused_tcp_port_factory):
    config = _local_config(tmp_path, unused_tcp_port_factory)
    # The provider names an address where the task container finds no listener: the server serves IPv4 only.
    sandbox = LocalSidecarSandbox(config=config, route_host="[::1]")
    model = {
        "base_url": "http://127.0.0.1:1/v1",
        "model": "fake",
        "api_key": "fake-test-secret",
        "return_token_id_information": False,
        "uses_reasoning_parser": False,
    }
    held = []

    blocked = rf"cannot reach the model sidecar at http://\[::1\]:{config.port} \("
    try:
        with pytest.raises(ModelSidecarError, match=blocked) as failure:
            await start_model_sidecar(
                sandbox,
                {"policy_model": {"responses_api_models": {"vllm_model": model}}},
                config,
                rollout_id="ep",
                on_launch=held.append,
            )
    finally:
        # Its shutdown reports the stop the failed start sent, and stops a server whose start wrongly succeeded.
        for sidecar in held:
            await sidecar.shutdown()

    # The server itself was ready, so the failure is the route, reported once at start rather than at every call.
    assert sandbox.ready.is_set()
    assert not isinstance(failure.value, ModelSidecarStartTimeout)
    # The failed start stopped the server it had started, and the caller holding the sidecar saw it exit cleanly.
    (sidecar,) = held
    assert sidecar.stopped and sandbox.launch.returncode == 0
    assert not sandbox.child.is_running()


@pytest.mark.parametrize("force_shutdown", [False, True], ids=["graceful", "forced"])
def test_stop_during_model_spawn_reaps_child_and_preserves_shutdown_result(
    tmp_path, unused_tcp_port_factory, monkeypatch, force_shutdown
):
    config = _local_config(tmp_path, unused_tcp_port_factory)
    model = {"model": "fake", "base_url": "http://127.0.0.1:1/v1", "api_key": "gym"}
    staged = model_only_config({"policy_model": {"responses_api_models": {"vllm_model": model}}}, config)
    (tmp_path / "config.json").write_text(json.dumps(staged))
    child = None

    def spawn(*args, **kwargs):
        nonlocal child
        child = subprocess.Popen(["sleep", "60"], stderr=kwargs["stderr_target"], start_new_session=True)
        if force_shutdown:
            child.send_signal(signal.SIGSTOP)
            os.waitid(os.P_PID, child.pid, os.WSTOPPED)
        # The stop arrives while the new process is still unregistered.
        (tmp_path / "stop").touch()
        return child

    monkeypatch.setattr(server_supervisor, "run_command", spawn)
    monkeypatch.setenv("NEMO_GYM_OTEL_ENABLED", "0")
    try:
        # The forced case must outlast the grace period, so it keeps it short. The graceful case ends on the
        # interrupt, so a long grace costs no time and a loaded machine cannot turn it into a kill.
        grace_s = 0.5 if force_shutdown else 30
        code = _serve(tmp_path, "test", start_timeout_s=5, grace_s=grace_s, max_lifetime_s=5)
        assert child is not None and child.poll() == (-signal.SIGKILL if force_shutdown else -signal.SIGINT)
        assert code == int(force_shutdown)
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.asyncio
async def test_forced_model_shutdown_is_reported(tmp_path, unused_tcp_port_factory):
    config = _local_config(tmp_path, unused_tcp_port_factory)
    sandbox = LocalSidecarSandbox(config=config)
    model = {
        "base_url": "http://127.0.0.1:1/v1",
        "model": "fake",
        "api_key": "fake-test-secret",
        "return_token_id_information": False,
        "uses_reasoning_parser": False,
    }
    runtime = await start_model_sidecar(
        sandbox,
        {"policy_model": {"responses_api_models": {"vllm_model": model}}},
        config,
        rollout_id="ep",
    )
    sandbox.child.send_signal(signal.SIGSTOP)
    with pytest.raises(ModelSidecarError, match="shutdown failed"):
        await runtime.shutdown()
    assert not sandbox.child.is_running()
    assert sandbox.launch.returncode == 1
    # The exit was seen, so a session counts the sidecar as stopped and keeps the status as a diagnosis.
    assert runtime.stopped


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_stream", [False, True], ids=["intact-stream", "lost-stream"])
async def test_expired_lifetime_is_reported_at_shutdown_not_as_a_clean_stop(
    tmp_path, unused_tcp_port_factory, drop_stream
):
    config = _local_config(tmp_path, unused_tcp_port_factory, max_lifetime_s=1)
    sandbox = LocalSidecarSandbox(config=config, lose_observation=drop_stream)
    model = {
        "base_url": "http://127.0.0.1:1/v1",
        "model": "fake",
        "api_key": "fake-test-secret",
        "return_token_id_information": False,
        "uses_reasoning_parser": False,
    }
    runtime = await start_model_sidecar(
        sandbox, {"policy_model": {"responses_api_models": {"vllm_model": model}}}, config, rollout_id="ep"
    )
    if drop_stream:
        sandbox.drop_stream.set()
        await asyncio.wait_for(sandbox.observation_lost.wait(), 5)
    # The model server leaves at its lifetime, while an agent may still call it.
    await asyncio.wait_for(sandbox.launch.wait(), timeout=15)
    if sandbox.process_waiter is not None:
        await asyncio.wait_for(asyncio.shield(sandbox.process_waiter), 5)
    # The exec waiter must have received the terminal process status before the next activation.
    async with asyncio.timeout(2):
        while not runtime._run.done():
            await asyncio.sleep(0)
    with pytest.raises(NgFailureEvent) as failure:
        runtime.check_running()
    assert failure.value.failure_kind == MODEL_TRANSPORT_ERROR
    with pytest.raises(ModelSidecarError, match="shutdown failed"):
        await runtime.shutdown()
    assert runtime.stopped


def test_local_url_keeps_every_segment_the_activation_carries():
    sampling = encode_model_sampling(ModelCallSampling(temperature=0.3, top_p=0.9))
    trace = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    # The framework's own builder, for a training-token activation behind a pod proxy, with sampling and trace context.
    host = apply_rollout_prefix(
        "http://pod-proxy.invalid/v0/pods/p1", "ep.2", token_capture=True, trace_context=False, model_sampling=sampling
    )
    sidecar = ModelSidecar("http://gym-model:19001", 19000, "ep.2", AsyncMock())

    local = urlsplit(sidecar.local_url(f"{host}/ng-trace/{trace}/v1"))

    assert (local.scheme, local.netloc) == ("http", "gym-model:19001")
    context, rest = parse_path(local.path)
    assert (context.capture_key, context.token_capture, context.model_sampling) == ("ep.2", True, sampling)
    assert (context.trace_parent, rest) == (trace, "/v1")
    with pytest.raises(ModelSidecarError, match="no rollout segment"):
        sidecar.local_url("http://host.invalid:8000/v1")


@pytest.mark.parametrize(
    "servers, records", [(None, True), (["judge_model", "policy_model"], True), (["judge_model"], False)]
)
def test_the_sidecar_records_policy_calls_only_as_the_host_would(tmp_path, servers, records):
    resolved = OmegaConf.create(
        {
            "policy_model": {"responses_api_models": {"vllm_model": {"model": "fake"}}},
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
            "model_call_capture_servers": servers,
            "model_call_capture_sample_every": 4,
            "model_call_capture_min_free_gib": 50,
        }
    )
    config = ModelSidecarConfig(image="local-only", upstream_base_url="https://inference.invalid/v1")
    staged = model_only_config(resolved, config)
    # The host's server selection and rollout sampling apply in the sidecar.
    assert staged.get("observability_enabled", False) is records
    assert staged.get("model_call_capture_sample_every") == (4 if records else None)
    # The floor guards the host's disk, which the export checks, not the sidecar's own.
    assert "model_call_capture_min_free_gib" not in staged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shutdown",
    [
        "clean",
        "forced",
        "slow-disk",
        "cancel-export",
        "failed-fsync",
        "marker-failure",
        "lost-observation",
        "host-disk-full",
        "late-observation",
    ],
)
async def test_framework_sampling_and_model_call_capture_survive_the_sidecar(
    tmp_path, unused_tcp_port_factory, monkeypatch, shutdown
):
    sent = []

    async def complete(request):
        sent.append(await request.json())
        return web.json_response(COMPLETION)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    config = _local_config(tmp_path, unused_tcp_port_factory).model_copy(
        update={"upstream_base_url": f"http://127.0.0.1:{runner.addresses[0][1]}/v1"}
    )
    capture_dir = tmp_path / "host-capture"
    # A run with a training framework's sampling and model-call capture: neither may stop at the sandbox boundary.
    resolved = {
        "policy_model": {
            "responses_api_models": {
                "vllm_model": {
                    "model": "actual-model",
                    "base_url": "http://127.0.0.1:1/v1",
                    "api_key": "unused",
                    "uses_reasoning_parser": False,
                    "return_token_id_information": False,
                    "max_num_tries": 1,
                }
            }
        },
        "model_call_sampling": {"required_model_servers": ["policy_model", "judge_model"]},
        "observability_enabled": True,
        "model_call_capture_dir": str(capture_dir),
        "model_call_capture_servers": ["policy_model", "judge_model"],
        "model_call_capture_min_free_gib": 0.001,
    }
    lost = shutdown == "lost-observation"
    late = shutdown == "late-observation"
    if late:
        config = config.model_copy(update={"shutdown_timeout_s": 3})
    sandbox = LocalSidecarSandbox(config=config, lose_observation=lost, late_observation_s=4 if late else 0)
    runtime = None
    try:
        runtime = await start_model_sidecar(sandbox, resolved, config, rollout_id="ep.2")
        sampling = encode_model_sampling(ModelCallSampling(temperature=0.3, top_p=0.9))
        host_url = apply_rollout_prefix(
            "http://host.invalid:8000", "ep.2", trace_context=False, model_sampling=sampling
        )
        body = {"model": "caller-model", "input": "hello", "temperature": 0.11, "top_p": 0.12}
        activations = 2 if shutdown == "clean" else 1
        async with aiohttp.ClientSession() as client:
            for activation in range(activations):
                if activation:
                    # Idle time exceeds either call's deadline; the session lease still keeps the model alive.
                    await asyncio.sleep(1.1)
                async with asyncio.timeout(1):
                    async with client.post(f"{runtime.local_url(host_url + '/v1')}/responses", json=body) as response:
                        assert response.status == 200, await response.text()
            # The host's server refuses a call without the framework's values; so must the sidecar's.
            async with client.post(f"{runtime.local_url(HOST_URL)}/responses", json=body) as response:
                assert response.status >= 400
        assert [(call["temperature"], call["top_p"]) for call in sent] == [(0.3, 0.9)] * activations
        # The records are still in the sidecar; the run's capture directory gets them at shutdown.
        assert not list(capture_dir.glob("*"))
        if lost:
            sandbox.drop_stream.set()
            await asyncio.wait_for(sandbox.observation_lost.wait(), 5)
            runtime.check_running()

            async def harness():
                await asyncio.sleep(0.01)
                return SandboxExecResult("settled answer", "", 0)

            activation = asyncio.create_task(harness())
            await runtime.wait_for_activation(activation)
            assert (await activation).stdout == "settled answer"
    finally:
        try:
            if runtime is not None:
                if shutdown in {"forced", "marker-failure"}:
                    # Freeze a completed write, rather than racing the model's capture finalizer.
                    remote_store = CaptureStore(sandbox.capture_dir, create=False)
                    async with asyncio.timeout(5):
                        while not remote_store.read("ep.2") or remote_store.has_pending("ep.2"):
                            await asyncio.sleep(0.01)
                    if shutdown == "marker-failure":

                        def fail_marker(*args):
                            raise OSError("synthetic capture marker failure")

                        monkeypatch.setattr(CaptureStore, "mark_incomplete", fail_marker)
                    sandbox.child.send_signal(signal.SIGSTOP)
                    with pytest.raises(ModelSidecarError, match="shutdown failed"):
                        await runtime.shutdown()
                elif shutdown in {"slow-disk", "cancel-export"}:
                    started, released = Event(), Event()
                    fsync = os.fsync

                    def slow_fsync(fd):
                        started.set()
                        assert released.wait(3), "capture IO blocked the agent event loop"
                        fsync(fd)

                    monkeypatch.setattr(model_sidecar.os, "fsync", slow_fsync)
                    close = asyncio.create_task(runtime.shutdown())
                    try:
                        assert await asyncio.to_thread(started.wait, 10)
                        # This session can run while the capture writer is waiting on disk.
                        if shutdown == "cancel-export":
                            runtime._shutdown_task.cancel()
                            await asyncio.sleep(0)
                            assert not close.done(), "the downloaded file must outlive its capture writer"
                            released.set()
                            with pytest.raises(asyncio.CancelledError):
                                await close
                        else:
                            released.set()
                            await close
                    finally:
                        released.set()
                        await asyncio.gather(close, return_exceptions=True)
                elif late:
                    # The supervisor exits in time, but its exec's end is seen after the shutdown budget. Its records
                    # are whole once it has exited, so they still reach the run, marked incomplete.
                    with pytest.raises(TimeoutError):
                        await runtime.shutdown()
                elif shutdown == "failed-fsync":

                    def failed_fsync(fd):
                        raise OSError("synthetic fsync failure")

                    monkeypatch.setattr(model_sidecar.os, "fsync", failed_fsync)
                    # The stop runs once, so a second close cannot import the same calls again.
                    for _ in range(2):
                        with pytest.raises(OSError, match="synthetic fsync failure"):
                            await runtime.shutdown()
                else:
                    if shutdown == "host-disk-full":
                        # The run's capture filesystem is below the floor when the sidecar's records arrive.
                        monkeypatch.setattr(
                            model_sidecar.os, "statvfs", lambda path: SimpleNamespace(f_bavail=0, f_frsize=4096)
                        )
                    await runtime.shutdown()
                    if sandbox.process_waiter is not None:
                        await asyncio.wait_for(asyncio.shield(sandbox.process_waiter), 5)
        finally:
            await runner.cleanup()

    store = CaptureStore(capture_dir, create=False)
    assert len(store.read("ep.2")) == (0 if shutdown == "host-disk-full" else activations)
    incomplete = {"forced", "cancel-export", "failed-fsync", "host-disk-full", "late-observation"}
    assert store.is_incomplete("ep.2") == (shutdown in incomplete)
    assert sandbox.launch.returncode == int(shutdown in {"forced", "marker-failure"}), sandbox.results


HOST_URL = "http://host.invalid:8000/ng-rollout/ep.2/v1"
COMPLETION = {
    "id": "fake-completion",
    "object": "chat.completion",
    "created": 1,
    "model": "actual-model",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
}


@pytest.mark.asyncio
async def test_unavailable_exec_status_is_not_reported_as_process_exit():
    async def unavailable():
        return SandboxExecResult(None, "synthetic status observation failure", -1, error_type="sandbox")

    run = asyncio.create_task(unavailable())
    await run
    runtime = ModelSidecar("http://127.0.0.1:19001", 19000, "ep", AsyncMock(), _run=run)
    with pytest.raises(NgFailureEvent, match="Model sidecar status unavailable") as failure:
        runtime.check_running()
    assert failure.value.failure_kind == MODEL_TRANSPORT_ERROR


class ScriptedSidecarSandbox:
    """A sandbox that loses the stream observing the supervisor and answers each status waiter as scripted."""

    def __init__(self, waiters=(), *, announce=True):
        self.waiters = list(waiters)
        self.announce = announce
        self.waiter_calls = 0
        self.token = None
        self.stopped = asyncio.Event()

    def sidecar(self, name):
        return SimpleNamespace(url=self.url, upload=self.upload, exec=self.sidecar_exec)

    def url(self, port):
        return f"http://127.0.0.1:{port}"

    async def upload(self, local, remote):
        pass

    async def exec(self, command, *, cwd, timeout_s):
        # The task container reaches the model server.
        return SandboxExecResult("200\n", "", 0)

    async def sidecar_exec(self, *argv, timeout_s, on_stdout=None):
        if argv[1] == "-u":
            self.token = argv[5]
            if self.announce == "lost":
                return SandboxExecResult(None, "stream reset", 125, error_type="sandbox")
            if self.announce == "exit":
                return SandboxExecResult(None, None, 0)
            if self.announce:
                on_stdout(f"{model_sidecar._READY} {argv[5]} 19000 19001\n")
                return SandboxExecResult(None, "stream reset", 125, error_type="sandbox")
            await self.stopped.wait()
            return SandboxExecResult(None, None, 0)
        if argv[2] == model_sidecar._WAIT_FOR_EXIT:
            self.waiter_calls += 1
            script = self.waiters.pop(0)
            if script == "refuse":
                return SandboxExecResult(None, "connection refused by the sandbox service", 125, error_type="sandbox")
            on_stdout("waiting\n")
            if script == "silent":
                await self.stopped.wait()
            elif self.announce == "lost":
                on_stdout(f"{model_sidecar._READY} {self.token} 19000 19001\n")
                await self.stopped.wait()
            return SandboxExecResult(None, None, 0)
        if argv[2] == model_sidecar._STOP:
            self.stopped.set()
        return SandboxExecResult(None, None, 0)


_SCRIPTED_MODEL = {"policy_model": {"responses_api_models": {"vllm_model": {"base_url": "http://127.0.0.1:1/v1"}}}}


def _scripted_config(**overrides):
    return ModelSidecarConfig(image="x", upstream_base_url="http://127.0.0.1:1/v1", **overrides)


@pytest.mark.asyncio
async def test_a_rollout_id_that_is_not_a_correlation_key_is_refused_before_anything_runs():
    sandbox = ScriptedSidecarSandbox()
    with pytest.raises(ValueError, match="rollout_id must be a valid Gym correlation key"):
        await start_model_sidecar(sandbox, _SCRIPTED_MODEL, _scripted_config(), rollout_id="ep/../other")
    assert sandbox.token is None


@pytest.mark.asyncio
async def test_a_status_waiter_refused_at_first_is_tried_again(monkeypatch):
    monkeypatch.setattr(model_sidecar, "_WAITER_START_DELAY_S", 0)
    sandbox = ScriptedSidecarSandbox(["refuse", "refuse", "wait"])
    runtime = await start_model_sidecar(sandbox, _SCRIPTED_MODEL, _scripted_config(), rollout_id="ep")
    result = await runtime._run
    assert sandbox.waiter_calls == 3
    assert (result.error_type, result.return_code) == (None, 0)


@pytest.mark.asyncio
async def test_status_unavailable_names_the_providers_error(monkeypatch):
    monkeypatch.setattr(model_sidecar, "_WAITER_START_DELAY_S", 0)
    sandbox = ScriptedSidecarSandbox(["refuse"] * model_sidecar._WAITER_START_ATTEMPTS)
    runtime = await start_model_sidecar(sandbox, _SCRIPTED_MODEL, _scripted_config(), rollout_id="ep")
    await runtime._run
    assert sandbox.waiter_calls == model_sidecar._WAITER_START_ATTEMPTS
    with pytest.raises(NgFailureEvent, match=r"status unavailable \(sandbox: connection refused by the sandbox"):
        runtime.check_running()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("announce", "waiters", "step"), [(False, [], "server start"), ("lost", ["silent"], "status wait")]
)
async def test_start_timeout_names_the_limit_and_the_step_it_ran_out_in(announce, waiters, step):
    sandbox = ScriptedSidecarSandbox(waiters, announce=announce)
    config = _scripted_config(start_timeout_s=0.2, shutdown_timeout_s=0.2)
    expected = rf"was not ready within 0\.2s, timed out in {step} at 0\.\ds, after prepare 0\.\ds, upload 0\.\ds"
    with pytest.raises(ModelSidecarStartTimeout, match=expected) as failure:
        await start_model_sidecar(sandbox, _SCRIPTED_MODEL, config, rollout_id="ep")
    assert isinstance(failure.value, TimeoutError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("announce", "waiters", "steps"),
    [
        (True, ["silent"], r"server start 0\.\ds, route check of http://127\.0\.0\.1:19001 0\.\ds"),
        (
            "lost",
            ["wait"],
            r"server start 0\.\ds, status wait 0\.\ds, route check of http://127\.0\.0\.1:19001 0\.\ds",
        ),
    ],
    ids=["intact-stream", "lost-stream"],
)
async def test_a_ready_start_reports_its_time_and_the_time_of_each_step(announce, waiters, steps, capsys):
    sandbox = ScriptedSidecarSandbox(waiters, announce=announce)
    runtime = await start_model_sidecar(sandbox, _SCRIPTED_MODEL, _scripted_config(), rollout_id="ep")
    await runtime.shutdown()
    expected = rf"Model sidecar for rollout ep was ready in 0\.\ds of 45s: prepare 0\.\ds, upload 0\.\ds, {steps}\n"
    assert re.fullmatch(expected, capsys.readouterr().err)


@pytest.mark.asyncio
async def test_readiness_announced_after_the_start_stream_was_lost_is_not_missed(monkeypatch):
    monkeypatch.setattr(model_sidecar, "_WAITER_START_DELAY_S", 0)
    sandbox = ScriptedSidecarSandbox(["wait"], announce="lost")
    runtime = await start_model_sidecar(sandbox, _SCRIPTED_MODEL, _scripted_config(), rollout_id="ep")
    await runtime.shutdown()


def test_the_status_waiter_repeats_the_readiness_announcement(tmp_path):
    (tmp_path / "ready").write_text(f"{model_sidecar._READY} tok\n")
    waiter = subprocess.Popen(
        [sys.executable, "-c", model_sidecar._WAIT_FOR_EXIT, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert waiter.stdout.readline() == "waiting\n"
        assert waiter.stdout.readline() == f"{model_sidecar._READY} tok\n"
        (tmp_path / "exit").write_text("0")
        assert waiter.wait(10) == 0
    finally:
        waiter.kill()
        waiter.stdout.close()


@pytest.mark.asyncio
async def test_a_sidecar_that_exits_before_announcing_readiness_fails_the_start_and_is_stopped():
    sandbox = ScriptedSidecarSandbox(announce="exit")
    with pytest.raises(ModelSidecarError, match="Model sidecar exited before readiness"):
        await start_model_sidecar(sandbox, _SCRIPTED_MODEL, _scripted_config(), rollout_id="ep")
    assert sandbox.stopped.is_set()


@pytest.mark.asyncio
async def test_a_restored_sidecar_without_a_live_process_leaves_the_activation_running():
    release = asyncio.Event()

    async def harness():
        await release.wait()
        return SandboxExecResult("done", "", 0)

    activation = asyncio.create_task(harness())
    runtime = ModelSidecar("http://127.0.0.1:19001", 19000, "ep", AsyncMock())
    await asyncio.wait_for(runtime.wait_for_activation(activation), 1)
    # Nothing could be observed, so the harness keeps its own wait and is neither settled nor cancelled here.
    assert not activation.done()
    release.set()
    assert (await activation).stdout == "done"


class _ReadyzServer:
    """A listener that answers /readyz with a fixed status and runs a hook on each request."""

    def __init__(self, status, on_request=None):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.paths.append(self.path)
                if on_request is not None:
                    on_request()
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.paths = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class _FakeSupervisor:
    """Stands in for the in-sandbox ServerSupervisor; `stop_after_polls` touches the stop file after that many polls."""

    instances = []

    def __init__(self, *, use_current_environment, stop_requested, root, stop_after_polls, clean):
        self.stop_requested = stop_requested
        self.root = root
        self.stop_after_polls = stop_after_polls
        self.clean = clean
        self.started = None
        self.polls = 0
        self.shutdowns = 0
        _FakeSupervisor.instances.append(self)

    def start(self, parser_config):
        self.started = OmegaConf.to_container(parser_config.initial_global_config_dict)

    def poll(self):
        self.polls += 1
        if self.stop_after_polls is not None and self.polls >= self.stop_after_polls:
            (self.root / "stop").touch()

    def shutdown(self):
        self.shutdowns += 1
        return self.clean


@pytest.fixture
def serve_in_process(tmp_path, monkeypatch):
    """Run `_serve` in this process against fake supervision and real /readyz listeners, so its own branches run."""
    from nemo_gym.config import global_config

    servers = []

    def run(
        *,
        statuses=(200, 200),
        on_request=None,
        registry_port_in_config=0,
        stop_after_polls=1,
        clean=True,
        max_lifetime_s=5,
    ):
        registry, model = (_ReadyzServer(status, on_request) for status in statuses)
        servers.extend([registry, model])
        port = registry.port if registry_port_in_config == 0 else registry_port_in_config
        (tmp_path / "config.json").write_text(json.dumps({"head_server": {"host": "127.0.0.1", "port": port}}))
        _FakeSupervisor.instances = []
        monkeypatch.setattr(
            server_supervisor,
            "ServerSupervisor",
            lambda **kwargs: _FakeSupervisor(**kwargs, root=tmp_path, stop_after_polls=stop_after_polls, clean=clean),
        )
        resolved = OmegaConf.create(
            {
                "head_server": {"port": registry.port},
                "policy_model": {"responses_api_models": {"vllm_model": {"port": model.port}}},
            }
        )
        monkeypatch.setattr(global_config, "get_global_config_dict", lambda *args, **kwargs: resolved)
        monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "{}")
        code = _serve(tmp_path, "tok", start_timeout_s=5, grace_s=3, max_lifetime_s=max_lifetime_s)
        (supervisor,) = _FakeSupervisor.instances
        return code, supervisor, registry, model

    yield run
    for server in servers:
        server.close()


def test_serve_announces_readiness_after_both_listeners_answer_and_stops_cleanly(tmp_path, serve_in_process, capsys):
    code, supervisor, registry, model = serve_in_process()
    announcement = f"{model_sidecar._READY} tok {registry.port} {model.port}\n"
    assert code == 0
    assert (registry.paths, model.paths) == (["/readyz"], ["/readyz"])
    assert (tmp_path / "ready").read_text() == announcement
    assert capsys.readouterr().out == announcement
    # The staged config is consumed, the inherited worker config is dropped, and the limits come from the sidecar.
    assert not (tmp_path / "config.json").exists()
    assert NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME not in os.environ
    assert supervisor.started["head_server_spinup_timeout_seconds"] == 5
    assert supervisor.started["server_shutdown_timeout_seconds"] == 3
    assert supervisor.started["model_endpoint_readiness_timeout_seconds"] == 0
    assert supervisor.shutdowns == 1


def test_serve_reports_an_unclean_supervisor_shutdown(serve_in_process):
    code, supervisor, _, _ = serve_in_process(clean=False)
    assert code == 1
    assert supervisor.shutdowns == 1


def test_serve_picks_a_free_registry_port_when_the_config_leaves_it_open(serve_in_process):
    _, supervisor, _, _ = serve_in_process(registry_port_in_config=None)
    port = supervisor.started["head_server"]["port"]
    assert isinstance(port, int) and 0 < port <= 65535


def test_serve_refuses_a_listener_that_is_not_ready_and_still_shuts_down(tmp_path, serve_in_process):
    with pytest.raises(ModelSidecarError, match=r"listener on port \d+ is not ready"):
        serve_in_process(statuses=(200, 503))
    (supervisor,) = _FakeSupervisor.instances
    assert supervisor.shutdowns == 1
    assert not (tmp_path / "ready").exists()


def test_serve_does_not_announce_when_the_stop_arrives_during_the_readiness_check(tmp_path, serve_in_process, capsys):
    code, supervisor, _, _ = serve_in_process(on_request=lambda: (tmp_path / "stop").touch(), stop_after_polls=None)
    assert code == 0
    assert not (tmp_path / "ready").exists()
    assert capsys.readouterr().out == ""
    assert (supervisor.polls, supervisor.shutdowns) == (0, 1)


def test_serve_reports_a_reached_lifetime_as_an_unclean_exit(tmp_path, serve_in_process, capsys):
    code, supervisor, _, _ = serve_in_process(stop_after_polls=None, max_lifetime_s=0.3)
    assert code == 1
    assert (tmp_path / "ready").exists()
    assert "Model sidecar reached max_lifetime_s" in capsys.readouterr().err
    assert supervisor.polls >= 2 and supervisor.shutdowns == 1


def test_serve_exits_without_starting_when_the_stop_came_first(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "stop").touch()
    started = []
    monkeypatch.setattr(server_supervisor, "ServerSupervisor", lambda **kwargs: started.append(kwargs))
    assert _serve(tmp_path, "tok", start_timeout_s=5, grace_s=3, max_lifetime_s=5) == 0
    assert started == []
    assert not (tmp_path / "config.json").exists()


class CaptureScriptedSandbox(ScriptedSidecarSandbox):
    """A scripted sidecar that records policy calls: its capture probe and its stop answer as scripted."""

    def __init__(self, *, sidecar_incomplete=False, stop_fails=False):
        super().__init__(["silent"])
        self.sidecar_incomplete = sidecar_incomplete
        self.stop_fails = stop_fails
        self.stop_sent = False
        self.probes = 0

    async def sidecar_exec(self, *argv, timeout_s, on_stdout=None):
        if argv[2] == model_sidecar._CAPTURE_PROBE:
            self.probes += 1
            return SandboxExecResult(
                json.dumps({"path": "/unused", "records": False, "incomplete": self.sidecar_incomplete}), "", 0
            )
        if argv[2] == model_sidecar._STOP:
            self.stop_sent = True
            if self.stop_fails:
                return SandboxExecResult(None, "stop exec lost", 125, error_type="sandbox")
        if argv[2] == model_sidecar._WAIT_FOR_EXIT and self.stop_sent:
            # The status check after a failed stop cannot reach the supervisor either.
            return SandboxExecResult(None, "status unavailable", 125, error_type="sandbox")
        return await super().sidecar_exec(*argv, timeout_s=timeout_s, on_stdout=on_stdout)


def _capturing_model(capture_dir):
    model = {"policy_model": {"responses_api_models": {"vllm_model": {"base_url": "http://127.0.0.1:1/v1"}}}}
    return {**model, "observability_enabled": True, "model_call_capture_dir": str(capture_dir)}


@pytest.mark.asyncio
@pytest.mark.parametrize("sidecar_incomplete", [True, False], ids=["sidecar-incomplete", "sidecar-whole"])
async def test_a_sidecar_without_records_passes_its_incomplete_mark_to_the_run(tmp_path, sidecar_incomplete):
    sandbox = CaptureScriptedSandbox(sidecar_incomplete=sidecar_incomplete)
    runtime = await start_model_sidecar(sandbox, _capturing_model(tmp_path), _scripted_config(), rollout_id="ep")
    await runtime.shutdown()
    store = CaptureStore(tmp_path)
    assert sandbox.probes == 1
    # No records to copy, so the run's capture holds only what the sidecar knew: incomplete or nothing at all.
    assert not store.path_for("ep").exists()
    assert store.is_incomplete("ep") is sidecar_incomplete


@pytest.mark.asyncio
async def test_a_stop_that_cannot_confirm_the_exit_marks_the_capture_incomplete_without_exporting(tmp_path):
    sandbox = CaptureScriptedSandbox(stop_fails=True)
    runtime = await start_model_sidecar(sandbox, _capturing_model(tmp_path), _scripted_config(), rollout_id="ep")
    with pytest.raises(ModelSidecarError, match="stop request failed"):
        await runtime.shutdown()
    # The supervisor may still be writing, so nothing is copied and the rollout's capture is marked incomplete.
    assert sandbox.probes == 0
    assert CaptureStore(tmp_path).is_incomplete("ep")


@pytest.fixture
def clean_telemetry_env(monkeypatch):
    for name in telemetry_setup._FORWARDED_TELEMETRY_ENV:
        monkeypatch.delenv(name, raising=False)


def test_the_sidecar_gets_the_telemetry_settings_when_telemetry_is_on(monkeypatch, clean_telemetry_env):
    monkeypatch.setenv("NEMO_GYM_OTEL_ENABLED", "1")
    monkeypatch.setenv("NEMO_GYM_OTEL_RUN_ID", "run-1")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "policy_model")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector:4317")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    for credential in (
        "OTEL_TOKEN",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_EXPORTER_OTLP_CLIENT_KEY",
        "OTEL_EXPORTER_OTLP_CERTIFICATE",
        "NEMO_GYM_OTEL_API_KEY",
        "NEMO_LENS_TOKEN",
        "UNRELATED_SECRET",
    ):
        monkeypatch.setenv(credential, "secret")

    (spec,) = ModelSidecarConfig(image="gym-model:1", upstream_base_url="https://inference.example/v1").sidecars()

    assert spec.env == {
        "NEMO_GYM_OTEL_ENABLED": "1",
        "NEMO_GYM_OTEL_RUN_ID": "run-1",
        "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://collector:4317",
        "OTEL_SERVICE_NAME": "policy_model",
    }


def test_the_sidecar_gets_the_nemo_lens_fallback_settings(monkeypatch, clean_telemetry_env):
    monkeypatch.setenv("NEMO_LENS_ENABLED", "1")
    monkeypatch.setenv("NEMO_LENS_SPAN_GROUPS", "all")

    (spec,) = ModelSidecarConfig(image="gym-model:1", upstream_base_url="https://inference.example/v1").sidecars()

    assert spec.env == {"NEMO_LENS_ENABLED": "1", "NEMO_LENS_SPAN_GROUPS": "all"}


def test_the_sidecar_gets_no_telemetry_settings_when_telemetry_is_off(monkeypatch):
    monkeypatch.delenv("NEMO_GYM_OTEL_ENABLED", raising=False)
    monkeypatch.delenv("NEMO_LENS_ENABLED", raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector:4317")

    (spec,) = ModelSidecarConfig(image="gym-model:1", upstream_base_url="https://inference.example/v1").sidecars()

    assert spec.env == {}
