# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the inspect environment server tests.

The tests run real Inspect workers against a real instance of the server, served over HTTP so the workers' model
requests reach its relay. The Model Server is replaced by ``RelayClient``, which forwards to a local stub endpoint
and records every call. None of these are pytest fixtures, so the test modules import them by name.
"""

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import aiohttp
import pytest
import uvicorn
from omegaconf import OmegaConf
from pydantic import ConfigDict

from environment_servers.inspect.app import InspectEnvironmentServer, InspectEnvironmentServerConfig
from environment_servers.inspect.tests.stub_model_server import StubModelServer, canned_answer
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.data.tasks.inspect import WorkerEnvError, ensure_worker_python, row_task_id, run_worker_command


TOY_TASKS = Path(__file__).parent / "fixtures" / "toy_tasks.py"
# Set to the Python of an environment that already holds inspect_ai to skip building one.
WORKER_PYTHON_ENV = "NEMO_GYM_INSPECT_WORKER_PYTHON"


@cache
def worker_python() -> Path | None:
    """The Python of an Inspect worker environment, built on first use; ``None`` when it cannot be built."""
    preset = os.environ.get(WORKER_PYTHON_ENV)
    if preset:
        return Path(preset)
    try:
        return ensure_worker_python([])
    except (WorkerEnvError, OSError):
        return None


def requires_worker(test: Any) -> Any:
    """Skip a test that runs Inspect when no worker environment with ``inspect_ai`` is available."""
    return pytest.mark.skipif(worker_python() is None, reason="no Inspect worker environment (inspect_ai)")(test)


# The task files tests prepared, as the run config of ``gym eval run`` lists them for the server.
TASK_FILES: list[str] = []


def toy_ref(name: str) -> str:
    return f"inspect:{TOY_TASKS}@{name}"


def expected_reward(sample_input: str, salt: str = "") -> float:
    """What the ``includes`` scorer gives the stub's canned answer to a toy prompt."""
    return 1.0 if "output" in canned_answer(sample_input, salt) else 0.0


class _Reply:
    def __init__(self, status: int, content: bytes) -> None:
        self.status = status
        self._content = content

    async def read(self) -> bytes:
        return self._content


class RelayClient(ServerClient):
    """Stands in for Gym's Model Servers: forwards each call to the stub endpoint and records it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    upstream: str
    calls: list[dict[str, Any]]

    async def post(self, server_name: str, url_path: str, **kwargs: Any) -> _Reply:
        headers = dict(kwargs.get("headers") or {})
        self.calls.append({"server": server_name, "path": url_path, "headers": headers, "body": kwargs.get("json")})
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.upstream}{url_path}", json=kwargs.get("json"), headers=headers) as reply:
                return _Reply(reply.status, await reply.read())


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@dataclass
class Live:
    """A running server, the stub endpoint behind it, and the calls its Model Server client saw."""

    server: InspectEnvironmentServer
    stub: StubModelServer
    client: RelayClient
    url: str

    def post(self, path: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, Any]:
        request = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        # The test's own requests go straight to the server, whatever proxy the environment names.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=600) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"null")

    def run(self, row: dict[str, Any], rollout: str = "r0") -> tuple[int, Any]:
        """POST one episode to ``/run``."""
        return self.post("/run", {"episode_id": {"rollout_id": rollout, "attempt": 0}, "task": row})

    def run_all(self, rows: list[dict[str, Any]]) -> list[tuple[int, Any]]:
        """Run every row at once, each as its own episode ``r<index>``."""
        with ThreadPoolExecutor(max_workers=max(1, len(rows))) as pool:
            return list(pool.map(lambda item: self.run(item[1], f"r{item[0]}"), enumerate(rows)))

    def model_calls(self, server_name: str) -> list[dict[str, Any]]:
        return [call for call in self.client.calls if call["server"] == server_name]


@contextmanager
def live_server(
    tmp_path: Path, global_config: dict[str, Any] | None = None, **config_overrides: Any
) -> Iterator[Live]:
    """Serve an ``InspectEnvironmentServer`` over HTTP with a stub endpoint behind its Model Servers.

    ``global_config`` is the run configuration the server sees, for the Model Server blocks a test needs in it.
    """
    stub = StubModelServer().start()
    port = _free_port()
    settings: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": port,
        "entrypoint": "app.py",
        "name": "inspect_environment_server",
        "model_server": {"type": "responses_api_models", "name": "policy_model"},
        "worker_location": "host",
        "trust_unreviewed_packages": True,
        "worker_python": worker_python(),
        "artifacts_dir": tmp_path / "artifacts",
    }
    settings.update(config_overrides)
    client = RelayClient(
        head_server_config=BaseServerConfig(host="head", port=1),
        global_config_dict=OmegaConf.create(global_config or {}),
        upstream=stub.url,
        calls=[],
    )
    server = InspectEnvironmentServer(config=InspectEnvironmentServerConfig(**settings), server_client=client)
    if "source_file_path" not in config_overrides:
        # The same object ``prepare`` adds to, so a task file prepared after the server started is found too.
        server.config.__dict__["source_file_path"] = TASK_FILES
    web = uvicorn.Server(uvicorn.Config(server.setup_webserver(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=web.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not web.started and time.time() < deadline:
        time.sleep(0.05)
    try:
        yield Live(server=server, stub=stub, client=client, url=f"http://127.0.0.1:{port}")
    finally:
        web.should_exit = True
        thread.join(30)
        stub.stop()


def prepare(tmp_path: Path, task: str, *, task_args: dict[str, Any] | None = None, **settings: Any) -> dict[str, Any]:
    """Run a worker's ``prepare`` for a toy task; returns its last message plus the Gym rows under ``rows``."""
    from nemo_gym.data.tasks.inspect import parse_ref

    reference = parse_ref(task)
    if reference.kind == "file" and reference.file not in TASK_FILES:
        TASK_FILES.append(reference.file)
    rows_path = tmp_path / "prepare" / "samples.jsonl"
    worker_settings = {
        "task": reference.spec(task_args),
        "worker_location": "host",
        "trusted": True,
        "rows_path": str(rows_path),
        **settings,
    }
    messages = run_worker_command(worker_python(), "prepare", worker_settings, home=tmp_path / "prepare" / "home")
    message = dict(messages[-1])
    message["rows"] = []
    if message["type"] == "prepared":
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            sample = json.loads(line)
            message["rows"].append(
                {
                    "task_id": {"taskset": reference.taskset(task_args), "task_id": row_task_id(sample["sample_id"])},
                    "task_input": {
                        "task": reference.row_reference,
                        "task_args": task_args or {},
                        **({"load_seed": settings["load_seed"]} if "load_seed" in settings else {}),
                        **sample,
                    },
                }
            )
    return message
