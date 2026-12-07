# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""sandbox/worker.py with NOOA_OSB_SOCKET: self.shell goes to the broker, a cancelled command is
killed there. The broker is a fake that runs each script with local bash.

Opt-in like test_sandbox_worker_integration.py: NOOA_TEST_WORKER_PYTHON is an interpreter with
nooa, nooa_bench (mlebench_adapter), nooa_cli and httpx.
"""

import asyncio
import json
import os
import signal
from pathlib import Path

import pytest
from aiohttp import web

from responses_api_agents.nooa_agent.local_sandbox_runner import SANDBOX_DIR


WORKER_PYTHON = os.environ.get("NOOA_TEST_WORKER_PYTHON")
pytestmark = pytest.mark.skipif(not WORKER_PYTHON, reason="set NOOA_TEST_WORKER_PYTHON")

CLIENT = """
import asyncio, importlib.util, json, sys
spec = importlib.util.spec_from_file_location("worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
from osb_client import BrokerSandbox

async def main():
    worker.OSB_BOX = BrokerSandbox(worker.OSB_SOCKET, str(worker.working_dir), str(worker.data_dir))
    await worker.OSB_BOX.ensure()
    shell = worker.make_osb_shell(str(worker.working_dir), None)
    first = await shell.run("echo routed; pwd")
    slow = asyncio.create_task(shell.run("sleep 30", timeout=60))
    await asyncio.sleep(1.5)
    slow.cancel()
    await asyncio.gather(slow, return_exceptions=True)
    compute = worker.detect_sandbox_compute()
    print(json.dumps({"stdout": first.stdout, "rc": first.returncode, "cpus": compute.cpu_count}))

asyncio.run(main())
"""


class FakeAgentBroker:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.ops: list[str] = []
        self.running: set[asyncio.subprocess.Process] = set()

    async def handle(self, request: web.Request) -> web.Response:
        op, body = request.match_info["op"], await request.json()
        self.ops.append(op)
        if op == "open":
            claim = (Path(body["task_root"]) / ".osb_claim").read_text()
            assert claim == body["claim"]
            return web.json_response({"generation": 1, "sandbox_id": "sb", "token": "t", "cpu": 4, "memory_gib": 16})
        assert body["token"] == "t"
        if op == "exec":
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                body["script"],
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            self.running.add(process)
            out, err = await process.communicate()
            self.running.discard(process)
            return web.json_response(
                {"stdout": out.decode(), "stderr": err.decode(), "exit_code": process.returncode, "timed_out": False}
            )
        if op == "kill":
            for process in self.running:
                os.killpg(process.pid, signal.SIGKILL)
        return web.json_response({})


@pytest.mark.asyncio
async def test_shell_runs_through_the_broker_and_cancel_kills_remotely(tmp_path) -> None:
    workspace = tmp_path / "runs" / "episodes" / "e1"
    for name in ("code", "submission", "logs", "data"):
        (workspace / name).mkdir(parents=True)
    fake = FakeAgentBroker(tmp_path / "agent.sock")
    app = web.Application()
    app.router.add_post("/{op}", fake.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.UnixSite(runner, str(fake.path)).start()
    env = os.environ | {
        "NOOA_OSB_SOCKET": str(fake.path),
        "DATA_DIR": str(workspace / "data"),
        "SUBMISSION_DIR": str(workspace / "submission"),
        "CODE_DIR": str(workspace / "code"),
        "LOGS_DIR": str(workspace / "logs"),
        "NOOA_WORKING_DIR": str(workspace),
        "NOOA_SHELL_INIT": "true",
    }
    env.pop("NOOA_SPLIT_QUEUE_DIR", None)
    try:
        process = await asyncio.create_subprocess_exec(
            WORKER_PYTHON,
            "-c",
            CLIENT,
            str(SANDBOX_DIR / "worker.py"),
            env=env,
            cwd=workspace,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(process.communicate(), 120)
    finally:
        await runner.cleanup()
    assert process.returncode == 0, err.decode()[-3000:]
    result = json.loads(out.decode().strip().splitlines()[-1])
    assert result["rc"] == 0 and "routed" in result["stdout"] and str(workspace) in result["stdout"]
    assert result["cpus"] == 4  # the sandbox's size, from the broker
    assert fake.ops[0] == "open" and "exec" in fake.ops
    assert "kill" in fake.ops  # the cancelled command was killed in the sandbox
    assert not fake.running
