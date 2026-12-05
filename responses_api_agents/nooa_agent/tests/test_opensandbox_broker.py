# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The OpenSandbox broker (sandbox/osb/broker.py) without a real sandbox: TLS, S3 preflight,
cached streamed uploads, failure -> events, agent command wrapper."""

import argparse
import importlib.util
import io
import shutil
import ssl
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from responses_api_agents.nooa_agent.local_sandbox_runner import SANDBOX_DIR


OSB = SANDBOX_DIR / "osb"
sys.path.insert(0, str(OSB))
spec = importlib.util.spec_from_file_location("osb_broker_under_test", OSB / "broker.py")
broker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(broker)
import sandbox_lifecycle  # noqa: E402  (the broker's copy, on sys.path above)


class FakeBox:
    """TaskSandbox stand-in: exec answers from ``replies`` (substring -> stdout)."""

    def __init__(self, replies: dict[str, str] | None = None) -> None:
        self.replies = replies or {}
        self.settings = sandbox_lifecycle.SandboxSettings(cpu=4, memory_gib=16)
        self.scripts: list[str] = []
        self.writes: list[tuple[str, object]] = []
        self.sandbox_id, self.fatal_error, self.generation = "sb-1", None, 1

    async def exec(self, script: str, timeout: float):
        self.scripts.append(script)
        out = "".join(stdout for key, stdout in self.replies.items() if key in script)
        if f"echo {broker.PROBE_DONE}" in script:  # a preflight probe that ran to its end
            out += f"\n{broker.PROBE_DONE}\n"
        return sandbox_lifecycle.ExecResult(out, "", 0)

    async def write_bytes(self, path: str, data) -> None:
        self.writes.append((path, data))

    async def kill(self) -> None:
        self.sandbox_id = None


def make_broker(tmp_path: Path) -> tuple[object, Path, Path]:
    runs, stage = tmp_path / "runs", tmp_path / "stage"
    root = runs / "episodes" / "e1"
    (root / "submission").mkdir(parents=True)
    (stage / "task").mkdir(parents=True)
    (stage / "task" / "train.csv").write_text("id,y\n1,0\n")
    args = argparse.Namespace(runs_root=str(runs), data_root=str(stage), torch_cache=None)
    b = broker.Broker(args)
    b.scratch = tmp_path / "scratch"
    b.tars = broker.TarCache(b.scratch / "tars")
    return b, root, stage / "task"


def test_tls_is_verified_and_pins_the_ca_file(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("NOOA_SANDBOX_CA_FILE", raising=False)
    context = sandbox_lifecycle.tls_context()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    if shutil.which("openssl") is None:
        pytest.skip("openssl not found")
    pem = tmp_path / "server.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(tmp_path / "k.pem"),
            "-out",
            str(pem),
            "-days",
            "1",
            "-subj",
            "/CN=osb-test",
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("NOOA_SANDBOX_CA_FILE", str(pem))
    pinned = sandbox_lifecycle.tls_context()
    assert pinned.verify_mode == ssl.CERT_REQUIRED and pinned.check_hostname
    assert [dict(x[0] for x in c["subject"])["commonName"] for c in pinned.get_ca_certs()] == ["osb-test"]


def test_agent_commands_drop_privileges_and_follow_the_sandbox_cpus() -> None:
    command = broker.agent("python x.py", "/stage/task", "/runs/e/e1/task/work", "/runs/e/e1", 4)
    assert "--no-new-privs" in command and "--reuid 1000" in command
    assert "OMP_NUM_THREADS=4" in command and "LOKY_MAX_CPU_COUNT=4" in command
    assert "HF_HUB_OFFLINE=1" in command and f"TORCH_HOME={broker.TORCH_HOME}" in command
    assert "none /mnt" in command and f"--ro {SANDBOX_DIR}" in command


@pytest.mark.asyncio
async def test_data_tar_is_built_once_streamed_from_a_file_and_dropped_after_the_last_user(tmp_path) -> None:
    b, root, data = make_broker(tmp_path)
    first = b.create(root, str(data))
    second_root = root.parent / "e2"
    second_root.mkdir()
    second = b.create(second_root, str(data))
    first.box, second.box = FakeBox(), FakeBox()
    await first.upload(data, "/tmp/.nooa-sync/data.tar")
    await second.upload(data, "/tmp/.nooa-sync/data.tar")
    tars = list((b.scratch / "tars").glob("*.tar"))
    assert len(tars) == 1  # G siblings share one tar
    for task in (first, second):
        ((_path, handle),) = task.box.writes
        assert isinstance(handle, io.BufferedReader)  # a file handle, not an in-memory buffer
    first.release()
    assert tars[0].exists()
    second.release()
    assert not tars[0].exists()


@pytest.mark.asyncio
async def test_preflight_refuses_a_sandbox_where_the_bucket_is_reachable(tmp_path) -> None:
    b, root, data = make_broker(tmp_path)
    task = b.create(root, str(data))
    task.box = FakeBox(
        {"stat -c %a:%u": "UNLOCKED /mnt\n", "ls -A -- /mnt/s3-data/data": "REACHABLE /mnt/s3-data/data\n"}
    )
    with pytest.raises(RuntimeError, match="S3 preflight failed"):
        await task.s3_preflight()
    (record,) = b.events[str(root)]
    assert record["event"] == "s3_preflight_failed"
    assert "/mnt" in record["evidence"] and "/mnt/s3-data/data" in record["evidence"]
    assert (root.parent / "orchestrator" / "security_events.jsonl").is_file()


@pytest.mark.asyncio
async def test_preflight_passes_when_nothing_is_reachable_and_checks_three_contexts(tmp_path) -> None:
    b, root, data = make_broker(tmp_path)
    task = b.create(root, str(data))
    task.box = FakeBox()
    await task.s3_preflight()
    assert b.events[str(root)] == []
    root_check, plain, agent = task.box.scripts
    assert "stat -c %a:%u /mnt" in root_check
    assert plain.startswith("setpriv") and "unshare" not in plain and "/mnt/.s3-gate" in plain
    assert "landlock_exec.py" in agent and "/mnt/s3-data" in agent


def claim(root: Path) -> str:
    value = "c" * 32
    (root / broker.CLAIM).write_text(value)
    return value


@pytest.mark.asyncio
async def test_create_failure_is_reported_fatal_and_recorded(tmp_path, monkeypatch) -> None:
    b, root, data = make_broker(tmp_path)

    async def fail(self):
        raise sandbox_lifecycle.SandboxFatal("sandbox create failed: boom")

    monkeypatch.setattr(sandbox_lifecycle.TaskSandbox, "ensure", fail)
    reply = await b.handle("open", {"task_root": str(root), "data_dir": str(data), "claim": claim(root)})
    assert reply["error"] == "fatal"
    events = (await b.control("events", {"task_root": str(root), "after": 0}))["events"]
    assert [e["event"] for e in events] == ["sandbox_fatal"]


@pytest.mark.asyncio
async def test_lost_sandbox_is_reported_and_recorded(tmp_path, monkeypatch) -> None:
    b, root, data = make_broker(tmp_path)

    async def ensure(self):
        return None

    monkeypatch.setattr(sandbox_lifecycle.TaskSandbox, "ensure", ensure)
    opened = await b.handle("open", {"task_root": str(root), "data_dir": str(data), "claim": claim(root)})
    task = b.tasks[str(root)]

    async def lost(script, timeout):
        raise sandbox_lifecycle.SandboxLost("gone")

    task.box = SimpleNamespace(exec=lost, generation=2, settings=task.box.settings)
    reply = await b.handle("exec", {"task_root": str(root), "token": opened["token"], "script": "ls", "timeout": 5})
    assert reply["error"] == "lost"
    assert [e["event"] for e in b.events[str(root)]] == ["sandbox_lost"]


@pytest.mark.asyncio
async def test_task_root_needs_its_claim_and_token(tmp_path) -> None:
    b, root, data = make_broker(tmp_path)
    with pytest.raises(PermissionError):
        await b.handle("open", {"task_root": str(root), "data_dir": str(data), "claim": "x" * 32})
    with pytest.raises(PermissionError):
        await b.handle("exec", {"task_root": str(root), "token": "t", "script": "ls", "timeout": 5})
    with pytest.raises(PermissionError):
        b.host_data(str(tmp_path))  # data outside the staged root


def test_dead_watcher_without_evidence_is_infrastructure_not_a_cheat(tmp_path) -> None:
    b, root, data = make_broker(tmp_path)
    task = b.create(root, str(data))
    with pytest.raises(sandbox_lifecycle.SandboxFatal):
        task.check("exec", "ls", "ok", "0 down")
    assert all(e["event"] != "s3_tripwire" for e in b.events[str(root)])
    task.box.fatal_error = None
    task.token_canary = "nooacanaryabc"
    task.check("exec", "cat x", "nooacanaryabc", "0 up")
    assert b.events[str(root)][-1]["event"] == "s3_tripwire"


@pytest.mark.asyncio
async def test_control_socket_queues_a_burst_while_the_loop_is_busy(tmp_path, monkeypatch) -> None:
    """One poll per episode every few seconds: while the broker's loop is busy (streaming a
    data tar) it cannot accept, and with aiohttp's default backlog of 128 connect() failed
    with EAGAIN. 300 connects made without yielding to the loop must all be queued."""
    import asyncio
    import socket

    runs, stage = tmp_path / "runs", tmp_path / "stage"
    runs.mkdir()
    stage.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    sockets = tmp_path / "s"
    args = argparse.Namespace(
        runs_root=str(runs),
        data_root=str(stage),
        torch_cache=None,
        socket=str(sockets / "agent.sock"),
        control_socket=str(sockets / "control.sock"),
    )
    server = asyncio.create_task(broker.serve(args))
    try:
        for _ in range(200):
            if (sockets / "control.sock").exists():
                break
            await asyncio.sleep(0.01)
        clients, failed = [], 0
        for _ in range(300):  # no await: the loop cannot accept meanwhile
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.setblocking(False)
            try:
                client.connect(str(sockets / "control.sock"))
            except BlockingIOError:
                failed += 1
            clients.append(client)
        for client in clients:
            client.close()
        assert failed == 0
    finally:
        server.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server
