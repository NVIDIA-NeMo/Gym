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

import http.client
import os
import signal
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

import nemo_gym.server_runtime.uvicorn_reuse_port as uvicorn_reuse_port
from nemo_gym import PARENT_DIR
from nemo_gym.server_runtime.uvicorn_reuse_port import reuse_port_supported, run_with_reuse_port


pytestmark = pytest.mark.skipif(not reuse_port_supported(), reason="SO_REUSEPORT load balancing is Linux-only")

PID_APP = """
import os

async def app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": str(os.getpid()).encode()})
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _get_pid(port: int) -> str:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", "/")
        return connection.getresponse().read().decode()
    finally:
        connection.close()


def _start_server(tmp_path: Path, port: int, workers: int) -> subprocess.Popen:
    (tmp_path / "pid_app.py").write_text(PID_APP)
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from nemo_gym.server_runtime.uvicorn_reuse_port import run_with_reuse_port; "
            f"run_with_reuse_port(app='pid_app:app', host='127.0.0.1', port={port}, workers={workers}, "
            "lifespan='off', log_level='warning')",
        ],
        cwd=str(PARENT_DIR),
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(PARENT_DIR)])},
        start_new_session=True,
    )


def _stop_server(server: subprocess.Popen) -> None:
    # Kill the whole session, so workers never outlive a main process that failed to stop them.
    server.terminate()
    try:
        server.wait(timeout=30)
    finally:
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _pids_answering(port: int, expected: int, timeout: float = 60) -> set[str]:
    seen: set[str] = set()
    deadline = time.monotonic() + timeout
    while len(seen) < expected and time.monotonic() < deadline:
        try:
            seen.add(_get_pid(port))
        except OSError:
            time.sleep(0.2)
    return seen


def _sockets_on_port(port: int) -> dict[int, str]:
    """Socket inode -> TCP state (0A is LISTEN) of the sockets the kernel lists for local port `port`."""
    states = {}
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        if int(fields[1].split(":")[1], 16) == port:
            states[int(fields[9])] = fields[3]
    return states


def _socket_inodes(pid: int) -> set[int]:
    inodes = set()
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith("socket:["):
            inodes.add(int(target[len("socket:[") : -1]))
    return inodes


def test_each_worker_takes_an_even_share_of_new_connections(tmp_path: Path) -> None:
    port = _free_port()
    workers = 4
    server = _start_server(tmp_path, port, workers)
    try:
        assert len(_pids_answering(port, workers)) == workers

        pids = Counter(_get_pid(port) for _ in range(400))

        assert len(pids) == workers
        assert max(pids.values()) / (400 / workers) < 1.6, pids
    finally:
        _stop_server(server)


def test_only_workers_listen_and_the_main_process_socket_takes_no_connections(tmp_path: Path) -> None:
    port = _free_port()
    workers = 3
    server = _start_server(tmp_path, port, workers)
    try:
        worker_pids = [int(pid) for pid in _pids_answering(port, workers)]
        assert len(worker_pids) == workers

        listening = {inode for inode, state in _sockets_on_port(port).items() if state == "0A"}

        assert len(listening) == workers
        assert not listening & _socket_inodes(server.pid), "the main process's socket is listening"
        # Each worker listens on a socket of its own, not on a copy of a shared one.
        for pid in worker_pids:
            assert len(listening & _socket_inodes(pid)) == 1, pid
    finally:
        _stop_server(server)


def test_a_killed_worker_is_replaced_by_one_listening_on_its_own_socket(tmp_path: Path) -> None:
    port = _free_port()
    workers = 3
    server = _start_server(tmp_path, port, workers)
    try:
        before = _pids_answering(port, workers)
        assert len(before) == workers

        killed = before.pop()
        os.kill(int(killed), signal.SIGKILL)

        # Uvicorn's main process polls every 0.5 s; the replacement binds its own socket on start-up.
        deadline = time.monotonic() + 60
        after: set[str] = set()
        while time.monotonic() < deadline and not (len(after) == workers and killed not in after):
            after = _pids_answering(port, workers, timeout=5) - {killed}

        assert killed not in after
        assert len(after) == workers, after
        assert before < after, "the surviving workers should keep serving"
        assert sorted(_sockets_on_port(port).values()).count("0A") == workers
    finally:
        _stop_server(server)


def test_a_second_server_on_a_port_in_use_exits_instead_of_sharing_it(tmp_path: Path) -> None:
    port = _free_port()
    first = _start_server(tmp_path, port, 2)
    try:
        assert len(_pids_answering(port, 2)) == 2

        second = _start_server(tmp_path, port, 2)
        try:
            assert second.wait(timeout=30) != 0
        finally:
            _stop_server(second)
        # The second server never joined the port, so every request still reaches the first server's workers.
        assert len({_get_pid(port) for _ in range(40)}) == 2
    finally:
        _stop_server(first)


def test_after_its_main_process_is_killed_a_server_keeps_its_port_from_a_restart(tmp_path: Path) -> None:
    port = _free_port()
    first = _start_server(tmp_path, port, 2)
    try:
        workers = _pids_answering(port, 2)
        assert len(workers) == 2

        # Only the main process: its workers keep serving on their own sockets.
        os.kill(first.pid, signal.SIGKILL)
        first.wait(timeout=30)

        restart = _start_server(tmp_path, port, 2)
        try:
            assert restart.wait(timeout=30) != 0
        finally:
            _stop_server(restart)
        assert {_get_pid(port) for _ in range(40)} == workers
    finally:
        try:
            os.killpg(first.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_a_second_bind_with_reuse_port_shares_the_address() -> None:
    port = _free_port()
    first = uvicorn_reuse_port._bind_reuse_port_socket(socket.AF_INET, ("127.0.0.1", port))
    second = uvicorn_reuse_port._bind_reuse_port_socket(socket.AF_INET, ("127.0.0.1", port))
    try:
        # Both can listen only with SO_REUSEPORT; SO_REUSEADDR alone lets them bind but not listen together.
        first.listen()
        second.listen()
        assert first.getsockname() == second.getsockname()
        # A process a worker execs must not keep the worker's socket in the port's group.
        assert not first.get_inheritable()
    finally:
        first.close()
        second.close()


def test_the_main_process_socket_holds_the_address_before_any_worker_listens() -> None:
    port = _free_port()
    config = uvicorn_reuse_port._ReusePortUvicornConfig(app="pid_app:app", host="127.0.0.1", port=port, workers=2)
    sock = config.bind_socket()
    try:
        # An ordinary server binds with SO_REUSEADDR, as uvicorn.run does, and must not take the port.
        with socket.socket() as ordinary:
            ordinary.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError):
                ordinary.bind(("127.0.0.1", port))
        # Neither may a second reuse-port server, which would otherwise split the connections.
        with pytest.raises(SystemExit):
            uvicorn_reuse_port._ReusePortUvicornConfig(
                app="pid_app:app", host="127.0.0.1", port=port, workers=2
            ).bind_socket()
        # The workers still join it.
        worker = uvicorn_reuse_port._bind_reuse_port_socket(socket.AF_INET, ("127.0.0.1", port))
        try:
            worker.listen()
        finally:
            worker.close()
    finally:
        sock.close()


def test_bind_socket_exits_when_a_plain_listener_holds_the_port() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        config = uvicorn_reuse_port._ReusePortUvicornConfig(
            app="pid_app:app", host="127.0.0.1", port=listener.getsockname()[1], workers=2
        )

        with pytest.raises(SystemExit) as exit_info:
            config.bind_socket()

    assert exit_info.value.code == uvicorn_reuse_port.STARTUP_FAILURE


def test_bind_socket_binds_without_listening() -> None:
    port = _free_port()
    config = uvicorn_reuse_port._ReusePortUvicornConfig(app="pid_app:app", host="127.0.0.1", port=port, workers=2)

    sock = config.bind_socket()
    try:
        assert sock.getsockname()[1] == port
        assert sock.get_inheritable()
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 0
    finally:
        sock.close()


def test_a_single_worker_server_is_refused() -> None:
    with pytest.raises(ValueError, match="multi-worker"):
        run_with_reuse_port(app="pid_app:app", host="127.0.0.1", port=_free_port(), workers=1)


def test_an_app_object_is_refused() -> None:
    with pytest.raises(ValueError, match="import string"):
        run_with_reuse_port(app=object(), host="127.0.0.1", port=_free_port(), workers=4)


def test_non_linux_hosts_are_refused_before_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uvicorn_reuse_port.sys, "platform", "darwin")
    assert not reuse_port_supported()

    def bind(*args: object) -> None:
        pytest.fail("bound a socket before checking the platform")

    monkeypatch.setattr(uvicorn_reuse_port, "_bind_reuse_port_socket", bind)
    with pytest.raises(RuntimeError, match="needs Linux"):
        run_with_reuse_port(app="pid_app:app", host="127.0.0.1", port=_free_port(), workers=4)


class _RecordingSupervisor:
    """Stands in for uvicorn's Multiprocess: records how it was built and runs nothing."""

    built: list[dict] = []

    def run(self) -> None:
        pass


class _SupervisorWithTarget(_RecordingSupervisor):
    """Uvicorn's Multiprocess in versions that run a target in each worker."""

    def __init__(self, config: object, target: object, sockets: list) -> None:
        self.built.append({"target": target, "sockets": sockets})


class _SupervisorWithoutTarget(_RecordingSupervisor):
    """Uvicorn's Multiprocess in versions that build each worker's server inside its Process (0.51 and later)."""

    def __init__(self, config: object, sockets: list) -> None:
        self.built.append({"sockets": sockets})


@pytest.mark.parametrize("supervisor", [_SupervisorWithTarget, _SupervisorWithoutTarget])
def test_workers_are_reuse_port_servers_whichever_way_uvicorn_builds_them(
    monkeypatch: pytest.MonkeyPatch, supervisor: type
) -> None:
    # The swap below replaces uvicorn's Process class; monkeypatch puts the original back afterwards.
    monkeypatch.setattr(
        uvicorn_reuse_port.uvicorn_multiprocess, "Process", uvicorn_reuse_port.uvicorn_multiprocess.Process
    )
    monkeypatch.setattr(uvicorn_reuse_port, "Multiprocess", supervisor)
    monkeypatch.setattr(supervisor, "built", [])

    run_with_reuse_port(app="pid_app:app", host="127.0.0.1", port=_free_port(), workers=2)

    [built] = supervisor.built
    try:
        if supervisor is _SupervisorWithTarget:
            assert isinstance(built["target"].__self__, uvicorn_reuse_port._ReusePortWorker)
        else:
            assert uvicorn_reuse_port.uvicorn_multiprocess.Process is uvicorn_reuse_port._ReusePortProcess
    finally:
        for sock in built["sockets"]:
            sock.close()


def test_a_worker_process_builds_its_server_as_a_reuse_port_server() -> None:
    config = uvicorn_reuse_port._ReusePortUvicornConfig(
        app="pid_app:app", host="127.0.0.1", port=_free_port(), workers=2
    )
    # Without uvicorn's __init__, which would start the worker subprocess.
    process = object.__new__(uvicorn_reuse_port._ReusePortProcess)
    process.config = config
    process._server = None

    server = process.server

    assert isinstance(server, uvicorn_reuse_port._ReusePortWorker)
    assert server.config is config
    assert process.server is server
