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

import errno
import shlex
import socket
import sys
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

import nemo_gym.server_runtime.supervisor.server_supervisor as env_module
from nemo_gym.config.global_config import HEAD_SERVER_KEY_NAME, NEMO_GYM_LOG_DIR_KEY_NAME, UV_CACHE_DIR_KEY_NAME
from nemo_gym.core.failure_kinds import FAILURE_KINDS, SERVER_START_FAILED
from nemo_gym.server_runtime.supervisor.server_supervisor import ServerStartFailedError, ServerSupervisor, _bind_errno
from nemo_gym.telemetry import gym_metrics
from nemo_gym.telemetry import setup as telemetry_setup


BIND_ERROR = (
    "ERROR:    [Errno 98] error while attempting to bind on address ('127.0.0.1', 21001): address already in use\n"
)


def test_the_bind_errno_is_read_from_the_servers_stderr() -> None:
    assert _bind_errno(BIND_ERROR) == errno.EADDRINUSE
    assert _bind_errno("Traceback (most recent call last):\nValueError: bad config\n") is None
    assert _bind_errno(None) is None


def _exited_server(stderr: str) -> MagicMock:
    process = MagicMock()
    process.poll.return_value = 1
    process.communicate.return_value = (b"", stderr.encode())
    return process


def _polling_supervisor(*, ready: bool) -> ServerSupervisor:
    supervisor = ServerSupervisor()
    supervisor._servers_ready = ready
    supervisor._head_server_thread = MagicMock(is_alive=MagicMock(return_value=True))
    supervisor._h2_ping_sidecar = None
    supervisor._processes = {"judge_model": _exited_server(BIND_ERROR)}
    return supervisor


def test_a_server_that_exits_before_it_is_ready_is_a_typed_start_failure() -> None:
    with pytest.raises(ServerStartFailedError) as raised:
        _polling_supervisor(ready=False).poll()

    assert (raised.value.server_name, raised.value.errno) == ("judge_model", errno.EADDRINUSE)
    assert raised.value.failure_kind == SERVER_START_FAILED and SERVER_START_FAILED in FAILURE_KINDS
    assert "server_start_failed: Process `judge_model` finished unexpectedly!" in str(raised.value)
    assert "address already in use" in str(raised.value)


def test_a_server_that_exits_after_every_server_was_ready_is_no_start_failure() -> None:
    with pytest.raises(RuntimeError) as raised:
        _polling_supervisor(ready=True).poll()

    assert not isinstance(raised.value, ServerStartFailedError)


@pytest.mark.parametrize("log_dir", [False, True], ids=["terminal", "log-dir"])
def test_a_real_server_that_cannot_bind_an_occupied_port_reports_eaddrinuse(tmp_path, capfd, log_dir) -> None:
    """A real child process started the way `_start` starts a server finds its port taken and exits.

    Its bind error reaches the supervisor, so the start failure carries EADDRINUSE and the port retry can run. The
    output is still forwarded live. With a log dir the launch command merges stderr into stdout before `tee`.
    """
    config = {UV_CACHE_DIR_KEY_NAME: str(tmp_path / "uv-cache")}
    if log_dir:
        config[NEMO_GYM_LOG_DIR_KEY_NAME] = str(tmp_path / "logs")
    server = (
        "import uvicorn\nasync def app(scope, receive, send): pass\nuvicorn.run(app, host='127.0.0.1', port={port})"
    )
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        supervisor = ServerSupervisor()
        supervisor._servers_ready = False
        supervisor._head_server_thread = MagicMock(is_alive=MagicMock(return_value=True))
        supervisor._h2_ping_sidecar = None
        supervisor._processes = {}
        supervisor._output_tails = {}
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(server.format(port=port))}"
        process = supervisor._spawn_server(
            "judge_model",
            command,
            tmp_path,
            project_root=None,
            extra_env={},
            global_config_dict=OmegaConf.create(config),
        )
        assert process.wait(timeout=60) != 0

        with pytest.raises(ServerStartFailedError) as raised:
            supervisor.poll()

    assert (raised.value.server_name, raised.value.errno) == ("judge_model", errno.EADDRINUSE)
    assert "address already in use" in str(raised.value)
    assert "error while attempting to bind" in "".join(capfd.readouterr())


@pytest.fixture
def taken_port(monkeypatch: pytest.MonkeyPatch) -> dict:
    """A config where `judge_model` was given port 21001, and a port picker that hands out 20007."""
    config = OmegaConf.create(
        {
            "judge_model": {"responses_api_models": {"judge": {"port": 21001}}},
            HEAD_SERVER_KEY_NAME: {"port": 11000},
            "port_range_low": 20000,
            "port_range_high": 20100,
        }
    )
    picked: list[dict] = []

    def pick(**kwargs) -> int:
        picked.append(kwargs)
        return 20007

    monkeypatch.setattr(env_module, "get_global_config_dict", lambda **kwargs: config)
    monkeypatch.setattr(env_module, "_find_open_port_using_range", pick)
    return {"server_config": config.judge_model.responses_api_models.judge, "picked": picked}


def _supervisor_whose_server_binds(taken_port: dict, *, failures: int, error_number: int | None = errno.EADDRINUSE):
    """A ServerSupervisor whose start fails `failures` times as a server that cannot bind its port, then succeeds."""
    supervisor = ServerSupervisor()
    supervisor.shutdown = MagicMock()
    ports: list[int] = []

    def start_servers(_parser_config: object) -> None:
        supervisor._server_configs = {"judge_model": taken_port["server_config"]}
        ports.append(taken_port["server_config"].port)
        if len(ports) <= failures:
            raise ServerStartFailedError("server_start_failed", server_name="judge_model", errno=error_number)

    supervisor._start = MagicMock(side_effect=start_servers)
    return supervisor, ports


def test_a_port_taken_at_startup_is_retried_once_on_a_fresh_port(taken_port: dict) -> None:
    supervisor, ports = _supervisor_whose_server_binds(taken_port, failures=1)

    supervisor.start(None)

    assert ports == [21001, 20007]
    supervisor.shutdown.assert_called_once()
    # The fresh port avoids every port the servers and the head server already use.
    assert set(taken_port["picked"][0]["disallowed_ports"]) == {21001, 11000}


def test_a_second_failed_bind_is_not_retried_again(taken_port: dict) -> None:
    supervisor, ports = _supervisor_whose_server_binds(taken_port, failures=2)

    with pytest.raises(ServerStartFailedError):
        supervisor.start(None)

    assert ports == [21001, 20007]
    assert supervisor.shutdown.call_count == 2


def test_a_start_failure_other_than_a_taken_port_is_not_retried(taken_port: dict) -> None:
    supervisor, ports = _supervisor_whose_server_binds(taken_port, failures=1, error_number=None)

    with pytest.raises(ServerStartFailedError):
        supervisor.start(None)

    assert ports == [21001]


def test_a_taken_port_is_not_retried_after_the_sidecar_rewrote_the_model_urls(taken_port: dict) -> None:
    supervisor, ports = _supervisor_whose_server_binds(taken_port, failures=1)
    start_servers = supervisor._start.side_effect

    def start_with_sidecar(parser_config: object) -> None:
        supervisor._h2_ping_sidecar = object()
        start_servers(parser_config)

    supervisor._start = MagicMock(side_effect=start_with_sidecar)

    with pytest.raises(ServerStartFailedError):
        supervisor.start(None)

    assert ports == [21001]


@pytest.fixture
def exported_metric_names(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """This process's telemetry, which exports the names of its metrics when it shuts down.

    Like the providers `init_telemetry` sets up, it shuts down once per process: a metric recorded after that is
    never exported.
    """
    pytest.importorskip("opentelemetry.sdk.metrics")
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import MetricExporter, MetricExportResult, PeriodicExportingMetricReader

    exported: list[str] = []

    class NameExporter(MetricExporter):
        def export(self, metrics_data, timeout_millis: float = 10_000, **kwargs) -> MetricExportResult:
            for resource_metrics in metrics_data.resource_metrics:
                for scope_metrics in resource_metrics.scope_metrics:
                    exported.extend(metric.name for metric in scope_metrics.metrics)
            return MetricExportResult.SUCCESS

        def force_flush(self, timeout_millis: float = 10_000) -> bool:
            return True

        def shutdown(self, timeout_millis: float = 30_000, **kwargs) -> None:
            pass

    # Longer than the test, so metrics leave only at shutdown.
    reader = PeriodicExportingMetricReader(NameExporter(), export_interval_millis=3_600_000)
    provider = MeterProvider(metric_readers=[reader], shutdown_on_exit=False)

    class Handle:
        is_exporting = True
        meter = provider.get_meter("test")
        done = False

        def shutdown(self, timeout_ms: int = 5000) -> None:
            if not self.done:
                self.done = True
                provider.shutdown(timeout_millis=timeout_ms)

    handle = Handle()
    monkeypatch.setattr(telemetry_setup, "_TELEMETRY_HANDLE", handle)
    monkeypatch.setattr(telemetry_setup, "_OWNS_PROVIDERS", True)
    gym_metrics._reset_for_testing()
    yield exported
    handle.shutdown()
    gym_metrics._reset_for_testing()


def test_a_retried_start_keeps_the_process_telemetry_exporting(
    taken_port: dict, exported_metric_names: list[str]
) -> None:
    supervisor, ports = _supervisor_whose_server_binds(taken_port, failures=1)
    del supervisor.shutdown  # the real teardown, which is what can end telemetry

    supervisor.start(None)
    # What the driver records once the servers are up, as in a run: its rollouts.
    gym_metrics.record_rollout_completed("success", dispatch_name="judge")
    supervisor.shutdown()

    assert ports == [21001, 20007]
    assert gym_metrics.ROLLOUT_COMPLETED_INSTRUMENT in exported_metric_names


@pytest.mark.parametrize("fresh_port_found", [True, False], ids=["second_bind_failed", "no_fresh_port"])
def test_a_start_that_gives_up_still_exports_its_telemetry(
    taken_port: dict, exported_metric_names: list[str], fresh_port_found: bool
) -> None:
    supervisor, _ports = _supervisor_whose_server_binds(taken_port, failures=2)
    del supervisor.shutdown
    if not fresh_port_found:
        supervisor._move_to_a_fresh_port = MagicMock(return_value=False)
    gym_metrics.record_rollout_completed("success", dispatch_name="judge")

    with pytest.raises(ServerStartFailedError):
        supervisor.start(None)

    # Callers reach no shutdown() of their own after a failed start.
    assert gym_metrics.ROLLOUT_COMPLETED_INSTRUMENT in exported_metric_names


def test_a_head_server_that_died_ends_the_wait_with_a_typed_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    supervisor = ServerSupervisor()
    supervisor._server_client = MagicMock(poll_for_status=MagicMock(return_value="connection_error"))
    supervisor._head_server_thread = MagicMock(is_alive=MagicMock(return_value=False))
    monkeypatch.setattr(
        env_module, "sleep", lambda seconds: pytest.fail("the wait went on after the head server died")
    )

    with pytest.raises(ServerStartFailedError) as raised:
        supervisor._wait_for_head_server()

    assert (raised.value.server_name, raised.value.errno) == (HEAD_SERVER_KEY_NAME, None)
