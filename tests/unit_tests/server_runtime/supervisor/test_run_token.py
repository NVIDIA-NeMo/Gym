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
"""The launcher gives a run its token, writes the token's file once its head server holds its address when the run
requires the token, and refuses a run that requires the token when a server's Gym cannot send it."""

import asyncio
import json
import os
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import MagicMock

import pytest
from omegaconf import DictConfig, OmegaConf

import nemo_gym.config.global_config
import nemo_gym.server_runtime.supervisor.server_supervisor as server_supervisor
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig, ConfigError
from nemo_gym.config.global_config import HEAD_SERVER_KEY_NAME, NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME
from nemo_gym.core.run_token import (
    RUN_TOKEN_DIR_ENV,
    RUN_TOKEN_ENV,
    read_run_token_file,
    run_token_file,
    write_run_token_file,
)
from tests.unit_tests.client.test_server_client import sent_run_token
from tests.unit_tests.server_runtime.supervisor.test_server_config_file import _server


@pytest.fixture(autouse=True)
def _token_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(RUN_TOKEN_DIR_ENV, str(tmp_path / "run-tokens"))
    monkeypatch.delenv(RUN_TOKEN_ENV, raising=False)


def test_the_launcher_gives_the_run_a_token_and_takes_it_back_at_shutdown() -> None:
    run = server_supervisor._RunToken.start(required=True)

    assert run.minted and os.environ[RUN_TOKEN_ENV] == run.token
    # No file until the run's head server holds its address.
    assert not run_token_file("127.0.0.1", 11000).exists()
    # The head server binds every address, and a client of this host reaches it on loopback.
    run = run.publish(DictConfig({"host": "0.0.0.0", "port": 11000}))
    assert read_run_token_file("127.0.0.1", 11000) == run.token
    run.end()
    assert RUN_TOKEN_ENV not in os.environ
    assert not run_token_file("127.0.0.1", 11000).exists()


def test_a_run_that_does_not_require_the_token_writes_no_file(tmp_path: Path) -> None:
    """Its servers inherit the token and do not check it, so no client in another process needs the file."""
    run = server_supervisor._RunToken.start().publish(DictConfig({"host": "0.0.0.0", "port": 11000}))

    assert run.minted and os.environ[RUN_TOKEN_ENV] == run.token and run.head_server_address is None
    assert not (tmp_path / "run-tokens").exists()
    run.end()
    assert RUN_TOKEN_ENV not in os.environ


@pytest.mark.parametrize("head_server_config", [None, DictConfig({}), DictConfig({"host": "127.0.0.1"})])
def test_a_config_without_a_head_server_address_gets_a_token_and_no_file(
    head_server_config: DictConfig | None, tmp_path: Path
) -> None:
    run = server_supervisor._RunToken.start(required=True).publish(head_server_config)

    assert run.minted and os.environ[RUN_TOKEN_ENV] == run.token and run.head_server_address is None
    assert not (tmp_path / "run-tokens").exists()
    run.end()
    assert RUN_TOKEN_ENV not in os.environ


def test_a_token_set_for_the_run_is_used_and_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RUN_TOKEN_ENV, "shared")

    run = server_supervisor._RunToken.start(required=True).publish(DictConfig({"host": "127.0.0.1", "port": 11000}))

    assert (run.minted, run.token) == (False, "shared")
    assert read_run_token_file("127.0.0.1", 11000) == "shared"
    run.end()
    # Whoever set it decides when it goes; the file goes with the run.
    assert os.environ[RUN_TOKEN_ENV] == "shared"
    assert read_run_token_file("127.0.0.1", 11000) is None


def test_a_run_that_ends_after_another_took_its_address_leaves_the_others_file() -> None:
    run = server_supervisor._RunToken.start(required=True).publish(DictConfig({"host": "127.0.0.1", "port": 11000}))
    write_run_token_file("127.0.0.1", 11000, "the-next-run")

    run.end()

    assert read_run_token_file("127.0.0.1", 11000) == "the-next-run"


def test_a_token_file_that_cannot_be_written_does_not_stop_the_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unwritable(*args: object) -> None:
        raise PermissionError("read-only home")

    monkeypatch.setattr(server_supervisor, "write_run_token_file", unwritable)

    run = server_supervisor._RunToken.start(required=True).publish(DictConfig({"host": "127.0.0.1", "port": 11000}))

    assert run.minted and os.environ[RUN_TOKEN_ENV] == run.token and run.head_server_address is None
    assert "Could not write the run's token file (read-only home)" in capsys.readouterr().out
    run.end()
    assert RUN_TOKEN_ENV not in os.environ


class _RunningHeadServer:
    """The head server of another run that is live on this host: it holds its address and serves its config."""

    def __init__(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps("remote_server: {a: {b: {host: remote, port: 1234}}}").encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _head_server_only_supervisor(
    monkeypatch: pytest.MonkeyPatch, head_server_port: int, **run_config: object
) -> tuple[server_supervisor.ServerSupervisor, DictConfig]:
    """A launcher for a run with only the head server (no other servers, no telemetry and no sidecar), and the config
    it starts the run from."""
    config = OmegaConf.create(
        {
            "dry_run": False,
            HEAD_SERVER_KEY_NAME: {"host": "127.0.0.1", "port": head_server_port},
            "port_range_low": 20000,
            "port_range_high": 20100,
            **run_config,
        }
    )
    monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", config)
    monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
    monkeypatch.setattr(server_supervisor, "GlobalConfigDictParser", MagicMock())
    monkeypatch.setattr(server_supervisor, "configure_telemetry_env", MagicMock())
    monkeypatch.setattr(server_supervisor, "init_telemetry", MagicMock())
    monkeypatch.setattr(server_supervisor, "start_h2_ping_sidecar", MagicMock(return_value=None))
    monkeypatch.setattr(server_supervisor, "sleep", lambda seconds: time.sleep(0.05))
    supervisor = server_supervisor.ServerSupervisor()
    supervisor.wait_for_server_readiness = MagicMock()
    return supervisor, config


def test_a_launcher_whose_run_does_not_require_the_token_writes_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    port = _free_port()
    supervisor, _ = _head_server_only_supervisor(monkeypatch, port)
    try:
        supervisor.start(None)

        assert os.environ[RUN_TOKEN_ENV]
        assert read_run_token_file("127.0.0.1", port) is None
        assert not (tmp_path / "run-tokens").exists()
    finally:
        supervisor.shutdown()
    assert RUN_TOKEN_ENV not in os.environ


def test_a_launcher_whose_head_server_cannot_bind_a_live_runs_address_leaves_that_runs_token_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run B, which requires the token, is started with its head server at the address of run A, which is live. B's
    head server cannot bind it, so B starts again on a fresh port, and publishes its token there only. Run A's file
    stays as it was, so a client built for run A afterwards still sends run A's token."""
    run_a = _RunningHeadServer()
    write_run_token_file("127.0.0.1", run_a.port, "run-a-token")
    fresh_port = _free_port()
    supervisor, config = _head_server_only_supervisor(monkeypatch, run_a.port, require_run_token=True)
    monkeypatch.setattr(server_supervisor, "_find_open_port_using_range", MagicMock(return_value=fresh_port))
    try:
        supervisor.start(None)
        run_b_token = os.environ[RUN_TOKEN_ENV]

        assert config[HEAD_SERVER_KEY_NAME].port == fresh_port
        assert read_run_token_file("127.0.0.1", run_a.port) == "run-a-token"
        assert read_run_token_file("127.0.0.1", fresh_port) == run_b_token != "run-a-token"
    finally:
        supervisor.shutdown()
    try:
        assert read_run_token_file("127.0.0.1", fresh_port) is None
        assert read_run_token_file("127.0.0.1", run_a.port) == "run-a-token"
        run_a_client = ServerClient.load_from_global_config(BaseServerConfig(host="127.0.0.1", port=run_a.port))
        assert asyncio.run(sent_run_token(run_a_client, monkeypatch)) == "run-a-token"
    finally:
        run_a.stop()


def test_a_reused_venv_whose_gym_sends_no_token_stops_a_run_that_requires_it(tmp_path: Path) -> None:
    server, global_config = _server(tmp_path, reused_venv_gym="reads the variable only")

    with pytest.raises(ConfigError) as stopped:
        server_supervisor._refuse_servers_that_cannot_send_the_run_token([server], global_config)

    message = str(stopped.value)
    assert message.startswith("require_run_token is set, but the reused venv of these servers holds a Gym")
    assert "sample" in message and "Upgrade nemo-gym" in message and "++skip_venv_if_present=false" in message


def test_venvs_set_up_in_the_run_or_holding_this_gym_send_the_token(tmp_path: Path) -> None:
    set_up_in_the_run, _ = _server(tmp_path, name="set_up_in_the_run")
    reused, global_config = _server(tmp_path, reused_venv_gym="this checkout", name="reused")

    server_supervisor._refuse_servers_that_cannot_send_the_run_token([set_up_in_the_run, reused], global_config)
