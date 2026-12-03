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
"""A SIGTERM to a serving `gym eval run` or to `gym eval reverify` stops it the same way whenever it lands: while the
servers and the collector are still starting, even after Ray's init, startup unwinds and stops what it started; once
they run, the command shuts them down. Either way it exits 143."""

import os
import signal
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

import nemo_gym.artifacts.resolved_config as resolved_config
import nemo_gym.cli.eval as cli
import nemo_gym.eval.rollout_reverification as rollout_reverification
import nemo_gym.rollouts.rollout_health as rollout_health
import nemo_gym.server_runtime.ray_support as ray_support
import nemo_gym.telemetry.setup as telemetry


class _UnhandledSigterm(Exception):
    pass


def _unhandled(signum, frame):
    raise _UnhandledSigterm


def _sigterm_and_wait():
    # As Slurm sends it at scancel or the time limit.
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(30)


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    output = tmp_path / "output.jsonl"
    prepared = tmp_path / "output" / "preprocessed_datasets" / "train.jsonl"
    prepared.parent.mkdir(parents=True)
    prepared.write_text("{}\n")
    config = OmegaConf.create(
        {
            "output_jsonl_fpath": str(output),
            "split": "train",
            "reuse_existing_data_preparation": True,
            "disable_aggregation": True,
            "disable_health_check": True,
        }
    )
    supervisor = MagicMock()
    monkeypatch.setattr(cli, "get_global_config_dict", lambda: config)
    monkeypatch.setattr(cli, "ServerSupervisor", lambda: supervisor)
    monkeypatch.setattr(cli.GlobalConfigDictParser, "filter_for_server_instance_configs", lambda *args, **kwargs: {})
    monkeypatch.setattr(cli, "_validate_split_datasets_declared", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_terminated", False)
    monkeypatch.setattr(resolved_config, "write_resolved_config", lambda *args, **kwargs: None)
    for name in ("configure_telemetry_env", "init_telemetry", "shutdown_telemetry"):
        monkeypatch.setattr(telemetry, name, lambda *args, **kwargs: None)
    # Stands in for the default action, which would end this test process.
    previous_handler = signal.signal(signal.SIGTERM, _unhandled)
    yield supervisor
    signal.signal(signal.SIGTERM, previous_handler)


def test_a_sigterm_during_server_startup_unwinds_it_and_exits_143(supervisor):
    unwound = []

    def start(_config):
        try:
            _sigterm_and_wait()
        except KeyboardInterrupt:
            unwound.append("start")
            raise

    supervisor.start.side_effect = start
    with pytest.raises(SystemExit) as stopped:
        cli.e2e_rollout_collection()
    assert stopped.value.code == 143
    assert unwound == ["start"]
    supervisor.shutdown.assert_not_called()


def test_a_sigterm_while_servers_start_after_rays_init_still_exits_143(supervisor, monkeypatch):
    # Ray's init, run by start() when a server uses Ray, installs a handler that exits with status 15.
    fake_ray = SimpleNamespace(
        is_initialized=lambda: False,
        init=lambda **kwargs: signal.signal(signal.SIGTERM, _unhandled),
        get_runtime_context=lambda: SimpleNamespace(gcs_address="127.0.0.1:6379"),
    )
    monkeypatch.setattr(ray_support, "_get_ray", lambda: fake_ray)
    monkeypatch.setattr(ray_support, "get_global_config_dict", lambda: OmegaConf.create({}))
    monkeypatch.setattr(ray_support, "_NEMO_GYM_STARTED_RAY_CLUSTER", False)
    unwound = []

    def start(_config):
        ray_support.initialize_ray()
        try:
            _sigterm_and_wait()  # while the servers start
        except KeyboardInterrupt:
            unwound.append("start")
            raise

    supervisor.start.side_effect = start
    with pytest.raises(SystemExit) as stopped:
        cli.e2e_rollout_collection()
    assert stopped.value.code == 143
    assert unwound == ["start"]


def test_a_sigterm_during_rays_init_itself_still_exits_143(supervisor, monkeypatch):
    def init(**kwargs):
        # As Ray's init does on a SIGTERM after it installed its handler, before it returns.
        signal.signal(signal.SIGTERM, _unhandled)
        raise SystemExit(signal.SIGTERM)

    fake_ray = SimpleNamespace(is_initialized=lambda: False, init=init)
    monkeypatch.setattr(ray_support, "_get_ray", lambda: fake_ray)
    monkeypatch.setattr(ray_support, "get_global_config_dict", lambda: OmegaConf.create({}))
    supervisor.start.side_effect = lambda _config: ray_support.initialize_ray()
    with pytest.raises(SystemExit) as stopped:
        cli.e2e_rollout_collection()
    assert stopped.value.code == 143
    assert signal.getsignal(signal.SIGTERM) is not _unhandled


def test_a_sigterm_while_the_servers_stop_still_exits_143(supervisor, monkeypatch):
    monkeypatch.setattr(resolved_config, "record_deployed_harness_versions", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_collect_and_rejudge", lambda *args, **kwargs: None)
    supervisor.shutdown.side_effect = _sigterm_and_wait
    with pytest.raises(SystemExit) as stopped:
        cli.e2e_rollout_collection()
    assert stopped.value.code == 143
    supervisor.shutdown.assert_called_once()


def test_a_sigterm_during_a_drivers_health_report_still_stops_the_servers_and_exits_143(supervisor, monkeypatch):
    # As GDPVal runs: a custom collection driver, then the health report before the servers stop.
    config = cli.get_global_config_dict()
    config.disable_aggregation = False
    config.rollout_collection_driver = "driver_module:collect"

    async def collect(*args):
        pass

    monkeypatch.setitem(sys.modules, "driver_module", SimpleNamespace(collect=collect))
    monkeypatch.setattr(resolved_config, "record_deployed_harness_versions", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_remove_health_reports", lambda *args: None)
    monkeypatch.setattr(rollout_health, "capture_dirs_for_health", lambda *args: [])
    monkeypatch.setattr(cli, "_health_check_collected_rollouts", lambda *args, **kwargs: _sigterm_and_wait())
    with pytest.raises(SystemExit) as stopped:
        cli.e2e_rollout_collection()
    assert stopped.value.code == 143
    supervisor.shutdown.assert_called_once()


def test_a_sigterm_during_reverification_stops_the_servers_and_exits_143(supervisor, monkeypatch):
    monkeypatch.setattr(rollout_reverification, "RolloutReverificationConfig", MagicMock())
    monkeypatch.setattr(cli, "_reverify_with_receipt", lambda *args: _sigterm_and_wait())
    with pytest.raises(SystemExit) as stopped:
        cli.reverify_rollouts()
    assert stopped.value.code == 143
    supervisor.shutdown.assert_called_once()
