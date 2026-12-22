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
"""The supervisor records its process's gym_run usage telemetry event once, and only once the run is over."""

import errno
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nemo_gym.server_runtime.supervisor.server_supervisor import ServerStartFailedError, ServerSupervisor
from tests.helpers.usage_telemetry import capture_sent, isolate_usage_telemetry, run_events


@pytest.fixture
def payloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict]:
    isolate_usage_telemetry(monkeypatch, tmp_path)
    monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
    sent, _ = capture_sent(monkeypatch)
    return sent


def _supervisor(start_errors: list[BaseException], *, retry_on_fresh_port: bool) -> ServerSupervisor:
    """A supervisor whose server start raises each of ``start_errors`` in turn, then succeeds. It starts nothing."""
    supervisor = ServerSupervisor()

    def start(_parser_config: object) -> None:
        if start_errors:
            raise start_errors.pop(0)

    supervisor._start = MagicMock(side_effect=start)
    supervisor._move_to_a_fresh_port = MagicMock(return_value=retry_on_fresh_port)
    return supervisor


def test_shutdown_records_one_library_run(payloads: list[dict]) -> None:
    supervisor = _supervisor([], retry_on_fresh_port=False)
    supervisor.start(None)
    assert payloads == []

    supervisor.shutdown()
    supervisor.shutdown()

    [parameters] = run_events(payloads)
    assert (parameters["entryPoint"], parameters["deploymentType"]) == ("library", "library")
    assert parameters["taskStatus"] == "success"


def test_a_start_retried_on_a_fresh_port_records_nothing_until_shutdown(payloads: list[dict]) -> None:
    port_taken = ServerStartFailedError("server_start_failed", server_name="judge_model", errno=errno.EADDRINUSE)
    supervisor = _supervisor([port_taken], retry_on_fresh_port=True)

    # The failed first attempt runs the real shutdown(), which must not record the run as failed.
    supervisor.start(None)
    assert payloads == []

    supervisor.shutdown()
    assert [parameters["taskStatus"] for parameters in run_events(payloads)] == ["success"]


@pytest.mark.parametrize(
    "error, status", [(RuntimeError("server crashed"), "failure"), (KeyboardInterrupt(), "interrupted")]
)
def test_a_start_that_gives_up_records_its_outcome_once(
    payloads: list[dict], error: BaseException, status: str
) -> None:
    supervisor = _supervisor([error], retry_on_fresh_port=False)

    with pytest.raises(type(error)):
        supervisor.start(None)
    supervisor.shutdown()

    assert [parameters["taskStatus"] for parameters in run_events(payloads)] == [status]
