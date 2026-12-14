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
"""A verifier that runs past its own allowance is a scored timeout; a provider timeout inside it is not."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from resources_servers.terminal_bench_4 import lifecycle, verifier
from resources_servers.terminal_bench_4.app import _scored_verifier_failure
from resources_servers.terminal_bench_4.models import AgentTermination
from resources_servers.terminal_bench_4.tests.test_verified_response import _verified


class _Environment:
    """Preparation succeeds at once; the test command sleeps or raises as each case needs."""

    def __init__(self, test_command):
        self.task = SimpleNamespace(
            config=SimpleNamespace(verifier=SimpleNamespace(timeout_sec=0.05, env={}, user="root"))
        )
        self.main = object()
        self._test_command = test_command

    async def exec(self, command, **kwargs):
        if command.startswith("/tests/test.sh"):
            await self._test_command()
        return SimpleNamespace(return_code=0, error_type=None, stderr="", stdout="")


async def _runs_past_the_allowance():
    await asyncio.sleep(1.0)


async def _provider_times_out_early():
    raise TimeoutError("status polling was cancelled")


def test_a_verifier_that_runs_past_its_allowance_is_a_scored_zero(tmp_path):
    diagnostics = []
    with pytest.raises(verifier.VerifierTimeoutError):
        asyncio.run(verifier.run_verifier(_Environment(_runs_past_the_allowance), tmp_path, diagnostics))
    assert diagnostics[-1]["operation"] == "verifier_execution"
    assert _scored_verifier_failure(
        [{"subphase": "verifier_execution", "exception_type": "VerifierTimeoutError"}]
    ) == ("VerifierTimeoutError")


def test_a_provider_timeout_inside_the_allowance_stays_an_unknown_status(tmp_path):
    with pytest.raises(verifier.VerifierStatusUnknownError):
        asyncio.run(verifier.run_verifier(_Environment(_provider_times_out_early), tmp_path, []))
    assert (
        _scored_verifier_failure([{"subphase": "verifier_execution", "exception_type": "VerifierStatusUnknownError"}])
        is None
    )


@pytest.mark.parametrize("native_deadline", [False, True])
async def test_verifier_deadline_and_early_provider_timeout_have_distinct_grades(
    tmp_path, monkeypatch, native_deadline
):
    for operation in ("download_dir", "collect", "restore", "cleanup"):
        monkeypatch.setattr(lifecycle, operation, AsyncMock())
    environment = _Environment(_runs_past_the_allowance if native_deadline else _provider_times_out_early)
    environment.start = AsyncMock()
    environment.task.config.environment = SimpleNamespace(build_timeout_sec=1)
    session = lifecycle.Session(
        identity="test",
        owner="test",
        request=SimpleNamespace(),
        session_id="test",
        directory=tmp_path,
        phase="verifying",
        termination=AgentTermination(reason="completed"),
        task=environment.task,
        environment=SimpleNamespace(main=object(), closed=False, quiesce_agent=AsyncMock(), stop=AsyncMock()),
        verifier_environment=environment,
        config=SimpleNamespace(
            environment=SimpleNamespace(verifier_timeout_sec=lambda task: task.config.verifier.timeout_sec)
        ),
    )
    await lifecycle.finalize_session(session, grade=True)
    verified = _verified(tmp_path, session.result, session.termination, session.diagnostics, legacy=False)
    expected_type = "VerifierTimeoutError" if native_deadline else "VerifierStatusUnknownError"
    assert session.result["exception_info"]["exception_type"] == expected_type
    assert session.diagnostics[-1]["exception_type"] == expected_type
    assert verified["reward"] == 0.0 and verified["partial_credit"] == 0.0
    assert verified["evaluation_completed"] is native_deadline
    assert verified["mask_sample"] is not native_deadline
    assert verified["failure_kind"] == (None if native_deadline else "verifier_error")
    assert verified["failure_reason"] == (None if native_deadline else expected_type)
    assert verified["verifier_diagnostics"] == session.diagnostics
    lifecycle.cleanup.assert_awaited_once_with(session)
