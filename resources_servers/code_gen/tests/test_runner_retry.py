# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""verify(): retry_runner_failure, verifier_error, and the comparator flags in the test payload.

The Ray call is replaced by a fake that returns scripted results, so no code runs.
"""

import json
from unittest.mock import MagicMock

import pytest

import resources_servers.code_gen.app as app_mod
from nemo_gym.openai_utils import NeMoGymResponse
from nemo_gym.server_utils import ServerClient
from resources_servers.code_gen.app import (
    CompCodingResourcesServer,
    CompCodingResourcesServerConfig,
    CompCodingVerifyRequest,
)


DIED = ([-1], {"runner_failure": "process_died", "exitcode": -9, "error_code": -1})
PASS = ([True], {"execution time": 0.01})


class FakeRemote:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.payloads = []

    def remote(self, sample, *args):
        self.payloads.append(json.loads(sample["input_output"]))
        outcome = self.outcomes.pop(0)

        async def future():  # Ray futures are awaited directly
            return outcome

        return future()


def make_server(**flags):
    return CompCodingResourcesServer(
        config=CompCodingResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            num_processes=1,
            unit_test_timeout_secs=10,
            debug=False,
            **flags,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def request():
    response = NeMoGymResponse(
        id="r",
        created_at=0.0,
        model="m",
        object="response",
        output=[
            {
                "id": "m1",
                "content": [{"annotations": [], "text": "```python\nprint(1)\n```", "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    return CompCodingVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "print 1"}]},
        response=response,
        verifier_metadata={"unit_tests": {"inputs": [""], "outputs": ["1"]}},
    )


@pytest.fixture
def fake(monkeypatch):
    def install(outcomes):
        f = FakeRemote(outcomes)
        monkeypatch.setattr(app_mod, "check_correctness_remote", f)
        return f

    return install


async def test_runner_failure_without_retry_is_flagged(fake):
    f = fake([DIED, PASS])
    res = await make_server(retry_runner_failure=False).verify(request())
    assert res.reward == 0.0 and res.verifier_error is True and len(f.payloads) == 1


@pytest.mark.parametrize("flags", [{}, {"retry_runner_failure": True}])
async def test_runner_failure_is_retried_once(fake, flags):
    # retried by default
    f = fake([DIED, PASS])
    res = await make_server(**flags).verify(request())
    assert res.reward == 1.0 and res.verifier_error is None and len(f.payloads) == 2


async def test_runner_failure_twice_stays_zero(fake):
    f = fake([DIED, DIED])
    res = await make_server(retry_runner_failure=True).verify(request())
    assert res.reward == 0.0 and res.verifier_error is True and len(f.payloads) == 2


async def test_normal_result_not_retried(fake):
    f = fake([([-2], {"error_code": -2}), PASS])
    res = await make_server(retry_runner_failure=True).verify(request())
    assert res.reward == 0.0 and res.verifier_error is None and len(f.payloads) == 1


async def test_comparator_flags_only_in_payload_when_on(fake):
    f = fake([PASS, PASS])
    await make_server().verify(request())
    await make_server(token_compare=True, float_tolerance=True).verify(request())
    off, on = f.payloads
    assert "token_compare" not in off and "float_tolerance" not in off
    assert on["token_compare"] is True and on["float_tolerance"] is True
