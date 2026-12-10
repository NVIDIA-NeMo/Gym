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
"""Tests for `nemo_gym.client.model_server_text`, against a real HTTP head server and model server on localhost."""

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pytest
from aiohttp import ClientResponseError, web
from pydantic import ValidationError

import nemo_gym.client.http_client as http_client
import nemo_gym.client.model_server_text as model_server_text
from nemo_gym.client.model_server_text import ModelServerTextClient
from nemo_gym.config.config_types import BaseServerConfig, HeadServerUnreachableError, ServerRefNotFoundError
from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME


_LOOP_THREAD_NAME = "nemo-gym-model-server-text"


@dataclass
class StubDeployment:
    """A head server and a model server named `policy_model`, served from one localhost port."""

    port: int
    bodies: list[dict] = field(default_factory=list)
    delay_s: float = 0.0
    in_flight: int = 0
    max_in_flight: int = 0

    @property
    def head_server(self) -> BaseServerConfig:
        return BaseServerConfig(host="127.0.0.1", port=self.port)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _reply_text(body: dict) -> str:
    prompt = body["input"]
    if not isinstance(prompt, str):
        prompt = " / ".join(item["content"] for item in prompt)
    return f"echo {prompt} (temperature {body.get('temperature')})"


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch) -> Iterator[StubDeployment]:
    monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
    monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME, raising=False)
    stub = StubDeployment(port=_free_port())
    config = {
        "head_server": {"host": "127.0.0.1", "port": stub.port},
        "global_aiohttp_connector_limit": 4321,
        "policy_model": {"responses_api_models": {"openai_model": {"host": "127.0.0.1", "port": stub.port}}},
        "judge_model": {"responses_api_models": {"openai_model": {"host": "127.0.0.1", "port": stub.port}}},
        "math": {"resources_servers": {"math_with_judge": {"host": "127.0.0.1", "port": stub.port}}},
    }

    async def global_config(_: web.Request) -> web.Response:
        return web.Response(text=json.dumps(config))

    async def responses(request: web.Request) -> web.Response:
        body = await request.json()
        stub.bodies.append(body)
        stub.in_flight += 1
        stub.max_in_flight = max(stub.max_in_flight, stub.in_flight)
        try:
            await asyncio.sleep(stub.delay_s)
        finally:
            stub.in_flight -= 1
        if body["input"] == "fail":
            return web.json_response({"error": "bad request"}, status=400)
        if body["input"] == "no message":
            return web.json_response(
                {"output": [], "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
            )
        message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "draft"}]}
        final = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": _reply_text(body)}],
        }
        return web.json_response(
            {"output": [{"type": "reasoning", "summary": []}, message, final], "status": "completed"}
        )

    app = web.Application()
    app.router.add_get("/global_config_dict_yaml", global_config)
    app.router.add_post("/v1/responses", responses)

    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app)
    loop.run_until_complete(runner.setup())
    loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", stub.port).start())
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        model_server_text._stop_loop()
        http_client.global_aiohttp_client_exit()
        asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(timeout=10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()


def _loop_thread_alive() -> bool:
    return any(thread.name == _LOOP_THREAD_NAME and thread.is_alive() for thread in threading.enumerate())


async def test_generate_returns_the_final_message_text_and_sends_only_the_given_fields(
    deployment: StubDeployment,
) -> None:
    client = ModelServerTextClient("policy_model", head_server=deployment.head_server, temperature=0.5)
    try:
        assert await client.generate("hello") == "echo hello (temperature 0.5)"
        assert await client.generate("hello", temperature=0.0, max_output_tokens=64) == "echo hello (temperature 0.0)"
        assert await client.generate([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]) == (
            "echo a / b (temperature 0.5)"
        )

        assert deployment.bodies[0] == {"input": "hello", "temperature": 0.5}
        assert deployment.bodies[1] == {"input": "hello", "temperature": 0.0, "max_output_tokens": 64}
    finally:
        client.close()
    assert not _loop_thread_alive()


def test_sync_call_works_in_a_thread_without_an_event_loop(deployment: StubDeployment) -> None:
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        assert reflection_lm("improve this prompt") == "echo improve this prompt (temperature None)"
        assert reflection_lm("again", temperature=1.0) == "echo again (temperature 1.0)"
        assert _loop_thread_alive()


async def test_sync_call_works_in_a_thread_that_runs_an_event_loop(deployment: StubDeployment) -> None:
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        assert reflection_lm("from async code") == "echo from async code (temperature None)"
        # generate runs on the same background loop, so Gym's HTTP client stays on one loop.
        assert await reflection_lm.generate("awaited") == "echo awaited (temperature None)"
        assert http_client._GLOBAL_AIOHTTP_CLIENT_LOOP is model_server_text._loop


def test_sync_calls_from_many_threads_run_concurrently(deployment: StubDeployment) -> None:
    deployment.delay_s = 0.2
    prompts = [f"candidate {index}" for index in range(8)]
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            replies = list(pool.map(reflection_lm, prompts))

    assert replies == [f"echo {prompt} (temperature None)" for prompt in prompts]
    assert deployment.max_in_flight > 1


def test_an_undeclared_model_server_is_named_with_the_declared_ones(deployment: StubDeployment) -> None:
    with pytest.raises(ServerRefNotFoundError) as error:
        ModelServerTextClient("polcy_model", head_server=deployment.head_server)

    message = str(error.value)
    assert "'polcy_model' is not declared" in message
    assert f"127.0.0.1:{deployment.port}" in message
    assert "judge_model, policy_model." in message


def test_a_resources_server_is_not_a_model_server(deployment: StubDeployment) -> None:
    with pytest.raises(ServerRefNotFoundError, match="'math' is not declared"):
        ModelServerTextClient("math", head_server=deployment.head_server)


def test_an_unreachable_head_server_names_the_model_server_and_the_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
    monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME, raising=False)
    port = _free_port()

    with pytest.raises(HeadServerUnreachableError) as error:
        ModelServerTextClient("policy_model", head_server=BaseServerConfig(host="127.0.0.1", port=port))

    message = str(error.value)
    assert f"head server at 127.0.0.1:{port}" in message
    assert "'policy_model'" in message
    assert "head_server=BaseServerConfig" in message


def test_request_fields_are_checked_when_the_client_is_built(deployment: StubDeployment) -> None:
    with pytest.raises(ValidationError, match="temprature"):
        ModelServerTextClient("policy_model", head_server=deployment.head_server, temprature=0.5)


def test_model_server_errors_and_replies_without_a_message_raise(deployment: StubDeployment) -> None:
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        with pytest.raises(ClientResponseError) as http_error:
            reflection_lm("fail")
        assert http_error.value.status == 400
        with pytest.raises(ValueError, match="'policy_model' replied without a message .*max_output_tokens"):
            reflection_lm("no message")


def test_close_stops_the_loop_thread_after_the_last_client_and_closes_the_http_client(
    deployment: StubDeployment,
) -> None:
    first = ModelServerTextClient("policy_model", head_server=deployment.head_server)
    second = ModelServerTextClient("judge_model", head_server=deployment.head_server)
    assert first("one") == "echo one (temperature None)"
    assert second("two") == "echo two (temperature None)"

    first.close()
    assert _loop_thread_alive()
    assert second("three") == "echo three (temperature None)"

    second.close()
    assert not _loop_thread_alive()
    assert not http_client.is_global_aiohttp_client_setup()
    with pytest.raises(RuntimeError, match="'policy_model' is closed"):
        first("after close")

    # A new client after shutdown starts the loop thread again.
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as third:
        assert third("four") == "echo four (temperature None)"
    assert not _loop_thread_alive()


def test_a_sync_call_after_an_asyncio_run_keeps_the_deployments_http_client_settings(
    deployment: StubDeployment,
) -> None:
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as client:
        assert asyncio.run(client.generate("first")) == "echo first (temperature None)"
        assert client("second") == "echo second (temperature None)"

        assert http_client._GLOBAL_AIOHTTP_CLIENT_LOOP is model_server_text._loop
        assert http_client._GLOBAL_AIOHTTP_CLIENT_CONFIG.global_aiohttp_connector_limit == 4321
        assert asyncio.run(client.generate("third")) == "echo third (temperature None)"


async def test_a_generate_in_flight_survives_another_clients_close(deployment: StubDeployment) -> None:
    deployment.delay_s = 0.3
    awaiting = ModelServerTextClient("policy_model", head_server=deployment.head_server)
    holder = ModelServerTextClient("judge_model", head_server=deployment.head_server)
    assert holder("start the loop") == "echo start the loop (temperature None)"

    call = asyncio.create_task(awaiting.generate("in flight"))
    await asyncio.sleep(0.1)
    await asyncio.to_thread(holder.close)

    assert await call == "echo in flight (temperature None)"
    assert _loop_thread_alive()
    await asyncio.to_thread(awaiting.close)
    assert not _loop_thread_alive()


def test_clients_opening_and_closing_concurrently_keep_the_loop_for_open_clients(
    deployment: StubDeployment,
) -> None:
    def open_call_close(index: int) -> str:
        with ModelServerTextClient("policy_model", head_server=deployment.head_server) as client:
            return client(f"round {index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(open_call_close, range(40)))

    assert replies == [f"echo round {index} (temperature None)" for index in range(40)]
    assert model_server_text._loop_users == 0
    assert not _loop_thread_alive()


def test_a_sync_call_on_the_clients_own_loop_thread_raises_instead_of_deadlocking(
    deployment: StubDeployment,
) -> None:
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as client:
        client("start the loop")

        async def call_synchronously() -> str:
            return client("from the loop thread")

        future = asyncio.run_coroutine_threadsafe(call_synchronously(), model_server_text._loop)
        with pytest.raises(RuntimeError, match="own event loop thread"):
            future.result(timeout=10)


async def test_a_generate_in_flight_keeps_its_http_session_when_the_first_sync_call_starts(
    deployment: StubDeployment,
) -> None:
    deployment.delay_s = 0.3
    with ModelServerTextClient("policy_model", head_server=deployment.head_server) as client:
        in_flight = asyncio.create_task(client.generate("async first"))
        await asyncio.sleep(0.1)
        sync_reply = await asyncio.to_thread(client, "sync second")

        assert await in_flight == "echo async first (temperature None)"
        assert sync_reply == "echo sync second (temperature None)"


def test_first_calls_racing_a_slow_loop_start_hold_the_loop_once(
    deployment: StubDeployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SlowStartThread(threading.Thread):
        def run(self) -> None:
            time.sleep(0.2)
            super().run()

    monkeypatch.setattr(model_server_text.threading, "Thread", SlowStartThread)
    client = ModelServerTextClient("policy_model", head_server=deployment.head_server)
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(client, ["a", "b", "c", "d"]))
    assert replies == [f"echo {prompt} (temperature None)" for prompt in "abcd"]
    assert model_server_text._loop_users == 1

    client.close()
    assert model_server_text._loop_users == 0
    assert not _loop_thread_alive()


def test_a_call_can_override_the_responses_prompt_field(deployment: StubDeployment) -> None:
    with ModelServerTextClient(
        "policy_model", head_server=deployment.head_server, prompt={"id": "template_a"}
    ) as client:
        client("question")
        client("question", prompt={"id": "template_b"})

    assert deployment.bodies[0]["prompt"] == {"id": "template_a"}
    assert deployment.bodies[1]["prompt"] == {"id": "template_b"}
