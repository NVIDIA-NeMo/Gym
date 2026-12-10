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
"""Tests for `nemo_gym.client.model_server_client`, against a real HTTP head server and model server on localhost."""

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
import nemo_gym.client.model_server_client as model_server_client
from nemo_gym.client.model_server_client import ModelServerClient
from nemo_gym.config.config_types import BaseServerConfig, HeadServerUnreachableError, ServerRefNotFoundError
from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME
from nemo_gym.core.responses_api_types import NeMoGymResponse


_LOOP_THREAD_NAME = "nemo-gym-model-server-client"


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


def _message(item_id: str, text: str) -> dict:
    return {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _full_reply(text: str) -> dict:
    """A complete Responses API response: reasoning, a first message, then the final one."""
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "stub-model",
        "status": "completed",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "thinking"}]},
            _message("msg_1", "draft"),
            _message("msg_2", text),
        ],
        "usage": {
            "input_tokens": 3,
            "output_tokens": 5,
            "total_tokens": 8,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 2},
        },
    }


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
        "wildcard_model": {"responses_api_models": {"openai_model": {"host": "0.0.0.0", "port": stub.port}}},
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
        return web.json_response(_full_reply(_reply_text(body)))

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
        model_server_client._stop_loop()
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
    client = ModelServerClient("policy_model", head_server=deployment.head_server, temperature=0.5)
    try:
        assert await client.generate_text("hello") == "echo hello (temperature 0.5)"
        assert (
            await client.generate_text("hello", temperature=0.0, max_output_tokens=64)
            == "echo hello (temperature 0.0)"
        )
        assert await client.generate_text([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]) == (
            "echo a / b (temperature 0.5)"
        )

        assert deployment.bodies[0] == {"input": "hello", "temperature": 0.5}
        assert deployment.bodies[1] == {"input": "hello", "temperature": 0.0, "max_output_tokens": 64}
    finally:
        client.close()
    assert not _loop_thread_alive()


def test_sync_call_works_in_a_thread_without_an_event_loop(deployment: StubDeployment) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        assert reflection_lm("improve this prompt") == "echo improve this prompt (temperature None)"
        assert reflection_lm("again", temperature=1.0) == "echo again (temperature 1.0)"
        assert _loop_thread_alive()


async def test_sync_call_works_in_a_thread_that_runs_an_event_loop(deployment: StubDeployment) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        assert reflection_lm("from async code") == "echo from async code (temperature None)"
        # generate_text runs on the same background loop, so Gym's HTTP client stays on one loop.
        assert await reflection_lm.generate_text("awaited") == "echo awaited (temperature None)"
        assert http_client._GLOBAL_AIOHTTP_CLIENT_LOOP is model_server_client._loop


def test_sync_calls_from_many_threads_run_concurrently(deployment: StubDeployment) -> None:
    deployment.delay_s = 0.2
    prompts = [f"candidate {index}" for index in range(8)]
    with ModelServerClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            replies = list(pool.map(reflection_lm, prompts))

    assert replies == [f"echo {prompt} (temperature None)" for prompt in prompts]
    assert deployment.max_in_flight > 1


def test_an_undeclared_model_server_is_named_with_the_declared_ones(deployment: StubDeployment) -> None:
    with pytest.raises(ServerRefNotFoundError) as error:
        ModelServerClient("polcy_model", head_server=deployment.head_server)

    message = str(error.value)
    assert "'polcy_model' is not declared" in message
    assert f"127.0.0.1:{deployment.port}" in message
    assert "judge_model, policy_model, wildcard_model." in message


def test_a_resources_server_is_not_a_model_server(deployment: StubDeployment) -> None:
    with pytest.raises(ServerRefNotFoundError, match="'math' is not declared"):
        ModelServerClient("math", head_server=deployment.head_server)


def test_an_unreachable_head_server_names_the_model_server_and_the_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
    monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME, raising=False)
    port = _free_port()

    with pytest.raises(HeadServerUnreachableError) as error:
        ModelServerClient("policy_model", head_server=BaseServerConfig(host="127.0.0.1", port=port))

    message = str(error.value)
    assert f"head server at 127.0.0.1:{port}" in message
    assert "'policy_model'" in message
    assert "head_server=BaseServerConfig" in message


def test_request_fields_are_checked_when_the_client_is_built(deployment: StubDeployment) -> None:
    with pytest.raises(ValidationError, match="temprature"):
        ModelServerClient("policy_model", head_server=deployment.head_server, temprature=0.5)


def test_model_server_errors_and_replies_without_a_message_raise(deployment: StubDeployment) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as reflection_lm:
        with pytest.raises(ClientResponseError) as http_error:
            reflection_lm("fail")
        assert http_error.value.status == 400
        with pytest.raises(ValueError, match="'policy_model' replied without a message .*max_output_tokens"):
            reflection_lm("no message")


def test_close_stops_the_loop_thread_after_the_last_client_and_closes_the_http_client(
    deployment: StubDeployment,
) -> None:
    first = ModelServerClient("policy_model", head_server=deployment.head_server)
    second = ModelServerClient("judge_model", head_server=deployment.head_server)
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
    with ModelServerClient("policy_model", head_server=deployment.head_server) as third:
        assert third("four") == "echo four (temperature None)"
    assert not _loop_thread_alive()


def test_a_sync_call_after_an_asyncio_run_keeps_the_deployments_http_client_settings(
    deployment: StubDeployment,
) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as client:
        assert asyncio.run(client.generate_text("first")) == "echo first (temperature None)"
        assert client("second") == "echo second (temperature None)"

        assert http_client._GLOBAL_AIOHTTP_CLIENT_LOOP is model_server_client._loop
        assert http_client._GLOBAL_AIOHTTP_CLIENT_CONFIG.global_aiohttp_connector_limit == 4321
        assert asyncio.run(client.generate_text("third")) == "echo third (temperature None)"


async def test_a_generate_in_flight_survives_another_clients_close(deployment: StubDeployment) -> None:
    deployment.delay_s = 0.3
    awaiting = ModelServerClient("policy_model", head_server=deployment.head_server)
    holder = ModelServerClient("judge_model", head_server=deployment.head_server)
    assert holder("start the loop") == "echo start the loop (temperature None)"

    call = asyncio.create_task(awaiting.generate_text("in flight"))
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
        with ModelServerClient("policy_model", head_server=deployment.head_server) as client:
            return client(f"round {index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(open_call_close, range(40)))

    assert replies == [f"echo round {index} (temperature None)" for index in range(40)]
    assert model_server_client._loop_users == 0
    assert not _loop_thread_alive()


def test_a_sync_call_on_the_clients_own_loop_thread_raises_instead_of_deadlocking(
    deployment: StubDeployment,
) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as client:
        client("start the loop")

        async def call_synchronously() -> str:
            return client("from the loop thread")

        future = asyncio.run_coroutine_threadsafe(call_synchronously(), model_server_client._loop)
        with pytest.raises(RuntimeError, match="own event loop thread"):
            future.result(timeout=10)


async def test_a_generate_in_flight_keeps_its_http_session_when_the_first_sync_call_starts(
    deployment: StubDeployment,
) -> None:
    deployment.delay_s = 0.3
    with ModelServerClient("policy_model", head_server=deployment.head_server) as client:
        in_flight = asyncio.create_task(client.generate_text("async first"))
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

    monkeypatch.setattr(model_server_client.threading, "Thread", SlowStartThread)
    client = ModelServerClient("policy_model", head_server=deployment.head_server)
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(client, ["a", "b", "c", "d"]))
    assert replies == [f"echo {prompt} (temperature None)" for prompt in "abcd"]
    assert model_server_client._loop_users == 1

    client.close()
    assert model_server_client._loop_users == 0
    assert not _loop_thread_alive()


def test_a_call_can_override_the_responses_prompt_field(deployment: StubDeployment) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server, prompt={"id": "template_a"}) as client:
        client("question")
        client("question", prompt={"id": "template_b"})

    assert deployment.bodies[0]["prompt"] == {"id": "template_a"}
    assert deployment.bodies[1]["prompt"] == {"id": "template_b"}


async def test_responses_returns_the_whole_response_with_output_items_and_usage(deployment: StubDeployment) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as client:
        response = await client.responses("hello", max_output_tokens=64)

    assert isinstance(response, NeMoGymResponse)
    assert [item.type for item in response.output] == ["reasoning", "message", "message"]
    assert response.usage.output_tokens_details.reasoning_tokens == 2
    assert deployment.bodies == [{"input": "hello", "max_output_tokens": 64}]


def test_openai_base_url_is_the_model_servers_v1_root(deployment: StubDeployment) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as client:
        assert client.openai_base_url == f"http://127.0.0.1:{deployment.port}/v1"


def test_openai_base_url_maps_a_wildcard_bind_host_to_loopback(deployment: StubDeployment) -> None:
    with ModelServerClient("wildcard_model", head_server=deployment.head_server) as client:
        assert client.openai_base_url == f"http://127.0.0.1:{deployment.port}/v1"


def test_an_unknown_field_given_to_a_call_raises_at_the_call(deployment: StubDeployment) -> None:
    with ModelServerClient("policy_model", head_server=deployment.head_server) as client:
        with pytest.raises(ValidationError, match="temprature"):
            client("hello", temprature=0.5)
    assert deployment.bodies == []


def test_close_on_the_loop_thread_raises_and_keeps_the_client_open(deployment: StubDeployment) -> None:
    client = ModelServerClient("policy_model", head_server=deployment.head_server)
    client("start the loop")

    async def close_on_loop() -> None:
        client.close()

    with pytest.raises(RuntimeError, match="own event loop thread"):
        asyncio.run_coroutine_threadsafe(close_on_loop(), model_server_client._loop).result(timeout=10)
    assert client("still open") == "echo still open (temperature None)"
    client.close()
    assert model_server_client._loop_users == 0
    assert not _loop_thread_alive()


def test_a_client_starting_while_the_last_one_closes_keeps_its_http_session(
    deployment: StubDeployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_http_client = model_server_client.close_global_aiohttp_client

    async def slow_close() -> None:
        await asyncio.sleep(0.3)
        await close_http_client()

    monkeypatch.setattr(model_server_client, "close_global_aiohttp_client", slow_close)
    first = ModelServerClient("policy_model", head_server=deployment.head_server)
    second = ModelServerClient("judge_model", head_server=deployment.head_server)
    first("start the loop")

    with ThreadPoolExecutor(max_workers=2) as pool:
        closing = pool.submit(first.close)
        time.sleep(0.1)
        calling = pool.submit(second, "during shutdown")
        closing.result(timeout=10)
        assert calling.result(timeout=10) == "echo during shutdown (temperature None)"
    second.close()
