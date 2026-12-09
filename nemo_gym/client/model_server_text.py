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
"""`ModelServerTextClient`: send text to a model server of a running Gym deployment from a script, get text back."""

import asyncio
import atexit
import threading
from collections.abc import Mapping
from concurrent.futures import Future
from typing import Any

from omegaconf import DictConfig

import nemo_gym.client.http_client as http_client
from nemo_gym.client.http_client import (
    GlobalAIOHTTPAsyncClientConfig,
    close_global_aiohttp_client,
    get_response_json,
    is_global_aiohttp_client_setup,
    raise_for_status,
    set_global_aiohttp_client,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig, HeadServerUnreachableError, ServerRefNotFoundError
from nemo_gym.config.global_config import DEFAULT_HEAD_SERVER_PORT, MODEL_SERVER_TYPE_KEY_NAME
from nemo_gym.core.responses_api_types import NeMoGymResponseCreateParamsNonStreaming, NeMoGymResponseInput
from nemo_gym.utils.server_process import _has_injected_global_config_env
from nemo_gym.verifiers import final_text


Prompt = str | NeMoGymResponseInput

_RESPONSES_PATH = "/v1/responses"

# One event loop thread serves the synchronous calls of every client in the process. Gym's HTTP client is
# process-wide and bound to the loop it was made on, so a loop per client, or `asyncio.run` per call, would close
# and rebuild it on every switch.
_LOOP_LOCK = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None
_loop_users = 0


class ModelServerTextClient:
    """Send text to a model server declared in a running Gym deployment and get the reply text back.

    For code that is not a Gym server, such as a prompt optimizer, a data generator or a judge in a script, so that
    its model calls go through Gym's model server like every rollout's do. Start the servers first (`gym env start`).

    The client reads the deployment's config from its registry server once, when it is built. `registry_server` is
    that server's address, by default the `head_server` default `127.0.0.1:11000`; a process that Gym started reads
    the config Gym gave it. `**params` are Responses API request fields sent with every call, such as `temperature`
    or `max_output_tokens`; a call's own `**params` override them.

    Await `generate` in async code. Call the client itself in synchronous code: `client("prompt")` returns the reply
    text, so the client can be passed where a library expects a `Callable[[str], str]`, such as GEPA's
    `reflection_lm`. Synchronous calls work from any number of threads at once, and from a thread that runs an event
    loop. They run on one background event loop thread that the process's clients share; once it runs, `generate`
    sends its calls through it too. Call `close` (or use the client as a context manager) when done; the last client
    to close stops that thread, and it is stopped at interpreter exit otherwise.
    """

    def __init__(
        self,
        model_server: str,
        *,
        registry_server: BaseServerConfig | None = None,
        server_client: ServerClient | None = None,
        **params: Any,
    ) -> None:
        """Look up `model_server` in the deployment's config.

        Raises `HeadServerUnreachableError` when the registry server does not answer, `ServerRefNotFoundError` when
        the config declares no model server of that name, and a pydantic `ValidationError` when `params` are not
        Responses API request fields. Pass `server_client` to reuse a `ServerClient` you already have.
        """
        if server_client is None:
            server_client = _load_server_client(model_server, registry_server)
        _check_model_server_declared(server_client, model_server)
        NeMoGymResponseCreateParamsNonStreaming(input="", **params)
        self.model_server = model_server
        self._server_client = server_client
        self._params = params
        self._lock = threading.Lock()
        self._holds_loop = False
        self._closed = False

    async def generate(self, prompt: Prompt, **params: Any) -> str:
        """Send `prompt` (text, or Responses API input items) to the model server and return the reply text.

        Raises `aiohttp.ClientResponseError` when the model server answers with an error, and `ValueError` when its
        reply has no message, such as a reply cut off before any text.
        """
        self._check_open()
        loop = _running_background_loop()
        if loop is not None and loop is not asyncio.get_running_loop():
            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self._generate(prompt, params), loop))
        return await self._generate(prompt, params)

    def __call__(self, prompt: Prompt, **params: Any) -> str:
        """The synchronous form of `generate`, for any thread except the client's own background loop thread."""
        self._check_open()
        with self._lock:
            if not self._holds_loop:
                _acquire_loop()
                self._holds_loop = True
        loop, thread = _loop, _loop_thread
        if loop is None:
            raise RuntimeError(f"The model server client for {self.model_server!r} was closed during the call.")
        if threading.current_thread() is thread:
            raise RuntimeError(
                "A synchronous model server call cannot run on the client's own event loop thread; await "
                "`generate` there instead."
            )
        future: Future[str] = asyncio.run_coroutine_threadsafe(self._generate(prompt, params), loop)
        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise

    def close(self) -> None:
        """Stop using the background loop thread; the last client to close stops it. Later calls raise."""
        with self._lock:
            self._closed = True
            holds_loop, self._holds_loop = self._holds_loop, False
        if holds_loop:
            _release_loop()

    def __enter__(self) -> "ModelServerTextClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"The model server client for {self.model_server!r} is closed.")

    async def _generate(self, prompt: Prompt, params: Mapping[str, Any]) -> str:
        if not is_global_aiohttp_client_setup():
            set_global_aiohttp_client(
                cfg=GlobalAIOHTTPAsyncClientConfig.model_validate(self._server_client.global_config_dict)
            )
        body = NeMoGymResponseCreateParamsNonStreaming(input=prompt, **{**self._params, **params})
        response = await self._server_client.post(server_name=self.model_server, url_path=_RESPONSES_PATH, json=body)
        content = await response.read()
        await raise_for_status(response, content)
        reply = await get_response_json(response)
        output = reply.get("output") if isinstance(reply, Mapping) else None
        if not any(isinstance(item, Mapping) and item.get("type", "message") == "message" for item in output or []):
            status = reply.get("status") if isinstance(reply, Mapping) else None
            details = reply.get("incomplete_details") if isinstance(reply, Mapping) else None
            raise ValueError(
                f"Model server {self.model_server!r} replied without a message (status {status!r}, "
                f"incomplete_details {details!r})."
            )
        return final_text(reply)


def _load_server_client(model_server: str, registry_server: BaseServerConfig | None) -> ServerClient:
    if registry_server is None and not _has_injected_global_config_env():
        registry_server = BaseServerConfig(host="127.0.0.1", port=DEFAULT_HEAD_SERVER_PORT)
    try:
        return ServerClient.load_from_global_config(registry_server)
    except HeadServerUnreachableError as e:
        address = f"{registry_server.host}:{registry_server.port}" if registry_server else "the configured address"
        raise HeadServerUnreachableError(
            f"Could not reach the registry server at {address} to look up model server {model_server!r}. Start the "
            "servers with `gym env start --config <config>`, or pass "
            "`registry_server=BaseServerConfig(host=..., port=...)` with the `head_server` address of that run."
        ) from e


def _check_model_server_declared(server_client: ServerClient, model_server: str) -> None:
    config = server_client.global_config_dict
    entry = config.get(model_server)
    if isinstance(entry, DictConfig) and MODEL_SERVER_TYPE_KEY_NAME in entry:
        return
    declared = sorted(
        name for name, value in config.items() if isinstance(value, DictConfig) and MODEL_SERVER_TYPE_KEY_NAME in value
    )
    head = server_client.head_server_config
    raise ServerRefNotFoundError(
        f"Model server {model_server!r} is not declared in the config of the Gym deployment whose registry server is "
        f"at {head.host}:{head.port}. Its model servers: {', '.join(declared) or 'none'}."
    )


def _running_background_loop() -> asyncio.AbstractEventLoop | None:
    loop = _loop
    return loop if loop is not None and loop.is_running() else None


def _acquire_loop() -> None:
    global _loop, _loop_thread, _loop_users
    with _LOOP_LOCK:
        if _loop is None:
            loop = asyncio.new_event_loop()
            thread = threading.Thread(target=loop.run_forever, name="nemo-gym-model-server-text", daemon=True)
            thread.start()
            _loop, _loop_thread = loop, thread
        _loop_users += 1


def _release_loop() -> None:
    global _loop_users
    with _LOOP_LOCK:
        _loop_users -= 1
        if _loop_users > 0:
            return
    _stop_loop()


def _stop_loop() -> None:
    """Close Gym's HTTP client if this loop owns it, cancel what still runs on the loop, and stop its thread."""
    global _loop, _loop_thread, _loop_users
    with _LOOP_LOCK:
        loop, thread = _loop, _loop_thread
        _loop = _loop_thread = None
        _loop_users = 0
    if loop is None or thread is None:
        return

    async def finish() -> None:
        current = asyncio.current_task()
        pending = [task for task in asyncio.all_tasks() if task is not current]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if http_client._GLOBAL_AIOHTTP_CLIENT_LOOP is loop:
            await close_global_aiohttp_client()

    try:
        asyncio.run_coroutine_threadsafe(finish(), loop).result(timeout=10)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        if not thread.is_alive():
            loop.close()


# Registered after `nemo_gym.client.http_client`'s exit handler, so it runs first and closes the HTTP client on its loop.
atexit.register(_stop_loop)
