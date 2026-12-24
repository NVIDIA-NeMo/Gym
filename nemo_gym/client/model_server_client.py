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
"""`ModelServerClient`: call a model server of a running Gym deployment from a script."""

import asyncio
import atexit
import threading
from collections.abc import Coroutine, Mapping
from concurrent.futures import Future
from typing import Any, TypeVar

from omegaconf import DictConfig

import nemo_gym.client.http_client as http_client
from nemo_gym.client.http_client import (
    GlobalAIOHTTPAsyncClientConfig,
    _close_detached_clients,
    _detach_global_aiohttp_clients,
    close_global_aiohttp_client,
    get_response_json,
    raise_for_status,
    set_global_aiohttp_client,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig, HeadServerUnreachableError, ServerRefNotFoundError
from nemo_gym.config.global_config import DEFAULT_HEAD_SERVER_PORT, MODEL_SERVER_TYPE_KEY_NAME
from nemo_gym.core.responses_api_types import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseInput,
)
from nemo_gym.verifiers import final_text


Prompt = str | NeMoGymResponseInput

_T = TypeVar("_T")

_RESPONSES_PATH = "/v1/responses"

# One event loop thread serves the calls of every client in the process. Gym's HTTP client is process-wide and bound
# to the loop it was made on, so a loop per client, or `asyncio.run` per call, would close and rebuild it on every
# switch. `_loop_users` counts the clients that hold the loop; the last release stops it. A loop stops while
# `_LOOP_LOCK` is held, so a new loop cannot start and bind the HTTP client until the old loop has closed its own.
_LOOP_LOCK = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None
_loop_users = 0


class ModelServerClient:
    """Call a model server declared in a running Gym deployment from a script.

    For a script that is not a Gym server, such as a prompt optimizer, a data generator or a judge, so that its model
    calls go through Gym's model server as rollouts' calls do. Start the servers first (`gym env start`). A Gym server
    calls model servers through its own `server_client` instead.

    The client reads the deployment's config from its head server once, when it is built. `head_server` is that
    server's address, by default `127.0.0.1:11000`, the `head_server` default of `gym env start`. `**params` are
    Responses API request fields sent with every call, such as `temperature` or `max_output_tokens`; a call's own
    `**params` override them.

    - `responses` returns the model server's whole Responses API response, with its output items and usage.
    - `generate_text` returns only the reply text.
    - Calling the client itself is the synchronous form of `generate_text`, so the client can be passed where a
      library expects a `Callable[[str], str]`, such as GEPA's `reflection_lm`.
    - `openai_base_url` is the model server's OpenAI-compatible base URL, for a library that takes one instead.

    The methods work from any number of threads and event loops at once; a synchronous call made on a thread that
    runs an event loop blocks that loop until the reply arrives. Every call runs on one background event loop thread
    that the process's clients share, from a client's first call until it closes, so Gym's process-wide HTTP client
    stays on that loop. Call `close` (or use the client as a context manager) when done: the last client to close
    stops that thread, and it is stopped at interpreter exit otherwise.
    """

    def __init__(
        self,
        model_server: str,
        *,
        head_server: BaseServerConfig | None = None,
        server_client: ServerClient | None = None,
        **params: Any,
    ) -> None:
        """Look up `model_server` in the deployment's config.

        Raises `HeadServerUnreachableError` when the head server does not answer, `ServerRefNotFoundError` when the
        config declares no model server of that name, and a pydantic `ValidationError` when `params` are not Responses
        API request fields. Pass `server_client` to reuse a `ServerClient` you already have.
        """
        if server_client is None:
            server_client = _load_server_client(model_server, head_server)
        _check_model_server_declared(server_client, model_server)
        NeMoGymResponseCreateParamsNonStreaming(input="", **params)
        self.model_server = model_server
        self._server_client = server_client
        self._params = params
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    @property
    def openai_base_url(self) -> str:
        """The model server's base URL for an OpenAI-compatible client, ending in `/v1`.

        The model server serves `/v1/responses` and `/v1/chat/completions` under it and uses its own configured model
        and credentials, so the client's model name and API key are not used. Calls through it do not use this client's
        `**params` or background loop.
        """
        return self._server_client._resolve_base_url(self.model_server) + "/v1"

    async def responses(self, prompt: Prompt, /, **params: Any) -> NeMoGymResponse:
        """Send `prompt` (text, or Responses API input items) to the model server and return its whole response.

        Raises `aiohttp.ClientResponseError` when the model server answers with an error, and a pydantic
        `ValidationError` when `params` are not Responses API request fields or the reply is not a Responses API
        response.
        """
        return NeMoGymResponse.model_validate(await self._on_loop(self._post(prompt, params)))

    async def generate_text(self, prompt: Prompt, /, **params: Any) -> str:
        """Send `prompt` (text, or Responses API input items) to the model server and return the reply text.

        A reply cut off by `max_output_tokens` after some text returns that text. Raises `aiohttp.ClientResponseError`
        when the model server answers with an error, `ValueError` when its reply has no message, such as a reply cut off
        before any text, and a pydantic `ValidationError` when `params` are not Responses API request fields.
        """
        return await self._on_loop(self._text(prompt, params))

    def __call__(self, prompt: Prompt, /, **params: Any) -> str:
        """The synchronous form of `generate_text`."""
        loop = self._hold_loop()
        if _running_loop() is loop:
            raise RuntimeError("A synchronous model server call cannot run on the client's own event loop thread.")
        future: Future[str] = asyncio.run_coroutine_threadsafe(self._text(prompt, params), loop)
        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise

    def close(self) -> None:
        """Release the background loop thread; the last client to close stops it. Later calls raise.

        Calls of any client still running when the last client closes are cancelled.
        """
        with self._lock:
            if self._loop is not None and _running_loop() is self._loop:
                raise RuntimeError("A model server client cannot be closed from its own event loop thread.")
            loop, self._loop = self._loop, None
            self._closed = True
        if loop is not None:
            _release_loop(loop)

    def __enter__(self) -> "ModelServerClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _hold_loop(self) -> asyncio.AbstractEventLoop:
        """The background loop this client holds, acquired on its first call. Raises once the client is closed."""
        with self._lock:
            if self._closed:
                raise RuntimeError(f"The model server client for {self.model_server!r} is closed.")
            if self._loop is None or self._loop is not _loop:
                # The first call, or the loop this client held was stopped at interpreter exit.
                self._loop = _acquire_loop()
            return self._loop

    async def _on_loop(self, call: Coroutine[Any, Any, _T]) -> _T:
        """Await `call` on the background loop."""
        try:
            loop = self._hold_loop()
        except BaseException:
            call.close()
            raise
        if _running_loop() is loop:
            return await call
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(call, loop))

    async def _post(self, prompt: Prompt, params: Mapping[str, Any]) -> Any:
        _bind_http_client_to_running_loop(self._server_client)
        body = NeMoGymResponseCreateParamsNonStreaming(input=prompt, **{**self._params, **params})
        response = await self._server_client.post(server_name=self.model_server, url_path=_RESPONSES_PATH, json=body)
        content = await response.read()
        await raise_for_status(response, content)
        return await get_response_json(response)

    async def _text(self, prompt: Prompt, params: Mapping[str, Any]) -> str:
        reply = await self._post(prompt, params)
        output = reply.get("output") if isinstance(reply, Mapping) else None
        if not any(isinstance(item, Mapping) and item.get("type", "message") == "message" for item in output or []):
            status = reply.get("status") if isinstance(reply, Mapping) else None
            details = reply.get("incomplete_details") if isinstance(reply, Mapping) else None
            raise ValueError(
                f"Model server {self.model_server!r} replied without a message (status {status!r}, "
                f"incomplete_details {details!r})."
            )
        return final_text(reply)


def _load_server_client(model_server: str, head_server: BaseServerConfig | None) -> ServerClient:
    head_server = head_server or BaseServerConfig(host="127.0.0.1", port=DEFAULT_HEAD_SERVER_PORT)
    try:
        return ServerClient.load_from_global_config(head_server)
    except HeadServerUnreachableError as e:
        raise HeadServerUnreachableError(
            f"Could not reach the head server at {head_server.host}:{head_server.port} to look up model server "
            f"{model_server!r}. Start the servers with `gym env start --config <config>`, or pass "
            "`head_server=BaseServerConfig(host=..., port=...)` with the `head_server` address of that run."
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
        f"Model server {model_server!r} is not declared in the config of the Gym deployment whose head server is at "
        f"{head.host}:{head.port}. Its model servers: {', '.join(declared) or 'none'}."
    )


def _bind_http_client_to_running_loop(server_client: ServerClient) -> None:
    """Give the running loop Gym's HTTP client, built with the deployment's client settings.

    Gym's own rebinding on a loop change reads the settings from this process's config, which a script does not
    have, so it would fall back to the defaults.
    """
    running = asyncio.get_running_loop()
    owner = http_client._GLOBAL_AIOHTTP_CLIENT_LOOP
    if http_client.is_global_aiohttp_client_setup():
        if owner is running:
            return
        if owner is not None:
            _close_detached_clients(owner, _detach_global_aiohttp_clients())
        else:
            _detach_global_aiohttp_clients()
    set_global_aiohttp_client(cfg=GlobalAIOHTTPAsyncClientConfig.model_validate(server_client.global_config_dict))


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _acquire_loop() -> asyncio.AbstractEventLoop:
    """Hold the background loop, starting it first when it is not running."""
    global _loop, _loop_thread, _loop_users
    with _LOOP_LOCK:
        if _loop is None:
            loop = asyncio.new_event_loop()
            started = threading.Event()
            loop.call_soon(started.set)
            thread = threading.Thread(target=loop.run_forever, name="nemo-gym-model-server-client", daemon=True)
            thread.start()
            started.wait()
            _loop, _loop_thread = loop, thread
        _loop_users += 1
        return _loop


def _release_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Release a hold on `loop`, and stop it after the last one. A loop already stopped is left alone."""
    global _loop, _loop_thread, _loop_users
    with _LOOP_LOCK:
        if loop is not _loop:
            return
        _loop_users -= 1
        if _loop_users > 0:
            return
        thread = _loop_thread
        _loop = _loop_thread = None
        _shutdown_loop(loop, thread)


def _stop_loop() -> None:
    """Stop the background loop whoever still holds it, as at interpreter exit."""
    global _loop, _loop_thread, _loop_users
    with _LOOP_LOCK:
        loop, thread = _loop, _loop_thread
        _loop = _loop_thread = None
        _loop_users = 0
        if loop is not None:
            _shutdown_loop(loop, thread)


def _shutdown_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread | None) -> None:
    """Cancel what still runs on `loop`, close Gym's HTTP client if `loop` owns it, and stop the loop's thread."""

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
        if thread is not None:
            thread.join(timeout=10)
        if thread is None or not thread.is_alive():
            loop.close()


# Registered after `nemo_gym.client.http_client`'s exit handler, so it runs first and closes the HTTP client on its loop.
atexit.register(_stop_loop)
