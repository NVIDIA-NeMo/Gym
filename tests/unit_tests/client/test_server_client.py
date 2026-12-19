# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Tests for `nemo_gym.client.server_client`."""

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import asyncio
import logging
import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlsplit

import orjson
from aiohttp import ClientResponse, ClientResponseError, web
from omegaconf import DictConfig, OmegaConf
from pytest import LogCaptureFixture, MonkeyPatch, mark, raises
from requests.exceptions import ProxyError

import nemo_gym.client.http_client
import nemo_gym.client.server_client
import nemo_gym.config.global_config
import nemo_gym.server_runtime.base_server
from nemo_gym.client.server_client import (
    NEMO_GYM_MODEL_SERVER_BASE_URL_ENV_VAR_NAME,
    NEMO_GYM_MODEL_SERVER_NAME_ENV_VAR_NAME,
    ConnectionError,
    ServerClient,
)
from nemo_gym.config.config_types import BaseServerConfig, ConfigError, HeadServerUnreachableError
from nemo_gym.config.global_config import (
    NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME,
)
from nemo_gym.core.episode_context import rollout_context
from nemo_gym.core.model_call_sampling import model_sampling_context
from nemo_gym.core.responses_api_types import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.core.run_token import RUN_TOKEN_DIR_ENV, RUN_TOKEN_ENV, RUN_TOKEN_HEADER, write_run_token_file


@mark.parametrize("header", [None, b"X-Other-Harness-Reply"])
def test_model_header_comes_from_its_harness_property(monkeypatch, header):
    import sys
    from types import ModuleType

    harness = ModuleType("responses_api_agents.test_header_harness")
    harness._assistant_message_header = header
    plain = ModuleType("responses_api_agents.test_plain_harness")
    monkeypatch.setitem(sys.modules, harness.__name__, harness)
    monkeypatch.setitem(sys.modules, plain.__name__, plain)
    client = ServerClient(
        head_server_config={"host": "localhost", "port": 0},
        global_config_dict=OmegaConf.create(
            {
                "first": {
                    "responses_api_agents": {
                        "test_header_harness": {
                            "model_server": {"type": "responses_api_models", "name": "first_model"},
                        }
                    }
                },
                "second": {
                    "responses_api_agents": {
                        "test_plain_harness": {
                            "model_server": {"type": "responses_api_models", "name": "second_model"},
                        }
                    }
                },
                "observability_enabled": True,
            }
        ),
    )
    assert client.assistant_message_header("first_model") == (header.lower() if header else None)
    assert client.assistant_message_header("second_model") is None
    assert client.assistant_message_header("unused_model") is None


def test_shared_model_rejects_conflicting_harness_headers(monkeypatch):
    import sys
    from types import ModuleType

    config = {}
    for index, header in enumerate((b"x-one-reply", b"x-two-reply")):
        name = f"test_header_{index}"
        harness = ModuleType(f"responses_api_agents.{name}")
        harness._assistant_message_header = header
        monkeypatch.setitem(sys.modules, harness.__name__, harness)
        config[name] = {
            "responses_api_agents": {
                name: {
                    "model_server": {"type": "responses_api_models", "name": "policy"},
                }
            }
        }
    client = ServerClient(
        head_server_config={"host": "localhost", "port": 0}, global_config_dict=OmegaConf.create(config)
    )
    with raises(ValueError, match="different assistant headers"):
        client.assistant_message_header("policy")


class TestServerClient:
    def test_ServerClient_load_head_server_config(self, monkeypatch: MonkeyPatch) -> None:
        global_config_dict = DictConfig(
            {
                "head_server": {
                    "host": "",
                    "port": 0,
                }
            }
        )
        get_global_config_dict_mock = MagicMock()
        get_global_config_dict_mock.return_value = global_config_dict
        monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", get_global_config_dict_mock)
        actual_config = ServerClient.load_head_server_config()
        assert actual_config.host == ""
        assert actual_config.port == 0

    def test_ServerClient_load_from_global_config(self, monkeypatch: MonkeyPatch) -> None:
        """Fetch the config from the head server when no config was injected."""
        global_config_dict = DictConfig(
            {
                "head_server": {
                    "host": "",
                    "port": 0,
                }
            }
        )
        get_global_config_dict_mock = MagicMock()
        get_global_config_dict_mock.return_value = global_config_dict
        monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", get_global_config_dict_mock)

        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", None)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)

        httpx_client_mock = MagicMock()
        httpx_response_mock = MagicMock()
        httpx_client_mock.return_value = httpx_response_mock
        httpx_response_mock.content = b'"a: 2"'
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", httpx_client_mock)

        actual_client = ServerClient.load_from_global_config()
        assert {"a": 2} == actual_client.global_config_dict

    def test_ServerClient_uses_loopback_for_wildcard_bind_hosts(self, monkeypatch: MonkeyPatch) -> None:
        global_config_dict = DictConfig(
            {
                "head_server": {
                    "host": "0.0.0.0",
                    "port": 11000,
                }
            }
        )
        monkeypatch.setattr(
            nemo_gym.client.server_client,
            "get_global_config_dict",
            MagicMock(return_value=global_config_dict),
        )
        response = MagicMock(content=b'"head_server: {}"')
        requests_get = MagicMock(return_value=response)
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", requests_get)

        client = ServerClient.load_from_global_config()

        requests_get.assert_called_once_with("http://127.0.0.1:11000/global_config_dict_yaml")
        assert client._build_server_base_url(DictConfig({"host": "0.0.0.0", "port": 11000})) == (
            "http://127.0.0.1:11000"
        )
        assert client._build_server_base_url(DictConfig({"host": "::", "port": 11000})) == ("http://[::1]:11000")

    def test_ServerClient_load_from_global_config_fetches_when_config_was_not_injected(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """Do not treat an unrelated process-local config as the server config."""
        global_config_dict = DictConfig(
            {
                "head_server": {"host": "", "port": 0},
                "my_server": {"a": {"b": {"host": "x", "port": 1}}},
            }
        )
        get_global_config_dict_mock = MagicMock(return_value=global_config_dict)
        monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", get_global_config_dict_mock)

        # `gym eval run --no-serve` initializes a partial local config.
        # It must still fetch the full config from the running head server.
        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", global_config_dict)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)

        response = MagicMock(content=b'"remote_server: {host: remote, port: 1234}"')
        get_mock = MagicMock(return_value=response)
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", get_mock)

        client = ServerClient.load_from_global_config()
        assert client.global_config_dict == {"remote_server": {"host": "remote", "port": 1234}}
        get_mock.assert_called_once()

    def test_ServerClient_load_from_global_config_fast_path_via_env(self, monkeypatch: MonkeyPatch) -> None:
        """Use the config injected into a Gym-launched server process."""
        global_config_dict = DictConfig({"head_server": {"host": "", "port": 0}})
        get_global_config_dict_mock = MagicMock(return_value=global_config_dict)
        monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", get_global_config_dict_mock)

        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", None)
        monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "head_server: {host: '', port: 0}")

        def boom(*args, **kwargs):
            raise AssertionError("requests.get should not be called on the fast path")

        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", boom)

        client = ServerClient.load_from_global_config()
        assert client.global_config_dict is global_config_dict

    def test_ServerClient_load_from_global_config_propogate_ConnectionError(self, monkeypatch: MonkeyPatch) -> None:
        global_config_dict = DictConfig(
            {
                "head_server": {
                    "host": "",
                    "port": 0,
                }
            }
        )
        get_global_config_dict_mock = MagicMock()
        get_global_config_dict_mock.return_value = global_config_dict
        monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", get_global_config_dict_mock)

        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", None)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)

        httpx_client_mock = MagicMock()
        httpx_client_mock.side_effect = ConnectionError
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", httpx_client_mock)

        with raises(ValueError):
            ServerClient.load_from_global_config()

    def _nothing_listening_on_the_head_server(self, monkeypatch: MonkeyPatch, host: str, port: int) -> ConnectionError:
        """Make `load_from_global_config` take the fetch path and have the head server refuse the connection."""
        global_config_dict = DictConfig({"head_server": {"host": host, "port": port}})
        monkeypatch.setattr(
            nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value=global_config_dict)
        )
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)

        refused = ConnectionError("[Errno 61] Connection refused")
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", MagicMock(side_effect=refused))
        return refused

    def test_ServerClient_load_from_global_config_unreachable_head_server_is_a_ConfigError(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # An unreachable head server is a user mistake (nothing started, or the wrong port), not a bug:
        # it must be a ConfigError so `exit_cleanly_on_config_error` prints the message instead of a
        # traceback (#2687), and still a ValueError for callers that already catch that.
        refused = self._nothing_listening_on_the_head_server(monkeypatch, host="127.0.0.1", port=11000)

        with raises(HeadServerUnreachableError) as exc_info:
            ServerClient.load_from_global_config()

        assert isinstance(exc_info.value, ConfigError)
        assert isinstance(exc_info.value, ValueError)
        # The low-level cause is not lost, just kept off the user-facing message.
        assert exc_info.value.__cause__ is refused

    def test_ServerClient_load_from_global_config_unreachable_head_server_message_is_actionable(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Same wording as `gym env status`: name the address that was tried, then the fix for each of
        # the two likely causes (nothing running -> `gym env start`; running elsewhere -> override).
        self._nothing_listening_on_the_head_server(monkeypatch, host="10.0.0.5", port=9500)

        with raises(HeadServerUnreachableError) as exc_info:
            ServerClient.load_from_global_config()

        message = str(exc_info.value)
        assert message.startswith("Could not connect to the head server at http://10.0.0.5:9500.")
        assert "Is the head server running? Start it with: `gym env start`." in message
        assert "`++head_server.host=<host>` / `++head_server.port=<port>`" in message

    def test_ServerClient_load_from_global_config_unreachable_head_server_logs_the_cause_at_debug(
        self, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
    ) -> None:
        # A proxy or name-resolution failure is also a requests ConnectionError, and the CLI prints the
        # ConfigError without its cause, so the real reason must still reach `--verbose` (DEBUG) output.
        self._nothing_listening_on_the_head_server(monkeypatch, host="127.0.0.1", port=11000)
        proxy_error = ProxyError("Tunnel connection failed: 407 Proxy Authentication Required")
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", MagicMock(side_effect=proxy_error))

        with (
            caplog.at_level(logging.DEBUG, logger="nemo_gym.client.server_client"),
            raises(HeadServerUnreachableError),
        ):
            ServerClient.load_from_global_config()

        (record,) = [record for record in caplog.records if record.name == "nemo_gym.client.server_client"]
        assert record.levelno == logging.DEBUG
        assert "http://127.0.0.1:11000" in record.getMessage()
        assert record.exc_info[1] is proxy_error

    async def test_ServerClient_get_post_sanity(self, monkeypatch: MonkeyPatch) -> None:
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="abcdef", port=12345),
            global_config_dict=DictConfig(
                {
                    "my_server": {
                        "a": {
                            "b": {
                                "host": "xyz",
                                "port": 54321,
                            }
                        }
                    }
                }
            ),
        )

        httpx_client_mock = MagicMock()
        httpx_client_request_mock = AsyncMock()
        httpx_client_request_mock.return_value = "my mock response"
        httpx_client_mock.return_value.request = httpx_client_request_mock
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", httpx_client_mock)

        actual_response = await server_client.get(
            server_name="my_server",
            url_path="blah blah",
        )
        assert "my mock response" == actual_response

        actual_response = await server_client.post(
            server_name="my_server",
            url_path="blah blah",
        )
        assert "my mock response" == actual_response

    async def test_ServerClient_preserves_external_capture_url(self, monkeypatch: MonkeyPatch) -> None:
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="head", port=12345),
            global_config_dict=DictConfig(
                {"policy_model": {"responses_api_models": {"vllm_model": {"host": "plain-host", "port": 54321}}}}
            ),
        )
        monkeypatch.setenv(NEMO_GYM_MODEL_SERVER_NAME_ENV_VAR_NAME, "policy_model")
        monkeypatch.setenv(
            NEMO_GYM_MODEL_SERVER_BASE_URL_ENV_VAR_NAME,
            "http://model/ng-rollout/rollout-1/training-token-capture",
        )

        request_mock = AsyncMock(return_value="response")
        client_mock = MagicMock()
        client_mock.return_value.request = request_mock
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", client_mock)

        response = await server_client.post(
            server_name="policy_model",
            url_path="/v1/chat/completions",
            headers={"x-existing": "value"},
        )

        assert response == "response"
        request_mock.assert_awaited_once_with(
            method="POST",
            url="http://model/ng-rollout/rollout-1/training-token-capture/v1/chat/completions",
            headers={"x-existing": "value"},
        )

    @mark.parametrize(
        "server_name, url_path, observability, sent_path",
        [
            ("policy_model", "/v1/responses", False, "/ng-sampling/SEG/v1/responses"),
            (
                "policy_model",
                "/v1/chat/completions?x=1",
                True,
                "/ng-rollout/4-2/ng-sampling/SEG/v1/chat/completions?x=1",
            ),
            (
                "policy_model",
                "/ng-rollout/4-2/ng-sampling/OWN/v1/responses",
                True,
                "/ng-rollout/4-2/ng-sampling/OWN/v1/responses",
            ),
            # An agent's generation route carries it too: an agent's call to its own /v1/responses keeps the run's
            # values, so the model calls it makes carry them. Other routes and other servers do not.
            ("agent", "/v1/responses", False, "/ng-sampling/SEG/v1/responses"),
            ("agent", "/run", False, "/run"),
            ("policy_model", "/v1/embeddings", False, "/v1/embeddings"),
            ("resources", "/verify", False, "/verify"),
        ],
    )
    async def test_ServerClient_gives_model_calls_the_current_sampling_segment(
        self, monkeypatch: MonkeyPatch, server_name: str, url_path: str, observability: bool, sent_path: str
    ) -> None:
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="head", port=11000),
            global_config_dict=DictConfig(
                {
                    "observability_enabled": observability,
                    "policy_model": {"responses_api_models": {"vllm_model": {"host": "model", "port": 1}}},
                    "resources": {"resources_servers": {"judge": {"host": "resources", "port": 2}}},
                    "agent": {"responses_api_agents": {"simple_agent": {"host": "agent", "port": 3}}},
                }
            ),
        )
        request_mock = AsyncMock(return_value="ok")
        monkeypatch.setattr(
            nemo_gym.client.http_client, "get_global_aiohttp_client", lambda: MagicMock(request=request_mock)
        )

        with rollout_context("4-2"), model_sampling_context("SEG"):
            await server_client.post(server_name=server_name, url_path=url_path)
        # Without a segment in the context, nothing is added.
        await server_client.post(server_name=server_name, url_path="/v1/responses")

        first, second = request_mock.await_args_list
        sent = urlsplit(first.kwargs["url"])
        assert sent.path + (f"?{sent.query}" if sent.query else "") == sent_path
        assert "/ng-sampling/" not in second.kwargs["url"]

    async def test_ServerClient_request_uses_base_url_table(self, monkeypatch: MonkeyPatch) -> None:
        """Resolve each server's base URL once."""
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="head", port=11000),
            global_config_dict=DictConfig({"my_server": {"a": {"b": {"host": "xyz", "port": 54321}}}}),
        )

        httpx_client_mock = MagicMock()
        httpx_client_request_mock = AsyncMock()
        httpx_client_request_mock.return_value = "ok"
        httpx_client_mock.return_value.request = httpx_client_request_mock
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", httpx_client_mock)

        await server_client.post(server_name="my_server", url_path="/x")
        assert server_client._server_base_urls == {"my_server": "http://xyz:54321"}

        def boom(*_args, **_kwargs):
            raise AssertionError("get_first_server_config_dict should not be called once the URL is cached")

        monkeypatch.setattr(nemo_gym.client.server_client, "get_first_server_config_dict", boom)

        await server_client.post(server_name="my_server", url_path="/y")
        await server_client.get(server_name="my_server", url_path="/z")

        assert httpx_client_request_mock.call_count == 3
        for call in httpx_client_request_mock.call_args_list:
            assert call.kwargs["url"].startswith("http://xyz:54321")

    @mark.parametrize(
        "url_path, bound, reads_body",
        [("/run", {"_max_num_tries": 2}, True), ("/run", {}, False), ("/v1/responses", {"_max_num_tries": 2}, False)],
    )
    async def test_ServerClient_reads_run_reply_inside_request(
        self, monkeypatch: MonkeyPatch, url_path: str, bound: dict, reads_body: bool
    ) -> None:
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="abcdef", port=12345),
            global_config_dict=DictConfig({"my_server": {"a": {"b": {"host": "xyz", "port": 54321}}}}),
        )
        response = MagicMock(read=AsyncMock())
        client = MagicMock(request=AsyncMock(return_value=response))
        monkeypatch.setattr(nemo_gym.client.http_client, "get_global_aiohttp_client", lambda: client)

        assert await server_client.post(server_name="my_server", url_path=url_path, json={}, **bound) is response
        assert response.read.await_count == int(reads_body)

    async def test_ServerClient_post_encodes_replayed_output_logprobs(self, monkeypatch: MonkeyPatch) -> None:
        """A request body that replays assistant output with logprobs is sent as JSON with the logprobs intact."""
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="head", port=11000),
            global_config_dict=DictConfig({"my_server": {"a": {"b": {"host": "xyz", "port": 54321}}}}),
        )
        aiohttp_client_mock = MagicMock()
        aiohttp_client_request_mock = AsyncMock(return_value="ok")
        aiohttp_client_mock.return_value.request = aiohttp_client_request_mock
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", aiohttp_client_mock)

        logprobs = [{"token": "a", "bytes": [97], "logprob": -0.5, "top_logprobs": []}]
        assistant_message = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "a", "annotations": [], "logprobs": logprobs}],
        }
        body = NeMoGymResponseCreateParamsNonStreaming.model_validate({"input": [assistant_message]})

        await server_client.post(server_name="my_server", url_path="/v1/responses", json=body)

        sent = orjson.loads(aiohttp_client_request_mock.call_args.kwargs["data"])
        assert sent["input"][0]["content"][0]["logprobs"] == logprobs

    async def test_every_call_to_another_server_carries_the_runs_token(self, monkeypatch: MonkeyPatch) -> None:
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="head", port=11000),
            global_config_dict=DictConfig({"my_server": {"a": {"b": {"host": "xyz", "port": 54321}}}}),
        )
        request_mock = AsyncMock(return_value="ok")
        monkeypatch.setattr(
            "nemo_gym.client.http_client.get_global_aiohttp_client",
            MagicMock(return_value=MagicMock(request=request_mock)),
        )

        monkeypatch.setenv(RUN_TOKEN_ENV, "the-token")
        await server_client.post(server_name="my_server", url_path="/verify", json={}, headers={"x-existing": "value"})
        await server_client.get(server_name="my_server", url_path="/reverify_mode")
        monkeypatch.delenv(RUN_TOKEN_ENV)
        await server_client.post(server_name="my_server", url_path="/verify", json={})

        with_token, get_with_token, without_token = request_mock.await_args_list
        assert with_token.kwargs["headers"] == {"x-existing": "value", RUN_TOKEN_HEADER: "the-token"}
        assert get_with_token.kwargs["headers"] == {RUN_TOKEN_HEADER: "the-token"}
        # Outside a run there is nothing to send.
        assert RUN_TOKEN_HEADER not in (without_token.kwargs.get("headers") or {})

    async def test_a_call_whose_path_this_server_did_not_choose_goes_without_the_runs_token(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """A tool call a model selected can name any path, /verify among them, so it goes without the run's token."""
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="head", port=11000),
            global_config_dict=DictConfig({"remote_server": {"a": {"b": {"host": "xyz", "port": 54321}}}}),
        )
        monkeypatch.setenv(RUN_TOKEN_ENV, "the-token")

        assert await sent_run_token(server_client, monkeypatch) == "the-token"
        assert await sent_run_token(server_client, monkeypatch, send_run_token=False) is None

    def test_an_error_raised_for_a_reply_never_carries_the_runs_token(self, monkeypatch: MonkeyPatch) -> None:
        """A caller may raise for the status with aiohttp's own method, whose error keeps the request's headers and
        shows them in its repr, and an error can reach a log or a model."""
        for name in ("_GLOBAL_AIOHTTP_CLIENT", "_GLOBAL_AIOHTTP_CLIENT_LOOP", "_GLOBAL_AIOHTTP_CONTROL_CLIENT"):
            monkeypatch.setattr(f"nemo_gym.client.http_client.{name}", None)
        monkeypatch.setenv(RUN_TOKEN_ENV, "the-token")
        received: list[str | None] = []

        async def refuse(request: web.Request) -> web.Response:
            received.append(request.headers.get(RUN_TOKEN_HEADER))
            return web.Response(status=500, text="refused")

        async def move(request: web.Request) -> web.Response:
            raise web.HTTPFound("/gone")

        async def gone(request: web.Request) -> web.Response:
            return web.Response(status=410, text="gone")

        async def call() -> list[tuple[ClientResponse, ClientResponseError]]:
            app = web.Application()
            app.router.add_post("/verify", refuse)
            app.router.add_post("/moved", move)
            app.router.add_route("*", "/gone", gone)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            server_client = ServerClient(
                head_server_config=BaseServerConfig(host="head", port=11000),
                global_config_dict=DictConfig(
                    {"remote_server": {"a": {"b": {"host": "127.0.0.1", "port": runner.addresses[0][1]}}}}
                ),
            )
            replies = []
            try:
                for path in ("/verify", "/moved"):
                    response = await server_client.post(server_name="remote_server", url_path=path, json={})
                    with raises(ClientResponseError) as raised:
                        response.raise_for_status()
                    replies.append((response, raised.value))
                return replies
            finally:
                await runner.cleanup()

        try:
            replies = asyncio.run(call())
        finally:
            nemo_gym.client.http_client.global_aiohttp_client_exit()

        assert received == ["the-token"]
        # The second call was redirected, so its reply keeps the first request too.
        assert [len(response.history) for response, _ in replies] == [0, 1]
        for response, error in replies:
            assert all(RUN_TOKEN_HEADER not in kept.request_info.headers for kept in (*response.history, response))
            assert RUN_TOKEN_HEADER not in error.request_info.headers
            assert "the-token" not in repr(error)

    def test_a_redirect_loop_error_never_carries_the_runs_token(self, monkeypatch: MonkeyPatch) -> None:
        from aiohttp import TooManyRedirects

        for name in ("_GLOBAL_AIOHTTP_CLIENT", "_GLOBAL_AIOHTTP_CLIENT_LOOP", "_GLOBAL_AIOHTTP_CONTROL_CLIENT"):
            monkeypatch.setattr(f"nemo_gym.client.http_client.{name}", None)
        monkeypatch.setenv(RUN_TOKEN_ENV, "the-token")
        received = []

        async def loop(request: web.Request) -> web.Response:
            received.append(request.headers.get(RUN_TOKEN_HEADER))
            raise web.HTTPFound("/loop")

        async def call():
            app = web.Application()
            app.router.add_route("*", "/loop", loop)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            client = ServerClient(
                head_server_config=BaseServerConfig(host="head", port=11000),
                global_config_dict=DictConfig(
                    {"remote_server": {"a": {"b": {"host": "127.0.0.1", "port": runner.addresses[0][1]}}}}
                ),
            )
            try:
                with raises(TooManyRedirects) as raised:
                    await client.post(
                        server_name="remote_server",
                        url_path="/loop",
                        json={},
                        _resend_after_disconnect=False,
                        max_redirects=2,
                    )
                return raised.value
            finally:
                await runner.cleanup()

        try:
            error = asyncio.run(call())
        finally:
            nemo_gym.client.http_client.global_aiohttp_client_exit()

        assert received and all(token == "the-token" for token in received)
        assert error.history
        assert RUN_TOKEN_HEADER not in error.request_info.headers
        assert all(RUN_TOKEN_HEADER not in kept.request_info.headers for kept in error.history)
        assert error.args == (error.request_info, error.history)
        assert "the-token" not in repr(error)
        assert "the-token" not in repr(error.args)

    async def test_a_process_the_launcher_did_not_start_reads_the_runs_token_from_its_file(
        self, monkeypatch: MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv(RUN_TOKEN_DIR_ENV, str(tmp_path))
        monkeypatch.delenv(RUN_TOKEN_ENV, raising=False)
        # The launcher binds every address; a client of this host reaches it on loopback.
        write_run_token_file("127.0.0.1", 11000, "the-token")
        global_config_dict = DictConfig({"head_server": {"host": "0.0.0.0", "port": 11000}})
        monkeypatch.setattr(
            nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value=global_config_dict)
        )
        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", global_config_dict)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
        _serve_head_server_config(monkeypatch)

        client = ServerClient.load_from_global_config()

        assert await sent_run_token(client, monkeypatch) == "the-token"
        # The token stays with the client: the process's environment is left as it was.
        assert RUN_TOKEN_ENV not in os.environ
        # A token set in the environment wins over the file.
        monkeypatch.setenv(RUN_TOKEN_ENV, "set-by-the-user")
        assert await sent_run_token(client, monkeypatch) == "set-by-the-user"
        assert await sent_run_token(ServerClient.load_from_global_config(), monkeypatch) == "set-by-the-user"

    async def test_clients_of_two_runs_in_one_process_each_send_their_own_runs_token(
        self, monkeypatch: MonkeyPatch, tmp_path
    ) -> None:
        """A process may hold clients of several runs, such as a collection that reaches two deployments, and build a
        client again after a run restarted with a new token: each client sends the token of the run whose head server
        it loaded its config from."""
        monkeypatch.setenv(RUN_TOKEN_DIR_ENV, str(tmp_path))
        monkeypatch.delenv(RUN_TOKEN_ENV, raising=False)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
        write_run_token_file("127.0.0.1", 11000, "run-a-token")
        write_run_token_file("127.0.0.1", 12000, "run-b-token")
        _serve_head_server_config(monkeypatch)

        def client_of(port: int) -> ServerClient:
            return ServerClient.load_from_global_config(BaseServerConfig(host="127.0.0.1", port=port))

        run_a, run_b = client_of(11000), client_of(12000)

        assert await sent_run_token(run_a, monkeypatch) == "run-a-token"
        assert await sent_run_token(run_b, monkeypatch) == "run-b-token"
        assert await sent_run_token(run_a, monkeypatch, send_run_token=False) is None
        assert RUN_TOKEN_ENV not in os.environ
        # Run A restarts at its address with a new token: a client built now reads it, and run B's keeps its own.
        write_run_token_file("127.0.0.1", 11000, "run-a-restarted")
        assert await sent_run_token(client_of(11000), monkeypatch) == "run-a-restarted"
        assert await sent_run_token(run_b, monkeypatch) == "run-b-token"
        # A token set in the environment still takes precedence over every file.
        monkeypatch.setenv(RUN_TOKEN_ENV, "set-by-the-user")
        assert await sent_run_token(run_a, monkeypatch) == "set-by-the-user"
        assert await sent_run_token(run_b, monkeypatch) == "set-by-the-user"

    async def test_a_head_server_without_a_token_file_gives_no_token(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        monkeypatch.setenv(RUN_TOKEN_DIR_ENV, str(tmp_path))
        monkeypatch.delenv(RUN_TOKEN_ENV, raising=False)
        write_run_token_file("127.0.0.1", 11000, "another-run")
        global_config_dict = DictConfig({"head_server": {"host": "10.0.0.5", "port": 11000}})
        monkeypatch.setattr(
            nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value=global_config_dict)
        )
        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", global_config_dict)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
        _serve_head_server_config(monkeypatch)

        client = ServerClient.load_from_global_config()

        assert await sent_run_token(client, monkeypatch) is None
        assert RUN_TOKEN_ENV not in os.environ

    async def test_a_process_the_launcher_started_takes_its_token_from_its_environment_alone(
        self, monkeypatch: MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv(RUN_TOKEN_DIR_ENV, str(tmp_path))
        monkeypatch.delenv(RUN_TOKEN_ENV, raising=False)
        write_run_token_file("127.0.0.1", 0, "a-file-it-does-not-read")
        global_config_dict = DictConfig(
            {"head_server": {"host": "127.0.0.1", "port": 0}, "remote_server": {"a": {"b": {"host": "r", "port": 1}}}}
        )
        monkeypatch.setattr(
            nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value=global_config_dict)
        )
        monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "head_server: {host: 127.0.0.1, port: 0}")

        client = ServerClient.load_from_global_config()

        assert await sent_run_token(client, monkeypatch) is None
        assert RUN_TOKEN_ENV not in os.environ


def _serve_head_server_config(monkeypatch: MonkeyPatch) -> None:
    """Answer the global config fetch of `ServerClient.load_from_global_config` with a config naming one server."""
    response = MagicMock(content=b'"remote_server: {a: {b: {host: remote, port: 1234}}}"')
    monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", MagicMock(return_value=response))


async def sent_run_token(
    client: ServerClient, monkeypatch: MonkeyPatch, *, server_name: str = "remote_server", **kwargs: Any
) -> str | None:
    """The run's token that ``client``'s next call to ``server_name`` sends, or None when it sends none."""
    request_mock = AsyncMock(return_value="ok")
    monkeypatch.setattr(
        "nemo_gym.client.http_client.get_global_aiohttp_client",
        MagicMock(return_value=MagicMock(request=request_mock)),
    )
    await client.post(server_name=server_name, url_path="/verify", json={}, **kwargs)
    return (request_mock.await_args.kwargs.get("headers") or {}).get(RUN_TOKEN_HEADER)


class TestPollForStatus:
    def _client(self, monkeypatch: MonkeyPatch) -> MagicMock:
        monkeypatch.setattr(nemo_gym.client.server_client, "get_first_server_config_dict", MagicMock())
        client = MagicMock()
        client._build_server_base_url.return_value = "http://localhost:1"
        return client

    def test_by_default_the_request_keeps_its_per_phase_timeout(self, monkeypatch: MonkeyPatch) -> None:
        client = self._client(monkeypatch)
        requests_get = MagicMock()
        within_deadline = MagicMock()
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", requests_get)
        monkeypatch.setattr(nemo_gym.client.server_client, "get_within_deadline", within_deadline)

        assert ServerClient.poll_for_status(client, "s", timeout_seconds=7) == "success"

        requests_get.assert_called_once_with("http://localhost:1", timeout=7)
        within_deadline.assert_not_called()

    def test_with_a_total_deadline_the_poll_ends_at_it(self, monkeypatch: MonkeyPatch) -> None:
        client = self._client(monkeypatch)
        requests_get = MagicMock()
        within_deadline = MagicMock(side_effect=TimeoutError("late"))
        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", requests_get)
        monkeypatch.setattr(nemo_gym.client.server_client, "get_within_deadline", within_deadline)

        assert ServerClient.poll_for_status(client, "s", timeout_seconds=7, total_deadline=True) == "timeout"

        within_deadline.assert_called_once_with("http://localhost:1", timeout_s=7, read_body=False)
        requests_get.assert_not_called()
