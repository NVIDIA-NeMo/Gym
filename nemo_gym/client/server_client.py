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
"""`ServerClient`, which finds Gym servers through the head server and calls them, and server URLs."""

import json
import logging
from importlib import import_module
from os import getenv
from typing import Any, Literal, Optional, Union, Unpack
from urllib.parse import urlsplit

import requests
from aiohttp import (
    ClientResponse,
    ClientResponseError,
    RequestInfo,
)
from aiohttp.client import _RequestOptions
from multidict import CIMultiDict, CIMultiDictProxy
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, PrivateAttr
from requests.exceptions import ConnectionError

from nemo_gym.client.http_client import (
    GlobalAIOHTTPAsyncClientConfig,
    is_global_aiohttp_client_setup,
    request,
    set_global_aiohttp_client,
)
from nemo_gym.config.config_types import (
    ROLLOUT_PATH_PREFIX,
    BaseServerConfig,
    HeadServerUnreachableError,
)
from nemo_gym.config.global_config import (
    HEAD_SERVER_KEY_NAME,
    NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME,
    OBSERVABILITY_ENABLED_KEY_NAME,
    get_first_server_config_dict,
    get_global_config_dict,
)
from nemo_gym.core.correlation import TRACEPARENT_PATTERN, CorrelationContext, encode
from nemo_gym.core.episode_context import (
    CALLER_SERVER_HEADER,
    VERIFIER_INVOCATION_HEADER,
    current_rollout_id,
    current_verifier_invocation_id,
    maybe_rollout_id_from_run_body,
    note_verifier_model_request,
)
from nemo_gym.core.model_call_sampling import (
    current_model_sampling_segment,
    model_sampling_path_segment,
    parse_generation_path,
    with_model_sampling_segment,
)
from nemo_gym.core.run_token import RUN_TOKEN_HEADER, read_run_token_file, run_token
from nemo_gym.server_runtime._checkpoint.settings import checkpoint_settings
from nemo_gym.telemetry.setup import is_trace_exporter_active
from nemo_gym.utils.http_deadline import get_within_deadline
from nemo_gym.utils.server_process import (
    _has_injected_global_config_env,
)


logger = logging.getLogger(__name__)


NEMO_GYM_MODEL_SERVER_NAME_ENV_VAR_NAME = "NEMO_GYM_MODEL_SERVER_NAME"


NEMO_GYM_MODEL_SERVER_BASE_URL_ENV_VAR_NAME = "NEMO_GYM_MODEL_SERVER_BASE_URL"


ServerStatus = Union[Literal["success"], Literal["connection_error"], Literal["timeout"], Literal["unknown_error"]]


def _connectable_client_host(host: str) -> str:
    """Return a connectable client host for a server bind address."""

    if host == "0.0.0.0":
        return "127.0.0.1"
    if host in {"::", "[::]"}:
        return "[::1]"
    return host


def _forget_run_token(response: ClientResponse) -> None:
    """Drop the run's token from the request details that ``response``, and each redirect before it, keeps.

    aiohttp copies those details into the error that its ``raise_for_status()`` or ``json()`` raises, whose repr shows
    the headers, and an error can reach a log or a model. ``nemo_gym.client.raise_for_status`` drops the token from
    its error too, but a caller may call aiohttp's own method.
    """
    for kept in (*response.history, response):
        info = kept.request_info
        if RUN_TOKEN_HEADER in info.headers:
            headers = CIMultiDict(info.headers)
            del headers[RUN_TOKEN_HEADER]
            kept._request_info = RequestInfo(info.url, info.method, CIMultiDictProxy(headers), info.real_url)
            # aiohttp computes request_info once and keeps it (reify), so the value read above goes too.
            getattr(kept, "_cache", {}).pop("request_info", None)


class ServerClient(BaseModel):
    head_server_config: BaseServerConfig

    global_config_dict: DictConfig

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Resolved base URLs, cached by server name.
    _server_base_urls: dict[str, str] = PrivateAttr(default_factory=dict)
    _checkpoint_enabled: Optional[bool] = PrivateAttr(default=None)
    # The token of the run whose head server this client loaded its config from, read from the file its launcher wrote
    # (`load_from_global_config`). It stays with this client: a client of another run, or one built after this run
    # restarted, reads its own. A token set in NEMO_GYM_RUN_TOKEN takes precedence.
    _head_server_run_token: str | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        # Validate the ``checkpoint:`` block once, when the client is built at startup, rather than on every request.
        self.checkpoint_enabled()

    def checkpoint_enabled(self) -> bool:
        """Return whether the global ``checkpoint:`` block enables partial-rollout checkpointing."""
        if self._checkpoint_enabled is None:
            self._checkpoint_enabled = checkpoint_settings(self.global_config_dict) is not None
        return self._checkpoint_enabled

    @staticmethod
    def _client_host(host: str) -> str:
        """Return a connectable host for a server bind address.

        Wildcard addresses are valid for binding a server but are not valid
        advertised client targets. In particular, proxy-aware HTTP clients can
        route ``0.0.0.0`` through an external proxy instead of reaching the
        local server.
        """
        return _connectable_client_host(host)

    def assistant_message_header(self, model_server_name: str) -> bytes | None:
        """Read the optional header property of harnesses using this model server.

        The property lives on the harness package so model workers need not import
        an agent's app or install its runtime dependencies.
        """
        headers = set()
        for instance in self.global_config_dict.values():
            if not isinstance(instance, (dict, DictConfig)):
                continue
            for harness, config in instance.get("responses_api_agents", {}).items():
                model = config.get("model_server") or {}
                if model.get("name") != model_server_name or model.get("type") != "responses_api_models":
                    continue
                package = import_module(f"responses_api_agents.{harness}")
                header = getattr(package, "_assistant_message_header", None)
                if header is not None:
                    headers.add(header.lower())
        if len(headers) > 1:
            raise ValueError(f"Harnesses using model server {model_server_name!r} declare different assistant headers")
        return next(iter(headers), None)

    @classmethod
    def load_head_server_config(cls) -> BaseServerConfig:
        global_config_dict = get_global_config_dict()
        server_config_dict = global_config_dict[HEAD_SERVER_KEY_NAME]
        config = BaseServerConfig.model_validate(server_config_dict)
        return config

    @classmethod
    def load_from_global_config(cls, head_server_config: Optional[BaseServerConfig] = None) -> "ServerClient":
        """Build a client from the fully resolved global config.

        Gym-launched server processes reuse the config injected by their parent.
        Other processes fetch the config from the head server.
        """
        if head_server_config is None:
            head_server_config = cls.load_head_server_config()

        if _has_injected_global_config_env():
            return cls(
                head_server_config=head_server_config,
                global_config_dict=get_global_config_dict(),
            )

        # It's critical we use requests here instead of the global httpx client since a FastAPI server may be run downstream of this function call.
        head_server_host = _connectable_client_host(head_server_config.host)
        head_server_url = f"http://{head_server_host}:{head_server_config.port}"
        try:
            response = requests.get(
                f"{head_server_url}/global_config_dict_yaml",
            )
        except ConnectionError as e:
            # requests' ConnectionError also covers proxy and name-resolution failures; keep the real reason
            # (with its traceback) for --verbose, since the ConfigError below is printed without its cause.
            logger.debug(
                "Could not fetch the global config from the head server at %s", head_server_url, exc_info=True
            )
            # A ConfigError so the CLI prints just this message (no traceback); the cause stays chained.
            raise HeadServerUnreachableError(
                f"Could not connect to the head server at {head_server_url}. Is the head server running? "
                "Start it with: `gym env start`. If it is already running on a different host or port, pass "
                "`++head_server.host=<host>` / `++head_server.port=<port>` so this command can find it."
            ) from e

        global_config_dict_yaml = response.content.decode()
        global_config_dict = OmegaConf.create(json.loads(global_config_dict_yaml))

        client = cls(head_server_config=head_server_config, global_config_dict=global_config_dict)
        # The launcher did not start this process, so its environment holds no run token unless the user set one. The
        # launcher keeps the token in a file that only its user can read on its host (nemo_gym.core.run_token).
        if run_token() is None:
            client._head_server_run_token = read_run_token_file(head_server_host, head_server_config.port)
        return client

    async def request(
        self,
        server_name: str,
        url_path: str,
        method: str,
        *,
        send_run_token: bool = True,
        _control: bool = False,
        _resend_after_disconnect: bool = True,
        **kwargs: Unpack[_RequestOptions],
    ) -> ClientResponse:
        """Call another server. ``_control`` sends the call over the reserved control pool.

        The call carries the run's token, which a server can require on its orchestration routes
        (``nemo_gym.core.run_token``). ``send_run_token=False`` leaves it out: pass it for a call whose path this
        server did not choose, such as a tool call a model selected, so that the call reaches no route that requires
        the token.
        """
        model_server_name = getenv(NEMO_GYM_MODEL_SERVER_NAME_ENV_VAR_NAME)
        model_server_base_url = getenv(NEMO_GYM_MODEL_SERVER_BASE_URL_ENV_VAR_NAME)
        model_base_prefix = ""
        if model_server_base_url and server_name == model_server_name:
            # Subprocess agents do not inherit the current rollout context.
            # The launcher provides a model URL that already contains the rollout prefix.
            # Use that URL instead of rebuilding it from global server configuration.
            base_url = model_server_base_url.rstrip("/")
            base_path = urlsplit(base_url).path
            if base_path.startswith(f"/{ROLLOUT_PATH_PREFIX}/"):
                model_base_prefix = base_path
        else:
            base_url = self._resolve_base_url(server_name)

        json_obj = kwargs.get("json")
        if "json" in kwargs:
            if isinstance(json_obj, BaseModel):
                json_obj = json_obj.model_dump(exclude_unset=True)
                kwargs["json"] = json_obj

        # Checkpointing needs every model and resources call attributed to its rollout attempt,
        # so it carries the rollout prefix even when observability is off.
        attribute_rollout = (
            self.global_config_dict.get(OBSERVABILITY_ENABLED_KEY_NAME, False) or self.checkpoint_enabled()
        )
        server_entry = self.global_config_dict.get(server_name)
        is_model_server = server_entry is not None and "responses_api_models" in server_entry
        if is_model_server:
            note_verifier_model_request(server_name)
        rollout_id = current_rollout_id()
        if attribute_rollout and server_entry is not None and "resources_servers" in server_entry:
            if url_path == "/verify":
                rollout_id = rollout_id or maybe_rollout_id_from_run_body(json_obj)
            if rollout_id is not None and not url_path.startswith(f"/{ROLLOUT_PATH_PREFIX}/"):
                url_path = f"{rollout_path_prefix(rollout_id)}{url_path}"

        if attribute_rollout and is_model_server:
            path = model_base_prefix + url_path.partition("?")[0]
            generation = parse_generation_path(path)
            if generation is not None:
                correlation, api_path = generation
                capture_key = correlation.capture_key
                if rollout_id is not None and path == api_path:
                    capture_key = rollout_id
                    url_path = f"{rollout_path_prefix(rollout_id)}{url_path}"
                    verifier_invocation_id = current_verifier_invocation_id()
                    if verifier_invocation_id is not None:
                        kwargs["headers"] = {
                            **(kwargs.get("headers") or {}),
                            VERIFIER_INVOCATION_HEADER: verifier_invocation_id,
                        }
                if capture_key is not None and (caller_server := getenv(NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME)):
                    kwargs["headers"] = {**(kwargs.get("headers") or {}), CALLER_SERVER_HEADER: caller_server}

        if server_entry is not None and (
            "responses_api_models" in server_entry or "responses_api_agents" in server_entry
        ):
            # A generation call made while handling a rollout carries its sampling segment, after any rollout prefix:
            # a model call, and a call to an agent (such as an agent's call to its own /v1/responses), whose model
            # calls then carry it too.
            url_path = with_model_sampling_segment(url_path, current_model_sampling_segment())

        token = (run_token() or self._head_server_run_token) if send_run_token else None
        if token is not None:
            # A server of the run may answer its orchestration routes only for callers that send the run's token.
            kwargs["headers"] = {**(kwargs.get("headers") or {}), RUN_TOKEN_HEADER: token}

        try:
            response = await request(
                method=method,
                url=f"{base_url}{url_path}",
                _internal=True,
                _server_name=server_name,
                _control=_control,
                # A /run starts an episode attempt, so with checkpointing it is never sent twice.
                # A dropped connection usually means the server's worker died mid-episode.
                # Sending it again would run the attempt a second time,
                # and the first run's sessions on other servers would never be released: the second run replies,
                # so the controller never retires the attempt.
                _resend_after_disconnect=_resend_after_disconnect
                and not (self.checkpoint_enabled() and url_path == "/run"),
                # Collection reads the whole /run reply, so a reply cut off mid-body counts as a failed attempt.
                _read_body=url_path == "/run",
                **kwargs,
            )
        except ClientResponseError as error:
            if token is not None:
                info = error.request_info
                headers = CIMultiDict(info.headers)
                headers.popall(RUN_TOKEN_HEADER, None)
                error.request_info = RequestInfo(info.url, info.method, CIMultiDictProxy(headers), info.real_url)
                for kept in error.history:
                    _forget_run_token(kept)
                error.args = (error.request_info, error.history)
            raise
        if token is not None and isinstance(response, ClientResponse):
            _forget_run_token(response)
        return response

    async def get(
        self,
        server_name: str,
        url_path: str,
        **kwargs: Unpack[_RequestOptions],
    ) -> ClientResponse:
        """
        Args:
            server_name: str
                The name of the server you are trying to call.
            url_path: str
                The URL path in the server you are trying to call e.g. "/v1/responses".

        """
        return await self.request(
            server_name=server_name,
            url_path=url_path,
            method="GET",
            **kwargs,
        )

    async def post(
        self,
        server_name: str,
        url_path: str,
        **kwargs: Unpack[_RequestOptions],
    ) -> ClientResponse:
        """
        Args:
            server_name: str
                The name of the server you are trying to call.
            url_path: str
                The URL path in the server you are trying to call e.g. "/v1/responses".

        """
        return await self.request(
            server_name=server_name,
            url_path=url_path,
            method="POST",
            **kwargs,
        )

    def poll_for_status(
        self, server_name: str, *, timeout_seconds: float = 5, total_deadline: bool = False
    ) -> ServerStatus:
        """Probe a server's base URL. By default `timeout_seconds` applies to each phase of the request, as with
        `requests`. With `total_deadline`, the poll ends at `timeout_seconds` in total, even for a peer that keeps
        sending the headers, and the body is not read."""
        if server_name == HEAD_SERVER_KEY_NAME:
            server_config_dict = self.global_config_dict[HEAD_SERVER_KEY_NAME]
        else:
            server_config_dict = get_first_server_config_dict(self.global_config_dict, server_name)

        try:
            # We don't check the status code since there may not be a route at /
            base_url = self._build_server_base_url(server_config_dict)
            if total_deadline:
                get_within_deadline(base_url, timeout_s=timeout_seconds, read_body=False)
            else:
                requests.get(base_url, timeout=timeout_seconds)
            return "success"
        except requests.exceptions.ConnectionError:
            return "connection_error"
        except (requests.exceptions.Timeout, TimeoutError):
            return "timeout"
        except Exception:
            return "unknown_error"

    def _resolve_base_url(self, server_name: str) -> str:
        cached = self._server_base_urls.get(server_name)
        if cached is not None:
            return cached
        server_config_dict = get_first_server_config_dict(self.global_config_dict, server_name)
        base_url = self._build_server_base_url(server_config_dict)
        self._server_base_urls[server_name] = base_url
        return base_url

    def _build_server_base_url(self, server_config_dict: OmegaConf) -> str:
        # Use the module helper so this method remains safe when borrowed by a
        # duck-typed or mocked ServerClient.
        host = _connectable_client_host(server_config_dict.host)
        return f"http://{host}:{server_config_dict.port}"


SESSION_ID_KEY = "session_id"


def get_server_url(server_name: str) -> str:
    global_config_dict = get_global_config_dict()

    model_server_config = get_first_server_config_dict(
        global_config_dict,
        server_name,
    )

    return f"http://{model_server_config['host']}:{model_server_config['port']}"


def rollout_path_prefix(
    rollout_id: Optional[str], *, token_capture: bool = False, agent_instance: str | None = None
) -> str:
    """Return the leading model-server path prefix for a rollout, if available."""
    if not rollout_id:
        return ""
    return encode(
        CorrelationContext(capture_key=rollout_id, token_capture=token_capture, agent_instance=agent_instance)
    )


def trace_context_path_segment() -> str:
    """Return ``/ng-trace/<traceparent>`` for the current span, or ``""`` while traces are off or no span is current.

    ``TraceContextPathMiddleware`` on the receiving Gym server turns it back into the header.
    """
    if not is_trace_exporter_active():
        return ""
    from nemo_gym.telemetry.contrib import inject_trace_context

    carrier: dict[str, str] = {}
    inject_trace_context(carrier)
    traceparent = carrier.get("traceparent", "")
    if not TRACEPARENT_PATTERN.fullmatch(traceparent):
        return ""
    return encode(CorrelationContext(trace_parent=traceparent))


def apply_rollout_prefix(
    base_url: str,
    rollout_id: Optional[str],
    *,
    token_capture: bool = False,
    agent_instance: str | None = None,
    trace_context: bool = True,
    model_sampling: Optional[str] = None,
) -> str:
    """Append the rollout prefix, the current span's trace context while traces export, and the model sampling
    segment to a model-server root URL.

    Every caller hands the result to a client Gym does not instrument (a harness in a sandbox, a
    third-party client library), which is why the trace context travels in the URL here; Gym's own
    clients send the ``traceparent`` header instead and use ``url_path_for_run``.

    The sampling segment is ``model_sampling`` when given, otherwise the current request's
    (``nemo_gym.core.model_call_sampling``) when ``trace_context`` is set. It precedes the trace segment, in the
    order ``nemo_gym.core.correlation`` reads.

    The span and the sampling named are the ones current when the URL is built, so pass
    ``trace_context=False`` for a URL that is built once and reused across rollouts (a cached
    client): otherwise every later rollout's calls would be parented to the first one's span and
    sampled with its values.
    """
    prefix = rollout_path_prefix(rollout_id, token_capture=token_capture, agent_instance=agent_instance)
    # An explicit segment always applies; the current request's only to a URL built for this rollout.
    current = current_model_sampling_segment() if trace_context else None
    prefix += model_sampling_path_segment(model_sampling if model_sampling is not None else current)
    if trace_context:
        prefix += trace_context_path_segment()
    if not prefix:
        return base_url
    return base_url.rstrip("/") + prefix


def setup_server_client(head_server_config: Optional[BaseServerConfig] = None) -> ServerClient:  # pragma: no cover
    server_client = ServerClient.load_from_global_config(head_server_config)

    # We set this rollout global aiohttp client to use the same max connections as the underlying head server global config.
    if not is_global_aiohttp_client_setup():
        set_global_aiohttp_client(cfg=GlobalAIOHTTPAsyncClientConfig.model_validate(server_client.global_config_dict))

    return server_client
