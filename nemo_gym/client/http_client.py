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
"""The shared aiohttp clients every Gym process uses to call HTTP endpoints, and requests with retries."""

import asyncio
import atexit
import errno
import json
import socket
import time
from collections.abc import Callable
from contextlib import suppress
from traceback import print_exc
from typing import Any, NamedTuple, Optional, Type, Union, Unpack

import orjson
from aiohttp import (
    ClientConnectorError,
    ClientOSError,
    ClientResponse,
    ClientResponseError,
    ClientSession,
    ClientTimeout,
    ConnectionTimeoutError,
    DummyCookieJar,
    ServerDisconnectedError,
    UploadTracker,
)
from aiohttp.client import _RequestOptions
from multidict import CIMultiDict
from pydantic import BaseModel, Field

from nemo_gym.config.global_config import (
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    get_global_config_dict,
    maybe_get_global_config_dict,
)
from nemo_gym.core.episode_context import (
    current_rollout_id,
)
from nemo_gym.core.failure_kinds import (
    TRANSPORT_LOCAL_RESOURCE,
    TRANSPORT_PEER_DROP,
    TRANSPORT_TIMEOUT,
    TRANSPORT_UNREACHABLE,
)
from nemo_gym.core.failure_transport import (
    FailureHeader,
    observe_reply,
    observe_reported_transport_resends,
    observe_transport_resend,
)
from nemo_gym.core.typed_exceptions import NgFailureEvent, rebuild_failure
from nemo_gym.telemetry._fallbacks import is_span_group_enabled, safe_set_span_attributes
from nemo_gym.telemetry.connection_pool import (
    QueueTimedTCPConnector,
    build_connection_pool_connector,
    connection_pool_capacity,
    report_connection_pool_capacity,
    reset_server_name,
    set_server_name,
)
from nemo_gym.telemetry.gym_metrics import record_http_timeout, record_transport_resend
from nemo_gym.telemetry.observer import request_counts
from nemo_gym.telemetry.setup import is_trace_exporter_active
from nemo_gym.telemetry.span_groups import GymSpanGroup
from nemo_gym.utils.server_process import (
    get_nemo_gym_fastapi_num_workers,
    is_nemo_gym_fastapi_worker,
)


_GLOBAL_AIOHTTP_CLIENT: Union[None, ClientSession] = None


_GLOBAL_AIOHTTP_CLIENT_LOOP: Optional[asyncio.AbstractEventLoop] = None


_GLOBAL_AIOHTTP_CLIENT_CONFIG: Optional["GlobalAIOHTTPAsyncClientConfig"] = None


_GLOBAL_AIOHTTP_CONTROL_CLIENT: Union[None, ClientSession] = None
_GLOBAL_AIOHTTP_LONG_POLL_CLIENT: ClientSession | None = None


_GLOBAL_AIOHTTP_CLIENT_REQUEST_DEBUG: bool = False


_GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY: bool = False


_UPSTREAM_ERROR_LOG_BODY_CHARS = 2000


class _PickleSafeRequestInfo(NamedTuple):
    url: str
    method: str
    headers: CIMultiDict[str]
    real_url: str


class GlobalAIOHTTPAsyncClientConfig(BaseModel):
    global_aiohttp_connector_limit: int = Field(
        default=100 * 1024,
        ge=0,
        description="Per-server connection budget divided across FastAPI workers; 0 is unlimited.",
    )
    global_aiohttp_connector_limit_per_host: int = Field(
        default=1024,
        ge=0,
        description="Per-server, per-host connection budget divided across FastAPI workers; 0 is unlimited.",
    )
    global_aiohttp_intended_concurrency: Optional[int] = Field(
        default=None,
        gt=0,
        description="Optional per-server expected concurrent HTTP requests used for capacity warnings.",
    )
    global_aiohttp_intended_concurrency_per_host: Optional[int] = Field(
        default=None,
        gt=0,
        description="Optional per-server expected concurrent HTTP requests to one host used for capacity warnings.",
    )
    # Control calls (checkpoint coordination, generation cuts) use their own pool,
    # so long-running data calls that hold every data connection to a host cannot starve them.
    global_aiohttp_control_connector_limit: int = Field(default=256, ge=0)
    global_aiohttp_control_connector_limit_per_host: int = Field(default=64, ge=0)

    global_aiohttp_client_request_debug: bool = False

    # Bounds match the Linux kernel limits; values outside them make setsockopt fail with EINVAL.
    global_aiohttp_tcp_keepalive_idle_seconds: int = Field(
        default=60,
        ge=1,
        le=32767,
        description=(
            "TCP_KEEPIDLE: seconds a socket must be idle before the kernel starts sending keepalive probes. "
            "Applies to outgoing aiohttp connections and to connections accepted by Gym servers."
        ),
    )
    global_aiohttp_tcp_keepalive_interval_seconds: int = Field(
        default=10,
        ge=1,
        le=32767,
        description=(
            "TCP_KEEPINTVL: seconds between successive keepalive probes. "
            "Applies to outgoing aiohttp connections and to connections accepted by Gym servers."
        ),
    )
    global_aiohttp_tcp_keepalive_probes: int = Field(
        default=3,
        ge=1,
        le=127,
        description=(
            "TCP_KEEPCNT: number of unanswered probes before the kernel drops the connection. "
            "Applies to outgoing aiohttp connections and to connections accepted by Gym servers."
        ),
    )
    global_aiohttp_sock_connect_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        description=(
            "Seconds one outgoing TCP handshake may take. It does not count the wait for a free connection-pool "
            "slot, so a request queued behind a busy pool is not cut short. Total and read time stay unlimited "
            "unless the caller passes its own timeout."
        ),
    )
    global_aiohttp_internal_retry_budget_seconds: float = Field(
        default=600.0,
        ge=0,
        description=(
            "Wall-clock budget for retries of a call between Gym servers when the caller passes no attempt or "
            "retry-window limit: an unbroken run of connection errors, or retries of other errors, ends in the last "
            "error once it is spent. 0 retries without a time limit."
        ),
    )


def get_global_aiohttp_client(
    global_config_dict_parser_config: Optional[GlobalConfigDictParserConfig] = None,
    global_config_dict_parser_cls: Type[GlobalConfigDictParser] = GlobalConfigDictParser,
) -> ClientSession:
    global _GLOBAL_AIOHTTP_CLIENT

    if _GLOBAL_AIOHTTP_CLIENT is not None:
        # aiohttp binds a session to the loop it was made on (its own `_loop`), so a later `asyncio.run` in this
        # process (such as the end-of-run re-judge after collection) must not get it: it is closed, and the running
        # loop gets a new client.
        owner_loop = getattr(_GLOBAL_AIOHTTP_CLIENT, "_loop", None)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        # Outside a running loop no new client can be made, so the cached one is returned as before.
        if not isinstance(owner_loop, asyncio.AbstractEventLoop) or running_loop in (None, owner_loop):
            return _GLOBAL_AIOHTTP_CLIENT
        _close_detached_clients(owner_loop, _detach_global_aiohttp_clients())

    # Read only a config this process already has, cached or injected through NEMO_GYM_CONFIG_DICT; never parse
    # its argv here, which in a Ray task worker exits the process. A process with neither gets the default client
    # limits: env.yaml and +global_aiohttp_* do not reach it. An explicit parser config or class still parses.
    global_config_dict = maybe_get_global_config_dict()
    if global_config_dict is None and (
        global_config_dict_parser_config is not None or global_config_dict_parser_cls is not GlobalConfigDictParser
    ):
        global_config_dict = get_global_config_dict(
            global_config_dict_parser_config=global_config_dict_parser_config,
            global_config_dict_parser_cls=global_config_dict_parser_cls,
        )
    if global_config_dict is None:
        cfg = GlobalAIOHTTPAsyncClientConfig()
    else:
        cfg = GlobalAIOHTTPAsyncClientConfig.model_validate(global_config_dict)

    return set_global_aiohttp_client(cfg)


def _set_tcp_keepalive(sock: socket.socket, idle_seconds: int, interval_seconds: int, probes: int) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, opt_value in (
        # macOS has no TCP_KEEPIDLE; CPython exposes its equivalent as TCP_KEEPALIVE.
        (getattr(socket, "TCP_KEEPIDLE", getattr(socket, "TCP_KEEPALIVE", None)), idle_seconds),
        (getattr(socket, "TCP_KEEPINTVL", None), interval_seconds),
        (getattr(socket, "TCP_KEEPCNT", None), probes),
    ):
        if opt is not None:
            sock.setsockopt(socket.IPPROTO_TCP, opt, opt_value)


def _make_keepalive_socket_factory(
    idle_seconds: int,
    interval_seconds: int,
    probes: int,
):
    def factory(addr_info) -> socket.socket:
        family, type_, proto, _canonname, _sockaddr = addr_info
        sock = socket.socket(family=family, type=type_, proto=proto)
        _set_tcp_keepalive(sock, idle_seconds, interval_seconds, probes)
        return sock

    return factory


def _new_client(cfg: GlobalAIOHTTPAsyncClientConfig, *, limit: int, limit_per_host: int) -> ClientSession:
    connector = build_connection_pool_connector(
        limit=limit,
        limit_per_host=limit_per_host,
        keepalive_timeout=15.0,
        socket_factory=_make_keepalive_socket_factory(
            idle_seconds=cfg.global_aiohttp_tcp_keepalive_idle_seconds,
            interval_seconds=cfg.global_aiohttp_tcp_keepalive_interval_seconds,
            probes=cfg.global_aiohttp_tcp_keepalive_probes,
        ),
    )
    return ClientSession(
        connector=connector,
        timeout=ClientTimeout(sock_connect=cfg.global_aiohttp_sock_connect_timeout_seconds),
        cookie_jar=DummyCookieJar(),
    )


def set_global_aiohttp_client(cfg: GlobalAIOHTTPAsyncClientConfig) -> ClientSession:  # pragma: no cover
    assert not is_global_aiohttp_client_setup(), (
        "There is already a global aiohttp client setup. Please refactor your code or call `global_aiohttp_client_exit` if you want to explicitly re-make the client!"
    )

    num_workers = get_nemo_gym_fastapi_num_workers()
    capacity = connection_pool_capacity(cfg, num_workers)
    if not is_nemo_gym_fastapi_worker():
        report_connection_pool_capacity(cfg, capacity)
    client_session = _new_client(cfg, limit=capacity.total, limit_per_host=capacity.per_host)

    global _GLOBAL_AIOHTTP_CLIENT, _GLOBAL_AIOHTTP_CLIENT_CONFIG, _GLOBAL_AIOHTTP_CLIENT_LOOP
    _GLOBAL_AIOHTTP_CLIENT = client_session
    _GLOBAL_AIOHTTP_CLIENT_CONFIG = cfg
    _GLOBAL_AIOHTTP_CLIENT_LOOP = asyncio.get_running_loop()

    global _GLOBAL_AIOHTTP_CLIENT_REQUEST_DEBUG
    _GLOBAL_AIOHTTP_CLIENT_REQUEST_DEBUG = cfg.global_aiohttp_client_request_debug

    global _GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY
    _GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY = isinstance(client_session.connector, QueueTimedTCPConnector)

    return _GLOBAL_AIOHTTP_CLIENT


def get_global_aiohttp_control_client() -> ClientSession:  # pragma: no cover
    """The reserved pool for control calls, created on first use next to the data client."""
    global _GLOBAL_AIOHTTP_CONTROL_CLIENT
    if _GLOBAL_AIOHTTP_CONTROL_CLIENT is None or _GLOBAL_AIOHTTP_CONTROL_CLIENT.closed:
        get_global_aiohttp_client()
        cfg = _GLOBAL_AIOHTTP_CLIENT_CONFIG or GlobalAIOHTTPAsyncClientConfig()
        _GLOBAL_AIOHTTP_CONTROL_CLIENT = _new_client(
            cfg,
            limit=cfg.global_aiohttp_control_connector_limit,
            limit_per_host=cfg.global_aiohttp_control_connector_limit_per_host,
        )
    return _GLOBAL_AIOHTTP_CONTROL_CLIENT


def _get_long_poll_client() -> ClientSession:
    """Long polls must progress beside active runs and leave capacity for stop and release calls."""
    global _GLOBAL_AIOHTTP_LONG_POLL_CLIENT
    get_global_aiohttp_client()  # Detaches the pools together if the event loop has changed.
    if _GLOBAL_AIOHTTP_LONG_POLL_CLIENT is None or _GLOBAL_AIOHTTP_LONG_POLL_CLIENT.closed:
        cfg = _GLOBAL_AIOHTTP_CLIENT_CONFIG or GlobalAIOHTTPAsyncClientConfig()
        capacity = connection_pool_capacity(cfg, get_nemo_gym_fastapi_num_workers())
        _GLOBAL_AIOHTTP_LONG_POLL_CLIENT = _new_client(cfg, limit=capacity.total, limit_per_host=capacity.per_host)
    return _GLOBAL_AIOHTTP_LONG_POLL_CLIENT


def is_global_aiohttp_client_setup() -> bool:  # pragma: no cover
    return _GLOBAL_AIOHTTP_CLIENT is not None


def is_global_aiohttp_client_request_debug_enabled() -> bool:
    return _GLOBAL_AIOHTTP_CLIENT_REQUEST_DEBUG


def _detach_global_aiohttp_clients() -> list[ClientSession]:
    """Clear all process-wide HTTP clients and return the ones still open."""

    global _GLOBAL_AIOHTTP_CLIENT, _GLOBAL_AIOHTTP_CLIENT_LOOP, _GLOBAL_AIOHTTP_CONTROL_CLIENT
    global _GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY, _GLOBAL_AIOHTTP_LONG_POLL_CLIENT
    clients = [
        client
        for client in (_GLOBAL_AIOHTTP_CLIENT, _GLOBAL_AIOHTTP_CONTROL_CLIENT, _GLOBAL_AIOHTTP_LONG_POLL_CLIENT)
        if client is not None and not client.closed
    ]
    _GLOBAL_AIOHTTP_CLIENT = None
    _GLOBAL_AIOHTTP_CLIENT_LOOP = None
    _GLOBAL_AIOHTTP_CONTROL_CLIENT = None
    _GLOBAL_AIOHTTP_LONG_POLL_CLIENT = None
    _GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY = False
    return clients


_CLOSING_DETACHED_CLIENTS: set[asyncio.Task] = set()


def _close_detached_clients(owner_loop: asyncio.AbstractEventLoop, clients: list[ClientSession]) -> None:
    """Close clients detached from a loop other than the running one, on their owner loop while it still runs."""

    async def close_clients() -> None:
        for client in clients:
            await client.close()

    if not clients:
        return
    if owner_loop.is_running():
        asyncio.run_coroutine_threadsafe(close_clients(), owner_loop)
        return
    # The owner loop has stopped: no owner-loop work is left, and the close only marks the sessions closed.
    task = asyncio.get_running_loop().create_task(close_clients())
    _CLOSING_DETACHED_CLIENTS.add(task)
    task.add_done_callback(_CLOSING_DETACHED_CLIENTS.discard)


def global_aiohttp_client_exit():  # pragma: no cover
    # The auxiliary pools share the data client's event loop.
    owner_loop = _GLOBAL_AIOHTTP_CLIENT_LOOP
    clients = _detach_global_aiohttp_clients()
    if not clients:
        return

    async def close_client() -> None:
        for client in clients:
            await client.close()

    if owner_loop is None or owner_loop.is_closed():
        # aiohttp has no owner-loop work left once the loop is closed, but the
        # coroutine must still run so the session transitions to closed.
        asyncio.run(close_client())
        return

    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None

    if running_loop is owner_loop:
        owner_loop.create_task(close_client())
    elif owner_loop.is_running():
        asyncio.run_coroutine_threadsafe(close_client(), owner_loop).result(timeout=5)
    else:
        owner_loop.run_until_complete(close_client())


async def close_global_aiohttp_client() -> None:
    """Close all process-wide HTTP clients on their owning event loop."""

    for client in _detach_global_aiohttp_clients():
        await client.close()


# Registered here, so a process that imports only nemo_gym.client still closes its sessions at exit.
atexit.register(global_aiohttp_client_exit)

# Transport resends this one logical request made, on its CLIENT span; downstream servers' resends are not included.
HTTP_TRANSPORT_RESEND_COUNT_SPAN_ATTRIBUTE = "nemo.gym.http.transport_resend_count"


# This is not intended to be changed. If you want to increase this, we should probably figure out how to improve server-side robustness.
MAX_NUM_TRIES = 3


_NUM_SERVER_DISCONNECTED_ERROR: int = 0


_NUM_CLIENT_OS_ERROR: int = 0


DISCONNECTED_CLIENT_OS_PRINT_INTERVAL: int = 100


DISCONNECTED_CLIENT_OS_HELP_TEXT = """We've run into this issue in two different scenarios previously:
1. Too many open connections and not enough sockets due to the file descriptor limit being hit.
    - Increase ulimit.
    - Bash example: https://github.com/NVIDIA-NeMo/RL/blob/de55be7777bbf034c04e41c40382c44725e8aa4b/ray.sub#L81
    - Python example: https://github.com/NVIDIA-NeMo/Gym/blob/c74ffddb3d8190cd717508b0830916b19a26e6cd/nemo_gym/server_utils.py#L495
2. Depending on the serving framework and config, the server may be overloaded and is dropping connections.
    - Increase adapter server replicas."""


async def request(
    method: str,
    url: str,
    _internal: bool = False,
    _max_connection_retries: Optional[int] = None,
    _server_name: Optional[str] = None,
    _max_num_tries: Optional[int] = None,
    _control: bool = False,
    _resend_after_disconnect: bool = True,
    _on_transport_failure: Callable[[Exception, bool | None], None] | None = None,
    _read_body: bool = False,
    _retry_other_errors: bool = True,
    *,
    _long_poll: bool = False,
    _connection_retry_window: Optional["ConnectionRetryWindow"] = None,
    _gym_server: bool = False,
    **kwargs: Unpack[_RequestOptions],
) -> ClientResponse:  # pragma: no cover
    """Make an outbound HTTP call through Gym's shared aiohttp client.

    ``_long_poll=True`` reserves separate connections for watches that must progress while data calls are active.

    The private transport-failure observer runs before retry decisions and must not raise. It is not
    forwarded to aiohttp; cancellation bypasses it.

    This is the only place Gym talks to another server, so it is also the only place
    trace context has to be injected: every agent -> model and agent -> resources hop goes
    through here. `CLAUDE.md` bans httpx precisely to keep it that way.

    ``_server_name`` is the bounded logical destination label for pool metrics: a configured
    ``ServerClient`` server name, ``remote_agent_service`` for the remote agent's external
    service, or ``None`` for the fallback label ``external``. It is retained across retries
    and redirects and is not forwarded to aiohttp.

    ``_max_num_tries`` caps this call's total attempts on every exception path. It replaces the
    default generic-error limit (``MAX_NUM_TRIES`` attempts for external calls, the internal retry budget for
    internal ones). A ``_max_connection_retries`` limit still applies as well.

    An internal call (``_internal=True``) that sets none of ``_max_num_tries``, ``_max_connection_retries`` or
    ``_connection_retry_window`` gets ``global_aiohttp_internal_retry_budget_seconds`` (600 s by default, ``0`` for no
    limit). The budget is a connection retry window, which starts at the first connection error, and an elapsed cap
    on retries of other errors, which starts when the call does. A call with its own limit uses that limit and not
    the budget.

    ``_resend_after_disconnect=False`` raises a dropped connection instead of sending the request again, because the
    server may already have received it. A connection that was never made, refused or timed out connecting
    (``ClientConnectorError``, ``ConnectionTimeoutError``), is still retried.

    ``_retry_other_errors=False`` resends only a dropped or refused connection (``ServerDisconnectedError``,
    ``ClientOSError``) or one that timed out connecting (``ConnectionTimeoutError``) within the caller's bound; any
    other error, a read timeout or a body cut off mid-read included, is raised at once.

    ``_read_body=True`` reads a success reply's body before returning, but only within a ``_max_num_tries`` or
    ``_max_connection_retries`` bound and only when resending is allowed, so a reply cut off mid-body is sent again
    within that bound. Otherwise, and for an error reply, the response is returned unread: the caller's own read gets
    the complete body or raises the original error, so the caller's failure handling (for collection, its rollout
    attempt budget) decides whether the request runs again.

    ``_connection_retry_window`` caps the wall-clock time spent retrying connection errors, counted from the
    first one, and closed when the server answers; past it the last connection error is raised. After the first
    connection error the window also bounds each attempt's wait for a free pool slot. Share one window across the
    calls of one logical request so they draw on a single budget. None means no window of the caller's: an internal
    call then gets the internal retry budget above, and any other call retries connection errors without a time
    limit.

    The transport resends a reply reports (``X-NG-Transport-Resend-Count``) join this request's only from a Gym server:
    an internal call, or one with ``_gym_server=True``, which marks a Gym server without the internal retry policy.
    """
    if "_span" in kwargs:
        raise TypeError("_span is set by the request tracing itself; callers cannot pass it")
    if _max_num_tries is not None and _max_num_tries < 1:
        raise ValueError("_max_num_tries must be at least 1")

    # Faster JSON dumps than the default aiohttp json
    if kwargs.get("json"):
        body = kwargs.pop("json")
        try:
            kwargs["data"] = orjson.dumps(body)
        except TypeError:
            # orjson rejects integers wider than 64 bits and lone surrogates, which a model can write into a
            # tool argument. The stdlib encoder escapes non-ASCII text, so both still produce valid UTF-8.
            kwargs["data"] = json.dumps(body, separators=(",", ":")).encode("utf-8")
        kwargs.setdefault("headers", dict())
        kwargs["headers"]["Content-Type"] = "application/json"

    # Gate first: a disabled site costs one frozenset lookup and nothing else. Gym runs at
    # 16k+ concurrency, so this is a hot path (kb/knowledge/conventions/hot-path-overhead.md).
    # The span and its `traceparent` are the only outputs, so they are skipped while traces are off.
    traced = is_span_group_enabled(GymSpanGroup.HTTP_CLIENT) and is_trace_exporter_active()
    send = _traced_request if traced else _request_with_retries
    counts = request_counts()
    if counts is None:
        response = await send(
            method,
            url,
            _internal=_internal,
            _max_num_tries=_max_num_tries,
            _max_connection_retries=_max_connection_retries,
            _server_name=_server_name,
            _control=_control,
            _long_poll=_long_poll,
            _resend_after_disconnect=_resend_after_disconnect,
            _on_transport_failure=_on_transport_failure,
            _read_body=_read_body,
            _retry_other_errors=_retry_other_errors,
            _connection_retry_window=_connection_retry_window,
            _gym_server=_gym_server,
            **kwargs,
        )
        # A Gym server's reply may forward failures it recovered from; they join this request's observations,
        # whether or not traces are exported.
        observe_reply(getattr(response, "headers", None))
        return response
    # With metrics exporting, count calls until this helper returns or raises, including eligible body reads.
    counts.outbound_in_flight += 1
    try:
        response = await send(
            method,
            url,
            _internal=_internal,
            _max_num_tries=_max_num_tries,
            _max_connection_retries=_max_connection_retries,
            _server_name=_server_name,
            _control=_control,
            _long_poll=_long_poll,
            _resend_after_disconnect=_resend_after_disconnect,
            _on_transport_failure=_on_transport_failure,
            _read_body=_read_body,
            _retry_other_errors=_retry_other_errors,
            _connection_retry_window=_connection_retry_window,
            _gym_server=_gym_server,
            **kwargs,
        )
        # A Gym server's reply may forward failures it recovered from; they join this request's observations,
        # whether or not traces are exported.
        observe_reply(getattr(response, "headers", None))
        return response
    finally:
        counts.outbound_in_flight -= 1


async def _traced_request(
    method: str,
    url: str,
    _internal: bool = False,
    _max_connection_retries: Optional[int] = None,
    _server_name: Optional[str] = None,
    _max_num_tries: Optional[int] = None,
    _control: bool = False,
    _resend_after_disconnect: bool = True,
    _on_transport_failure: Callable[[Exception, bool | None], None] | None = None,
    _read_body: bool = False,
    _retry_other_errors: bool = True,
    *,
    _long_poll: bool = False,
    _connection_retry_window: Optional["ConnectionRetryWindow"] = None,
    _gym_server: bool = False,
    **kwargs: Unpack[_RequestOptions],
) -> ClientResponse:  # pragma: no cover
    """`_request_with_retries` wrapped in a CLIENT span, with `traceparent` injected.

    Uses `nemo_gym.telemetry.spans.client_span` rather than nemo-lens's `managed_span`
    because the latter cannot set `SpanKind` — see that module for why an INTERNAL span
    is wrong on a cross-service hop.

    Injection happens inside the span so the header carries *this* span as the parent —
    the receiving server's FastAPI instrumentation extracts it and its SERVER span becomes
    our child. That edge is what makes one rollout a single trace across three processes.

    Retries reuse the same span rather than starting one per attempt: the caller asked for
    one logical request, and the retry count is recorded as an attribute instead.
    """
    from nemo_gym.telemetry.contrib import inject_trace_context
    from nemo_gym.telemetry.spans import client_span

    with client_span(f"HTTP {method.upper()}") as span:
        headers = kwargs.get("headers")
        # aiohttp accepts several mapping types here; normalise to a dict we can inject into
        # without mutating a caller's object.
        headers = dict(headers) if headers else {}
        inject_trace_context(headers)
        kwargs["headers"] = headers

        if span is not None:
            attributes = {
                "http.request.method": method.upper(),
                "url.full": _redacted_url(url),
                "nemo.gym.rollout.id": current_rollout_id(),
                # Raised at each resend, so a request that succeeds first time reports 0.
                HTTP_TRANSPORT_RESEND_COUNT_SPAN_ATTRIBUTE: 0,
            }
            safe_set_span_attributes(span, attributes)

        response = await _request_with_retries(
            method,
            url,
            _internal=_internal,
            _max_num_tries=_max_num_tries,
            _max_connection_retries=_max_connection_retries,
            _server_name=_server_name,
            _control=_control,
            _long_poll=_long_poll,
            _resend_after_disconnect=_resend_after_disconnect,
            _on_transport_failure=_on_transport_failure,
            _read_body=_read_body,
            _retry_other_errors=_retry_other_errors,
            _connection_retry_window=_connection_retry_window,
            _gym_server=_gym_server,
            _span=span,
            **kwargs,
        )

        if span is not None:
            safe_set_span_attributes(span, {"http.response.status_code": response.status})
        return response


def _redacted_url(url: str) -> str:
    """Strip the query string from a URL before it becomes a span attribute.

    Query strings in Gym carry API keys and, on rollout-prefixed routes, task content.
    The path is the useful part for a trace; the query is a leak waiting to happen.
    """
    return url.split("?", 1)[0]


def _format_upstream_error_body(content: Any) -> str:
    """Render a bounded upstream error body without hiding its useful traceback."""
    if isinstance(content, bytes):
        prefix = content[: _UPSTREAM_ERROR_LOG_BODY_CHARS * 4].decode("utf-8", errors="replace")
        truncated = len(content) > _UPSTREAM_ERROR_LOG_BODY_CHARS * 4
    else:
        prefix = str(content)
        truncated = False

    truncated = truncated or len(prefix) > _UPSTREAM_ERROR_LOG_BODY_CHARS
    return prefix[:_UPSTREAM_ERROR_LOG_BODY_CHARS] + ("…" if truncated else "")


def format_exception_with_response_body(error: BaseException) -> str:
    """Format an exception, appending its bounded HTTP response body when available.

    ``str(ClientResponseError)`` names only the status, reason phrase, and URL. The upstream server's own reason,
    such as an agent's ``AgentSeedRejectedError`` detail, is in the body that ``raise_for_status`` keeps on
    ``response_content``.
    """
    if isinstance(error, NgFailureEvent) and error.http_error is not None:
        error = error.http_error
    content = getattr(error, "response_content", None) if isinstance(error, ClientResponseError) else None
    if not content:
        return str(error)
    return f"{error}: {_format_upstream_error_body(content)}"


def _format_upstream_error_log(server_name: str, error: ClientResponseError) -> str:
    request_info = error.request_info
    upstream_url = getattr(request_info, "real_url", None)
    if upstream_url is None:
        upstream_url = getattr(request_info, "url", None)
    upstream_url = _redacted_url(str(upstream_url)) if upstream_url is not None else "unknown"
    return (
        "🚨 [upstream_request_failed] "
        f"server={server_name} method={getattr(request_info, 'method', 'unknown')} "
        f"url={upstream_url} status={error.status}\n"
        f"Response content: {_format_upstream_error_body(error.response_content)}"
    )


def is_unsent_connection_failure(error: BaseException) -> bool:
    """Whether ``error`` means the request was never sent: the connection was refused or could not be made in time.

    A handshake or pool-wait timeout (``ConnectionTimeoutError``) is the same case as a refused connection: the
    server cannot have received the request, so resending it cannot run it twice.
    """
    return isinstance(error, (ClientConnectorError, ConnectionTimeoutError))


class ConnectionRetryWindow:
    """Wall-clock budget for connection-error retries of one logical request.

    The window opens at the first connection error and closes when the server answers, so it
    bounds only an unbroken run of connection failures. While open, each attempt may wait for a
    connection only as long as the budget has left, but a connected attempt is never cut short.
    """

    __slots__ = ("timeout_s", "first_error_at", "last_error")

    def __init__(self, timeout_s: float) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.timeout_s = timeout_s
        self.first_error_at: Optional[float] = None
        self.last_error: Optional[BaseException] = None

    def record(self, error: BaseException) -> None:
        if self.first_error_at is None:
            self.first_error_at = time.monotonic()
        self.last_error = error

    def close(self) -> None:
        """The server answered: a later connection error opens a fresh window."""
        self.first_error_at = None
        self.last_error = None

    def remaining(self) -> Optional[float]:
        """Seconds left in the budget, or None while no connection error has happened."""
        if self.first_error_at is None:
            return None
        return self.timeout_s - (time.monotonic() - self.first_error_at)

    def expired(self) -> bool:
        remaining = self.remaining()
        return remaining is not None and remaining <= 0

    def bound_connect(self, timeout: ClientTimeout) -> ClientTimeout:
        """Cap connection setup, including the wait for a pool slot, at the time left."""
        remaining = self.remaining()
        if remaining is None:
            return timeout
        connect = remaining if timeout.connect is None else min(timeout.connect, remaining)
        return ClientTimeout(
            total=timeout.total,
            connect=connect,
            sock_read=timeout.sock_read,
            sock_connect=timeout.sock_connect,
            ceil_threshold=timeout.ceil_threshold,
        )


def _is_timeout(error: BaseException) -> bool:
    """A timeout, whether raised as one or as an OS error (ETIMEDOUT) that aiohttp wrapped."""
    for candidate in (error, getattr(error, "os_error", None), error.__cause__):
        if isinstance(candidate, TimeoutError) or getattr(candidate, "errno", None) == errno.ETIMEDOUT:
            return True
    return False


# Exhaustion on this host (descriptors, buffers, ephemeral ports), not a fault of the destination.
_LOCAL_RESOURCE_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM, errno.EADDRNOTAVAIL})
_PEER_DROP_ERRNOS = frozenset({errno.ECONNRESET, errno.ECONNABORTED, errno.EPIPE})


def _os_error_resend_reason(error: BaseException) -> str:
    """The shared transport failure name for an OS-level error that is not a timeout, else ``other``."""
    # aiohttp wraps a reset during the body write as a ClientOSError without an errno, the reset as its cause.
    candidates = (error, getattr(error, "os_error", None), error.__cause__)
    codes = {code for candidate in candidates if type(code := getattr(candidate, "errno", None)) is int}
    if codes & _LOCAL_RESOURCE_ERRNOS:
        return TRANSPORT_LOCAL_RESOURCE
    if codes & _PEER_DROP_ERRNOS or any(isinstance(candidate, ConnectionResetError) for candidate in candidates):
        return TRANSPORT_PEER_DROP
    if isinstance(error, ClientConnectorError):
        return TRANSPORT_UNREACHABLE
    return "other"


def _request_upload_complete(upload: UploadTracker | None) -> bool | None:
    """Whether the one observed HTTP attempt finished sending its body, including EOF.

    Pending/cancelled state or an unobserved aiohttp resend is unknown; it cannot qualify a response timeout.
    """
    if upload is None or upload.attempts != 1 or not upload.upload_complete.done():
        return None
    if upload.upload_complete.cancelled():
        return None
    return upload.upload_complete.exception() is None


async def _request_with_retries(
    method: str,
    url: str,
    _internal: bool = False,
    _max_connection_retries: Optional[int] = None,
    _server_name: Optional[str] = None,
    _max_num_tries: Optional[int] = None,
    _control: bool = False,
    _resend_after_disconnect: bool = True,
    _on_transport_failure: Callable[[Exception, bool | None], None] | None = None,
    _read_body: bool = False,
    _retry_other_errors: bool = True,
    *,
    _long_poll: bool = False,
    _connection_retry_window: Optional["ConnectionRetryWindow"] = None,
    _gym_server: bool = False,
    _span: Any = None,
    **kwargs: Unpack[_RequestOptions],
) -> ClientResponse:  # pragma: no cover
    if _long_poll:
        client = _get_long_poll_client()
    elif _control:
        client = get_global_aiohttp_control_client()
    else:
        client = get_global_aiohttp_client()
    destination = _server_name or "external"
    # Initialization stays inside the client span and sets the metrics flag before it is read.
    token = set_server_name(_server_name or "external") if _GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY else None
    try:
        num_tries = 1
        explicit_tries = 0
        retries = 0
        retry_start = time.monotonic()
        window = _connection_retry_window
        # A call between Gym servers retries blips quietly, but not forever: without a caller-owned bound it gets the
        # configured budget, which covers a run of connection errors (the window) and retries of other errors.
        internal_budget_s: Optional[float] = None
        if _internal and _max_num_tries is None and _max_connection_retries is None and window is None:
            cfg = _GLOBAL_AIOHTTP_CLIENT_CONFIG or GlobalAIOHTTPAsyncClientConfig()
            if cfg.global_aiohttp_internal_retry_budget_seconds > 0:
                internal_budget_s = cfg.global_aiohttp_internal_retry_budget_seconds
                window = ConnectionRetryWindow(internal_budget_s)
        attempts_started = 0
        resend_reason = "other"
        while True:
            if window is not None and window.expired():
                raise window.last_error
            if attempts_started:
                # Counted as the next attempt starts, after the expired-window exit: a failure that exhausts a budget
                # raises before reaching here, and a cancelled backoff starts nothing.
                observe_transport_resend()
                record_transport_resend(reason=resend_reason, server_name=destination)
                if _span is not None:
                    safe_set_span_attributes(_span, {HTTP_TRANSPORT_RESEND_COUNT_SPAN_ATTRIBUTE: attempts_started})
            attempts_started += 1
            if _max_num_tries is not None:
                explicit_tries += 1
            # A tracker belongs to exactly one request. Do not reuse a completed upload across retries.
            upload = UploadTracker() if _on_transport_failure is not None else None
            attempt_kwargs = dict(kwargs)
            if upload is not None:
                attempt_kwargs["upload_tracker"] = upload
            if window is not None and window.first_error_at is not None:
                attempt_kwargs["timeout"] = window.bound_connect(kwargs.get("timeout") or client.timeout)
            try:
                response = await client.request(method=method, url=url, **attempt_kwargs)
                if window is not None:
                    window.close()
                if _internal or _gym_server:
                    # Read as each reply arrives, so a reply whose body is cut off below and resent still reports the
                    # resends made for it. A bookkeeping error is dropped: it must never reach the retry handling below
                    # and resend a request the server already accepted.
                    with suppress(Exception):
                        observe_reported_transport_resends(response.headers)
                if (
                    _read_body
                    and _resend_after_disconnect
                    and (_max_num_tries is not None or _max_connection_retries is not None)
                    and response.ok
                ):
                    # A success body cut off mid-read is retried below within the caller's bound. Without one, each
                    # resend would start another episode, and an error reply is the caller's to read in full: such a
                    # reply goes back unread, so the caller's own read raises the original error, with its status.
                    await response.read()
                return response
            except ServerDisconnectedError as error:
                resend_reason = TRANSPORT_PEER_DROP
                if _on_transport_failure is not None:
                    _on_transport_failure(error, _request_upload_complete(upload))
                if not _resend_after_disconnect:
                    raise
                global _NUM_SERVER_DISCONNECTED_ERROR
                _NUM_SERVER_DISCONNECTED_ERROR += 1
                retries += 1
                if _max_num_tries is not None and explicit_tries >= _max_num_tries:
                    raise
                if _NUM_SERVER_DISCONNECTED_ERROR % DISCONNECTED_CLIENT_OS_PRINT_INTERVAL == 0:
                    print(
                        f"[request_retry url={url} error=ServerDisconnectedError retry={retries} elapsed_s={time.monotonic() - retry_start:.1f}] "
                        f"Hit {_NUM_SERVER_DISCONNECTED_ERROR} global `ServerDisconnectedError` while querying {url}.\n{DISCONNECTED_CLIENT_OS_HELP_TEXT}",
                        flush=True,
                    )

                # Retrying forever is wrong if the endpoint is expected to sometimes die and move.
                if _max_connection_retries is not None and retries >= _max_connection_retries:
                    raise
                if window is not None:
                    window.record(error)
                    if window.expired():
                        raise

                await asyncio.sleep(_connection_backoff_s(window))
            except (ClientOSError, ConnectionTimeoutError) as error:
                global _NUM_CLIENT_OS_ERROR
                if _on_transport_failure is not None:
                    _on_transport_failure(error, _request_upload_complete(upload))
                timed_out = isinstance(error, ConnectionTimeoutError)
                # aiohttp wraps an OS-level ETIMEDOUT (a connect or socket timeout) as a ClientOSError.
                resend_reason = (
                    TRANSPORT_TIMEOUT if timed_out or _is_timeout(error) else _os_error_resend_reason(error)
                )
                if resend_reason == TRANSPORT_TIMEOUT:
                    record_http_timeout(server_name=destination)
                if timed_out and window is not None and window.expired():
                    # The connect cap set from the window ran out: report the connection error it stood for.
                    raise window.last_error from error
                if not _resend_after_disconnect and not is_unsent_connection_failure(error):
                    raise
                if not timed_out:
                    _NUM_CLIENT_OS_ERROR += 1
                retries += 1
                if _max_num_tries is not None and explicit_tries >= _max_num_tries:
                    raise
                if not timed_out and _NUM_CLIENT_OS_ERROR % DISCONNECTED_CLIENT_OS_PRINT_INTERVAL == 0:
                    print(
                        f"[request_retry url={url} error=ClientOSError retry={retries} elapsed_s={time.monotonic() - retry_start:.1f}] "
                        f"Hit {_NUM_CLIENT_OS_ERROR} global `ClientOSError` while querying {url}.\n{DISCONNECTED_CLIENT_OS_HELP_TEXT}",
                        flush=True,
                    )

                if _max_connection_retries is not None and retries >= _max_connection_retries:
                    raise
                if window is not None:
                    # A timeout under an open window is the cap's own, not a new error: keep the original one.
                    if not timed_out or window.first_error_at is None:
                        window.record(error)
                    if window.expired():
                        raise

                await asyncio.sleep(_connection_backoff_s(window))
            except Exception as e:
                # aiohttp's ServerTimeoutError is a TimeoutError too.
                resend_reason = TRANSPORT_TIMEOUT if isinstance(e, TimeoutError) else _os_error_resend_reason(e)
                if resend_reason == TRANSPORT_TIMEOUT:
                    record_http_timeout(server_name=destination)
                if _on_transport_failure is not None:
                    _on_transport_failure(e, _request_upload_complete(upload))
                if _GLOBAL_AIOHTTP_CLIENT_REQUEST_DEBUG:
                    print_exc()
                if not _resend_after_disconnect or not _retry_other_errors:
                    # A connection that was never made (refused, or timed out connecting) is handled above;
                    # anything else may have sent it, or returned part of a reply.
                    raise

                # num_tries only advances on the default path, so count explicit attempts when capped.
                attempts = explicit_tries if _max_num_tries is not None else num_tries
                if _max_connection_retries is not None and attempts >= _max_connection_retries:
                    raise
                if internal_budget_s is not None and time.monotonic() - retry_start >= internal_budget_s:
                    raise

                if _max_num_tries is not None:
                    if explicit_tries >= _max_num_tries:
                        raise
                else:
                    # Internal calls skip this print and the MAX_NUM_TRIES limit so a restarting Gym server is
                    # retried quietly. They are bounded by `_max_connection_retries` above, or by the internal
                    # retry budget when the caller passed no bound. Connection errors count in `retries`.
                    if not _internal:
                        print(
                            f"""Hit an exception while making a request (try {num_tries}): {type(e)}: {e}
Sleeping {_connection_backoff_s(window):.2f}s and retrying...
"""
                        )
                        if num_tries >= MAX_NUM_TRIES:
                            raise e

                    num_tries += 1

                await asyncio.sleep(_connection_backoff_s(window))
    finally:
        if token is not None:
            reset_server_name(token)


def _connection_backoff_s(window: Optional[ConnectionRetryWindow]) -> float:
    remaining = None if window is None else window.remaining()
    return 0.5 if remaining is None else max(0.0, min(0.5, remaining))


async def raise_for_status(response: ClientResponse, content: Optional[bytes] = None) -> None:  # pragma: no cover
    if not response.ok:
        if content is None:
            content = await response.content.read()
        if _GLOBAL_AIOHTTP_CLIENT_REQUEST_DEBUG:
            # Not the full `request_info`: its headers carry `Authorization: Bearer <api key>`.
            request_info = response.request_info
            print(f"""Request info: {request_info.method} {_redacted_url(str(request_info.real_url))}
Response content: {content}""")

        try:
            response.raise_for_status()
        except ClientResponseError as e:
            # Set the response content here so we have access to it down the line.
            e.response_content = content
            # aiohttp stores unpicklable multidict proxies in this exception.
            # Preserve request details as pickle-safe values for cross-process propagation.
            request_info = e.request_info
            e.request_info = _PickleSafeRequestInfo(
                url=str(request_info.url),
                method=request_info.method,
                headers=CIMultiDict(request_info.headers),
                real_url=str(request_info.real_url),
            )
            e.history = ()
            e.headers = CIMultiDict(e.headers) if e.headers is not None else None
            e.args = (e.request_info, e.history)
            # A Gym server's own failure, rebuilt from its header, is the explicit cause of this HTTP error, so the
            # caller's failure chain reaches the remote failure with its id, kind and reason.
            remote = rebuild_failure(FailureHeader.decode(e.headers))
            if remote is not None:
                raise e from remote
            raise e


async def raise_boundary_failure(response: ClientResponse, content: bytes | None = None) -> None:
    """Raise a valid remote ``NgFailureEvent`` with its original IDs and explicit causes.

    ``error.http_error`` retains this hop's status, body and request information. Without a final remote
    failure, raise the original ``ClientResponseError``. Call ``raise_for_status`` where callers require
    that HTTP exception type even for typed replies, such as a model client's retry/routing logic.
    """
    try:
        await raise_for_status(response, content)
    except ClientResponseError as http_error:
        remote = http_error.__cause__
        if not isinstance(remote, NgFailureEvent):
            raise
        http_error.__cause__ = None
        remote.http_error = http_error
        raise remote


async def get_response_json(response: ClientResponse) -> Any:
    return orjson.loads(await response.read())
