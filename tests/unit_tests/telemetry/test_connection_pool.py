# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
import logging
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import pytest
from aiohttp import ClientSession, ClientTimeout, TCPConnector, web
from omegaconf import DictConfig, OmegaConf

import nemo_gym.client.http_client
from nemo_gym.client.http_client import GlobalAIOHTTPAsyncClientConfig
from nemo_gym.client.openai_client import NeMoGymAsyncOpenAI
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config import global_config
from nemo_gym.config.config_types import BaseServerConfig
from nemo_gym.telemetry import connection_pool, gym_metrics
from nemo_gym.telemetry import setup as telemetry_setup


pytest.importorskip("opentelemetry.sdk.metrics")

QUEUE_DURATION = gym_metrics.HTTP_CONNECTION_POOL_QUEUE_DURATION_INSTRUMENT
CONNECT_TOTAL = gym_metrics.HTTP_CONNECTION_POOL_CONNECT_INSTRUMENT
CONSTRAINT = gym_metrics.HTTP_CONNECTION_POOL_QUEUE_CONSTRAINT_ATTRIBUTE
OUTCOME = gym_metrics.HTTP_CONNECTION_POOL_QUEUE_OUTCOME_ATTRIBUTE
SERVER = gym_metrics.HTTP_DESTINATION_SERVER_NAME_ATTRIBUTE


@pytest.fixture
def collected_metrics(monkeypatch):
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])

    class _Handle:
        is_exporting = True
        meter = provider.get_meter("connection-pool-test")

    monkeypatch.setattr(telemetry_setup, "_TELEMETRY_HANDLE", _Handle())
    monkeypatch.setattr(connection_pool, "is_metrics_exporter_active", lambda: True)
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY", True)
    gym_metrics._reset_for_testing()
    connection_pool._CONNECT_COUNTS.clear()

    def collect():
        data = reader.get_metrics_data()
        result = {}
        for resource_metric in data.resource_metrics if data is not None else ():
            for scope_metric in resource_metric.scope_metrics:
                for metric in scope_metric.metrics:
                    result[metric.name] = list(metric.data.data_points)
        return result

    yield collect
    provider.shutdown()


@asynccontextmanager
async def _serve_on(host, handler):
    app = web.Application()
    app.router.add_get("/work", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://{host}:{port}/work"
    finally:
        await runner.cleanup()


@asynccontextmanager
async def _serve(handler):
    async with _serve_on("127.0.0.1", handler) as url:
        yield url


@asynccontextmanager
async def _client(monkeypatch, *, limit: int, limit_per_host: int):
    session = ClientSession(
        connector=connection_pool.QueueTimedTCPConnector(limit=limit, limit_per_host=limit_per_host),
    )
    monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", lambda: session)
    try:
        yield session
    finally:
        await session.close()


@asynccontextmanager
async def _lazy_client(monkeypatch, *, metrics_enabled: bool = True, workers: int = 1, aggregate_limit: int = 4):
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT_QUEUE_TELEMETRY", False)
    monkeypatch.setattr(connection_pool, "is_metrics_exporter_active", lambda: metrics_enabled)
    monkeypatch.setattr("nemo_gym.client.http_client.get_nemo_gym_fastapi_num_workers", lambda: workers)
    monkeypatch.setattr(nemo_gym.client.http_client, "is_nemo_gym_fastapi_worker", lambda: True)
    # A server worker reads the config its parent puts in its environment, and nothing is cached yet.
    monkeypatch.setattr(global_config, "_GLOBAL_CONFIG_DICT", None)
    monkeypatch.setenv(
        global_config.NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME,
        OmegaConf.to_yaml(
            {
                "global_aiohttp_connector_limit": aggregate_limit,
                "global_aiohttp_connector_limit_per_host": aggregate_limit,
            }
        ),
    )
    try:
        yield
    finally:
        if nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT is not None:
            await nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT.close()
            monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)


async def _get(url: str, **kwargs) -> None:
    try:
        response = await nemo_gym.client.http_client.request("GET", url, _server_name="model", **kwargs)
        assert response.status == 200
        await response.read()
    finally:
        assert connection_pool._SERVER_NAME.get() == "external"


def _points(collected_metrics):
    return collected_metrics().get(QUEUE_DURATION, [])


def _expanded_attribute(points, name):
    return sorted(value for point in points for value in [point.attributes[name]] * point.count)


async def test_no_queue_records_no_histogram_sample(collected_metrics, monkeypatch):
    async def immediate(_request):
        return web.json_response({"ok": True})

    async with _serve(immediate) as url, _client(monkeypatch, limit=2, limit_per_host=2):
        await _get(url)

    assert _points(collected_metrics) == []
    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 1
    assert connect_point.attributes == {SERVER: "model"}


async def test_client_span_is_kept_when_queue_metrics_are_enabled(collected_metrics, monkeypatch):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    monkeypatch.setattr(nemo_gym.client.http_client, "is_span_group_enabled", lambda _group: True)
    monkeypatch.setattr(nemo_gym.client.http_client, "is_trace_exporter_active", lambda: True)

    async def immediate(_request):
        return web.json_response({"ok": True})

    try:
        async with _lazy_client(monkeypatch), _serve(immediate) as url:
            for count in (1, 2):
                await _get(url)
                assert isinstance(
                    nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT.connector,
                    connection_pool.QueueTimedTCPConnector,
                )
                spans = exporter.get_finished_spans()
                assert len(spans) == count
                assert all(span.kind == trace.SpanKind.CLIENT and span.name == "HTTP GET" for span in spans)
                (connect_point,) = collected_metrics()[CONNECT_TOTAL]
                assert connect_point.value == count
                assert connect_point.attributes == {SERVER: "model"}
    finally:
        provider.shutdown()


async def test_server_client_labels_samples_with_the_destination_server(collected_metrics, monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    queued = asyncio.Event()
    original = connection_pool._connector_queue_constraint

    def recording(connector):
        queued.set()
        return original(connector)

    monkeypatch.setattr(connection_pool, "_connector_queue_constraint", recording)

    async def blocked(_request):
        entered.set()
        await release.wait()
        return web.json_response({"ok": True})

    async with _lazy_client(monkeypatch, aggregate_limit=1), _serve(blocked) as url:
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="127.0.0.1", port=1),
            global_config_dict=DictConfig(
                {"my_judge": {"resources_servers": {"test": {"host": "127.0.0.1", "port": urlsplit(url).port}}}}
            ),
        )

        async def get_named() -> None:
            response = await server_client.get(server_name="my_judge", url_path="/work")
            assert response.status == 200
            assert await response.json() == {"ok": True}
            assert connection_pool._SERVER_NAME.get() == "external"

        tasks = []
        try:
            tasks.append(asyncio.create_task(get_named()))
            await asyncio.wait_for(entered.wait(), timeout=2)
            tasks.append(asyncio.create_task(get_named()))
            await asyncio.wait_for(queued.wait(), timeout=2)
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)
        finally:
            release.set()
            for task in tasks:
                task.cancel()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    (point,) = _points(collected_metrics)
    assert point.count == 1
    assert point.sum > 0
    assert point.attributes == {
        "nemo.gym.http.destination.server.name": "my_judge",
        "nemo.gym.http.connection_pool.queue_constraint": "total",
        "nemo.gym.http.connection_pool.queue_outcome": "ok",
    }
    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 2
    assert connect_point.attributes == {"nemo.gym.http.destination.server.name": "my_judge"}


@pytest.mark.parametrize("metrics_enabled", [False, True])
@pytest.mark.parametrize("tracing_enabled", [False, True])
@pytest.mark.parametrize("server_name", ["policy_model", "remote_agent_service", None])
@pytest.mark.parametrize("workers", [1, 4])
async def test_lazy_client_labels_first_and_subsequent_attempts(
    collected_metrics, monkeypatch, metrics_enabled: bool, tracing_enabled: bool, server_name: str | None, workers: int
):
    monkeypatch.setattr(nemo_gym.client.http_client, "is_span_group_enabled", lambda _group: tracing_enabled)

    async def immediate(_request):
        return web.json_response({"ok": True})

    async with (
        _lazy_client(monkeypatch, metrics_enabled=metrics_enabled, workers=workers),
        _serve(immediate) as url,
    ):
        for count in (1, 2):
            response = await nemo_gym.client.http_client.request("GET", url, _server_name=server_name)
            assert response.status == 200
            await response.read()
            points = collected_metrics().get(CONNECT_TOTAL, [])
            if metrics_enabled:
                (point,) = points
                assert point.value == count
                assert point.attributes == {"nemo.gym.http.destination.server.name": server_name or "external"}
            else:
                assert points == []
                assert type(nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT.connector) is TCPConnector
            assert _points(collected_metrics) == []
            assert connection_pool._SERVER_NAME.get() == "external"


async def test_request_restores_the_callers_destination_label(collected_metrics, monkeypatch):
    async def immediate(_request):
        return web.json_response({"ok": True})

    async with _lazy_client(monkeypatch), _serve(immediate) as url:
        token = connection_pool.set_server_name("outer")
        try:
            for name in ("policy_model", None):
                response = await nemo_gym.client.http_client.request("GET", url, _server_name=name)
                assert response.status == 200
                await response.read()
                assert connection_pool._SERVER_NAME.get() == "outer"
        finally:
            connection_pool.reset_server_name(token)

    points = collected_metrics()[CONNECT_TOTAL]
    assert {point.attributes[SERVER]: point.value for point in points} == {"policy_model": 1, "external": 1}


async def test_lazy_client_preserves_concurrent_destination_labels(collected_metrics, monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    queued = asyncio.Event()
    original = connection_pool._connector_queue_constraint

    def recording(connector):
        queued.set()
        return original(connector)

    monkeypatch.setattr(connection_pool, "_connector_queue_constraint", recording)

    async def blocked(_request):
        entered.set()
        await release.wait()
        return web.json_response({"ok": True})

    async def get_named(url: str, server_name: str) -> None:
        response = await nemo_gym.client.http_client.request("GET", url, _server_name=server_name)
        assert response.status == 200
        await response.read()
        assert connection_pool._SERVER_NAME.get() == "external"

    async with _lazy_client(monkeypatch, aggregate_limit=1), _serve(blocked) as url:
        tasks = []
        try:
            tasks.append(asyncio.create_task(get_named(url, "policy_model")))
            await asyncio.wait_for(entered.wait(), timeout=1)
            tasks.append(asyncio.create_task(get_named(url, "resources")))
            await asyncio.wait_for(queued.wait(), timeout=1)
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)
        finally:
            release.set()
            for task in tasks:
                task.cancel()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    points = collected_metrics()[CONNECT_TOTAL]
    assert {point.attributes[SERVER]: point.value for point in points} == {"policy_model": 1, "resources": 1}
    (queue_point,) = _points(collected_metrics)
    assert queue_point.attributes[SERVER] == "resources"
    assert queue_point.count == 1


async def test_connect_counter_survives_connector_replacement(collected_metrics, monkeypatch):
    async def immediate(_request):
        return web.json_response({"ok": True})

    async with _serve(immediate) as url:
        async with _client(monkeypatch, limit=2, limit_per_host=2):
            await _get(url)
        async with _client(monkeypatch, limit=2, limit_per_host=2):
            await _get(url)

    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 2


async def test_per_host_limit_records_queue_wait(collected_metrics, monkeypatch):
    async def delayed(_request):
        await asyncio.sleep(0.03)
        return web.json_response({"ok": True})

    async with _serve(delayed) as url, _client(monkeypatch, limit=4, limit_per_host=1):
        await asyncio.gather(*(_get(url) for _ in range(3)))

    points = _points(collected_metrics)
    assert _expanded_attribute(points, CONSTRAINT) == ["per_host", "per_host"]
    queued = [point for point in points if point.attributes[CONSTRAINT] == "per_host"]
    assert sum(point.count for point in queued) == 2
    assert sum(point.sum for point in queued) > 0
    assert all(
        list(point.explicit_bounds) == list(gym_metrics.HTTP_CONNECTION_POOL_QUEUE_DURATION_BOUNDARIES_MS)
        for point in points
    )


async def test_multi_destination_waits_are_attributed_to_the_binding_limit(collected_metrics, monkeypatch):
    release = asyncio.Event()
    entered = asyncio.Queue()
    constraints = asyncio.Queue()
    original = connection_pool._connector_queue_constraint

    def recording(session):
        constraint = original(session)
        constraints.put_nowait(constraint)
        return constraint

    monkeypatch.setattr(connection_pool, "_connector_queue_constraint", recording)

    async def blocked(request):
        entered.put_nowait(request.host)
        await release.wait()
        return web.json_response({"ok": True})

    async with (
        _serve_on("127.0.0.1", blocked) as url_a,
        _serve_on("127.0.0.2", blocked) as url_b,
        _client(monkeypatch, limit=2, limit_per_host=1),
    ):
        tasks = []
        try:
            tasks.append(asyncio.create_task(_get(url_a)))
            await asyncio.wait_for(entered.get(), timeout=2)
            tasks.append(asyncio.create_task(_get(url_a)))
            assert await asyncio.wait_for(constraints.get(), timeout=2) == "per_host"
            tasks.append(asyncio.create_task(_get(url_b)))
            await asyncio.wait_for(entered.get(), timeout=2)
            tasks.append(asyncio.create_task(_get(url_b)))
            assert await asyncio.wait_for(constraints.get(), timeout=2) == "total"
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    assert _expanded_attribute(_points(collected_metrics), CONSTRAINT) == ["per_host", "total"]


async def test_each_queued_redirect_hop_records_its_own_sample(collected_metrics, monkeypatch):
    source_entered = asyncio.Event()
    target_entered = asyncio.Event()
    release_source = asyncio.Event()
    release_target = asyncio.Event()
    constraints = asyncio.Queue()
    original = connection_pool._connector_queue_constraint

    def recording(connector):
        constraint = original(connector)
        constraints.put_nowait(constraint)
        return constraint

    monkeypatch.setattr(connection_pool, "_connector_queue_constraint", recording)

    async def target(_request):
        target_entered.set()
        await release_target.wait()
        return web.json_response({"ok": True})

    async with _serve(target) as target_url:

        async def source(request):
            if request.query.get("redirect"):
                raise web.HTTPFound(location=target_url)
            source_entered.set()
            await release_source.wait()
            return web.json_response({"ok": True})

        async with _serve(source) as source_url, _client(monkeypatch, limit=2, limit_per_host=1):
            tasks = []
            try:
                tasks.append(asyncio.create_task(_get(source_url)))
                await asyncio.wait_for(source_entered.wait(), timeout=2)
                tasks.append(asyncio.create_task(_get(target_url)))
                await asyncio.wait_for(target_entered.wait(), timeout=2)
                tasks.append(asyncio.create_task(_get(f"{source_url}?redirect=1")))
                assert await asyncio.wait_for(constraints.get(), timeout=2) == "total"
                release_source.set()
                assert await asyncio.wait_for(constraints.get(), timeout=2) == "per_host"
                release_target.set()
                await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
            finally:
                release_source.set()
                release_target.set()
                for task in tasks:
                    task.cancel()
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    points = _points(collected_metrics)
    assert _expanded_attribute(points, CONSTRAINT) == ["per_host", "total"]
    assert _expanded_attribute(points, OUTCOME) == ["ok", "ok"]
    assert _expanded_attribute(points, SERVER) == ["model", "model"]
    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 4
    assert connect_point.attributes == {SERVER: "model"}


async def test_queued_timeout_and_retry_record_separate_attempts(collected_metrics, monkeypatch):
    release = asyncio.Event()
    entered = asyncio.Event()
    queued = asyncio.Queue()
    original = connection_pool._connector_queue_constraint

    def recording(session):
        constraint = original(session)
        queued.put_nowait(constraint)
        return constraint

    monkeypatch.setattr(connection_pool, "_connector_queue_constraint", recording)

    async def blocked(_request):
        entered.set()
        await release.wait()
        return web.json_response({"ok": True})

    async with _serve(blocked) as url, _client(monkeypatch, limit=1, limit_per_host=1):
        tasks = []
        try:
            occupying = asyncio.create_task(_get(url))
            tasks.append(occupying)
            await asyncio.wait_for(entered.wait(), timeout=1)

            waiting = asyncio.create_task(_get(url, timeout=ClientTimeout(connect=0.1), _max_connection_retries=2))
            tasks.append(waiting)
            assert await asyncio.wait_for(queued.get(), timeout=1) == "total"
            assert await asyncio.wait_for(queued.get(), timeout=1) == "total"
            release.set()
            await asyncio.wait_for(waiting, timeout=5)
            await asyncio.wait_for(occupying, timeout=5)
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    points = _points(collected_metrics)
    assert _expanded_attribute(points, OUTCOME) == ["abandoned", "ok"]
    assert all(point.attributes[SERVER] == "model" for point in points)
    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 3
    assert connect_point.attributes == {SERVER: "model"}
    timeout_point = next(point for point in points if point.attributes[OUTCOME] == "abandoned")
    assert 50 <= timeout_point.sum <= 250
    assert timeout_point.attributes[CONSTRAINT] == "total"
    retried_point = next(
        point for point in points if point.attributes[OUTCOME] == "ok" and point.attributes[CONSTRAINT] == "total"
    )
    assert retried_point.sum > 0


async def test_cancelled_queue_wait_is_recorded(collected_metrics, monkeypatch):
    release = asyncio.Event()
    entered = asyncio.Event()
    queued = asyncio.Event()
    original = connection_pool._connector_queue_constraint

    def recording(session):
        queued.set()
        return original(session)

    monkeypatch.setattr(connection_pool, "_connector_queue_constraint", recording)

    async def blocked(_request):
        entered.set()
        await release.wait()
        return web.json_response({"ok": True})

    async with _serve(blocked) as url, _client(monkeypatch, limit=1, limit_per_host=1):
        tasks = []
        try:
            occupying = asyncio.create_task(_get(url))
            tasks.append(occupying)
            await asyncio.wait_for(entered.wait(), timeout=1)
            waiting = asyncio.create_task(_get(url))
            tasks.append(waiting)
            await asyncio.wait_for(queued.wait(), timeout=1)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiting, timeout=5)
            release.set()
            await asyncio.wait_for(occupying, timeout=5)
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    cancelled = next(point for point in _points(collected_metrics) if point.attributes[OUTCOME] == "abandoned")
    assert cancelled.sum > 0


async def test_metric_failure_does_not_change_response(collected_metrics, monkeypatch):
    recorder_calls = []

    async def delayed(_request):
        await asyncio.sleep(0.03)
        return web.json_response({"ok": True})

    def failing_recorder(*_args, **kwargs):
        recorder_calls.append(kwargs["queue_outcome"])
        raise RuntimeError("metrics failed")

    monkeypatch.setattr(connection_pool, "record_http_connection_pool_queue_duration", failing_recorder)
    async with _serve(delayed) as url, _client(monkeypatch, limit=1, limit_per_host=1):
        # One attempt per request, so an escaped recorder error fails the request instead of being retried.
        await asyncio.wait_for(
            asyncio.gather(_get(url, _max_connection_retries=1), _get(url, _max_connection_retries=1)), timeout=5
        )

    assert recorder_calls == ["ok"]
    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 2


async def test_connect_override_forwards_new_aiohttp_arguments(collected_metrics, monkeypatch):
    received = {}

    async def base_connect(_self, req, *args, **kwargs):
        received.update(req=req, args=args, kwargs=kwargs)
        return "connection"

    monkeypatch.setattr(TCPConnector, "connect", base_connect)
    connector = connection_pool.QueueTimedTCPConnector()
    try:
        assert await connector.connect("request", [], timeout="timeout", added_in_future=True) == "connection"
    finally:
        await connector.close()

    assert received == {
        "req": "request",
        "args": ([],),
        "kwargs": {"timeout": "timeout", "added_in_future": True},
    }
    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 1


async def test_a_new_connection_records_its_setup_time_and_a_reused_one_does_not(collected_metrics, monkeypatch):
    async def immediate(_request):
        return web.json_response({"ok": True})

    async with _serve(immediate) as url, _client(monkeypatch, limit=2, limit_per_host=2):
        await _get(url)
        await _get(url)  # the pooled connection is reused

    (point,) = collected_metrics()[gym_metrics.HTTP_CONNECTION_POOL_CONNECT_DURATION_INSTRUMENT]
    assert point.count == 1
    assert point.attributes == {gym_metrics.HTTP_CONNECTION_POOL_CONNECT_OUTCOME_ATTRIBUTE: "ok", SERVER: "model"}


async def test_a_refused_connection_records_a_failed_setup(collected_metrics, monkeypatch):
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    async with _client(monkeypatch, limit=2, limit_per_host=2):
        with pytest.raises(Exception):
            await nemo_gym.client.http_client.request(
                "GET", f"http://127.0.0.1:{closed_port}/work", _server_name="model", _max_connection_retries=0
            )

    points = collected_metrics()[gym_metrics.HTTP_CONNECTION_POOL_CONNECT_DURATION_INSTRUMENT]
    assert {point.attributes[gym_metrics.HTTP_CONNECTION_POOL_CONNECT_OUTCOME_ATTRIBUTE] for point in points} == {
        "failed"
    }


def test_create_connection_override_matches_aiohttp_signature():
    base = inspect.signature(TCPConnector._create_connection)
    override = inspect.signature(connection_pool.QueueTimedTCPConnector._create_connection)
    assert list(base.parameters) == list(override.parameters)


def test_queue_wait_override_matches_aiohttp_signature():
    base = inspect.signature(TCPConnector._wait_for_available_connection)
    override = inspect.signature(connection_pool.QueueTimedTCPConnector._wait_for_available_connection)
    assert [(name, parameter.kind, parameter.default) for name, parameter in base.parameters.items()] == [
        (name, parameter.kind, parameter.default) for name, parameter in override.parameters.items()
    ]


def test_unlimited_total_can_only_queue_on_per_host_limit():
    connector = object.__new__(TCPConnector)
    connector._limit = 0
    connector._acquired = set()
    assert connection_pool._connector_queue_constraint(connector) == "per_host"


def test_connector_introspection_failure_is_unknown():
    class _BrokenAcquired:
        def __len__(self):
            raise RuntimeError("aiohttp internals changed")

    connector = object.__new__(TCPConnector)
    connector._limit = 1
    connector._acquired = _BrokenAcquired()
    assert connection_pool._connector_queue_constraint(connector) == "unknown"


def test_destination_count_deduplicates_origins_and_handles_edge_inputs():
    assert connection_pool.destination_count([]) == 0
    assert (
        connection_pool.destination_count(
            [
                "",
                "   ",
                "not-a-url",
                "http:///v1",
                "http://[::1/v1",
                "http://engine:abc/v1",
                "http://engine:99999/v1",
                "ftp://engine/v1",
                "ftp://engine:21/v1",
                "unix:///tmp/vllm.sock",
            ]
        )
        == 0
    )
    assert connection_pool.destination_count("http://127.0.0.1:8000/v1") == 1
    urls = [
        "http://Engine-0:80/v1",
        "http://engine-0/v1/chat/completions",
        "https://engine-0/v1",
        "https://engine-0:443/other",
        "ws://engine-0/v1",
        "ws://engine-0:80/ws",
        "wss://engine-0/v1",
        "wss://engine-0:443/ws",
        "http://[::1]:8000/v1",
        "http://[::1]:8001/v1",
    ]
    # aiohttp ConnectionKey groups per-host pools by (host, port, is_ssl), so http/ws and https/wss share origins.
    assert connection_pool.destination_count(urls) == 4


@pytest.mark.parametrize(
    ("aggregate_total", "aggregate_per_host", "workers", "destinations", "expected"),
    [
        (4096, 1024, 16, 0, connection_pool.ModelServerPoolCapacity(0, 0, 64, "none")),
        (4096, 1024, 16, 1, connection_pool.ModelServerPoolCapacity(1, 64, 64, "per_host")),
        (4096, 1024, 16, 4, connection_pool.ModelServerPoolCapacity(4, 256, 64, "both")),
        (4096, 1024, 16, 16, connection_pool.ModelServerPoolCapacity(16, 256, 64, "total")),
        (8192, 2048, 16, 16, connection_pool.ModelServerPoolCapacity(16, 512, 128, "total")),
        (16, 64, 1, 1, connection_pool.ModelServerPoolCapacity(1, 16, 16, "total")),
        (0, 0, 4, 8, connection_pool.ModelServerPoolCapacity(8, 0, 0, "unlimited")),
        (256, 0, 4, 8, connection_pool.ModelServerPoolCapacity(8, 64, 64, "total")),
        (0, 64, 4, 8, connection_pool.ModelServerPoolCapacity(8, 128, 16, "per_host")),
        # Integer-division edge cases with non-divisible worker counts (100 // 3 = 33, 50 // 3 = 16).
        (100, 50, 3, 2, connection_pool.ModelServerPoolCapacity(2, 32, 16, "per_host")),
        (100, 50, 3, 3, connection_pool.ModelServerPoolCapacity(3, 33, 16, "total")),
        (99, 33, 3, 3, connection_pool.ModelServerPoolCapacity(3, 33, 11, "both")),
    ],
)
def test_model_server_pool_capacity_across_topologies(
    aggregate_total: int,
    aggregate_per_host: int,
    workers: int,
    destinations: int,
    expected: connection_pool.ModelServerPoolCapacity,
):
    cfg = GlobalAIOHTTPAsyncClientConfig(
        global_aiohttp_connector_limit=aggregate_total,
        global_aiohttp_connector_limit_per_host=aggregate_per_host,
    )
    capacity = connection_pool.connection_pool_capacity(cfg, workers)
    assert connection_pool.model_server_pool_capacity(capacity, destinations) == expected


def test_model_server_pool_capacity_rejects_negative_destinations(monkeypatch: pytest.MonkeyPatch):
    capacity = connection_pool.connection_pool_capacity(GlobalAIOHTTPAsyncClientConfig(), 1)
    with pytest.raises(ValueError, match="cannot be negative"):
        connection_pool.model_server_pool_capacity(capacity, -1)
    with pytest.raises(ValueError, match="cannot be negative"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model",
            GlobalAIOHTTPAsyncClientConfig(),
            capacity,
            -1,
        )
    with pytest.raises(ValueError, match="Connector limits cannot be negative"):
        connection_pool.model_server_pool_capacity(
            connection_pool.ConnectionPoolCapacity(1, -1, 64, None, None),
            1,
        )
    with pytest.raises(ValueError, match="Connector limits cannot be negative"):
        connection_pool.model_server_pool_capacity(
            connection_pool.ConnectionPoolCapacity(1, 64, -1, None, None),
            1,
        )
    monkeypatch.setattr(connection_pool, "_REPORTED_CAPACITIES", set())
    monkeypatch.setattr(connection_pool, "_REPORTED_MODEL_SERVER_STATES", {})
    with pytest.raises(ValueError, match="Connector limits cannot be negative"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model",
            GlobalAIOHTTPAsyncClientConfig(),
            connection_pool.ConnectionPoolCapacity(1, -1, 64, None, None),
            1,
        )
    assert connection_pool._REPORTED_MODEL_SERVER_STATES == {}
    assert connection_pool._REPORTED_CAPACITIES == set()


def test_report_model_server_pool_capacity_warns_on_total_and_single_engine_oversubscription(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = GlobalAIOHTTPAsyncClientConfig(
        global_aiohttp_connector_limit=4096,
        global_aiohttp_connector_limit_per_host=1024,
        global_aiohttp_intended_concurrency=8192,
        global_aiohttp_intended_concurrency_per_host=2048,
    )
    capacity = connection_pool.connection_pool_capacity(cfg, workers=16)
    monkeypatch.setattr(connection_pool, "_REPORTED_CAPACITIES", set())
    monkeypatch.setattr(connection_pool, "_REPORTED_MODEL_SERVER_STATES", {})
    # 900 > intended_per_worker (512), but < 2 * 512 (1024 bidirectional proxy sockets).
    monkeypatch.setattr(connection_pool.resource, "getrlimit", lambda _res: (900, 65535))
    monkeypatch.setattr(connection_pool, "_ephemeral_port_capacity", lambda: 1000)

    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model", cfg, capacity, destinations=16, visible=True, reason="startup"
        )
        # Duplicate call with identical parameters is suppressed.
        connection_pool.report_model_server_pool_capacity(
            "policy_model", cfg, capacity, destinations=16, visible=True, reason="startup"
        )
        # Startup also suppresses a duplicate generic report for the same process group.
        connection_pool.report_connection_pool_capacity(cfg, capacity, visible=True)

    out = capsys.readouterr().out
    assert out.count("model server aiohttp pool capacity for 'policy_model' (startup):") == 1
    assert "aiohttp connection pool capacity for this server/CLI process group" not in out
    assert "workers=16 destinations=16" in out
    assert "uniform_fanout_capacity=256 binding_limit=total" in out
    assert "intended per-worker concurrency 512 exceeds uniform model server fan-out capacity 256" in caplog.text
    assert "bound by total: effective_total=256, effective_per_host=64" in caplog.text
    assert "intended per-host concurrency 128 exceeds effective per-destination limit 64" in caplog.text
    assert "aiohttp file-descriptor capacity may be exhausted:" in caplog.text
    assert (
        "intended per-worker concurrency 512 (~1024 inbound + outbound HTTP sockets) "
        "can exhaust the file-descriptor soft limit 900"
    ) in caplog.text
    assert "aggregate per-destination concurrency 2048 exceeds the approximate per-destination" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model", cfg, capacity, destinations=1, visible=False, reason="rebind"
        )
    assert "model server aiohttp pool capacity for 'policy_model' (rebind):" in caplog.text
    assert "uniform_fanout_capacity=64 binding_limit=per_host" in caplog.text
    assert "bound by per_host: effective_total=256, effective_per_host=64" in caplog.text

    # Calling with deduplicate=False re-emits even when the capacity state is unchanged.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model", cfg, capacity, destinations=1, visible=False, reason="rebind", deduplicate=False
        )
    assert "model server aiohttp pool capacity for 'policy_model' (rebind):" in caplog.text

    # State transitions 1 -> 4 -> 1 re-emit diagnostics when collapsing back to 1.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model", cfg, capacity, destinations=4, visible=False, reason="rebind"
        )
    assert "destinations=4" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model", cfg, capacity, destinations=1, visible=False, reason="rebind"
        )
    assert "destinations=1" in caplog.text
    assert "bound by per_host: effective_total=256, effective_per_host=64" in caplog.text


def test_report_model_server_pool_capacity_skips_zero_destinations_and_stays_quiet_when_right_sized(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = GlobalAIOHTTPAsyncClientConfig(
        global_aiohttp_connector_limit=8192,
        global_aiohttp_connector_limit_per_host=2048,
        global_aiohttp_intended_concurrency=8192,
    )
    capacity = connection_pool.connection_pool_capacity(cfg, workers=16)
    monkeypatch.setattr(connection_pool, "_REPORTED_CAPACITIES", set())
    monkeypatch.setattr(connection_pool, "_REPORTED_MODEL_SERVER_STATES", {})
    monkeypatch.setattr(connection_pool.resource, "getrlimit", lambda _res: (65535, 65535))
    monkeypatch.setattr(connection_pool, "_ephemeral_port_capacity", lambda: 28232)

    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity("policy_model", cfg, capacity, destinations=0)
        assert caplog.records == []
        connection_pool.report_model_server_pool_capacity("policy_model", cfg, capacity, destinations=16)

    assert "uniform_fanout_capacity=512 binding_limit=total" in caplog.text
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


def test_report_model_server_pool_capacity_integer_division_and_ephemeral_port_boundaries(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    # Aggregate intended (100) equals aggregate total (100), but floor(100/3)=33, floor(50/3)=16,
    # fanout=32, and ceil(100/3)=34 > 32, so per-worker capacity must still warn.
    cfg = GlobalAIOHTTPAsyncClientConfig(
        global_aiohttp_connector_limit=100,
        global_aiohttp_connector_limit_per_host=50,
        global_aiohttp_intended_concurrency=100,
    )
    capacity = connection_pool.connection_pool_capacity(cfg, workers=3)
    monkeypatch.setattr(connection_pool, "_REPORTED_CAPACITIES", set())
    monkeypatch.setattr(connection_pool, "_REPORTED_MODEL_SERVER_STATES", {})
    monkeypatch.setattr(connection_pool.resource, "getrlimit", lambda _res: (68, 65535))
    monkeypatch.setattr(connection_pool, "_ephemeral_port_capacity", lambda: 100)

    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity(
            "policy_model",
            cfg,
            capacity,
            destinations=2,
            visible=True,
            reason="rebind",
            line_prefix="(policy_model) ",
        )

    out = capsys.readouterr().out
    assert out.startswith("(policy_model) model server aiohttp pool capacity for 'policy_model' (rebind):")
    assert "uniform_fanout_capacity=32 binding_limit=per_host" in out
    assert "(policy_model) model server 'policy_model' aiohttp connection pool may queue" in caplog.text
    assert "intended per-worker concurrency 34 exceeds uniform model server fan-out capacity 32" in caplog.text
    assert "global_aiohttp_intended_concurrency / global_aiohttp_intended_concurrency_per_host" in caplog.text
    assert "(policy_model) aiohttp file-descriptor capacity may be exhausted:" in caplog.text
    assert "intended per-worker concurrency 34 (~68 inbound + outbound HTTP sockets)" in caplog.text

    # Non-divisible destinations boundary for ephemeral_ports: ceil(300 / 3) == 100 (ok), ceil(301 / 3) == 101 (warn).
    exact_cfg = GlobalAIOHTTPAsyncClientConfig(
        global_aiohttp_connector_limit=900,
        global_aiohttp_connector_limit_per_host=900,
        global_aiohttp_intended_concurrency=300,
    )
    exact_cap = connection_pool.connection_pool_capacity(exact_cfg, workers=3)
    monkeypatch.setattr(connection_pool.resource, "getrlimit", lambda _res: (65535, 65535))
    monkeypatch.setattr(connection_pool, "_REPORTED_MODEL_SERVER_STATES", {})
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity("policy_model", exact_cfg, exact_cap, destinations=3)
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)

    over_cfg = GlobalAIOHTTPAsyncClientConfig(
        global_aiohttp_connector_limit=900,
        global_aiohttp_connector_limit_per_host=900,
        global_aiohttp_intended_concurrency=301,
    )
    over_cap = connection_pool.connection_pool_capacity(over_cfg, workers=3)
    monkeypatch.setattr(connection_pool, "_REPORTED_MODEL_SERVER_STATES", {})
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nemo_gym.telemetry.connection_pool"):
        connection_pool.report_model_server_pool_capacity("policy_model", over_cfg, over_cap, destinations=3)
    assert "aggregate per-destination concurrency 101 exceeds the approximate per-destination" in caplog.text


async def test_model_server_openai_clients_attribute_uniform_total_and_skewed_per_host_waits(
    collected_metrics, monkeypatch: pytest.MonkeyPatch
):
    release = asyncio.Event()
    entered = asyncio.Queue()
    constraints = asyncio.Queue()
    original = connection_pool._connector_queue_constraint

    def recording(connector):
        constraint = original(connector)
        constraints.put_nowait(constraint)
        return constraint

    monkeypatch.setattr(connection_pool, "_connector_queue_constraint", recording)

    completion = {
        "id": "chatcmpl-proxy",
        "object": "chat.completion",
        "created": 0,
        "model": "qwen",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
    }

    @asynccontextmanager
    async def serve_engine(host: str):
        async def chat_handler(request: web.Request) -> web.Response:
            await request.read()
            entered.put_nowait(host)
            await release.wait()
            return web.json_response(completion)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            yield f"http://{host}:{port}/v1"
        finally:
            await runner.cleanup()

    async with (
        serve_engine("127.0.0.1") as url_0,
        serve_engine("127.0.0.2") as url_1,
        serve_engine("127.0.0.3") as url_2,
        _client(monkeypatch, limit=2, limit_per_host=1),
    ):
        clients = [
            NeMoGymAsyncOpenAI(base_url=url, api_key="k", server_name="policy_model", max_rate_limit_wait_seconds=0)
            for url in (url_0, url_1, url_2)
        ]
        call = dict(model="qwen", messages=[{"role": "user", "content": "hi"}])
        tasks = []
        try:
            # Skewed affinity onto engine 0 binds on per_host (1) while total (2) still has headroom.
            tasks.append(asyncio.create_task(clients[0].create_chat_completion(**call)))
            await asyncio.wait_for(entered.get(), timeout=2)
            tasks.append(asyncio.create_task(clients[0].create_chat_completion(**call)))
            assert await asyncio.wait_for(constraints.get(), timeout=2) == "per_host"

            # Spreading across engines 1 and 2 fills total (2) and binds engine 2 on total before its per_host limit.
            tasks.append(asyncio.create_task(clients[1].create_chat_completion(**call)))
            await asyncio.wait_for(entered.get(), timeout=2)
            tasks.append(asyncio.create_task(clients[2].create_chat_completion(**call)))
            assert await asyncio.wait_for(constraints.get(), timeout=2) == "total"

            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    points = _points(collected_metrics)
    assert _expanded_attribute(points, CONSTRAINT) == ["per_host", "total"]
    assert _expanded_attribute(points, SERVER) == ["policy_model", "policy_model"]
    (connect_point,) = collected_metrics()[CONNECT_TOTAL]
    assert connect_point.value == 4
    assert connect_point.attributes == {SERVER: "policy_model"}
