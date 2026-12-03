# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stream whose headers went out before its backend finished still delivers the request's failure report."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from fastapi import Body
from fastapi.testclient import TestClient

from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.failure_records import FailureBoundary
from nemo_gym.core.failure_transport import (
    FailureHeader,
    StreamFailureReportReader,
    observe_failure,
    report_for_current_request,
)
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.models.base_responses_api_model import BaseResponsesAPIModelConfig
from nemo_gym.models.model_call_capture import _reconstruct_anthropic_sse
from tests.unit_tests.models.test_chat_completions_streaming import _EchoChatModel
from tests.unit_tests.models.test_responses_api_model_streaming import _EchoModel


_KEEPALIVE_S = 0.005
MESSAGES_BODY = {"model": "claude-x", "max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hi"}]}


def _model_event(reason: str, attempt: str) -> NgFailureEvent:
    return NgFailureEvent(
        boundary=FailureBoundary.MODEL,
        failure_kind="model_request_error",
        failure_reason=reason,
        operation="model_request",
        attempt_id=attempt,
        http_status=503,
    )


RECOVERED = _model_event("recovered 503", "a1")
FINAL = _model_event("final 503", "a2")


class _LateResponses(_EchoModel):
    fail: bool = False

    async def responses(self, body=Body()):
        if (keepalive_sent := getattr(self, "_keepalive_sent", None)) is not None:
            async with asyncio.timeout(30):
                await keepalive_sent.wait()
        observe_failure(RECOVERED)
        if self.fail:
            raise FINAL
        return await super().responses(body)


class _LateChat(_EchoChatModel):
    fail: bool = False

    async def chat_completions(self, body=Body()):
        if (keepalive_sent := getattr(self, "_keepalive_sent", None)) is not None:
            async with asyncio.timeout(30):
                await keepalive_sent.wait()
        observe_failure(RECOVERED)
        if self.fail:
            raise FINAL
        return await super().chat_completions(body)


def _client(model_cls, *, fail: bool, wait_for_keepalive: bool = False, **config) -> TestClient:
    server = model_cls(
        config=BaseResponsesAPIModelConfig(host="0.0.0.0", port=8099, entrypoint="", name="", **config),
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )
    object.__setattr__(server, "fail", fail)
    app = server.setup_webserver()
    server.setup_exception_middleware(app)
    if not wait_for_keepalive:
        return TestClient(app)
    return _keepalive_client(server, app)


def _keepalive_client(server, app) -> TestClient:
    """Run a scripted backend only after its real streaming response has opened."""
    keepalive_sent = asyncio.Event()
    object.__setattr__(server, "_keepalive_sent", keepalive_sent)

    async def gated_app(scope, receive, send):
        async def send_and_release(message):
            await send(message)
            # Sleeping cannot order backend completion after headers on a loaded runner.
            # Release only after the real stream has sent its first keepalive.
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                if b"response.in_progress" in body or body.startswith(b": keep-alive"):
                    keepalive_sent.set()

        await app(scope, receive, send_and_release)

    return TestClient(gated_app)


def _payloads(text: str) -> list[dict]:
    return [
        json.loads(line[len("data: ") :])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def _assert_report(payload: dict, *, final: bool) -> None:
    report = FailureHeader.decode_stream_event(payload)
    assert report is not None and not report.omitted
    assert RECOVERED.event_id in report.events
    # A recovered attempt is an observation; only the error that ended the request is its failure.
    assert report.failure_id == (FINAL.event_id if final else None)


@pytest.mark.parametrize("fail", [False, True])
def test_a_keepalive_responses_stream_reports_late_failures_on_its_terminal_event(fail: bool) -> None:
    client = _client(_LateResponses, fail=fail, wait_for_keepalive=True, stream_keepalive_s=_KEEPALIVE_S)
    reply = client.post("/v1/responses", json={"stream": True, "input": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 200
    events = _payloads(reply.text)
    assert events[1]["type"] == "response.in_progress", "keepalives opened the stream before the backend finished"
    # The header went out first, so it cannot hold what the backend observed later.
    assert FailureHeader.decode(reply.headers) is None
    terminal = events[-1]
    assert terminal["type"] == ("response.failed" if fail else "response.completed")
    _assert_report(terminal, final=fail)
    assert all(FailureHeader.STREAM_FIELD not in event for event in events[:-1])


@pytest.mark.parametrize("fail", [False, True])
def test_a_keepalive_chat_stream_reports_late_failures_on_its_last_event(monkeypatch, fail: bool) -> None:
    monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", _KEEPALIVE_S)
    client = _client(_LateChat, fail=fail, wait_for_keepalive=True)
    reply = client.post("/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 200
    assert reply.text.startswith(": keep-alive\n\n"), "a keepalive went out before the backend finished"
    assert FailureHeader.decode(reply.headers) is None
    payloads = _payloads(reply.text)
    if fail:
        [error] = payloads
        assert "error" in error
        _assert_report(error, final=True)
    else:
        assert reply.text.endswith("data: [DONE]\n\n")
        _assert_report(payloads[-1], final=False)
        assert all(FailureHeader.STREAM_FIELD not in payload for payload in payloads[:-1])
        assert "".join(
            (choice.get("delta") or {}).get("content") or "" for payload in payloads for choice in payload["choices"]
        )


@pytest.mark.parametrize("fail", [False, True])
def test_a_keepalive_messages_stream_reports_late_failures_on_its_last_event(monkeypatch, fail: bool) -> None:
    buffered = _client(_LateResponses, fail=False).post("/v1/messages", json=MESSAGES_BODY)
    monkeypatch.setattr("nemo_gym.models.base_responses_api_model._MESSAGES_KEEPALIVE_SECONDS", _KEEPALIVE_S)
    client = _client(_LateResponses, fail=fail, wait_for_keepalive=True)
    reply = client.post("/v1/messages", json=MESSAGES_BODY)
    assert reply.status_code == 200
    assert reply.text.startswith(": keep-alive\n\n"), "a keepalive went out before the backend finished"
    # The header went out first, so it cannot hold what the backend observed later.
    assert FailureHeader.decode(reply.headers) is None
    payloads = _payloads(reply.text)
    if fail:
        [error] = payloads
        assert error["type"] == "error" and error["error"]["type"] == "api_error"
    else:
        assert payloads[-1]["type"] == "message_stop"
        # The report adds a field to message_stop; the message and its usage are what the buffered path sends, under
        # the id this call's response was given.
        streamed, expected = _reconstruct_anthropic_sse(payloads), _reconstruct_anthropic_sse(_payloads(buffered.text))
        assert streamed.pop("id").startswith("resp_") and expected.pop("id").startswith("resp_")
        assert streamed["usage"] and streamed == expected
    _assert_report(payloads[-1], final=fail)
    assert all(FailureHeader.STREAM_FIELD not in payload for payload in payloads[:-1])
    # A caller reading the body recovers the late observation once, and a failure only from a call that failed.
    reader = StreamFailureReportReader()
    reader.feed(reply.content)
    assert reader.finish() == FailureHeader.decode_stream_event(payloads[-1])


def test_the_reader_takes_messages_reports_only_from_the_events_that_end_the_stream() -> None:
    field = FailureHeader.STREAM_FIELD
    report = report_for_current_request(RECOVERED).model_dump(mode="json")
    error = {"type": "error", "error": {"type": "api_error", "message": "HTTP 503: unavailable"}}
    for payload, accepted in (
        ({"type": "message_stop"}, True),
        (error, True),
        ({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}, False),
        ({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}, False),
        # A Responses error event has no error object.
        ({"type": "error", "code": "server_error", "message": "failed"}, False),
    ):
        reader = StreamFailureReportReader()
        reader.feed(f"event: {payload['type']}\ndata: {json.dumps({**payload, field: report})}\n\n".encode())
        read = reader.finish()
        assert read is not None
        if accepted:
            assert not read.omitted and RECOVERED.event_id in read.events
        else:
            assert read.omitted and not read.events


def test_a_stream_report_that_is_invalid_or_too_large_stays_omitted() -> None:
    assert FailureHeader.decode_stream_event({"x": 1}) is None
    assert FailureHeader.decode_stream_event({FailureHeader.STREAM_FIELD: {"events": "bad"}}).omitted
    assert FailureHeader.decode_stream_event({FailureHeader.STREAM_FIELD: {"omitted": True}}).omitted


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_the_codex_relay_observes_the_report_a_keepalive_stream_ends_with(monkeypatch, fail: bool) -> None:
    """Producer bytes from the real model server, relayed by the real Codex proxy into the serving request's log."""
    from aiohttp import ClientSession, web

    from nemo_gym.core.failure_transport import RequestFailureLog
    from responses_api_agents.codex_agent.transport import rate_limit_proxy

    produced = _client(_LateResponses, fail=fail, wait_for_keepalive=True, stream_keepalive_s=_KEEPALIVE_S).post(
        "/v1/responses", json={"stream": True, "input": [{"role": "user", "content": "hi"}]}
    )
    body = produced.content
    import nemo_gym.client.http_client as http_client

    # The relay's central client must belong to this test's event loop, not the TestClient's.
    monkeypatch.setattr(http_client, "_GLOBAL_AIOHTTP_CLIENT", None)

    async def upstream_handler(request: web.Request) -> web.StreamResponse:
        reply = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await reply.prepare(request)
        for start in range(0, len(body), 37):  # arbitrary chunk boundaries
            await reply.write(body[start : start + 37])
        await reply.write_eof()
        return reply

    app = web.Application()
    app.router.add_post("/v1/responses", upstream_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        with RequestFailureLog.capture() as log:
            async with rate_limit_proxy(f"http://127.0.0.1:{port}/v1", "invocation") as proxy:
                async with ClientSession() as session:
                    async with session.post(f"{proxy}/responses", data=b"{}") as relayed:
                        assert await relayed.read() == body  # the relay changes no byte
    finally:
        await runner.cleanup()
    # Recovered and final model failures are observations of the serving request, never its own failure.
    assert log.report.failure_id is None
    assert RECOVERED.event_id in log.report.events
    assert (FINAL.event_id in log.report.events) is fail


def test_the_reader_keeps_malformed_and_omitted_reports_unaccepted() -> None:
    from nemo_gym.core.failure_transport import StreamFailureReportReader

    field = FailureHeader.STREAM_FIELD
    for line, omitted in (
        (b'data: {"type": "response.completed", "' + field.encode() + b'": {"omitted": true}}\n', True),
        (b'data: {"type": "response.completed", "' + field.encode() + b'": {"events": 3}}\n', True),
        (b'data: {"' + field.encode() + b'": truncated\n', True),
        (b'data: {"type": "response.completed"}\n', None),
    ):
        reader = StreamFailureReportReader()
        reader.feed(line)
        assert (None if reader.report is None else reader.report.omitted) is omitted


@pytest.mark.parametrize("chunk_size", [65536, 4093, None], ids=["64k-chunks", "odd-chunks", "one-chunk"])
def test_a_large_event_is_omitted_only_when_it_carries_a_report(chunk_size: int | None) -> None:
    """An event over the line bound is skipped; only one that carries the report field loses evidence. The lines
    after it are still framed and read."""
    from nemo_gym.core.failure_transport import StreamFailureReportReader

    field = FailureHeader.STREAM_FIELD
    large = "x" * (StreamFailureReportReader._MAX_LINE_BYTES + 10)
    clean = b"data: " + json.dumps({"type": "response.completed", "response": {"text": large}}).encode() + b"\n"
    reported = _report_with_compact_size(FailureHeader.MAX_BYTES)
    terminal = (
        b"data: "
        + json.dumps({"type": "response.completed", field: FailureHeader.stream_value(reported)}).encode()
        + b"\n"
    )
    carrying = b"data: " + json.dumps({"type": "response.completed", "text": large, field: {}}).encode() + b"\n"
    # A successful event whose answer text only mentions the field name carries no report.
    mentions = (
        b"data: "
        + json.dumps({"type": "response.completed", "text": f'{large} "{field}": {{}} and {field}'}).encode()
        + b"\n"
    )

    def read(body: bytes) -> StreamFailureReportReader:
        reader = StreamFailureReportReader()
        step = chunk_size or len(body)
        for offset in range(0, len(body), step):
            reader.feed(body[offset : offset + step])
        reader.finish()
        return reader

    assert read(clean + b"data: [DONE]\n").report is None
    assert read(clean + terminal).report == reported
    assert read(carrying).report.omitted
    assert read(mentions + b"data: [DONE]\n").report is None
    # The field split across two chunks, after the line went over the bound, is still found.
    split = StreamFailureReportReader()
    cut = carrying.index(field.encode()) + 3
    split.feed(carrying[:cut])
    split.feed(carrying[cut:])
    assert split.report.omitted


def test_invalid_terminal_report_locations_are_omitted() -> None:
    from nemo_gym.core.failure_transport import RequestFailureLog, StreamFailureReportReader

    field = FailureHeader.STREAM_FIELD
    assert FailureHeader.decode_stream_event({field: None}).omitted
    reader = StreamFailureReportReader()
    reader.feed(b'data: {"type": "response.in_progress", "' + field.encode() + b'": {"omitted": false}}\n')
    assert reader.report.omitted  # an explicit report at an unsupported location is not silently discarded
    reader.feed(b'data: {"type": "response.output_text.delta", "delta": "' + field.encode() + b'"}\n')
    assert reader.report.omitted  # content cannot clear an earlier omission
    clean = StreamFailureReportReader()
    clean.feed(b'data: {"type": "response.output_text.delta", "delta": "' + field.encode() + b'"}\n')
    assert clean.report is None
    cut = StreamFailureReportReader()
    cut.feed(b'data: {"type": "response.failed", "' + field.encode() + b'": {"events": {')
    with RequestFailureLog.capture() as log:
        cut.observe()  # the stream ended inside the report's line
    assert log.report.omitted


@pytest.mark.parametrize("fail", [False, True])
def test_a_buffered_responses_stream_selects_its_failure_in_the_reply_header(fail: bool) -> None:
    # Without keepalives the backend finishes before any byte is sent, so the header can still carry the report.
    client = _client(_LateResponses, fail=fail)
    reply = client.post("/v1/responses", json={"stream": True, "input": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 200
    events = _payloads(reply.text)
    assert events[-1]["type"] == ("response.failed" if fail else "response.completed")
    report = FailureHeader.decode(reply.headers)
    assert report is not None and not report.omitted
    assert report.failure_id == (FINAL.event_id if fail else None)
    assert list(report.events).count(RECOVERED.event_id) == 1


def _report_with_compact_size(size: int):
    from nemo_gym.core.typed_exceptions import failure_report_for

    def report(padding: int):
        cause = _model_event("c" * 1800, "c1")
        final = NgFailureEvent(
            boundary=FailureBoundary.AGENT,
            failure_kind="agent_route_failed",
            failure_reason="r" * padding,
            operation="agent.run",
        )
        final.__cause__ = cause
        return failure_report_for(final)

    def compact(value) -> int:
        return len(json.dumps(value.model_dump(mode="json"), ensure_ascii=True, separators=(",", ":")))

    padding = 100
    padding += size - compact(report(padding))
    built = report(padding)
    assert compact(built) == size
    return built


def test_a_stream_report_within_the_compact_budget_is_decoded_intact() -> None:
    from nemo_gym.core.failure_transport import StreamFailureReportReader

    field = FailureHeader.STREAM_FIELD
    fits = _report_with_compact_size(FailureHeader.MAX_BYTES)
    value = FailureHeader.stream_value(fits)
    assert len(json.dumps(value, ensure_ascii=True)) > FailureHeader.MAX_BYTES, "spaced form exceeds the budget"
    assert FailureHeader.decode_stream_event({field: value}) == fits
    reader = StreamFailureReportReader()
    reader.feed(b"data: " + json.dumps({"type": "response.completed", field: value}).encode() + b"\n")
    assert reader.report == fits
    # One byte over the budget is still omitted, by the producer and by the reader.
    over = _report_with_compact_size(FailureHeader.MAX_BYTES + 1)
    assert FailureHeader.stream_value(over) == {"omitted": True}
    assert FailureHeader.decode_stream_event({field: over.model_dump(mode="json")}).omitted
