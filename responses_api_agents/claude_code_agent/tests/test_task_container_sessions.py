# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in sandbox-session settings for running Claude Code as a harness started in the task container."""

import asyncio
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    AgentOutcomePolicyConfig,
    OutcomeAction,
    agent_outcome_credentials_rejected,
    agent_outcome_policy,
)
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.trajectory import AgentInvocation
from responses_api_agents.claude_code_agent import app
from responses_api_agents.claude_code_agent import sandbox as adapter
from responses_api_agents.claude_code_agent.system_dependencies import system_dependencies_command
from responses_api_agents.claude_code_agent.tests.test_sandbox import agent, result, seed


RESULT = json.dumps({"type": "result", "subtype": "success", "is_error": False, "usage": {"input_tokens": 1}})


def sandbox_session(runtime_info=None):
    """A sandbox session before its activation."""
    return adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            session_dir="/tmp/session",
            workdir="/app",
            cleanup={"timed_out": False, "return_code": 0, "cleanup_confirmed": True},
            cleanup_receipt_missing=False,
            launch_return_code=0,
            artifacts=None,
        ),
        runtime_info=runtime_info,
    )


async def launch(
    monkeypatch,
    instance,
    prompt="Fix the code",
    result=RESULT,
    metadata=None,
    runtime_info=None,
    *,
    state=None,
    transcripts=None,
):
    """Run one sandbox activation with a stubbed execution; return the runner input and response.

    The execution returns ``result`` as the CLI's events and ``transcripts`` as the archive of its native
    transcripts. A ``state`` from ``sandbox_session`` holds the activation's observations afterwards. Without a
    ``state``, the session is built with ``runtime_info``.
    """
    state = state or sandbox_session(runtime_info)
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(result, transcripts))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    body = NeMoGymResponseCreateParamsNonStreaming(input=prompt, metadata=metadata)
    response = await instance._sandbox_response(state, body, prompt=prompt, system=None)
    return execute.await_args.args[0], response


def transcript_archive(record):
    """The archive of native transcripts that a sandbox session collects, with a transcript of one record."""
    transcript = json.dumps(record).encode()
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        info = tarfile.TarInfo("projects/work/session.jsonl")
        info.size = len(transcript)
        archive.addfile(info, io.BytesIO(transcript))
    return archive_bytes.getvalue()


# The record that Claude Code 2.1.312 writes for the prompt into a session's transcript, with the fields that the
# observation extraction reads from it. One record of a session is the smallest transcript from which the extraction
# builds an invocation.
PROMPT_RECORD = {"type": "user", "sessionId": "session", "message": {"role": "user", "content": "Fix the code"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("on_stdin", [False, True])
async def test_instruction_reaches_the_cli_on_stdin_when_configured(monkeypatch, on_stdin):
    instance = agent(anthropic_base_url="https://model.example", instruction_on_stdin=on_stdin)
    payload, response = await launch(monkeypatch, instance, prompt="Fix the 'parser'")
    assert response.status == "completed"
    command = payload["command"]
    assert command[0] == "/runtime/claude"
    if on_stdin:
        # `claude -p` with no instruction argument reads it from stdin.
        assert "--" not in command
        assert not any("parser" in argument for argument in command)
        assert payload["prompt"] == "Fix the 'parser'"
    else:
        assert command[-2:] == ["--", "Fix the 'parser'"]
        assert "prompt" not in payload


def failed_result(**fields):
    """The result event of a turn that Claude Code ended with an error."""
    return json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "API Error", **fields})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "outcome", "code", "action"),
    [
        (
            {"terminal_reason": "api_error", "api_error_status": 400},
            {"failure_kind": "model_request_error", "status_code": 400},
            "server_error",
            OutcomeAction.VERIFY,
        ),
        (
            {"terminal_reason": "image_error", "api_error_status": 413},
            {"failure_kind": "model_request_error", "status_code": 413},
            "server_error",
            OutcomeAction.VERIFY,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": 401},
            {"failure_kind": "model_request_error", "status_code": 401},
            "server_error",
            OutcomeAction.FAIL,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": 429},
            {"failure_kind": "model_request_error", "status_code": 429},
            "rate_limit_exceeded",
            OutcomeAction.RETRY,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": 503},
            {"failure_kind": "model_request_error", "status_code": 503},
            "server_error",
            OutcomeAction.RETRY,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": None},
            {"failure_kind": "model_transport_error"},
            "server_error",
            OutcomeAction.RETRY,
        ),
        # The status of a failed request names the cause, also beside the terminal reason `blocking_limit`.
        (
            {"terminal_reason": "blocking_limit", "api_error_status": 503},
            {"failure_kind": "model_request_error", "status_code": 503},
            "server_error",
            OutcomeAction.RETRY,
        ),
        # This event is not one of Claude Code's. The status names the cause, also beside the terminal reason
        # `rapid_refill_breaker` and the `api_error` that Claude Code states with it.
        (
            {"terminal_reason": "rapid_refill_breaker", "api_error": "autocompact_thrashing", "api_error_status": 503},
            {"failure_kind": "model_request_error", "status_code": 503},
            "server_error",
            OutcomeAction.RETRY,
        ),
    ],
    ids=[
        "400",
        "413",
        "401",
        "429",
        "503",
        "no response",
        "503 with the terminal reason blocking_limit",
        "503 with the terminal reason rapid_refill_breaker",
    ],
)
async def test_failed_model_request_is_reported_with_its_cause(monkeypatch, fields, outcome, code, action):
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=failed_result(**fields))
    assert response.status == "failed"
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == outcome
    assert (response.error.code, response.error.message) == (code, "API Error")
    assert agent_outcome_policy(response) == action


# The result event of a turn in which every reply stopped at the per-call output cap. Claude Code 2.1.312 wrote it
# after four replies with the stop reason `max_tokens`: the first one and three that answered its request to resume.
OUTPUT_LIMIT_RESULT = failed_result(
    terminal_reason="api_error",
    api_error_status=None,
    api_error="max_output_tokens",
    result=(
        "API Error: Claude's response exceeded the 32000 output token maximum. To configure this behavior, set the "
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable."
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    # The second event is not one of Claude Code's. The output cap names the cause, also beside the terminal reason
    # `blocking_limit`.
    [OUTPUT_LIMIT_RESULT, json.dumps(json.loads(OUTPUT_LIMIT_RESULT) | {"terminal_reason": "blocking_limit"})],
    ids=["Claude Code's event", "the same event with the terminal reason blocking_limit"],
)
async def test_turn_that_ended_at_the_output_cap_is_incomplete(monkeypatch, result):
    instance = agent(anthropic_base_url="https://model.example")
    state = sandbox_session()
    transcripts = transcript_archive(PROMPT_RECORD)
    _, response = await launch(monkeypatch, instance, result=result, state=state, transcripts=transcripts)
    assert response.status == "incomplete"
    assert response.incomplete_details.reason == "max_output_tokens"
    # The limit is named, and every request of that turn got a response, so the turn is no transport error.
    assert response.error is None
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {"failure_kind": "model_output_limit"}
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    _, metadata = app.parse_stream_json(result)
    assert instance.classify_outcome(metadata).failure_kind == "model_output_limit"
    # The invocation that the observation extraction builds from the transcript states the same ending.
    invocation = next(record for record in state.observations.records if isinstance(record, AgentInvocation))
    assert (invocation.status, invocation.error_type) == ("incomplete", "max_output_tokens")


# The messages with which vLLM refuses a request above the model's context window, as the tests of the vLLM model
# server quote them.
PROMPT_AND_OUTPUT_ABOVE_WINDOW = (
    "This model's maximum context length is 32768 tokens. However, you requested 256 output tokens and your prompt "
    "contains 32818 input tokens, for a total of 33074 tokens. Please reduce the length of the input prompt or the "
    "number of requested output tokens."
)
PROMPT_ABOVE_WINDOW = "Input length (32818) exceeds model's maximum context length (32768)."
PROMPT_ABOVE_MODEL_LENGTH = (
    "The decoder prompt (length 32818) is longer than the maximum model length of 32768. Make sure that "
    "max_model_len is no smaller than the number of text tokens."
)
# vLLM states the output budget, which is the number of output tokens that the refused request asked for, beside the
# size of the window in three wordings. PROMPT_AND_OUTPUT_ABOVE_WINDOW has one of them, and the tests of the vLLM
# model server quote the other two. In the first two sentences here the output budget fits the window, and the
# request exceeds the window only together with the prompt. In the third the output budget is exactly the window.
OUTPUT_BUDGET_WITHIN_WINDOW = [
    "This model's maximum context length is 8192 tokens. However, you requested 12000 tokens (4000 in the messages, "
    "8000 in the completion). Please reduce the length of the messages or completion.",
    "'max_tokens' or 'max_completion_tokens' is too large: 4000. This model's maximum context length is 4096 tokens "
    "and your request has 1000 input tokens (4000 > 4096 - 1000). Please reduce the length of the input prompt or "
    "the number of requested output tokens.",
    "This model's maximum context length is 32768 tokens. However, you requested 32778 tokens (10 in the messages, "
    "32768 in the completion). Please reduce the length of the messages or completion.",
]
# The first wording with thousands separators, which vLLM does not write. The agent reads no window from it, so the
# sentence proves nothing about the output budget.
WINDOW_WITH_SEPARATORS = (
    "This model's maximum context length is 32,768 tokens. However, you requested 34,096 tokens (30,000 in the "
    "messages, 4,096 in the completion). Please reduce the length of the messages or completion."
)
# One sentence in each of the three wordings, for an output budget of 40000 tokens and a window of 32768 tokens.
OUTPUT_BUDGET_ABOVE_WINDOW = [
    "This model's maximum context length is 32768 tokens. However, you requested 40010 tokens (10 in the messages, "
    "40000 in the completion). Please reduce the length of the messages or completion.",
    "This model's maximum context length is 32768 tokens. However, you requested 40000 output tokens and your prompt "
    "contains 10 input tokens, for a total of 40010 tokens. Please reduce the length of the input prompt or the "
    "number of requested output tokens.",
    "'max_tokens' or 'max_completion_tokens' is too large: 40000. This model's maximum context length is 32768 "
    "tokens and your request has 10 input tokens (40000 > 32768 - 10). Please reduce the length of the input prompt "
    "or the number of requested output tokens.",
]


def refused_request(text, status=400):
    """The result event of a turn that Claude Code 2.1.312 ended because a model request was refused.

    Claude Code states the status and then the message of the error body, or the whole body when the body holds no
    message of its own.
    """
    return failed_result(result=f"API Error: {status} {text}", terminal_reason="api_error", api_error_status=status)


def failed_compaction(error):
    """The result event of a turn that Claude Code 2.1.312 ended at its blocking limit after a failed compaction.

    With automatic compaction on, Claude Code asks the model for the summary of a compaction before its count of the
    conversation's tokens reaches the blocking limit. When that request failed, the text of the event names the
    request's ``error``, and the event states no HTTP status.
    """
    return failed_result(
        terminal_reason="blocking_limit",
        api_error_status=None,
        result=f"Prompt is too long · automatic compaction failed: {error}",
    )


# The result event in which Claude Code 2.1.312 names the overflow itself. It wrote the event after a stand-in
# endpoint had refused the request with the status 400 and a message in the wording of the Messages API. That
# wording was not taken from a real endpoint.
PROMPT_TOO_LONG_RESULT = failed_result(
    terminal_reason="prompt_too_long",
    api_error_status=400,
    result=(
        "Prompt is too long · the request is ~215000 tokens (limit 200000) but this conversation is only ~2435 "
        "tokens — the rest is system prompt, tool definitions, and attachment content. A single-exchange "
        "conversation cannot be compacted; reduce attached files/tools or start with less context."
    ),
)
# The result event of a turn that Claude Code 2.1.312 ended itself, without a further model request. Its count of
# the conversation's tokens had reached the context window less 23000 tokens: the window was 98304 tokens, the model
# call before had reported 75294 tokens, and Claude Code counted 10 tokens for the tool result after that call. A
# stand-in for a chat completions endpoint behind Gym's vLLM model server had answered the call. Automatic
# compaction was off (`DISABLE_AUTO_COMPACT=1`).
BLOCKING_LIMIT_RESULT = failed_result(
    terminal_reason="blocking_limit", api_error_status=None, result="Prompt is too long"
)
# The result event at the same count with automatic compaction on. Claude Code asked for the summary of a
# compaction, and the stand-in refused that request with the status 400. The text states the refusal as the text of
# `refused_request` does. Here it carries PROMPT_ABOVE_WINDOW in place of the sentence that the stand-in sent.
FAILED_COMPACTION_RESULT = failed_compaction(f"API Error: 400 {PROMPT_ABOVE_WINDOW}")
# The result event of a turn that Claude Code 2.1.312 ended itself with automatic compaction on, because the context
# had filled again right after each of three compactions. The window was 98304 tokens. The stand-in answered every
# model call, and the one call after each compaction reported 75999 input tokens, which is above the count at which
# Claude Code compacts for that window. The text is the first sentence of the event's text.
RAPID_REFILL_RESULT = failed_result(
    terminal_reason="rapid_refill_breaker",
    api_error_status=None,
    api_error="autocompact_thrashing",
    result=(
        "Autocompact is thrashing: the context refilled to the limit within 3 turns of the previous compact, 3 times "
        "in a row."
    ),
)


# The event of a reply that the model gave earlier in the turn.
REPLY = json.dumps(
    {"type": "assistant", "message": {"id": "served", "content": [{"type": "text", "text": "partial"}]}}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        refused_request(PROMPT_AND_OUTPUT_ABOVE_WINDOW),
        *map(refused_request, OUTPUT_BUDGET_WITHIN_WINDOW),
        refused_request(WINDOW_WITH_SEPARATORS),
        refused_request(PROMPT_ABOVE_WINDOW),
        refused_request(PROMPT_ABOVE_MODEL_LENGTH),
        refused_request(json.dumps({"detail": json.dumps({"error": {"message": PROMPT_ABOVE_WINDOW, "code": 400}})})),
        PROMPT_TOO_LONG_RESULT,
        BLOCKING_LIMIT_RESULT,
        FAILED_COMPACTION_RESULT,
        # The request for the summary failed at the per-call output cap, which states no status and is no transport
        # error.
        failed_compaction(
            "API Error: Claude's response exceeded the 32000 output token maximum. To configure this behavior, set "
            "the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable."
        ),
        # This event is not one of Claude Code's. A status outside 400 to 599 names no failed request.
        failed_compaction("API Error: 307 Temporary Redirect"),
        RAPID_REFILL_RESULT,
    ],
    ids=[
        "the prompt and the output",
        "the messages and the completion",
        "the input tokens and max_tokens",
        "an output budget of the whole window",
        "a window with separators",
        "the prompt",
        "the decoder prompt",
        "a body without a message",
        "Claude Code's own reason",
        "Claude Code's blocking limit",
        "Claude Code's blocking limit after a failed compaction",
        "a compaction whose request reached the output cap",
        "a compaction that states a status outside 400 to 599",
        "a context that filled again after each compaction",
    ],
)
async def test_request_above_the_context_window_is_incomplete_with_its_cause(monkeypatch, result):
    instance = agent(anthropic_base_url="https://model.example")
    state = sandbox_session()
    transcripts = transcript_archive(PROMPT_RECORD)
    events = f"{REPLY}\n{result}"
    _, response = await launch(monkeypatch, instance, result=events, state=state, transcripts=transcripts)
    assert response.status == "incomplete" and response.error is None
    # The reply that the model gave before the refused request stays in the output.
    assert response.output[0].content[0].text == "partial"
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {"failure_kind": "model_context_limit"}
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    # The invocation that the observation extraction builds from the transcript states the same ending.
    invocation = next(record for record in state.observations.records if isinstance(record, AgentInvocation))
    assert (invocation.status, invocation.error_type) == ("incomplete", "context_limit")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "status", "action"),
    [
        (
            "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low.",
            400,
            OutcomeAction.VERIFY,
        ),
        ("max_completion_tokens=40000 cannot be greater than max_model_len (32768).", 400, OutcomeAction.VERIFY),
        (PROMPT_ABOVE_WINDOW, 503, OutcomeAction.RETRY),
    ],
    ids=["a parameter value", "the output-token parameter", "the same message with another status"],
)
async def test_request_refused_for_another_reason_stays_a_failed_model_request(monkeypatch, text, status, action):
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=refused_request(text, status))
    assert response.status == "failed" and response.error.message == f"API Error: {status} {text}"
    outcome = {"failure_kind": "model_request_error", "status_code": status}
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == outcome
    assert agent_outcome_policy(response) == action


# Claude Code 2.1.312 ends its text of a server error, and of a request refused with the status 429 without a message,
# with this sentence when `anthropic_base_url` names an endpoint other than Anthropic's API.
GATEWAY_HINT = " If it persists, check your inference gateway (model.example)."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "status", "code", "action"),
    [
        (
            "API Error: 503 Service Unavailable. This is a server-side issue, usually temporary — try again in a "
            f"moment.{GATEWAY_HINT}",
            503,
            "server_error",
            OutcomeAction.RETRY,
        ),
        (
            f"API Error: Request rejected (429) · this may be a temporary capacity issue.{GATEWAY_HINT}",
            429,
            "rate_limit_exceeded",
            OutcomeAction.RETRY,
        ),
        (
            "API Error: Repeated 529 Overloaded errors. The API is at capacity — this is usually temporary. Try again "
            f"in a moment.{GATEWAY_HINT}",
            529,
            "server_error",
            OutcomeAction.RETRY,
        ),
        ("Please run /login · API Error: 401 Invalid API key", 401, "server_error", OutcomeAction.FAIL),
        ("Failed to authenticate. API Error: 403 Forbidden", 403, "server_error", OutcomeAction.FAIL),
        (
            "API Error: 400 max_completion_tokens=40000 cannot be greater than max_model_len (32768).",
            400,
            "server_error",
            OutcomeAction.VERIFY,
        ),
        (f"API Error: 400 {OUTPUT_BUDGET_ABOVE_WINDOW[0]}", 400, "server_error", OutcomeAction.VERIFY),
        # A stated status wins over a wording of a request without a complete response in the same text.
        (
            "API Error: Stream idle timeout - partial response received \u00b7 API Error: 503 Service Unavailable",
            503,
            "server_error",
            OutcomeAction.RETRY,
        ),
    ],
    ids=[
        "503",
        "429",
        "repeated 529",
        "401 after a hint",
        "403 after a hint",
        "the output-token parameter",
        "an output budget above the whole window",
        "a status beside a wording without a response",
    ],
)
async def test_compaction_that_failed_for_another_reason_is_a_failed_model_request(
    monkeypatch, error, status, code, action
):
    """The status in a failed compaction's text names the cause, unless vLLM refused the request for the window."""
    instance = agent(anthropic_base_url="https://model.example")
    result = failed_compaction(error)
    _, response = await launch(monkeypatch, instance, result=result)
    assert response.status == "failed"
    assert (response.error.code, response.error.message) == (code, json.loads(result)["result"])
    outcome = {"failure_kind": "model_request_error", "status_code": status}
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == outcome
    assert agent_outcome_policy(response) == action
    # An Environment Server ends the evaluation when the endpoint refused the key.
    assert agent_outcome_credentials_rejected(response) == (status in (401, 403))


# Claude Code 2.1.312's wordings of a request that got no complete response. Claude Code writes the first alone when
# its own timeout for the request expired. Some state the error code of the connection, and some have a longer form,
# which Claude Code writes outside a cloud session without a disk.
NO_RESPONSE_ERRORS = [
    "Request timed out",
    "API Error: Stream idle timeout - no chunks received",
    "API Error: Stream idle timeout - partial response received",
    "API Error: Stream ended without receiving any events",
    # A stream cut short after at least one finished block. The ending says whether part of the answer was shown.
    "API Error: The response stalled before a response was produced. Try again.",
    "API Error: The response stopped arriving. The response above may be incomplete.",
    "API Error: Server error mid-response. The response above may be incomplete.",
    "API Error: Part of the response never arrived. The response above may be incomplete.",
    "API Error: Part of the response never arrived and no response was produced. Try again.",
    "API Error: The response stream was malformed. The response above may be incomplete.",
    "API Error: The response stream was malformed and no response was produced. Try again.",
    "API Error: Your computer went to sleep mid-response. The response above may be incomplete.",
    "API Error: Your computer went to sleep before a response was produced. Try again.",
    # The retry without streaming got the status 200 and a body that is not a message. Claude Code cuts the error to
    # 300 characters in the text of the event.
    "API Error: API returned an empty or malformed response (HTTP 200) \u2014 check for a proxy or gateway "
    "intercepting the request. Response: content-type event-stream, empty body, 0 bytes, request-id req_fake, "
    "intermediary headers x-request-id. This was the non-streaming retry of streaming request req_fake\u2026",
    "API Error: Unable to connect to API (ECONNREFUSED)",
    "API Error: Unable to connect to API",
    "API Error: Unable to connect to API. Check your internet connection",
    "API Error: Unable to connect to API: SSL certificate has expired",
    "API Error: Connection lost",
    "API Error: Connection lost while your computer was asleep",
    "API Error: Connection closed before the response finished",
    "API Error: Connection dropped (ECONNRESET)",
    "API Error: Connection refused \u2014 a firewall or proxy may be blocking it (ECONNREFUSED)",
    "API Error: Connection to the API was lost (ECONNRESET). This is usually temporary \u2014 try again.",
    "API Error: No response from API",
    "API Error: Request timed out",
    "API Error: Request timed out. Check your internet connection and proxy settings",
    "API Error: Can't reach the API server \u2014 check your internet or DNS (ENOTFOUND)",
    "API Error: No internet route \u2014 check your connection or VPN (EHOSTUNREACH)",
    "API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL) \u2014 the proxy refused the tunnel: check its "
    "credentials and that it allows this host",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", NO_RESPONSE_ERRORS)
async def test_compaction_whose_request_got_no_response_is_a_transport_error(monkeypatch, error):
    """A request for the summary that got no complete response fails the turn, which is retried as for a 503."""
    instance = agent(anthropic_base_url="https://model.example")
    result = failed_compaction(error)
    _, response = await launch(monkeypatch, instance, result=result)
    assert response.status == "failed"
    assert (response.error.code, response.error.message) == ("server_error", json.loads(result)["result"])
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {"failure_kind": "model_transport_error"}
    assert agent_outcome_policy(response) == OutcomeAction.RETRY


@pytest.mark.asyncio
@pytest.mark.parametrize("text", OUTPUT_BUDGET_ABOVE_WINDOW, ids=["the completion", "the output tokens", "max_tokens"])
async def test_output_budget_above_the_context_window_stays_a_failed_model_request(monkeypatch, text):
    """No prompt fits a request for more output tokens than the whole window, so vLLM refused a parameter."""
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=refused_request(text))
    assert response.status == "failed" and response.error.message == f"API Error: 400 {text}"
    outcome = {"failure_kind": "model_request_error", "status_code": 400}
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == outcome
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    # A policy that fails an episode for the status 400 fails this one, as for every other refused parameter.
    policy = AgentOutcomePolicyConfig(by_status_code={400: OutcomeAction.FAIL})
    assert agent_outcome_policy(response, config=policy) == OutcomeAction.FAIL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [{"api_error_status": 503}, {"api_error_status": 400, "result": f"API Error: 400 {PROMPT_ABOVE_WINDOW}"}],
    ids=["503", "a request above the context window"],
)
async def test_turn_that_ended_at_the_turn_cap_names_the_limit(monkeypatch, fields):
    """A result that ends a turn at the limit on turns can still state the status of a failed model request."""
    result = failed_result(subtype="error_max_turns", terminal_reason="max_turns", **fields)
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=result)
    assert response.status == "incomplete"
    # The turn cap ended the turn, not that model request.
    assert response.error is None
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {"failure_kind": "agent_limit"}
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["prompt_too_long", "blocking_limit", "rapid_refill_breaker"])
async def test_turn_that_completed_is_no_context_overflow(monkeypatch, reason):
    """A terminal reason that names the context window does not alone turn a completed turn into a context overflow."""
    result = json.dumps(json.loads(RESULT) | {"terminal_reason": reason})
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=result)
    assert response.status == "completed"
    assert response.error is None and AGENT_OUTCOME_METADATA_KEY not in (response.metadata or {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        failed_result(terminal_reason="completed"),
        json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True}),
    ],
    ids=["an error result", "an error during execution"],
)
async def test_turn_that_failed_otherwise_states_no_cause(monkeypatch, result):
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=result)
    assert response.status == "failed"
    assert AGENT_OUTCOME_METADATA_KEY not in response.metadata and response.error is None
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "enforced"), [(None, "7200.0"), ("90", "90.0"), ("86400", "7200.0")])
async def test_response_states_the_enforced_timeout_the_version_and_the_runner(monkeypatch, requested, enforced):
    instance = agent(anthropic_base_url="https://model.example", timeout=7200)
    metadata = {"agent_timeout_sec": requested} if requested else None
    runner = adapter.HarnessProcessInfo(hostname="worker", pid=7)

    _, response = await launch(monkeypatch, instance, metadata=metadata, runtime_info=runner)

    assert response.metadata == {
        "harness_execution": "sandbox",
        "harness_hostname": "worker",
        "harness_pid": "7",
        "claude_code_version": instance.config.claude_code_version,
        "agent_timeout_sec": enforced,
    }


def run_runner(tmp_path, prompt=None):
    """Stage a stub CLI through stage_activation and run it with the shared bash runner, as the sandbox does."""

    async def upload(source, target):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    shutil.copyfile(HARNESS_RUNNER_SCRIPT, tmp_path / HARNESS_RUNNER_FILE)
    child = tmp_path / "child.py"
    child.write_text("import json,sys; print(json.dumps({'stdin': sys.stdin.read()}))")
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(session_dir=str(tmp_path), sandbox=SimpleNamespace(upload=upload)),
    )
    payload = {
        "command": [sys.executable, str(child)],
        "cwd": str(tmp_path),
        "env": {},
        "settings": {},
        "mcp_config": None,
        "skills_path": None,
    }
    if prompt is not None:
        payload["prompt"] = prompt
    command = asyncio.run(state.stage_activation(payload)).argv
    completed = subprocess.run(command, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    return json.loads((tmp_path / "events.jsonl").read_text())["stdin"]


def test_runner_passes_the_prompt_on_stdin(tmp_path):
    assert run_runner(tmp_path, prompt="line one\nline two\n") == "line one\nline two\n"


def test_runner_stdin_is_empty_without_a_prompt(tmp_path):
    assert run_runner(tmp_path) == ""
    assert not (tmp_path / "prompt.txt").exists()


def test_stdin_setting_is_off_by_default():
    assert (
        app.ClaudeCodeAgentConfig(name="claude", host="h", port=1, entrypoint="app.py").instruction_on_stdin is False
    )


@pytest.mark.asyncio
async def test_effort_output_cap_and_client_env_reach_the_sandbox_launch(monkeypatch):
    instance = agent(
        anthropic_base_url="https://model.example",
        reasoning_effort="max",
        max_output_tokens=128000,
        extra_env={"API_TIMEOUT_MS": 3600000, "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "1000000"},
    )
    payload, _ = await launch(monkeypatch, instance)
    command = payload["command"]
    assert command[command.index("--effort") + 1] == "max"
    env = payload["env"]
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "128000"
    # YAML integers become strings, as the CLI's environment needs.
    assert (env["API_TIMEOUT_MS"], env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]) == ("3600000", "1000000")
    assert env["ANTHROPIC_BASE_URL"] == "https://model.example"


@pytest.mark.asyncio
async def test_no_effort_output_cap_or_client_env_by_default(monkeypatch):
    payload, _ = await launch(monkeypatch, agent(anthropic_base_url="https://model.example"))
    assert "--effort" not in payload["command"]
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in payload["env"]
    assert "API_TIMEOUT_MS" not in payload["env"]


def test_local_launch_uses_the_same_client_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "ensure_claude_code", lambda version: None)
    monkeypatch.setattr(app.Path, "home", lambda: tmp_path)
    captured = {}

    class Process:
        returncode = 0

        async def communicate(self):
            return RESULT.encode() + b"\n", b""

    async def spawn(*command, **kwargs):
        captured.update(command=list(command), env=kwargs["env"])
        return Process()

    monkeypatch.setattr(app.asyncio, "create_subprocess_exec", spawn)
    instance = agent(reasoning_effort="high", max_output_tokens=64000, extra_env={"API_TIMEOUT_MS": "60000"})
    asyncio.run(instance._run_claude_code("hello"))
    assert captured["command"][captured["command"].index("--effort") + 1] == "high"
    assert (captured["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], captured["env"]["API_TIMEOUT_MS"]) == ("64000", "60000")


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS",
    ],
)
def test_extra_env_cannot_replace_what_the_agent_sets(name):
    with pytest.raises(ValidationError, match=f"extra_env cannot set {name}"):
        app.ClaudeCodeAgentConfig(name="claude", host="h", port=1, entrypoint="app.py", extra_env={name: "x"})


def test_output_cap_must_be_positive():
    with pytest.raises(ValidationError):
        app.ClaudeCodeAgentConfig(name="claude", host="h", port=1, entrypoint="app.py", max_output_tokens=0)


@pytest.mark.asyncio
async def test_root_workdir_is_accepted_when_allowed(monkeypatch):
    # Task images without a WORKDIR start in "/": the runtime and session files stay under /tmp.
    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    state = await agent(allow_root_workdir=True)._seed_agent_session_state(seed(workdir="/"))
    assert state.session.workdir == "/"
    assert state.session.session_dir.startswith("/tmp/nemo-gym-claude-sessions/")
    assert "\ntest -d / && " in remote.exec.await_args_list[0].args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("workdir", ["/tmp", "/tmp/nemo-gym-claude-runtime-2.1.108", "/app/../tmp"])
async def test_root_workdir_setting_still_rejects_adapter_storage(monkeypatch, workdir):
    connector = AsyncMock()
    monkeypatch.setattr(app.AsyncSandbox, "connect", connector)
    with pytest.raises(HTTPException, match="separate from runtime/session storage"):
        await agent(allow_root_workdir=True)._seed_agent_session_state(seed(workdir=workdir))
    connector.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("exit_code", [0, 100])
async def test_harbor_dependency_step_runs_first_and_a_failed_install_fails_setup(monkeypatch, enabled, exit_code):
    script = system_dependencies_command()

    async def run(command, **kwargs):
        return result(code=exit_code) if command == script else result()

    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(side_effect=run), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    install = AsyncMock()
    monkeypatch.setattr(app, "install_sandbox_runtime", install)
    close = AsyncMock()
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "close", close)
    instance = agent(harbor_system_dependencies=enabled, system_dependencies_timeout_seconds=900)
    failed = enabled and exit_code != 0
    if failed:
        # As in Harbor, the task never runs without the tools the step guarantees: setup fails, the session is
        # released, and the episode is retried.
        with pytest.raises(RuntimeError, match=r"system dependency step failed \(exit=100, error=None\)"):
            await instance._seed_agent_session_state(seed())
    else:
        await instance._seed_agent_session_state(seed())
    assert close.await_count == int(failed)
    calls = remote.exec.await_args_list
    if enabled:
        # Before the session directory and the Claude Code install, with its own time limit.
        assert calls[0].args[0] == script
        assert calls[0].kwargs["timeout_s"] == 900
    else:
        assert all(call.args[0] != script for call in calls)
    assert install.await_count == int(not failed)


def collecting_session(tmp_path, monkeypatch, *, logs_dir, failing=(), slow=(), cancel_s=0.0):
    """A session whose directory and commands are local, so that ``collect_artifacts`` copies real files.

    The session directory holds the transcript of one session and of one of its subagents. A command that holds a
    word of ``failing`` ends with exit code 1. One that holds a word of ``slow`` does not end, and takes ``cancel_s``
    seconds to end when it is cancelled, as a provider that ends its command first does.
    """
    session_dir = tmp_path / "session"
    subagents = session_dir / "config" / "projects" / "-app" / "session-1" / "subagents"
    subagents.mkdir(parents=True)
    (subagents.parents[1] / "session-1.jsonl").write_text('{"type":"user"}\n')
    (subagents / "agent-1.jsonl").write_text('{"type":"assistant"}\n')
    commands = []

    async def run(command, **kwargs):
        commands.append(command)
        if any(word in command for word in slow):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(cancel_s)
                raise
        if any(word in command for word in failing):
            return result(code=1)
        process = await asyncio.create_subprocess_exec("bash", "-c", command, stdout=subprocess.PIPE)
        stdout, _ = await process.communicate()
        return result(stdout.decode(), code=process.returncode)

    async def download(source, target):
        shutil.copyfile(source, target)

    sandbox = SimpleNamespace(exec=run, download=download)
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(session_dir=str(session_dir), sandbox=sandbox),
        logs_dir=logs_dir,
    )
    files = {"events.jsonl": RESULT + "\n", "stderr.log": "", "runtime.json": '{"hostname":"worker","pid":1}'}
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "read_text", AsyncMock(side_effect=files.__getitem__))
    return state, commands


# The copy runs under timeout(1), which the local commands of ``collecting_session`` take from the host.
requires_timeout = pytest.mark.skipif(shutil.which("timeout") is None, reason="timeout is required")


@requires_timeout
@pytest.mark.asyncio
async def test_transcripts_are_copied_to_the_logs_dir_after_the_artifacts(tmp_path, monkeypatch):
    logs = tmp_path / "logs" / "agent"
    state, commands = collecting_session(tmp_path, monkeypatch, logs_dir=str(logs))
    artifacts = await state.collect_artifacts()
    assert artifacts.events == RESULT + "\n" and artifacts.transcripts
    copied = logs / "sessions" / "projects" / "-app"
    assert (copied / "session-1.jsonl").read_text() == '{"type":"user"}\n'
    assert (copied / "session-1" / "subagents" / "agent-1.jsonl").read_text() == '{"type":"assistant"}\n'
    # The copy is the last command, after the archive of the transcripts that the agent server reads.
    assert ["tar -czf" in command for command in commands] == [True, False]


@requires_timeout
@pytest.mark.asyncio
@pytest.mark.parametrize("dangling", [False, True])
async def test_transcript_capture_refuses_a_linked_destination(tmp_path, monkeypatch, dangling):
    logs = tmp_path / "logs"
    state, _ = collecting_session(tmp_path, monkeypatch, logs_dir=str(logs))
    outside = tmp_path / "outside"
    if not dangling:
        outside.mkdir()
        (outside / "sentinel").write_text("trusted")
    target = logs / "sessions" / "projects"
    target.parent.mkdir(parents=True)
    target.symlink_to(outside, target_is_directory=True)

    artifacts = await state.collect_artifacts()

    assert artifacts.events == RESULT + "\n" and artifacts.transcripts
    assert target.is_symlink()
    assert not (outside / "-app").exists()
    if dangling:
        assert not outside.exists()
    else:
        assert (outside / "sentinel").read_text() == "trusted"


@requires_timeout
@pytest.mark.asyncio
@pytest.mark.parametrize("dangling", [False, True])
async def test_transcript_capture_replaces_linked_files_and_preserves_source_links(tmp_path, monkeypatch, dangling):
    logs = tmp_path / "logs"
    state, _ = collecting_session(tmp_path, monkeypatch, logs_dir=str(logs))
    outside = tmp_path / "outside.jsonl"
    if not dangling:
        outside.write_text("trusted")
    source = Path(state.session.session_dir) / "config" / "projects" / "-app"
    (source / "link.jsonl").symlink_to(outside)
    target = logs / "sessions" / "projects" / "-app"
    target.mkdir(parents=True)
    transcript = target / "session-1.jsonl"
    transcript.symlink_to(outside)

    artifacts = await state.collect_artifacts()

    assert artifacts.events == RESULT + "\n" and artifacts.transcripts
    assert transcript.read_text() == '{"type":"user"}\n'
    assert not transcript.is_symlink()
    assert (target / "link.jsonl").is_symlink()
    assert (target / "link.jsonl").readlink() == outside
    if dangling:
        assert not outside.exists()
    else:
        assert outside.read_text() == "trusted"


@pytest.mark.asyncio
async def test_failed_copy_keeps_the_artifacts(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    state, _ = collecting_session(tmp_path, monkeypatch, logs_dir=str(logs), failing=("cp -R",))
    artifacts = await state.collect_artifacts()
    assert artifacts.events == RESULT + "\n" and artifacts.transcripts
    assert not logs.exists()


@pytest.mark.asyncio
async def test_copy_that_does_not_end_keeps_the_artifacts(tmp_path, monkeypatch, caplog):
    logs = tmp_path / "logs"
    # The cancelled copy takes longer to end than the capture budget has left.
    state, commands = collecting_session(tmp_path, monkeypatch, logs_dir=str(logs), slow=("cp -R",), cancel_s=3)
    state.capture_budget_s = 5
    # SandboxSession cancels a collection that outlasts the close timeout, which is the capture budget.
    async with asyncio.timeout(state.capture_budget_s):
        artifacts = await state.collect_artifacts()
    assert artifacts.events == RESULT + "\n" and artifacts.transcripts
    assert "cp -R" in commands[-1] and not logs.exists()
    assert "Claude Code transcripts not copied: no result within" in caplog.text


@pytest.mark.asyncio
async def test_no_copy_starts_without_capture_time(tmp_path, monkeypatch):
    state, commands = collecting_session(tmp_path, monkeypatch, logs_dir=str(tmp_path / "logs"))
    state.capture_budget_s = 0
    artifacts = await state.collect_artifacts()
    assert artifacts.events == RESULT + "\n" and artifacts.transcripts
    assert len(commands) == 1 and "tar -czf" in commands[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("through", ["execute", "close"])
async def test_capture_budget_is_the_close_timeout(through):
    session = SimpleNamespace(execute=AsyncMock(), close=AsyncMock(), closing=False, artifacts=None)
    state = adapter.ClaudeCodeSandboxSession(request=seed(), runtime="/runtime", session=session)
    if through == "execute":
        await state.execute({}, timeout=600, close_timeout=45)
    else:
        await state.close(timeout=45)
    assert state.capture_budget_s == 45


@pytest.mark.asyncio
async def test_transcripts_are_not_copied_without_a_logs_dir(tmp_path, monkeypatch):
    state, commands = collecting_session(tmp_path, monkeypatch, logs_dir=None)
    await state.collect_artifacts()
    assert len(commands) == 1 and "tar -czf" in commands[0]


@pytest.mark.asyncio
async def test_session_takes_the_logs_dir_of_the_configuration(monkeypatch):
    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    assert (await agent()._seed_agent_session_state(seed())).logs_dir is None
    state = await agent(sandbox_logs_dir="/logs/agent/")._seed_agent_session_state(seed())
    assert state.logs_dir == "/logs/agent"


@pytest.mark.parametrize("value", ["/", "relative", "/logs/../tmp"])
def test_sandbox_logs_dir_must_be_an_absolute_directory_other_than_root(value):
    with pytest.raises(ValidationError, match="sandbox_logs_dir must be an absolute sandbox directory"):
        app.ClaudeCodeAgentConfig(name="claude", host="h", port=1, entrypoint="app.py", sandbox_logs_dir=value)
