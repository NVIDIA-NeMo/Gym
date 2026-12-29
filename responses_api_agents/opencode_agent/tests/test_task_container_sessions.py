# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in sandbox-session settings for running OpenCode as a harness started in the task container."""

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AgentCloseSessionRequest,
    AgentOutcome,
    AgentOutcomePolicyConfig,
    AgentSeedSessionRequest,
    OutcomeAction,
    agent_outcome_policy,
    decide_agent_turn,
)
from nemo_gym.agents.utils.supervisor_client import CLEANUP_RECEIPT_FILE, LAUNCH_CLAIM_FILE
from nemo_gym.core import (
    AGENT_TIMEOUT,
    MODEL_REQUEST_ERROR,
    MODEL_REQUEST_REJECTED,
    ModelCallSampling,
    NeMoGymResponse,
    encode_model_sampling,
    model_sampling_context,
)
from nemo_gym.sandbox import SandboxStatus
from responses_api_agents.opencode_agent.app import _CACHED_DATE_PLUGIN as CACHED_DATE_PLUGIN
from responses_api_agents.opencode_agent.app import _REMAINING_CONTEXT_PLUGIN as REMAINING_CONTEXT_PLUGIN
from responses_api_agents.opencode_agent.app import (
    OpenCodeAgent,
    _is_model_endpoint_failure,
    _sandbox_prepare_command,
    argv_prompt,
)
from responses_api_agents.opencode_agent.tests.test_sandbox_runner import stage
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (  # noqa: F401
    activate,
    capture_observations,
    close_body,
    read_params,
    seed,
    setup,
)


ROLLOUT = "/ng-rollout/opencode-smoke-a2/v1/responses"
PACKAGE = Path(__file__).parents[1]


def configure_task_container(agent, **overrides):
    """The model ID OpenCode's session provider names (its model-family prompts), beside the Gym model server."""
    settings = {"sandbox_model_id": "deepseek-flash"} | overrides
    for name, value in settings.items():
        setattr(agent.config, name, value)


def run_session(agent, sandbox, body=None, request=None):
    """Seed, activate and close one session; return the response and the runner input with its prompt."""
    body = body or seed()
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
        assert created.status_code == 200, created.text
        response = client.post(ROLLOUT, json=request or {"input": "Fix the code"})
        payload = read_params(sandbox.files[f"{sandbox.directory}/params.sh"])
        payload["prompt"] = sandbox.files[f"{sandbox.directory}/prompt.txt"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(body.agent_session_id))
        assert closed.status_code == 200, closed.text
    return response, payload, closed.json()


def test_seed_requires_a_model_server(setup):
    agent, sandbox = setup
    agent.config.model_server = None
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert response.status_code == 422
    assert "requires model_server" in response.text
    sandbox.exec.assert_not_awaited()


def test_request_settings_reach_the_session_provider(setup):
    agent, sandbox = setup
    configure_task_container(
        agent,
        reasoning_effort="max",
        interleaved_reasoning_field="reasoning",
        output_token_policy="remaining_context",
        declare_model_limits=False,
    )
    response, payload, _ = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    config = json.loads(payload["env"]["OPENCODE_CONFIG_CONTENT"])
    # No size: OpenCode compacts only on an overflow error; effort goes on every request.
    assert config["provider"]["nemo_gym"]["models"]["deepseek-flash"] == {
        "interleaved": {"field": "reasoning"},
        "reasoning": agent.config.thinking,
        "options": {"reasoningEffort": "max"},
    }
    plugin = f"{sandbox.directory}/{REMAINING_CONTEXT_PLUGIN}"
    assert Path(plugin).as_uri() in config["plugin"]
    assert sandbox.files[plugin] == (PACKAGE / REMAINING_CONTEXT_PLUGIN).read_text()


def _model_options(agent, sandbox, request):
    response, payload, _ = run_session(agent, sandbox, request=request)
    assert response.status_code == 200, response.text
    config = json.loads(payload["env"]["OPENCODE_CONFIG_CONTENT"])
    return config["provider"]["nemo_gym"]["models"]["deepseek-flash"].get("options")


def _effort_request(kwargs):
    return {"input": "Fix the code", "metadata": {"chat_template_kwargs": json.dumps(kwargs)}}


@pytest.mark.parametrize("effort", ["low", "none", "max"])
def test_row_effort_overrides_the_opencode_1_solver_default(setup, effort):
    agent, sandbox = setup
    configure_task_container(agent, reasoning_effort="high")
    sampling = encode_model_sampling(ModelCallSampling(reasoning_effort=effort))
    with model_sampling_context(sampling):
        assert _model_options(agent, sandbox, {"input": "Fix the code"}) == {"reasoningEffort": effort}
    assert agent.config.reasoning_effort == "high"


def test_a_task_s_reasoning_effort_overrides_the_configured_one(setup):
    agent, sandbox = setup
    configure_task_container(agent, reasoning_effort="high")
    # Sent as chat reasoning_effort on every model call of the session, as the configured effort is.
    assert _model_options(agent, sandbox, _effort_request({"reasoning_effort": "low"})) == {"reasoningEffort": "low"}


@pytest.mark.parametrize("request_body", [{"input": "Fix the code"}, _effort_request({})])
def test_a_task_without_an_effort_keeps_the_configured_one(setup, request_body):
    agent, sandbox = setup
    configure_task_container(agent, reasoning_effort="high")
    assert _model_options(agent, sandbox, request_body) == {"reasoningEffort": "high"}


def test_a_task_s_reasoning_effort_applies_without_a_configured_one(setup):
    agent, sandbox = setup
    configure_task_container(agent)
    assert _model_options(agent, sandbox, _effort_request({"reasoning_effort": "max"})) == {"reasoningEffort": "max"}


@pytest.mark.parametrize(
    "value",
    [
        "not json",
        json.dumps(["high"]),
        json.dumps({"reasoning_effort": "low", "enable_thinking": False}),
        json.dumps({"reasoning_effort": ""}),
        json.dumps({"reasoning_effort": 3}),
    ],
)
def test_other_task_chat_template_kwargs_are_refused(setup, value):
    agent, sandbox = setup
    configure_task_container(agent)
    body = seed()
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
        assert created.status_code == 200, created.text
        response = client.post(ROLLOUT, json={"input": "Fix the code", "metadata": {"chat_template_kwargs": value}})
        assert response.status_code == 422, response.text
        assert "chat_template_kwargs" in response.text
        client.post("/v1/agent_sessions/close", json=close_body(body.agent_session_id))
    sandbox.launch.assert_not_awaited()


def test_default_request_settings_keep_the_declared_limits(setup):
    agent, sandbox = setup
    response, payload, _ = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    config = json.loads(payload["env"]["OPENCODE_CONFIG_CONTENT"])
    assert config["provider"]["nemo_gym"]["models"]["dummy_model"] == {
        "interleaved": {"field": "reasoning_content"},
        "limit": {"context": 32000, "input": 32000, "output": 4096},
    }
    assert not any(REMAINING_CONTEXT_PLUGIN in plugin for plugin in config["plugin"])
    assert not any(path.endswith(REMAINING_CONTEXT_PLUGIN) for path in sandbox.files)


def test_null_interleaved_reasoning_field_sets_no_replay_field(setup):
    agent, sandbox = setup
    configure_task_container(agent, interleaved_reasoning_field=None)
    response, payload, _ = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    config = json.loads(payload["env"]["OPENCODE_CONFIG_CONTENT"])
    assert "interleaved" not in config["provider"]["nemo_gym"]["models"]["deepseek-flash"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required to execute the OpenCode plugin")
def test_remaining_context_plugin_drops_max_tokens_for_the_session_provider_only():
    script = """
import assert from 'node:assert/strict';
const { RemainingContext } = await import(process.argv[1]);
const hooks = await RemainingContext();
for (const [providerID, kept] of [['nemo_gym', false], ['other', true]]) {
  const output = { maxOutputTokens: 32000, temperature: 1 };
  await hooks['chat.params']({ model: { providerID } }, output);
  assert.equal('maxOutputTokens' in output, kept);
  assert.equal(output.temperature, 1);
}
"""
    completed = subprocess.run(
        [shutil.which("node"), "--input-type=module", "-e", script, (PACKAGE / REMAINING_CONTEXT_PLUGIN).as_uri()],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def test_cache_prompt_date_stages_and_registers_the_plugin(setup):
    agent, sandbox = setup
    agent.config.cache_prompt_date = True
    response, payload, _ = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    config = json.loads(payload["env"]["OPENCODE_CONFIG_CONTENT"])
    # Staged once in the session root, which every activation shares, and loaded from there.
    plugin = f"{sandbox.directory}/{CACHED_DATE_PLUGIN}"
    assert Path(plugin).as_uri() in config["plugin"]
    assert sandbox.files[plugin] == (PACKAGE / CACHED_DATE_PLUGIN).read_text()


def test_prompt_date_is_not_cached_by_default(setup):
    agent, sandbox = setup
    assert agent.config.cache_prompt_date is False
    response, payload, _ = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    config = json.loads(payload["env"]["OPENCODE_CONFIG_CONTENT"])
    assert not any(CACHED_DATE_PLUGIN in plugin for plugin in config["plugin"])
    assert not any(path.endswith(CACHED_DATE_PLUGIN) for path in sandbox.files)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required to execute the OpenCode plugin")
def test_cached_date_plugin_hooks():
    completed = subprocess.run(
        [shutil.which("node"), "--test", str(Path(__file__).with_name("test_cached_date.mjs"))],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_root_workdir_runs_when_allowed(setup):
    # Task images without a WORKDIR start in "/": OpenCode's runtime and session files stay under /tmp.
    agent, sandbox = setup
    agent.config.allow_root_workdir = True
    sandbox.expected_workdir = "/"
    body = seed()
    body.sandbox_access.workdir = "/"
    response, payload, _ = run_session(agent, sandbox, body=body)
    assert response.status_code == 200, response.text
    assert payload["cwd"] == "/"
    assert sandbox.directory.startswith("/tmp/nemo-gym-opencode-sessions/")
    assert "allow_root=1\n" in sandbox.exec.await_args_list[0].args[0]


@pytest.mark.parametrize("workdir", ["/tmp", "/tmp/nemo-gym-opencode-sessions"])
async def test_root_workdir_setting_still_rejects_adapter_storage(setup, workdir):
    agent, sandbox = setup
    agent.config.allow_root_workdir = True
    body = seed()
    body.sandbox_access.workdir = workdir
    with pytest.raises(HTTPException) as error:
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    assert error.value.status_code == 422
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("allow_root", [False, True])
def test_resolved_root_workdir_check(tmp_path, allow_root):
    sessions, runtime = tmp_path / "sessions", tmp_path / "runtime"

    def prepare(workdir):
        command = _sandbox_prepare_command(workdir, str(sessions / "x"), str(runtime), allow_root=allow_root)
        return subprocess.run(["sh", "-c", command], capture_output=True, text=True)

    checked = prepare("/")
    assert (checked.returncode == 0) is allow_root, checked.stderr
    # A storage path that holds the workdir is rejected either way.
    workdir = sessions / "task"
    workdir.mkdir(parents=True)
    held = prepare(str(workdir))
    assert held.returncode != 0
    assert "overlaps the task workdir" in held.stderr


@pytest.mark.parametrize(
    "instruction,sent",
    [
        ('Fix "the" code\nand test it', '"Fix \\"the\\" code\nand test it"'),
        ("one-word", "one-word"),
    ],
)
def test_argv_prompt_quoting_sends_the_message_opencode_builds_from_one_argument(setup, instruction, sent):
    agent, sandbox = setup
    agent.config.argv_prompt_quoting = True
    response, payload, _ = run_session(agent, sandbox, request={"input": instruction})
    assert response.status_code == 200, response.text
    assert payload["prompt"] == sent
    assert argv_prompt(instruction) == sent


def test_prompt_is_sent_as_written_by_default(setup):
    agent, sandbox = setup
    response, payload, _ = run_session(agent, sandbox, request={"input": 'Fix "the" code'})
    assert response.status_code == 200, response.text
    assert payload["prompt"] == 'Fix "the" code'


def failed_export(sandbox, error):
    """The fake run's export with its last assistant turn failed (error) or cut off mid-turn (None)."""
    export = json.loads(sandbox.events)
    last = export["messages"][-1]["info"]
    if error is None:
        last.pop("finish")
        last.pop("time")
    else:
        last["finish"] = "error"
        last["error"] = error
    return json.dumps(export)


API_ERROR = {"name": "APIError", "data": {"message": "Bad request: invalid tool call", "statusCode": 400}}
MALFORMED_API_ERROR = {"name": "APIError", "data": "not a mapping"}
RETRYABLE = {"name": "APIError", "data": {"message": "Service Unavailable", "statusCode": 503, "isRetryable": True}}
RESET = {"name": "APIError", "data": {"message": "Connection reset by server", "isRetryable": True}}
FETCH = {"name": "UnknownError", "data": {"message": "TypeError: fetch failed"}}
# Errors that OpenCode exported after a model server reported a failed model request inside its reply, as an SSE
# error. OpenCode 1.17.11 records the message of the SSE error, and 1.19.6 the error object.
REPLY_500 = {
    "name": "UnknownError",
    "data": {
        "message": r'"HTTP 500: {\"error\": {\"message\": \"Internal Server Error\", \"type\": \"Error\", '
        r'\"code\": 500}}"'
    },
}
REPLY_429 = {
    "name": "UnknownError",
    "data": {
        "message": r'"HTTP 429: {\"error\": {\"message\": \"The engine is busy\", \"type\": \"Error\", '
        r'\"code\": 429}}"'
    },
}
REPLY_400 = {
    "name": "UnknownError",
    "data": {
        "message": r'{"message":"HTTP 400: {\"error\": {\"message\": \"tool call arguments are no valid JSON\", '
        r'\"type\": \"Error\", \"code\": 400}}","type":"invalid_request_error","code":400}'
    },
}
# The refusal of a request above the context window states no HTTP status in that place.
REPLY_REFUSAL = {
    "name": "UnknownError",
    "data": {
        "message": "\"This model's maximum context length is 262144 tokens. However, you requested 32000 output "
        "tokens and your prompt contains at least 230145 input tokens, for a total of at least 262145 tokens. Please "
        'reduce the length of the input prompt or the number of requested output tokens."'
    },
}
# REPLY_500 with another status. No run recorded it: 404 is a status that the default outcome policy fails for good.
REPLY_404 = {"name": "UnknownError", "data": {"message": '"HTTP 404: no such model"'}}
# The error of the last assistant turn in each case in which OpenCode reports the error itself: it exits with the
# code 1 after a completed turn without a finish.
LAST_TURN_ERRORS = {
    "reported": API_ERROR,
    "reply_500": REPLY_500,
    "reply_400": REPLY_400,
    "reply_refusal": REPLY_REFUSAL,
}


@pytest.mark.parametrize(
    "case,status_code,expected",
    [
        # OpenCode killed mid-turn (an OOM kill, an agent's pkill) while its sandbox still runs.
        ("killed", 200, "failed"),
        # A rejected tool call still leaves work to verify.
        ("rejected", 200, "failed"),
        # A malformed error has no trustworthy status. Keep the partial work available for grading.
        ("malformed", 200, "failed"),
        # The budget ran out before the first model turn ended: graded as a timeout.
        ("timeout", 200, "incomplete"),
        # A model error OpenCode reported itself (exit 1, a completed APIError turn): never graded here; the
        # response carries the classified cause for the Environment Server's outcome policy.
        ("reported", 200, '{"failure_kind":"model_request_error","status_code":400}'),
        # A failure that the model server reported inside its reply is such a model error, with its HTTP status.
        ("reply_500", 200, '{"failure_kind":"model_request_error","status_code":500}'),
        ("reply_400", 200, '{"failure_kind":"model_request_error","status_code":400}'),
        # A refusal inside a reply states no status: an error of the agent, graded.
        ("reply_refusal", 200, "failed"),
        # Transient endpoint failures after OpenCode's own retries, a lost sandbox, an unreadable run or
        # the setting off: retried, never graded.
        ("endpoint", 502, None),
        ("reset", 502, None),
        ("fetch", 502, None),
        ("sandbox_gone", 502, None),
        ("unreadable", 502, None),
        ("disabled", 502, None),
    ],
)
def test_failed_run_is_graded_only_while_its_sandbox_runs(setup, tmp_path, case, status_code, expected):
    agent, sandbox = setup
    agent.config.verify_after_agent_error = case != "disabled"
    sandbox.status = AsyncMock(return_value=SandboxStatus.STOPPED if case == "sandbox_gone" else SandboxStatus.RUNNING)
    if case in ("killed", "sandbox_gone", "disabled"):
        sandbox.events = failed_export(sandbox, None)
        sandbox.result["return_code"] = 137
    elif case == "timeout":
        export = json.loads(sandbox.events)
        sandbox.events = json.dumps({"messages": export["messages"][:1]})
        sandbox.result.update(return_code=-9, timed_out=True)
    elif case == "unreadable":
        sandbox.events = json.dumps({"messages": "not a list"})
        sandbox.result["return_code"] = 1
    elif case in LAST_TURN_ERRORS:
        export = json.loads(failed_export(sandbox, LAST_TURN_ERRORS[case]))
        export["messages"][-1]["info"].pop("finish")
        sandbox.events = json.dumps(export)
        sandbox.result["return_code"] = 1
    else:
        error = {
            "rejected": API_ERROR,
            "malformed": MALFORMED_API_ERROR,
            "endpoint": RETRYABLE,
            "reset": RESET,
            "fetch": FETCH,
        }[case]
        sandbox.events = failed_export(sandbox, error)
    if case != "unreadable":
        capture_observations(sandbox, tmp_path)
    response, _, closed = run_session(agent, sandbox)
    assert response.status_code == status_code, response.text
    if case in ("reported", "reply_500", "reply_400"):
        body = response.json()
        status = json.loads(expected)["status_code"]
        assert body["status"] == "failed"
        assert body["error"]["message"].startswith(f"HTTP {status}: ")
        assert "graded_agent_error" not in body["metadata"]
        assert body["metadata"]["ng_agent_outcome"] == expected
    elif expected is not None:
        body = response.json()
        assert body["status"] == expected
        assert "graded_agent_error" in body["metadata"]
        if case == "rejected":
            assert body["error"]["message"] == "HTTP 400: Bad request: invalid tool call"
            assert AgentOutcome.model_validate_json(body["metadata"][AGENT_OUTCOME_METADATA_KEY]) == AgentOutcome(
                failure_kind=MODEL_REQUEST_ERROR, status_code=400
            )
        elif case == "timeout":
            assert body["error"] is None
            assert AgentOutcome.model_validate_json(body["metadata"][AGENT_OUTCOME_METADATA_KEY]) == AgentOutcome(
                failure_kind=AGENT_TIMEOUT
            )
        else:
            assert body["error"] is None
            assert AGENT_OUTCOME_METADATA_KEY not in body["metadata"]
        if case != "timeout":
            # The partial transcript reaches the verifier with the run's state.
            assert [item["type"] for item in body["output"]][:3] == [
                "reasoning",
                "function_call",
                "function_call_output",
            ]
        invocation = next(
            record for record in closed["agent_observations"]["records"] if record["kind"] == "agent_invocation"
        )
        assert invocation["status"] == expected
    probes = [call for call in sandbox.exec.await_args_list if call.args[0] == "true"]
    assert len(probes) == int(case in ("killed", "rejected", "malformed", "timeout", "reply_refusal"))


@pytest.mark.parametrize("streamed", [False, True], ids=["direct", "streamed"])
@pytest.mark.parametrize(
    "policy,status_code,forward_refusals,message,action",
    [
        # Only a run that opts into forwarding configuration refusals excludes invalid settings.
        ({}, 400, False, "Unsupported parameter: 'max_tokens'", OutcomeAction.VERIFY),
        ({}, 400, True, "Unsupported parameter: 'max_tokens'", OutcomeAction.FAIL),
        ({}, 400, True, "Invalid tool call", OutcomeAction.VERIFY),
        # An Environment Server that excludes such attempts, or runs them again, now can.
        ({"by_status_code": {400: "fail"}}, 400, False, "Invalid tool call", OutcomeAction.FAIL),
        ({"by_status_code": {400: "retry"}}, 400, False, "Invalid tool call", OutcomeAction.RETRY),
        # A status the default policy does not verify is not graded as the agent's result either.
        ({}, 401, False, "Unauthorized", OutcomeAction.FAIL),
        ({"by_status_code": {401: "verify"}}, 401, False, "Unauthorized", OutcomeAction.VERIFY),
        ({}, 408, False, "Request Timeout", OutcomeAction.RETRY),
        ({}, 425, False, "Too Early", OutcomeAction.RETRY),
    ],
)
def test_a_graded_run_that_ended_on_a_rejected_request_follows_the_outcome_policy(
    setup, tmp_path, policy, status_code, forward_refusals, message, action, streamed
):
    """The failed response an opted-in run returns reaches the policy an Environment Server applies before it
    verifies, with the endpoint's status and the partial work."""
    agent, sandbox = setup
    agent.config.verify_after_agent_error = True
    agent.server_client.global_config_dict["forward_configuration_refusals"] = forward_refusals
    sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    if streamed:
        rejection = {"name": "UnknownError", "data": {"message": json.dumps(f"HTTP {status_code}: {message}")}}
    else:
        rejection = {"name": "APIError", "data": {"message": message, "statusCode": status_code}}
    sandbox.events = failed_export(sandbox, rejection)
    capture_observations(sandbox, tmp_path)
    result, _, _ = run_session(agent, sandbox)
    assert result.status_code == 200, result.text
    response = NeMoGymResponse.model_validate(result.json())
    assert response.status == "failed"
    assert message in response.error.message
    assert "graded_agent_error" in response.metadata
    decision = decide_agent_turn(response, config=AgentOutcomePolicyConfig(**policy))
    assert decision.action == action
    assert decision.cause is not None
    if forward_refusals and action == OutcomeAction.FAIL:
        assert decision.cause.failure_kind == MODEL_REQUEST_REJECTED
    else:
        assert decision.cause.failure_kind == MODEL_REQUEST_ERROR
        assert decision.cause.http_status == status_code
    # Whatever the policy decides, the work done before the rejection stays in the response.
    assert [item.type for item in response.output][:3] == ["reasoning", "function_call", "function_call_output"]


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize(
    "receipt,label,detail",
    [
        # Its tools signalled the supervisor, which ignored the signals, and OpenCode died by a signal.
        (
            {"return_code": 128 + 15, "foreign_signals": 3},
            "agent_killed_harness",
            "the OpenCode runner or OpenCode was killed by signal 15",
        ),
        # A signal status alone does not say who sent it: 137 is also an OOM kill.
        ({"return_code": 128 + 9}, "harness_killed", "the OpenCode runner or OpenCode was killed by signal 9"),
    ],
)
def test_a_harness_killed_while_nobody_stopped_it_is_labelled(setup, tmp_path, verify, receipt, label, detail):
    agent, sandbox = setup
    agent.config.verify_after_agent_error = verify
    sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    sandbox.events = failed_export(sandbox, None)
    sandbox.result.update(receipt)
    capture_observations(sandbox, tmp_path)
    response, _, closed = run_session(agent, sandbox)
    # The label starts the error text, which a graded run repeats.
    error = f"{label}: {detail}; OpenCode exited with code {receipt['return_code']}"
    if verify:
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "failed"
        assert response.json()["metadata"]["graded_agent_error"] == f"exit {receipt['return_code']}: {error}"
    else:
        assert response.status_code == 502
        assert response.json()["detail"].startswith(error)
    gaps = {gap["code"]: gap["detail"] for gap in closed["agent_observations"]["gaps"]}
    assert gaps[label] == detail
    assert not ({"agent_killed_harness", "harness_killed"} - {label}) & gaps.keys()
    signals = receipt.get("foreign_signals")
    assert gaps.get("harness_signals_ignored") == (
        f"stop signals from inside the sandbox, ignored: supervisor {signals}" if signals else None
    )


def supervisor_left_no_receipt(sandbox):
    """End the launch as a SIGKILL of the whole harness does, such as a tool command's ``kill -9 -1``.

    The supervisor dies before it writes its receipt, and the launch shell exits with 137. The launch claim names the
    launch and the provider proves that no sandboxed process remains, so cleanup is confirmed without a receipt.
    """
    create, run_exec = sandbox.create, sandbox.run_exec

    async def killed(**kwargs):
        await create(**kwargs)
        del sandbox.files[f"{sandbox.directory}/{CLEANUP_RECEIPT_FILE}"]
        return SimpleNamespace(error_type=None, return_code=137, stdout="", stderr="")

    async def exec_with_claim(command, **kwargs):
        if command.startswith("readlink ") and LAUNCH_CLAIM_FILE in command:
            return SimpleNamespace(return_code=0, stdout="launch\n", stderr="", error_type=None)
        return await run_exec(command, **kwargs)

    sandbox.launch.side_effect = killed
    sandbox.exec.side_effect = exec_with_claim
    sandbox.exec_processes_terminated = AsyncMock(return_value=True)


def test_a_failed_run_whose_supervisor_left_no_receipt_is_labelled(setup, tmp_path):
    agent, sandbox = setup
    # OpenCode saved no assistant result before the harness was killed.
    sandbox.events = json.dumps({"messages": json.loads(sandbox.events)["messages"][:1]})
    supervisor_left_no_receipt(sandbox)
    capture_observations(sandbox, tmp_path)
    response, _, closed = run_session(agent, sandbox)
    detail = "the process supervisor exited (137) without writing its cleanup receipt"
    assert response.status_code == 502
    assert response.json()["detail"].startswith(f"harness_killed: {detail}; OpenCode produced no assistant result")
    gaps = {gap["code"]: gap["detail"] for gap in closed["agent_observations"]["gaps"]}
    assert gaps["harness_killed"] == detail
    # A missing receipt holds no count of ignored stop signals.
    assert not {"agent_killed_harness", "harness_signals_ignored"} & gaps.keys()


def test_a_completed_run_is_not_labelled_a_kill(setup, tmp_path):
    agent, sandbox = setup
    # The supervisor died after OpenCode saved its answer: only a run with an error is labelled.
    supervisor_left_no_receipt(sandbox)
    capture_observations(sandbox, tmp_path)
    response, _, closed = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "completed"
    gaps = {gap["code"] for gap in closed["agent_observations"]["gaps"]}
    assert not {"agent_killed_harness", "harness_killed"} & gaps


@pytest.mark.parametrize("case", ["stopped", "timed_out", "activation_failed"])
async def test_a_stopped_timed_out_or_failed_activation_is_not_labelled_a_kill(setup, tmp_path, case):
    agent, sandbox = setup
    # Each receipt shows a signal status and ignored stop signals, as a kill by the agent's tools would.
    sandbox.result.update(return_code=128 + 15, foreign_signals=2, timed_out=case == "timed_out")
    if case == "timed_out":
        # OpenCode saved no assistant result before its time limit, so the run has an error to label.
        sandbox.events = json.dumps({"messages": json.loads(sandbox.events)["messages"][:1]})
    capture_observations(sandbox, tmp_path)
    if case == "stopped":
        sandbox.blocked = True

        async def stop_requested():
            # Close's stop request, which the supervisor serves by ending OpenCode with TERM.
            sandbox.result["stopped"] = True
            sandbox.exited.set()
            await asyncio.sleep(0)

        sandbox.request_stop.side_effect = stop_requested
    elif case == "activation_failed":
        create = sandbox.create

        async def connection_lost(**kwargs):
            # OpenCode ran and the supervisor wrote its receipt, but the provider reported the launch's exec as failed.
            await create(**kwargs)
            return SimpleNamespace(error_type="disconnected", return_code=None, stdout="", stderr="connection lost")

        sandbox.launch.side_effect = connection_lost
    request, session_id, task = await activate(agent, sandbox)
    close = AgentCloseSessionRequest(**close_body(session_id))
    if case == "stopped":
        closed = await agent.close_agent_session(request, close)
        with pytest.raises(asyncio.CancelledError):
            await task
    elif case == "timed_out":
        with pytest.raises(HTTPException) as raised:
            await asyncio.wait_for(task, 10)
        # The error text is the run's own, without a label.
        assert raised.value.detail.startswith("OpenCode produced no assistant result")
        closed = await agent.close_agent_session(request, close)
    else:
        with pytest.raises(RuntimeError, match="connection lost"):
            await asyncio.wait_for(task, 10)
        closed = await agent.close_agent_session(request, close)
    gaps = {gap.code: gap.detail for gap in closed.agent_observations.gaps}
    assert not {"agent_killed_harness", "harness_killed"} & gaps.keys()
    assert gaps["harness_signals_ignored"] == "stop signals from inside the sandbox, ignored: supervisor 2"


@pytest.mark.parametrize(
    "case,detail",
    [
        # The harness runner failed before starting OpenCode, or could not start it.
        ("runner_failed", "OpenCode exited with code 125"),
        ("not_started_126", "OpenCode exited with code 126"),
        ("not_started_127", "OpenCode exited with code 127"),
        # A required Gym MCP tool did not connect, or nothing confirmed it before the model ran.
        ("mcp_failed", "Required Gym MCP tools could not be initialized: task_tools: failed (connection refused)"),
        ("mcp_unconfirmed", "Required Gym MCP tools were not confirmed before the model call: task_tools"),
        # Never confirmed, and OpenCode then exited nonzero after a model step: still a setup failure.
        ("mcp_unconfirmed_exit_1", "OpenCode exited with code 1"),
        # OpenCode exited nonzero before any model step ran (for example on an invalid model setting).
        ("no_model_step", "OpenCode exited with code 1"),
    ],
)
def test_setup_failure_is_not_graded(setup, case, detail):
    # The sandbox still runs, but a run that never got going is a Gym or setup failure, not the agent's result.
    agent, sandbox = setup
    agent.config.verify_after_agent_error = True
    sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    body = seed()
    if case.startswith("mcp_"):
        grant = {"kind": "mcp", "name": "task_tools", "required": True, "connection": {"url": "http://r.example/mcp"}}
        body = AgentSeedSessionRequest.model_validate({**body.model_dump(mode="json"), "tool_accesses": [grant]})
        wait_exit = sandbox.wait_exit

        async def record_status_then_exit():
            # mcp_unconfirmed: the plugin never replaces the null status the adapter staged.
            if case == "mcp_failed":
                status = {"task_tools": {"status": "failed", "error": "connection refused"}}
                sandbox.files[f"{sandbox.directory}/mcp-status.json"] = json.dumps(status)
            return await wait_exit()

        sandbox.wait_exit = record_status_then_exit
        if case == "mcp_unconfirmed_exit_1":
            sandbox.result["return_code"] = 1
    elif case == "no_model_step":
        export = json.loads(sandbox.events)
        sandbox.events = json.dumps({"messages": export["messages"][:1]})
        sandbox.result["return_code"] = 1
    else:
        # OpenCode never ran: no session to export.
        sandbox.events = json.dumps({"messages": []})
        sandbox.result["return_code"] = int(case.rsplit("_", 1)[-1]) if case.startswith("not_started") else 125
    response, _, _ = run_session(agent, sandbox, body)
    assert response.status_code == 502, response.text
    assert response.json()["detail"] == detail
    assert not [call for call in sandbox.exec.await_args_list if call.args[0] == "true"]


@pytest.mark.parametrize(
    "error,action",
    [(REPLY_500, OutcomeAction.RETRY), (REPLY_400, OutcomeAction.VERIFY), (REPLY_404, OutcomeAction.FAIL)],
)
def test_failure_inside_a_reply_keeps_its_status_with_the_default_setting(setup, tmp_path, error, action):
    # verify_after_agent_error is off: the turn states the outcome that the same status of an HTTP reply gives.
    agent, sandbox = setup
    assert agent.config.verify_after_agent_error is False
    export = json.loads(failed_export(sandbox, error))
    export["messages"][-1]["info"].pop("finish")
    sandbox.events = json.dumps(export)
    sandbox.result["return_code"] = 1
    capture_observations(sandbox, tmp_path)
    response, _, _ = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], "graded_agent_error" in body["metadata"]) == ("failed", False)
    assert json.loads(body["metadata"]["ng_agent_outcome"])["failure_kind"] == "model_request_error"
    assert agent_outcome_policy(NeMoGymResponse.model_validate(body)) == action


def test_model_endpoint_failures_are_recognized():
    assert all(_is_model_endpoint_failure(error) for error in (RETRYABLE, RESET, FETCH, REPLY_500, REPLY_429))
    assert _is_model_endpoint_failure({"name": "APIError", "data": {"message": "Too many", "statusCode": 429}})
    assert not any(_is_model_endpoint_failure(error) for error in (API_ERROR, REPLY_400, REPLY_REFUSAL))
    assert not _is_model_endpoint_failure({"name": "ContextOverflowError", "data": {"message": "too long"}})
    assert not _is_model_endpoint_failure(MALFORMED_API_ERROR)
    assert not _is_model_endpoint_failure(None)


@pytest.mark.parametrize(
    "error,status",
    [(REPLY_500, 500), (REPLY_429, 429), (REPLY_400, 400), (REPLY_404, 404), (REPLY_REFUSAL, None)],
)
def test_failure_inside_a_reply_is_classified_by_the_status_of_its_message(error, status):
    native = {"error": error, "time": {"completed": 1}}
    cleanup = {"return_code": 1, "timed_out": False, "error": None}
    assert OpenCodeAgent._reported_model_error(native, cleanup) is (status is not None)
    assert OpenCodeAgent.classify_outcome(None, native) == (
        AgentOutcome(failure_kind="unknown")
        if status is None
        else AgentOutcome(failure_kind="model_request_error", status_code=status)
    )


def test_status_of_an_api_error_comes_before_the_status_in_its_message():
    error = {"name": "APIError", "data": {"statusCode": 502, "message": "HTTP 429: busy"}}
    assert OpenCodeAgent.classify_outcome(None, {"error": error}).status_code == 502


@pytest.mark.parametrize("enabled", [False, True])
def test_oom_score_setting_reaches_the_runner(setup, enabled):
    agent, sandbox = setup
    agent.config.raise_oom_score_adj = enabled
    response, payload, _ = run_session(agent, sandbox)
    assert response.status_code == 200, response.text
    assert ("oom_score_adj" in payload["setup"]) is enabled


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/oom_score_adj")
def test_runner_raises_the_oom_score_for_opencode_and_its_tools(tmp_path):
    before = int(Path("/proc/self/oom_score_adj").read_text())
    after = 0 if before < 0 else 1000
    argv = asyncio.run(stage(tmp_path, ["bash", "-c", "cat /proc/self/oom_score_adj"], raise_oom_score_adj=True))
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    # The runner records what it changed, and OpenCode (here the child) inherits the score.
    assert f"oom_score_adj: {before} -> {after}" in completed.stderr
    assert (tmp_path / "stdout.jsonl").read_text().strip() == str(after)
