# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Hermes sends each served reply back so that token capture finds the call that produced it."""

import itertools
import json
import os
import subprocess
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.models.token_capture import RolloutLineage
from nemo_gym.models.token_capture.records import response_to_output_items, strip_token_fields
from responses_api_agents.hermes_agent.app import HermesAgent
from responses_api_agents.hermes_agent.runtime import host_python
from responses_api_agents.hermes_agent.tests.test_app import _config
from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run


_IDS = itertools.count()


def _served(content: str | None, commands: tuple[str, ...] = (), *, finish_reason: str | None = None) -> dict:
    """A reply as a model server with a reasoning parser serves it on Chat Completions: reasoning inline in content.

    Tool call IDs have vLLM's form, unique in the session.
    """
    message: dict = {"role": "assistant", "content": content}
    if commands:
        message["tool_calls"] = [
            {
                "id": f"chatcmpl-tool-{next(_IDS):032x}",
                "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": command})},
            }
            for command in commands
        ]
    return {
        "id": f"chatcmpl-{next(_IDS)}",
        "object": "chat.completion",
        "created": 0,
        "model": "policy_model",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason or ("tool_calls" if commands else "stop"),
                "message": message,
            },
        ],
    }


def _resolutions(requests: list[dict], replies: list[dict]) -> list[tuple[str, str | None, str]]:
    """Resolve each request against the calls before it, as capture's fingerprint mode does."""
    lineage = RolloutLineage()
    decisions = []
    for index, (request, reply) in enumerate(zip(requests, replies)):
        messages = request["messages"]
        status, node, reason = lineage.resolve_node(messages)
        decisions.append((status.value, node.call_id if node else None, reason))
        served_items, _ = strip_token_fields(response_to_output_items(reply))
        lineage.record(
            f"call-{index}",
            messages + served_items,
            cum_tokens=list(range(index + 1)),
            digest=f"digest-{index}",
            context_len=len(messages),
        )
    return decisions


# Each scenario: the replies the Model Server serves in order, and the Hermes turn limit.
SCENARIOS = {
    # One rollout of the 2026-12-03 run: reasoning, spaces around the text, two parallel calls, then one call.
    "reasoning_text_parallel_calls": (
        [
            _served("<think>\nI will read both.\n</think>\n\nLet me look.\n", ("printf a", "printf b")),
            _served("<think>\nOne more.\n</think>\n\nChecking c.\n", ("printf c",)),
            _served("<think>\nDone.\n</think>\n\nAll done.\n"),
        ],
        4,
    ),
    # Single calls only: no ID renaming applies; the reasoning tags and the spaces still differ.
    "reasoning_single_calls": (
        [
            _served("<think>\nRead a.\n</think>\n\n", ("printf a",)),
            _served("<think>\nRead b.\n</think>\n", ("printf b",)),
            _served("<think>\nDone.\n</think>\n\nAll done."),
        ],
        4,
    ),
    # No reasoning: only the spaces around the text differ.
    "text_with_spaces_single_call": ([_served("  Let me look.\n", ("printf a",)), _served("All done.")], 3),
    # No reasoning and no text: only the parallel tool call IDs differ.
    "parallel_calls_only": ([_served(None, ("printf a", "printf b")), _served("All done.")], 3),
    # The turn limit is reached after one call: Hermes asks for a summary of the work.
    "iteration_limit_summary": (
        [
            _served("<think>\nRead a.\n</think>\n\nReading a.\n", ("printf a",)),
            _served("<think>\nSummarize.\n</think>\n\nRead a only.\n"),
        ],
        1,
    ),
    # The output cap cuts the reply: Hermes asks the model to continue it.
    "length_continuation": (
        [
            _served("<think>\nTwo parts.\n</think>\n\nThe first part", finish_reason="length"),
            _served(" and the second part.\n"),
        ],
        3,
    ),
}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_hermes_call_after_the_first_resolves_to_the_call_before_it(tmp_path, scenario) -> None:
    replies, max_turns = SCENARIOS[scenario]
    with _ModelServer(replies) as model:
        output = _run(_payload(model.base_url, max_turns=max_turns), tmp_path)

    # Only the requests carry the served text: Hermes' saved history keeps its own text.
    saved = [message["content"] or "" for message in output["result"]["messages"] if message["role"] == "assistant"]
    assert saved and all("<think>" not in text and text == text.strip() for text in saved), saved
    assert len(model.requests) == len(replies)
    decisions = _resolutions(model.requests, replies)
    # The strict fingerprint matches (no fallback reason): the history Hermes sent holds the served text and IDs.
    assert decisions == [("root", None, "")] + [
        ("resolved", f"call-{index}", "") for index in range(len(replies) - 1)
    ], json.dumps([message for message in model.requests[-1]["messages"] if message["role"] != "system"], indent=1)
    # The Model Server served the reasoning inline, so no replayed turn carries a reasoning key.
    assert not [
        message
        for request in model.requests
        for message in request["messages"]
        if message["role"] == "assistant" and {"reasoning", "reasoning_content"} & message.keys()
    ]


@pytest.mark.parametrize("gym_config", [True, False])
def test_session_title_makes_no_model_call(tmp_path, gym_config) -> None:
    """Gym's configuration keeps Hermes' session titles off, as a guard: the runner passes no session database."""
    probe = """
import json, sys
from agent.title_generator import generate_title
runtime = {"model": "policy_model", "provider": "custom", "base_url": sys.argv[1], "api_key": "gym"}
print(json.dumps(generate_title("Fix the failing parser test", main_runtime=runtime, timeout=30)))
"""
    config = HermesAgent(config=_config(), server_client=MagicMock(spec=ServerClient))._build_config()
    (tmp_path / "config.yaml").write_text(config if gym_config else "model: policy_model\n")
    with _ModelServer([_completion({"content": '{"title": "Fix parser test"}'})]) as model:
        completed = subprocess.run(
            [str(host_python()), "-c", probe, model.base_url],
            capture_output=True,
            text=True,
            env={**os.environ, "HERMES_HOME": str(tmp_path)},
            timeout=120,
        )

    assert completed.returncode == 0, completed.stderr
    if gym_config:
        assert json.loads(completed.stdout.splitlines()[-1]) is None
        assert model.requests == []
    else:
        assert json.loads(completed.stdout.splitlines()[-1]) == "Fix parser test"
        assert [request.get("reasoning_effort") for request in model.requests] == ["none"]


def test_truncated_reply_without_text_keeps_thinking_mode_with_the_model_server(tmp_path) -> None:
    """Hermes turns thinking off with ``reasoning_effort: none`` after a ``length`` reply with no text; Gym drops it."""
    with _ModelServer([_served("", finish_reason="length"), _served("All done.")]) as model:
        _run(_payload(model.base_url, max_turns=3), tmp_path)

    assert [request.get("reasoning_effort") for request in model.requests] == [None, None]
