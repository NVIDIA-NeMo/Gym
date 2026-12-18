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

import json
import os
import subprocess
from pathlib import Path

import pytest

from responses_api_agents.hermes_agent.runtime import host_python
from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run
from responses_api_agents.hermes_agent.tests.test_tool_name_replay import _export_response, _run_vanilla


@pytest.mark.usefixtures("isolated_working_directory")
def test_inline_thinking_final_exports_its_served_identity_without_changing_native_history(tmp_path):
    answer = _completion({"content": "<think>Careful reasoning.</think>Final answer."}) | {
        "id": "served-thinking-final"
    }
    requests = []
    for run in (_run_vanilla, _run):
        with _ModelServer([answer]) as model:
            output = run(_payload(model.base_url, max_turns=3), tmp_path)
        assert len(model.requests) == 1
        requests.append(model.requests[0]["messages"])
    assert requests[0] == requests[1]
    result = output["result"]
    assert result["terminal_response_id"] == answer["id"]
    message = result["messages"][-1]
    assert message["content"] == "Final answer."
    assert message["reasoning"] == "Careful reasoning."
    assert not any(key.startswith("gym_") or key.startswith("_gym_") for key in message)
    response = _export_response(result)
    assert response.id == answer["id"]
    assert response.output[0].type == "reasoning"
    assert response.output[-1].content[0].text == "Final answer."


@pytest.mark.parametrize("changed", ["content", "reasoning_content", "refusal"])
@pytest.mark.parametrize("inline", [False, True])
def test_changed_final_answer_cannot_claim_sampled_tokens_or_identity(tmp_path, changed, inline):
    text = "Authorization: Bearer " + "x" * 40
    sampled = {"content": "Final answer.", changed: text}
    if inline:
        sampled.update(prompt_token_ids=[11], generation_token_ids=[42], generation_log_probs=[-0.25])
    answer = _completion(sampled) | {"id": "served-original"}
    with _ModelServer([answer]) as model:
        result = _run(_payload(model.base_url, max_turns=3), tmp_path)["result"]
        assert len(model.requests) == 1
    assert result["completed"]
    final = result["messages"][-1]
    assert final.get(changed) != text
    assert not result.get("terminal_response_id")
    assert not any(key in final for key in ("prompt_token_ids", "generation_token_ids", "generation_log_probs"))
    exported = _export_response(result)
    assert exported.id != "served-original"
    assert all(not item.generation_token_ids for item in exported.output if item.type == "message")


def test_terminal_identity_requires_the_retained_object_and_one_unchanged_source(tmp_path):
    probe = """
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
from openai.types.chat import ChatCompletion
from run_agent import AIAgent
from model_kwargs import configure_model_calls, retained_terminal_response_id

def agent():
    return AIAgent(base_url='http://127.0.0.1:9/v1', api_key='gym', model='policy_model', provider='custom',
        api_mode='chat_completions', quiet_mode=True, enabled_toolsets=[], skip_memory=True,
        skip_context_files=True, skip_background_review=True, max_iterations=1)
def build(owner, response_id):
    raw = {'id': response_id, 'choices': [{'index': 0, 'finish_reason':'stop',
        'message': {'role':'assistant', 'content':'same answer'}}],
        'created':0, 'model':'model', 'object':'chat.completion'}
    normalized = owner._get_transport().normalize_response(ChatCompletion.model_validate(raw))
    return owner._build_assistant_message(normalized, 'stop')
parent = agent()
configure_model_calls(parent, preserve_reasoning_history=False)
first = build(parent, 'retained-first')
discarded = build(parent, 'discarded-last-api')
result = lambda row, **extra: {'messages': [row], **extra}
checks = {'older_retained_object': retained_terminal_response_id(parent, result(first)),
    'discarded_is_not_retained': retained_terminal_response_id(parent, result(dict(first))),
    'conflicting_declared_id': retained_terminal_response_id(parent, result(first, terminal_response_id='discarded-last-api')),
    'transformed': retained_terminal_response_id(parent, result(first, response_transformed=True)),
    'interrupted': retained_terminal_response_id(parent, result(first, interrupted=True)),
    'failed': retained_terminal_response_id(parent, result(first, failed=True)),
    'synthetic_tail': retained_terminal_response_id(parent, {'messages':[first, {'role':'assistant','content':'same answer'}]}),
    'unanswered_tail': retained_terminal_response_id(parent, {'messages':[first, {'role':'user','content':'continue'}]})}
first['content'] = 'rewritten answer'
checks['changed_after_build'] = retained_terminal_response_id(parent, result(first))
first['content'] = object()
checks['unserializable_change'] = retained_terminal_response_id(parent, result(first))
first['content'] = 'same answer'
child = agent()
configure_model_calls(child, preserve_reasoning_history=False)
child_row = build(child, 'child-only')
checks['child_cannot_own_parent_final'] = retained_terminal_response_id(parent, result(child_row))
checks['parent_ignores_child_last_call'] = retained_terminal_response_id(parent, result(first))
checks['child_owns_its_row'] = retained_terminal_response_id(child, result(child_row))
# A reused native object must not silently choose between two source responses.
ambiguous = agent()
shared = {'role':'assistant','content':'same answer'}
ambiguous._build_assistant_message = lambda *args: shared
configure_model_calls(ambiguous, preserve_reasoning_history=False)
build(ambiguous, 'source-a')
build(ambiguous, 'source-b')
checks['ambiguous_object'] = retained_terminal_response_id(ambiguous, result(shared))
pathlib.Path(sys.argv[2]).write_text(json.dumps(checks))
"""
    output = tmp_path / "identity.json"
    completed = subprocess.run(
        [str(host_python()), "-I", "-c", probe, str(Path(__file__).parents[1]), str(output)],
        env={**os.environ, "HERMES_HOME": str(tmp_path / "home")},
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    checks = json.loads(output.read_text())
    assert checks.pop("older_retained_object") == "retained-first"
    assert checks.pop("parent_ignores_child_last_call") == "retained-first"
    assert checks.pop("child_owns_its_row") == "child-only"
    assert all(value is None for value in checks.values()), checks


def test_failed_summary_does_not_assign_the_last_retry_to_a_synthetic_final(tmp_path):
    tool = _completion(
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": json.dumps({"command": "printf checked"})},
                }
            ],
        }
    ) | {"id": "tool-before-summary"}
    answers = [
        tool,
        _completion({"content": ""}) | {"id": "empty-summary-first"},
        _completion({"content": ""}) | {"id": "empty-summary-last"},
    ]
    with _ModelServer(answers) as model:
        output = _run(_payload(model.base_url, max_turns=1), tmp_path)
    assert len(model.requests) == 3
    result = output["result"]
    assert result["stop_reason"] == "max_iterations"
    assert result["final_response"]
    assert result.get("terminal_response_id") is None
    # Inspect the actual finalized history; adding another synthetic row would hide a bad ID on this final.
    assert result["messages"][-1]["role"] == "assistant"
    assert result["messages"][-1]["content"] == result["final_response"]
    response = _export_response(result)
    assert response.id.startswith("resp_")
    assert response.id not in {answer["id"] for answer in answers}
