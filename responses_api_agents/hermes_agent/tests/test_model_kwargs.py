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
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from responses_api_agents.hermes_agent.model_kwargs import _model_api_kwargs


@pytest.mark.parametrize("source", ["extra_body", "metadata"])
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("preserve_history", [False, True])
def test_thinking_is_owned_by_model_server(source, thinking, preserve_history):
    template = {"enable_thinking": thinking, "other_template_setting": "kept"}
    original = {
        "model": "policy",
        "metadata": {"trace_id": "episode"},
        "extra_body": {"other_provider_setting": 42},
    }
    original[source]["chat_template_kwargs"] = json.dumps(template) if source == "metadata" else template
    before = deepcopy(original)
    result = _model_api_kwargs(original, preserve_reasoning_history=preserve_history)
    assert original == before
    assert result["model"] == "policy"
    assert result["extra_body"] == {"other_provider_setting": 42}
    assert result["metadata"]["trace_id"] == "episode"
    expected = {"other_template_setting": "kept"}
    if preserve_history:
        expected["truncate_history_thinking"] = False
    assert json.loads(result["metadata"]["chat_template_kwargs"]) == expected


@pytest.mark.parametrize("preserve_history", [False, True])
def test_absent_thinking_does_not_inject_a_default(preserve_history):
    result = _model_api_kwargs({}, preserve_reasoning_history=preserve_history)
    expected = {"metadata": {"chat_template_kwargs": json.dumps({"truncate_history_thinking": False})}}
    assert result == (expected if preserve_history else {})


def test_template_settings_merge_without_mutating_hermes_input():
    original = {
        "metadata": {"chat_template_kwargs": json.dumps({"from_metadata": 1, "shared": "old"})},
        "extra_body": {"chat_template_kwargs": {"from_extra_body": 2, "shared": "new"}},
    }
    before = deepcopy(original)
    result = _model_api_kwargs(original, preserve_reasoning_history=False)
    assert "extra_body" not in result
    assert json.loads(result["metadata"]["chat_template_kwargs"]) == {
        "from_metadata": 1,
        "from_extra_body": 2,
        "shared": "new",
    }
    assert original == before


def test_partial_echo_in_overridden_messages_cannot_select_an_older_prefix():
    old = {"role": "assistant", "content": "first", "prompt_token_ids": [1], "generation_token_ids": [2]}
    partial = {"role": "assistant", "content": "second", "prompt_token_ids": [1, 2, 3], "generation_token_ids": []}
    override = {"messages": [old, partial]}
    original = deepcopy(override)
    kwargs = _model_api_kwargs({"messages": [old], "extra_body": override}, preserve_reasoning_history=False)
    assert kwargs["extra_body"]["messages"] == [
        {"role": "assistant", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    assert override == original


def test_standalone_runner_loads_shared_helper_without_gym_on_path(tmp_path):
    source = Path(__file__).parents[1]
    for name in ("sandbox_runner.py", "sandbox_observer.py", "model_kwargs.py"):
        shutil.copyfile(source / name, tmp_path / name)
    # -S excludes site-packages (including Gym); only the uploaded runtime files are importable.
    completed = subprocess.run(
        [sys.executable, "-S", str(tmp_path / "sandbox_runner.py")],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )
    assert completed.returncode == 2
    assert "usage: sandbox_runner.py" in completed.stderr
    assert "ImportError" not in completed.stderr


@pytest.mark.parametrize(
    "rewrite", [None, "name", "id", "arguments", "drop", "order", "reasoning_content", "reasoning_details"]
)
def test_only_unchanged_tool_history_keeps_sampled_token_arrays(tmp_path, rewrite):
    """Use the pinned normalizer/serializer without a server or modifying Hermes's history policy."""
    import os

    from responses_api_agents.hermes_agent.runtime import host_python
    from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion

    completion = _completion(
        {
            "content": None,
            "tool_calls": [
                {"id": "call-one", "type": "function", "function": {"name": "termnal", "arguments": "{}"}},
                {"id": "call-two", "type": "function", "function": {"name": "other", "arguments": "{}"}},
            ],
            "generation_token_ids": [5],
            "generation_log_probs": [-0.1],
        }
    )
    raw = completion["choices"][0]["message"]
    raw["reasoning_content"] = "I will call the tools."
    if rewrite in ("reasoning_content", "reasoning_details"):
        text = "Authorization: Bearer " + "x" * 40
        raw[rewrite] = text if rewrite == "reasoning_content" else [{"type": "reasoning.text", "text": text}]
    probe = """
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
from openai.types.chat import ChatCompletion
from run_agent import AIAgent
from model_kwargs import configure_model_calls
agent = AIAgent(base_url='http://127.0.0.1:9/v1', api_key='gym', model='policy_model', provider='custom',
    api_mode='chat_completions', quiet_mode=True, enabled_toolsets=[], skip_memory=True,
    skip_context_files=True, skip_background_review=True, max_iterations=1)
rewrite = json.loads(sys.argv[3])
configure_model_calls(agent, preserve_reasoning_history=False, retain_inline_tokens_on_tool_id_change=rewrite != 'id')
response = ChatCompletion.model_validate(json.loads(sys.argv[2]))
normalized = agent._get_transport().normalize_response(response)
if rewrite == 'name':
    normalized.tool_calls[0].name = 'terminal'
elif rewrite == 'id':
    normalized.tool_calls[0].id = 'repaired-id'
elif rewrite == 'arguments':
    normalized.tool_calls[0].arguments = '{"command":"true"}'
elif rewrite == 'drop':
    normalized.tool_calls.pop()
elif rewrite == 'order':
    normalized.tool_calls.reverse()
message = agent._build_assistant_message(normalized, 'stop')
pathlib.Path(sys.argv[4]).write_text(json.dumps({'message': message, 'raw': response.model_dump(mode='json')}))
"""
    output = tmp_path / "result.json"
    completed = subprocess.run(
        [
            str(host_python()),
            "-I",
            "-c",
            probe,
            str(Path(__file__).parents[1]),
            json.dumps(completion),
            json.dumps(rewrite),
            str(output),
        ],
        env={**os.environ, "HERMES_HOME": str(tmp_path / "home")},
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text())
    raw = result["raw"]["choices"][0]["message"]
    assert raw["tool_calls"] == completion["choices"][0]["message"]["tool_calls"]
    assert raw["generation_token_ids"] == [5]
    if rewrite in ("reasoning_content", "reasoning_details"):
        assert result["message"].get(rewrite) != raw[rewrite]
    if rewrite is None:
        assert result["message"]["generation_token_ids"] == [5]
        assert result["message"]["generation_log_probs"] == [-0.1]
    else:
        assert "generation_token_ids" not in result["message"]
        assert "generation_log_probs" not in result["message"]
