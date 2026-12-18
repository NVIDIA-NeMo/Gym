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
"""The pinned Pi CLI forwards prompt and tool controls to a loopback model."""

from unittest.mock import patch

import pytest

from nemo_gym.config import ModelServerRef
from responses_api_agents.pi_agent.tests.test_app import _make_agent
from responses_api_agents.pi_agent.tests.test_sandbox import (
    _finish_tool_server,
    _finishing_model,
    _http_server,
    _pinned_pi_package,
)


@pytest.mark.parametrize("mode", ["append", "replace"])
@pytest.mark.parametrize("enable_tools", [True, False])
async def test_pinned_pi_receives_prompt_and_builtin_tool_controls(tmp_path, monkeypatch, mode, enable_tools):
    _pinned_pi_package()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(key, raising=False)
    requests = []
    with _http_server(_finishing_model(requests, [])) as model_url:
        agent = _make_agent(
            workspace_root=str(tmp_path),
            model="synthetic",
            model_server=ModelServerRef(type="responses_api_models", name="policy"),
            system_prompt_mode=mode,
            enable_tools=enable_tools,
        )
        with (
            patch("responses_api_agents.pi_agent.app.ensure_pi"),
            patch.object(agent, "_resolve_model_base_url", return_value=model_url),
        ):
            output, _, _, _ = await agent._run_pi(
                "Synthetic user task", "G10 replacement marker", collect_observations=False, timeout=30
            )
    assert output[0].content[0].text == "Done."
    assert len(requests) == 1
    system = "\n".join(message["content"] for message in requests[0]["messages"] if message["role"] == "system")
    assert "G10 replacement marker" in system
    assert ("You are a coding assistant running inside pi" in system) is (mode == "append")
    assert requests[0]["messages"][-1]["content"] == [{"type": "text", "text": "Synthetic user task"}]
    assert bool(requests[0].get("tools")) is enable_tools


async def test_pinned_pi_keeps_explicit_mcp_tools_when_builtins_are_disabled(tmp_path, monkeypatch):
    _pinned_pi_package()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(key, raising=False)
    requests = []
    with _http_server(_finish_tool_server([])) as mcp_url, _http_server(_finishing_model(requests, [])) as model_url:
        agent = _make_agent(
            workspace_root=str(tmp_path),
            model="synthetic",
            model_server=ModelServerRef(type="responses_api_models", name="policy"),
            enable_tools=False,
            mcp_servers={"resources": {"url": mcp_url}},
        )
        with (
            patch("responses_api_agents.pi_agent.app.ensure_pi"),
            patch.object(agent, "_resolve_model_base_url", return_value=model_url),
        ):
            output, _, _, _ = await agent._run_pi("Synthetic task", None, collect_observations=False, timeout=30)
    assert output[0].content[0].text == "Done."
    assert [tool["function"]["name"] for tool in requests[0]["tools"]] == ["resources_finish"]


@pytest.mark.parametrize("mode", ["append", "replace"])
@pytest.mark.parametrize("plain", [False, True])
async def test_pinned_pi_leaves_its_documentation_out_of_a_plain_system_prompt(tmp_path, monkeypatch, plain, mode):
    _pinned_pi_package()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(key, raising=False)
    # A task that sets its own time in its instructions.
    task_prompt = "G10 task instructions\nCurrent date: 2020-01-01\nWork as of that date."
    requests = []
    with _http_server(_finishing_model(requests, [])) as model_url:
        agent = _make_agent(
            workspace_root=str(tmp_path),
            model="synthetic",
            model_server=ModelServerRef(type="responses_api_models", name="policy"),
            plain_system_prompt=plain,
            system_prompt_mode=mode,
        )
        with (
            patch("responses_api_agents.pi_agent.app.ensure_pi"),
            patch.object(agent, "_resolve_model_base_url", return_value=model_url),
        ):
            output, _, _, _ = await agent._run_pi(
                "Synthetic user task", task_prompt, collect_observations=False, timeout=30
            )
    assert output[0].content[0].text == "Done."
    system = "\n".join(message["content"] for message in requests[0]["messages"] if message["role"] == "system")
    # The rest of the prompt stays: the task's instructions whole, their date line included, Pi's preamble when the
    # task's prompt is appended to it, and Pi's tools.
    assert task_prompt in system
    assert ("You are a coding assistant running inside pi" in system) is (mode == "append")
    assert bool(requests[0].get("tools"))
    assert ("Pi documentation" in system) is (mode == "append" and not plain)
