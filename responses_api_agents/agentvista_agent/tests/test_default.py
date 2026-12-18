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
"""Exercise the original execution loop with a policy/tool/judge fixture."""

import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from responses_api_agents.agentvista_agent.runtime.data import inventory
from responses_api_agents.agentvista_agent.runtime.default_worker import run


@pytest.mark.parametrize("output_tokens", [-1, 0, 65536, 70000])
def test_invalid_generation_limits_are_setup_failures_before_any_model_or_judge_call(
    tmp_path, monkeypatch, output_tokens
):
    from responses_api_agents.agentvista_agent.runtime import default_worker

    def unexpected(*args):
        pytest.fail("Invalid limits must be rejected before source loading or inference")

    monkeypatch.setattr(default_worker, "verify_source", unexpected)
    result = run({"output": str(tmp_path), "output_tokens": output_tokens, "defer_verification": True})
    assert result["mask_sample"] is True
    assert result["failure_kind"] == "agentvista:setup"
    assert result["verify"]["status"] == "ERROR"
    assert "Invalid generation limits" in result["error"]
    assert "verification_pending" not in result
    assert "judge_responses" not in result


@pytest.mark.parametrize("tool_name", ["web_search", "code_interpreter"])
@pytest.mark.parametrize("judge", ["0", "1", "provider-error", "deferred"])
def test_original_loop_tool_feedback_and_judge_status(tmp_path: Path, monkeypatch, judge: str, tool_name: str) -> None:
    source = os.environ.get("AGENTVISTA_ROOT")
    if not source:
        pytest.skip("Set AGENTVISTA_ROOT to the pinned upstream source")
    from PIL import Image

    sys.path.insert(0, source)
    # This unit fixture avoids importing Torch just to load a small local image.
    image_loader = ModuleType("qwen_vl_utils")
    image_loader.fetch_image = lambda spec: Image.open(spec["image"]).convert("RGB")
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", image_loader)
    from engine.api import api_model_caller, api_processors
    from tools import get_tool
    from utils.general_qa_tool import GPT4VisionClient

    image = tmp_path / "input.png"
    Image.new("RGB", (320, 200), "red").save(image)
    dataset = tmp_path / "tasks.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "question_id": "fixture",
                    "problem": "Read the image and search for 42.",
                    "images": [image.name],
                    "solution": "42",
                }
            ]
        )
    )
    calls = []

    def policy(model, messages, sampling, tools):
        calls.append(json.loads(json.dumps(messages)))
        assert os.environ["REASONING_END_POINT"] == "http://gym/rollout/fixture/v1/chat/completions"
        assert "REASONING_API_KEY_2" not in os.environ
        assert any(part.get("type") == "image_url" for part in messages[1]["content"])
        if len(calls) == 1:
            return {
                "role": "assistant",
                "content": "<think>Draft reasoning must not enter history.</think>",
                "tool_calls": [
                    {
                        "id": "search-1",
                        "type": "function",
                        "index": 0,
                        "function": {
                            "index": 0,
                            "name": tool_name,
                            "arguments": json.dumps(
                                {"query": "42"}
                                if tool_name == "web_search"
                                else {"code": 'print("Evidence: 42"); original_image.crop((0,0,30,20))'}
                            ),
                        },
                    }
                ],
            }
        for message in messages:
            for call in message.get("tool_calls") or []:
                assert "index" not in call
                assert "index" not in call["function"]
        assert any(row.get("role") == "tool" and "Evidence: 42" in str(row.get("content")) for row in messages)
        assert "Draft reasoning" not in json.dumps(messages)
        return "<think>Considering <answer>draft</answer>.</think><answer>42</answer>"

    monkeypatch.setattr(api_model_caller, "call_vision_api", policy)
    monkeypatch.setattr(get_tool("web_search"), "call", lambda *args, **kwargs: "Evidence: 42")

    def judge_query(*args, **kwargs):
        if judge == "deferred":
            raise AssertionError("The agent must not call the answer judge")
        return ("" if judge == "provider-error" else judge, "Explanation: fixture")

    monkeypatch.setattr(GPT4VisionClient, "query", judge_query)
    monkeypatch.setattr(api_processors, "compute_score", api_processors.compute_score)
    for key in (
        "VERIFIER_API_KEY",
        "VERIFIER_END_POINT",
        "VERIFIER_MODEL_NAME",
        "AGENTVISTA_VISIT_API_KEY",
        "AGENTVISTA_VISIT_API_ENDPOINT",
        "AGENTVISTA_VISIT_MODEL_NAME",
    ):
        monkeypatch.setenv(key, "fixture")
    monkeypatch.setenv("SERPAPI_KEY", "fixture")
    monkeypatch.setenv("REASONING_API_KEY_2", "must-be-removed")
    persistent = tmp_path / "persistent"
    persistent.mkdir()
    mounted = tmp_path / "mounted"
    mounted.symlink_to(persistent, target_is_directory=True)
    config = {
        "defer_verification": judge == "deferred",
        "output": str(mounted / "episode"),
        "source_root": source,
        "dataset": str(dataset),
        "image_folder": str(tmp_path),
        "task_id": "fixture",
        "source_sha256": inventory(dataset, tmp_path)["fixture"]["source_sha256"],
        "endpoint": "http://gym/rollout/fixture/v1",
        "model": "fixture",
        "default_max_turns": 4,
    }
    result = run(config)
    assert result["artifacts"] == str(mounted / "episode")
    assert (persistent / "episode/result.json").is_file()
    assert len(calls) == 2, result
    assert result["native_trajectory"] and result["harness"] == "default"
    assert result["agent_output"] == "42"
    if judge == "deferred":
        assert result["verification_pending"] is True and result["mask_sample"] is True
        assert result["judge_responses"][-1].endswith("<answer>42</answer>")
        assert result["verify"]["status"] == "ERROR"
    elif judge == "provider-error":
        assert result["mask_sample"] and result["verify"]["status"] == "ERROR"
    else:
        assert not result["mask_sample"], result
        assert "failure_kind" not in result
        assert result["reward"] == float(judge)
        assert result["verify"]["status"] == ("PASS" if judge == "1" else "FAIL")
