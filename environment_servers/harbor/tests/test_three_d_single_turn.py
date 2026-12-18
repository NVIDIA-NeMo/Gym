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

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.three_d_codebench.prepare import VIEWS
from environment_servers.harbor.app import HarborEnvironmentServer, HarborEnvironmentServerConfig
from environment_servers.harbor.three_d_single_turn import SingleTurnBlender, single_request
from nemo_gym.core import NeMoGymResponse
from nemo_gym.data.tasks.harbor import HarborTaskInput


@pytest.fixture
def single_turn_server(tmp_path):
    config = HarborEnvironmentServerConfig(
        name="harbor",
        host="127.0.0.1",
        port=8080,
        entrypoint="three_d_single_turn.py",
        agent_server={"type": "responses_api_agents", "name": "simple_agent"},
        tasksets={},
        artifacts_dir=tmp_path,
    )
    return SingleTurnBlender.model_construct(config=config)


@pytest.mark.parametrize("track", ["image_to_3d", "text_to_3d"])
async def test_single_turn_sends_published_inputs_without_exposing_the_sandbox_or_changing_the_transcript(
    tmp_path, monkeypatch, single_turn_server, track
):
    step = tmp_path / "steps/model"
    step.mkdir(parents=True)
    if track == "image_to_3d":
        views = step / "workdir/views"
        views.mkdir(parents=True)
        for name in VIEWS:
            (views / name).write_bytes(name.encode())
    (tmp_path / "single_turn_track.txt").write_text(track)
    (tmp_path / "system_prompt.txt").write_text("Return a Blender script.")
    (step / "instruction.md").write_text("Model a wooden chair.")
    params = {"input": "Original Harbor instruction", "instructions": "Original system prompt"}
    task_input = HarborTaskInput.model_validate({"turns": [{"name": "model", "responses_create_params": params}]})
    request = SimpleNamespace(task=SimpleNamespace(task_input=task_input))
    task = SimpleNamespace(path=tmp_path)
    send = AsyncMock()
    monkeypatch.setattr(HarborEnvironmentServer, "_agent_turn", send)

    await single_turn_server._agent_turn(
        request, object(), task_input.turns[0].responses_create_params, None, task, None, agent_timeout_sec=900
    )

    sent = send.await_args.args[2]
    assert send.await_args.args[1] is None
    assert task_input.turns[0].responses_create_params.input == "Original Harbor instruction"
    assert sent.tools == []
    assert sent.instructions is None
    system, user = sent.model_dump(mode="json", exclude_none=True)["input"]
    assert system == {"type": "message", "role": "system", "content": "Return a Blender script."}
    assert user["role"] == "user"
    text, *images = user["content"]
    assert text == {"type": "input_text", "text": "Model a wooden chair."}
    assert [part["type"] for part in images] == (["input_image"] * 4 if track == "image_to_3d" else [])
    if track == "image_to_3d":
        assert [base64.b64decode(part["image_url"].split(",")[1]) for part in images] == [
            name.encode() for name in VIEWS
        ]


def test_single_turn_rejects_an_unknown_track(tmp_path):
    step = tmp_path / "steps/model"
    step.mkdir(parents=True)
    (step / "instruction.md").write_text("Model a chair.")
    (tmp_path / "single_turn_track.txt").write_text("unknown")
    with pytest.raises(ValueError, match="Unknown 3DCodeBench track"):
        single_request(tmp_path, {"input": []})


def _response(*parts: str) -> NeMoGymResponse:
    output = [{"type": "reasoning", "id": "plan", "summary": [{"type": "summary_text", "text": "Use a cube."}]}]
    if parts:
        output.append(
            {
                "type": "message",
                "id": "answer",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": part, "annotations": []} for part in parts],
            }
        )
    return NeMoGymResponse(
        id="response",
        object="response",
        created_at=0,
        model="model",
        output=output,
        tool_choice="none",
        parallel_tool_calls=False,
        tools=[],
    )


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (
            ("```python\nimport bpy\n", "bpy.ops.mesh.primitive_cube_add()\n```"),
            "import bpy\nbpy.ops.mesh.primitive_cube_add()",
        ),
        (("import bpy",), "import bpy"),
        (("```python\n\n```",), None),
        ((), None),
    ],
    ids=["fenced-script", "plain-script", "empty-fence", "reasoning-only"],
)
async def test_single_turn_submission_preserves_the_transcript(single_turn_server, monkeypatch, parts, expected):
    destination = "/workspace/Chair_seed0.py"
    task = SimpleNamespace(
        path=Path("Chair_seed0"), config=SimpleNamespace(artifacts=[SimpleNamespace(source=destination)])
    )
    uploaded = {}

    async def upload(local: Path, remote: str) -> None:
        uploaded[remote] = local.read_text()

    session = SimpleNamespace(task=task, sandbox=SimpleNamespace(upload=upload))
    task_input = SimpleNamespace(responses_create_params={"input": "Model a chair."})
    request = SimpleNamespace(
        task=SimpleNamespace(task_input=task_input), episode_id=SimpleNamespace(capture_key="0-0")
    )
    response = _response(*parts)
    original = response.model_dump()
    verify = AsyncMock()
    monkeypatch.setattr(HarborEnvironmentServer, "_run_verifier", verify)

    await single_turn_server._verified_outcome(session, request, response)

    assert uploaded == ({destination: expected} if expected else {})
    verify.assert_awaited_once()
    assert verify.await_args.kwargs["response"].model_dump() == original
    user, agent = json.loads(verify.await_args.args[1])["steps"]
    assert user["message"] == "Model a chair."
    assert agent["reasoning_content"] == "Use a cube."
    if len(parts) == 1:
        assert agent["message"] == parts[0]
    elif parts:
        assert agent["message"] == [{"type": "text", "text": part} for part in parts]


@pytest.mark.parametrize(
    ("case", "destination"),
    [("Other_seed0", "/workspace/Chair_seed0.py"), ("Chair_seed1", "/workspace/Chair_seed1.py")],
)
async def test_single_turn_rejects_an_unexpected_submission_path(single_turn_server, case, destination):
    task = SimpleNamespace(path=Path(case), config=SimpleNamespace(artifacts=[SimpleNamespace(source=destination)]))
    session = SimpleNamespace(task=task, sandbox=SimpleNamespace(upload=AsyncMock()))
    with pytest.raises(ValueError, match="prepared task artifact"):
        await single_turn_server._verified_outcome(session, None, _response("import bpy"))
    session.sandbox.upload.assert_not_awaited()
