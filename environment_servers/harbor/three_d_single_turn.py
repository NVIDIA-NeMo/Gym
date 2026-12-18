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
"""Run a 3DCodeBench single-turn task and pass its final Python submission to Harbor verification."""

import asyncio
import base64
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.three_d_codebench.prepare import VIEWS
from benchmarks.three_d_codebench.publisher_inputs import strip_code_fence
from environment_servers.harbor.app import HarborEnvironmentServer
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


def single_request(
    folder: Path, params: dict[str, object] | NeMoGymResponseCreateParamsNonStreaming
) -> NeMoGymResponseCreateParamsNonStreaming:
    """Build one request from the publisher's system instructions, description or four original views."""
    step = folder / "steps/model"
    track = (folder / "single_turn_track.txt").read_text().strip()
    content = [{"type": "input_text", "text": (step / "instruction.md").read_text().strip()}]
    if track == "image_to_3d":
        for name in VIEWS:
            data = base64.b64encode((step / "workdir/views" / name).read_bytes()).decode("ascii")
            content.append({"type": "input_image", "image_url": "data:image/png;base64," + data, "detail": "auto"})
    elif track != "text_to_3d":
        raise ValueError(f"Unknown 3DCodeBench track {track!r}")
    payload = dict(params) if isinstance(params, dict) else params.model_dump(mode="json", exclude_unset=True)
    payload.pop("instructions", None)
    payload.update(
        input=[
            {"role": "system", "content": (folder / "system_prompt.txt").read_text()},
            {"role": "user", "content": content},
        ],
        tools=[],
    )
    return NeMoGymResponseCreateParamsNonStreaming.model_validate(payload)


class SingleTurnBlender(HarborEnvironmentServer):
    """Request a single model response, then grade its submitted Blender script in the task's verifier."""

    async def _agent_turn(
        self, request, access, responses_create_params, cleanup, task, progress, *, agent_timeout_sec
    ):
        params = await asyncio.to_thread(single_request, task.path, responses_create_params)
        # The model gets the published multimodal request. Harbor keeps the materialized task
        # instruction for its text-only ATIF export; the Blender verifier grades the submitted file.
        return await super()._agent_turn(
            request, None, params, cleanup, task, progress, agent_timeout_sec=agent_timeout_sec
        )

    async def _verified_outcome(self, session, request, agent_response, turn=None):
        answers = [
            part.text
            for item in agent_response.output
            if item.type == "message" and item.role == "assistant"
            for part in item.content
            if part.type == "output_text"
        ]
        if answers:
            code = await asyncio.to_thread(strip_code_fence, "".join(answers))
            if code.strip():
                case = session.task.path.name
                destination = f"/workspace/{case}.py"
                if not re.fullmatch(r"[A-Za-z0-9_]+_seed0", case) or [
                    a.source for a in session.task.config.artifacts
                ] != [destination]:
                    raise ValueError("The expected submission must match the prepared task artifact")
                with TemporaryDirectory() as tmp:
                    local = Path(tmp) / "candidate.py"
                    local.write_text(code)
                    await session.sandbox.upload(local, destination)
        return await super()._verified_outcome(session, request, agent_response, turn)


if __name__ == "__main__":
    SingleTurnBlender.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SingleTurnBlender.run_webserver()
