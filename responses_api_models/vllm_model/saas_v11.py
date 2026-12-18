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
"""Role-aware model gateway for the OpenCode + browser-use MCP agent.

NVIDIA first-party role/sampling adapter first committed with this integration.
It extends Gym's VLLMModel at https://github.com/NVIDIA-NeMo/Gym/blob/
d35258613354b88333a5bbd9894b49aa20345c50/responses_api_models/vllm_model/app.py
(Apache-2.0). The qualified adapter keeps framework sampling and serving IDs.
"""

import asyncio
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

from fastapi import Body, Request
from pydantic import PrivateAttr

from nemo_gym.config import get_global_config_dict
from nemo_gym.core import NeMoGymChatCompletionCreateParamsNonStreaming, current_rollout_id
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.saas_bench_agent.v11_runtime import DEFAULT_RUNTIME, check_bundle
from responses_api_models.vllm_model.app import VLLMModel


class SaasV11Model(VLLMModel):
    """Keep Gym's serving/capture path and bind GRPO calls to framework sampling."""

    _v11_prepared: bool = PrivateAttr(default=False)

    async def chat_completions(self, request: Request, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()):
        configuration = get_global_config_dict()
        root = Path(configuration.get("saas_v11_bundle_root", DEFAULT_RUNTIME)).resolve(strict=True)
        # Code and dataset admission is shared with the agent. No private source
        # checkout is needed by a separately started model-server process.
        if not self._v11_prepared:
            check_bundle(root)
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            self._v11_prepared = True
        from saas_bench.opencode.protocol import native_message
        from saas_bench.wrapper.training_capture import role_reasoning_metadata

        purpose = configuration.get("saas_v11_purpose", "evaluation")
        role = request.headers.get("x-saas-wrapper-role")
        if purpose == "grpo" and role not in {"actor", "launcher"}:
            raise ValueError("GRPO model call lacks actor/launcher attribution")
        role = role or "actor"
        body = body.model_copy(update={"metadata": role_reasoning_metadata(body.metadata, role)})
        rollout_id = current_rollout_id()
        capture_root = None
        if purpose == "grpo":
            if not rollout_id:
                raise ValueError("GRPO requires rollout correlation")
            capture_root = Path(configuration["saas_training_capture_root"])
            sampling = json.loads(
                (capture_root / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".request.json")).read_text()
            )
            if sampling["rollout_id"] != rollout_id:
                raise ValueError("Framework sampling belongs to another rollout")
            expected = sampling["sampling"]
            if any(getattr(body, key) != expected[key] for key in ["temperature", "top_p"]):
                raise ValueError("Policy call differs from the framework sampling request")
            output_cap = body.max_completion_tokens or body.max_tokens
            if output_cap is None or not 0 < output_cap <= expected["max_tokens"]:
                raise ValueError("Policy call exceeds the framework output budget")
        captured = await VLLMModel.chat_completions(self, request, body)
        original = captured.model_dump(mode="json", exclude_unset=True)
        payload = captured.model_dump(mode="json", exclude_unset=True)
        for choice in payload["choices"]:
            choice["message"] = native_message(
                choice["message"],
                tools_available=bool(body.tools),
                finish_reason=choice.get("finish_reason"),
                allow_inert_text=True,
            )
        response = type(captured).model_validate(payload)
        if capture_root is not None:

            def append():
                capture_root.mkdir(parents=True, exist_ok=True)
                path = capture_root / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".jsonl")
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a") as stream:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                    stream.write(
                        json.dumps(
                            {
                                "rollout_id": rollout_id,
                                "wrapper_role": role,
                                "request": body.model_dump(mode="json", exclude_unset=True),
                                "response": payload,
                                "capture_response": original,
                            }
                        )
                        + "\n"
                    )

            await asyncio.to_thread(append)
        return response


if __name__ == "__main__":
    SaasV11Model.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SaasV11Model.run_webserver()
