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
import re
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ConfigDict

from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymEasyInputMessage, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import call_judge


class DeepSearchQAConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming


class DeepSearchQARunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    example_id: str
    problem: str
    answer: str
    answer_type: str
    problem_category: str


class DeepSearchQAVerifyRequest(DeepSearchQARunRequest, BaseVerifyRequest):
    pass


class DeepSearchQAVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    precision: float
    recall: float
    f1: float
    fully_correct: float
    fully_incorrect: float
    correct_with_extraneous: float
    judge_output: dict[str, Any]


def response_text(response: NeMoGymResponse) -> str:
    texts = []
    for output in response.output:
        if output.type == "message" and output.role == "assistant":
            texts.extend(part.text for part in output.content if getattr(part, "text", None))
    return "\n".join(texts).strip()


def parse_judge(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced[-1]
    result = json.loads(text)["Answer Correctness"]
    details = result["Correctness Details"]
    excessive = result.get("Excessive Answers", [])
    if (
        not isinstance(details, dict)
        or not details
        or not all(isinstance(key, str) and isinstance(value, bool) for key, value in details.items())
    ):
        raise ValueError("judge Correctness Details must be a non-empty string-to-boolean object")
    if not isinstance(excessive, list) or not all(isinstance(item, str) for item in excessive):
        raise ValueError("judge Excessive Answers must be a list of strings")
    return result


class DeepSearchQAServer(SimpleResourcesServer):
    config: DeepSearchQAConfig

    def model_post_init(self, context: Any) -> None:
        self._judge_prompt = Path(__file__).with_name("judge_prompt.txt").read_text()
        super().model_post_init(context)

    async def verify(self, body: DeepSearchQAVerifyRequest) -> DeepSearchQAVerifyResponse:
        prompt = self._judge_prompt.format(
            problem=body.problem,
            answer_type=body.answer_type,
            answer=body.answer,
            response=response_text(body.response),
        )
        params = self.config.judge_responses_create_params.model_copy(
            update={"input": [NeMoGymEasyInputMessage(role="user", content=prompt)]},
            deep=True,
        )
        judged = await call_judge(
            self.server_client,
            server_name=self.config.judge_model_server.name,
            url_path="/v1/responses",
            json=params,
            response_model=NeMoGymResponse,
        )
        judge_text = response_text(judged)
        try:
            judge_output = parse_judge(judge_text)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return DeepSearchQAVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                fully_correct=0.0,
                fully_incorrect=1.0,
                correct_with_extraneous=0.0,
                judge_output={"error": "invalid judge output"},
            )
        matched = sum(judge_output["Correctness Details"].values())
        expected = len(judge_output["Correctness Details"])
        excessive = len(judge_output.get("Excessive Answers", []))
        precision = matched / (matched + excessive) if matched + excessive else 0.0
        recall = matched / expected
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return DeepSearchQAVerifyResponse(
            **body.model_dump(),
            reward=f1,
            precision=precision,
            recall=recall,
            f1=f1,
            fully_correct=float(matched == expected and excessive == 0),
            fully_incorrect=float(matched == 0),
            correct_with_extraneous=float(matched == expected and excessive > 0),
            judge_output=judge_output,
        )


if __name__ == "__main__":
    DeepSearchQAServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = DeepSearchQAServer.run_webserver()  # noqa: F401
