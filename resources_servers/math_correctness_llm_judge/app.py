# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

from pydantic import ConfigDict

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.data import fill_prompt, load_prompt_config
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_llm_judge_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture, call_judge
from resources_servers.math_correctness_llm_judge.points_judge import call_points_judge, final_assistant_text
from resources_servers.math_correctness_llm_judge.task_data import TaskData


class MathCorrectnessLLMJudgeConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    judge_prompt_path: str


class MathCorrectnessLLMJudgeVerifyRequest(TaskData, BaseVerifyRequest):
    model_config = ConfigDict(extra="ignore")


class MathCorrectnessLLMJudgeVerifyResponse(MathCorrectnessLLMJudgeVerifyRequest, BaseVerifyResponse):
    judge_response: NeMoGymResponse


class MathCorrectnessLLMJudgeServer(SimpleResourcesServer):
    config: MathCorrectnessLLMJudgeConfig

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._judge_prompt = load_prompt_config(self.config.judge_prompt_path)

    async def verify(self, body: MathCorrectnessLLMJudgeVerifyRequest) -> MathCorrectnessLLMJudgeVerifyResponse:
        messages = fill_prompt(
            self._judge_prompt,
            {
                "problem_statement": body.question,
                "ground_truth_solutions": body.expected_answer,
                "student_answer": final_assistant_text(body.response),
            },
        )
        params = self.config.judge_responses_create_params.model_copy(deep=True)
        params.input = [NeMoGymEasyInputMessage(**message) for message in messages]

        async def grade() -> MathCorrectnessLLMJudgeVerifyResponse:
            points, reply = await call_points_judge(
                partial(
                    call_judge,
                    self.server_client,
                    server_name=self.config.judge_model_server.name,
                    url_path="/v1/responses",
                    json=params,
                    response_model=NeMoGymResponse,
                ),
                max_points=1,
            )
            return MathCorrectnessLLMJudgeVerifyResponse(
                **body.model_dump(), reward=float(points), judge_response=reply
            )

        return await observe_llm_judge_grading(grade)


def _create_fixture_server() -> MathCorrectnessLLMJudgeServer:
    config = MathCorrectnessLLMJudgeConfig(
        name="math_correctness_llm_judge",
        host="localhost",
        port=8000,
        entrypoint="app.py",
        judge_model_server=ModelServerRef(type="responses_api_models", name="judge_model"),
        judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        judge_prompt_path=str(Path(__file__).parent / "prompts" / "matharena.yaml"),
    )
    return MathCorrectnessLLMJudgeServer(config=config, server_client=MagicMock(spec=ServerClient))


async def _invoke_fixture(
    server: MathCorrectnessLLMJudgeServer, request: MathCorrectnessLLMJudgeVerifyRequest
) -> MathCorrectnessLLMJudgeVerifyResponse:
    points = int(final_assistant_text(request.response) == request.expected_answer)
    output = NeMoGymResponseOutputMessage(
        id="judge-fixture-message", content=[NeMoGymResponseOutputText(text=f"<points>{points}</points>")]
    )
    reply = request.response.model_copy(update={"id": "judge-fixture", "output": [output]})
    server.server_client.post = AsyncMock(
        return_value=MagicMock(read=AsyncMock(return_value=reply.model_dump_json().encode()))
    )
    return await server.verify(request)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_create_fixture_server,
    request_model=MathCorrectnessLLMJudgeVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    invoke=_invoke_fixture,
)


if __name__ == "__main__":
    MathCorrectnessLLMJudgeServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = MathCorrectnessLLMJudgeServer.run_webserver()  # noqa: F401
