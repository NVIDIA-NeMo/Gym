# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resources server that scores answers to financial-regulation questions with regllm's grader.

Each row is a question built by regllm from one or two provisions of a regulation, with the reference
answer and the citations it must name. ``verify()`` scores the reply with ``scoring_core.score``, a
copy of ``regllm.graders.grade``: the reward is the total score in [0, 1], and the citation,
grounding and verdict components are returned next to it. No judge model or network access is used,
so the same reply to the same row always gets the same reward.
"""

from pathlib import Path
from typing import ClassVar, Optional

from pydantic import ConfigDict

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.regllm.scoring_core import score


class RegllmResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class RegllmRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    task_type: str
    reference: str
    citations: list[str]


class RegllmVerifyRequest(RegllmRunRequest, BaseVerifyRequest):
    pass


class RegllmVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    # Fraction of the row's citations the reply names.
    citation: float
    # Recall of the reference answer's content words in the reply.
    grounding: float
    # 1.0 or 0.0 for Yes/No compliance checks; None for other task types.
    verdict: Optional[float] = None


class RegllmVerifier:
    async def verify(self, body: RegllmVerifyRequest) -> RegllmVerifyResponse:
        return observe_programmatic_grading(lambda: self._programmatic_score(body))

    def _programmatic_score(self, body: RegllmVerifyRequest) -> RegllmVerifyResponse:
        result = score(body.task_type, body.reference, body.citations, body.response.output_text)
        return RegllmVerifyResponse(
            **body.model_dump(),
            reward=result["score"],
            citation=result["citation"],
            grounding=result["grounding"],
            verdict=result["verdict"],
        )


class RegllmResourcesServer(RegllmVerifier, SimpleResourcesServer):
    # Scoring is a pure function of the row and the reply: there is no session state to export, and a
    # checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: RegllmResourcesServerConfig


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=RegllmVerifier,
    request_model=RegllmVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    RegllmResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = RegllmResourcesServer.run_webserver()  # noqa: F401
