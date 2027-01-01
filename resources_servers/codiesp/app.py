# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CodiEsp ICD-10 diagnosis coding resources server: deterministic exact-code and 3-character category scoring.

This module wires the FastAPI routes. Parsing, normalization, scoring, and micro/macro aggregation live in
``verification.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

from pydantic import ConfigDict

from nemo_gym.client import ServerClient
from nemo_gym.core import FailureReportRow
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.codiesp.task_data import TaskData
from resources_servers.codiesp.verification import (
    EMPTY_ANSWER,
    aggregate_metrics,
    answer_text,
    key_metrics,
    parse_codes,
    score_codes,
)


_STALE_FAILURE_FIELDS = {"_ng_failure_class", "_ng_failure_judge_error", *FailureReportRow.KEYS}


class CodiEspResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class CodiEspVerifyRequest(TaskData, BaseVerifyRequest):
    """A policy answer and the same task fields validated during preparation."""


class CodiEspVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    case_id: str
    evaluation_completed: bool = True
    f1: float
    precision: float
    recall: float
    exact_match: bool
    tp: int
    fp: int
    fn: int
    predicted_count: int
    gold_count: int
    category_f1: float
    category_precision: float
    category_recall: float
    category_tp: int
    category_fp: int
    category_fn: int
    invalid_code_count: int
    duplicate_code_count: int
    predicted_codes: list[str]
    invalid_codes: list[str]
    answer_truncated: bool


class CodiEspVerifier:
    async def verify(self, body: CodiEspVerifyRequest) -> CodiEspVerifyResponse:
        """Deterministically score predicted ICD-10 diagnosis codes against the gold CodiEsp-D code set."""
        parsed = parse_codes(answer_text(body.response))
        scores = score_codes(parsed, body.expected_codes)
        incomplete = body.response.incomplete_details
        fields = body.model_dump(exclude=_STALE_FAILURE_FIELDS)
        return CodiEspVerifyResponse(
            **(
                fields
                | scores
                | {
                    "answer_truncated": incomplete is not None and incomplete.reason == "max_output_tokens",
                    "evaluation_completed": True,
                    "mask_sample": False,
                    "failure_kind": EMPTY_ANSWER if parsed.is_empty else None,
                    "failure_reason": "No final assistant answer" if parsed.is_empty else None,
                }
            )
        )


class CodiEspResourcesServer(CodiEspVerifier, SimpleResourcesServer):
    config: CodiEspResourcesServerConfig

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Official CodiEsp micro-P/R/F1, 3-char category micro-P/R/F1, and empty answer rate."""
        return aggregate_metrics(tasks)

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Report the same benchmark metrics independently for each repeat."""
        return aggregate_metrics(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        """Headline CodiEsp metrics: official micro-F1 alongside precision, recall, macro F1, and category F1."""
        return key_metrics(agent_metrics)


def _create_fixture_server() -> CodiEspResourcesServer:
    config = CodiEspResourcesServerConfig(
        host="127.0.0.1",
        port=11000,
        entrypoint="app.py",
        name="codiesp",
    )
    return CodiEspResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _reseed_fixture_server(_server: CodiEspResourcesServer, _request: CodiEspVerifyRequest) -> None:
    """Stateless deterministic verifier requires no RNG state reset between calls."""


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_create_fixture_server,
    request_model=CodiEspVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    reseed=_reseed_fixture_server,
)


if __name__ == "__main__":
    CodiEspResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = CodiEspResourcesServer.run_webserver()  # noqa: F401
