# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Curly-brace exact-match scoring protocol adapted from:
#   Repository: https://github.com/jonathan-roberts1/zerobench
#   Commit: 0debbe43deddfe54f9965a6fdfd4f70a20d8ab62  # pragma: allowlist secret
#   File: README.md (Scoring example)
#   License: MIT (Copyright (c) 2025 Jonathan Roberts)
"""ZeroBench resources server: deterministic curly-brace exact-match visual reasoning verifier.

Reproduces the official ``jonathan-roberts1/zerobench`` evaluation protocol:
- Supports both the main ``zerobench`` split (100 questions, official 5 repeats) and the
  ``zerobench_subquestions`` split (334 subquestions, 1 repeat).
- Extracts the policy's final assistant message (stripping closed ``<think>``/``<thinking>``/Gemma
  thought blocks; returning no answer on empty text, ``[error]`` prefix, or unclosed reasoning blocks).
- Applies the official regex ``r"\\{(.*?)\\}"`` (no ``re.DOTALL``) to the lowercased, stripped reply,
  takes the last match, and compares case-insensitively with exact string equality against
  ``verifier_metadata.answer.strip().lower()``.
- Computes standard ``pass@k``, ``pass@1[avg-of-k]``, ``majority@k``, and ZeroBench's official
  reliability metric ``pass^{k}/accuracy`` (percentage of questions solved in all ``k`` attempts).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.core import MODEL_CONTEXT_LIMIT, NeMoGymResponse
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.zerobench.verifier_fixture import create_fixture_server, reseed_fixture_server


SERVER_DIR = Path(__file__).resolve().parent

_THINK_PAIR_RE = re.compile(
    r"<(think|thinking)\b[^>]*>.*?</\1\s*>|<\|channel>thought\b.*?<channel\|>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_RE = re.compile(r"<(?:think|thinking)\b|<\|channel>thought\b", re.IGNORECASE)
_ORPHAN_CLOSE_THINK_RE = re.compile(r"</(?:think|thinking)\s*>|<channel\|>", re.IGNORECASE)
_CURLY_BRACE_RE = re.compile(r"\{(.*?)\}")


def strip_reasoning_block(text: str) -> str:
    """Strip closed reasoning blocks; return empty string if reasoning was truncated mid-block."""
    cleaned = _THINK_PAIR_RE.sub("", text)
    if _UNCLOSED_THINK_RE.search(cleaned):
        return ""
    if _ORPHAN_CLOSE_THINK_RE.search(cleaned):
        cleaned = _ORPHAN_CLOSE_THINK_RE.split(cleaned)[-1]
    return cleaned.strip()


def extract_candidate_answer(response: NeMoGymResponse) -> str:
    """Extract the policy's final assistant message text, or empty string if missing/failed."""
    raw_text = ""
    for item in reversed(response.output):
        if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant":
            content = getattr(item, "content", None)
            if isinstance(content, list):
                parts = [getattr(part, "text", None) for part in content]
                raw_text = "\n".join(part for part in parts if isinstance(part, str))
            elif isinstance(content, str):
                raw_text = content
            break
    if not raw_text or not raw_text.strip() or raw_text.lstrip().startswith("[error]"):
        return ""
    candidate = strip_reasoning_block(raw_text)
    if not candidate or candidate.startswith("[error]"):
        return ""
    return candidate


def extract_curly_brace_answer(text: str) -> str | None:
    """Extract the last ``{...}`` answer from lowercased, stripped text, matching upstream ZeroBench."""
    formatted = text.strip().lower()
    if not formatted:
        return None
    matches = _CURLY_BRACE_RE.findall(formatted)
    if not matches:
        return None
    last_match = matches[-1]
    if not last_match.strip():
        return None
    return last_match


def score_zerobench_answer(candidate_text: str, ground_truth: str) -> tuple[float, str | None]:
    """Score a candidate response against ``ground_truth`` using official ZeroBench exact match."""
    extracted = extract_curly_brace_answer(candidate_text)
    if extracted is None:
        return 0.0, None
    expected = ground_truth.strip().lower()
    return float(extracted == expected), extracted


class ZerobenchVerifierMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    split: str = Field(default="zerobench", min_length=1)
    parent_question_id: str | None = None
    num_images: int | None = None
    dataset_revision: str | None = None


class ZerobenchVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    task_id: str | None = None
    verifier_metadata: ZerobenchVerifierMetadata


class ZerobenchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    task_id: str | None = None
    verifier_metadata: ZerobenchVerifierMetadata
    extracted_answer: str | None = None
    no_answer: float = 0.0
    evaluation_completed: bool = True


class ZerobenchResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class ZerobenchResourcesServer(SimpleResourcesServer):
    config: ZerobenchResourcesServerConfig

    async def verify(self, body: ZerobenchVerifyRequest) -> ZerobenchVerifyResponse:
        if (body.response.metadata or {}).get("nemo_gym_context_window_exceeded") == "true":
            return ZerobenchVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                extracted_answer=None,
                no_answer=1.0,
                evaluation_completed=True,
                failure_kind=MODEL_CONTEXT_LIMIT,
                failure_reason="the policy model rejected the prompt for its context window",
            )

        def grade() -> ZerobenchVerifyResponse:
            candidate = extract_candidate_answer(body.response)
            reward, extracted = score_zerobench_answer(candidate, body.verifier_metadata.answer)
            return ZerobenchVerifyResponse(
                **body.model_dump(),
                reward=reward,
                extracted_answer=extracted,
                no_answer=1.0 if extracted is None else 0.0,
                evaluation_completed=True,
            )

        return observe_programmatic_grading(grade)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Compute pass@k, pass^k reliability, pass@1[avg-of-k], and majority@k accuracy (0-100)."""
        if not tasks:
            return {}
        metrics, _, _, max_k = compute_pass_majority_metrics(
            tasks,
            score_fn=lambda row: {"accuracy": float(row.get("reward", 0.0))},
            answer_key="extracted_answer",
        )
        # Official ZeroBench reliability metric: pass^k = mean(C(c, k) / C(n, k)) * 100.
        # At k == num_repeats == 5, this equals exact 5/5 reliability (all 5 samples correct).
        for k in range(1, max_k + 1):
            reliability_values: list[float] = []
            for rollouts in tasks:
                n_total = len(rollouts)
                if n_total < k:
                    continue
                n_correct = sum(1 for row in rollouts if float(row.get("reward", 0.0)) >= 1.0)
                reliability_values.append(math.comb(n_correct, k) / math.comb(n_total, k) * 100.0)
            if reliability_values:
                metrics[f"pass^{k}/accuracy"] = sum(reliability_values) / len(reliability_values)
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key: dict[str, Any] = {}
        for name in (
            "mean/reward",
            "mean/no_answer",
            "mean/input_tokens",
            "mean/output_tokens",
        ):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=["accuracy"]))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", score_names=["accuracy"]))
        key.update(highest_k_metrics(agent_metrics, "pass^{k}", score_names=["accuracy"]))
        key.update(highest_k_metrics(agent_metrics, "majority@{k}", score_names=["accuracy"]))
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=ZerobenchVerifyRequest,
    cases_path=SERVER_DIR / "tests" / "verifier_cases.jsonl",
    reseed=reseed_fixture_server,
)


if __name__ == "__main__":
    ZerobenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = ZerobenchResourcesServer.run_webserver()  # noqa: F401
