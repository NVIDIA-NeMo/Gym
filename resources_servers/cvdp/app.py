# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""CVDP resources server.

This module owns the *policy* side of CVDP verification: the HTTP ``verify``
contract, the request/response schemas, and how a model/agent answer is turned
into a reward. ``verify`` routes by category — code-comprehension tasks are
scored with BLEU/ROUGE against a reference answer (``_verify_subjective``),
while code-generation tasks are graded by actually running the task's test
harness (``_verify_objective``). The objective path either grades the files an
agent already wrote (``rtl_files``) or parses RTL out of the model's text, then
delegates execution to :class:`resources_servers.cvdp.testbench_runner.TestbenchRunner`,
which owns the *mechanism* (Compose-manifest translation and the sandbox
provider). Keeping execution in ``testbench_runner.py``
lets this file stay focused on the contract and scoring.
"""

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional

from cvdp_lib.cvdp_constants import (
    BLEU_THRESHOLD,
    CODE_COMPREHENSION_CATEGORIES,
    N_GRAM_DEFAULT,
    ROUGE_THRESHOLD,
    VERIF_EDA_CATEGORIES,
    is_score_based_category,
)
from cvdp_lib.model_helpers import ModelHelpers
from cvdp_lib.subjective import calculate_BLEU, calculate_ROUGE
from pydantic import BaseModel, Field

from nemo_gym.config import TASK_INDEX_KEY_NAME, AggregateMetrics, AggregateMetricsRequest
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
    observe_programmatic_grading,
    observe_verifier_sandbox,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import SandboxVerificationError
from resources_servers.cvdp.repository_workspace import RepositoryChanges
from resources_servers.cvdp.testbench_runner import TestbenchRunner


_helpers = ModelHelpers()
logger = logging.getLogger(__name__)


# ----------------------------
# Config
# ----------------------------


class CVDPResourcesServerConfig(BaseResourcesServerConfig):
    oss_sim_image: str = "ghcr.io/hdl/sim/osvb"
    oss_pnr_image: str = Field(default_factory=lambda data: data["oss_sim_image"])
    eda_sim_image: str = ""  # Set to a commercial EDA image (e.g. Cadence Xcelium)
    cocotb_bus_version: str | None = None  # Pin legacy cocotb.runner users in prepared task images.
    container_timeout: int = 600
    num_processes: int = 4  # Max concurrent verifier sandboxes
    inconclusive_verification_retries: int = Field(default=1, ge=0)
    harness_workspace_dir: str = ""  # Optional host directory for per-rollout temp workspaces
    container_workspace: str = "/code"
    container_transfer_dir: str = "/sandbox"
    container_tmp_bind_path: str = ""  # If set, redirect temp into the uploaded per-rollout workspace
    sandbox_provider: str | Dict[str, Any] = Field(default_factory=lambda: {"apptainer": {}})
    sandbox_spec: Dict[str, Any] = Field(default_factory=dict)
    prepared_images: Dict[str, str] = Field(default_factory=dict)
    prepared_image_manifest: str = ""
    prepared_repository_dir: str = ""
    image_overrides: Dict[str, str] = Field(default_factory=dict)


# ----------------------------
# Schemas
# ----------------------------


class CVDPVerifierMetadata(BaseModel):
    task_id: str
    categories: List[str] = []
    difficulty: str = ""
    target_files: List[str] = []  # Empty for code-comprehension categories
    harness_files: Dict[str, Optional[str]] = {}  # Empty for code-comprehension categories
    context_files: Dict[str, str] = {}  # Starting files, including target RTL that the agent must repair
    repository_workspace_sha256: str = ""
    subjective_reference: Optional[str] = None  # Reference answer for code-comprehension categories (6,8,9,10)


class CVDPRunRequest(BaseRunRequest):
    pass


class CVDPVerifyRequest(CVDPRunRequest, BaseVerifyRequest):
    verifier_metadata: Dict[str, Any]
    repository_changes: Optional[RepositoryChanges] = None
    rtl_files: Optional[Dict[str, str]] = (
        None  # files the agent already wrote to disk in the sandbox (agentic flow). When present, these are graded directly instead of re-parsing RTL out of the model's chat text.
    )


class CVDPVerifyResponse(BaseVerifyResponse):
    evaluation_completed: bool = True
    repository_changes: Optional[RepositoryChanges] = Field(default=None, exclude_if=lambda value: value is None)
    task_id: Optional[str] = None
    category: Optional[str] = None  # e.g. "cid003" — for CVDP report
    difficulty: Optional[str] = None  # e.g. "easy" — for CVDP report
    extracted_rtl: Optional[Dict[str, str]] = None
    container_exit_code: Optional[int] = None
    container_stderr: Optional[str] = None
    container_services: Optional[List[Dict]] = None  # per-service results: [{"service", "exit_code", "stderr"}]
    execution_time: Optional[float] = None  # total harness wall time in seconds
    parse_failed: bool = False  # True when model produced output but RTL extraction failed
    bleu_score: Optional[float] = None  # BLEU score for code-comprehension categories
    rouge_score: Optional[float] = None  # ROUGE score for code-comprehension categories


# ----------------------------
# Code extraction helpers
# ----------------------------


def _parse_model_response(res: str, target_files: List[str]) -> Optional[Dict[str, str]]:
    """
    Parse model output using ModelHelpers.parse_model_response().
    Returns {filename: code} or None on failure.
    """
    if not target_files:
        return None

    no_schema = len(target_files) == 1

    # Match CVDP's openai_llm.py: strip response before parsing
    res = res.strip()

    # Repair malformed multi-file JSON only; regex repair can alter valid RTL string contents.
    if not no_schema and res.startswith("{") and res.endswith("}"):
        try:
            json.loads(res)
        except json.JSONDecodeError:
            res = _helpers.fix_json_formatting(res)
        except (ValueError, RecursionError):
            # Decoder limits are parse failures, not verifier infrastructure failures.
            return None

    output, success = _helpers.parse_model_response(res, files=target_files, no_schema=no_schema)

    if not success:
        return None

    if no_schema:  # schema is one first or multiple
        code = output.get("direct_text") or output.get("response")
        return {target_files[0]: code} if code else None

    result: Dict[str, str] = {}
    if "code" in output and isinstance(output["code"], list):
        for item in output["code"]:
            if isinstance(item, dict):
                result.update(item)

    return result if result else None


# ----------------------------
# Metrics
# ----------------------------


def _rollout_category(rollout: Mapping[str, Any]) -> str | None:
    """The category a rollout names: its verify response's, else its task's ``verifier_metadata``."""
    if rollout.get("category"):
        return rollout["category"]
    metadata = rollout.get("verifier_metadata")
    categories = metadata.get("categories") if isinstance(metadata, Mapping) else None
    return categories[0] if categories else None


def _label_task_categories(rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every rollout its task's category, taken from any rollout of the task in this request.

    A rollout scored zero before it reached ``verify`` may name no category. Labelling the whole request before
    aggregation keeps it in its category both for the full run and for its repeat, which is aggregated alone.
    """
    categories: dict[Any, str] = {}
    for rollout in rollouts:
        category = _rollout_category(rollout)
        if category:
            categories.setdefault(rollout.get(TASK_INDEX_KEY_NAME, 0), category)
    labelled = []
    for rollout in rollouts:
        category = categories.get(rollout.get(TASK_INDEX_KEY_NAME, 0))
        labelled.append({**rollout, "category": category} if category and not rollout.get("category") else rollout)
    return labelled


def _category_reward_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, float]:
    """Mean reward of each CVDP category, as ``mean/<category>/reward`` (for example ``mean/cid003/reward``).

    The categories are the ones the rollouts carry, so each dataset reports its own.
    """
    rewards: dict[str, list[float]] = {}
    for task_rollouts in tasks:
        for rollout in task_rollouts:
            if rollout.get("category"):
                rewards.setdefault(rollout["category"], []).append(float(rollout.get("reward", 0.0)))
    return {f"mean/{category}/reward": sum(values) / len(values) for category, values in sorted(rewards.items())}


# ----------------------------
# Server
# ----------------------------


class CVDPResourcesServer(SimpleResourcesServer):
    config: CVDPResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._semaphore = asyncio.Semaphore(value=self.config.num_processes)
        self._harness = TestbenchRunner(
            self.config,
            named_sandbox_configs=getattr(self.server_client, "global_config_dict", None),
        )
        global_config = getattr(self.server_client, "global_config_dict", None)
        if isinstance(global_config, Mapping) and isinstance(global_config.get("split"), str):
            inputs: set[Path] = set()
            for instance in global_config.values():
                if not isinstance(instance, Mapping):
                    continue
                for agent in (instance.get("responses_api_agents") or {}).values():
                    if (agent.get("resources_server") or {}).get("name") != self.config.name:
                        continue
                    for dataset in agent.get("datasets") or []:
                        if dataset.get("type") == global_config["split"]:
                            path = Path(dataset["jsonl_fpath"])
                            inputs.add(path if path.is_absolute() else Path(__file__).resolve().parents[2] / path)
            self._harness.check_prepared_images(sorted(inputs))

        # Warn if commercial EDA image is not configured.
        # Categories 12, 13, 14 require a commercial EDA image (e.g. Cadence Xcelium).
        # Apptainer uses host networking so no license network setup is needed
        # (unlike Docker which requires a dedicated license network).
        # This mirrors CVDP's validate_commercial_eda_setup() — warn but don't block.
        if not self.config.eda_sim_image:
            logging.warning(
                "eda_sim_image is not configured. "
                "Categories %s (commercial EDA) will fail if __VERIF_EDA_IMAGE__ "
                "is referenced in harness files.",
                VERIF_EDA_CATEGORIES,
            )

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        return await super().aggregate_metrics(
            AggregateMetricsRequest(verify_responses=_label_task_categories(body.verify_responses))
        )

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return _category_reward_metrics(tasks)

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return _category_reward_metrics(tasks)

    async def verify(self, body: CVDPVerifyRequest) -> CVDPVerifyResponse:
        meta = CVDPVerifierMetadata.model_validate(body.verifier_metadata)

        category, difficulty = (
            meta.categories[0],
            meta.categories[1],
        )  # categories is [category_id, difficulty], e.g. ["cid003", "medium"]
        category_num = int(category[3:])  # "cid003" -> 3

        model_out = body.response.output_text

        # Fallback: if output_text is empty, try extracting RTL from reasoning content.
        # Mirrors cvdp's logic: if message.content is None, fall back to message.reasoning_content.
        if not model_out or not model_out.strip():
            for item in body.response.output:
                if getattr(item, "type", None) == "reasoning":
                    reasoning_texts = [s.text for s in (item.summary or []) if s.text]
                    if reasoning_texts:
                        model_out = "\n".join(reasoning_texts)
                        break

        has_model_output = bool(model_out and model_out.strip())
        gradeable_files = (
            bool(body.rtl_files) or bool(meta.repository_workspace_sha256 and body.repository_changes is not None)
        ) and category_num not in CODE_COMPREHENSION_CATEGORIES
        if not has_model_output and not gradeable_files:
            return observe_programmatic_grading(
                lambda: CVDPVerifyResponse(
                    **body.model_dump(),
                    reward=0.0,
                    task_id=meta.task_id,
                    category=category,
                    difficulty=difficulty,
                    extracted_rtl=None,
                    container_exit_code=None,
                    container_stderr=None,
                    container_services=None,
                    execution_time=0.0,
                    parse_failed=False,
                )
            )

        # Route: code-comprehension categories use subjective scoring,
        # code-generation categories use the docker-compose harness.
        if category_num in CODE_COMPREHENSION_CATEGORIES:
            # BLEU/ROUGE against the reference is a reviewed synchronous calculation bound to the graded response.
            return observe_programmatic_grading(
                lambda: self._verify_subjective(body, meta, category, difficulty, category_num, model_out)
            )

        return await self._verify_objective(body, meta, category, difficulty, model_out)

    def _verify_subjective(
        self,
        body: CVDPVerifyRequest,
        meta: CVDPVerifierMetadata,
        category: str,
        difficulty: str,
        category_num: int,
        model_out: str,
    ) -> CVDPVerifyResponse:
        """
        Subjective scoring for code-comprehension categories (6, 8, 9, 10).

        Mirrors repository.sbj() + dataset_processor.run_subjective_scoring():
        - Categories 6, 8: BLEU/ROUGE n-gram scoring
        - Categories 9, 10: Also BLEU/ROUGE (LLM subjective scoring requires a
          separate judge model endpoint which is not wired up here; BLEU/ROUGE
          serves as the default fallback, matching CVDP's behavior when no
          sbj_llm_model is configured)
        """
        reference = meta.subjective_reference or ""
        if not reference:
            return CVDPVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                task_id=meta.task_id,
                category=category,
                difficulty=difficulty,
                container_stderr="No subjective_reference provided for code-comprehension category",
            )

        n_gram = N_GRAM_DEFAULT
        bleu_val = calculate_BLEU(model_out.strip(), reference, n_gram)
        rouge_val = calculate_ROUGE(model_out.strip(), reference, n_gram)

        # Score-based categories (6, 8, 9, 10) return the BLEU score directly
        # as a fractional reward, matching CVDP's SCORING_MODE_SCORE behavior.
        if is_score_based_category(category_num):
            reward = bleu_val
        else:
            # Threshold-based: both ROUGE and BLEU must pass
            rouge_pass = rouge_val > ROUGE_THRESHOLD
            bleu_pass = bleu_val > BLEU_THRESHOLD
            reward = 1.0 if (rouge_pass and bleu_pass) else 0.0

        return CVDPVerifyResponse(
            **body.model_dump(),
            reward=reward,
            task_id=meta.task_id,
            category=category,
            difficulty=difficulty,
            bleu_score=bleu_val,
            rouge_score=rouge_val,
        )

    async def _verify_objective(
        self,
        body: CVDPVerifyRequest,
        meta: CVDPVerifierMetadata,
        category: str,
        difficulty: str,
        model_out: str,
    ) -> CVDPVerifyResponse:
        """
        Objective scoring for code-generation categories via docker-compose harness.
        """
        # Agentic flow: the agent ran in its own sandbox and reports the files it
        # wrote on disk. Grade those directly. Model-only flow: fall back to
        # parsing RTL out of the model's text response.
        if meta.repository_workspace_sha256 and body.repository_changes is not None:
            # Successful collection is authoritative, including an empty delta:
            # verify the unchanged baseline rather than interpreting the final summary as source.
            rtl_files = dict(body.rtl_files or {})
        elif body.rtl_files:
            rtl_files = dict(body.rtl_files)
        else:
            rtl_files = _parse_model_response(model_out, meta.target_files)

        # If model produced output but parsing failed, signal parse_failed so the
        # agent can retry with a fresh model completion — mirrors CVDP's
        # LLM_RETRY_COUNT loop in dataset_processor.py.
        if rtl_files is None:
            return observe_programmatic_grading(
                lambda: CVDPVerifyResponse(
                    **body.model_dump(),
                    reward=0.0,
                    task_id=meta.task_id,
                    category=category,
                    difficulty=difficulty,
                    extracted_rtl=None,
                    container_exit_code=None,
                    container_stderr="parse_failed: could not extract RTL from model output",
                    container_services=[],
                    execution_time=0.0,
                    parse_failed=True,
                )
            )

        async with self._semaphore:
            t0 = time.time()
            repository_kwargs = {}
            if meta.repository_workspace_sha256:
                repository_kwargs = {
                    "repository_workspace_sha256": meta.repository_workspace_sha256,
                    "repository_changes": body.repository_changes,
                }
            for attempt in range(self.config.inconclusive_verification_retries + 1):
                try:
                    exit_code, stderr, service_results = await self._harness.run(
                        rtl_files=rtl_files or {},
                        harness_files=meta.harness_files,
                        task_id=meta.task_id,
                        context_files=meta.context_files,
                        **repository_kwargs,
                    )
                    break
                except SandboxVerificationError as exc:
                    observe_verifier_sandbox(
                        {
                            "role": "verifier",
                            "provider": "docker-compose",
                            "outcome": "sandbox_error",
                            "error_type": exc.failure_kind,
                            "wall_time_s": time.time() - t0,
                        }
                    )
                    if attempt == self.config.inconclusive_verification_retries:
                        return CVDPVerifyResponse(
                            **body.model_dump(),
                            reward=0.0,
                            mask_sample=True,
                            failure_kind=exc.failure_kind,
                            failure_reason=str(exc),
                            evaluation_completed=False,
                            task_id=meta.task_id,
                            category=category,
                            difficulty=difficulty,
                            extracted_rtl=rtl_files,
                            container_stderr=str(exc),
                            container_services=[],
                            execution_time=time.time() - t0,
                        )
                    logger.warning("Retrying inconclusive CVDP verification for %s: %s", meta.task_id, exc)
            execution_time = time.time() - t0

        # The docker-compose harness is this verifier's sandbox: its lifecycle facts are observed as such, and the
        # pass/fail decision on its exit code is the reviewed calculation that binds the graded response.
        observe_verifier_sandbox(
            {
                "role": "verifier",
                "provider": "docker-compose",
                "outcome": "completed",
                "exit_code": exit_code,
                "wall_time_s": execution_time,
            }
        )
        return observe_programmatic_grading(
            lambda: CVDPVerifyResponse(
                **body.model_dump(),
                reward=1.0 if exit_code == 0 else 0.0,
                task_id=meta.task_id,
                category=category,
                difficulty=difficulty,
                extracted_rtl=rtl_files,
                container_exit_code=exit_code,
                container_stderr=stderr,
                container_services=service_results,
                execution_time=execution_time,
            )
        )


if __name__ == "__main__":
    CVDPResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = CVDPResourcesServer.run_webserver()  # noqa: F401
