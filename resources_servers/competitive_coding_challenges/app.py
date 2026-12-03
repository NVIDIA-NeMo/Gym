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
import asyncio
import fcntl
import json
import logging
import os
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple
from weakref import WeakValueDictionary

from fastapi import FastAPI
from pydantic import ConfigDict, Field, PrivateAttr, model_validator

from nemo_gym import PARENT_DIR
from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest, get_global_config_dict
from nemo_gym.core import PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
from nemo_gym.sandbox import SandboxAccess, resolve_provider_config, resolve_provider_metadata
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedSessionRequest,
    ReverifyMode,
    SandboxGroupSpec,
    SimpleResourcesServer,
    VerifierMode,
    borrow,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import SandboxVerificationError
from resources_servers.competitive_coding_challenges.ccc_eval import (
    GRADED_ANSWER_KEY,
    SANDBOX_KILLS_KEY,
    CCCEvaluator,
    extract_final_code_block,
)
from resources_servers.competitive_coding_challenges.sandbox_evaluator import (
    CCCSandboxConfig,
    evaluate_in_lent_sandbox,
    evaluate_in_sandbox,
)


LOG = logging.getLogger(__name__)

LOG_JSONL_PATH = os.environ.get("CCC_LOG_JSONL_PATH", None)


class CompetitiveCodingChallengesVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    competition_id: Optional[str] = None
    problem_id: str
    subtask: Optional[str] = None
    name: Optional[str] = None
    subtask_score: Optional[float] = None
    # The verifier group (body key NG_SANDBOX_ACCESS_KEY) the Environment Server starts right before /verify and lends
    # it; the submission compiles and runs in it. Excluded from dumps, so no response or result carries it.
    ng_sandbox_access: SandboxAccess | None = Field(default=None, exclude=True)


class CompetitiveCodingChallengesVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    competition_id: Optional[str] = None
    problem_id: str
    subtask: Optional[str] = None
    name: Optional[str] = None
    subtask_score: Optional[float] = None
    # The answer the evaluator graded: the last ```txt block for SIMULATION problems, else the last ```cpp block,
    # or the whole text when it has none. None when that is empty. When evaluation fails, the last ```cpp block.
    # compute_metrics reads it as the answer, so a row without it counts as no_answer.
    extracted_code: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)
    num_tests_run: int = 0
    total_test_execution_time_s: float = 0.0
    mean_test_execution_time_s: float = 0.0


def _extract_last_assistant_text(body: BaseVerifyRequest) -> str:
    texts: list[str] = []
    for output in body.response.output or []:
        if getattr(output, "type", None) != "message" or getattr(output, "role", None) != "assistant":
            continue
        content = getattr(output, "content", None)
        if isinstance(content, list):
            for item in content:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    texts.append(text)
        elif isinstance(content, str):
            texts.append(content)
    return "\n".join(texts).strip()


def _resolve_test_file(test_file: str) -> str:
    """Find a relative ``test_file`` from the server dir, or else from the Gym root.

    The server runs from its own directory, but benchmark configs such as ``benchmarks/ioi/config.yaml`` give
    paths relative to the Gym root.
    """
    if os.path.isabs(test_file) or os.path.exists(test_file) or not (PARENT_DIR / test_file).exists():
        return test_file
    return str(PARENT_DIR / test_file)


class CompetitiveCodingChallengesResourcesServerConfig(BaseResourcesServerConfig):
    # /verify grades only the request against this config and its problem data, so `gym eval reverify`, which lends no
    # sandbox, grades a kept answer again the same way, in a fresh sandbox of this server's own.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    # These fields are populated from the NeMo-Gym config tree, so they can be
    # overridden from `run_grpo_nemo_gym.py` via Hydra CLI args instead of being
    # hard-coded in the server implementation.
    test_file: str = "data/test_metadata.jsonl"
    test_batch_size: int = 4
    num_parallel_requests: int = 16
    time_scale: float = 2.0
    reward_mode: Literal["binary", "fraction"] = "binary"
    # Grade every subtask of a row's problem, not only its own, as NeMo Skills does. Benchmarks turn it
    # on so their totals cover every subtask; the reward still uses only the row's own subtask.
    grade_all_subtasks: bool = False
    # Score a `min` subtask as its lowest test score times its points, as IOI does, instead of
    # all-or-nothing. Grading of a subtask stops at the first test that settles its score either way.
    partial_credit: bool = False
    # Every submission compiles and runs in a sandbox; nothing runs on the server's host. In the shipped pairing that
    # is the verifier group the Environment Server lends /verify, from sandbox_config's image (see sandbox_group). For
    # a caller that lends none, such as a re-verification, it is a fresh sandbox per grade from this provider: a
    # top-level sandbox block, such as `sandbox` from nemo_gym/sandbox/providers/<provider>/configs/<provider>.yaml,
    # or an inline provider mapping. num_parallel_requests caps concurrent grades on both paths.
    sandbox_provider: str | dict[str, Any]
    sandbox_config: CCCSandboxConfig = Field(default_factory=CCCSandboxConfig)

    @model_validator(mode="after")
    def _check_sandbox_config(self) -> "CompetitiveCodingChallengesResourcesServerConfig":
        if not self.sandbox_config.image:
            raise ValueError("sandbox_config.image is required: build it from sandbox/Dockerfile (see the README)")
        cpu = self.sandbox_config.resources.cpu
        if cpu is None:
            raise ValueError("sandbox_config.resources.cpu is required")
        if self.test_batch_size > cpu:
            # Time limits are wall-clock, so oversubscribed tests turn into spurious time-limit failures.
            raise ValueError(
                f"test_batch_size ({self.test_batch_size}) must not exceed sandbox_config.resources.cpu ({cpu})"
            )
        return self


class CompetitiveCodingChallengesResourcesServer(SimpleResourcesServer):
    # Each submission is evaluated on its own: there is no session state to export,
    # and a checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    # The verifier compiles and runs the model's code, so it always runs in a sandbox: a fresh group with no network
    # that the Environment Server starts right before /verify, from the image sandbox_group() declares, and lends it;
    # or, for a caller that lends none, such as a re-verification, a fresh sandbox of this server's own.
    verifier_mode: ClassVar[VerifierMode] = "separate"
    config: CompetitiveCodingChallengesResourcesServerConfig

    _evaluator: Optional[CCCEvaluator] = PrivateAttr(default=None)
    _log_lock: Optional[Any] = PrivateAttr(default=None)
    _sandbox_target: Optional[Tuple[Dict[str, Any], Dict[str, str], CCCSandboxConfig]] = PrivateAttr(default=None)
    _sandbox_semaphore: Optional[asyncio.Semaphore] = PrivateAttr(default=None)
    # One grade at a time per lent group in this process: a /verify the caller resent after a dropped connection
    # waits for the first instead of running its tests beside it. The runner's lock file keeps grades in a group
    # from overlapping across workers too, and after a first grade whose client went away.
    _lent_sandbox_locks: WeakValueDictionary = PrivateAttr(default_factory=WeakValueDictionary)

    def _subtask_max_score(self, body: CompetitiveCodingChallengesVerifyRequest) -> Optional[float]:
        if body.subtask_score is not None:
            return float(body.subtask_score)
        if not self._evaluator or not body.subtask:
            return None
        try:
            problem_meta = self._evaluator.get_problem_metadata(body.problem_id, body.competition_id)
        except Exception:
            return None
        subtask_meta = (problem_meta.get("subtasks") or {}).get(body.subtask, {})
        if not subtask_meta:
            return None
        if subtask_meta.get("aggregation") == "sum_tests":
            return float(len(subtask_meta.get("test_names", [])))
        score = subtask_meta.get("score")
        return float(score) if score is not None else None

    def _compute_reward(
        self,
        body: CompetitiveCodingChallengesVerifyRequest,
        evaluation_result: dict[str, Any],
    ) -> float:
        if self.config.reward_mode == "fraction":
            return self._compute_fraction_reward(body, evaluation_result)

        test_case_results = evaluation_result.get("test_case_results") or {}
        if body.subtask and body.subtask in test_case_results:
            subtask_result = test_case_results[body.subtask]
            score = float(subtask_result.get("score", 0.0) or 0.0)
            max_score = self._subtask_max_score(body)
            return 1.0 if (max_score and score >= max_score) or (max_score is None and score > 0.0) else 0.0

        total_score = sum(float(result.get("score", 0.0) or 0.0) for result in test_case_results.values())
        problem_meta = {}
        if self._evaluator:
            try:
                problem_meta = self._evaluator.get_problem_metadata(body.problem_id, body.competition_id)
            except Exception:
                problem_meta = {}

        max_total = 0.0
        for subtask_meta in (problem_meta.get("subtasks") or {}).values():
            if subtask_meta.get("aggregation") == "sum_tests":
                max_total += float(len(subtask_meta.get("test_names", [])))
            else:
                max_total += float(subtask_meta.get("score", 0.0) or 0.0)

        if max_total and total_score >= max_total:
            return 1.0
        if max_total == 0.0 and all(
            float(result.get("score", 0.0) or 0.0) > 0.0 for result in test_case_results.values()
        ):
            return 1.0
        return 0.0

    def _compute_fraction_reward(
        self,
        body: CompetitiveCodingChallengesVerifyRequest,
        evaluation_result: dict[str, Any],
    ) -> float:
        test_case_results = evaluation_result.get("test_case_results") or {}
        outputs = []
        if body.subtask and body.subtask in test_case_results:
            outputs = test_case_results[body.subtask].get("outputs", []) or []
        else:
            seen_test_names = set()
            for subtask_name, subtask_result in test_case_results.items():
                for output_idx, output in enumerate(subtask_result.get("outputs", []) or []):
                    test_name = output.get("test_name")
                    key = test_name if test_name is not None else (subtask_name, output_idx)
                    if key in seen_test_names:
                        continue
                    seen_test_names.add(key)
                    outputs.append(output)

        if not outputs:
            return 0.0
        passed = sum(1 for output in outputs if float(output.get("score", 0.0) or 0.0) >= 1.0)
        return float(passed / len(outputs))

    # ---------------------------
    # Aggregate metrics
    # ---------------------------
    def _lookup_subtask_cap(self, competition_id: Optional[str], problem_id: str, subtask: str) -> float:
        """Max score a subtask can award, looked up via the loaded metadata.

        Mirrors the metadata branch of ``_subtask_max_score(self, body)`` but
        takes the three identifiers directly so it can be called from the
        metrics aggregation path (where rows are dicts, not request bodies).
        Returns 0.0 if the evaluator isn't initialized or the lookup fails —
        callers should treat 0.0 as "cap unknown" rather than "subtask worth
        zero".
        """
        if not self._evaluator:
            return 0.0
        try:
            problem_meta = self._evaluator.get_problem_metadata(problem_id, competition_id)
        except Exception:
            return 0.0
        subtask_meta = (problem_meta.get("subtasks") or {}).get(subtask, {})
        if not subtask_meta:
            return 0.0
        if subtask_meta.get("aggregation") == "sum_tests":
            return float(len(subtask_meta.get("test_names", [])))
        score = subtask_meta.get("score")
        return float(score) if score is not None else 0.0

    @staticmethod
    def _score_fn(result: dict) -> Dict[str, float]:
        """Per-rollout accuracy: 1.0 iff every subtask the rollout covered scored > 0."""
        details = result.get("details") or {}
        tcr = details.get("test_case_results") or {}
        if not tcr:
            return {"accuracy": 0.0}
        return {"accuracy": 1.0 if all((r.get("score", 0) or 0) > 0 for r in tcr.values()) else 0.0}

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Pass@k accuracy + competition-style ``total_score`` per problem.

        For each problem (grouped by ``problem_id``), take the max per-subtask
        score across ALL rollouts of ALL subtasks in that problem, sum across
        subtasks for a per-problem total, then sum across problems for the
        headline ``total_score``. ``per_problem_subtask_scores`` carries the
        per-problem breakdown with per-subtask ``{score, max_score}`` and a
        ``total`` summary.

        ``pass@1[avg-of-k]/total_score`` is NeMo Skills' pass@1 total: average each
        row's rollouts per subtask, keep the best row per subtask, and sum. With
        ``grade_all_subtasks`` and ``partial_credit`` both totals are computed the way Skills reports them.
        Without ``grade_all_subtasks`` a row runs only its own subtask's tests, and a subtask that shares some of
        them is scored from those alone, so both totals overcount problems whose subtasks share tests.
        """
        metrics, _, _, max_k = compute_pass_majority_metrics(
            tasks,
            score_fn=self._score_fn,
            answer_key="extracted_code",
        )

        problem_subtask_max: Dict[str, Dict[str, float]] = {}
        problem_subtask_cap: Dict[str, Dict[str, float]] = {}
        for rollouts in tasks:
            for r in rollouts:
                problem_id = r.get("problem_id") or r.get("ioi_id")
                if not problem_id:
                    continue
                competition_id = r.get("competition_id")
                details = r.get("details") or {}
                tcr = details.get("test_case_results") or {}
                for st, sub in tcr.items():
                    achieved = float((sub or {}).get("score", 0) or 0)
                    problem_subtask_max.setdefault(problem_id, {})
                    if achieved > problem_subtask_max[problem_id].get(st, 0):
                        problem_subtask_max[problem_id][st] = achieved
                    if st not in problem_subtask_cap.setdefault(problem_id, {}):
                        problem_subtask_cap[problem_id][st] = self._lookup_subtask_cap(competition_id, problem_id, st)

        total_score = 0.0
        per_problem: Dict[str, Dict[str, Any]] = {}
        for problem_id, subs in problem_subtask_max.items():
            problem_total = sum(subs.values())
            max_total = sum(problem_subtask_cap.get(problem_id, {}).values())
            per_problem[problem_id] = {
                "total": {"score": problem_total, "max_score": max_total},
                "subtasks": {
                    st: {
                        "score": subs[st],
                        "max_score": problem_subtask_cap.get(problem_id, {}).get(st, 0),
                    }
                    for st in subs
                },
            }
            total_score += problem_total

        # Partial credit makes fractional totals; keep them rather than truncating.
        metrics["total_score"] = int(total_score) if total_score.is_integer() else total_score
        metrics["per_problem_subtask_scores"] = per_problem
        if max_k:
            metrics[f"pass@1[avg-of-{max_k}]/total_score"] = self._avg_rollout_total_score(tasks)
        return metrics

    @staticmethod
    def _avg_rollout_total_score(tasks: List[List[Dict[str, Any]]]) -> float:
        """Sum over problem subtasks of the best row's mean score across that row's rollouts."""
        best_row_mean: Dict[Tuple[str, str], float] = {}
        for rollouts in tasks:
            subtask_sums: Dict[Tuple[str, str], float] = {}
            for r in rollouts:
                problem_id = r.get("problem_id") or r.get("ioi_id")
                if not problem_id:
                    continue
                tcr = (r.get("details") or {}).get("test_case_results") or {}
                for st, sub in tcr.items():
                    key = (problem_id, st)
                    subtask_sums[key] = subtask_sums.get(key, 0.0) + float((sub or {}).get("score", 0) or 0)
            for key, total in subtask_sums.items():
                best_row_mean[key] = max(best_row_mean.get(key, 0.0), total / len(rollouts))
        return sum(best_row_mean.values())

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        """As the base, plus ``masked/<failure_kind>_count`` for each row the verifier masked.

        The base leaves masked rows out of every metric, ``compute_metrics`` included, so a sandbox that never graded
        (``provider_unavailable``) or a runner that failed (``verifier_error``) shows only in these counts and in
        ``coverage/masked_rollouts``. ``failure_reason`` holds free text, so it is not a key here.
        """
        metrics = await super().aggregate_metrics(body)
        masked = Counter(
            kind for row in body.verify_responses if row.get("mask_sample") and (kind := row.get("failure_kind"))
        )
        metrics.agent_metrics.update({f"masked/{kind}_count": count for kind, count in sorted(masked.items())})
        return metrics

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        key: Dict[str, Any] = {}
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=["accuracy", "total_score"]))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", score_names=["accuracy"]))
        if "total_score" in agent_metrics:
            key["total_score"] = agent_metrics["total_score"]
        return key

    def sandbox_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec:
        """The verifier's group starts from the image this server grades with, in the working directory each grade
        writes under, as in a fresh sandbox."""
        return SandboxGroupSpec(image=self.config.sandbox_config.image, workdir=self.config.sandbox_config.work_dir)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        # Fail at startup: a missing or unknown provider would otherwise mask every sample as a verifier error.
        self._resolve_sandbox_target()
        self._check_paired_verifier_group(get_global_config_dict())

        print(
            f"Initializing CompetitiveCodingChallenges evaluator with config: {self.config.model_dump_json(indent=2)}"
        )

        print(f"CCC_LOG_JSONL_PATH: {LOG_JSONL_PATH}")

        # Loads metadata for scoring only; built without a sandbox_factory, so it cannot run a test here.
        self._evaluator = CCCEvaluator(
            config={
                "test_file": _resolve_test_file(self.config.test_file),
                "test_batch_size": self.config.test_batch_size,
                "time_scale": self.config.time_scale,
                "run_all_tests": self.config.reward_mode == "fraction",
                "grade_all_subtasks": self.config.grade_all_subtasks,
                "partial_credit": self.config.partial_credit,
            },
            num_parallel_requests=self.config.num_parallel_requests,
        )

        evaluator = self._evaluator

        @app.on_event("startup")
        async def _eager_init():
            print("CCC: pre-loading metadata (~27 GB, ~46s) before first request...")
            await evaluator.load_metadata()
            print("CCC: metadata loaded, server ready.")

        return app

    async def verify(
        self, body: CompetitiveCodingChallengesVerifyRequest
    ) -> CompetitiveCodingChallengesVerifyResponse:
        if not self._evaluator:
            raise RuntimeError("Evaluator not initialized.")

        payload = body.model_dump()
        payload["name"] = payload.get("name") or body.problem_id
        generation = _extract_last_assistant_text(body)

        reward = 0.0
        details: dict[str, Any] = {}
        failure_kind = None
        failure_reason = None
        try:
            evaluation_entry = {
                "competition_id": body.competition_id,
                "name": payload["name"],
                "problem_id": body.problem_id,
                "subtask": body.subtask,
                "generation": generation,
            }
            if payload.get("total_time") is not None:
                evaluation_entry["total_time"] = payload["total_time"]
            details = await self._evaluate_in_sandbox(evaluation_entry, body.ng_sandbox_access)
            reward = self._compute_reward(body, details)
        except SandboxVerificationError as e:
            # The environment failed, not the policy: exclude the sample rather than score it.
            LOG.warning(
                "competitive_coding_challenges sandbox verification (%s) failed on problem %s (%s): %s",
                "lent" if body.ng_sandbox_access is not None else "own",
                body.problem_id,
                e.failure_kind,
                e,
            )
            failure_kind, failure_reason = e.failure_kind, str(e)
            details = {"error": str(e)}
        except ImportError:
            # A provider SDK missing from the server venv is a deployment error; masking it as a verifier error
            # would silently drop every CCC sample.
            raise
        except Exception as e:
            details = {"error": str(e)}
            failure_kind, failure_reason = VERIFIER_ERROR, str(e)

        if kills := details.pop(SANDBOX_KILLS_KEY, None):
            # Scored as graded, as the official judge scores a submission that forks or allocates until refused. A
            # sandbox too small for the grade fails correct code the same way, so make that visible.
            LOG.warning(
                "competitive_coding_challenges: the %s sandbox that graded problem %s killed processes for memory or "
                "refused forks (%s). The row is scored as graded, but a sandbox too small in memory or process slots "
                "scores correct code 0: if this repeats across rows, give that sandbox more memory or a higher process "
                "limit, or lower test_batch_size",
                "lent" if body.ng_sandbox_access is not None else "own",
                body.problem_id,
                ", ".join(f"{name} +{count}" for name, count in sorted(kills.items())),
            )
        answer = details.pop(GRADED_ANSWER_KEY, None)
        if answer is None:
            answer = extract_final_code_block(generation, ("cpp",))
        # Set on payload, not as a keyword, so a request that already carries the field is overwritten.
        payload["extracted_code"] = answer if answer.strip() else None

        if LOG_JSONL_PATH:
            await self._append_log_jsonl(
                log_path=LOG_JSONL_PATH,
                competition_id=body.competition_id,
                problem_id=body.problem_id,
                subtask=body.subtask,
                generated_sequence=generation,
                reward=reward,
                details=details,
            )

        return CompetitiveCodingChallengesVerifyResponse(
            **payload,
            reward=reward,
            details=details,
            mask_sample=failure_kind is not None,
            failure_kind=failure_kind,
            failure_reason=failure_reason,
            num_tests_run=details.get("num_tests_run", 0),
            total_test_execution_time_s=details.get("total_test_execution_time_s", 0.0),
            mean_test_execution_time_s=details.get("mean_test_execution_time_s", 0.0),
        )

    def _check_paired_verifier_group(self, named_configs: Mapping[str, Any]) -> None:
        """Refuse an Environment Server pairing whose verifier group has fewer CPUs than test_batch_size.

        The runner refuses such a group at every grade, which would mask every row only after its generation ran. The
        shipped pairing aliases sandbox_config.resources, but a YAML alias is copied when the file loads, so an
        override of one side does not reach the other.
        """
        for instance, block in named_configs.items():
            servers = block.get("environment_servers") if isinstance(block, Mapping) else None
            for server in servers.values() if isinstance(servers, Mapping) else ():
                if (server.get("resources_server") or {}).get("name") != self.config.name:
                    continue
                # Without verifier_sandbox, the verifier group starts from the agent's sandbox_config.
                group = server.get("verifier_sandbox") or server.get("sandbox_config") or {}
                cpu = (group.get("resources") or {}).get("cpu")
                # An environment-variable interpolation arrives as text.
                if cpu is not None and float(cpu) < self.config.test_batch_size:
                    raise ValueError(
                        f"{instance} lends this server a verifier group with {cpu} CPUs, fewer than test_batch_size "
                        f"({self.config.test_batch_size}), so its runner would refuse every grade: set its "
                        "verifier_sandbox.resources together with sandbox_config.resources, or lower test_batch_size"
                    )

    def _resolve_sandbox_target(self) -> Tuple[Dict[str, Any], Dict[str, str], CCCSandboxConfig]:
        """Resolve the provider, metadata and offline verifier settings once at startup."""
        if self._sandbox_target is None:
            global_config_dict = get_global_config_dict()
            provider = resolve_provider_config(self.config.sandbox_provider, global_config_dict)
            metadata = {
                **resolve_provider_metadata(self.config.sandbox_provider, global_config_dict),
                "nemo_gym_server": self.config.name,
            }
            self._sandbox_target = (provider, metadata, self.config.sandbox_config.with_no_network(provider))
        return self._sandbox_target

    async def _evaluate_in_sandbox(self, entry: dict[str, Any], access: SandboxAccess | None = None) -> dict[str, Any]:
        """Grade in the verifier group lent to /verify, or else in a fresh sandbox of this server's own.

        Each grade takes one of ``num_parallel_requests`` slots on both paths, so the tests that run at once stay
        bounded however many groups the Environment Server lends. Raises ``SandboxVerificationError`` when no sandbox
        can grade; the submission never runs on this server.
        """
        await self._evaluator.load_metadata()
        # An unknown problem fails here, before a sandbox exists.
        self._evaluator.get_problem_metadata(entry["problem_id"], entry["competition_id"])
        if not entry["competition_id"]:
            # The row may omit its competition when the problem id is unique, but the problem's file in
            # problem_data_dir sits under the competition it belongs to.
            (competition_id,) = self._evaluator.problem_index[entry["problem_id"]]
            entry = {**entry, "competition_id": competition_id or None}
        provider, metadata, sandbox_config = self._resolve_sandbox_target()
        if self._sandbox_semaphore is None:
            self._sandbox_semaphore = asyncio.Semaphore(self.config.num_parallel_requests)
        evaluator_config = {
            key: self._evaluator.config[key]
            for key in ("test_batch_size", "time_scale", "run_all_tests", "grade_all_subtasks", "partial_credit")
        }
        if access is not None:
            return await self._evaluate_in_lent_sandbox(access, entry, evaluator_config, sandbox_config)
        async with self._sandbox_semaphore:
            return await evaluate_in_sandbox(
                entry,
                evaluator_config=evaluator_config,
                provider=provider,
                config=sandbox_config,
                metadata=metadata,
            )

    async def _evaluate_in_lent_sandbox(
        self,
        access: SandboxAccess,
        entry: dict[str, Any],
        evaluator_config: dict[str, Any],
        sandbox_config: CCCSandboxConfig,
    ) -> dict[str, Any]:
        """Borrow the lent verifier group, grade in it, and release the client; the Environment Server stops it.

        A grade waits for an earlier one in the same group before it takes a slot, so a resent /verify holds no slot
        while it waits.

        Raises:
            SandboxVerificationError: ``provider_unavailable`` if the group cannot be borrowed, or as
                ``evaluate_in_lent_sandbox`` raises.
        """
        key = json.dumps(access.connection.model_dump(mode="json"), sort_keys=True)
        lock = self._lent_sandbox_locks.setdefault(key, asyncio.Lock())
        async with lock, self._sandbox_semaphore:
            try:
                sandbox = await borrow(access)
            except ImportError:
                # A missing provider SDK is a deployment error: masking it would hide it behind every row.
                raise
            except Exception as e:
                raise SandboxVerificationError(
                    PROVIDER_UNAVAILABLE, f"borrowing the lent sandbox failed: {e!r}"
                ) from e
            try:
                return await evaluate_in_lent_sandbox(
                    sandbox, entry, evaluator_config=evaluator_config, config=sandbox_config
                )
            finally:
                # A failed release must not replace the grade or the error above it.
                try:
                    await sandbox.disconnect()
                except Exception:
                    LOG.warning(
                        "competitive_coding_challenges could not release its client of the lent sandbox", exc_info=True
                    )

    async def _append_log_jsonl(
        self,
        *,
        log_path: str,
        competition_id: Optional[str],
        problem_id: str,
        subtask: Optional[str],
        generated_sequence: str,
        reward: float,
        details: dict[str, Any],
    ) -> None:
        import asyncio

        if self._log_lock is None:
            self._log_lock = asyncio.Lock()

        try:
            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "competition_id": competition_id,
                "problem_id": problem_id,
                "subtask": subtask,
                "generated_sequence": generated_sequence,
                "reward": reward,
                **details,
            }
            async with self._log_lock:
                with open(log_path, "a", encoding="utf-8") as fout:
                    # The asyncio lock covers this worker only.
                    # With num_workers > 1, every worker appends to this file,
                    # and a long record can reach it in several writes.
                    # The file lock keeps records from different workers from interleaving.
                    # A filesystem without file locks (NFS without lockd, Lustre mounted noflock) raises here;
                    # the record is still written, unlocked, as it was before workers shared the file.
                    try:
                        fcntl.flock(fout, fcntl.LOCK_EX)
                    except OSError:
                        pass
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            LOG.warning("[competitive_coding_challenges] Failed to append log_jsonl %s: %s", log_path, exc)


if __name__ == "__main__":
    CompetitiveCodingChallengesResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = CompetitiveCodingChallengesResourcesServer.run_webserver()  # noqa: F401
