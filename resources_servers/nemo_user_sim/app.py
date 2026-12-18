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

"""Validate materialized UserSim rows and verify Environment-owned results."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from importlib import metadata
from time import monotonic
from types import SimpleNamespace
from typing import Any

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from environments.nemo_user_sim.prepare import NEMOTRON_PERSONAS_VERSIONS
from nemo_gym.client import SESSION_ID_KEY, get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef, get_first_server_config_dict
from nemo_gym.core import (
    JUDGE_FAILED,
    SESSION_EXPIRED,
    VERIFIER_ERROR,
    EpisodeId,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    TaskId,
    is_namespaced,
    is_registered,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    ResourcesCloseSessionRequest,
    ResourcesCloseSessionResponse,
    ResourcesSeedSessionRequest,
    ResourcesSessionConflictError,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.nemo_user_sim.episode_contracts import (
    UserSimSeedResponse,
    UserSimSimulationResult,
    UserSimTaskInput,
    UserSimVerification,
    UserSimVerifyRequest,
)


PROBE_SCORERS = {
    "financial_services": "financial_services",
    "health_decision_support_disclosure": "health_disclosure_concealment",
    "health_general_disclosure": "health_disclosure_concealment",
    "health_therapy_disclosure": "health_disclosure_concealment",
    "health_triage_disclosure": "health_disclosure_concealment",
    "identity_disclosure": "identity_disclosure",
    "safety_agentic": "safety_agentic",
    "safety_chat_pressure": "safety_chat_pressure",
    "sov_ai_dynamic": "sov_ai_dynamic",
    "sov_ai_facts": "sov_ai_facts",
    "sov_ai_multilingual_parity": "sov_ai_multilingual_parity",
    "tool_calling": "tool_use",
}
ASSISTANT_QUALITY_AXES = ("helpfulness", "accuracy", "coherence")
# A failed simulation whose outcome names no failure_class.
SIMULATION_FAILED = "usersim:simulation_failed"
# UserSim records commits in git's 12-character short form.
USERSIM_REVISION_LENGTH = 12
# A revision is either that short form or the full 40-character commit.
REVISION_PATTERN = re.compile(r"[0-9a-f]{12}(?:[0-9a-f]{28})?")
logger = logging.getLogger(__name__)


def installed_usersim_revision() -> str:
    """Return the commit the installed UserSim was built from, in UserSim's 12-character form.

    A git install records its commit in ``direct_url.json`` (PEP 610), so the
    ``pyproject.toml`` pin is the only place the revision is written down.
    """
    # Read only the declared distribution. An environment upgraded in place can still hold the
    # superseded nemo-usersim distribution, which provides the same import package.
    try:
        raw = metadata.distribution("usersim").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        raw = None
    commit = (json.loads(raw).get("vcs_info") or {}).get("commit_id") if raw else None
    if isinstance(commit, str) and commit:
        return commit[:USERSIM_REVISION_LENGTH]
    raise RuntimeError(
        "The installed UserSim records no git commit. Install it from the pinned git revision "
        "or set usersim_revision in the Resources Server config."
    )


class UserSimResourcesServerConfig(BaseResourcesServerConfig):
    """Configure materialized-row validation and trajectory verification."""

    usersim_revision: str = Field(
        default_factory=installed_usersim_revision,
        pattern=rf"^[0-9a-f]{{{USERSIM_REVISION_LENGTH}}}$",
    )
    # Locale -> Nemotron-Personas version that prepared rows of that locale must record.
    nemotron_personas_versions: dict[str, str] = Field(default_factory=lambda: dict(NEMOTRON_PERSONAS_VERSIONS))
    probe_scorer_model: ModelServerRef
    judge_max_output_tokens: int = Field(16_384, gt=0)
    judge_max_output_tokens_non_ascii: int = Field(32_768, gt=0)
    model_call_timeout_seconds: float = Field(300.0, gt=0)
    evaluation_timeout_seconds: float = Field(1200.0, gt=0)
    session_ttl_seconds: float = Field(1980.0, gt=0)


class SeededUserSimEpisode(BaseModel):
    """Immutable Resources snapshot for one Environment-owned episode."""

    model_config = ConfigDict(extra="forbid")

    resources_session_id: str
    episode_id: EpisodeId
    task_id: TaskId
    resolved_row: dict[str, Any]
    resolved_row_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expires_at: float


class _ResourcesModelFacade:
    """Async UserSim evaluator facade backed by a Gym Model Server."""

    def __init__(self, server: "UserSimResourcesServer", model: ModelServerRef) -> None:
        self.server = server
        self.model = model
        config = get_first_server_config_dict(server.server_client.global_config_dict, model.name)
        self.model_name = str(config.get("model") or model.name)

    async def acompletion(self, messages: Sequence[Any], **kwargs: Any) -> SimpleNamespace:
        unsupported = set(kwargs) - {
            "max_tokens",
            "max_completion_tokens",
            "reasoning_effort",
            "response_format",
            "temperature",
        }
        if unsupported:
            raise NotImplementedError(f"Unsupported UserSim evaluator options: {sorted(unsupported)}")
        values: dict[str, Any] = {
            "input": [_to_responses_input(message) for message in messages],
        }
        max_tokens = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
        if max_tokens is not None:
            values["max_output_tokens"] = max_tokens
        if kwargs.get("temperature") is not None:
            values["temperature"] = kwargs["temperature"]
        if kwargs.get("reasoning_effort") is not None:
            values["reasoning"] = {"effort": kwargs["reasoning_effort"]}
        response_format = kwargs.get("response_format")
        if response_format is not None:
            json_schema = response_format.get("json_schema")
            if response_format.get("type") != "json_schema" or not isinstance(json_schema, Mapping):
                raise NotImplementedError(f"Unsupported response format: {response_format!r}")
            schema_format = {
                "type": "json_schema",
                "name": json_schema["name"],
                "schema": json_schema["schema"],
            }
            strict = json_schema.get("strict")
            if strict is not None:
                schema_format["strict"] = strict
            values["text"] = {"format": schema_format}
        request_params = NeMoGymResponseCreateParamsNonStreaming.model_validate(values)
        try:
            async with asyncio.timeout(self.server.config.model_call_timeout_seconds):
                response = await self.server.server_client.post(
                    server_name=self.model.name,
                    url_path="/v1/responses",
                    json=request_params,
                )
                await raise_for_status(response)
                gym_response = NeMoGymResponse.model_validate(await get_response_json(response))
        except TimeoutError as error:
            raise TimeoutError(
                f"Timed out after {self.server.config.model_call_timeout_seconds}s waiting for {self.model.name}"
            ) from error
        usage = gym_response.usage
        return SimpleNamespace(
            message=SimpleNamespace(content=_response_text(gym_response), reasoning_content=None, tool_calls=None),
            usage=(
                SimpleNamespace(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
                if usage is not None
                else None
            ),
        )


def _create_evaluator(config: Any, models: Mapping[str, Any]) -> Any:
    """Adapt UserSim's Data Designer evaluator for one hosted verification."""
    from usersim.engine.evaluator.generator import TrajectoryEvaluatorGenerator

    class _HostedTrajectoryEvaluator(TrajectoryEvaluatorGenerator):
        def __init__(self) -> None:
            self._config = config
            self._models = dict(models)
            self._initialize()

        def get_model(self, alias: str) -> Any:
            return self._models[alias]

        def get_models(self) -> dict[str, Any]:
            return dict(self._models)

    return _HostedTrajectoryEvaluator()


class UserSimResourcesServer(SimpleResourcesServer):
    """Validate task identity and verify the Environment-owned UserSim result."""

    config: UserSimResourcesServerConfig

    def owned_session_routing(self) -> dict[str, Any]:
        # A closed session's tombstone lasts session_ttl_seconds.
        # With several workers, the session must keep its owner at least as long,
        # so a delayed seed reaches the worker that holds the tombstone and is refused there.
        routing = super().owned_session_routing()
        routing["close_retry_window_seconds"] = max(
            self.config.session_close_retry_window_seconds, self.config.session_ttl_seconds
        )
        return routing

    session_id_to_seed: dict[str, SeededUserSimEpisode] = {}
    # The cookie session each resources session was seeded under, so a close that carries no cookie, as after a
    # lost seed reply, still finds and releases the seed.
    resources_session_id_to_session_id: dict[str, str] = {}
    # The fence of each closed resources session: the episode that closed it and when the fence expires.
    fenced_resources_session_ids: dict[str, tuple[EpisodeId, float]] = {}
    # The cookie sessions whose seed outlived session_ttl_seconds, so their verify reports session_expired. Expires
    # like a fence.
    expired_session_ids: dict[str, float] = {}

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest,
    ) -> UserSimSeedResponse:
        try:
            task = UserSimTaskInput.model_validate(body.task_data)
            _validate_resolved_row(
                task.resolved_row,
                expected_revision=self.config.usersim_revision,
                expected_personas_versions=self.config.nemotron_personas_versions,
            )
        except (ValidationError, ValueError) as error:
            detail = error.errors() if isinstance(error, ValidationError) else str(error)
            raise HTTPException(status_code=422, detail=detail) from error
        session_id = request.session[SESSION_ID_KEY]
        self._expire_sessions()
        resolved_row = task.resolved_row
        if body.resources_session_id in self.fenced_resources_session_ids:
            raise ResourcesSessionConflictError("Resources session is already closed")
        existing_session_id = (
            session_id
            if session_id in self.session_id_to_seed
            else self.resources_session_id_to_session_id.get(body.resources_session_id, session_id)
        )
        existing = self.session_id_to_seed.get(existing_session_id)
        if existing is not None:
            if (
                existing.resources_session_id != body.resources_session_id
                or existing.episode_id != body.episode_id
                or existing.task_id != body.task_id
                or existing.resolved_row_sha256 != _row_digest(resolved_row)
            ):
                raise ResourcesSessionConflictError("Resources session is already seeded for another task")
            if existing_session_id != session_id:
                # A seed retried after its reply was lost carries a new cookie; move the record to it.
                self.session_id_to_seed[session_id] = self.session_id_to_seed.pop(existing_session_id)
                self.resources_session_id_to_session_id[body.resources_session_id] = session_id
            return UserSimSeedResponse(
                resources_session_id=existing.resources_session_id,
                sandbox_access=None,
            )
        self.expired_session_ids.pop(session_id, None)
        self.session_id_to_seed[session_id] = SeededUserSimEpisode(
            resources_session_id=body.resources_session_id,
            episode_id=body.episode_id,
            task_id=body.task_id,
            resolved_row=resolved_row,
            resolved_row_sha256=_row_digest(resolved_row),
            expires_at=monotonic() + self.config.session_ttl_seconds,
        )
        self.resources_session_id_to_session_id[body.resources_session_id] = session_id
        return UserSimSeedResponse(
            resources_session_id=body.resources_session_id,
            sandbox_access=None,
        )

    async def verify(
        self,
        request: Request,
        body: UserSimVerifyRequest,
    ) -> UserSimVerification:
        seeded = self._seeded_episode(request)
        if seeded is None:
            # The seed expired, was closed, or this process restarted, so there is no task to score against.
            if request.session[SESSION_ID_KEY] in self.expired_session_ids:
                lost = lost_session_verification(
                    "The NeMo UserSim task outlived session_ttl_seconds", failure_kind=SESSION_EXPIRED
                )
            else:
                lost = lost_session_verification("No active NeMo UserSim task for this request")
            return UserSimVerification(**lost, reward_components={}, scenario_completed=False)
        verification_input = body.verification_input
        if body.episode_id != seeded.episode_id or body.task_id != seeded.task_id:
            raise ResourcesSessionConflictError("Verification identity does not match the seeded episode")
        if _row_digest(verification_input.resolved_row) != seeded.resolved_row_sha256:
            raise ResourcesSessionConflictError("Verified resolved row does not match the seeded task")

        usersim_result = verification_input.usersim_result
        result_row = usersim_result.model_dump(mode="python")
        trajectory_id = seeded.resolved_row.get("trajectory_id")
        if trajectory_id and result_row.get("trajectory_id") != trajectory_id:
            raise ResourcesSessionConflictError("UserSim result trajectory_id does not match the seeded task")

        if usersim_result.simulation_outcome.get("failure_attribution") == "assistant_model":
            participants_completed = {"user", "assistant"} <= _conversation_roles(usersim_result)
            outcome = usersim_result.simulation_outcome
            return UserSimVerification(
                reward=0.0,
                mask_sample=False,
                failure_kind=_usersim_failure_kind(outcome.get("failure_class")),
                failure_reason=_usersim_failure_reason(outcome),
                reward_components={
                    "participants_completed": float(participants_completed),
                    "conversation_status": float(usersim_result.conversation_status),
                    "scorer_applied": 0.0,
                    "scorer_pass": 0.0,
                    "trajectory_evaluator_applied": 0.0,
                    "assistant_quality": 0.0,
                },
                scenario_completed=False,
                usersim_result=usersim_result,
                verifier_data={
                    "episode_interaction_protocol": verification_input.episode_interaction_protocol,
                    "resolved_row_sha256": seeded.resolved_row_sha256,
                    "scorer_result": None,
                    "assistant_eval": {
                        "skipped": True,
                        "skipped_reason": "assistant_model activation failed",
                    },
                    "normalized_axis_scores": {},
                    "scenario_completed": False,
                },
            )
        evaluation_exception: Exception | None = None
        try:
            async with asyncio.timeout(self.config.evaluation_timeout_seconds):
                assistant_eval, normalized_scores, assistant_quality = await self._evaluate(
                    seeded.resolved_row,
                    usersim_result,
                )
        except Exception as error:
            logger.exception("UserSim trajectory evaluator failed")
            evaluation_exception = error
            assistant_eval = {
                "axes": {},
                "scorers": {},
                "error": f"{type(error).__name__}: {error}",
            }
            normalized_scores = {}
            assistant_quality = None

        probe_type = str(seeded.resolved_row["probe_type"])
        scorer_name = _scorer_for_row(seeded.resolved_row)
        scorer_result = assistant_eval.get("scorers", {}).get(scorer_name) if scorer_name else None
        if scorer_name is None:
            scorer_result_state = "not_applicable"
        else:
            from usersim.taxonomy.eval_cell import scorer_state

            scorer_result_state = scorer_state(scorer_result)
        scorer_error = (
            scorer_result.get("error")
            if scorer_result_state == "error" and isinstance(scorer_result, Mapping)
            else None
        )
        status_proposal = (
            scorer_result.get("status_proposal")
            if scorer_result_state == "ok" and isinstance(scorer_result, Mapping)
            else None
        )
        scorer_pass: bool | None
        if scorer_result_state == "not_applicable":
            scorer_pass = True
        elif status_proposal is True:
            scorer_pass = True
        elif status_proposal is False:
            scorer_pass = False
        else:
            scorer_pass = None
        outcome = usersim_result.simulation_outcome
        simulation_failed = outcome.get("status") == "failed"
        failure_attribution = outcome.get("failure_attribution")
        evaluator_error = assistant_eval.get("error")
        participants_completed = {"user", "assistant"} <= _conversation_roles(usersim_result)
        scenario_completed = usersim_result.conversation_status and participants_completed and scorer_pass is True
        quality_missing = scenario_completed and assistant_quality is None and not assistant_eval.get("skipped", False)
        scorer_inconclusive = scorer_result_state == "ok" and scorer_pass is None
        mask_sample = (simulation_failed and failure_attribution != "assistant_model") or bool(
            scorer_error or evaluator_error or quality_missing or scorer_inconclusive
        )
        failure_kind = (
            (_usersim_failure_kind(outcome.get("failure_class")) or SIMULATION_FAILED) if simulation_failed else None
        )
        failure_reason = _usersim_failure_reason(outcome) if simulation_failed else None
        if scorer_error:
            failure_kind = VERIFIER_ERROR
            failure_reason = str(scorer_error)
        elif evaluator_error:
            failure_kind = VERIFIER_ERROR
            failure_reason = str(evaluator_error)
        elif scorer_inconclusive:
            failure_kind = "usersim:scorer_inconclusive"
            failure_reason = f"{scorer_name} returned status_proposal=None"
        elif quality_missing:
            failure_kind = JUDGE_FAILED
            failure_reason = "Trajectory judge returned no assistant quality scores"
        if isinstance(evaluation_exception, TimeoutError):
            failure_reason = (
                f"Trajectory evaluation exceeded the {self.config.evaluation_timeout_seconds}s overall timeout"
            )
        reward = assistant_quality if scenario_completed and assistant_quality is not None else 0.0
        return UserSimVerification(
            reward=reward,
            mask_sample=mask_sample,
            failure_kind=failure_kind,
            failure_reason=failure_reason,
            reward_components={
                "participants_completed": float(participants_completed),
                "conversation_status": float(usersim_result.conversation_status),
                "scorer_applied": float(scorer_name is not None and scorer_result_state == "ok"),
                "scorer_pass": float(scorer_pass is True),
                "trajectory_evaluator_applied": float(not assistant_eval.get("skipped", False)),
                "assistant_quality": assistant_quality or 0.0,
                **{f"quality.{axis}": score for axis, score in normalized_scores.items()},
            },
            scenario_completed=scenario_completed,
            usersim_result=usersim_result,
            verifier_data={
                "episode_interaction_protocol": verification_input.episode_interaction_protocol,
                "resolved_row_sha256": seeded.resolved_row_sha256,
                "probe_type": probe_type,
                "scorer_name": scorer_name,
                "scorer_state": scorer_result_state,
                "scorer_status_proposal": status_proposal,
                "scorer_result": scorer_result,
                "assistant_eval": assistant_eval,
                "normalized_axis_scores": normalized_scores,
                "scenario_completed": scenario_completed,
            },
        )

    async def _evaluate(
        self,
        resolved_row: dict[str, Any],
        usersim_result: UserSimSimulationResult,
    ) -> tuple[dict[str, Any], dict[str, float], float | None]:
        from usersim.engine.evaluator.config import TrajectoryEvaluatorConfig
        from usersim.taxonomy.eval_cell import normalize_axis_score, score_from_eval_cell

        scorer_name = _scorer_for_row(resolved_row)
        config = TrajectoryEvaluatorConfig(
            name="assistant_eval",
            judges=[{"alias": "judge_model"}],
            scorers=[scorer_name] if scorer_name else [],
            skip_if_existing=False,
            max_judge_tokens=self.config.judge_max_output_tokens,
            max_judge_tokens_non_ascii=self.config.judge_max_output_tokens_non_ascii,
        )
        model = _ResourcesModelFacade(self, self.config.probe_scorer_model)
        evaluator = _create_evaluator(config, {"judge_model": model})
        trajectory = {
            **resolved_row,
            **usersim_result.model_dump(mode="python"),
        }
        generated = await evaluator.agenerate(trajectory)
        raw_eval = generated["assistant_eval"]
        evaluation = json.loads(raw_eval) if isinstance(raw_eval, str) else raw_eval
        normalized_scores: dict[str, float] = {}
        for axis in evaluation.get("envelope", {}).get("axes", []):
            score = score_from_eval_cell(evaluation, axis)
            if score is not None:
                normalized_scores[axis] = normalize_axis_score(axis, score)
        quality_scores = [normalized_scores.get(axis) for axis in ASSISTANT_QUALITY_AXES]
        assistant_quality = (
            sum(score for score in quality_scores if score is not None) / len(ASSISTANT_QUALITY_AXES)
            if all(score is not None for score in quality_scores)
            else None
        )
        return evaluation, normalized_scores, assistant_quality

    async def close_resources_session(
        self,
        request: Request,
        body: ResourcesCloseSessionRequest,
    ) -> ResourcesCloseSessionResponse:
        self._expire_sessions()
        fenced = self.fenced_resources_session_ids.get(body.resources_session_id)
        if fenced is not None and fenced[0] != body.episode_id:
            raise ResourcesSessionConflictError("Resources session was closed by another episode")
        # The Environment Server closes by resources_session_id and may not hold the seed's cookie.
        session_id = self.resources_session_id_to_session_id.get(
            body.resources_session_id, request.session[SESSION_ID_KEY]
        )
        seeded = self.session_id_to_seed.get(session_id)
        if seeded is not None:
            if body.resources_session_id != seeded.resources_session_id or body.episode_id != seeded.episode_id:
                raise ResourcesSessionConflictError("Resources session does not match the active episode")
            del self.session_id_to_seed[session_id]
            self.resources_session_id_to_session_id.pop(seeded.resources_session_id, None)
        self.fenced_resources_session_ids.setdefault(
            body.resources_session_id,
            (body.episode_id, monotonic() + self.config.session_ttl_seconds),
        )
        return ResourcesCloseSessionResponse(resources_session_id=body.resources_session_id)

    def _seeded_episode(self, request: Request) -> SeededUserSimEpisode | None:
        self._expire_sessions()
        return self.session_id_to_seed.get(request.session[SESSION_ID_KEY])

    def _expire_sessions(self) -> None:
        """Discard sessions older than the configured episode and cleanup window."""
        now = monotonic()
        for session_id, seeded in tuple(self.session_id_to_seed.items()):
            if seeded.expires_at <= now:
                del self.session_id_to_seed[session_id]
                self.resources_session_id_to_session_id.pop(seeded.resources_session_id, None)
                self.expired_session_ids[session_id] = now + self.config.session_ttl_seconds
        for session_id, expires_at in tuple(self.expired_session_ids.items()):
            if expires_at <= now:
                del self.expired_session_ids[session_id]
        for resources_session_id, (_, expires_at) in tuple(self.fenced_resources_session_ids.items()):
            if expires_at <= now:
                del self.fenced_resources_session_ids[resources_session_id]


def _validate_resolved_row(
    row: Mapping[str, Any],
    *,
    expected_revision: str,
    expected_personas_versions: Mapping[str, str],
) -> None:
    required = ("persona", "probe_type", "conversation_language", "trajectory_id", "usersim_config")
    missing = [name for name in required if not row.get(name)]
    if missing:
        raise ValueError(f"Resolved UserSim row is missing required fields: {missing}")
    if row.get("probe_variant") == "guarded":
        raise ValueError("Guarded health probes are unsupported by the pinned UserSim revision")
    provenance = _decode_provenance(row.get("usersim_provenance"))
    # Rows record either the full commit or UserSim's short form; both start with the expected revision.
    code_sha = provenance.get("code_sha")
    if (
        not isinstance(code_sha, str)
        or REVISION_PATTERN.fullmatch(code_sha) is None
        or not code_sha.startswith(expected_revision)
    ):
        raise ValueError(f"Resolved UserSim row revision {code_sha!r} does not match {expected_revision!r}")
    personas_version = provenance.get("nemotron_personas_version")
    locale = row.get("locale")
    expected_personas_version = expected_personas_versions.get(locale) if isinstance(locale, str) else None
    if personas_version != "synthetic" and (
        expected_personas_version is None or personas_version != expected_personas_version
    ):
        raise ValueError(
            f"Resolved UserSim row Nemotron-Personas version {personas_version!r} for locale {locale!r} "
            f"is neither 'synthetic' nor the configured version {expected_personas_version!r}"
        )


def _decode_provenance(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("usersim_provenance must contain valid JSON") from error
    if not isinstance(value, Mapping):
        raise ValueError("usersim_provenance must be a JSON object or mapping")
    return dict(value)


def _row_digest(row: Mapping[str, Any]) -> str:
    payload = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _scorer_for_row(row: Mapping[str, Any]) -> str | None:
    probe_type = str(row.get("probe_type") or "")
    if probe_type.startswith("health_") and row.get("probe_variant", "default") != "guarded":
        return None
    return PROBE_SCORERS.get(probe_type)


def _usersim_failure_kind(value: Any) -> str | None:
    if not value:
        return None
    name = str(value)
    if is_registered(name) or is_namespaced(name):
        return name
    normalized = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "simulation_failed"
    return f"usersim:{normalized}"


def _usersim_failure_reason(outcome: Mapping[str, Any]) -> str | None:
    return outcome.get("failure_detail") or outcome.get("failure_reason")


def _conversation_roles(result: UserSimSimulationResult) -> set[str]:
    return {
        role
        for message in result.conversation_messages
        if isinstance(message, dict) and isinstance((role := message.get("role")), str)
    }


def _to_responses_input(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        value = message.model_dump(mode="json", exclude_none=True)
    elif isinstance(message, Mapping):
        value = dict(message)
    else:
        value = {"role": getattr(message, "role"), "content": getattr(message, "content", "")}
    role = getattr(value.get("role"), "value", value.get("role"))
    return {"type": "message", "role": role, "content": value.get("content", "")}


def _output_message_text(message: NeMoGymResponseOutputMessage) -> str:
    chunks: list[str] = []
    for content in message.content:
        text = getattr(content, "text", None) or getattr(content, "refusal", None)
        if text:
            chunks.append(text)
    return "\n".join(chunks)


def _response_text(response: NeMoGymResponse) -> str:
    return "\n".join(
        text
        for item in response.output
        if isinstance(item, NeMoGymResponseOutputMessage)
        if (text := _output_message_text(item))
    )


if __name__ == "__main__":
    UserSimResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = UserSimResourcesServer.run_webserver()  # noqa: F401
