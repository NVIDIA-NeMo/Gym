# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Legacy flat-row adapter for the single-agent-turn environment server."""

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import ConfigDict, Field, PositiveFloat, ValidationError

from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from nemo_gym.config import (
    AGENT_REF_KEY_NAME,
    ATTEMPT_INDEX_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
)
from nemo_gym.core import (
    ENVIRONMENT_SERVER_FAILED,
    EpisodeId,
    FailureReportRow,
    NeMoGymResponse,
    maybe_rollout_id_from_run_body,
    model_sampling_from_run_body,
    skips_token_capture,
)
from nemo_gym.data import materialize_task
from nemo_gym.server_runtime import (
    SingleAgentTurnRequest,
    SingleAgentTurnResponse,
)
from nemo_gym.trajectory import NG_AGENT_OBSERVATIONS_KEY, NG_TRAJECTORY_KEY, NG_VERIFIER_INVOCATIONS_KEY
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class SingleAgentTurnLegacyEnvironmentServerConfig(SingleAgentTurnEnvironmentServerConfig):
    """Keep the migrated relay's timeout defaults for flat-row episodes."""

    # Existing callers can still pass a typed SingleAgentTurnEnvironmentServerConfig, including its explicit limits.
    model_config = ConfigDict(from_attributes=True)

    default_episode_timeout_seconds: PositiveFloat | None = 21600
    cleanup_timeout_seconds: PositiveFloat = 180
    # Some flat-row verifiers compare siblings in a training group. Only they need the caller's coordinates.
    forward_verifier_group: bool = False


class _FlatRequest(SingleAgentTurnRequest):
    # Runtime coordinates belong to this execution, outside the task used for identity, seeding and capture.
    verifier_group: tuple[str, int] | None = Field(default=None, exclude=True)


class SingleAgentTurnLegacyEnvironmentServer(SingleAgentTurnEnvironmentServer):
    """Expose the old flat `/run` contract for one migrated pairing."""

    config: SingleAgentTurnLegacyEnvironmentServerConfig

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        # Flat rows still run the episode protocol through run_request, so its episodes checkpoint too, and their
        # cleanups finish at shutdown.
        self.setup_environment_checkpoint(app)
        self.setup_shutdown_sweep(app)
        app.post("/run")(self.run_legacy)
        app.post("/aggregate_metrics")(self.aggregate_metrics)
        return app

    async def run_legacy(self, row: dict[str, Any]) -> dict[str, Any]:
        is_episode_request = "episode_id" in row and "task" in row
        try:
            request = (
                SingleAgentTurnRequest.model_validate(row)
                if is_episode_request
                else self._episode_request_from_row(row)
            )
        except ValidationError as error:
            # A row that fails the episode request model, such as a malformed agent_context, gets a terminal 422, as on
            # the episode request route, instead of a 500 that a caller retries.
            raise RequestValidationError(error.errors(include_url=False)) from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        response = await self.run_request(request)
        # An episode request is answered with the episode reply it asks for; only a flat row gets a flat result.
        return response.model_dump(mode="json") if is_episode_request else self._legacy_result(response)

    def _episode_request_from_row(self, row: dict[str, Any]) -> SingleAgentTurnRequest:
        task_source = row.get(TASK_SOURCE_KEY_NAME, self.config.resources_server.name)
        if not isinstance(task_source, str) or not task_source:
            raise ValueError("task_source must be a non-empty string when provided")
        # Collation sets task_source to the instance that declares the dataset: usually the agent,
        # sometimes the Resources Server, and possibly this Environment Server.
        bound = (self.config.resources_server.name, self.config.agent_server.name, self.config.name)
        if task_source not in bound:
            raise ValueError(
                f"Row task_source {task_source!r} names none of this Environment Server's instances: {list(bound)}"
            )
        agent_ref = row.get(AGENT_REF_KEY_NAME)
        if agent_ref is not None and (
            not isinstance(agent_ref, dict) or agent_ref.get("name") != self.config.agent_server.name
        ):
            row_agent = agent_ref.get("name") if isinstance(agent_ref, dict) else agent_ref
            raise ValueError(
                f"Row agent_ref {row_agent!r} does not match configured agent server {self.config.agent_server.name!r}"
            )
        attempt = row.get(ATTEMPT_INDEX_KEY_NAME, 0)
        if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
            raise ValueError(f"Invalid episode attempt: {attempt!r}")
        # Decode the identity the way the agent does.
        # An explicit id may carry the attempt suffix itself, as a restored attempt does.
        capture_key = maybe_rollout_id_from_run_body(row) or (
            f"{row[TASK_INDEX_KEY_NAME]}-{row[ROLLOUT_INDEX_KEY_NAME]}"
        )
        group = row.get("_ng_group_id")
        group_attempt = row.get("_ng_group_attempt", 0)
        return _FlatRequest(
            verifier_group=(group, group_attempt)
            if isinstance(group, str) and group and type(group_attempt) is int and group_attempt >= 0
            else None,
            episode_id=EpisodeId.from_capture_key(capture_key),
            task=materialize_task(row, taskset=task_source),
            model_sampling=model_sampling_from_run_body(row),
            skip_token_capture=skips_token_capture(row),
        )

    def _verify_body(self, request: SingleAgentTurnRequest, agent_response: NeMoGymResponse) -> dict[str, Any]:
        body = super()._verify_body(request, agent_response)
        if not self.config.forward_verifier_group:
            if "_ng_group_id" not in body and "_ng_group_attempt" not in body:
                return body
            # Other verifiers may use task-supplied cohort coordinates. In STEM these keys grant
            # permission to share a sampled judge call, which belongs to the collecting caller.
            resource = self.server_client.global_config_dict.get(self.config.resources_server.name) or {}
            if "stem_judge" not in (resource.get("resources_servers") or {}):
                return body
        body.pop("_ng_group_id", None)
        body.pop("_ng_group_attempt", None)
        if (
            self.config.forward_verifier_group
            and isinstance(request, _FlatRequest)
            and request.verifier_group is not None
        ):
            body["_ng_group_id"], body["_ng_group_attempt"] = request.verifier_group
        return body

    def _legacy_result(self, response: SingleAgentTurnResponse) -> dict[str, Any]:
        agent_ref = {"name": self.config.agent_server.name}
        if response.failure is not None:
            failure = {
                "_ng_failure_class": response.failure.failure_kind or ENVIRONMENT_SERVER_FAILED,
                "_ng_failure_kind": response.failure.failure_kind,
                "_ng_failure_terminal": response.failure.terminal,
                "_ng_failure_message": response.failure.failure_reason,
                "_ng_failure_stage": response.failure.stage,
                "agent_ref": agent_ref,
            }
            if response.failure.partial_response is not None:
                failure["_ng_failure_partial_response"] = response.failure.partial_response.model_dump(mode="json")
            if response.failure.agent_observations is not None:
                failure[NG_AGENT_OBSERVATIONS_KEY] = response.failure.agent_observations.model_dump(mode="json")
            if response.failure.trajectory is not None:
                failure[NG_TRAJECTORY_KEY] = response.failure.trajectory.model_dump(mode="json")
            if response.failure.verifier_invocations is not None:
                failure[NG_VERIFIER_INVOCATIONS_KEY] = [
                    invocation.model_dump(mode="json") for invocation in response.failure.verifier_invocations
                ]
            # The flat reply keeps the typed reply's events, omission flag and selected failure.
            if response.failure_report is not None:
                FailureReportRow.merged_into(failure, response.failure_report)
            return failure
        if response.result is None:
            raise ValueError("Successful episode response has no result")
        result = response.result.model_dump(mode="json")
        if result.get(NG_AGENT_OBSERVATIONS_KEY) is None:
            result.pop(NG_AGENT_OBSERVATIONS_KEY, None)
        result["agent_ref"] = agent_ref
        if response.failure_report is not None:
            FailureReportRow.merged_into(result, response.failure_report)
        return result


if __name__ == "__main__":
    SingleAgentTurnLegacyEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SingleAgentTurnLegacyEnvironmentServer.run_webserver()  # noqa: F401
