# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one publisher-built BenchCAD case per Gym episode."""

import logging
from pathlib import Path
from tempfile import mkdtemp
from typing import Literal

from fastapi import Body
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from benchmarks.benchcad_v2_1 import opencode
from benchmarks.benchcad_v2_1.metrics import aggregate
from benchmarks.benchcad_v2_1.release import CASE_ID
from nemo_gym.client import get_server_url, rollout_path_prefix
from nemo_gym.config import AgentServerRef, AggregateMetrics, AggregateMetricsRequest, ModelServerRef
from nemo_gym.core import ENVIRONMENT_SERVER_FAILED, BaseEpisodeRequest, BaseEpisodeResponse, EpisodeFailure
from nemo_gym.server_runtime import BaseEnvironmentServer, BaseEnvironmentServerConfig, CleanupContext
from nemo_gym.trajectory import AgentObservationBundle, TrajectoryRecord
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


LOGGER = logging.getLogger(__name__)


class BenchCADSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkout: Path
    data: Path | None = None
    sandbox_config: Path
    effort: str | None = None
    use_api_meter: bool
    image: str
    verifier_image: str
    meter_image: str


class BenchCADConfig(BaseEnvironmentServerConfig):
    agent_server: AgentServerRef
    model_server: ModelServerRef
    model: str
    settings: BenchCADSettings
    output_path: Path
    repeats: PositiveInt = 1


class CaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    split: Literal["core", "public", "examples"]


class TrialResult(BaseModel):
    task_id: str
    verifier_metadata: dict[str, str]
    verifier_exit_code: int
    responses_create_params: dict[str, object]
    response: dict[str, object] | None
    reward: float = Field(ge=0, le=1)
    benchcad_status: str
    benchcad_track: Literal["opencode"] = "opencode"
    artifacts: str
    evaluation_completed: bool = True
    mask_sample: bool = False
    benchcad_meter: dict[str, object] | None = None
    ng_agent_observations: AgentObservationBundle | None = None
    ng_trajectory: TrajectoryRecord | None = None


class BenchCADRequest(BaseEpisodeRequest[CaseInput]):
    """The prepared case identity and split. Only server configuration supplies paths."""


class BenchCADResponse(BaseEpisodeResponse[TrialResult]):
    """A publisher grade or an ungraded episode failure."""


class BenchCADEnvironmentServer(BaseEnvironmentServer[BenchCADRequest, BenchCADResponse]):
    config: BenchCADConfig
    request_model = BenchCADRequest
    response_model = BenchCADResponse

    async def run(self, request: BenchCADRequest, cleanup: CleanupContext) -> BenchCADResponse:
        """Delegate one isolated trial to the publisher adapter. Gym owns the attempt and its storage."""
        task = request.task.task_id
        case = task.task_id
        if task.taskset != "benchcad_v2_1" or not CASE_ID.fullmatch(case):
            return self.failure_response(
                request, EpisodeFailure(terminal=True, failure_reason="Invalid BenchCAD task")
            )
        split = request.task.task_input.split
        config = self.config
        settings = config.settings
        key = request.episode_id.capture_key
        directory = config.output_path.resolve().with_suffix(".benchcad")
        directory.mkdir(mode=0o700, exist_ok=True, parents=True)
        folder = Path(mkdtemp(prefix=f"{case.replace('/', '-')}-{key}-", dir=directory))
        try:
            trial = await opencode.run(
                checkout=settings.checkout,
                case=case,
                split=split,
                model=config.model,
                effort=settings.effort,
                data=settings.data if split != "examples" else None,
                sandbox_config=settings.sandbox_config,
                model_url=get_server_url(config.model_server.name).rstrip("/") + rollout_path_prefix(key),
                image=settings.image,
                verifier_image=settings.verifier_image,
                use_api_meter=settings.use_api_meter,
                meter_image=settings.meter_image,
                server_client=self.server_client,
                agent_name=config.agent_server.name,
                rollout_id=key,
                output=folder / "opencode",
            )
        except Exception as error:
            LOGGER.exception("BenchCAD trial failed for %s (%s)", case, key)
            return self.failure_response(
                request,
                EpisodeFailure(
                    terminal=False,
                    failure_kind=ENVIRONMENT_SERVER_FAILED,
                    failure_reason=f"BenchCAD {case}: {error}"[:2000],
                ),
            )
        return BenchCADResponse(
            episode_id=request.episode_id,
            task_id=task,
            result=TrialResult(
                task_id=case,
                verifier_metadata={"case": case, "split": split},
                verifier_exit_code=trial["verifier_exit_code"],
                responses_create_params=trial["responses_create_params"],
                response=trial["response"],
                reward=trial["score"],
                benchcad_status=trial["status"],
                artifacts=str(folder),
                benchcad_meter=trial.get("meter"),
                ng_agent_observations=trial.get("agent_observations"),
                ng_trajectory=trial.get("trajectory"),
            ),
        )

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Average repeats within each case and expose the Core metric only for all 100 Core cases."""
        rows = body.verify_responses
        expected = dict.fromkeys((row["task_id"] for row in rows), self.config.repeats)
        metrics = aggregate(rows, expected=expected)
        return AggregateMetrics(
            agent_metrics=metrics,
            key_metrics={k: v for k, v in metrics.items() if k in {"mean/reward", "benchcad/core_mean"}},
        )


if __name__ == "__main__":
    BenchCADEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = BenchCADEnvironmentServer.run_webserver()
