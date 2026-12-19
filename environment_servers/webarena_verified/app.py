# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one resettable BrowserGym site stack through its pinned external CLI."""

import asyncio
import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, PositiveFloat

from environment_servers.webarena_verified.protocol import (
    GRADER_VERSION,
    RUNNERS,
    TASKSET,
    episode_stop,
    grade,
)
from nemo_gym.client.server_client import apply_rollout_prefix
from nemo_gym.config import AgentServerRef, AggregateMetrics, AggregateMetricsRequest, ModelServerRef
from nemo_gym.core import BaseEpisodeRequest, BaseEpisodeResponse
from nemo_gym.core.failure_kinds import AGENT_RUN_ERROR, PROVIDER_SETUP_FAILED, VERIFIER_ERROR
from nemo_gym.metrics import compute_aggregate_metrics
from nemo_gym.models.token_capture.config import token_capture_enabled_for_agent
from nemo_gym.server_runtime import (
    BaseEnvironmentServer,
    BaseEnvironmentServerConfig,
    CleanupContext,
    handled_episode_failure,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class Config(BaseEnvironmentServerConfig):
    agent_server: AgentServerRef
    model_server: ModelServerRef
    harness_revision: str | None = None
    harness_root: Path
    browser_python: Path
    grader: Path
    site_config: Path
    actor_dir: Path
    evidence_dir: Path
    # Reset and interaction share a mutable site until Chromium closes.
    num_workers: Literal[1] = 1
    max_concurrent_episodes: Literal[1] = 1
    default_episode_timeout_seconds: PositiveFloat = 2700


class BrowserTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    site: Literal["shopping_admin", "gitlab", "reddit"]


class Result(BaseModel):
    reward: float
    stop_reason: str
    evidence_dir: str


Request = BaseEpisodeRequest[BrowserTask]
Response = BaseEpisodeResponse[Result]


def check_runtime(config: Config) -> None:
    if not config.harness_revision or len(config.harness_revision) != 40:
        raise ValueError("Set WAV_HARNESS_REVISION to the full commit ID of the selected browser runner")
    repo = ["git", "-C", str(config.harness_root)]
    rev = subprocess.check_output([*repo, "rev-parse", "HEAD"], text=True, timeout=15).strip()
    changes = subprocess.check_output([*repo, "status", "--porcelain"], text=True, timeout=15)
    if rev != config.harness_revision or changes:
        raise ValueError(f"Use a clean BrowserGym harness at {config.harness_revision}")
    version = subprocess.check_output([config.grader, "--version"], text=True, timeout=30).strip()
    if version != f"webarena-verified {GRADER_VERSION}":
        raise ValueError(f"Expected webarena-verified {GRADER_VERSION}")


async def execute(
    command: list[str | Path], log: Path, cleanup: CleanupContext, *, env: dict[str, str] | None = None
) -> None:
    # Chromium and Playwright are children of the runner. Reap the entire group on a deadline or disconnect.
    with log.open("xb") as stream:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=stream, stderr=stream, env=env, start_new_session=True
        )

        async def stop() -> None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()

        handle = cleanup.register_cleanup(log.stem, stop)
        try:
            code = await process.wait()
        finally:
            await handle.close()
    if code:
        raise RuntimeError(f"{log.stem} exited {code} (see {log.name})")


class WebArenaVerifiedEnvironmentServer(BaseEnvironmentServer[Request, Response]):
    config: Config
    request_model = Request
    response_model = Response
    applies_model_sampling = True

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        check_runtime(self.config)
        self.config.evidence_dir.mkdir(parents=True, exist_ok=True)

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        return compute_aggregate_metrics(body.verify_responses)

    async def run(self, request: Request, cleanup: CleanupContext) -> Response:
        task = request.task
        site = task.task_input.site
        key = task.task_id.task_id
        if task.task_id.taskset != TASKSET or not key.isascii() or not key.isdecimal():
            raise handled_episode_failure(
                boundary="environment",
                stage="seed",
                operation="task.resolve",
                terminal=True,
                failure_kind=PROVIDER_SETUP_FAILED,
                failure_reason="Expected an official WebArena-Verified task ID",
            )

        config = self.config
        attempt = config.evidence_dir / request.episode_id.capture_key
        folder = attempt / key
        stage, kind = "seed", PROVIDER_SETUP_FAILED
        try:
            # A duplicate physical attempt may never reset a site or overwrite its evidence.
            attempt.mkdir(mode=0o700)
            tasks = attempt / "input.json"
            # In 1.2.3 --task-ids bypasses the official site and task-type filters.
            # Filter first, then select the one single-site input for this runner.
            await execute(
                [
                    config.grader,
                    "agent-input-get",
                    "--config",
                    config.site_config,
                    "--sites",
                    site,
                    "--output",
                    tasks,
                    *(["--task-type", "mutate"] if site == "shopping_admin" else []),
                ],
                attempt / "input.log",
                cleanup,
            )
            selected = [
                row
                for row in json.loads(tasks.read_bytes())
                if str(row["task_id"]) == key and row["sites"] == [site] and len(row["start_urls"]) == 1
            ]
            if len(selected) != 1:
                raise ValueError("Task ID is outside the configured single-site population")
            # The CLI can exit successfully with an unresolved URL when a deployment is misconfigured.
            origin = urlsplit(selected[0]["start_urls"][0])
            if origin.scheme != "http" or not origin.hostname:
                raise ValueError("Expected a rendered HTTP start URL for the assigned site")
            tasks.write_text(json.dumps(selected))
            stage, kind = "agent", AGENT_RUN_ERROR
            endpoint = apply_rollout_prefix(
                self.server_client._resolve_base_url(config.model_server.name),
                request.episode_id.capture_key,
                model_sampling=self.model_sampling_segment(request, trained=True),
                token_capture=not request.skip_token_capture
                and token_capture_enabled_for_agent(self.server_client.global_config_dict, config.agent_server.name),
            )
            runner = config.harness_root / "eval" / f"run_webarena_{RUNNERS[site]}.py"
            await execute(
                [
                    config.browser_python,
                    runner,
                    tasks,
                    attempt,
                    "--config",
                    config.site_config,
                    "--actor",
                    config.actor_dir / f"{site}.json",
                    "--endpoint",
                    f"{endpoint}/v1",
                    "--whole-page",
                    "--full-forms",
                    "--setup-v3",
                ],
                attempt / "browser.log",
                cleanup,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(str(config.harness_root / p) for p in ("src", "eval")),
                },
            )
            stop = await asyncio.to_thread(episode_stop, folder)
            reward = 0.0
            if stop == "terminated":
                stage, kind = "verification", VERIFIER_ERROR
                await execute(
                    [
                        config.grader,
                        "eval-tasks",
                        "--config",
                        config.site_config,
                        "--output-dir",
                        attempt,
                        "--task-ids",
                        key,
                    ],
                    attempt / "grader.log",
                    cleanup,
                )
                reward = await asyncio.to_thread(grade, folder, int(key), site)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as error:
            # Browser/HTTP logs can contain credentials. Return the artifact location and bounded diagnostics.
            raise handled_episode_failure(
                boundary="environment",
                stage=stage,
                operation=f"webarena_verified.{stage}",
                terminal=True,
                failure_kind=kind,
                failure_reason=f"WebArena-Verified {stage} failed ({type(error).__name__}); inspect {attempt}",
            ) from error
        return Response(
            episode_id=request.episode_id,
            task_id=task.task_id,
            result=Result(reward=reward, stop_reason=stop, evidence_dir=str(folder)),
        )


if __name__ == "__main__":
    WebArenaVerifiedEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = WebArenaVerifiedEnvironmentServer.run_webserver()
