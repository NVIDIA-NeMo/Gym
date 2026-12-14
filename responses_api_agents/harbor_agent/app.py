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
import json
import os
import re
import sys
import time
from asyncio import Semaphore
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

import ray
from fastapi import Body, FastAPI, Request
from pydantic import BaseModel, ConfigDict

from nemo_gym.base_resources_server import BaseRunRequest, BaseVerifyResponse
from nemo_gym.base_responses_api_agent import BaseResponsesAPIAgentConfig, SimpleResponsesAPIAgent
from nemo_gym.config_types import ModelServerRef
from nemo_gym.global_config import get_first_server_config_dict, get_global_config_dict
from nemo_gym.openai_utils import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_utils import (
    RunDeadlineExceeded,
    is_run_deadline_exceeded,
    run_deadline,
    run_with_deadline,
)
from responses_api_agents.harbor_agent.utils import HarborAgentUtils


# [CUSTOM] Same name as singularity.py's ENVIRONMENT_METRICS_FILENAME; not imported, since that
# module imports harbor at load time and this one imports harbor lazily.
ENVIRONMENT_METRICS_FILENAME = "environment_metrics.json"


class HarborDatasetSourceConfig(BaseModel):
    local_dataset_path: Optional[str] = None
    dataset_name: Optional[str] = None
    dataset_version: Optional[str] = None
    workdir: Optional[str] = None


class HarborAgentConfig(BaseResponsesAPIAgentConfig):
    concurrency: int
    # [CUSTOM-RUN-DEADLINE 2026-12-11] /run answers this long before the client's deadline
    # (nemo_gym.server_utils.run_deadline) with a masked result, so the client never times out
    # while the trial keeps its container and keeps calling the model. None disables it.
    run_deadline_margin_seconds: Optional[float] = 120.0
    # The Ray task running the trial is told to stop this long before /run's own deadline, so
    # that Harbor can stop the container and the task can return first.
    run_deadline_cleanup_seconds: float = 120.0

    # --- Harbor agent settings ---
    # Name of a built-in Harbor agent (e.g. "terminus-2", "claude-code", "aider").
    harbor_agent_name: Optional[str] = "terminus-2"
    # Python import path for a custom agent class (e.g. "my_pkg.my_mod:MyAgent").
    # Overrides harbor_agent_name when set.
    harbor_agent_import_path: Optional[str] = None
    # Extra kwargs forwarded to the Harbor AgentConfig (e.g. collect_rollout_details,
    # model_info). See harbor_agent.yaml for examples.
    harbor_agent_kwargs: Optional[dict[str, Any]] = None

    # --- Dataset routing ---
    # Map of dataset aliases to source definitions. Each alias must define exactly
    # one source:
    # 1) local: {"local_dataset_path": "..."}
    # 2) registry: {"dataset_name": "...", "dataset_version": "..."} (version optional)
    # Requests must provide instance_id in the form "<dataset_alias>::<task_name>".
    harbor_datasets: dict[str, HarborDatasetSourceConfig]

    # --- Environment ---
    # Harbor environment type: "singularity", "docker", "daytona", "modal", etc.
    harbor_environment_type: Optional[str] = "singularity"
    # Python import path for a custom environment class (e.g. "my_pkg.my_mod:MyEnv").
    # Overrides harbor_environment_type when set.
    harbor_environment_import_path: Optional[str] = None
    # Extra kwargs forwarded to the Harbor EnvironmentConfig (e.g.
    # singularity_image_cache_dir, singularity_force_pull).
    harbor_environment_kwargs: Optional[dict[str, Any]] = None

    # --- Timeouts ---
    # Override agent timeout (seconds). Replaces the task's own timeout entirely.
    # Use this to set a fixed timeout for all tasks regardless of task.toml.
    harbor_agent_override_timeout: Optional[int] = None
    # Cap agent timeout (seconds). Uses the task's own timeout but clamps it
    # to this maximum. Respects shorter per-task timeouts unlike harbor_agent_override_timeout.
    harbor_agent_max_timeout: Optional[int] = None
    # Override verifier timeout (seconds). Replaces the task's own verifier timeout.
    harbor_verifier_override_timeout: Optional[int] = None
    # Cap verifier timeout (seconds). Uses the task's own verifier timeout but
    # clamps it to this maximum.
    harbor_verifier_max_timeout: Optional[int] = None
    # Multiplier applied to all Harbor timeouts after override/cap. None = 1.0.
    harbor_timeout_multiplier: Optional[float] = None

    # --- Job output ---
    # Directory where Harbor writes job results and trial artifacts.
    harbor_jobs_dir: str = "jobs"
    # [CUSTOM] Base directory for this agent's own per-rollout result dumps (see
    # _get_results_output_dir below) -- None preserves the original Path.cwd()-relative
    # behavior. Set both this and harbor_jobs_dir to absolute paths in our own
    # harbor_agent.yaml so future runs keep real, inspectable per-rollout verifier
    # output (reward, verifier_result, full trajectory) instead of only ever seeing the
    # aggregate reward number.
    harbor_results_dir: Optional[str] = None

    # --- Model routing ---
    # NeMo Gym model server reference used to resolve Harbor model base URL.
    model_server: ModelServerRef


class HarborRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    instance_id: str


class HarborVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


async def run_harbor_job(job_config_dict: dict) -> str:
    """Runs a single Harbor Job and returns the trial directory path.

    The trial directory contains:
    - result.json: Summary result with reward, agent_result, verifier_result, etc.
    - agent/trajectory.json: Full ATIF trajectory with per-step messages, tool
      calls, observations, and per-token logprobs.

    Harbor writes result.json and trajectory.json to disk even when the trial
    fails (e.g. verifier timeout, reward file not found, OOM).  We recover the
    trial directory after an exception so the caller can still use the partial
    trajectory for training.
    """
    from harbor.job import Job
    from harbor.models.job.config import JobConfig

    config = JobConfig(**job_config_dict)
    job = Job(config)

    job_error = None
    try:
        await job.run()
    except Exception as e:
        job_error = e

    # Find the trial directory from the job output directory.  Harbor writes
    # result.json before propagating most exceptions, so we can usually
    # recover the trial even when job.run() raised.
    job_dir = config.jobs_dir / config.job_name
    if job_dir.exists():
        for trial_dir in job_dir.iterdir():
            if not trial_dir.is_dir():
                continue
            result_path = trial_dir / "result.json"
            if result_path.exists():
                return str(trial_dir)

    # No trial directory found — re-raise the original error if there was one,
    # otherwise raise FileNotFoundError.
    if job_error is not None:
        raise job_error
    raise FileNotFoundError(f"No trial result found in {job_dir}")


_RAY_WORKER_EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None

# [CUSTOM-RUN-DEADLINE 2026-12-14] How long an interrupted job gets to finish stopping (Trial.run's
# container cleanup) before _run_harbor_job_sync gives up waiting for it.
_INTERRUPTED_JOB_DRAIN_SECONDS = 120.0


def _run_harbor_job_sync(job_config_dict: dict, deadline: Optional[float] = None) -> str:
    """Synchronous wrapper for run_harbor_job for use in Ray remote.

    Ray workers are long-lived processes. Reusing a single event loop per worker
    avoids cross-loop issues with global async state (e.g., LiteLLM logging worker
    queues) when multiple jobs execute sequentially in the same process.

    [CUSTOM-RUN-DEADLINE 2026-12-11] With a deadline (epoch seconds), the job is cancelled
    when it passes: Harbor's Trial.run() then stops the container in its `finally`, and
    RunDeadlineExceeded is raised once it has.

    [CUSTOM-RUN-DEADLINE 2026-12-14] A job interrupted from outside is stopped before this
    returns: see _stop_interrupted_job.
    """
    global _RAY_WORKER_EVENT_LOOP
    if _RAY_WORKER_EVENT_LOOP is None or _RAY_WORKER_EVENT_LOOP.is_closed():
        _RAY_WORKER_EVENT_LOOP = asyncio.new_event_loop()
        asyncio.set_event_loop(_RAY_WORKER_EVENT_LOOP)
    loop = _RAY_WORKER_EVENT_LOOP
    job = run_harbor_job(job_config_dict)
    if deadline is not None:
        job = run_with_deadline(job, deadline)
    tasks_before = asyncio.all_tasks(loop)
    task = loop.create_task(job)
    try:
        return loop.run_until_complete(task)
    except Exception:
        raise  # the job itself failed: it has finished
    except BaseException:
        _stop_interrupted_job(loop, task, tasks_before)
        raise


def _stop_interrupted_job(
    loop: asyncio.AbstractEventLoop,
    task: asyncio.Task,
    tasks_before: set[asyncio.Task],
    timeout_s: float = _INTERRUPTED_JOB_DRAIN_SECONDS,
) -> None:
    """[CUSTOM-RUN-DEADLINE 2026-12-14] Cancel what is left of an interrupted job and let it stop.

    The non-force ray.cancel of HarborAgent._run (when the trial outlives the /run deadline)
    raises KeyboardInterrupt in this worker, mostly out of the event loop's own select(). That
    stops run_until_complete but leaves the job pending on the loop, which the worker reuses:
    Trial.run's `finally` (the container cleanup) did not run, and the trial resumed, calling
    the model again, during the next job in this worker (reproduced with Ray 2.54).

    The job's task is cancelled once (not if it is already cancelling, e.g. at the worker
    deadline: a second cancel would cut its cleanup short), then any task it started that is
    still pending, and the loop runs until they have stopped, for at most timeout_s. A task
    still running after that (a stuck cleanup) stays on the loop and resumes with the next job:
    the trial itself has been cancelled by then. Replacing the loop instead would break LiteLLM,
    whose logging queue stays bound to it.
    """

    def drain(tasks: list[asyncio.Task]) -> list[asyncio.Task]:
        while True:
            pending = [t for t in tasks if not t.done()]
            remaining = deadline - time.monotonic()
            if not pending or remaining <= 0:
                return pending
            try:
                loop.run_until_complete(asyncio.wait(pending, timeout=remaining))
            except (KeyboardInterrupt, Exception) as e:  # e.g. another interrupt: keep draining
                print(f"[harbor_agent] Interrupted again while stopping a cancelled job: {e!r}", flush=True)

    deadline = time.monotonic() + timeout_s
    if not task.done() and not task.cancelling():
        task.cancel()
    drain([task])
    leftover = [t for t in asyncio.all_tasks(loop) - tasks_before if t is not task]
    for t in leftover:
        if not t.cancelling():
            t.cancel()
    pending = drain([task, *leftover])
    for t in (task, *leftover):
        if t.done() and not t.cancelled():
            t.exception()  # retrieved: the job ends with the interrupt, re-raised by the caller
    if pending:
        print(
            f"[harbor_agent] WARNING: {len(pending)} task(s) of a cancelled Harbor job still running "
            f"after {timeout_s:.0f}s; they continue with the next job in this worker.",
            flush=True,
        )


@ray.remote(
    scheduling_strategy="SPREAD",
    runtime_env={
        "py_executable": sys.executable,
    },
)
def runner_ray_remote(runner: Callable, params: dict[str, Any]) -> Any:
    return runner(**params)


_PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")


def _container_proxy_env() -> dict[str, str]:
    """[CUSTOM] This server's forward-proxy variables, for the task container only.

    Training exports the proxy into the Gym servers' environment (nemo_rl
    maybe_enable_proxy), but the Ray workers that run the trials inherit the raylet's
    environment, which has none: without this, harbor containers have no internet in
    training (verifier `pip install` of test requirements fails), while they do in a
    rollout run whose Ray workers inherit the proxy.

    SINGULARITYENV_ makes Singularity set the variables inside the container only. The
    Ray worker itself must not get HTTP(S)_PROXY: its httpx client would send the policy
    calls (cluster IPs, which httpx does not match against NO_PROXY CIDR entries) through
    the proxy, which rejects ports other than 80/443.

    With singularity_network_isolation (the default) these variables tell the Singularity
    environment which proxy to relay to: the container gets 127.0.0.1:<forwarder port>
    instead (see SingularityEnvironment._start_isolated_server).

    Returns:
        SINGULARITYENV_<var> for each proxy variable set here; empty without a proxy.
    """
    return {f"SINGULARITYENV_{var}": os.environ[var] for var in _PROXY_ENV_VARS if os.environ.get(var)}


# [CUSTOM-HARBOR-MASK-INFRA 2026-12-10] How the datagen-flash test runner (and its hardened
# copy, _HARDENED_TEST_RUNNER in singularity.py) reports a test requirement it could not
# install, e.g. a pin with no wheel for the image's Python (numpy==1.21.0 on Python 3.12):
# "  Installing: <pkg>", pip's own output, then "Warning: Failed to install <pkg>". All of it
# comes before "Running pytest...", the first line after which the agent's code runs.
_INSTALLING_PREFIX = "  Installing: "
_INSTALL_FAILED_PREFIX = "Warning: Failed to install "
_PYTEST_START_LINE = "Running pytest..."


def _failed_test_requirement(verifier_stdout: str) -> Optional[str]:
    """The test requirement the runner could not install, or None.

    [CUSTOM-HARBOR-MASK-INFRA 2026-12-10] Only the runner's own lines count: the failure line
    must name the package of the "Installing:" line before it, and only the part of the output
    before pytest starts is read, so nothing the agent's code prints during the tests matches.
    """
    installing = None
    for line in verifier_stdout.splitlines():
        if line == _PYTEST_START_LINE:
            break
        if line.startswith(_INSTALLING_PREFIX):
            installing = line[len(_INSTALLING_PREFIX) :]
        elif installing and line == _INSTALL_FAILED_PREFIX + installing:
            return installing
    return None


def _infra_failure_reason(
    trial_result: Optional[dict[str, Any]],
    output_items: list,
    reward: float = 0.0,
    verifier_stdout: Optional[str] = None,
) -> Optional[str]:
    """Why this trial's reward says nothing about the policy, or None if it is a real outcome.

    [CUSTOM-HARBOR-MASK-INFRA 2026-12-10] harbor_agent never set `mask_sample`, so every
    infrastructure failure trained as a genuine reward 0. Worse, a trial with no model output
    and no `mask_sample` makes NeMo-RL's nemo_gym.py raise "NeMo Gym returned a result with no
    generation data", which discards the whole group. With `mask_sample` the sample is
    excluded from the loss and from its group's baseline instead.

    Masked: a job that crashed, a trial with no model output, a trial that failed before the
    agent started (environment build or start, agent setup), and a zero reward after the
    runner could not install a test requirement (see _failed_test_requirement). A passing run
    with that line is kept: the agent may have installed the package itself.

    Not masked: any failure once the agent has run, even one that looks like infrastructure
    (verifier timeout, missing or empty reward file, unparsable verifier output, no verifier
    result). The agent can cause each of these, e.g. a `pip install --user` that shadows a
    test dependency, deleting files the tests need, or code that hangs the tests, and masking
    them would hide its zeros from training.

    Args:
        trial_result: The trial's result.json, or None if the job itself failed.
        output_items: The response items built from the trajectory.
        reward: The verifier's reward.
        verifier_stdout: The verifier's test-stdout.txt, if any.

    Returns:
        A short reason when the sample should be masked, otherwise None.
    """
    if trial_result is None:
        return "the Harbor job failed before writing a trial result"
    if not output_items:
        return "the trial produced no model output"
    if not ((trial_result.get("agent_execution") or {}).get("started_at")):
        exception_type = (trial_result.get("exception_info") or {}).get("exception_type")
        return f"the trial failed before the agent started (exception: {exception_type})"
    if reward <= 0 and verifier_stdout:
        package = _failed_test_requirement(verifier_stdout)
        if package is not None:
            return f"reward 0 after the test requirement {package!r} failed to install"
    return None


class HarborAgent(SimpleResponsesAPIAgent):
    config: HarborAgentConfig
    sem: Semaphore = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        app.post("/v1/responses")(self.responses)
        app.post("/run")(self.run)
        # [CUSTOM] Register the inherited route, as
        # SimpleResponsesAPIAgent.setup_webserver does: ng_collect_rollouts
        # posts every agent's results to /aggregate_metrics after collecting,
        # and fails on a 404. Reporting only: rollouts are unaffected.
        app.post("/aggregate_metrics")(self.aggregate_metrics)
        return app

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        raise NotImplementedError

    async def run(self, body: HarborRunRequest, request: Request = None) -> HarborVerifyResponse:
        """Run one Harbor trial.

        [CUSTOM-RUN-DEADLINE 2026-12-11] The client (rollout_collection) gives up after
        CLIENT_TIMEOUT_SECONDS without telling the server, which used to keep running the trial
        until its own timeouts: holding the container and calling the model, with nothing
        bounding the semaphore wait, the environment setup, or a timeout multiplier (up to
        8,100 s in edge-agenticv3-32node-1e-6). The deadline starts now, before the semaphore:
        the trial's Ray task is stopped run_deadline_cleanup_seconds before it, and if /run is
        still waiting at the deadline the task is cancelled and a masked result returned.
        """
        if self.config.run_deadline_margin_seconds is None:
            return await self._run(body, worker_deadline=None)
        deadline = run_deadline(
            request.headers if request is not None else None, self.config.run_deadline_margin_seconds
        )
        try:
            return await run_with_deadline(
                self._run(body, worker_deadline=deadline - self.config.run_deadline_cleanup_seconds), deadline
            )
        except RunDeadlineExceeded as e:
            mask_reason = f"{e} before the trial stopped"
            print(f"[harbor_agent] Masking {body.instance_id} from training: {mask_reason}", flush=True)
            return self._masked_response(body, mask_reason)

    def _masked_response(self, body: HarborRunRequest, mask_reason: str) -> HarborVerifyResponse:
        """[CUSTOM-RUN-DEADLINE] A result with no output, masked from training."""
        response = HarborAgentUtils.get_default_response_object()
        response["model"] = get_global_config_dict()["policy_model_name"]
        response["output"] = []
        return HarborVerifyResponse(
            responses_create_params=body.responses_create_params,
            reward=0.0,
            response=response,
            instance_id=body.instance_id,
            metadata={},
            mask_sample=True,
            mask_reason=mask_reason,
            run_deadline_exceeded=1,
        )

    async def _run(self, body: HarborRunRequest, worker_deadline: Optional[float]) -> HarborVerifyResponse:
        async with self.sem:
            global_config_dict = get_global_config_dict()

            policy_model_name = global_config_dict["policy_model_name"]
            base_url = self._resolve_model_base_url(global_config_dict)
            run_timestamp = datetime.now(timezone.utc)
            run_id = self._build_run_id(run_timestamp)

            instance_id = body.instance_id
            dataset_alias, task_name = self._parse_instance_id(instance_id)

            output_file_dir = self._get_results_output_dir(policy_model_name, dataset_alias, run_timestamp)
            jobs_dir = self._get_jobs_output_dir(policy_model_name, dataset_alias, run_timestamp)
            job_name = self._build_job_name(run_id)

            responses_create_params = body.responses_create_params.model_dump(
                exclude_unset=True,
                exclude_none=True,
            )

            job_config_dict = self._build_job_config(
                dataset_alias,
                task_name,
                policy_model_name,
                base_url,
                job_name=job_name,
                jobs_dir=jobs_dir,
                responses_create_params=responses_create_params,
            )

            run_deadline_error = None
            try:
                # [CUSTOM-RUN-DEADLINE] No trial at all once the deadline passed in the queue.
                if worker_deadline is not None and time.time() >= worker_deadline:
                    raise RunDeadlineExceeded("the /run deadline passed while waiting for a trial slot")
                params = dict(
                    job_config_dict=job_config_dict,
                    deadline=worker_deadline,
                )
                # options() replaces the decorator's runtime_env: keep py_executable.
                future = runner_ray_remote.options(
                    runtime_env={"py_executable": sys.executable, "env_vars": _container_proxy_env()},
                ).remote(_run_harbor_job_sync, params)
                try:
                    # [CUSTOM-RUN-DEADLINE 2026-12-14] Awaited directly, as Gym's CLAUDE.md asks for
                    # Ray futures. asyncio.to_thread(ray.get) held a default-executor thread for the
                    # whole trial, and there are min(32, cpu + 4) of them against `concurrency`
                    # trials (192 in edge-agenticv4): a finished trial could wait for a thread past
                    # the /run deadline and be masked, its graded reward discarded.
                    trial_dir_path = await future
                except asyncio.CancelledError:
                    # [CUSTOM-RUN-DEADLINE] /run gave up (see run()): the Ray task did not stop
                    # in time. Cancelling the await alone would leave it running.
                    ray.cancel(future)
                    raise
                trial_dir = Path(trial_dir_path)

                # Read the trial result (summary: reward, agent_result, verifier_result)
                with open(trial_dir / "result.json", "r") as f:
                    trial_result = json.load(f)

                # Read the ATIF trajectory (full conversation with per-token logprobs)
                trajectory = None
                trajectory_path = trial_dir / "agent" / "trajectory.json"
                if trajectory_path.exists():
                    with open(trajectory_path, "r") as f:
                        trajectory = json.load(f)

                # Read agent error flags written by the agent
                agent_error_flags = {}
                agent_error_flags_path = trial_dir / "agent" / "agent_error_flags.json"
                if agent_error_flags_path.exists():
                    with open(agent_error_flags_path, "r") as f:
                        agent_error_flags = json.load(f)

                # [CUSTOM] Environment metrics written by SingularityEnvironment.stop() (absent with
                # other environments): processes the memory watchdog killed, agent and verifier.
                environment_metrics = {}
                environment_metrics_path = trial_dir / ENVIRONMENT_METRICS_FILENAME
                if environment_metrics_path.exists():
                    with open(environment_metrics_path, "r") as f:
                        environment_metrics = json.load(f)

                # Extract reward from verifier result
                verifier_result = trial_result.get("verifier_result")
                reward = HarborAgentUtils.extract_reward(verifier_result)

                # [CUSTOM-HARBOR-MASK-INFRA] Read for _infra_failure_reason.
                verifier_stdout = None
                verifier_stdout_path = trial_dir / "verifier" / "test-stdout.txt"
                if verifier_stdout_path.exists():
                    verifier_stdout = verifier_stdout_path.read_text(errors="replace")

                # Convert Harbor outputs to NeMo Gym response items:
                # keep rich trajectory details, then overlay rollout token details when present.
                output_items = HarborAgentUtils.trial_result_to_responses(trial_result, trajectory)

                # Extract the initial instruction from the trajectory as input messages
                input_messages = HarborAgentUtils.extract_input_from_trajectory(trajectory)

                # Populate usage from trajectory final_metrics or agent_result
                usage = HarborAgentUtils.extract_usage(trial_result, trajectory)

            except Exception as e:
                print(f"Error running Harbor job: {e}")
                if is_run_deadline_exceeded(e):
                    run_deadline_error = str(e)
                trial_result = None
                trajectory = None
                agent_error_flags = {}
                environment_metrics = {}
                output_items = []
                input_messages = []
                usage = None
                reward = 0.0
                verifier_stdout = None

            mask_reason = _infra_failure_reason(trial_result, output_items, reward, verifier_stdout)
            if run_deadline_error is not None:
                mask_reason = f"stopped at the /run deadline: {run_deadline_error}"
            if mask_reason is not None:
                print(f"[harbor_agent] Masking {instance_id} from training: {mask_reason}", flush=True)

            response = HarborAgentUtils.get_default_response_object()
            response["model"] = policy_model_name
            response["temperature"] = responses_create_params.get("temperature")
            response["top_p"] = responses_create_params.get("top_p")
            response["output"] = output_items
            if usage:
                response["usage"] = usage

            # Update responses_create_params with the actual input sent to the agent
            updated_params = body.responses_create_params
            if input_messages:
                updated_params = body.responses_create_params.model_copy(update={"input": input_messages})

            verify_response = HarborVerifyResponse(
                responses_create_params=updated_params,
                reward=reward,
                response=response,
                instance_id=instance_id,
                metadata=trial_result if trial_result else {},
                context_length_exceeded_error=int(agent_error_flags.get("context_length_exceeded", False)),
                memory_limit_exceeded_error=int(agent_error_flags.get("memory_limit_exceeded", False)),
                memory_process_kills=int(environment_metrics.get("memory_process_kills", 0)),
                agent_timeout_error=int(
                    ((trial_result or {}).get("exception_info") or {}).get("exception_type") == "AgentTimeoutError"
                ),
                mask_sample=mask_reason is not None,
                mask_reason=mask_reason,
                run_deadline_exceeded=int(run_deadline_error is not None),
            )

            # Save result to disk (folder = run_id, file = task name)
            output_path = output_file_dir / run_id
            output_path.mkdir(parents=True, exist_ok=True)

            safe_instance_id = self._sanitize_path_component(instance_id)
            with open(output_path / f"{safe_instance_id}.json", "w") as f:
                json.dump(verify_response.model_dump(), f, indent=2)

            return verify_response

    def _get_results_output_dir(self, policy_model_name: str, dataset_alias: str, run_timestamp: datetime) -> Path:
        """Build immutable run output directory grouped by date/dataset/model."""
        date_key = run_timestamp.strftime("%Y%m%d")
        dataset_key = self._sanitize_path_component(dataset_alias)
        model_key = self._sanitize_path_component(self._extract_model_name(policy_model_name))
        # [CUSTOM] See harbor_results_dir's own comment -- Path.cwd() alone (the original,
        # still-default behavior when harbor_results_dir is unset) resolves to wherever this
        # actor's Ray worker process happens to have started, which is not reliably shared
        # storage.
        base = Path(self.config.harbor_results_dir) if self.config.harbor_results_dir else Path.cwd() / "results"
        return base / "runs" / date_key / dataset_key / model_key

    def _get_jobs_output_dir(self, policy_model_name: str, dataset_alias: str, run_timestamp: datetime) -> Path:
        """Build Harbor jobs directory grouped by date/dataset/model."""
        date_key = run_timestamp.strftime("%Y%m%d")
        dataset_key = self._sanitize_path_component(dataset_alias)
        model_key = self._sanitize_path_component(self._extract_model_name(policy_model_name))
        return Path(self.config.harbor_jobs_dir) / date_key / dataset_key / model_key

    @staticmethod
    def _parse_instance_id(instance_id: str) -> tuple[str, str]:
        """Parse instance id in the required form: <dataset_alias>::<task_name>."""
        dataset_alias, sep, task_name = instance_id.partition("::")
        dataset_alias = dataset_alias.strip()
        task_name = task_name.strip()
        if not sep or not dataset_alias or not task_name:
            raise ValueError(f"instance_id must be in the form '<dataset_alias>::<task_name>' (got: {instance_id!r})")
        return dataset_alias, task_name

    def _build_run_id(self, run_timestamp: datetime) -> str:
        """Build a compact run id (time + short hash) for immutable file naming."""
        time_key = run_timestamp.strftime("%H%M%S")
        return f"{time_key}_{uuid4().hex[:8]}"

    def _build_job_name(self, run_id: str) -> str:
        """Build a Harbor job name from run id only."""
        return run_id

    @staticmethod
    def _extract_model_name(policy_model_name: str) -> str:
        """Extract the final model name from a full path or HF-style identifier.

        '/lustre/.../nano-v3-sft-...-hf'  -> 'nano-v3-sft-...-hf'
        'Qwen/Qwen3-8B'                   -> 'Qwen3-8B'
        'my-model'                         -> 'my-model'
        """
        return Path(policy_model_name).name or policy_model_name

    def _sanitize_path_component(self, value: str) -> str:
        """Sanitize path components to avoid accidental nested directories."""
        sanitized = value.replace("/", "__").replace("\\", "__").replace(":", "__")
        sanitized = re.sub(r"\s+", "_", sanitized)
        sanitized = sanitized.strip("._")
        return sanitized or "unknown"

    def _resolve_model_base_url(self, global_config_dict: Any) -> str:
        """Resolve model base URL from required model_server reference."""
        server_name = self.config.model_server.name
        model_server_config = get_first_server_config_dict(
            global_config_dict,
            server_name,
        )
        return f"http://{model_server_config['host']}:{model_server_config['port']}/v1"

    def _build_job_config(
        self,
        dataset_alias: str,
        task_name: str,
        model_name: str,
        api_base: str,
        job_name: str,
        jobs_dir: Path,
        responses_create_params: Optional[dict[str, Any]] = None,
    ) -> dict:
        """Build a Harbor JobConfig dict for a single task."""
        from harbor.models.job.config import JobConfig, LocalDatasetConfig, OrchestratorConfig, RegistryDatasetConfig
        from harbor.models.registry import RemoteRegistryInfo
        from harbor.models.task.paths import TaskPaths
        from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, VerifierConfig

        agent_kwargs: dict[str, Any] = {"api_base": api_base}
        if responses_create_params:
            agent_kwargs["responses_create_params"] = responses_create_params
            # Terminus-2 accepts temperature as a top-level kwarg for trajectory metadata.
            if "temperature" in responses_create_params:
                agent_kwargs["temperature"] = responses_create_params["temperature"]
        if self.config.harbor_agent_kwargs:
            agent_kwargs.update(self.config.harbor_agent_kwargs)

        agent_config = AgentConfig(
            name=self.config.harbor_agent_name if not self.config.harbor_agent_import_path else None,
            import_path=self.config.harbor_agent_import_path,
            model_name=model_name,
            override_timeout_sec=(
                float(self.config.harbor_agent_override_timeout)
                if self.config.harbor_agent_override_timeout is not None
                else None
            ),
            max_timeout_sec=(
                float(self.config.harbor_agent_max_timeout)
                if self.config.harbor_agent_max_timeout is not None
                else None
            ),
            kwargs=agent_kwargs,
        )

        dataset_source = self.config.harbor_datasets.get(dataset_alias)
        if dataset_source is None:
            available = ", ".join(sorted(self.config.harbor_datasets.keys()))
            raise ValueError(
                f"Unknown dataset alias in instance_id: {dataset_alias!r}. Available aliases: [{available}]"
            )

        has_local = bool(dataset_source.local_dataset_path)
        has_registry = bool(dataset_source.dataset_name)
        if has_local == has_registry:
            raise ValueError(
                f"Dataset alias {dataset_alias!r} must define exactly one source: "
                "local_dataset_path OR dataset_name[/dataset_version]."
            )

        environment_kwargs = {}
        if self.config.harbor_environment_kwargs:
            environment_kwargs.update(self.config.harbor_environment_kwargs)
        # Dataset alias-level workdir overrides global harbor_environment_kwargs.workdir.
        if dataset_source.workdir is not None:
            environment_kwargs["workdir"] = dataset_source.workdir

        environment_config = EnvironmentConfig(
            type=self.config.harbor_environment_type if not self.config.harbor_environment_import_path else None,
            import_path=self.config.harbor_environment_import_path,
            kwargs=environment_kwargs,
        )

        verifier_config = VerifierConfig(
            override_timeout_sec=(
                float(self.config.harbor_verifier_override_timeout)
                if self.config.harbor_verifier_override_timeout is not None
                else None
            ),
            max_timeout_sec=(
                float(self.config.harbor_verifier_max_timeout)
                if self.config.harbor_verifier_max_timeout is not None
                else None
            ),
        )

        orchestrator_config = OrchestratorConfig(
            n_concurrent_trials=1,
            quiet=True,
        )

        task_configs: list[TaskConfig] = []
        if has_registry:
            dataset_config = RegistryDatasetConfig(
                registry=RemoteRegistryInfo(),
                name=dataset_source.dataset_name,
                version=dataset_source.dataset_version,
                task_names=[task_name],
            )
        else:
            # [CUSTOM] Load the one task by path. A
            # LocalDatasetConfig lists the whole category directory (tens of
            # thousands of entries, four existence checks each) on every
            # rollout to keep one task: heavy on Lustre metadata. Same task
            # and source name as LocalDatasetConfig.get_task_configs builds.
            # An invalid task keeps the dataset path, so harbor still raises
            # its own error inside the job (reward 0), not here (HTTP 500).
            local_path = Path(dataset_source.local_dataset_path)
            task_path = local_path / task_name
            if TaskPaths(task_path).is_valid():
                dataset_config = None
                task_configs = [TaskConfig(path=task_path, source=local_path.expanduser().resolve().name)]
            else:
                dataset_config = LocalDatasetConfig(path=local_path, task_names=[task_name])

        job_config = JobConfig(
            job_name=job_name,
            jobs_dir=jobs_dir,
            timeout_multiplier=(
                self.config.harbor_timeout_multiplier if self.config.harbor_timeout_multiplier is not None else 1.0
            ),
            orchestrator=orchestrator_config,
            environment=environment_config,
            verifier=verifier_config,
            agents=[agent_config],
            datasets=[dataset_config] if dataset_config is not None else [],
            tasks=task_configs,
        )

        return job_config.model_dump(mode="json")


if __name__ == "__main__":
    HarborAgent.run_webserver()
