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
import re
import sys
from asyncio import Semaphore
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

import ray
from fastapi import Body
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym import PARENT_DIR
from nemo_gym.agents import BaseResponsesAPIAgentConfig
from nemo_gym.client import apply_rollout_prefix
from nemo_gym.config import (
    ModelServerRef,
    get_first_server_config_dict,
    get_global_config_dict,
)
from nemo_gym.core import (
    AGENT_RUN_ERROR,
    FailureBoundary,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    current_rollout_id,
    encode_model_sampling,
    model_sampling_from_run_body,
    observe_scored_despite_failure,
)
from nemo_gym.server_runtime.workspace_trials import WorkspaceTrialServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.harbor_agent.models import HarborRunRequest, HarborVerifyResponse
from responses_api_agents.harbor_agent.utils import HarborAgentUtils


class HarborDatasetSourceConfig(BaseModel):
    local_dataset_path: Optional[str] = None
    dataset_name: Optional[str] = None
    dataset_version: Optional[str] = None
    workdir: Optional[str] = None


class HarborTrialConfig(BaseResponsesAPIAgentConfig):
    agent_name: str | None = Field(default=None, exclude=True)
    concurrency: int

    # CPUs Ray reserves per Harbor job. Jobs are I/O-bound, so a fractional
    # value runs far more of them than Ray's default of 1 CPU/task, which caps
    # concurrency at the driver's CPU count.
    harbor_ray_task_num_cpus: Optional[float] = None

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

    # Keep Docker runtime images between trials (maps to EnvironmentConfig.delete=False).
    harbor_no_delete: bool = True

    # --- Model routing ---
    # NeMo Gym model server reference used to resolve Harbor model base URL.
    model_server: ModelServerRef


class HarborVerifierSetupError(RuntimeError):
    """Harbor could not move the verifier's files to or from the sandbox, so the trial was never measured.

    ``/run`` fails with it instead of returning a reward of 0: the collector then records the rollout as a failed
    ``/run`` (a failures-sidecar row with ``route_failures_to_sidecar``, otherwise the end of the run), so an
    infrastructure failure is not scored as a model failure.
    """


def _find_trial_dir_with_result(job_dir: Path) -> Optional[Path]:
    if not job_dir.exists():
        return None
    for trial_dir in job_dir.iterdir():
        if trial_dir.is_dir() and (trial_dir / "result.json").exists():
            return trial_dir
    return None


async def run_harbor_job(job_config_dict: dict) -> str:
    """Runs a single Harbor Job and returns the *absolute* trial directory path.

    The trial directory contains:
    - result.json: Summary result with reward, agent_result, verifier_result, etc.
    - agent/trajectory.json: Full ATIF trajectory with per-step messages, tool
      calls, observations, and per-token logprobs.

    Harbor writes result.json and trajectory.json to disk even when the trial
    fails (e.g. verifier timeout, reward file not found, OOM).  We recover the
    trial directory after an exception so the caller can still use the partial
    trajectory for training.

    Ray resolves relative dataset and job paths from its original working directory. Return the absolute
    result path so the Environment Server can collect the same trial from its own working directory.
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

    # Find the trial directory from the job output directory. Harbor writes
    # result.json before propagating most exceptions, so we can usually
    # recover the trial even when job.run() raised.
    job_dir = config.jobs_dir / config.job_name
    trial_dir = _find_trial_dir_with_result(job_dir)
    if trial_dir is not None:
        return str(trial_dir.resolve())

    # No trial directory found — re-raise the original error if there was one,
    # otherwise raise FileNotFoundError.
    if job_error is not None:
        raise job_error
    raise FileNotFoundError(f"No trial result found in {job_dir.resolve()}")


_RAY_WORKER_EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _run_harbor_job_sync(job_config_dict: dict) -> str:
    """Synchronous wrapper for run_harbor_job for use in Ray remote.

    Ray workers are long-lived processes. Reusing a single event loop per worker
    avoids cross-loop issues with global async state (e.g., LiteLLM logging worker
    queues) when multiple jobs execute sequentially in the same process.
    """
    global _RAY_WORKER_EVENT_LOOP
    if _RAY_WORKER_EVENT_LOOP is None or _RAY_WORKER_EVENT_LOOP.is_closed():
        _RAY_WORKER_EVENT_LOOP = asyncio.new_event_loop()
        asyncio.set_event_loop(_RAY_WORKER_EVENT_LOOP)
    return _RAY_WORKER_EVENT_LOOP.run_until_complete(run_harbor_job(job_config_dict))


@ray.remote(
    scheduling_strategy="SPREAD",
    runtime_env={
        "py_executable": sys.executable,
    },
)
def runner_ray_remote(runner: Callable, params: dict[str, Any]) -> Any:
    return runner(**params)


class HarborTrialServer(WorkspaceTrialServer[HarborRunRequest]):
    ray_enabled = True
    config: HarborTrialConfig
    sem: Semaphore = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        raise NotImplementedError

    async def run(self, body: HarborRunRequest, capture_tokens: bool = False) -> HarborVerifyResponse:
        async with self.sem:
            global_config_dict = get_global_config_dict()

            policy_model_name = global_config_dict["policy_model_name"]
            base_url = self._resolve_model_base_url(global_config_dict, body, capture_tokens=capture_tokens)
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

            try:
                params = dict(
                    job_config_dict=job_config_dict,
                )
                runner = runner_ray_remote
                if self.config.harbor_ray_task_num_cpus is not None:
                    runner = runner_ray_remote.options(num_cpus=self.config.harbor_ray_task_num_cpus)
                future = runner.remote(_run_harbor_job_sync, params)
                # Await the ObjectRef directly; to_thread(ray.get, ...) would pin
                # one executor thread per in-flight trial, so completed trials
                # would queue behind long-running ones.
                trial_dir_path = await future
                trial_dir = Path(trial_dir_path)

                def _read_trial_files():
                    traj_path = trial_dir / "agent" / "trajectory.json"
                    flags_path = trial_dir / "agent" / "agent_error_flags.json"
                    return (
                        json.loads((trial_dir / "result.json").read_text()),
                        json.loads(traj_path.read_text()) if traj_path.exists() else None,
                        json.loads(flags_path.read_text()) if flags_path.exists() else {},
                    )

                # Trajectories can be many MB; parse off the event loop.
                trial_result, trajectory, agent_error_flags = await asyncio.to_thread(_read_trial_files)

                # A harness that catches its own crash lets the trial go on to the verifier. The reward is the
                # verifier's, as before; the crash is recorded so the rollout is not mistaken for a clean run.
                agent_run_error = agent_error_flags.get("agent_run_error")
                if agent_run_error and not agent_error_flags.get("context_length_exceeded"):
                    observe_scored_despite_failure(
                        boundary=FailureBoundary.AGENT,
                        failure_kind=AGENT_RUN_ERROR,
                        failure_reason=f"The agent harness crashed and the rollout was scored: {agent_run_error}",
                        stage="agent",
                    )

                # Extract reward from verifier result
                verifier_result = trial_result.get("verifier_result")
                reward = HarborAgentUtils.extract_reward(verifier_result)

                # Convert Harbor outputs to NeMo Gym response items:
                # keep rich trajectory details, then overlay rollout token details when present.
                output_items = HarborAgentUtils.trial_result_to_responses(trial_result, trajectory)

                # Extract the initial instruction from the trajectory as input messages
                input_messages = HarborAgentUtils.extract_input_from_trajectory(trajectory)

                # Populate usage from trajectory final_metrics or agent_result
                usage = HarborAgentUtils.extract_usage(trial_result, trajectory)

            except Exception as e:
                print(f"Error running Harbor job: {e}")
                # The reward stays 0; the rollout is recorded as scored despite the failed Harbor job.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_RUN_ERROR,
                    failure_reason=f"The Harbor job failed and the rollout was scored 0: {type(e).__name__}: {e}",
                    stage="agent",
                )
                trial_result = None
                trajectory = None
                agent_error_flags = {}
                output_items = []
                input_messages = []
                usage = None
                reward = 0.0

            setup_failure = HarborAgentUtils.verifier_setup_failure(trial_result)
            if setup_failure is not None:
                raise HarborVerifierSetupError(f"{instance_id}: {setup_failure}")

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
                agent_timeout_error=int(
                    ((trial_result or {}).get("exception_info") or {}).get("exception_type") == "AgentTimeoutError"
                ),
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
        return (
            PARENT_DIR
            / "responses_api_agents"
            / "harbor_agent"
            / "results"
            / "runs"
            / date_key
            / dataset_key
            / model_key
        )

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

    def _resolve_model_base_url(self, global_config_dict: Any, body: HarborRunRequest, *, capture_tokens: bool) -> str:
        """Resolve the model base URL from the required model_server reference, with this run's URL segments."""
        server_name = self.config.model_server.name
        model_server_config = get_first_server_config_dict(
            global_config_dict,
            server_name,
        )
        base_url = f"http://{model_server_config['host']}:{model_server_config['port']}"
        sampling = model_sampling_from_run_body(body)
        url = apply_rollout_prefix(
            base_url,
            current_rollout_id(),
            token_capture=capture_tokens,
            model_sampling=encode_model_sampling(sampling) if sampling is not None else None,
        )
        return f"{url}/v1"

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
        from harbor.models.job.config import (
            JobConfig,
            LocalDatasetConfig,
            OrchestratorConfig,
            RegistryDatasetConfig,
        )
        from harbor.models.registry import RemoteRegistryInfo
        from harbor.models.trial.config import (
            AgentConfig,
            EnvironmentConfig,
            VerifierConfig,
        )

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

        builtin = None if self.config.harbor_environment_import_path else self.config.harbor_environment_type
        if builtin == "docker" and environment_kwargs.get("keep_containers"):
            raise ValueError("Harbor workspaces must be released after the trial; disable keep_containers")
        # Docker's no-delete keeps its cached images but still takes the Compose project down.
        # GKE only deletes the live pod when asked explicitly.
        delete = builtin == "gke" or not self.config.harbor_no_delete
        environment_config = EnvironmentConfig(
            type=self.config.harbor_environment_type if not self.config.harbor_environment_import_path else None,
            import_path=self.config.harbor_environment_import_path,
            delete=delete,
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

        if has_registry:
            dataset_config = RegistryDatasetConfig(
                registry=RemoteRegistryInfo(),
                name=dataset_source.dataset_name,
                version=dataset_source.dataset_version,
                task_names=[task_name],
            )
        else:
            dataset_config = LocalDatasetConfig(
                path=Path(dataset_source.local_dataset_path),
                task_names=[task_name],
            )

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
            datasets=[dataset_config],
        )

        return job_config.model_dump(mode="json")


if __name__ == "__main__":
    HarborTrialServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = HarborTrialServer.run_webserver()  # noqa: F401
