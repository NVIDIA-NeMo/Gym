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

from pathlib import Path
from uuid import uuid4

from harbor.models.job.config import JobConfig
from pydantic import Field, ValidationInfo, field_validator, model_validator

from nemo_gym.agents import BaseResponsesAPIAgentConfig


GYM_ROOT = Path(__file__).resolve().parents[2]


def resolve_harbor_path(path: Path, *, from_gym_root: bool, deployed: bool = False) -> Path:
    """Resolve paths from cwd by default, with an opt-in root for built-in datasets."""
    if from_gym_root:
        return (GYM_ROOT / path).resolve()
    if deployed:
        return (GYM_ROOT / "responses_api_agents" / "harbor_agent_general" / path).resolve()
    return path.resolve()


class HarborAgentConfig(BaseResponsesAPIAgentConfig):
    agent_name: str | None = Field(default=None, exclude=True)
    harbor_ray_task_num_cpus: float = Field(default=0.25, ge=0)
    # Preserve cwd-based paths and stable resumable jobs for existing callers.
    harbor_resolve_paths_from_gym_root: bool = False
    harbor_unique_job_names: bool = False
    # Passed as a task argument and installed inside the worker process. Do not
    # use Ray runtime_env for secrets: Ray persists runtime_env values in logs.
    harbor_worker_env: dict[str, str] = Field(default_factory=dict)
    harbor_reward_key: str = Field(default="reward", min_length=1)
    job: JobConfig

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_config(cls, value: object) -> object:
        """Keep existing Gym YAMLs usable; new options belong directly in ``job``."""
        if not isinstance(value, dict):
            return value
        # This is a compatibility map, not an allowlist of supported Harbor options.
        legacy_fields = {
            "harbor_jobs_dir": "jobs_dir",
            "harbor_debug": "debug",
            "harbor_max_retries": "retry",
            "harbor_dataset": "datasets",
            "harbor_environment": "environment",
            "harbor_agent": "agents",
            "harbor_verifier": "verifier",
        }
        supplied = value.keys() & legacy_fields.keys()
        if not supplied:
            return value
        if "job" in value:
            raise ValueError("Use job with Harbor's native names, or the legacy harbor_* fields, not both")
        value = value.copy()
        job = {}
        for old_name in supplied:
            setting = value.pop(old_name)
            if old_name in {"harbor_dataset", "harbor_agent"}:
                setting = [setting]
            elif old_name == "harbor_max_retries":
                setting = {"max_retries": setting}
            job[legacy_fields[old_name]] = setting
        value["job"] = job
        return value

    @field_validator("job", mode="before")
    @classmethod
    def single_trial_defaults(cls, value: object) -> object:
        # Preserve Gym's defaults while accepting all fields from the installed Harbor schema.
        defaults = {"n_concurrent_trials": 1, "quiet": True}
        if isinstance(value, JobConfig):
            return value.model_copy(update={k: v for k, v in defaults.items() if k not in value.model_fields_set})
        if isinstance(value, dict):
            return defaults | value
        return value

    @field_validator("job", mode="after")
    @classmethod
    def validate_job(cls, job: JobConfig, info: ValidationInfo) -> JobConfig:
        """Enforce Gym's one-row/one-trial contract without overwriting user settings."""
        if "job_name" in job.model_fields_set:
            raise ValueError("job.job_name is assigned by Gym from the task and rollout indices")
        if job.n_attempts != 1 or job.n_concurrent_trials != 1:
            raise ValueError("job.n_attempts and job.n_concurrent_trials must be 1; Gym schedules rollouts")
        if len(job.datasets) != 1 or len(job.agents) != 1:
            raise ValueError("job must contain exactly one dataset and one agent")
        if job.tasks or job.source_jobs or job.install_only:
            raise ValueError("job.tasks, job.source_jobs and job.install_only conflict with Gym's per-row execution")
        dataset = job.datasets[0]
        if dataset.task_names or dataset.exclude_task_names or dataset.n_tasks is not None:
            raise ValueError(
                "job.datasets task_names, exclude_task_names and n_tasks are controlled by Gym input rows"
            )
        if not job.environment.delete:
            raise ValueError("job.environment.delete must be true so each Gym rollout cleans up its environment")
        job = job.model_copy(deep=True)
        from_gym_root = info.data.get("harbor_resolve_paths_from_gym_root", False)
        job.jobs_dir = resolve_harbor_path(
            job.jobs_dir, from_gym_root=from_gym_root, deployed=bool(info.data.get("agent_name"))
        )
        if from_gym_root and job.datasets[0].path is not None:
            job.datasets[0].path = resolve_harbor_path(job.datasets[0].path, from_gym_root=True)
        if job.jobs_dir.suffix.lower() == ".jsonl":
            job.jobs_dir = job.jobs_dir.parent / "harbor"
        return job

    def build_job_config(self, task_name: str, job_name: str) -> JobConfig:
        job = self.job.model_copy(deep=True)
        if self.harbor_unique_job_names:
            # Isolate repeated requests, including retries, without deleting prior evidence.
            job_name = f"{job_name}-{uuid4().hex}"
        job.job_name = job_name
        job.datasets[0].task_names = [task_name]
        return job
