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
"""Environment-owned SWE-Gym trials with the original Docker or Singularity runner."""

import asyncio
import json
import sys
from asyncio import Semaphore
from os import getenv, makedirs
from pathlib import Path
from typing import Any, Callable, Literal, Optional
from uuid import uuid4

import ray
import yaml
from fastapi import HTTPException
from minisweagent.config import builtin_config_dir, get_config_path
from minisweagent.run.extra.swegym_runner import _main as run_swegym

from nemo_gym import PARENT_DIR
from nemo_gym.agents import BaseResponsesAPIAgentConfig
from nemo_gym.client import apply_rollout_prefix
from nemo_gym.config import ModelServerRef, get_first_server_config_dict
from nemo_gym.core import (
    AGENT_RUN_ERROR,
    FailureBoundary,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    current_rollout_id,
    encode_model_sampling,
    observe_scored_despite_failure,
    restore_saved_failure_report,
    with_saved_failure_report,
)
from nemo_gym.server_runtime.workspace_trials import WorkspaceTrialServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.mini_swe_agent.models import MiniSWEAgentRunRequest, MiniSWEAgentVerifyResponse
from responses_api_agents.mini_swe_agent.utils import MiniSWEAgentUtils


class MiniSWETrialConfig(BaseResponsesAPIAgentConfig):
    results_dir: Path = PARENT_DIR / "responses_api_agents/mini_swe_agent/results"
    model_server: ModelServerRef
    concurrency: int
    # Seconds a bash command may run, and the most model calls in one run (0: no limit); both paths.
    step_timeout: int = 600
    step_limit: int = 250
    # /run only: the SWE-Gym pipeline of the NVIDIA mini-swe-agent fork.
    env: Optional[Literal["docker", "singularity"]] = None
    cache_dir_template: Optional[str] = None
    run_golden: bool = False
    eval_timeout: int = 1800
    skip_if_exists: bool = False
    collapse_limit: int = 3


@ray.remote(
    scheduling_strategy="SPREAD",
    runtime_env={
        "py_executable": sys.executable,
    },
)
def runner_ray_remote(runner: Callable, params: dict[str, Any]) -> Any:
    return runner(**params)


class MiniSWEWorkspaces(WorkspaceTrialServer[MiniSWEAgentRunRequest]):
    ray_enabled = True
    config: MiniSWETrialConfig

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._sem = Semaphore(self.config.concurrency)

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        raise HTTPException(422, "SWE-Gym grades whole trials through /run")

    @staticmethod
    def _validate_output_budget(body: NeMoGymResponseCreateParamsNonStreaming) -> None:
        """Refuse a token limit the legacy SWE-Gym fork cannot forward."""
        if body.max_output_tokens is not None:
            raise HTTPException(
                422,
                "mini-SWE legacy /run does not support request max_output_tokens; "
                "use agent sessions for a per-call limit, or configure it on the legacy model endpoint",
            )

    async def run(self, body: MiniSWEAgentRunRequest, capture_tokens: bool = False) -> MiniSWEAgentVerifyResponse:
        if self.config.env is None:
            raise HTTPException(422, "mini-SWE /run requires env (docker or singularity); agent sessions do not")
        self._validate_output_budget(body.responses_create_params)
        async with self._sem:
            model_server_name = self.config.model_server.name
            global_config_dict = self.server_client.global_config_dict

            model_server_config = get_first_server_config_dict(
                global_config_dict,
                model_server_name,
            )

            policy_model_name = global_config_dict["policy_model_name"]

            ##### MINI-SWE-AGENT CONFIG #####
            subset = body.subset
            split = body.split
            workers = 1
            cache_dir_template = self.config.cache_dir_template
            run_golden = self.config.run_golden
            if body.policy_base_url:
                # The caller owns routing (and any per-rollout correlation) for
                # its own endpoint; Gym's URL segments only apply to the built-in
                # model server.
                base_url = body.policy_base_url
            else:
                base_url = f"http://{model_server_config['host']}:{model_server_config['port']}"
                base_url = f"{apply_rollout_prefix(base_url, current_rollout_id(), token_capture=capture_tokens, model_sampling=encode_model_sampling(body.model_sampling) if body.model_sampling is not None else None)}/v1"
            api_key = body.policy_api_key or "dummy_key"
            model_name = f"hosted_vllm/{policy_model_name}"
            step_timeout = self.config.step_timeout
            eval_timeout = self.config.eval_timeout
            env = self.config.env
            step_limit = self.config.step_limit
            collapse_limit = self.config.collapse_limit

            instance_id = body.instance_id
            if not isinstance(instance_id, str) or not instance_id or instance_id in {".", ".."} or "/" in instance_id:
                raise HTTPException(422, "instance_id must be a single filename component")

            mini_swe_config_path = builtin_config_dir / "extra" / "swebench.yaml"
            config = yaml.safe_load(get_config_path(mini_swe_config_path).read_text())

            default_model_kwargs = config["model"]["model_kwargs"]
            temperature = body.responses_create_params.temperature or default_model_kwargs["temperature"]
            top_p = body.responses_create_params.top_p or default_model_kwargs["top_p"]

            root = self.config.results_dir.resolve()
            output_dir = (root / subset / policy_model_name).resolve()
            if output_dir == root or not output_dir.is_relative_to(root):
                raise HTTPException(422, "The result path must stay within the configured results directory")
            output_file_dir = str(output_dir)

            if self.config.skip_if_exists:
                if Path(f"{output_file_dir}/{instance_id}/{instance_id}.json").exists():
                    with open(f"{output_file_dir}/{instance_id}/{instance_id}.json", "r") as f:
                        print(f"Skipping {instance_id} because it already exists")
                        # The events observed when it ran are restored, so a cached crash is still recorded.
                        saved = restore_saved_failure_report(json.loads(f.read()))
                        verify_response = MiniSWEAgentVerifyResponse.model_validate(saved)
                    return verify_response

            if env == "singularity":
                slurm_job_id = getenv("SLURM_JOB_ID", str(uuid4()))
                env_vars = {
                    "SINGULARITY_CACHEDIR": f"/tmp/singularity_cache_${slurm_job_id}_$$",
                    "APPTAINER_CACHEDIR": f"/tmp/apptainer_cache_${slurm_job_id}_$$",
                    "SINGULARITY_TMPDIR": f"/tmp/singularity_tmp_${slurm_job_id}_$$",
                    "APPTAINER_TMPDIR": f"/tmp/apptainer_tmp_${slurm_job_id}_$$",
                }
                for var in [
                    "SINGULARITY_CACHEDIR",
                    "APPTAINER_CACHEDIR",
                    "SINGULARITY_TMPDIR",
                    "APPTAINER_TMPDIR",
                ]:
                    makedirs(env_vars[var], exist_ok=True)

            #### RUN MINI-SWE-AGENT #####
            reseponses_create_params_dict = body.responses_create_params.model_dump()
            try:
                params = dict(
                    subset=subset,
                    split=split,
                    workers=workers,
                    output=output_file_dir,
                    model=model_name,
                    api_key=api_key,
                    base_url=base_url,
                    cache_dir_template=cache_dir_template,
                    env=env,
                    run_golden=run_golden,
                    instance_id=instance_id,
                    # TODO: add this later
                    instance_dict=body.model_dump(exclude={"policy_api_key", "policy_base_url"}),
                    responses_create_params=json.dumps(reseponses_create_params_dict),
                    step_timeout=step_timeout,
                    eval_timeout=eval_timeout,
                    step_limit=step_limit,
                    collapse_limit=collapse_limit,
                )
                future = runner_ray_remote.remote(run_swegym, params)
                result = await asyncio.to_thread(ray.get, future)
                result = result[instance_id]
                messages = result["messages"]
                responses = result["responses"]
                reward = 1.0 if MiniSWEAgentUtils.is_resolved(instance_id, result["eval_report"]) else 0.0

            except Exception as e:
                print(f"Error running swegym: {e}")
                # The reward stays 0; the rollout is recorded as scored despite the failed run.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_RUN_ERROR,
                    failure_reason=f"The swegym run failed and the rollout was scored 0: {type(e).__name__}: {e}",
                    stage="agent",
                )
                result = None
                messages = []
                responses = []
                reward = 0.0

            # The first two messages are the system and user message generated by the harness
            # TODO(sugam): what if the user only provides the system/user message
            body.responses_create_params.input = messages[:2]

            response = MiniSWEAgentUtils.get_default_response_object()
            response["model"] = policy_model_name
            response["temperature"] = temperature
            response["top_p"] = top_p

            # Wrap output messages in responses format
            response["output"] = MiniSWEAgentUtils.chat_cmp_to_responses(messages[2:], responses)

            verify_response = MiniSWEAgentVerifyResponse(
                responses_create_params=body.responses_create_params,
                reward=reward,
                response=response,
                instance_id=instance_id,
                metadata=result.get("eval_report", {}) if result else {},
            )

            output_path = Path(f"{output_file_dir}/{instance_id}")
            output_path.mkdir(parents=True, exist_ok=True)

            cached = output_path / f"{instance_id}.json"
            pending = cached.with_suffix(f".{uuid4().hex}.tmp")
            try:
                pending.write_text(json.dumps(with_saved_failure_report(verify_response.model_dump())))
                pending.replace(cached)
            finally:
                pending.unlink(missing_ok=True)

            return verify_response


if __name__ == "__main__":
    MiniSWEWorkspaces.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = MiniSWEWorkspaces.run_webserver()
