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
"""SaaS v1.1 evaluation and GRPO with the OpenCode + browser-use MCP agent.

The episode/capture adapter is NVIDIA first-party code first committed with
this integration. The scoring implementation derives from the NVIDIA SaaS
pipeline (Apache-2.0), original revision
9b8b72b0c8950a9eb5ca50a7d75f26e072c56130,
saas_bench/v5_exploration_guided/llm_verifier.py. Its public integration is
https://github.com/NVIDIA-NeMo/Gym/tree/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11.
"""

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from benchmarks.saas_bench_v11.profiles import actor_profile
from nemo_gym.agents import AgentSessionConflictError
from responses_api_agents.saas_bench_agent.app import SaasBenchConfig, SaasBenchEpisodeRunner
from responses_api_agents.saas_bench_agent.runtime import configure_cache
from responses_api_agents.saas_bench_agent.v11_runtime import (
    DEFAULT_RUNTIME,
    PUBLIC_HARNESS,
    PUBLIC_VERSION,
    check_bundle,
)


class SaasV11Config(SaasBenchConfig):
    """Select wrapper v2 actor profiles and evaluation or captured-GRPO rewards."""

    harness: Literal["opencode_browser_use_mcp"] = PUBLIC_HARNESS
    benchmark_version: Literal["v1.1"] = "v1.1"
    purpose: Literal["evaluation", "grpo"] = "evaluation"
    token_profile: Literal["teammate", "legacy", "experimental"] = "teammate"
    source_root: str = str(DEFAULT_RUNTIME)
    app_images_dir: str
    enroot_helper_dir: str
    enroot_platform_root: str = "/raid/enroot"
    browser_executable: str | None = None
    browser_libs_dir: str = ""
    playwright_browsers_path: str | None = None
    context_tokens: int = 65536
    output_tokens: int = 4096
    viewport_height: int = 720
    training_capture_root: str | None = None

    @model_validator(mode="after")
    def profile_and_reward_contract(self):
        profile = actor_profile(profile=self.token_profile, purpose=self.purpose)
        for name in ["context_tokens", "output_tokens"]:
            expected = getattr(profile, name)
            if name in self.model_fields_set and getattr(self, name) != expected:
                raise ValueError(f"{name} differs from the named actor profile")
            setattr(self, name, expected)
        if self.purpose == "grpo" and not self.training_capture_root:
            raise ValueError("GRPO requires capture storage")
        return self


class SaasV11WorkerRunner(SaasBenchEpisodeRunner):
    """Pinned worker configuration shared by its session adapter and environment."""

    config: SaasV11Config

    def _prepare_runtime(self) -> None:
        if self._prepared:
            return
        os.environ.update(
            SAAS_NRT_ENROOT="1",
            SAAS_ENROOT_RUNTIME_DIR=self.config.enroot_helper_dir,
            SAAS_ENROOT_PLATFORM_ROOT=self.config.enroot_platform_root,
        )
        configure_cache(self.config.cache_root)
        root = Path(self.config.source_root).resolve(strict=True)
        admission = check_bundle(root)
        if not Path(self.config.app_images_dir).samefile(admission["image_dir"]):
            raise ValueError("Configured app images differ from the admitted v1.1 bundle")
        self.config.source_root = str(root)
        if not shutil.which(self.config.command):
            raise ValueError("Install the pinned OpenCode 1.17.11 executable before episode admission")
        if self.config.purpose == "evaluation" and not all(
            os.environ.get(name, "").strip() for name in ("JUDGE_MODEL", "JUDGE_BASE_URL", "JUDGE_API_KEY")
        ):
            raise ValueError("Set JUDGE_MODEL, JUDGE_BASE_URL and JUDGE_API_KEY for the v1.1 task graders")
        sys.path.insert(0, str(root))
        self._prepared = True

    def _harness_version(self) -> str:
        return PUBLIC_VERSION

    async def _execute(self, body):
        for name, expected in [("benchmark_version", "v1.1"), ("purpose", self.config.purpose)]:
            if body.verifier_metadata.get(name) != expected:
                raise AgentSessionConflictError("Prepared SaaS row differs from configured " + name)
        return await super()._execute(body)

    def _worker_module(self) -> str:
        return "responses_api_agents.saas_bench_agent.v11_worker"

    def _worker_config(self, config: dict) -> dict:
        result = dict(config)
        for name in ["llm_rubric_manifest", "llm_judge_config_path", "llm_judge_secret_file", "training_capture_root"]:
            result.pop(name, None)
        result.update(
            harness="wrapper",
            harness_version="wrapper-2.0.0",
            environment_manifest_path=str(Path(self.config.source_root) / "environment-manifest.json"),
            training_reward_mode="llm_judge" if self.config.purpose == "grpo" else "native",
            opencode_compaction_auto=False,
            opencode_compaction_prune=False,
            model_call_timeout_ms=1800000,
        )
        return result

    def _worker_environment(self, env: dict[str, str]) -> dict[str, str]:
        # Episode workers are independent processes, not ranks in the trainer's MPI job.
        result = {name: value for name, value in env.items() if not name.startswith(("PMI_", "PMIX_"))}
        result["SLURM_MPI_TYPE"] = "none"
        if self.config.purpose == "grpo":
            for name in list(result):
                if re.search(r"(?:^|_)(?:API_KEY|TOKEN|SECRET|PASSWORD)(?:_|$)", name):
                    result.pop(name)
        result.update(
            SAAS_NRT_ENROOT="1",
            SAAS_SKIP_ENV_FILE="1",
            SAAS_ENROOT_RUNTIME_DIR=self.config.enroot_helper_dir,
            SAAS_ENROOT_PLATFORM_ROOT=self.config.enroot_platform_root,
            SAAS_ENROOT_IMAGE_DIR=self.config.app_images_dir,
            SAAS_STATIC_SHELL=str(Path(self.config.enroot_helper_dir) / "usr/bin/busybox"),
            BROWSER_USE_CLOUD_SYNC="false",
            BROWSER_USE_VERSION_CHECK="false",
            ANONYMIZED_TELEMETRY="false",
        )
        if self.config.browser_libs_dir:
            result["LD_LIBRARY_PATH"] = self.config.browser_libs_dir + os.pathsep + result.get("LD_LIBRARY_PATH", "")
        if self.config.playwright_browsers_path:
            result["PLAYWRIGHT_BROWSERS_PATH"] = self.config.playwright_browsers_path
        return result
