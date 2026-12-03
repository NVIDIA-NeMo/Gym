# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SaaS v1.1 evaluation and GRPO with the OpenCode + browser-use MCP agent.

The episode/capture adapter is NVIDIA first-party code first committed with
this integration. The scoring implementation derives from the NVIDIA SaaS
pipeline (Apache-2.0), https://gitlab-master.nvidia.com/pritamb/saas-bench at
9b8b72b0c8950a9eb5ca50a7d75f26e072c56130,
saas_bench/v5_exploration_guided/llm_verifier.py.
"""

import asyncio
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from benchmarks.saas_bench_v11.profiles import actor_profile
from nemo_gym.agents import AgentSessionConflictError
from nemo_gym.core import JUDGE_FAILED, OutcomeAction, maybe_rollout_id_from_run_body, model_sampling_from_run_body
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.saas_bench_agent.app import SaasBenchAgent, SaasBenchConfig
from responses_api_agents.saas_bench_agent.runtime import configure_cache
from responses_api_agents.saas_bench_agent.v11_runtime import (
    DEFAULT_RUNTIME,
    PUBLIC_HARNESS,
    PUBLIC_VERSION,
    check_bundle,
)


class SaasV11Config(SaasBenchConfig):
    """Select OpenCode + browser-use MCP agent profiles and evaluation or GRPO rewards."""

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
    llm_rubric_manifest: str | None = None
    llm_judge_config_path: str | None = None
    llm_judge_secret_file: str | None = None
    environment_backend: Literal["enroot", "opensandbox"] = "enroot"
    opensandbox_secret_file: str | None = None
    opensandbox_rpc_dir: str = "/tmp"
    opensandbox_shared_storage: dict[str, JsonValue] = Field(default_factory=dict)
    opensandbox_ready_timeout_s: int = Field(default=300, gt=0)
    opensandbox_tls_verify: bool = True
    opensandbox_cpu: float = Field(default=2, gt=0)
    opensandbox_memory_mib: int = Field(default=8192, gt=0)
    opensandbox_disk_gib: int = Field(default=24, gt=0)
    opensandbox_controller_python: str | None = None

    @model_validator(mode="after")
    def profile_and_reward_contract(self):
        if self.environment_backend == "opensandbox" and not self.opensandbox_secret_file:
            raise ValueError("OpenSandbox requires an external credential file; never put credentials in YAML")
        profile = actor_profile(profile=self.token_profile, purpose=self.purpose)
        for name in ["context_tokens", "output_tokens"]:
            expected = getattr(profile, name)
            if name in self.model_fields_set and getattr(self, name) != expected:
                raise ValueError(f"{name} differs from the named actor profile")
            setattr(self, name, expected)
        if self.purpose == "grpo" and not all(
            [self.training_capture_root, self.llm_rubric_manifest, self.llm_judge_config_path]
        ):
            raise ValueError("GRPO requires capture storage, a frozen rubric manifest and a judge configuration")
        return self


class SaasV11Agent(SaasBenchAgent):
    """Reuse the qualified flat-row lifecycle; select verification after actor completion."""

    config: SaasV11Config

    def _prepare_runtime(self) -> None:
        if self._prepared:
            return
        configure_cache(self.config.cache_root)
        root = Path(self.config.source_root).resolve(strict=True)
        admission = check_bundle(root)
        if self.config.environment_backend == "opensandbox":
            if admission.get("environment_backend") != "opensandbox":
                raise ValueError("OpenSandbox requires a freshly prepared OCI bundle")
        elif admission.get("environment_backend") == "opensandbox" or not Path(self.config.app_images_dir).samefile(
            admission["image_dir"]
        ):
            raise ValueError("Configured app images differ from the admitted v1.1 bundle")
        self.config.source_root = str(root)
        if not shutil.which(self.config.command):
            raise ValueError("Install the pinned OpenCode 1.17.11 executable before episode admission")
        if self.config.purpose == "evaluation" and not (
            os.environ.get("LLM_BASE_URL") or os.environ.get("MINDRA_BASE_URL")
        ):
            raise ValueError("Configure the native verifier's judge endpoint before evaluation")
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

    async def _stop_recorded_apps(self, output: Path, env: dict[str, str]) -> None:
        if self.config.environment_backend != "opensandbox":
            return await super()._stop_recorded_apps(output, env)
        settings = output / "sandbox-settings.json"
        if not settings.is_file():
            return
        process = await asyncio.create_subprocess_exec(
            self.config.opensandbox_controller_python or sys.executable,
            "-m",
            "responses_api_agents.saas_bench_agent.sandbox_cleanup",
            str(settings),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=150)
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        (output / "sandbox-parent-cleanup.log").write_bytes(stdout + stderr)
        if process.returncode:
            raise RuntimeError("OpenSandbox cleanup failed; inspect the retained sandbox state")

    def _worker_config(self, config: dict) -> dict:
        result = dict(config)
        if self.config.environment_backend == "opensandbox":
            result["opensandbox_controller_python"] = self.config.opensandbox_controller_python or sys.executable
            names = {
                "PATH",
                "LD_LIBRARY_PATH",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
                "REQUESTS_CA_BUNDLE",
                "LANG",
                "LC_ALL",
                "TMPDIR",
                "PYTHONDONTWRITEBYTECODE",
                "UV_CACHE_DIR",
                "SLURM_JOB_ID",
                "SLURM_JOB_ACCOUNT",
                "SLURM_JOB_USER",
                "SLURM_JOB_NAME",
            }
            result["opensandbox_controller_environment"] = {
                key: value for key, value in os.environ.items() if key in names or key.startswith("XDG_")
            }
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
        result = dict(env)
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
        if self.config.environment_backend == "opensandbox":
            result["SAAS_NRT_ENROOT"] = "0"
            for key in [
                "OPENSANDBOX_API_KEY",
                "SAAS_OPENSANDBOX_SETTINGS",
                "SAAS_ENROOT_IMAGE_DIR",
                "SAAS_ENROOT_RUNTIME_DIR",
                "SAAS_ENROOT_PLATFORM_ROOT",
                "SAAS_STATIC_SHELL",
                "SAAS_ELABEL_HYBRID_STATE",
                "SAAS_ELABEL_DOCKER_BIN",
            ]:
                result.pop(key, None)
        return result

    async def _episode(self, body, output, fingerprint, rollout_id):
        if self.config.purpose == "grpo":
            sampling = model_sampling_from_run_body(body)
            if (
                sampling is None
                or sampling.temperature != 1
                or sampling.top_p != 1
                or sampling.max_output_tokens is None
            ):
                raise ValueError(
                    "Qualified GRPO capture requires framework sampling: temperature=1, top_p=1 and an output cap"
                )
            if sampling.max_output_tokens < self.config.output_tokens:
                raise ValueError("Framework output cap is smaller than the selected actor profile")
            capture = Path(self.config.training_capture_root)
            capture.mkdir(parents=True, exist_ok=True)
            request = {
                "rollout_id": rollout_id,
                "sampling": {
                    "temperature": sampling.temperature,
                    "top_p": sampling.top_p,
                    "max_tokens": sampling.max_output_tokens,
                },
            }
            path = capture / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".request.json")
            try:
                with path.open("x") as stream:
                    json.dump(request, stream)
            except FileExistsError:
                if json.loads(path.read_text()) != request:
                    raise ValueError("Sampling changed during a rollout retry") from None
        result = await super()._episode(body, output, fingerprint, rollout_id)
        if self.config.environment_backend == "opensandbox":
            cleanup = output / "sandbox-cleanup.json"
            receipt = json.loads(cleanup.read_text()) if cleanup.is_file() else {}
            if receipt.get("confirmed") is not True or receipt.get("scope") != "episode_inventory":
                env = dict(os.environ)
                env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
                await self._stop_recorded_apps(output, env)
        if (
            self.config.purpose == "grpo"
            and result.get("status") == "completed"
            and result.get("training_judge_pending")
        ):
            if "llm_judgment" not in result:
                try:
                    result["llm_judgment"] = await asyncio.to_thread(self._judge, body, result, output, rollout_id)
                except Exception as error:
                    # Preserve the completed actor and evidence. A missing or
                    # invalid judgment is never a measured zero reward.
                    result["llm_judgment"] = {
                        "reward": 0.0,
                        "mask_sample": True,
                        "failure_reason": "Judge failed: " + type(error).__name__,
                    }
                temporary = output / "judged-result.tmp"
                temporary.write_text(json.dumps(result, allow_nan=False))
                temporary.replace(output / "result.json")
        return result

    def _judge(self, body, result, output, rollout_id):
        # Load the hosted judge credential after the actor worker has exited.
        # The base agent removes these credentials from each worker environment.
        if self.config.llm_judge_secret_file:
            for line in Path(self.config.llm_judge_secret_file).read_text().splitlines():
                parts = shlex.split(line, comments=True)
                if parts and parts[0] == "export":
                    parts = parts[1:]
                if len(parts) == 1 and parts[0].startswith("NVIDIA_API_KEY="):
                    os.environ["NVIDIA_API_KEY"] = parts[0].split("=", 1)[1]
            if not os.environ.get("NVIDIA_API_KEY"):
                raise ValueError("Private judge credential unavailable")
        from saas_bench.opencode.training import read_calls
        from saas_bench.v5_exploration_guided.common import read, require
        from saas_bench.v5_exploration_guided.llm_verifier import (
            model_journal_evidence,
            score,
        )
        from saas_bench.v5_exploration_guided.models import configuration

        entry = read(self.config.llm_rubric_manifest)[body.verifier_metadata["task_id"]]
        path = Path(entry["path"])
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
            "frozen rubric file changed",
        )
        require(
            body.verifier_metadata["source_sha256"] == entry["source_sha256"],
            "rubric/source task mismatch",
        )
        rubric = read(path)
        require(
            rubric["task"]["id"] == body.verifier_metadata["task_id"],
            "rubric task ID mismatch",
        )
        calls_path = Path(self.config.training_capture_root) / (
            hashlib.sha256(rollout_id.encode()).hexdigest() + ".jsonl"
        )
        evidence, images = model_journal_evidence(
            rubric["task"],
            read_calls(calls_path),
            result["native_trajectory"]
            + [{"type": "browser_use_step", "step": step} for step in result.get("browser_use_trajectory", [])],
            rollout_id,
            output / "llm_judge/images",
            browser_root=output / "browser",
        )
        config = read(self.config.llm_judge_config_path) if self.config.llm_judge_config_path else configuration()
        return score(
            rubric["task"],
            rubric,
            evidence,
            images,
            output / "llm_judge",
            config=config,
        )

    def _response(self, body, result):
        projected = dict(result)
        if self.config.purpose == "grpo" and result.get("training_judge_pending"):
            judgment = result.get("llm_judgment")
            if judgment and not judgment["mask_sample"]:
                projected.update(
                    mask_sample=False,
                    failure_kind=None,
                    verify={
                        "status": "PASS" if judgment["reward"] == 1 else "FAIL",
                        "score": judgment["reward"],
                        "reward_source": "llm_judge",
                    },
                )
        response = super()._response(body, projected)
        response.harness_version = PUBLIC_VERSION
        if self.config.purpose != "grpo" or not result.get("training_judge_pending"):
            return response
        from saas_bench.opencode.training import captured_history, read_calls
        from saas_bench.wrapper.training_capture import select_inner_calls

        rollout_id = maybe_rollout_id_from_run_body(body)
        response.native_metrics = {}
        response.native_diagnostics = {}
        try:
            calls = read_calls(
                Path(self.config.training_capture_root) / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".jsonl")
            )
            calls, terminal = select_inner_calls(calls, result.get("inner_model_witnesses"), rollout_id)
            output = captured_history(calls, rollout_id, terminal)
            envelope = response.response.model_dump(mode="json")
            envelope.update(id=terminal, output=output)
            response.response = type(response.response).model_validate(envelope)
            response.terminal_response_id = terminal
            response.ng_trajectory = {
                "turns": [{"model_calls": [{"response_id": call["response"]["id"]}]} for call in calls]
            }
        except (OSError, ValueError, KeyError, TypeError) as error:
            response.mask_sample = True
            response.reward = 0.0
            response.failure_kind = "saas_bench:training_capture"
            response.failure_reason = str(error)
            response.verify_status = "CAPTURE_ERROR"
            response.failure_outcome_action = OutcomeAction.FAIL
            response.failure_outcome_attribution = "evaluation"
            return response
        judgment = result.get("llm_judgment")
        if not judgment or judgment.get("mask_sample", True):
            response.reward = 0.0
            response.mask_sample = True
            response.verify_status = "JUDGE_ERROR"
            response.failure_kind = JUDGE_FAILED
            response.failure_reason = (judgment or {}).get("failure_reason", "LLM judgment unavailable")
            response.failure_outcome_action = OutcomeAction.FAIL
            response.failure_outcome_attribution = "evaluation"
        else:
            reward = float(judgment["reward"])
            if not 0 <= reward <= 1:
                raise ValueError("LLM reward must be finite and in [0, 1]")
            response.reward = reward
            response.mask_sample = False
            response.verify_status = "JUDGED"
            response.failure_kind = None
            response.failure_reason = None
            response.failure_outcome_action = None
            response.failure_outcome_attribution = None
            response.native_metrics = {"weighted_score": reward, "execution": 1.0}
            response.native_diagnostics = {
                "task_id": body.verifier_metadata["task_id"],
                "source_sha256": body.verifier_metadata["source_sha256"],
                "rollout_id": rollout_id,
                "verifier": {"reward_source": "llm_judge", "judgment": judgment},
                "graded_response_id": terminal,
                "graded_response_sha256": hashlib.sha256(response.response.model_dump_json().encode()).hexdigest(),
            }
        return response


if __name__ == "__main__":
    SaasV11Agent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SaasV11Agent.run_webserver()
