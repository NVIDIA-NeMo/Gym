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
"""Stateless SaaS verification after the harness session has closed."""

import asyncio
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, PrivateAttr, model_validator

from nemo_gym.core import StageOutcomePolicyConfig, current_rollout_id, maybe_rollout_id_from_run_body
from nemo_gym.server_runtime import BaseResourcesServerConfig, SimpleResourcesServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.saas_bench.schemas import SaasVerifyRequest
from responses_api_agents.saas_bench_agent.app import default_outcome_policy
from responses_api_agents.saas_bench_agent.schemas import SaasBenchVerifyResponse
from responses_api_agents.saas_bench_agent.v11_results import SaasV11Results
from responses_api_agents.saas_bench_agent.v11_runtime import DEFAULT_RUNTIME, check_bundle


class SaasResourcesConfig(BaseResourcesServerConfig):
    source_root: str = str(DEFAULT_RUNTIME)
    purpose: Literal["evaluation", "grpo"] = "evaluation"
    harness: Literal["opencode_browser_use_mcp"] = "opencode_browser_use_mcp"
    model_name: str
    output_root: str
    training_capture_root: str | None = None
    llm_rubric_manifest: str | None = None
    llm_judge_config_path: str | None = None
    llm_judge_secret_file: str | None = None
    outcome_policy: StageOutcomePolicyConfig = Field(default_factory=default_outcome_policy)

    @model_validator(mode="after")
    def require_grpo_inputs(self):
        if self.purpose == "grpo" and not all(
            [self.training_capture_root, self.llm_rubric_manifest, self.llm_judge_config_path]
        ):
            raise ValueError(
                "GRPO verification requires capture storage, a frozen rubric manifest and judge configuration"
            )
        return self


class SaasResources(SaasV11Results, SimpleResourcesServer):
    config: SaasResourcesConfig
    checkpoint_mode = "stateless"
    _judgments: dict[str, asyncio.Task] = PrivateAttr(default_factory=dict)
    _prepared: bool = PrivateAttr(default=False)

    def multiple_workers_unsupported_reason(self):
        return "Judge retry serialization is process-local; use one resources server worker"

    def _prepare_runtime(self):
        if not self._prepared:
            root = Path(self.config.source_root).resolve(strict=True)
            check_bundle(root)
            sys.path.insert(0, str(root))
            self._prepared = True

    async def verify(self, body: SaasVerifyRequest) -> SaasBenchVerifyResponse:
        self._prepare_runtime()
        rollout_id = current_rollout_id() or maybe_rollout_id_from_run_body(body)
        body = body.model_copy(update={"capture_rollout_id": rollout_id})
        raw = getattr(body.response, "saas_bench_result", None)
        result = (
            dict(raw)
            if isinstance(raw, dict)
            else {
                "mask_sample": True,
                "artifacts": "",
                "failure_kind": "saas_bench:verifier",
                "error": "Activation returned no SaaS worker evidence",
                "verify": {"status": "ERROR"},
            }
        )
        if self.config.purpose == "grpo" and result.get("training_judge_pending"):
            rollout_id = maybe_rollout_id_from_run_body(body)
            if not rollout_id:
                raise ValueError("SaaS verification requires rollout identity")
            identity = hashlib.sha256(
                json.dumps(
                    {
                        "rollout_id": rollout_id,
                        "task": body.verifier_metadata,
                        "response": body.response.model_dump(mode="json"),
                        "rubrics": hashlib.sha256(Path(self.config.llm_rubric_manifest).read_bytes()).hexdigest(),
                        "judge": hashlib.sha256(Path(self.config.llm_judge_config_path).read_bytes()).hexdigest(),
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            output = Path(self.config.output_root) / "judgments" / identity
            output.mkdir(parents=True, exist_ok=True)
            saved = output / "judgment.json"
            if saved.is_file():
                judgment = json.loads(saved.read_text())
            else:
                if identity not in self._judgments:
                    self._judgments[identity] = asyncio.create_task(
                        asyncio.to_thread(self._judge, body, result, output, rollout_id)
                    )
                task = self._judgments[identity]
                try:
                    judgment = await asyncio.shield(task)
                    if not judgment.get("mask_sample", True):
                        reward = float(judgment["reward"])
                        if not 0 <= reward <= 1:
                            raise ValueError("Judge reward must be finite and in [0, 1]")
                        temporary = output / "judgment.tmp"
                        temporary.write_text(json.dumps(judgment, allow_nan=False))
                        temporary.replace(saved)
                except Exception as error:
                    judgment = {
                        "reward": 0.0,
                        "mask_sample": True,
                        "failure_reason": "Judge failed: " + type(error).__name__,
                    }
                finally:
                    if task.done():
                        self._judgments.pop(identity, None)
            result["llm_judgment"] = judgment
        return self._response(body, result)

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
        episode = Path(self.config.output_root) / hashlib.sha256(rollout_id.encode()).hexdigest()
        require(Path(result["artifacts"]).resolve() == episode.resolve(), "worker artifacts/rollout mismatch")
        evidence, images = model_journal_evidence(
            rubric["task"],
            read_calls(calls_path),
            result["native_trajectory"]
            + [{"type": "browser_use_step", "step": step} for step in result.get("browser_use_trajectory", [])],
            rollout_id,
            output / "llm_judge/images",
            browser_root=episode / "browser",
        )
        config = read(self.config.llm_judge_config_path)
        return score(
            rubric["task"],
            rubric,
            evidence,
            images,
            output / "llm_judge",
            config=config,
        )


def _fixture_server() -> SaasResources:
    from resources_servers.saas_bench.tests.fixture_support import fixture_server

    return fixture_server()


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=SaasVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    SaasResources.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SaasResources.run_webserver()
