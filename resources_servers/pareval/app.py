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
#
# patch_prompt follows patch_prompt in drivers/cpp/cpp_driver_wrapper.py from
# https://github.com/parallelcodefoundry/ParEval, revision 9e2a9afafa2c9686fdd3310defde0f9a8c3731c1, MIT license.
# See benchmarks/pareval/third-party-notices.md.

"""ParEval CPU benchmark: write the body of a parallel C++ function, graded by building and running it.

The reply's function body is appended to the task's prompt (ParEval's ``generated-code.hpp``) and built with
ParEval's own model and benchmark drivers in a fresh OpenSandbox sandbox, which then runs it at every configured
thread or rank count. Reward is 1.0 when it builds and every run exits 0 and prints ``Validation: PASS``, and 0.0
otherwise. A sandbox or runner failure is not the model's: the sample is masked, after
``inconclusive_verification_retries`` fresh sandboxes.

The server fails closed: it starts only with a single OpenSandbox provider block that connects over HTTPS with
certificate verification, on a deployment whose provider can apply the ``no_network`` rule. The provider itself
writes the sandbox network policy from that rule.
"""

import asyncio
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI
from pydantic import BaseModel, Field, PositiveInt, PrivateAttr

from nemo_gym.config import get_global_config_dict
from nemo_gym.metrics import compute_pass_majority_metrics
from nemo_gym.sandbox import (
    SupportsSandboxNetworkRules,
    get_provider_class,
    provider_capabilities,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import (
    RUNNER_FILE,
    SandboxVerificationConfig,
    SandboxVerificationError,
    run_verification_sandbox,
)


LOG = logging.getLogger(__name__)
RUNNER = Path(__file__).parent / "sandbox" / RUNNER_FILE
# Model-written code is compiled and run only in an OpenSandbox sandbox, never on the host.
SANDBOX_PROVIDER = "opensandbox"
# Submissions need no egress at all.
NETWORK_RULE = "no_network"
WORK_DIR = "/tmp/pareval"

ParallelismModel = Literal["serial", "omp", "mpi", "mpi+omp", "kokkos"]
_REASONING_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
_REASONING_END = re.compile(r"</think(?:ing)?>", re.I)
_FENCED_BLOCK = re.compile(r"```[A-Za-z0-9+_-]*[ \t]*\n(.*?)```", re.S)
_FUNCTION_NAME = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")


class PareValConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    # A top-level sandbox block such as `sandbox` from nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml,
    # or an inline {opensandbox: {...}} mapping. Anything else is refused at startup (see grading_provider_options).
    sandbox_provider: str | dict[str, Any] = "sandbox"
    # Its provider_options must not carry a network_policy: the provider writes it from NETWORK_RULE.
    sandbox_config: SandboxVerificationConfig = Field(default_factory=SandboxVerificationConfig)
    build_timeout_s: PositiveInt = 300
    run_timeout_s: PositiveInt = 300
    # Beyond the build and run timeouts, for the runner itself. Exceeding it masks the sample.
    exec_grace_s: PositiveInt = 120
    max_concurrent_sandboxes: PositiveInt = 32
    inconclusive_verification_retries: int = Field(default=2, ge=0, le=10)
    # Run configurations per model, all of which must pass: ParEval's launch configurations, cut to fit 8 CPUs.
    omp_threads: list[PositiveInt] = Field(default=[1, 4, 8], min_length=1)
    mpi_ranks: list[PositiveInt] = Field(default=[1, 2, 4], min_length=1)
    mpi_omp: list[tuple[PositiveInt, PositiveInt]] = Field(default=[(1, 8), (2, 4)], min_length=1)
    kokkos_threads: list[PositiveInt] = Field(default=[1, 8], min_length=1)


class PareValTask(BaseModel):
    """One ParEval prompt, as ``benchmarks/pareval/prepare.py`` writes it."""

    task_id: str
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    problem_type: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    parallelism_model: ParallelismModel
    function_name: str
    prompt: str
    problem_size: str = Field(pattern=r"^[0-9()<>*+ ]+$")


class PareValVerifyRequest(BaseVerifyRequest):
    verifier_metadata: PareValTask


class PareValRun(BaseModel):
    config: str
    returncode: int
    # The last Validation line of the run's output, or None when it printed none.
    valid: bool | None
    time_s: float


class PareValRunnerResult(BaseModel):
    build_returncode: int
    build_log_tail: str
    runs: list[PareValRun]
    run_log_tail: str


class PareValVerifyResponse(BaseVerifyResponse):
    verifier_metadata: PareValTask
    evaluation_completed: bool = True
    outcome: Literal["passed", "no_code", "build_failed", "run_failed"] | None = None
    extracted_code: str | None = None
    build_returncode: int | None = None
    build_log_tail: str | None = None
    runs: list[PareValRun] | None = None
    run_log_tail: str | None = None


def patch_prompt(prompt: str) -> str:
    """ParEval's ``patch_prompt``: ``NO_INLINE`` after the return type on the prompt's last line, the signature."""
    lines = prompt.split("\n")
    parts = lines[-1].split(" ")
    parts.insert(1, "NO_INLINE")
    return "\n".join(lines[:-1] + [" ".join(parts)])


def grading_provider_options(provider: Mapping[str, Any], provider_options: Mapping[str, Any]) -> dict[str, Any]:
    """The sandbox ``provider_options`` grading uses: ``provider_options`` with ``NETWORK_RULE`` applied by the provider.

    ``provider`` is the resolved ``{provider_name: config}`` mapping. Refuses, so no submission is ever built, a
    mapping that is not exactly one OpenSandbox block, a connection that is not HTTPS with ``tls_verify: true``, a
    deployment whose provider does not declare it can apply ``no_network`` (OpenSandbox does only with
    ``networking.enforces_network_policy: true``, an operator's statement that egress is enforced), and a
    ``network_policy`` already in ``provider_options``, which would compete with the rule.

    Raises:
        ValueError: For any of these, naming the setting to change.
    """
    if list(provider) != [SANDBOX_PROVIDER] or not isinstance(provider[SANDBOX_PROVIDER], Mapping):
        raise ValueError(
            f"pareval compiles and runs model-written code only in {SANDBOX_PROVIDER} sandboxes, but "
            f"sandbox_provider resolves to {sorted(provider)}: give it exactly one {SANDBOX_PROVIDER} block"
        )
    block = provider[SANDBOX_PROVIDER]
    connection = block.get("connection") or {}
    domain = str(connection.get("domain") or "")
    # As the provider reads it: a scheme in the domain takes precedence over `protocol`.
    scheme = urlsplit(domain).scheme if "://" in domain else str(connection.get("protocol") or "")
    if scheme.lower() != "https" or connection.get("tls_verify") is not True:
        raise ValueError(
            "pareval talks to OpenSandbox only over verified HTTPS: set connection.domain to an https:// endpoint "
            "(or connection.protocol: https) and connection.tls_verify: true"
        )
    if "network_policy" in provider_options:
        raise ValueError(
            f"pareval applies the {NETWORK_RULE!r} network rule itself: remove network_policy from "
            "sandbox_config.provider_options"
        )
    instance = get_provider_class(SANDBOX_PROVIDER)(**block)
    if NETWORK_RULE not in provider_capabilities(instance).network_rules or not isinstance(
        instance, SupportsSandboxNetworkRules
    ):
        raise ValueError(
            f"this {SANDBOX_PROVIDER} deployment does not declare that it can apply the {NETWORK_RULE!r} network "
            "rule (networking.enforces_network_policy), so pareval will not run submissions on it"
        )
    return instance.network_options(NETWORK_RULE, (), provider_options)


def extract_function_body(prompt: str, reply: str) -> str | None:
    """The function body a reply gives, closed with the braces it leaves open, or None for a reply with no text.

    Reasoning blocks are dropped. The code is the last fenced block, or the whole reply without one, minus a
    repeated prompt or signature. The prompt's last line opens the function with ``{``.
    """
    reply = _REASONING_END.split(_REASONING_BLOCK.sub("", reply))[-1]
    if not reply.strip():
        return None
    blocks = _FENCED_BLOCK.findall(reply)
    code = (blocks[-1] if blocks else reply).strip("\n")
    if code.startswith(prompt):
        code = code[len(prompt) :]
    name = _FUNCTION_NAME.search(prompt.rstrip().splitlines()[-1])
    if name:
        signature = re.search(rf"^[^\n;{{}}]*\b{re.escape(name.group(1))}\s*\([^{{;]*\)[^{{;]*\{{", code, re.M)
        if signature:
            code = code[signature.end() :]
    depth = 1 + code.count("{") - code.count("}")
    if depth > 0:
        code += "\n" + "}" * depth
    return code


class PareValResourcesServer(SimpleResourcesServer):
    config: PareValConfig
    _semaphore: asyncio.Semaphore = PrivateAttr()
    _sandbox: tuple[dict[str, Any], dict[str, str], SandboxVerificationConfig] | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent_sandboxes)

    def setup_webserver(self) -> FastAPI:
        # Fail at startup rather than at the first grade: no image, or an unsafe or unsupported sandbox provider.
        self._sandbox_target()
        return super().setup_webserver()

    def _sandbox_target(self) -> tuple[dict[str, Any], dict[str, str], SandboxVerificationConfig]:
        """Provider config, sandbox metadata and the sandbox settings with the network rule applied, resolved once."""
        if self._sandbox is None:
            sandbox_config = self.config.sandbox_config
            if not sandbox_config.image:
                raise ValueError("pareval needs sandbox_config.image, the image built from sandbox/Dockerfile")
            reference = self.config.sandbox_provider
            named = None if isinstance(reference, Mapping) else get_global_config_dict()
            provider = resolve_provider_config(reference, named)
            options = grading_provider_options(provider, sandbox_config.provider_options)
            metadata = {**resolve_provider_metadata(reference, named), "nemo_gym_server": self.config.name}
            self._sandbox = (provider, metadata, sandbox_config.model_copy(update={"provider_options": options}))
        return self._sandbox

    def _run_configs(self, model: ParallelismModel) -> list[str]:
        c = self.config
        if model == "serial":
            return ["1"]
        if model == "omp":
            return [str(threads) for threads in c.omp_threads]
        if model == "mpi":
            return [str(ranks) for ranks in c.mpi_ranks]
        if model == "mpi+omp":
            return [f"{ranks}x{threads}" for ranks, threads in c.mpi_omp]
        return [str(threads) for threads in c.kokkos_threads]

    async def _grade_once(self, request: dict[str, Any]) -> PareValRunnerResult:
        provider, metadata, sandbox_config = self._sandbox_target()
        c = self.config
        async with self._semaphore:
            return await run_verification_sandbox(
                provider=provider,
                config=sandbox_config,
                files={RUNNER_FILE: RUNNER.read_text(encoding="utf-8")},
                request=request,
                exec_timeout_s=c.build_timeout_s + c.run_timeout_s * len(request["configs"]) + c.exec_grace_s,
                parse_result=PareValRunnerResult.model_validate_json,
                metadata=metadata,
                work_dir=WORK_DIR,
            )

    async def _grade(self, request: dict[str, Any]) -> PareValRunnerResult:
        """Grade in a fresh sandbox, retrying on another one when the sandbox or runner fails."""
        for _ in range(self.config.inconclusive_verification_retries):
            try:
                return await self._grade_once(request)
            except SandboxVerificationError as error:
                LOG.warning("pareval sandbox verification failed (%s), retrying: %s", error.failure_kind, error)
        return await self._grade_once(request)

    async def verify(self, body: PareValVerifyRequest) -> PareValVerifyResponse:
        task = body.verifier_metadata
        code = extract_function_body(task.prompt, body.response.output_text or "")
        if code is None:
            return PareValVerifyResponse(**body.model_dump(), reward=0.0, outcome="no_code")
        configs = self._run_configs(task.parallelism_model)
        request = {
            "parallelism_model": task.parallelism_model,
            "problem_type": task.problem_type,
            "name": task.name,
            "problem_size": task.problem_size,
            "source": patch_prompt(task.prompt) + "\n" + code,
            "configs": configs,
            "build_timeout_s": self.config.build_timeout_s,
            "run_timeout_s": self.config.run_timeout_s,
        }
        try:
            result = await self._grade(request)
        except SandboxVerificationError as error:
            # The environment failed, not the policy: leave the sample out of the score.
            LOG.warning("pareval sandbox verification failed (%s): %s", error.failure_kind, error)
            return PareValVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                mask_sample=True,
                evaluation_completed=False,
                failure_kind=error.failure_kind,
                failure_reason=str(error),
                extracted_code=code,
            )
        built = result.build_returncode == 0
        passed = built and len(result.runs) == len(configs) and all(r.returncode == 0 and r.valid for r in result.runs)
        return PareValVerifyResponse(
            **body.model_dump(),
            reward=float(passed),
            outcome="passed" if passed else "run_failed" if built else "build_failed",
            extracted_code=code,
            build_returncode=result.build_returncode,
            build_log_tail=None if built else result.build_log_tail,
            runs=result.runs,
            run_log_tail=result.run_log_tail or None,
        )

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """pass@k overall and per parallelism model, as ParEval reports it."""
        metrics, _, _, _ = compute_pass_majority_metrics(tasks)
        by_model: dict[str, list[list[dict[str, Any]]]] = {}
        for rollouts in tasks:
            model = (rollouts[0].get("verifier_metadata") or {}).get("parallelism_model") if rollouts else None
            if model:
                by_model.setdefault(model, []).append(rollouts)
        for model, subset in sorted(by_model.items()):
            subset_metrics, _, _, _ = compute_pass_majority_metrics(subset)
            metrics.update(
                {f"{model}/{key}": value for key, value in subset_metrics.items() if key != "per_sample_aggregate"}
            )
        return metrics


if __name__ == "__main__":
    PareValResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = PareValResourcesServer.run_webserver()  # noqa: F401
