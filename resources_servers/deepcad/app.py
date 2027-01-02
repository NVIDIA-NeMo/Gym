# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Orthographic CAD reconstruction environment for NeMo Gym."""

import asyncio
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from nemo_gym.core import PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxExecResult,
    SandboxResources,
    SandboxSpec,
    get_provider_class,
    provider_capabilities,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import (
    BaseMultiRewardVerifyResponse,
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    SimpleResourcesServer,
)
from resources_servers.deepcad.mixed_iou_config import MixedIoUConfig
from resources_servers.deepcad.operations import OPERATION_NAMES, extract_operation_candidates, operation_bonus
from resources_servers.deepcad.task_data import TaskData


LOGGER = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
# Generated code never needs the network. Without a policy of its own, an OpenSandbox sandbox gets the provider's
# default rule, which can still reach the run's model servers (``model_only``) or send no policy (``inherit``).
NO_EGRESS = {"defaultAction": "deny", "egress": []}
# OpenSandbox's command service (execd) listens on this port inside every sandbox. The OpenSandbox client uses the
# same fixed port (``opensandbox.constants.DEFAULT_EXECD_PORT``).
EXEC_SERVICE_PORT = 44772
# Runs as the grading user before the program. The service runs commands as the image's default user, which is root
# when sandbox_user is needed. A deployment that requires its per-sandbox token answers 401 or 403. Status 0 means a
# refused connection, so no service on the port. A timeout or a lost reply leaves the answer unknown, so the check
# fails and the sample is retried. Proxies are skipped, so the request stays on loopback. Redirects are not followed,
# because the answer of another endpoint says nothing about this one. A redirect status is retried like any other.
EXEC_SERVICE_PROBE = """
import json, sys, urllib.error, urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


request = urllib.request.Request(
    f"http://127.0.0.1:{int(sys.argv[1])}/command",
    data=json.dumps({"command": "true", "background": True}).encode(),
    headers={"Content-Type": "application/json"},
)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
try:
    with opener.open(request, timeout=5) as reply:
        status = reply.status
except urllib.error.HTTPError as error:
    status = error.code
except urllib.error.URLError as error:
    if not isinstance(error.reason, ConnectionRefusedError):
        raise
    status = 0
print(json.dumps({"status": status}))
"""


class RewardWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Historical weight key: volume IoU from iou_backend.
    voxel_iou: float = Field(default=1.0, ge=0, allow_inf_nan=False)


class OperationBonusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    max_fraction: float = Field(default=0.10, ge=0, le=0.2, allow_inf_nan=False)


class DeepCADResourcesServerConfig(BaseResourcesServerConfig):
    operation_bonus: OperationBonusConfig = Field(default_factory=OperationBonusConfig)
    verification_metric: Literal["geometry", "mixed_iou"] = "geometry"
    mixed_iou: MixedIoUConfig | None = None
    reference_root: str = "cad-data/references"
    sandbox_provider: str | dict[str, Any] = "sandbox"
    sandbox_image: str = "deepcad-cadquery:2.8.0"
    sandbox_python: str = "python"
    # The user that runs the import probe and generated code; null keeps the provider's default. OpenSandbox runs
    # commands as root by default, so set it there to an image user (``cad`` in this Dockerfile) for the seal to hold.
    sandbox_user: str | None = None
    preload_cq: bool = False  # Supply cq to generated code for legacy-reward experiments.
    max_concurrency: int = Field(default=4, ge=1)
    execution_timeout_s: int = Field(default=60, ge=1)
    geometry_timeout_s: int = Field(default=120, ge=1)
    inconclusive_verification_retries: int = Field(default=2, ge=0, le=10)
    geometry_library_dirs: list[str] = Field(default_factory=list)
    max_code_bytes: int = Field(default=65536, ge=1)
    max_step_bytes: int = Field(default=32 * 1024 * 1024, ge=1)
    iou_backend: Literal["brep", "voxel"] = "brep"
    alignment: Literal["rescale"] = "rescale"
    voxel_resolution: int = Field(default=64, ge=8, le=256)
    reference_cache_root: str | None = None
    reward_weights: RewardWeights = Field(default_factory=RewardWeights)

    @field_validator("sandbox_user")
    @classmethod
    def validate_sandbox_user(cls, value: str | None) -> str | None:
        if value == "root":
            # The probe also refuses user ID 0 under another name.
            raise ValueError(
                "sandbox_user must not be root, because the root seal step protects the download only from another user"
            )
        return value

    @model_validator(mode="after")
    def validate_metric(self) -> "DeepCADResourcesServerConfig":
        if self.verification_metric == "mixed_iou":
            if self.mixed_iou is None:
                raise ValueError("verification_metric=mixed_iou requires mixed_iou configuration")
            self.mixed_iou.validate_resolution(self.voxel_resolution)
            if self.alignment != "rescale" or self.iou_backend != "brep":
                raise ValueError("Mixed IoU requires rescale alignment and B-rep backend")
            if any(self.reward_weights.model_dump().values()):
                raise ValueError("Mixed IoU replaces geometry reward_weights; set them to zero")
        elif not any(self.reward_weights.model_dump().values()):
            raise ValueError("Geometry scoring requires at least one positive reward weight")
        return self


class DeepCADVerifyRequest(BaseVerifyRequest):
    verifier_metadata: TaskData


class DeepCADVerifyResponse(BaseMultiRewardVerifyResponse):
    evaluation_completed: bool = True
    source_operations: list[str] = Field(default_factory=list)
    matched_operations: list[str] = Field(default_factory=list)
    operation_bonus: float = 0.0
    verification_metric: Literal["geometry", "mixed_iou"] = "geometry"
    brep_iou: float | None = None
    octree_iou: float | None = None
    boundary_iou: float | None = None
    mixed_iou: float | None = None
    reference_time_s: float | None = None
    iou_backend: Literal["brep", "voxel"] | None = None
    alignment: Literal["rescale"] = "rescale"
    raw_metrics: dict[str, float | None] = Field(default_factory=dict)
    volume_iou: float = 0.0
    intersection_volume: float | None = None
    union_volume: float | None = None
    prediction_volume: float | None = None
    reference_volume: float | None = None
    scoring_method: str | None = None
    voxel_resolution: int | None = None
    intersection_voxels: int | None = None
    union_voxels: int | None = None
    prediction_voxels: int | None = None
    reference_voxels: int | None = None
    voxel_iou: float = 0.0
    reference_cache_hit: bool | None = None
    scorer_version: str | None = None
    scoring_time_s: float | None = None


def extract_code(text: str) -> str:
    """Accept Python fences or raw code; ignore model reasoning blocks."""
    text = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text, flags=re.S | re.I)
    text = re.split(r"</think(?:ing)?>", text, flags=re.I)[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return (blocks[-1] if blocks else text).strip()


def assistant_text(body: BaseVerifyRequest) -> str:
    messages = [item for item in body.response.output if item.type == "message" and item.role == "assistant"]
    if not messages:
        return ""
    return "\n".join(part.text for part in messages[-1].content if part.type == "output_text")


class _ConfigurationError(RuntimeError):
    """A setup error that is the same on every attempt, so the sample is masked at once, with no retry."""


def _error_detail(result: SandboxExecResult) -> str:
    """Return the end of a failed check's output, so the reason of a masked row tells the causes apart.

    Both streams count. A background command on OpenSandbox puts both in stdout, and stderr can hold only the exit
    status.
    """
    output = f"{result.stdout or ''} {result.stderr or ''}"
    detail = " ".join(output.split())[-300:]
    return f": {detail}" if detail else ""


class DeepCADResourcesServer(SimpleResourcesServer):
    # Each verification runs the response's code in its own sandbox and scores the solid against the request's
    # reference: there is no session state to export, and a cancelled verification kills its geometry worker and stops
    # its sandbox, so a checkpoint can re-run it after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: DeepCADResourcesServerConfig
    _semaphore: asyncio.Semaphore = PrivateAttr()

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._semaphore = asyncio.Semaphore(self.config.max_concurrency)

    def _geometry_worker_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.config.geometry_library_dirs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [*self.config.geometry_library_dirs, *filter(None, [env.get("LD_LIBRARY_PATH")])]
            )
        env["PYTHONPATH"] = str(HERE.parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
        return env

    def setup_webserver(self) -> FastAPI:
        # Validate deployment-specific native libraries before admitting rollouts.
        for directory in self.config.geometry_library_dirs:
            if not directory or not Path(directory).is_dir():
                raise RuntimeError(f"CAD native library directory is missing: {directory!r}")
        worker = "mixed_iou" if self.config.verification_metric == "mixed_iou" else "geometry"
        probe = subprocess.run(
            [sys.executable, "-c", f"import resources_servers.deepcad.{worker}"],
            env=self._geometry_worker_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if probe.returncode:
            raise RuntimeError(f"CAD geometry runtime preflight failed: {probe.stderr[-2000:]}")
        return super().setup_webserver()

    async def verify(self, body: DeepCADVerifyRequest) -> DeepCADVerifyResponse:
        """Execute code in isolation, then score the exported solid in a trusted worker."""
        result: dict[str, Any]
        code = self.code_from_response(body)
        if not code or len(code.encode()) > self.config.max_code_bytes:
            result = {"reward": 0.0, "failure_kind": "deepcad:code", "failure_reason": "Empty or oversized code"}
        else:
            try:
                compile(code, "model.py", "exec")
            except (SyntaxError, RecursionError, MemoryError) as exc:
                result = {"reward": 0.0, "failure_kind": "deepcad:syntax", "failure_reason": str(exc)}
            else:
                async with self._semaphore:
                    result = await self._evaluate(
                        code, body.verifier_metadata.reference_step, view_mode=body.verifier_metadata.view_mode
                    )
        result["verification_metric"] = self.config.verification_metric
        if self.config.verification_metric == "mixed_iou":
            # Stable weighted columns on failures as well as successful rollouts.
            result.setdefault(
                "reward_components", {name: 0.0 for name, weight in self.config.mixed_iou.weights.model_dump().items()}
            )
        if "reward_components" not in result:
            result["voxel_iou"] = result["reward"]
            result["reward_components"] = {
                "voxel_iou": result["reward"],
            }
        result.setdefault("iou_backend", self.config.iou_backend)
        result.setdefault("alignment", self.config.alignment)
        result.setdefault("volume_iou", result.get("voxel_iou", 0.0))
        # Raw telemetry is independent of reward weights and never enters advantages.
        result["raw_metrics"] = {
            "volume_iou": float(result["volume_iou"]),
            "voxel_iou": float(result.get("voxel_iou", 0.0)),
        }
        if self.config.verification_metric == "mixed_iou":
            for name in (
                "brep_iou",
                "octree_iou",
                "boundary_iou",
                "mixed_iou",
                "reference_time_s",
                "prediction_prepare_time_s",
                "brep_time_s",
                "octree_time_s",
                "boundary_time_s",
                "scoring_time_s",
                "reference_cache_hit",
            ):
                value = result.get(name)
                result["raw_metrics"][name] = float(value) if value is not None else None
        if self.config.operation_bonus.enabled:
            settings = self.config.operation_bonus
            # Analyze the verifier's source copy, never a model-writable trace or file.
            source_operations = []
            if not result.get("failure_kind") and not result.get("mask_sample"):
                try:
                    source_operations = sorted(extract_operation_candidates(code))
                except (SyntaxError, RecursionError, MemoryError):
                    LOGGER.warning("Could not parse source for CAD operation bonus", exc_info=True)
            result["source_operations"] = source_operations
            bonus, matched = operation_bonus(
                float(result["reward"]),
                body.verifier_metadata.reference_operations,
                source_operations,
                max_fraction=settings.max_fraction,
            )
            if result.get("failure_kind") or result.get("mask_sample"):
                bonus, matched = 0.0, []
            result["operation_bonus"] = bonus
            result["matched_operations"] = matched
            result["reward_components"]["operation_bonus"] = bonus
            result["reward"] += bonus
            reference_count = len(set(body.verifier_metadata.reference_operations) & OPERATION_NAMES)
            result["raw_metrics"].update(
                operation_bonus=bonus,
                operation_matched_count=float(len(matched)),
                operation_reference_count=float(reference_count),
                operation_recall=len(matched) / reference_count if reference_count else 0.0,
            )
        return DeepCADVerifyResponse(**body.model_dump(), **result)

    def code_from_response(self, body: DeepCADVerifyRequest) -> str:
        return extract_code(assistant_text(body))

    def _configuration_error(self, provider: dict[str, Any]) -> str | None:
        if "opensandbox" not in provider:
            return None
        if not self.config.sandbox_user:
            return "OpenSandbox grading needs sandbox_user, so generated code does not run as root"
        # Only a deployment that declares packet-level enforcement applies the NO_EGRESS policy.
        capabilities = provider_capabilities(get_provider_class("opensandbox"), config=provider["opensandbox"] or {})
        if "no_network" not in capabilities.network_rules:
            return (
                "OpenSandbox grading needs networking.enforces_network_policy: true, so generated code has no network"
            )
        return None

    async def _evaluate(self, code: str, reference_step: str, *, view_mode: str = "axis") -> dict[str, Any]:
        # A configuration error is the same on every attempt, so it is masked at once, with no retry delay. Any other
        # error here is left to the attempt below, which masks it after the retries.
        try:
            provider = resolve_provider_config(self.config.sandbox_provider, self.server_client.global_config_dict)
            reason = self._configuration_error(provider)
        except Exception:
            reason = None
        if reason:
            return self._configuration_mask(reason)
        # Regrade the same submission; never request another policy sample on an infrastructure failure.
        for attempt in range(self.config.inconclusive_verification_retries + 1):
            try:
                result = await self._evaluate_once(code, reference_step, view_mode=view_mode)
            except _ConfigurationError as exc:
                return self._configuration_mask(str(exc))
            if result.get("evaluation_completed", True):
                return result
            if attempt < self.config.inconclusive_verification_retries:
                await asyncio.sleep(min(2**attempt, 4))
        return result

    @staticmethod
    def _configuration_mask(reason: str) -> dict[str, Any]:
        LOGGER.warning("DeepCAD configuration error: %s", reason)
        return {
            "reward": 0.0,
            "mask_sample": True,
            "evaluation_completed": False,
            "failure_kind": PROVIDER_UNAVAILABLE,
            "failure_reason": reason,
        }

    async def _evaluate_once(self, code: str, reference_step: str, *, view_mode: str = "axis") -> dict[str, Any]:
        root = Path(self.config.reference_root).expanduser().resolve()
        reference = (root / reference_step).resolve()
        if not reference.is_relative_to(root) or not reference.is_file():
            return {
                "reward": 0.0,
                "mask_sample": True,
                "failure_kind": "deepcad:reference",
                "failure_reason": "Reference STEP missing or outside reference_root",
            }
        failure_kind = PROVIDER_UNAVAILABLE
        try:
            provider = resolve_provider_config(self.config.sandbox_provider, self.server_client.global_config_dict)
            remote = "opensandbox" in provider
            reason = self._configuration_error(provider)
            if reason:
                raise RuntimeError(reason)
            spec = SandboxSpec(
                image=self.config.sandbox_image,
                metadata=resolve_provider_metadata(
                    self.config.sandbox_provider, self.server_client.global_config_dict
                ),
                ttl_s=self.config.execution_timeout_s + 300,
                workdir="/sandbox",
                env={
                    # Enroot can inherit the launcher's environment, including serialized Gym config.
                    **{key: "" for key in os.environ if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)},
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "HOME": "/tmp",
                    "LANG": "C.UTF-8",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "ENROOT_MOUNT_HOME": "no",
                },
                resources=SandboxResources(cpu=1, memory_mib=2048),
                provider_options={"network_policy": dict(NO_EGRESS)} if remote else {},
                files={
                    "/sandbox/model.py": code,
                    "/sandbox/runner.py": (HERE / "runner.py").read_text(),
                },
            )
            with tempfile.TemporaryDirectory(prefix="deepcad-verify-") as directory:
                prediction = Path(directory) / "prediction.step"
                async with AsyncSandbox(provider, spec) as sandbox:
                    await sandbox.start()
                    python = shlex.quote(self.config.sandbox_python)
                    as_user = {"user": self.config.sandbox_user} if self.config.sandbox_user else {}
                    # An image can ship an old output. CadQuery does not report a failed overwrite, so a program that
                    # cannot replace that file has the old shape graded as its answer.
                    probe_command = (
                        "test ! -e /sandbox/prediction.step && test ! -L /sandbox/prediction.step && "
                        f"{python} -c 'import cadquery'"
                    )
                    if as_user:
                        # Find setup errors here, where they mask the sample. In the program's shell they count as a
                        # wrong answer. A program that runs as root can also change the sealed copy.
                        probe_command = (
                            'test "$(id -u)" -ne 0 && test -r /sandbox/model.py && test -r /sandbox/runner.py && '
                            f"test -w /sandbox && : > /sandbox/run.log && {probe_command}"
                        )
                    probe = await sandbox.exec(probe_command, timeout_s=30, **as_user)
                    if probe.return_code or probe.error_type:
                        detail = _error_detail(probe)
                        if as_user:
                            raise RuntimeError(
                                f"Sandbox user {self.config.sandbox_user} is root, cannot read the program, write "
                                "/sandbox/run.log or import CadQuery, or the image already has /sandbox/prediction.step"
                                f"{detail}"
                            )
                        raise RuntimeError(
                            f"Sandbox image cannot import CadQuery or already has /sandbox/prediction.step{detail}"
                        )
                    if as_user:
                        # If the command service runs a command for the grading user, the program can get root and
                        # replace the sealed STEP before the download. No grade from such a deployment holds.
                        service = await sandbox.exec(
                            f"{python} -I -c {shlex.quote(EXEC_SERVICE_PROBE)} {EXEC_SERVICE_PORT}",
                            timeout_s=30,
                            **as_user,
                        )
                        if service.return_code or service.error_type:
                            raise RuntimeError(f"Sandbox command service check failed{_error_detail(service)}")
                        answer = (service.stdout or "").strip().splitlines()
                        try:
                            status = int(json.loads(answer[-1] if answer else "")["status"])
                        except (ValueError, KeyError, TypeError) as exc:
                            raise RuntimeError(f"Sandbox command service check gave no status: {exc}") from exc
                        if 200 <= status < 300:
                            raise _ConfigurationError(
                                f"The sandbox command service on port {EXEC_SERVICE_PORT} runs commands for "
                                f"sandbox_user {self.config.sandbox_user}, so the program can get root and replace the "
                                "sealed STEP. The deployment must require its per-sandbox token"
                            )
                        if status == 0 and remote:
                            # OpenSandbox runs the service in every sandbox. If the check finds no service, it did
                            # not reach that service, so only an explicit refusal lets grading go on.
                            raise RuntimeError(
                                f"Sandbox command service refused the connection on port {EXEC_SERVICE_PORT}, but "
                                "OpenSandbox runs one in every sandbox"
                            )
                        # Any other status, a redirect (3xx) included, leaves the answer of the service unknown.
                        if status not in (0, 401, 403):
                            raise RuntimeError(f"Sandbox command service answered sandbox_user with HTTP {status}")
                        # The seal step switches to root. If only that switch fails, a failure found there masks
                        # only the answers that reach the seal step, so the mean is biased. Checking it here, before
                        # the program runs, masks every row that reaches this check, whatever the program does.
                        # Empty, oversized or syntactically invalid code still scores zero before this check. A
                        # provider can also accept the user and run the command as the default user, so the check
                        # asks for user ID 0.
                        switch = await sandbox.exec(
                            'test "$(id -u)" -eq 0', user="root", env={"HOME": "/root"}, timeout_s=30
                        )
                        if switch.return_code or switch.error_type:
                            raise RuntimeError(
                                f"Sandbox cannot switch to root (user ID 0) for the seal step{_error_detail(switch)}"
                            )
                    preload_flag = " --preload-cq" if self.config.preload_cq else ""
                    execution_deadline = time.monotonic() + self.config.execution_timeout_s
                    execution = await sandbox.exec(
                        f"{python} /sandbox/runner.py{preload_flag} > /sandbox/run.log 2>&1",
                        timeout_s=self.config.execution_timeout_s,
                        **as_user,
                    )
                    if execution.error_type and execution.error_type != "timeout":
                        raise RuntimeError(f"Sandbox execution failed: {execution.error_type}")
                    if execution.return_code or execution.error_type:
                        return {
                            "reward": 0.0,
                            "failure_kind": "deepcad:execution",
                            "failure_reason": "Code timed out or did not produce valid solid geometry",
                        }
                    # The program's user wrote the file and can read it. The image's default user can lack access.
                    check = await sandbox.exec(
                        "test -f /sandbox/prediction.step && wc -c < /sandbox/prediction.step",
                        timeout_s=10,
                        **as_user,
                    )
                    if check.error_type:
                        raise RuntimeError(f"Sandbox artifact check failed: {check.error_type}")
                    try:
                        size = int((check.stdout or "").strip())
                    except ValueError:
                        size = 0
                    if check.return_code or not 0 < size <= self.config.max_step_bytes:
                        return {
                            "reward": 0.0,
                            "failure_kind": "deepcad:artifact",
                            "failure_reason": "Missing or oversized STEP artifact",
                        }
                    remaining = execution_deadline - time.monotonic()
                    if remaining <= 0:
                        return {
                            "reward": 0.0,
                            "failure_kind": "deepcad:execution",
                            "failure_reason": "Execution budget exhausted",
                        }
                    # Fresh isolated Python cannot reuse generated code's monkeypatches. Root owns
                    # the sealed directory, so the model user cannot race the subsequent download.
                    sealing = await sandbox.exec(
                        f"{python} -I -c {shlex.quote((HERE / 'seal_prediction.py').read_text())} {self.config.max_step_bytes}",
                        user="root",
                        env={"HOME": "/root"},
                        timeout_s=remaining,
                    )
                    if sealing.error_type and sealing.error_type != "timeout":
                        raise RuntimeError(f"Sandbox artifact sealing failed: {sealing.error_type}")
                    if sealing.return_code or sealing.error_type:
                        return {
                            "reward": 0.0,
                            "failure_kind": "deepcad:geometry",
                            "failure_reason": "Artifact fusion failed or exceeded execution budget",
                        }
                    # The reply is the last line. An image can print other lines, for example when CadQuery loads.
                    reply = (sealing.stdout or "").strip().splitlines()
                    sealed_path = json.loads(reply[-1] if reply else "")["path"]
                    if not re.fullmatch(r"/tmp/deepcad-sealed-[A-Za-z0-9_-]+/prediction\.step", sealed_path):
                        raise RuntimeError("Invalid sealed artifact path")
                    await sandbox.download(sealed_path, prediction)
                # The seal step returns a path only for a nonempty file within the limit. A download that disagrees
                # is an infrastructure failure, so the same submission is retried and then masked. The host checks
                # the size before it parses the file.
                if not 0 < prediction.stat().st_size <= self.config.max_step_bytes:
                    raise RuntimeError(
                        "Downloaded STEP artifact is empty or larger than max_step_bytes, although the seal step "
                        "accepted it"
                    )
                failure_kind = VERIFIER_ERROR
                scored = await self._score(prediction, reference, view_mode=view_mode, artifact_dir=None)
                return scored
        except _ConfigurationError:
            raise
        except Exception as exc:
            LOGGER.exception("DeepCAD infrastructure failure")
            return {
                "reward": 0.0,
                "mask_sample": True,
                "evaluation_completed": False,
                "failure_kind": failure_kind,
                "failure_reason": str(exc),
            }

    async def _score(
        self, prediction: Path, reference: Path, *, view_mode: str = "axis", artifact_dir: Path | None = None
    ) -> dict[str, Any]:
        return await self._score_geometry(prediction, reference, view_mode=view_mode, artifact_dir=artifact_dir)

    async def _score_geometry(
        self, prediction: Path, reference: Path, *, view_mode: str = "axis", artifact_dir: Path | None = None
    ) -> dict[str, Any]:
        options = {
            "prediction_fused": True,
            "iou_backend": self.config.iou_backend,
            "alignment": self.config.alignment,
            "view_mode": view_mode,
            "cache_root": self.config.reference_cache_root,
            "reward_weights": self.config.reward_weights.model_dump(),
        }
        worker = "geometry.py"
        if self.config.verification_metric == "mixed_iou":
            worker = "mixed_iou.py"
            options["mixed_iou"] = self.config.mixed_iou.model_dump()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(HERE / worker),
            str(prediction),
            str(reference),
            str(self.config.voxel_resolution),
            json.dumps(options),
            env=self._geometry_worker_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), self.config.geometry_timeout_s)
        except (TimeoutError, asyncio.CancelledError):
            process.kill()
            await process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"Geometry worker failed: {stderr.decode(errors='replace')[-2000:]}")
        return json.loads(stdout.decode(errors="replace"))


if __name__ == "__main__":
    DeepCADResourcesServer.run_webserver()
