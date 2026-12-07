#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NOOA-visible client for the split job's durable GPU execution queue."""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from typing import Annotated

from queue_protocol import atomic_json, initialise_queue, new_request, read_json, request_paths
from task_timing import get_task_timing


try:
    from nooa.agentdoc import spec
    from nooa.tools.shell_tools import ShellResult
except ImportError:  # Allows the transport probe and host-side unit tests.
    spec = lambda **_kwargs: None  # type: ignore[assignment]
    ShellResult = None  # type: ignore[assignment,misc]

TASK_ENV_NAMES = (
    "CODE_DIR",
    "DATA_DIR",
    "HF_HOME",
    "KAGGLE_COMPETITION_SLUG",
    "KAGGLE_COMPETITION_TITLE",
    "LOGS_DIR",
    "SUBMISSION_DIR",
    "TEMP",
    "TMP",
    "TMPDIR",
)

GPU_FRAMEWORK = re.compile(
    r"torch|tensorflow|keras|transformers|accelerate|deepspeed|jax|cupy|cudf|rapids",
    re.IGNORECASE,
)
EXPLICIT_GPU = re.compile(
    r"cuda|gpu_hist|device\s*[:=]\s*['\"]?(?:cuda|gpu)|"
    r"task_type\s*[:=]\s*['\"]gpu|accelerator\s*[:=]\s*['\"]gpu",
    re.IGNORECASE,
)
COMPUTE_WORK = re.compile(
    r"\btrain|\bfit\s*\(|\bpredict|\binfer|\bepochs?\b|\btrainer\s*\(|"
    r"\.backward\s*\(|optimizer|dataloader|xgb\.train|lgb\.train",
    re.IGNORECASE,
)
PACKAGE_ONLY = re.compile(
    r"(?:python\s+-m\s+)?pip\s+(?:install|uninstall|download|list|show)|"
    r"conda\s+(?:install|update|remove|list)",
    re.IGNORECASE,
)
CUDA_DIAGNOSTIC_ONLY = re.compile(
    r"nvidia-smi|cuda\.is_available|cuda\.device_count|cuda\.init|"
    r"get_device_name|nvcc\s+--version|torch\.version\.cuda|libcuda",
    re.IGNORECASE,
)
CPU_UTILITY_ONLY = re.compile(
    r"^(?:cd\s+[^;&|]+\s*&&\s*)?(?:pwd|ls|find|cat|head|tail|wc|du|df|"
    r"grep|rg|sed|awk|stat|file|which|echo|ps|pgrep|pkill|kill|jobs|sleep|wait)\b",
    re.IGNORECASE,
)
NETWORK_ONLY = re.compile(
    r"\b(?:curl|wget)\b|urllib|requests\.get|hf_hub_download|snapshot_download|"
    r"from_pretrained|huggingface\.co|/hf/(?:hub|home)|internet\s+(?:ok|access)",
    re.IGNORECASE,
)
DATA_OR_VALIDATION_ONLY = re.compile(
    r"read_csv|read_parquet|preprocess|feature_engineer|extract_features_cpu|"
    r"validate_submission|sample_submission|submission\.csv",
    re.IGNORECASE,
)
EXPLICIT_CPU = re.compile(
    r"cpu[-_ ]only|extract_features_cpu|device\s*[:=]\s*['\"]cpu|n_jobs\s*[:=]",
    re.IGNORECASE,
)
CPU_MODEL = re.compile(
    r"sklearn|scikit|lightgbm|lgbm|xgboost|xgb\.|catboost|randomforest|"
    r"logisticregression|extratrees|histgradientboosting",
    re.IGNORECASE,
)
SCRIPT_NAME = re.compile(r"(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+\.(?:py|sh))\b")


def command_evidence(command: str, task_root: Path) -> str:
    """Include referenced durable scripts when deciding whether a call needs CUDA."""
    bodies: list[str] = [command]
    for name in sorted(set(SCRIPT_NAME.findall(command))):
        candidates = list((task_root / "code").rglob(name))
        candidates += list((task_root / "task" / "work").rglob(name))
        for candidate in candidates[:1]:
            try:
                bodies.append(candidate.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    return "\n".join(bodies)


def gpu_route_rejection(command: str, task_root: Path) -> str | None:
    """Reject only commands that are clearly not CUDA-beneficial."""
    evidence = command_evidence(command, task_root)
    has_compute = bool(COMPUTE_WORK.search(evidence))
    has_gpu = bool(GPU_FRAMEWORK.search(evidence) or EXPLICIT_GPU.search(evidence))
    if has_compute and has_gpu and not EXPLICIT_CPU.search(evidence):
        return None
    if PACKAGE_ONLY.search(evidence):
        return "package installation or inventory"
    if CUDA_DIAGNOSTIC_ONLY.search(evidence):
        return "CUDA diagnostics (the worker service already passed its CUDA gate)"
    if NETWORK_ONLY.search(evidence):
        return "network, download, or cache inspection"
    if CPU_UTILITY_ONLY.search(command.strip()):
        return "filesystem, process, or log inspection"
    if CPU_MODEL.search(evidence) and not EXPLICIT_GPU.search(evidence):
        return "CPU-only model training or prediction"
    if EXPLICIT_CPU.search(evidence):
        return "explicitly CPU-only work"
    if DATA_OR_VALIDATION_ONLY.search(evidence) and not has_gpu:
        return "data preprocessing or submission validation"
    return None


async def submit_gpu_request(
    *,
    queue_dir: Path,
    runs_root: Path,
    task_root: Path,
    cwd: Path,
    command: str,
    stdin: str | None = None,
    timeout: float = 30.0,
    environment: dict[str, str] | None = None,
    queue_wait: float = 0.0,
) -> dict[str, object]:
    queue_dir = queue_dir.resolve()
    runs_root = runs_root.resolve()
    task_root = task_root.resolve()
    cwd = cwd.resolve()
    task_root.relative_to(runs_root)
    cwd.relative_to(task_root)
    initialise_queue(queue_dir)
    request = new_request(
        command=command,
        stdin=stdin,
        cwd=cwd,
        task_root=task_root,
        environment=environment or {},
        timeout=timeout,
        queue_wait=queue_wait,
    )
    paths = request_paths(queue_dir, str(request["request_id"]))
    timing = get_task_timing()
    if timing is not None:
        timing.begin_gpu_wait(str(request["request_id"]), created_at=float(request["created_at"]))
    atomic_json(paths.pending, request)

    # The worker enforces the same deadline. The grace interval allows its
    # bounded TERM/KILL cleanup and atomic response write to complete.
    client_deadline = float(request["deadline"]) + 20.0
    queue_wait_open = True
    try:
        while time.time() < client_deadline:
            if paths.done.is_file():
                result = read_json(paths.done)
                if queue_wait_open and timing is not None:
                    timing.finish_gpu_wait(
                        str(request["request_id"]),
                        claimed_at=float(result.get("claimed_at", time.time())),
                    )
                    queue_wait_open = False
                return result
            if queue_wait_open and paths.claimed.is_file():
                try:
                    claimed = read_json(paths.claimed)
                    claimed_at = float(claimed["claimed_at"])
                except (OSError, ValueError, KeyError, TypeError):
                    claimed_at = time.time()
                if timing is not None:
                    timing.finish_gpu_wait(str(request["request_id"]), claimed_at=claimed_at)
                queue_wait_open = False
            await asyncio.sleep(0.5)
        return {
            "schema_version": 1,
            "request_id": request["request_id"],
            "stdout": "",
            "stderr": "GPU worker did not publish a result before the client deadline",
            "returncode": 124,
            "timed_out": True,
        }
    finally:
        if queue_wait_open and timing is not None:
            timing.finish_gpu_wait(str(request["request_id"]))


class RemoteGpuShell:
    """Execute an explicit, stateless shell command on one queued GPU worker.

    Use this only for a foreground training or prediction command whose primary
    work benefits from CUDA. The service already validated every GPU: do not use
    this tool for CUDA probes, package operations, imports/version checks,
    downloads, cache/filesystem inspection, preprocessing, validation, log or
    process polling, or CPU models. Use ``self.shell`` for those operations.
    Write the script with ``self.shell.write_file`` and inspect it locally first,
    then execute only the CUDA compute here. Never set ``CUDA_VISIBLE_DEVICES``
    and never silently fall back to CPU inside a GPU request. The command starts in
    the task's working directory (there is no ``/task``) and has no internet access.
    """

    def __init__(self, cwd: str | Path, max_queue_wait_secs: float = 0.0) -> None:
        self.cwd = Path(cwd).resolve()
        # Gym change: time a job may wait for a GPU on top of its run-time ``timeout``.
        self.max_queue_wait_secs = max_queue_wait_secs
        self.queue_dir = Path(os.environ["NOOA_SPLIT_QUEUE_DIR"]).resolve()
        self.runs_root = Path(os.environ["NOOA_RUNS_ROOT"]).resolve()
        self.task_root = Path(os.environ["NOOA_TASK_ROOT"]).resolve()

    async def run(
        self,
        command: Annotated[
            str,
            spec(
                description="Foreground CUDA training/prediction command; never diagnostics, setup, preprocessing, downloads, log polling, or CPU models"
            ),
        ],
        *,
        stdin: Annotated[str | None, spec(description="Optional command stdin")] = None,
        timeout: Annotated[
            float, spec(description="Run-time limit in seconds (see the task's command time limits)")
        ] = 30.0,
    ):
        """Queue a CUDA compute command and reject unmistakably CPU-only work."""
        rejection = gpu_route_rejection(command, self.task_root)
        if rejection is not None:
            if rejection.startswith("CUDA diagnostics"):
                guidance = (
                    "Do not rerun this probe with either tool: the GPU service already "
                    "validated CUDA. If you have an actual CUDA training or prediction "
                    "script, run that script directly with self.gpu.run(...). Use "
                    "self.shell only for genuinely CPU-side work."
                )
            else:
                guidance = (
                    "Run this CPU-side operation with self.shell.run(...) instead. "
                    "Reserve self.gpu for the actual CUDA training or prediction phase."
                )
            result = {
                "schema_version": 1,
                "request_id": "not-queued",
                "stdout": "",
                "stderr": (f"GPU route rejected: {rejection}. {guidance} No GPU lane was reserved."),
                "returncode": 126,
                "timed_out": False,
                "route_rejected": True,
            }
            if ShellResult is None:
                return result
            return ShellResult(
                stdout="",
                stderr=str(result["stderr"]),
                returncode=126,
                matches=None,
            )
        environment = {name: value for name in TASK_ENV_NAMES if (value := os.environ.get(name)) is not None}
        result = await submit_gpu_request(
            queue_dir=self.queue_dir,
            runs_root=self.runs_root,
            task_root=self.task_root,
            cwd=self.cwd,
            command=command,
            stdin=stdin,
            timeout=timeout,
            environment=environment,
            queue_wait=self.max_queue_wait_secs,
        )
        if ShellResult is None:
            return result
        return ShellResult(
            stdout=str(result.get("stdout", "")),
            stderr=str(result.get("stderr", "")),
            returncode=int(result.get("returncode", 125)),
            matches=None,
        )
