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
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, ClassVar, Optional

from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import Field, field_validator

from nemo_gym.artifacts.exporters.base import ExportResult, unexportable_reason
from nemo_gym.artifacts.exporters.isolated import ExportPreparationError, IsolatedExporter
from nemo_gym.artifacts.run_artifacts import RunArtifacts
from nemo_gym.artifacts.run_files import (
    ARTIFACTS_DIRNAME,
    JOB_ALLOCATIONS_NAME,
    JOB_CHAIN_NAME,
    JOB_MANIFEST_FILENAME,
    JOB_SCRIPT_FILENAME,
    LOGS_DIRNAME,
    MODEL_CALLS_DIRNAME,
)
from nemo_gym.config.config_types import RunExportConfig


logger = logging.getLogger(__name__)

_STAGING_PREFIX = ".gym-export-"

# Time the upload itself may take, before the wait for a verdict; past it the worker is killed.
UPLOAD_ALLOWANCE_S = 3600


def _dotted_keys(meta: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Fold nested mappings of `meta` into dotted keys: `{"model": {"version": "v"}}` is `{"model.version": "v"}`."""
    flat: dict[str, Any] = {}
    for key, value in meta.items():
        path = f"{prefix}.{key}" if prefix else key
        leaves = _dotted_keys(value, path) if isinstance(value, dict) else {path: value}
        repeated = sorted(flat.keys() & leaves.keys())
        if repeated:
            raise ValueError(f"`meta` sets the annotation {repeated[0]!r} twice.")
        flat.update(leaves)
    return flat


def _is_benchmark_dir(path: Path) -> bool:
    """Local runs can also have artifacts and logs. A copied job may retain only its Slurm records."""
    return (path / ARTIFACTS_DIRNAME).is_dir() and (
        (path.parent / JOB_MANIFEST_FILENAME).is_file()
        or any((path / name).is_file() for name in (JOB_SCRIPT_FILENAME, JOB_CHAIN_NAME, JOB_ALLOCATIONS_NAME))
    )


def _is_slurm_script(path: Path, *, submitted: bool) -> bool:
    """By content, because the copies of `job.sh` that a repin or an operator keeps can have any name."""
    with path.open("rb") as stream:
        head = stream.read(4096)
    if not head.startswith(b"#!") or b"\n#SBATCH" not in head:
        return False
    # Without job records, only exclude scripts with the directives Gym renders for a benchmark.
    return submitted or (b"\n#SBATCH --job-name=gym-" in head and b"\n#SBATCH --chdir=" in head)


def _link_tree(source: Path, target: Path, left_out: list[str], outputs: tuple[Path, ...], *, submitted: bool) -> None:
    """Hard-link the files of `source` into the new directory `target`, without Slurm scripts and unreadable files.

    `outputs` are the directories with what the tasks and the model produced, whose Slurm scripts are results.
    Telemetry and rollouts can be tens of gigabytes, so a file is copied only where it cannot be linked. The directories
    do not take over the modes of `source`: removing a read-only one would change the modes of the run's own files.
    """
    target.mkdir()
    with os.scandir(source) as entries:
        for entry in entries:
            path, copy = Path(entry.path), target / entry.name
            if entry.is_symlink():
                copy.symlink_to(path.readlink())
            elif entry.name.startswith(_STAGING_PREFIX):
                continue  # This export's own directory, or one that a killed export left behind.
            elif not os.access(path, os.R_OK | os.X_OK if entry.is_dir() else os.R_OK):
                left_out.append(entry.path)
            elif entry.is_dir():
                _link_tree(path, copy, left_out, outputs, submitted=submitted)
            elif entry.is_file():
                if not any(map(path.is_relative_to, outputs)) and _is_slurm_script(path, submitted=submitted):
                    left_out.append(entry.path)
                    continue
                try:
                    os.link(path, copy)
                except OSError:
                    shutil.copy2(path, copy)


class EvalRDLExportConfig(RunExportConfig):
    """Configuration for `gym eval export evalrdl`.

    Credentials are not settings here: the EvalRDL SDK reads its token from `$EVALRDL_TOKEN`, `$GITLAB_TOKEN` or
    `$GITLAB_PRIVATE_TOKEN`, then from `glab`.
    """

    label: Optional[str] = Field(default=None, description="Label for the uploaded run.")
    tags: list[str] = Field(default_factory=list, description="Tags for the uploaded run.")
    meta: dict[str, Any] = Field(default_factory=dict, description="Extra metadata for the uploaded run.")
    parallel: int = Field(default=4, ge=1, description="Number of parallel upload parts.")
    wait: bool = Field(default=True, description="Block until EvalRDL has a verdict on the upload.")
    timeout: float = Field(default=1800, gt=0, description="Seconds to wait for the verdict.")
    run_dir: Optional[Path] = Field(
        default=None,
        description=(
            "The upload must contain the rollouts file and stay within a submitted benchmark's directory. "
            "Defaults to the benchmark's directory for the rollouts of a submitted job, and otherwise to the "
            "directory the rollouts file is in. A submitted job's Slurm scripts are left out: they "
            "belong to the job and are owner-only."
        ),
    )
    url: Optional[str] = Field(
        default=None, description="EvalRDL service: `prod`, `stg` or a URL. Defaults to the SDK's own choice."
    )
    requirement: str = Field(
        default="evalrdl>=0.0.241",
        description="pip requirement for the EvalRDL SDK, for example a pinned version. 0.0.241 adds `upload_plan`.",
    )

    @field_validator("tags", "meta", mode="before")
    @classmethod
    def plain_containers(cls, value: Any) -> Any:
        return OmegaConf.to_container(value, resolve=True) if isinstance(value, (DictConfig, ListConfig)) else value

    @field_validator("meta")
    @classmethod
    def dotted_annotation_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        """EvalRDL annotations are flat keys such as `model.version`, which a Hydra override can only write as nested
        settings (`+meta.model.version=m`); the nested form is folded into the dotted key."""
        return _dotted_keys(value)


class EvalRDLExporter(IsolatedExporter):
    """Upload a finished run to EvalRDL.

    The `evalrdl` SDK lives in the exporter's own environment. Install it from the index your organization
    provides by configuring uv's package index settings for the export command; this exporter does not know
    one. The upload is deduplicated by EvalRDL, so exporting the same run again reports `skipped`.
    """

    name: ClassVar[str] = "evalrdl"
    config_model: ClassVar[type[RunExportConfig]] = EvalRDLExportConfig
    worker_fpath: ClassVar[Path] = Path(__file__).with_name("_evalrdl_worker.py")

    config: EvalRDLExportConfig
    _staging: tempfile.TemporaryDirectory | None = None

    def required_packages(self) -> tuple[str, ...]:
        return (self.config.requirement,)

    def worker_timeout_s(self, payload: dict[str, Any]) -> float:
        """The wait for the verdict (when waiting) plus an allowance for the upload itself, which `timeout` excludes."""
        return UPLOAD_ALLOWANCE_S + (self.config.timeout if self.config.wait else 0)

    def export(self, artifacts: RunArtifacts) -> ExportResult:
        try:
            return super().export(artifacts)
        finally:
            if self._staging is not None:
                self._staging.cleanup()

    def _without_scripts(self, run_dir: Path) -> Path:
        """`run_dir`, or a directory of the same name without its Slurm scripts if it is a job's.

        The SDK cannot leave a file out and archives a symbolic link as a link, so that directory holds hard links.
        """
        submitted = _is_benchmark_dir(run_dir)
        # A partial copy can have a spooled script even after all job records are gone.
        if not submitted and not ((run_dir / ARTIFACTS_DIRNAME).is_dir() and (run_dir / LOGS_DIRNAME).is_dir()):
            return run_dir
        outputs = (run_dir / ARTIFACTS_DIRNAME, run_dir / MODEL_CALLS_DIRNAME)
        # Inside the run's directory, so that the files can be linked.
        parent = run_dir if os.access(run_dir, os.W_OK | os.X_OK) else None
        self._staging = tempfile.TemporaryDirectory(prefix=_STAGING_PREFIX, dir=parent)
        staged, left_out = Path(self._staging.name, run_dir.name), []
        _link_tree(run_dir, staged, left_out, outputs, submitted=submitted)
        if not submitted and not left_out:
            # Keep the original path for the SDK's upload resume logic.
            self._staging.cleanup()
            self._staging = None
            return run_dir
        logger.info("Left out of the upload (Slurm scripts and unreadable files): %s", ", ".join(sorted(left_out)))
        return staged

    def build_payload(self, artifacts: RunArtifacts, workdir: Path) -> dict[str, Any]:
        """Describe the upload for the worker.

        A run's directory is uploaded as it is, because everything in it is part of the run (the rollouts and their
        sidecars, health reports, model-call captures, benchmark-specific files). Only the Slurm scripts of a
        submitted job are left out: they are owner-only. The saved config and the aggregate metrics are still
        required first, as Gym's own rule for a complete run.
        """
        unexportable = unexportable_reason(artifacts)
        if unexportable is not None:
            raise ExportPreparationError(unexportable)
        # `absolute`, not `resolve`: a symlinked rollouts file must not move the upload to its target's directory.
        rollouts = artifacts.rollouts_jsonl_fpath.absolute()
        # Beside a submitted job's rollouts are its telemetry, logs and other exports, which belong to the run too.
        run_dir = (self.config.run_dir or artifacts.bench_dir or rollouts.parent).absolute()
        # Resolve only directories. A symlinked rollouts file still belongs to the directory holding the link.
        root = run_dir.resolve()
        directory = rollouts.parent.resolve()
        if not rollouts.is_relative_to(run_dir) or not directory.is_relative_to(root):
            raise ExportPreparationError(f"`run_dir` {run_dir} does not contain the rollouts file {rollouts}.")
        # An override above the benchmark could upload other benchmarks and the private submission config.
        while directory != root:
            if _is_benchmark_dir(directory):
                raise ExportPreparationError(f"`run_dir` must stay within the benchmark directory {directory}.")
            directory = directory.parent
        others = sorted(
            path.name
            for path in rollouts.parent.glob("*rollouts.jsonl")
            if path.name != rollouts.name and (path.name == "rollouts.jsonl" or path.name.endswith("_rollouts.jsonl"))
        )
        if others:
            raise ExportPreparationError(
                f"{rollouts.parent} also holds {', '.join(others)}. EvalRDL reads a directory as one run, so these "
                "would be mixed into it; keep each run in a directory of its own."
            )
        try:
            run_dir = self._without_scripts(run_dir)
        except OSError as exc:
            raise ExportPreparationError(f"Could not collect the files in {run_dir}: {exc}") from exc
        config = self.config
        return {
            "run_dir": str(run_dir),
            "label": config.label,
            "tags": list(config.tags),
            "meta": config.meta,
            "parallel": config.parallel,
            "wait": config.wait,
            "timeout": config.timeout,
            "url": config.url,
        }
