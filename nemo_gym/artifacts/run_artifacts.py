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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from nemo_gym.artifacts.run_files import (
    ARTIFACTS_DIRNAME,
    EXPORTS_DIRNAME,
    JOB_MANIFEST_FILENAME,
    JOB_SCRIPT_FILENAME,
    LOGS_DIRNAME,
    MODEL_CALLS_DIRNAME,
    OTEL_DIRNAME,
)
from nemo_gym.utils.path_utils import (
    aggregate_metrics_path_for,
    export_done_path_for,
    exporter_run_id_path_for,
    failures_path_for,
    materialized_path_for,
    resolved_config_path_for,
)


# A staged collection marks each planned input its accepted partial stage omitted with the stage and its policy:
# ``{"stage_index": int, "tolerate_unresolved": bool}``. Recovery counts such a row as omitted (complete by the stage's
# policy, never planned again), and the export receipt carries the same count.
ACCEPTED_STAGE_OMISSION = "accepted_stage_omission"


def accepted_stage_omission(row: Mapping[str, object]) -> Optional[str]:
    """The stage and policy that omitted a planned row, e.g. "(stage_index 1, tolerate_unresolved)", else None."""
    marker = row.get(ACCEPTED_STAGE_OMISSION)
    if not isinstance(marker, Mapping) or type(marker.get("stage_index")) is not int:
        return None
    tolerate = ", tolerate_unresolved" if marker.get("tolerate_unresolved") is True else ""
    return f"(stage_index {marker['stage_index']}{tolerate})"


def is_slurm_script(path: Path, *, gym_only: bool) -> bool:
    """Identify scripts by their header, even when a copy has a different name.

    Without a submission record, require the job name and working directory directives Gym renders together.
    """
    with path.open("rb") as stream:
        head = stream.read(4096)
    if not head.startswith(b"#!") or b"\n#SBATCH" not in head:
        return False
    return not gym_only or (b"\n#SBATCH --job-name=gym-" in head and b"\n#SBATCH --chdir=" in head)


def has_gym_job_script(bench_dir: Path) -> bool:
    """A task may itself produce a file named job.sh. Its name alone cannot expand the upload directory."""
    script = bench_dir / JOB_SCRIPT_FILENAME
    if script.is_symlink() or not script.is_file():
        return False
    try:
        return is_slurm_script(script, gym_only=True)
    except PermissionError:
        # The job's script is owner-only. Another reader needs the submission manifest.
        return False


@dataclass(frozen=True)
class RunArtifacts:
    """The files `gym eval run` leaves for one run, all derived from the rollouts file's path.

    Paths are derived, not checked: any of the sidecars may be missing (for example a run from before
    `resolved_config` was saved), and it is up to each exporter to decide which ones it requires.
    """

    rollouts_jsonl_fpath: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "rollouts_jsonl_fpath", Path(self.rollouts_jsonl_fpath))

    @property
    def bench_dir(self) -> Path | None:
        """The benchmark's directory in a submitted job, or None for a run that is not part of one.

        A submitted job keeps the rollouts in `<job>/<benchmark>/artifacts/`, and its telemetry, logs and exports beside
        that directory. A directory that is only named `artifacts` may sit in a folder with unrelated files, so the
        layout is identified by the submission's manifest or, where that is out of sight (the job's own container mounts
        the benchmark's directory alone), by Gym's generated Slurm script and the logs directory.
        """
        artifacts_dir = self.rollouts_jsonl_fpath.absolute().parent
        bench_dir = artifacts_dir.parent
        if artifacts_dir.name != ARTIFACTS_DIRNAME:
            return None
        is_job = (bench_dir.parent / JOB_MANIFEST_FILENAME).is_file() or (
            (bench_dir / LOGS_DIRNAME).is_dir() and has_gym_job_script(bench_dir)
        )
        return bench_dir if is_job else None

    @property
    def artifacts_dir(self) -> Path:
        return self.rollouts_jsonl_fpath.parent

    @property
    def otel_dir(self) -> Path | None:
        return self._beside_artifacts(OTEL_DIRNAME)

    @property
    def model_calls_dir(self) -> Path | None:
        """Where a submitted job captures model calls by default. A run that sets its own directory is not reflected."""
        return self._beside_artifacts(MODEL_CALLS_DIRNAME)

    @property
    def exports_dir(self) -> Path | None:
        return self._beside_artifacts(EXPORTS_DIRNAME)

    def _beside_artifacts(self, name: str) -> Path | None:
        bench_dir = self.bench_dir
        return None if bench_dir is None else bench_dir / name

    @property
    def failures_jsonl_fpath(self) -> Path:
        return failures_path_for(self.rollouts_jsonl_fpath)

    @property
    def materialized_inputs_jsonl_fpath(self) -> Path:
        return materialized_path_for(self.rollouts_jsonl_fpath)

    @property
    def aggregate_metrics_json_fpath(self) -> Path:
        return aggregate_metrics_path_for(self.rollouts_jsonl_fpath)

    @property
    def resolved_config_yaml_fpath(self) -> Path:
        return resolved_config_path_for(self.rollouts_jsonl_fpath)

    def exporter_run_id_fpath(self, exporter: str) -> Path:
        """The run a live exporter logged this run to. It exists once the run opened, whether or not it finished."""
        return exporter_run_id_path_for(self.rollouts_jsonl_fpath, exporter)

    def export_done_fpath(self, exporter: str) -> Path:
        """Receipt written after verified delivery of the whole run, either live or by a post-run export."""
        return export_done_path_for(self.rollouts_jsonl_fpath, exporter)
