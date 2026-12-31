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
from pathlib import Path


_FAILURES_SUFFIX = "_failures"


def failures_path_for(output_fpath: Path) -> Path:
    return output_fpath.with_name(output_fpath.stem + _FAILURES_SUFFIX + ".jsonl")


def resubmit_offset_path_for(output_fpath: Path) -> Path:
    """Where `gym eval resubmit` records the failures sidecar's line count; failures before it no longer count."""
    return output_fpath.with_name(output_fpath.stem + "_resubmit_offset")


def attempt_extension_path_for(output_fpath: Path) -> Path:
    """Where `gym eval resubmit --recover --extend-attempts N` records the attempts it added to every rollout's cap."""
    return output_fpath.with_name(output_fpath.stem + "_attempt_extension")


def judge_extension_journal_path_for(output_fpath: Path) -> Path:
    """Where `gym eval resubmit --recover --extend-judge-attempts N` journals the judge attempts it added, one line per
    extension with its reason: beside the rollouts file and named after it, like the attempt extension.

    `results/rollouts.jsonl` -> `results/rollouts_judge_extension_journal.jsonl`.
    """
    return output_fpath.with_name(output_fpath.stem + "_judge_extension_journal.jsonl")


def rerun_masked_journal_path_for(output_fpath: Path) -> Path:
    """Where `gym eval resubmit --recover --rerun-masked-without-artifact` journals the operator's approval to run again
    masked results that kept a saved answer but have neither a gradeable artifact nor a grade: beside the rollouts file
    and named after it, like the attempt extension, so two rollouts files in one directory never share approvals.

    `results/rollouts.jsonl` -> `results/rollouts_rerun_masked_journal.jsonl`.
    """
    return output_fpath.with_name(output_fpath.stem + "_rerun_masked_journal.jsonl")


# The journal beside a run's rollouts file, which a resubmit writes and the Store reads.
RERUN_MASKED_JOURNAL_NAME = rerun_masked_journal_path_for(Path("rollouts.jsonl")).name


def materialized_path_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_materialized_inputs.jsonl`."""
    return output_fpath.with_stem(output_fpath.stem + "_materialized_inputs").with_suffix(".jsonl")


def aggregate_metrics_path_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_aggregate_metrics.json`.

    Mirrors how rollout collection and reverification name the file they write, so consumers
    (e.g. `gym eval compare`) derive the same path the writers produced.
    """
    return output_fpath.with_stem(output_fpath.stem + "_aggregate_metrics").with_suffix(".json")


def agent_complete_dir_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_agent_complete/`.

    A run of several agents writes one `<agent>.json` here as soon as that agent's last rollout is
    scored, ahead of the run-wide aggregate metrics, which are written only when every agent is done.
    """
    return output_fpath.with_stem(output_fpath.stem + "_agent_complete").with_suffix("")


def aggregation_sources_path_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_sources.json`: the shards `gym eval aggregate` merged into it."""
    return output_fpath.with_stem(output_fpath.stem + "_sources").with_suffix(".json")


def run_summary_path_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_run_summary.json`.

    The per-run summary a Harbor run writes beside its rollouts (`nemo_gym.data.tasks.harbor.run_summary`),
    named like the other sidecars so a renamed `--output` keeps them together.
    """
    return output_fpath.with_stem(output_fpath.stem + "_run_summary").with_suffix(".json")


def task_selection_path_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_task_selection.json`: the tasks a subset run selected by id."""
    return output_fpath.with_stem(output_fpath.stem + "_task_selection").with_suffix(".json")


def resolved_config_path_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_resolved_config.yaml`."""
    return output_fpath.with_stem(output_fpath.stem + "_resolved_config").with_suffix(".yaml")


def saved_rollout_config_path(source: Path) -> Path:
    """Locate an existing run configuration for reading, including from its failures sidecar."""
    path = resolved_config_path_for(source)
    if not path.is_file() and source.stem.endswith(_FAILURES_SUFFIX):
        return resolved_config_path_for(source.with_name(source.stem.removesuffix(_FAILURES_SUFFIX) + ".jsonl"))
    return path


def exporter_run_id_path_for(output_fpath: Path, exporter: str) -> Path:
    """`results/rollouts.jsonl`, `mlflow` -> `results/rollouts_mlflow_run_id`: the run a live exporter logs to."""
    return output_fpath.with_name(f"{output_fpath.stem}_{exporter}_run_id")


def export_done_path_for(output_fpath: Path, exporter: str) -> Path:
    """`results/rollouts.jsonl`, `mlflow` -> `results/rollouts_mlflow_export_done`: set once the run was exported."""
    return output_fpath.with_name(f"{output_fpath.stem}_{exporter}_export_done")


def batch_status_path_for(output_fpath: Path) -> Path:
    """`results/math.jsonl` -> `results/math_batch_status.json`."""
    return output_fpath.with_stem(output_fpath.stem + "_batch_status").with_suffix(".json")


def provenance_path_for(output_fpath: Path) -> Path:
    """`results/rollouts.jsonl` -> `results/rollouts_provenance.json`."""
    return output_fpath.with_stem(output_fpath.stem + "_provenance").with_suffix(".json")
