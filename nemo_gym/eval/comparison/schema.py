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
"""Config and result schema for `gym eval compare`.

Agent selectors and aggregate overrides follow source order. Pooling several runs of one
checkpoint produces one candidate in the report. With multiple checkpoints and
`--all-candidates`, each comparison pairs the baseline with one checkpoint in input order.
"""

import errno
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, computed_field, model_validator

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.config_types import BaseNeMoGymCLIConfig


ReportFormat = Literal["md", "json", "both"]
_Nonblank = Annotated[str, Field(pattern=r"\S")]
_RunGroup = Annotated[list[_Nonblank], Field(min_length=1)]

# An ordinary comparison has one candidate side. Additional checkpoints trigger selection.
MAX_CANDIDATES = 1

# Flips shown per direction in the markdown table, and the cap `diff.py` uses to decide which
# flips' per-repeat reward lists are worth keeping in the JSON. Shared so the two can't drift.
MAX_FLIPS_SHOWN = 10


def _read_path_list(value: object) -> object:
    """Read CLI list notation, preserving paths such as 001 and true as literal strings."""
    if isinstance(value, str) and value.startswith("["):
        try:
            return yaml.load(value, Loader=yaml.BaseLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid bracketed list of rollout paths: {exc}") from exc
    return value


class ComparisonConfig(BaseNeMoGymCLIConfig):
    """Compare baseline and candidate eval runs, optionally pooling independent collections.

    Reads each run's metrics from its `<stem>_aggregate_metrics.json`, derived from the rollouts JSONL
    path you pass, and writes `compare_report.md` and/or `compare_report.json`. The rollouts JSONL is
    read only for the agent and policy model server its records name, which the check of the run's
    other models, such as a judge, in its `<stem>_provenance.json` needs. When
    a legacy aggregate lacks repeat statistics, they are reconstructed in memory from its embedded
    rollout summaries for this comparison.

    Examples:

    ```bash
    gym eval compare \
        --baseline outputs/run_a/rollouts.jsonl \
        --candidates outputs/run_b/rollouts.jsonl

    gym eval compare \
        --baseline-runs outputs/b1/rollouts.jsonl,outputs/b2/rollouts.jsonl \
        --candidate-runs outputs/c1/rollouts.jsonl,outputs/c2/rollouts.jsonl
    ```

    To point at metrics files that do not follow the `<stem>_aggregate_metrics.json` convention,
    use --baseline-agg-metrics, --baseline-runs-agg-metrics and --candidates-agg-metrics
    in the corresponding source order. Each pooled repeat is an equally weighted observation.
    """

    baseline_rollouts_jsonl_fpath: Optional[str] = Field(
        default=None,
        description="Baseline run's rollouts JSONL, as passed to `gym eval run --output`. Used to derive "
        "`<stem>_aggregate_metrics.json` and `<stem>_provenance.json`; the JSONL itself is read only for the agent "
        "and policy model server its records name.",
    )
    candidate_rollouts_jsonl_fpaths: Annotated[list[str | _RunGroup], BeforeValidator(_read_path_list)] = Field(
        default_factory=list,
        description="Candidate rollout paths in checkpoint order. Group independent runs of the same checkpoint "
        "in a nested list.",
    )
    baseline_rollouts_jsonl_fpaths: Annotated[list[str], BeforeValidator(_read_path_list)] | None = Field(
        default=None,
        min_length=1,
        description="Independent baseline runs to pool (--baseline-runs or a bracketed --baseline).",
    )
    pooled_candidate_rollouts_jsonl_fpaths: Optional[List[str]] = Field(
        default=None,
        min_length=1,
        description="Independent candidate runs to pool as one candidate (--candidate-runs). "
        "Mutually exclusive with --candidates.",
    )
    baseline_aggregate_metrics_fpath: Optional[str] = Field(
        default=None,
        description="Override for the baseline's aggregate-metrics JSON. Defaults to the "
        "`<stem>_aggregate_metrics.json` sibling of baseline_rollouts_jsonl_fpath.",
    )
    baseline_aggregate_metrics_fpaths: Optional[List[str]] = Field(
        default=None,
        description="Aggregate-metrics overrides, one per --baseline-runs source in the same order.",
    )
    candidate_aggregate_metrics_fpaths: Optional[List[str]] = Field(
        default=None,
        description="One aggregate-metrics override per candidate rollout path in input order.",
    )

    all_candidates: bool = Field(
        default=False,
        description="Report each checkpoint against the baseline in input order.",
    )
    candidates_without_runs: int = Field(
        default=0,
        ge=0,
        le=2**64 - 1,
        strict=True,
        description="Number of additional screened checkpoints with no supplied results.",
    )
    maximize: _Nonblank | None = Field(
        default=None, description="Select the checkpoint with the highest metric value."
    )
    minimize: _Nonblank | None = Field(default=None, description="Select the checkpoint with the lowest metric value.")
    screening_report: Path | None = Field(
        default=None, description="Screening comparison JSON to confirm with fresh repeats of the selected checkpoint."
    )

    agent_name: Optional[str] = Field(
        default=None,
        description="Agent to compare on every side. When unset, compares every agent name present in all "
        "runs. Overridden by baseline_agent_name, baseline_agent_names or candidate_agent_names.",
    )
    baseline_agent_name: Optional[str] = Field(
        default=None,
        description="Agent to read from every baseline source. Takes precedence over agent_name.",
    )
    baseline_agent_names: Optional[List[str]] = Field(
        default=None,
        description="Agent names in pooled baseline source order. When comparing several checkpoints or selecting "
        "the best, you can name just the files with multiple entries. Overrides baseline_agent_name and agent_name.",
    )
    candidate_agent_names: Optional[List[str]] = Field(
        default=None,
        description="Agent names in candidate source order. When comparing several checkpoints or selecting the best, "
        "you can name just the files with multiple entries. Takes precedence over agent_name.",
    )

    output_dirpath: Optional[str] = Field(
        default=None,
        description="Directory to write the comparison report into. Defaults to the last candidate source's "
        "directory. Created if absent; existing report files are overwritten.",
    )
    report_format: ReportFormat = Field(
        default="both",
        description="Which report artifacts to write: `md`, `json`, or `both`.",
    )
    confidence_level: float = Field(
        default=0.95,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        description="Confidence level for candidate-minus-baseline intervals, as a fraction between 0 and 1. "
        "Side intervals stay at 95% and are recomputed for pooled sides.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_bracketed_baseline(cls, data: object) -> object:
        """Route a bracketed baseline through the same options and validation as --baseline-runs."""
        if not isinstance(data, Mapping):
            return data
        baseline = data.get("baseline_rollouts_jsonl_fpath")
        if not isinstance(baseline, str) or not (baseline.startswith("[") and baseline.endswith("]")):
            return data
        # A previously usable literal path (including an aggregate override) keeps its original meaning.
        from nemo_gym.eval.comparison.loading import resolve_aggregate_metrics_fpath

        try:
            if (
                _resolve_under_cwd_or_install(baseline).is_file()
                or resolve_aggregate_metrics_fpath(baseline, data.get("baseline_aggregate_metrics_fpath")).is_file()
            ):
                return data
        except OSError as exc:
            # A large list can be longer than a single filesystem path.
            if exc.errno != errno.ENAMETOOLONG:
                raise
        if data.get("baseline_rollouts_jsonl_fpaths") is not None:
            raise ValueError("Give exactly one of --baseline or --baseline-runs.")
        return {**data, "baseline_rollouts_jsonl_fpath": None, "baseline_rollouts_jsonl_fpaths": baseline}

    @property
    def selection_metric(self) -> str | None:
        """Metric used to rank checkpoints, including the default for a screen."""
        if self.maximize is not None or self.minimize is not None:
            return self.maximize or self.minimize
        if self.candidates_without_runs > 0 or len(self.candidate_rollouts_jsonl_fpaths) > MAX_CANDIDATES:
            return "mean/reward"
        return None

    @property
    def selection_direction(self) -> Literal["maximize", "minimize"] | None:
        """Ranking direction, or None for an ordinary baseline comparison."""
        if self.selection_metric is None:
            return None
        return "minimize" if self.minimize is not None else "maximize"

    @property
    def candidate_groups(self) -> list[str | list[str]] | None:
        """Supplied checkpoints in input order when selection is requested or implied."""
        if self.selection_metric is None:
            return None
        if self.pooled_candidate_rollouts_jsonl_fpaths is not None:
            return [self.pooled_candidate_rollouts_jsonl_fpaths]
        return self.candidate_rollouts_jsonl_fpaths

    @model_validator(mode="after")
    def _check_candidate_parallel_lists(self) -> "ComparisonConfig":
        if self.maximize is not None and self.minimize is not None:
            raise ValueError("Give only one of --maximize or --minimize.")
        if (self.baseline_rollouts_jsonl_fpath is not None) == (self.baseline_rollouts_jsonl_fpaths is not None):
            raise ValueError("Give exactly one of --baseline or --baseline-runs.")
        if bool(self.candidate_rollouts_jsonl_fpaths) == (self.pooled_candidate_rollouts_jsonl_fpaths is not None):
            raise ValueError("Give exactly one of --candidates or --candidate-runs.")
        match self.candidate_rollouts_jsonl_fpaths:
            case [list() as runs]:
                # The sole checkpoint is a pool, just as if it were supplied with --candidate-runs.
                self.pooled_candidate_rollouts_jsonl_fpaths = runs
                self.candidate_rollouts_jsonl_fpaths = []
        candidate_groups = self.candidate_groups
        if self.screening_report is not None and (candidate_groups is not None or self.all_candidates):
            raise ValueError(
                "--screening-report confirms one fixed candidate using the recorded selection metric. "
                "Supply one checkpoint and omit --maximize, --minimize, --all-candidates and --candidates-without-runs."
            )
        if self.baseline_rollouts_jsonl_fpaths is None:
            if self.baseline_aggregate_metrics_fpaths is not None or self.baseline_agent_names is not None:
                raise ValueError("baseline_aggregate_metrics_fpaths and baseline_agent_names require --baseline-runs.")
        else:
            if self.baseline_aggregate_metrics_fpath is not None:
                raise ValueError("Use baseline_aggregate_metrics_fpaths with --baseline-runs.")
            for field_name in ("baseline_aggregate_metrics_fpaths", "baseline_agent_names"):
                value = getattr(self, field_name)
                if candidate_groups is not None and field_name == "baseline_agent_names":
                    continue  # The entry resolver also accepts names for just the ambiguous files.
                if value is not None and len(value) != len(self.baseline_rollouts_jsonl_fpaths):
                    raise ValueError(
                        f"{field_name} must have one entry per --baseline-runs source, in the same order."
                    )
        candidate_source_count = len(
            self.pooled_candidate_rollouts_jsonl_fpaths or self.candidate_rollouts_jsonl_fpaths
        )
        if candidate_groups is not None:
            if any(isinstance(group, str) and not group.strip() for group in candidate_groups):
                raise ValueError("--candidates requires a nonempty rollout path for each checkpoint.")
            candidate_source_count = sum(len(group) if isinstance(group, list) else 1 for group in candidate_groups)
        for field_name, value in (
            ("candidate_agent_names", self.candidate_agent_names),
            ("candidate_aggregate_metrics_fpaths", self.candidate_aggregate_metrics_fpaths),
        ):
            if candidate_groups is not None and field_name == "candidate_agent_names":
                continue  # The entry resolver checks names against the loaded candidate files.
            if value is not None and len(value) != candidate_source_count:
                raise ValueError(
                    f"{field_name} has {len(value)} entries but {candidate_source_count} candidate run(s) were given. "
                    "Give one entry per candidate source, in the same order."
                )
        return self


class MetricValue(BaseModel):
    """One side's reading of a metric, plus whatever uncertainty the run recorded for it."""

    value: float
    # `ci_{low,high}_95_across_repeats/<metric>`: written for eligible point metrics,
    # including benchmark-defined metrics, on runs with >= 2 repeat values.
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    se_across_repeats: Optional[float] = None
    mean_across_repeats: Optional[float] = None
    # `<metric>/std_err_across_runs` from compute_pass_majority_metrics: carried through for the
    # statistics layer, deliberately not turned into an interval here.
    std_err_across_runs: Optional[float] = None


class CandidateMetricValue(MetricValue):
    """A candidate's reading, plus its movement from the baseline."""

    delta: Optional[float] = None
    delta_pct: Optional[float] = None
    # Two-sided Welch t-interval for candidate minus baseline, computed from each run's
    # repeat-level values. Only available when both runs have `mean_across_repeats/<metric>`.
    delta_ci_low: Optional[float] = None
    delta_ci_high: Optional[float] = None
    expected_selection_bias: float | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Signed worst-case expected bias on the selection metric, assuming equal true scores "
            "and treating the estimated standard errors as fixed."
        ),
    )


class MetricRow(BaseModel):
    metric: str
    is_key_metric: bool
    # "baseline" and/or "candidate[i]", where i is the zero-based index in ComparisonResult.candidates.
    present_in: List[str]
    baseline: Optional[MetricValue] = None
    # Values within this comparison. For a baseline/checkpoint pair, element 0 holds the checkpoint's value.
    candidates: List[Optional[CandidateMetricValue]] = Field(default_factory=list)


class FlipTaskId(BaseModel):
    """The task ID (`_ng_task_id`) of a flip's task in the baseline, when the runs' tasks were matched by task ID."""

    taskset: str
    task_id: str


class TaskFlip(BaseModel):
    # The baseline's task index, whichever way the tasks were matched.
    task_index: int
    baseline_score: float
    candidate_score: float
    delta: float
    direction: Literal["pass_to_fail", "fail_to_pass", "changed"]
    # Per-repeat rewards from `rollout_infos`, purely illustrative -- counts never depend on them.
    baseline_rewards: Optional[List[float]] = None
    candidate_rewards: Optional[List[float]] = None
    # Set when the tasks were matched by task ID.
    task_id: Optional[FlipTaskId] = None


class FlipSummary(BaseModel):
    # Zero-based index of the checkpoint in ComparisonResult.candidates.
    candidate_index: int
    mode: Literal["binary", "continuous", "unavailable"]
    reason: Optional[str] = None
    # How the runs' tasks were matched: by task ID when both runs record one for every scored task, else by task
    # index. None when the flips are unavailable.
    matched_by: Optional[Literal["task_id", "task_index"]] = None
    # Why the tasks were matched by task index: neither run records task IDs, or only one does, as when a run is
    # compared with one aggregated before aggregates recorded them. None otherwise.
    index_matching_reason: Optional[str] = None
    field: str = "reward"
    common_task_count: int = 0
    baseline_only_task_count: int = 0
    candidate_only_task_count: int = 0
    # None in continuous mode, where there is no pass/fail notion to flip.
    pass_to_fail_count: Optional[int] = None
    fail_to_pass_count: Optional[int] = None
    tied_count: Optional[int] = None
    unchanged_count: Optional[int] = None
    net: Optional[int] = None
    flips: List[TaskFlip] = Field(default_factory=list)


class AgentComparison(BaseModel):
    baseline_agent: str
    candidate_agents: List[str]
    baseline_task_count: int
    candidate_task_counts: List[int]
    baseline_repeat_count: Optional[int] = None
    candidate_repeat_counts: List[Optional[int]] = Field(default_factory=list)
    metrics: List[MetricRow] = Field(default_factory=list)
    flips: List[FlipSummary] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)
    candidate_index: int | None = Field(
        default=None,
        ge=0,
        exclude_if=lambda value: value is None,
        description="Zero-based index in ComparisonResult.candidates when reporting multiple checkpoint comparisons.",
    )


class RunFile(BaseModel):
    """Parsed aggregates indexed by agent; pooled paths represent the first of authoritative `sources`."""

    model_config = ConfigDict(frozen=True)

    role: Literal["baseline", "candidate"]
    index: int = 0
    rollouts_jsonl_fpath: Path
    aggregate_metrics_fpath: Path
    # The whole parsed payload. Typed `Any` so pydantic does not walk a multi-megabyte file, and
    # excluded so the report references the run rather than embedding its input.
    entries_by_agent: Dict[str, Any] = Field(default_factory=dict, exclude=True, repr=False)
    sources: List["RunSource"] = Field(default_factory=list)
    # The run's task selection record (`rollouts_task_selection.json`) when it ran a subset of the tasks by id.
    task_selection: Optional[Dict[str, Any]] = None

    def input_paths(self) -> set[Path]:
        """Resolved rollout and aggregate paths from all contributing sources."""
        return {
            path.resolve()
            for source in (self.sources or [self])
            for path in (source.rollouts_jsonl_fpath, source.aggregate_metrics_fpath)
        }

    @computed_field
    @property
    def label(self) -> str:
        """Short display name for the run: the directory its rollouts live in, marked when it ran a subset."""
        if self.sources:
            return f"pooled ({len(self.sources)} sources)"
        name = self.rollouts_jsonl_fpath.parent.name or self.rollouts_jsonl_fpath.stem
        if self.task_selection is None:
            return name
        digest = self.task_selection.get("task_ids_sha256")
        return f"{name} [subset {digest[:12] if isinstance(digest, str) else 'unknown'}]"

    @computed_field
    @property
    def agent_names(self) -> List[str]:
        return sorted(self.entries_by_agent)


class RunSource(BaseModel):
    """An input artifact contributing independent repeats to a pooled side."""

    model_config = ConfigDict(frozen=True)

    rollouts_jsonl_fpath: Path
    aggregate_metrics_fpath: Path
    selected_agents: List[str] = Field(default_factory=list)
    repeat_counts_by_agent: Dict[str, Optional[int]] = Field(
        default_factory=dict, description="Recorded repeat rows, including accounting-only repeats."
    )
    scored_repeat_counts_by_agent: Dict[str, int] = Field(default_factory=dict)
    task_counts_by_agent: Dict[str, int] = Field(default_factory=dict)


class SelectionCandidate(BaseModel):
    """Source files, selected entries and full-precision selection metric for one checkpoint."""

    run_paths: list[Path]
    aggregate_metrics_paths: list[Path]
    agents: list[str]
    score: float | None = Field(allow_inf_nan=False)
    standard_error: float | None = Field(ge=0, allow_inf_nan=False)
    exclusion_reason: str | None = Field(default=None, exclude_if=lambda value: value is None)


class CheckpointSelection(BaseModel):
    """Outcome of ranking the input checkpoints. All indices refer to input order, starting at zero."""

    metric: str
    direction: Literal["maximize", "minimize"]
    candidates: list[SelectionCandidate]
    winner_index: int
    tied_indices: list[int]

    candidates_without_runs: int = Field(default=0, ge=0, exclude_if=lambda value: value == 0)
    imputed_standard_error: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )

    @computed_field
    @property
    def competed(self) -> int:
        """Number of checkpoints with a finite score on the chosen metric."""
        return sum(candidate.score is not None for candidate in self.candidates)

    @computed_field
    @property
    def excluded_indices(self) -> list[int]:
        """Checkpoints excluded because they have no finite selection score."""
        return [i for i, candidate in enumerate(self.candidates) if candidate.score is None]

    @computed_field
    @property
    def missing_standard_error_indices(self) -> list[int]:
        """Supplied competitors without an estimated standard error for their score."""
        return [
            i
            for i, candidate in enumerate(self.candidates)
            if candidate.score is not None and candidate.standard_error is None
        ]


class CheckpointConfirmation(BaseModel):
    """Observed deltas and the screening report's signed bias estimate, in the selection metric's units."""

    screening_report: Path
    metric: str
    screening_delta: float
    confirmation_delta: float
    drop: float
    expected_selection_bias: float | None = None


class ComparisonResult(BaseModel):
    """The machine-readable artifact written as `compare_report.json`."""

    schema_version: Literal["1"] = "1"
    generated_at: str
    nemo_gym_version: str
    command: str
    confidence_level: float = Field(
        default=0.95,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        description="Confidence level of delta intervals. Side intervals stay at 95%, recomputed for pooled sides.",
    )
    baseline: RunFile
    candidates: List[RunFile]
    comparisons: List[AgentComparison] = Field(default_factory=list)
    skipped_agents: Dict[str, List[str]] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    notes: list[str] = Field(
        default_factory=list,
        description="Run-level observations that are not warnings, such as a check that could not run.",
    )
    selection: CheckpointSelection | None = Field(default=None, exclude_if=lambda value: value is None)
    selection_unavailable_reason: str | None = Field(default=None, exclude_if=lambda value: value is None)
    confirmation: CheckpointConfirmation | None = Field(default=None, exclude_if=lambda value: value is None)
    resolved_baseline_paths: dict[Path, Path] | None = Field(
        default=None,
        exclude_if=lambda paths: paths is None,
        description="Baseline rollout and aggregate paths mapped to their targets at load time.",
    )
    resolved_input_paths: list[Path] | None = Field(
        default=None,
        min_length=1,
        exclude_if=lambda value: value is None,
        description="Resolved input paths, including the screening report and its inputs for confirmations.",
    )

    def input_paths(self) -> set[Path]:
        """Return the resolved input paths, resolving the saved paths if the report did not record them."""
        if self.resolved_input_paths is not None:
            return set(self.resolved_input_paths)
        paths = {path for run in (self.baseline, *self.candidates) for path in run.input_paths()}
        if self.selection is not None:
            for candidate in self.selection.candidates:
                paths.update(path.resolve() for path in (*candidate.run_paths, *candidate.aggregate_metrics_paths))
        if self.confirmation is not None:
            paths.add(self.confirmation.screening_report.resolve())
        return paths
