# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import json
import warnings
from abc import abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from itertools import chain, count
from math import sqrt
from pathlib import Path
from shutil import copyfileobj
from typing import Any, ClassVar, Dict, List, Literal, Optional, Self, Tuple, Union

from devtools import pprint
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError
from tqdm.auto import tqdm

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.config_types import (
    AGENT_REF_KEY,
    AgentWithoutEnvironmentServerError,
    AmbiguousEnvironmentServerError,
    BaseNeMoGymCLIConfig,
    BenchmarkDatasetConfig,
    DatasetConfig,
    DatasetType,
    DownloadJsonlDatasetGitlabConfig,
    DownloadJsonlDatasetHuggingFaceConfig,
    ServerInstanceConfig,
)
from nemo_gym.config.global_config import (
    ATTEMPT_INDEX_KEY_NAME,
    ENVIRONMENT_ROUTING_MODE_KEY_NAME,
    ENVIRONMENT_SERVER_NAME_KEY_NAME,
    ENVIRONMENT_SERVER_ROUTES_KEY_NAME,
    ENVIRONMENT_SERVER_TYPE_KEY_NAME,
    HF_TOKEN_KEY_NAME,
    ROLLOUT_ID_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    SKIP_TOKEN_CAPTURE_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
    TASKSET_STAMP_KEY_NAME,
    ConfigError,
    ConflictingAgentPinsError,
    GlobalConfigDictParser,
    environment_server_for_agent,
    environment_server_for_row,
    environment_servers_by_agent,
    get_first_server_config_dict,
    get_global_config_dict,
    resolve_dataset_agent,
    task_source_agent,
)
from nemo_gym.core.episode_types import TaskId, is_materialized_task_row
from nemo_gym.data.dataset_metrics import (
    DatasetMetricHook,
    DatasetMetricsHookError,
    DatasetMetricValue,
    load_dataset_metrics_hook,
)
from nemo_gym.data.gitlab_utils import download_jsonl_dataset
from nemo_gym.data.hf_utils import (
    download_hf_dataset_as_jsonl,
)
from nemo_gym.data.prompt import apply_prompt_to_row, load_prompt_config, validate_prompt_compatibility
from nemo_gym.data.task_data import (
    SERVER_DIR_MARKERS,
    TaskDataSchemaError,
    TaskDataValidationReport,
    TaskDataValidator,
    find_server_dir,
    load_task_data_schema,
)
from nemo_gym.data.task_input import (
    TaskInputContract,
    TaskInputLookup,
    TaskInputModuleError,
    find_task_input_contract,
)
from nemo_gym.data.task_materialization import materialize_task, require_row_in_taskset
from nemo_gym.server_runtime.base_resources_server import BaseRunRequest


def _ref_name(ref: Any) -> Optional[str]:
    """The ``name`` of a server reference given as a mapping, a model or nothing."""
    name = ref.get("name") if isinstance(ref, (dict, DictConfig)) else getattr(ref, "name", None)
    return name if isinstance(name, str) else None


class TrainDataProcessorConfig(BaseNeMoGymCLIConfig):
    """
    Prepare and validate training data, generating metrics and statistics for datasets.

    Examples:

    ```bash
    config_paths="resources_servers/example_multi_step/configs/example_multi_step.yaml,\\
    responses_api_models/openai_model/configs/openai_model.yaml"
    gym dataset collate "+config_paths=[${config_paths}]" \
        +output_dirpath=data/example_multi_step \
        +mode=example_validation
    ```
    """

    output_dirpath: str = Field(description="Directory path where processed datasets and metrics will be saved.")
    mode: Union[Literal["train_preparation"], Literal["example_validation"]] = Field(
        description="Processing mode: 'train_preparation' prepares train/validation datasets for training, 'example_validation' validates example data for PR submission."
    )
    should_download: bool = Field(
        default=False,
        description="Whether to automatically download missing datasets from remote registries (default: False).",
    )
    data_source: Literal["gitlab", "huggingface"] = Field(
        default="huggingface",
        description="Where to download missing datasets from: 'gitlab' (NVIDIA internal) or 'huggingface' (external).",
    )
    overwrite_metrics_conflicts: bool = Field(
        default=False, description="Whether or not to overwrite metrics conflicts."
    )
    num_repeats: Optional[Union[int, Dict[str, int]]] = Field(
        default=None, description="Rollouts per task from `--num-repeats`; when set, it replaces each dataset's own."
    )
    task_data_validation: Literal["off", "warn", "error", "auto"] = Field(
        default="auto",
        description=(
            "Validate each dataset row against the request model of the server that receives it and against "
            "the owning server's task_data.py schema during collation. 'warn' prints a per-file report, 'error' fails collation on invalid "
            "rows, 'off' skips the task_data.py check and both reports (rows that fail the request check "
            "are still left out of the metrics). The default 'auto' resolves to 'error' in "
            "example_validation mode (the repo's PR gate, where all committed data is known "
            "clean) and 'warn' in train_preparation mode (user datasets must not break "
            "mid-pipeline). Servers without a task_data.py are always skipped."
        ),
    )
    environment_server_routes: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Environment Server per taskset, as rollout collection reads it. A dataset whose taskset is listed here is "
            "collated into episode requests (`task_id` and `task_input`); any other dataset's rows stay flat, and "
            "each flat row of a dataset that declares a taskset records it in `_ng_taskset`."
        ),
    )

    @property
    def effective_task_data_validation(self) -> str:
        if self.task_data_validation != "auto":
            return self.task_data_validation
        return "error" if self.mode == "example_validation" else "warn"

    @property
    def in_scope_dataset_types(self) -> List[DatasetType]:
        if self.mode == "train_preparation":
            return ["train", "validation", "benchmark"]
        elif self.mode == "example_validation":
            return ["example"]
        else:
            raise NotImplementedError


class Accumulator(BaseModel):
    is_aggregated: bool = Field(default=False, exclude=True)

    def add(self: Self, other: Self) -> None:
        assert not self.is_aggregated
        assert not other.is_aggregated
        self._add(other)

    @abstractmethod
    def _add(self: Self, other: Self) -> None:
        pass

    def aggregate(self: Self) -> Self:
        res = self._aggregate()
        res.is_aggregated = True
        return res

    @abstractmethod
    def _aggregate(self: Self) -> Self:
        pass


class AvgMinMax(Accumulator):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    total: int = Field(serialization_alias="Total # non-null values", default=0)
    average: float = Field(serialization_alias="Average", default=0)
    min: float = Field(serialization_alias="Min", default=float("inf"))
    max: float = Field(serialization_alias="Max", default=float("-inf"))
    stddev: float = Field(serialization_alias="Standard deviation", default=0)
    # Internal state
    mean: float = Field(default=0, exclude=True)  # running value (before final average)
    M2: float = Field(default=0, exclude=True)  # sum of squared differences (for variance)

    def observe(self, x: float) -> None:
        if x < self.min:
            self.min = x
        if x > self.max:
            self.max = x

        # Update running mean and variance
        self.total += 1
        delta = x - self.mean
        self.mean += delta / self.total
        self.M2 += delta * (x - self.mean)

    def _add(self: Self, other: Self) -> None:
        # Merge accumulators
        if other.total == 0:
            return
        if self.total == 0:
            self.total = other.total
            self.mean = other.mean
            self.M2 = other.M2
            self.min = other.min
            self.max = other.max
            return

        # Merge mean and variance
        n1, n2 = self.total, other.total
        delta = other.mean - self.mean
        n = n1 + n2
        self.mean = self.mean + delta * (n2 / n)
        self.M2 = self.M2 + other.M2 + (delta * delta) * (n1 * n2 / n)
        self.total = n

        if other.min < self.min:
            self.min = other.min
        if other.max > self.max:
            self.max = other.max

    def _aggregate(self: Self) -> Self:
        def round_metric(x: float) -> float:
            if x >= 1 or x <= -1:
                return round(x, 2)
            return round(x, 3)

        n = self.total
        mean = self.mean if n > 0 else 0.0
        stddev = sqrt(self.M2 / (n - 1)) if n > 1 else 0.0

        params = {
            "total": self.total,
            "average": mean,
            "min": self.min if n > 0 else 0.0,
            "max": self.max if n > 0 else 0.0,
            "stddev": stddev,
        }

        final_params = {k: round_metric(v) if isinstance(v, float) else v for k, v in params.items()}

        return AvgMinMax(**final_params)


class StringMetrics(BaseModel):
    unique_count: int
    total_count: int


MAX_CATEGORICAL_LABELS = 100


class CategoricalMetrics(Accumulator):
    """Accumulate a bounded categorical distribution."""

    counts: Dict[str, int] = Field(default_factory=dict)
    other_count: int = Field(default=0, exclude=True)
    unique_count: int = 0
    total_count: int = 0

    def observe(self, value: str) -> None:
        if value in self.counts:
            self.counts[value] += 1
        elif len(self.counts) < MAX_CATEGORICAL_LABELS:
            self.counts[value] = 1
        else:
            self.other_count += 1
        self.unique_count = len(self.counts) + bool(self.other_count)
        self.total_count += 1

    def _add(self: Self, other: Self) -> None:
        for value, occurrences in other.counts.items():
            if value in self.counts:
                self.counts[value] += occurrences
            elif len(self.counts) < MAX_CATEGORICAL_LABELS:
                self.counts[value] = occurrences
            else:
                self.other_count += occurrences
        self.other_count += other.other_count
        self.unique_count = len(self.counts) + bool(self.other_count)
        self.total_count += other.total_count

    def _aggregate(self: Self) -> Self:
        counts = dict(sorted(self.counts.items()))
        if self.other_count:
            label = "Other" if "Other" not in counts else "Other (overflow)"
            counts[label] = self.other_count
        return CategoricalMetrics(
            counts=counts,
            unique_count=len(counts),
            total_count=self.total_count,
        )


class DatasetMetrics(Accumulator):
    model_config = ConfigDict(extra="allow")  # Allow any arbitrary fields

    number_of_examples: int = Field(serialization_alias="Number of examples", default=0)
    number_of_tasks: int = Field(serialization_alias="Number of tasks", default=0)
    number_of_tools: AvgMinMax = Field(serialization_alias="Number of tools", default_factory=AvgMinMax)
    json_dumped_number_of_words: AvgMinMax = Field(
        serialization_alias="Json-dumped number of words (proxy for token count)",
        default_factory=AvgMinMax,
    )
    task_input_json_dumped_number_of_words: AvgMinMax = Field(
        serialization_alias="Json-dumped task-input words (proxy for token count)",
        default_factory=AvgMinMax,
    )
    number_of_turns: AvgMinMax = Field(serialization_alias="Number of turns", default_factory=AvgMinMax)
    temperature: AvgMinMax = Field(serialization_alias="Temperature", default_factory=AvgMinMax)

    # TODO: Number of unique create params, Number of unique user messages, other sampling params, etc

    def _add(self: Self, other: Self) -> None:
        self.number_of_examples += other.number_of_examples
        self.number_of_tasks += other.number_of_tasks
        self.number_of_tools.add(other.number_of_tools)
        self.json_dumped_number_of_words.add(other.json_dumped_number_of_words)
        self.task_input_json_dumped_number_of_words.add(other.task_input_json_dumped_number_of_words)
        self.number_of_turns.add(other.number_of_turns)
        self.temperature.add(other.temperature)

        if other.model_extra:
            for k, v in other.model_extra.items():
                if k in DatasetMetrics.model_fields.keys():
                    continue
                current = (self.model_extra or {}).get(k)
                if isinstance(v, Accumulator) and not v.is_aggregated:
                    if current is None:
                        setattr(self, k, v.model_copy(deep=True))
                    elif isinstance(current, type(v)) and not current.is_aggregated:
                        current.add(v)
                    else:
                        raise TypeError(f"Cannot merge incompatible dataset metric {k!r}")
                    continue
                setattr(self, k, v)

    def _aggregate(self: Self) -> Self:
        extras = {}
        if self.model_extra:
            for k, v in self.model_extra.items():
                if k in DatasetMetrics.model_fields.keys():
                    continue
                extras[k] = v.aggregate() if isinstance(v, Accumulator) and not v.is_aggregated else v
        return DatasetMetrics(
            number_of_examples=self.number_of_examples,
            number_of_tasks=self.number_of_tasks,
            number_of_tools=self.number_of_tools.aggregate(),
            json_dumped_number_of_words=self.json_dumped_number_of_words.aggregate(),
            task_input_json_dumped_number_of_words=self.task_input_json_dumped_number_of_words.aggregate(),
            number_of_turns=self.number_of_turns.aggregate(),
            temperature=self.temperature.aggregate(),
            **extras,
        )

    def model_dump_for_output(self) -> Dict[str, Any]:
        """Serialize existing metrics, adding task metrics only for materialized rows."""
        exclude = {"number_of_tasks", "task_input_json_dumped_number_of_words"} if self.number_of_tasks == 0 else set()
        return self.model_dump(mode="json", by_alias=True, exclude=exclude)


def aggregate_other_metrics(metrics: Dict[str, Any], sample: Dict[str, Any]) -> None:
    """Combines misc items (those other than response/response create params) into current metrics"""
    for k, v in sample.items():
        if k in ("responses_create_params", "response"):
            continue

        values = v if isinstance(v, list) else [v]

        for item in values:
            if isinstance(item, bool):
                item = int(item)
            if isinstance(item, (int, float)):
                if k not in metrics:
                    metrics[k] = AvgMinMax()
                metrics[k].observe(item)
            elif isinstance(item, str):
                if k not in metrics:
                    metrics[k] = Counter()
                metrics[k][item] += 1


def postprocess_other_metrics(metrics: DatasetMetrics, other_metrics: Dict[str, Any]) -> None:
    """Aggregates metrics and merges current metrics (containing only AvgMinMax) with StringMetrics"""
    for k, v in other_metrics.items():
        if isinstance(v, AvgMinMax):
            setattr(metrics, k, v.aggregate())
        elif isinstance(v, Counter):
            setattr(metrics, k, StringMetrics(unique_count=len(v), total_count=sum(v.values())))


# Catalog declarations a dataset entry may carry about itself (`domain`, `verified`, `allowed_agents`): what a
# trainer and the catalog read, never a property of the rows, so they stay out of the metrics sidecar beside the
# rows. A Harbor dataset writes them into its generated entry from its `dataset.toml`, and flipping `verified`
# after baselining, widening `allowed_agents` or changing `domain` between two runs must not conflict with the
# sidecar the first run wrote.
_CATALOG_DATASET_FIELDS = frozenset({"domain", "verified", "allowed_agents"})


def _sidecar_excluded_dataset_fields(
    dataset: DatasetConfig | BenchmarkDatasetConfig, *, preparation: bool = True
) -> set[str]:
    """The entry fields left out of the metrics sidecar's record of ``dataset``.

    Agent and taskset select routing, not source data, so taskset and flat declarations of one file share its
    sidecar. Preparation (``prepare_script``, ``prepare_dependencies``) controls how a local source file is
    produced and is not a property of the rows, and defaults must not churn existing sidecars. The catalog
    declarations (``_CATALOG_DATASET_FIELDS``) are left out for the same reason.

    ``preparation`` False keeps the preparation fields: the per-split sidecar (``<split>_metrics.json`` in the
    output folder, :meth:`TrainDataProcessor.collate_samples`) has always recorded them, and
    :meth:`TrainDataProcessor._validate_aggregate_metrics` requires every key of an existing sidecar, so leaving
    them out there would reject every prepared dataset whose sidecar names them.
    """
    excluded = {"agent", "taskset", *_CATALOG_DATASET_FIELDS}
    if preparation and isinstance(dataset, DatasetConfig):
        excluded.update({"prepare_script", "prepare_dependencies", "prepare_project"})
    return excluded


def _own_task_source(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` already carries a non-empty ``task_source`` of its own."""
    task_source = row.get(TASK_SOURCE_KEY_NAME)
    return isinstance(task_source, str) and bool(task_source.strip())


def _materialized_task_parts(sample: Mapping[str, Any]) -> tuple[TaskId, Mapping[str, Any]] | None:
    if not is_materialized_task_row(sample):
        return None
    task_id = sample.get("task_id")
    task_input = sample.get("task_input")
    assert isinstance(task_id, Mapping)
    if not isinstance(task_input, Mapping):
        raise ValueError(f"task_input must be an object, got {type(task_input).__name__}")
    return TaskId.model_validate(task_id), task_input


def compute_sample_metrics(sample_dict_str: str, *, require_responses: bool = True) -> Tuple[DatasetMetrics, bool]:
    """A row's metrics, and whether the row is left out of the metrics (rejected, or not a complete run request)."""
    metrics, rejection = _compute_sample_metrics(sample_dict_str, require_responses=require_responses)
    return metrics or DatasetMetrics(), metrics is None or rejection is not None


def _validate_run_request(row: object) -> BaseRunRequest | None:
    """``row`` as a run request, or None when it omits ``responses_create_params`` and is otherwise valid.

    Some agents, such as ``toolsandbox_agent`` and ``aviary_agent``, fill in an omitted request with an empty input.
    Their request models live in their ``app.py``, which data tooling does not import.
    So a row without ``responses_create_params`` is checked as if it carried that empty request.
    Raises ``ValidationError`` when the row is not a valid run request either way.
    """
    try:
        return BaseRunRequest.model_validate(row)
    except ValidationError:
        if not isinstance(row, dict) or "responses_create_params" in row:
            raise
    BaseRunRequest.model_validate({**row, "responses_create_params": {"input": []}})
    return None


def _describe_validation_error(error: ValidationError) -> str:
    """The first error's location and message, and how many errors there were in all.

    A union field such as ``tools`` reports one error per union member, so a single misshapen tool can produce
    hundreds of errors; the first one names the field that needs fixing.
    """
    first = error.errors()[0]
    # A row that is not a JSON object fails at the top level, with no location.
    location = ".".join(str(part) for part in first["loc"]) or "row"
    return f"{location}: {first['msg']} ({error.error_count()} validation errors)"


def _compute_sample_metrics(
    sample_dict_str: str, *, require_responses: bool = True
) -> tuple[DatasetMetrics | None, str | None]:
    """A row's metrics, and why the row is rejected (None when it is not).

    The metrics are None for a row that omits ``responses_create_params`` when responses are required.
    Such a row is not rejected, since its agent may fill the request in, but it is left out of the metrics.
    """
    try:
        sample_dict = json.loads(sample_dict_str)
    except json.JSONDecodeError as e:
        return DatasetMetrics(), f"not valid JSON: {e.msg}"

    try:
        materialized_task = _materialized_task_parts(sample_dict) if isinstance(sample_dict, Mapping) else None
    except ValidationError as e:
        return DatasetMetrics(), f"invalid task row: {_describe_validation_error(e)}"
    except ValueError as e:
        return DatasetMetrics(), f"invalid task row: {e}"
    if materialized_task is not None:
        _, task_input = materialized_task
        task_input_words = AvgMinMax()
        task_input_words.observe(len(json.dumps(task_input).split()))
        return (
            DatasetMetrics(
                number_of_examples=1,
                number_of_tasks=1,
                task_input_json_dumped_number_of_words=task_input_words,
            ),
            None,
        )

    try:
        sample = _validate_run_request(sample_dict)
    except ValidationError as e:
        if not require_responses and isinstance(sample_dict, dict):
            # The selected Environment Server owns task-input validation. Response-specific
            # metrics are unavailable for these rows, but they are still dataset examples.
            return DatasetMetrics(number_of_examples=1), None
        return DatasetMetrics(), _describe_validation_error(e)
    if sample is None:
        return (None if require_responses else DatasetMetrics(number_of_examples=1)), None

    responses_create_params = sample.responses_create_params
    responses_create_params = responses_create_params.model_dump(exclude_unset=True)
    inputs = responses_create_params.get("input")

    number_of_tools_metrics = AvgMinMax()
    if responses_create_params.get("tools") is not None:
        number_of_tools = len(responses_create_params["tools"])
        number_of_tools_metrics.observe(number_of_tools)

    if isinstance(inputs, str):
        inputs = [{"role": "user", "content": inputs}]
    user_inputs = [i for i in inputs if i.get("role") == "user"] if inputs else []
    number_of_turns_metrics = AvgMinMax()
    if user_inputs:
        number_of_turns = len(user_inputs)
        number_of_turns_metrics.observe(number_of_turns)

    temperature_metrics = AvgMinMax()
    if responses_create_params.get("temperature") is not None:
        temperature = responses_create_params["temperature"]
        temperature_metrics.observe(temperature)

    json_dumped_number_of_words_metrics = AvgMinMax()
    json_dumped_number_of_words = len(json.dumps(responses_create_params).split())
    json_dumped_number_of_words_metrics.observe(json_dumped_number_of_words)

    metrics = DatasetMetrics(
        number_of_examples=1,
        number_of_tools=number_of_tools_metrics,
        json_dumped_number_of_words=json_dumped_number_of_words_metrics,
        number_of_turns=number_of_turns_metrics,
        temperature=temperature_metrics,
    )
    return metrics, None


@dataclass(frozen=True)
class _Receiver:
    """The server that receives a kind of row, and how it validates the row.

    A typed environment server validates rows with its task input module (``contract``).
    An agent, a relay, or a server whose request model is unknown validates a flat row as a ``BaseRunRequest``.
    """

    name: str
    contract: TaskInputContract | None = None
    # Why every row of this kind is refused before it reaches a server (rollout collection refuses it).
    refusal: str | None = None
    # Why task rows sent here are not checked.
    task_rows_not_checked: str | None = None
    # Why flat rows sent here are checked only as run requests, when the receiver's own model is unknown.
    run_request_only: str | None = None


def _identity_keys(row: Mapping[str, Any]) -> dict[str, Any]:
    """The collector identity a flat row keeps outside ``task_input`` when it becomes a task row."""
    return {
        key: row[key]
        for key in (
            TASK_INDEX_KEY_NAME,
            ROLLOUT_INDEX_KEY_NAME,
            ROLLOUT_ID_KEY_NAME,
            ATTEMPT_INDEX_KEY_NAME,
            SKIP_TOKEN_CAPTURE_KEY_NAME,
        )
        if key in row
    }


def _prepared_row(row: dict[str, Any], prompt_config: Any) -> tuple[dict[str, Any], bool]:
    """``row`` with the prompt template applied and any legacy ``agent_ref`` removed, and whether it had one.

    Collation and the request check both call this, then ``_as_task_row`` for a taskset's flat row.
    So the row checked is the row collation writes and rollout collection dispatches.
    """
    if prompt_config is not None:
        validate_prompt_compatibility([row], prompt_config)
        row = apply_prompt_to_row(row, prompt_config)
    had_agent_ref = row.pop(AGENT_REF_KEY, None) is not None
    return row, had_agent_ref


def _as_task_row(row: dict[str, Any], *, taskset: str, task_index: int) -> dict[str, Any]:
    """A flat row of a taskset dataset as collation writes it: a task row that keeps its collector identity.

    Collector identity stays outside ``task_data``, so shards and retries keep their capture keys after materialization.
    A row's request to skip token capture stays outside too.
    """
    identity = _identity_keys(row)
    task_row = materialize_task(row, taskset=taskset, task_index=task_index)
    task_row.update(identity)
    return task_row


def _request_rejection(row: dict[str, Any], receiver: _Receiver, *, task_source: str) -> str | None:
    """Why ``receiver`` refuses the dispatched ``row``, or None when it accepts it or it is not checked."""
    if receiver.refusal is not None:
        return receiver.refusal
    contract = receiver.contract
    try:
        if is_materialized_task_row(row):
            if receiver.task_rows_not_checked is not None:
                return None
            if contract is None or contract.task is None:
                return (
                    f"{receiver.name} is a relay (its task_input.py sets TaskInput = None): "
                    "it passes flat rows to an agent's /run and takes no task rows"
                )
            contract.task.validate_python({"task_id": row["task_id"], "task_input": row["task_input"]})
        elif contract is None or contract.task is None:
            _validate_run_request(row)
        elif contract.accepts_flat_rows:
            # The server reads the run request's controls, then materializes the flat row by its task_source,
            # as single_agent_turn_legacy's /run does. Materialization drops the controls, so check them first.
            BaseRunRequest.model_validate(row)
            contract.task.validate_python(materialize_task(row, taskset=task_source, task_index=0))
        else:
            return f"{receiver.name} accepts only task rows (task_id and task_input), not flat rows"
    except ValidationError as e:
        return f"{receiver.name}: {_describe_validation_error(e)}"
    except ValueError as e:
        return f"{receiver.name}: {e}"
    return None


_NO_REQUEST_NOT_CHECKED = (
    "no responses_create_params, which some agents (toolsandbox_agent, aviary_agent) fill in and others refuse"
)


def _validates_run_requests(receiver: _Receiver) -> bool:
    """Whether ``receiver`` checks a flat row as a run request: an agent, a relay, or a server of unknown model."""
    return receiver.contract is None or receiver.contract.task is None


class _RequestCheck:
    """Checks one dataset's rows against the request model of the server that receives each of them."""

    def __init__(
        self,
        *,
        dataset: DatasetConfig,
        taskset_is_routed: bool,
        prompt_config: Any,
        flat_receivers: tuple[_Receiver, ...],
        task_receiver: Callable[[str], _Receiver],
        task_source: str,
    ) -> None:
        self._dataset = dataset
        self._taskset_is_routed = taskset_is_routed
        self._prompt_config = prompt_config
        self._flat_receivers = flat_receivers
        self._task_receiver = task_receiver
        self._task_source = task_source
        # Repeated lines are copies of the source row just checked, so they share its outcome.
        self._last_rejection: str | None = None

    def check(self, state: "DatasetValidatorState", row: object, source_index: int, is_source_row: bool) -> str | None:
        """Why the receiver refuses ``row``, or None; counts each source row's receiver and partial checks."""
        if not is_source_row:
            return self._last_rejection
        self._last_rejection = None
        if not isinstance(row, dict):
            return None  # Rejected while computing metrics; nothing reaches this point.
        try:
            dispatched, _ = _prepared_row(row, self._prompt_config)
            taskset = self._dataset.taskset
            if taskset is not None and not is_materialized_task_row(dispatched):
                if self._taskset_is_routed:
                    dispatched = _as_task_row(dispatched, taskset=taskset, task_index=source_index)
                else:
                    # Without a route the taskset only names the tasks: the row stays flat, with collation's stamp.
                    dispatched = {**dispatched, TASKSET_STAMP_KEY_NAME: taskset}
        except (KeyError, ValueError) as e:
            self._last_rejection = f"cannot be prepared for dispatch: {e}"
            return self._last_rejection
        is_task_row = is_materialized_task_row(dispatched)
        # A fan_out sends a flat row to several agents; every one of them must accept it.
        receivers = (
            (self._task_receiver(str(dispatched["task_id"].get("taskset"))),) if is_task_row else self._flat_receivers
        )
        for receiver in receivers:
            state.receivers[receiver.name] += 1
            rejection = _request_rejection(dispatched, receiver, task_source=self._task_source)
            self._last_rejection = self._last_rejection or rejection
            if receiver.refusal is not None:
                continue
            if is_task_row and receiver.task_rows_not_checked is not None:
                state.not_checked_source_rows[receiver.task_rows_not_checked] += 1
            elif not is_task_row and receiver.run_request_only is not None:
                state.run_request_only_source_rows[receiver.run_request_only] += 1
            elif (
                not is_task_row
                and rejection is None
                and _validates_run_requests(receiver)
                and "responses_create_params" not in dispatched
            ):
                state.not_checked_source_rows[_NO_REQUEST_NOT_CHECKED] += 1
        return self._last_rejection


def _observe_task_metric(metrics: DatasetMetrics, name: str, value: DatasetMetricValue) -> None:
    if not name:
        raise ValueError("Dataset metric names must not be empty")
    reserved_names = set(DatasetMetrics.model_fields)
    reserved_names.update(
        field.serialization_alias for field in DatasetMetrics.model_fields.values() if field.serialization_alias
    )
    if name in reserved_names:
        raise ValueError(f"Dataset metric hook cannot replace framework metric {name!r}")

    values = value if isinstance(value, list) else [value]
    for item in values:
        if item is None:
            continue
        current = (metrics.model_extra or {}).get(name)
        if isinstance(item, str):
            if current is None:
                current = CategoricalMetrics()
                setattr(metrics, name, current)
            if not isinstance(current, CategoricalMetrics):
                raise TypeError(f"Dataset metric {name!r} mixes categorical and numeric values")
            current.observe(item)
            continue
        if isinstance(item, (bool, int, float)):
            if current is None:
                current = AvgMinMax()
                setattr(metrics, name, current)
            if not isinstance(current, AvgMinMax):
                raise TypeError(f"Dataset metric {name!r} mixes numeric and categorical values")
            current.observe(int(item) if isinstance(item, bool) else item)
            continue
        raise TypeError(f"Dataset metric {name!r} returned unsupported value {item!r}")


class DatasetValidatorState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    metrics: DatasetMetrics = Field(default_factory=DatasetMetrics)
    key_counts: Counter = Field(default_factory=Counter)
    offending_example_idxs: List[int] = Field(default_factory=list)
    # Source rows (each counted once, however many times the dataset repeats it), the rejected ones among them, and
    # why the first few were rejected. The reasons stay capped so a large broken dataset reports in bounded memory.
    number_of_source_rows: int = 0
    number_of_rejected_source_rows: int = 0
    rejected_source_row_reasons: list[str] = Field(default_factory=list)
    # Three counters: the servers that receive the source rows, the rows that could not be checked,
    # and the flat rows checked only as run requests, each by name or reason.
    # Names are configured instance names or fixed strings, and reasons are fixed per server or per dataset.
    # So each counter holds at most a few entries per configured server, never one per row.
    receivers: Counter = Field(default_factory=Counter)
    not_checked_source_rows: Counter = Field(default_factory=Counter)
    run_request_only_source_rows: Counter = Field(default_factory=Counter)
    other_metrics: Dict[str, Any] = Field(default_factory=dict)

    MAX_RECORDED_REJECTIONS: ClassVar[int] = TaskDataValidationReport.MAX_RECORDED_ERRORS

    def rejection_summary(self, dataset_fpath: str) -> str:
        """Counts and the first recorded reasons, in the format of the task_data validation report."""
        receivers = ", ".join(f"{name} ({count} rows)" for name, count in sorted(self.receivers.items()))
        if self.number_of_rejected_source_rows:
            headline = (
                f"{self.number_of_rejected_source_rows}/{self.number_of_source_rows} rows failed request validation "
                "(the server that receives them refuses them)."
            )
        else:
            headline = f"none of {self.number_of_source_rows} rows failed request validation, but some were not fully checked."
        parts = [f"{dataset_fpath}: {headline}"]
        if receivers:
            parts.append(f"  rows go to: {receivers}")
        parts.extend(f"  row {reason}" for reason in self.rejected_source_row_reasons)
        unrecorded = self.number_of_rejected_source_rows - len(self.rejected_source_row_reasons)
        if unrecorded > 0:
            parts.append(f"  ... and {unrecorded} more rows")
        for reason, count in sorted(self.not_checked_source_rows.items()):
            parts.append(f"  {count} rows not checked: {reason}")
        for reason, count in sorted(self.run_request_only_source_rows.items()):
            parts.append(f"  {count} rows checked only as run requests: {reason}")
        return "\n".join(parts)

    @property
    def has_partial_checks(self) -> bool:
        """Whether some rows were not checked, or were checked only as run requests."""
        return bool(self.not_checked_source_rows or self.run_request_only_source_rows)


def _declares_prepared_dataset(value: object, dataset: DatasetConfig, *, context: DictConfig) -> bool:
    if isinstance(value, Mapping):
        if value.get("prepare_script") is not None and "jsonl_fpath" in value:
            try:
                candidate = OmegaConf.merge(context, {"_prepared_dataset_path": value["jsonl_fpath"]})
                if str(candidate._prepared_dataset_path) == str(dataset.jsonl_fpath):
                    return True
            except InterpolationResolutionError:
                pass  # An unrelated dataset must not prevent a useful preparation hint.
        return any(_declares_prepared_dataset(item, dataset, context=context) for item in value.values())
    if isinstance(value, list):
        return any(_declares_prepared_dataset(item, dataset, context=context) for item in value)
    return False


def _prepare_command(global_config: DictConfig, dataset: DatasetConfig) -> str:
    for raw_config_path in global_config.get("config_paths") or []:
        config_path = _resolve_under_cwd_or_install(raw_config_path)
        config = OmegaConf.load(config_path)
        context = OmegaConf.merge(config, global_config)
        if _declares_prepared_dataset(OmegaConf.to_container(config, resolve=False), dataset, context=context):
            return f"gym eval prepare --config {raw_config_path}"
    return "gym eval prepare --config <config path>"


def _missing_server_dir_hint(impl_key: str, base_folder: str, instance_name: str) -> str:
    """Why a schema home resolved to no server directory, and what to do about it.

    A dangling ``resources_server`` reference never reaches this point (``_schema_home_for`` returns None for
    it), so the directory that is missing is the implementation's own.
    """
    return (
        f"no {base_folder}/{impl_key} directory holding one of {', '.join(SERVER_DIR_MARKERS)} under the "
        f"component search roots. Check that `{impl_key}`, the implementation {instance_name} resolves to, has a "
        "server directory, or add its root to the search roots (NEMO_GYM_EXTRA_ROOTS / --search-dir)."
    )


class TrainDataProcessor(BaseModel):
    # Every server instance of the run config, kept by `load_and_validate_server_instance_configs`. The
    # in-scope list it returns holds only dataset-bearing instances, but the schema that validates an
    # agent's rows may live on the environment server that drives it (the Harbor layout), which declares
    # no datasets itself and would otherwise never be seen by the lookup.
    _all_server_instance_configs: List[ServerInstanceConfig] = PrivateAttr(default_factory=list)
    # The run config, which says which server receives each row, as rollout collection routes it.
    # None when the processor runs without one: flat rows then go to their agent's /run, and task rows are not checked.
    _global_config_dict: DictConfig | None = PrivateAttr(default=None)
    # Task input contracts by environment server implementation, loaded once per collation.
    _task_input_lookups: dict[str, TaskInputLookup | str] = PrivateAttr(default_factory=dict)

    def _schema_lookup_configs(
        self, server_instance_configs: List[ServerInstanceConfig]
    ) -> List[ServerInstanceConfig]:
        """The in-scope instances plus every other instance of the run config, for schema-home lookups."""
        names = {c.name for c in server_instance_configs}
        return list(server_instance_configs) + [c for c in self._all_server_instance_configs if c.name not in names]

    def run(self, global_config_dict: DictConfig):  # pragma: no cover
        """
        See the README section "How To: Prepare and validate data for PR submission or RL training"
        """
        config = TrainDataProcessorConfig.model_validate(global_config_dict)

        self._print_title("Load and validate server instance configs")
        server_instance_configs = self.load_and_validate_server_instance_configs(config, global_config_dict)

        self._print_title(
            f"Load datasets. Missing datasets {'**WILL**' if config.should_download else 'will **NOT**'} be downloaded."
        )
        self.load_datasets(config, server_instance_configs)

        self._print_title("Validate samples and aggregate metrics")
        dataset_type_to_aggregate_metrics = self.validate_samples_and_aggregate_metrics(
            server_instance_configs,
            config.overwrite_metrics_conflicts,
            routed_tasksets=config.environment_server_routes.keys(),
            task_data_validation=config.effective_task_data_validation,
        )

        self._print_title("Collate samples and aggregate metrics")
        self.collate_samples(config, server_instance_configs, dataset_type_to_aggregate_metrics)

        self._print_title("Finished!")

    def _print_title(self, title: str) -> None:  # pragma: no cover
        print(f"""

{"#" * 100}
#
# {title}
#
{"#" * 100}
""")

    def load_and_validate_server_instance_configs(
        self, config: TrainDataProcessorConfig, global_config_dict: DictConfig
    ) -> List[ServerInstanceConfig]:
        parser = GlobalConfigDictParser()
        server_instance_configs = parser.filter_for_server_instance_configs(global_config_dict)
        self._all_server_instance_configs = list(server_instance_configs)
        self._global_config_dict = global_config_dict

        # Datasets may be declared by resources servers (the normal, decoupled home: the RS owns
        # the task schema and verifier) or by agents (self-contained environments that verify
        # in-process, e.g. tau2 — and, transitionally, legacy configs that have not moved their
        # datasets yet). Model servers cannot declare datasets.
        agent_configs: List[ServerInstanceConfig] = [
            c for c in server_instance_configs if c.SERVER_TYPE == "responses_api_agents"
        ]
        declaring_configs: List[ServerInstanceConfig] = [
            c for c in server_instance_configs if c.SERVER_TYPE in ("responses_api_agents", "resources_servers")
        ]
        model_configs_with_data = [
            c for c in server_instance_configs if c.SERVER_TYPE == "responses_api_models" and c.datasets
        ]
        if model_configs_with_data:
            raise ValueError(
                "Datasets cannot be declared on model servers: "
                f"{sorted(c.name for c in model_configs_with_data)}. Declare them on the resources "
                "server that owns their task schema (or on the agent for self-contained environments)."
            )

        server_names_list_str = "\n- ".join([""] + [f"{c.name} ({c.SERVER_TYPE})" for c in server_instance_configs])
        print(
            f"Found {len(server_instance_configs)} server instance configs ({len(agent_configs)} agent configs):{server_names_list_str}\n\n"
        )

        agent_configs_with_data: List[ServerInstanceConfig] = []
        agent_configs_without_data: List[ServerInstanceConfig] = []
        for agent_config in declaring_configs:
            if agent_config.datasets:
                agent_configs_with_data.append(agent_config)
            elif agent_config.SERVER_TYPE == "responses_api_agents":
                agent_configs_without_data.append(agent_config)

        # NOTE(dataset-decoupling): the deprecation warning for datasets declared on agents that
        # reference a resources server ships with the config migration PR, not here — otherwise
        # every un-migrated in-repo config would warn about a move the migration performs anyway.
        # Until then both declaration homes are equally supported.

        server_names_list_str = "\n- ".join([""] + [f"{c.name} ({c.SERVER_TYPE})" for c in agent_configs_without_data])
        print(
            f"Found {len(agent_configs_without_data)} agent server instance configs WITHOUT datasets:{server_names_list_str}\n\n"
        )

        server_names_list_str = ""
        for c in agent_configs_with_data:
            server_str = f"\n- {c.name}"
            datasets_str = "\n  - ".join([""] + [f"{d.name} ({d.type})" for d in c.datasets])
            server_names_list_str += f"{server_str}{datasets_str}"
        print(
            f"Found {len(agent_configs_with_data)} agent server instance configs WITH datasets:{server_names_list_str}\n\n"
        )

        # Filter for in scope depending on the mode.
        in_scope_dataset_types = config.in_scope_dataset_types
        agent_configs_with_in_scope_datasets: List[ServerInstanceConfig] = []
        for agent_config in agent_configs_with_data:
            raw_datasets = (
                get_first_server_config_dict(global_config_dict, agent_config.name).get("datasets", [])
                if agent_config.name in global_config_dict
                else []
            )
            in_scope_datasets = []
            for index, dataset in enumerate(agent_config.datasets):
                if dataset.type not in in_scope_dataset_types:
                    continue
                if index < len(raw_datasets):
                    raw = raw_datasets[index]
                    values = dataset.model_dump()
                    if isinstance(dataset, DatasetConfig) and dataset.source is not None:
                        # Revalidation restores these aliases from source; passing both would be ambiguous.
                        values.pop("gitlab_identifier", None)
                        values.pop("huggingface_identifier", None)
                    try:
                        for field in ("jsonl_fpath", "prepare_script", "prepare_project", "prompt_config"):
                            if field in type(dataset).model_fields and field in raw:
                                values[field] = raw[field]
                    except InterpolationResolutionError as error:
                        raise ValueError(f"Could not resolve paths for dataset {dataset.name!r}: {error}") from error
                    dataset = type(dataset).model_validate(values)
                in_scope_datasets.append(dataset)
            if not in_scope_datasets:
                continue

            # Validate taskset routing before conversion removes the declaring instance and agent pin.
            for dataset in in_scope_datasets:
                if dataset.taskset is not None:
                    resolve_dataset_agent(
                        global_config_dict,
                        agent_config.name,
                        pin=dataset.agent if isinstance(dataset, BenchmarkDatasetConfig) else None,
                        taskset=dataset.taskset,
                    )

            inner_config = agent_config.get_inner_run_server_config()
            inner_config.datasets = in_scope_datasets
            agent_configs_with_in_scope_datasets.append(agent_config)

        server_names_list_str = ""
        for c in agent_configs_with_in_scope_datasets:
            server_str = f"\n- {c.name}"
            datasets_str = "\n  - ".join([""] + [f"{d.name} ({d.type})" for d in c.datasets])
            server_names_list_str += f"{server_str}{datasets_str}"
        print(f"In scope dataset types for `{config.mode}` mode: {in_scope_dataset_types}")
        print(
            f"Found {len(agent_configs_with_in_scope_datasets)} agent server instance configs with in-scope datasets:{server_names_list_str}"
        )

        return agent_configs_with_in_scope_datasets

    def load_datasets(
        self,
        config: TrainDataProcessorConfig,
        server_instance_configs: List[ServerInstanceConfig],
    ) -> None:
        # Check if all the dataset paths exist. Mapping of server name to list of dataset config
        local_datasets_found: Dict[str, List[DatasetConfig]] = defaultdict(list)
        local_datasets_not_found: Dict[str, List[DatasetConfig]] = defaultdict(list)
        for c in server_instance_configs:
            for d in c.datasets:
                # Read check: a built-in dataset path resolves under the install root too, so a
                # bundled example dataset counts as "found" (no download) from an external cwd.
                jsonl_fpath = _resolve_under_cwd_or_install(d.jsonl_fpath)
                if jsonl_fpath.exists():
                    local_datasets_found[c.name].append(d)
                else:
                    local_datasets_not_found[c.name].append(d)

        server_names_list_str = ""
        for server_name, datasets in local_datasets_found.items():
            datasets_str = "\n  - ".join([""] + [f"{d.name} ({d.type})" for d in datasets])
            server_names_list_str += f"\n- {server_name}{datasets_str}"
        print(f"FOUND the following datasets at their local paths:{server_names_list_str}\n\n")

        server_names_list_str = ""
        for server_name, datasets in local_datasets_not_found.items():
            datasets_str = "\n  - ".join([""] + [f"{d.name} ({d.type})" for d in datasets])
            server_names_list_str += f"\n- {server_name}{datasets_str}"
        print(f"MISSING the following datasets:{server_names_list_str}\n\n")

        if config.mode == "example_validation":
            assert not local_datasets_not_found, "You must provide the above missing example jsonl files!"
        if not config.should_download:
            assert not local_datasets_not_found, (
                "Missing local datasets. You must provide local datasets since download is disabled. Run with `+should_download=true` to enable downloading."
            )

        if not local_datasets_not_found:
            return

        global_config = get_global_config_dict()

        hf_backend_ok, hf_error_msg = validate_backend_credentials("huggingface")
        gitlab_backend_ok, gitlab_error_msg = validate_backend_credentials("gitlab")

        for (
            server_name,
            datasets,
        ) in local_datasets_not_found.items():
            for d in datasets:
                prepare_script = getattr(d, "prepare_script", None)
                if prepare_script is not None:
                    # Locally prepared datasets have no registry identifiers; their file comes
                    # from their prepare_script (`gym eval prepare`), not a download.
                    raise ValueError(
                        f"Dataset {d.name!r} ({d.jsonl_fpath}) is missing on disk. Run "
                        f"`{_prepare_command(global_config, d)}` "
                        f"(its prepare_script is {prepare_script}) before collating."
                    )
                if not isinstance(d, DatasetConfig):
                    raise ValueError(f"Benchmark dataset {d.name!r} has no prepare_script")
                if d.gitlab_identifier and d.huggingface_identifier:
                    backend = config.data_source
                elif not d.gitlab_identifier:
                    assert hf_backend_ok, hf_error_msg
                    backend = "huggingface"
                elif not d.huggingface_identifier:
                    assert gitlab_backend_ok, gitlab_error_msg
                    backend = "gitlab"
                else:
                    raise NotImplementedError

                if backend == "gitlab":
                    download_config = DownloadJsonlDatasetGitlabConfig.model_validate(
                        d.gitlab_identifier.model_dump() | {"output_fpath": d.jsonl_fpath}
                    )
                    print(f"Downloading dataset `{d.name}` for `{server_name}` from {backend} using {download_config}")
                    download_jsonl_dataset(download_config)

                elif backend == "huggingface":
                    hf_identifier = d.huggingface_identifier
                    download_config = DownloadJsonlDatasetHuggingFaceConfig.model_validate(
                        {
                            "repo_id": hf_identifier.repo_id,
                            "artifact_fpath": hf_identifier.artifact_fpath,
                            "output_fpath": d.jsonl_fpath,
                            # Only pass split if artifact_fpath is not set
                            **({"split": d.type} if not hf_identifier.artifact_fpath else {}),
                            HF_TOKEN_KEY_NAME: global_config.get(HF_TOKEN_KEY_NAME),
                        }
                    )
                    print(f"Downloading '{d.type}' split from {hf_identifier.repo_id} to {d.jsonl_fpath}...")
                    download_hf_dataset_as_jsonl(download_config)

    ########################################
    # Validate samples and aggregate metrics
    ########################################

    def _validate_samples_and_aggregate_metrics_single_sample(
        self,
        state: DatasetValidatorState,
        sample_idx: int,
        sample_dict_str: str,
        *,
        require_responses: bool = True,
        request_check: "_RequestCheck | None" = None,
        dataset_metrics_hook: DatasetMetricHook | None = None,
        num_repeats: int = 1,
    ) -> None:
        """Add one row to ``state``: its metrics, or its rejection.

        With a ``request_check``, the receiver's request model, applied to the dispatched row, decides whether the row is rejected.
        Metrics then come from the source row.
        A row whose source shape is not a run request, such as a taskset's flat row or a prompt template's input row, counts as an example.
        A row without ``responses_create_params`` stays out of the metrics when ``require_responses`` is set.
        Without a ``request_check``, a flat row must otherwise be a run request when ``require_responses`` is set.
        """
        metrics, rejection = _compute_sample_metrics(sample_dict_str, require_responses=require_responses)
        if request_check is not None and metrics is not None and rejection is not None:
            # The receiver's request model decides instead, and a row that is not a run request still counts as an example.
            metrics, rejection = _compute_sample_metrics(sample_dict_str, require_responses=False)
        # Repeated lines are identical copies of one source row: count and describe each source row once.
        is_source_row = sample_idx % num_repeats == 0
        if is_source_row:
            state.number_of_source_rows += 1
        if rejection is None and request_check is not None:
            rejection = request_check.check(
                state, json.loads(sample_dict_str), sample_idx // num_repeats, is_source_row
            )
        if rejection is not None:
            state.offending_example_idxs.append(sample_idx)
            if is_source_row:
                state.number_of_rejected_source_rows += 1
                if len(state.rejected_source_row_reasons) < state.MAX_RECORDED_REJECTIONS:
                    state.rejected_source_row_reasons.append(f"{sample_idx // num_repeats}: {rejection}")
            return
        if metrics is None:
            # A row without responses_create_params that its receiver may accept stays out of the metrics, as before.
            state.offending_example_idxs.append(sample_idx)
            return

        sample_dict = json.loads(sample_dict_str)
        state.key_counts.update(sample_dict.keys())
        state.metrics.add(metrics)

        materialized_task = _materialized_task_parts(sample_dict)
        if materialized_task is None:
            aggregate_other_metrics(state.other_metrics, sample_dict)
            return

        task_id, task_input = materialized_task
        _observe_task_metric(state.metrics, "Tasksets", task_id.taskset)
        if dataset_metrics_hook is None:
            return
        task_metrics = dataset_metrics_hook(task_input)
        if not isinstance(task_metrics, Mapping):
            raise TypeError("compute_task_metrics(task_input) must return a mapping")
        for name, value in task_metrics.items():
            if not isinstance(name, str):
                raise TypeError("compute_task_metrics(task_input) metric names must be strings")
            _observe_task_metric(state.metrics, name, value)

    def _iter_dataset_lines(self, dataset_config: DatasetConfig):
        repeats = dataset_config.num_repeats

        # Print dataset repetition info
        if repeats > 1:
            print(
                f"Dataset {dataset_config.name} repeating {repeats}x: each line repeated {repeats} times (e.g. pattern: abc -> aaaabbbbcccc)"
            )

        # Don't load everything into memory at once. Throw things away immediately.
        with open(_resolve_under_cwd_or_install(dataset_config.jsonl_fpath)) as f:
            for line in tqdm(f, desc=f"{dataset_config.jsonl_fpath}"):
                for _ in range(repeats):
                    yield line

    def _validate_samples_and_aggregate_metrics_single_dataset(
        self,
        dataset_config: DatasetConfig,
        dataset_metrics_hook: DatasetMetricHook | None = None,
        request_check: "_RequestCheck | None" = None,
        *,
        routed_tasksets: Collection[str] = (),
    ) -> DatasetValidatorState:
        state = DatasetValidatorState()

        map_fn = self._validate_samples_and_aggregate_metrics_single_sample
        for sample_idx, sample_dict_str in enumerate(self._iter_dataset_lines(dataset_config)):
            map_fn(
                state,
                sample_idx,
                sample_dict_str,
                # Without a request check, benchmark prompt templates create the input during collation.
                # Count the original task rows before validating rendered inputs.
                # Rows of a routed taskset become episode requests, whose Environment Server owns their input.
                require_responses=dataset_config.taskset not in routed_tasksets
                and not (dataset_config.type == "benchmark" and dataset_config.prompt_config),
                request_check=request_check,
                dataset_metrics_hook=dataset_metrics_hook,
                num_repeats=dataset_config.num_repeats,
            )

        postprocess_other_metrics(state.metrics, state.other_metrics)

        return state

    def _validate_aggregate_metrics(
        self, aggregate_metrics_dict: Dict, metrics_fpath: Path, *, source_metrics: bool = False
    ) -> Optional[Path]:
        """
        Returns the conflicting metrics fpath if invalid. Else returns None
        """
        if not metrics_fpath.exists():
            return

        with open(metrics_fpath) as f:
            previous_aggregate_metrics_dict = json.load(f)

        def numeric_close(a: float, b: float) -> bool:
            """Helper to compare numbers with a tolerance"""
            if a == b:
                return True
            try:
                a_f = float(a)
                b_f = float(b)
            except Exception:
                return False
            scale = max(abs(a_f), abs(b_f))  # Adjuster for tolerance

            # may need to adjust this threshold:
            tol = 5e-3 if scale >= 1 else 5e-4  # Higher threshold for larger numbers
            return abs(a_f - b_f) <= max(tol, 1e-9)  # Allow small differences

        def diff_values(prev_v, new_v, path: str, diffs: List[str]) -> None:
            """
            Recursively compare values at the given path.
            Keys from previous dict must be present in new dict.
            Additional fields in new dict are allowed.
            """
            if isinstance(prev_v, dict) and isinstance(new_v, dict):
                for k in prev_v.keys():
                    sub_path = f"{path}.{k}" if path else k
                    if k not in new_v:
                        diffs.append(f"Missing key in new metrics: {sub_path}")
                        continue
                    diff_values(prev_v[k], new_v[k], sub_path, diffs)
                return

            # Lists: Check for equality regardless of order
            if isinstance(prev_v, list) and isinstance(new_v, list):
                if len(prev_v) != len(new_v):
                    diffs.append(f"List length differs at {path}: {len(prev_v)} != {len(new_v)}")
                    return
                try:
                    prev_counter = Counter(prev_v)
                    new_counter = Counter(new_v)
                    if prev_counter != new_counter:
                        diffs.append(f"Multiset mismatch at {path}: {prev_counter} != {new_counter}")
                    return
                except TypeError:
                    # Manual fallback for unhashable elements
                    used = set()
                    for i, pv in enumerate(prev_v):
                        found = False
                        for j, nv in enumerate(new_v):
                            if j in used:
                                continue
                            sub_diffs = []
                            diff_values(pv, nv, f"{path}[{i}]", sub_diffs)
                            if not sub_diffs:
                                used.add(j)
                                found = True
                                break
                        if not found:
                            diffs.append(f"No matching element for {path}[{i}] in new metrics (unordered)")
                    return

            if isinstance(prev_v, float) and isinstance(new_v, float):
                if not numeric_close(prev_v, new_v):
                    diffs.append(f"Numeric mismatch at {path}: {prev_v} != {new_v}")
                return

            if prev_v != new_v:
                diffs.append(f"Value differs at {path}: {prev_v} != {new_v}")

        diffs: List[str] = []
        previous_comparison = previous_aggregate_metrics_dict
        current_comparison = aggregate_metrics_dict
        if source_metrics:
            # A rendering template does not describe the original dataset. Keep it
            # significant for collated-output metrics, including existing sidecars.
            previous_comparison = {k: v for k, v in previous_comparison.items() if k != "prompt_config"}
            current_comparison = {k: v for k, v in current_comparison.items() if k != "prompt_config"}
        diff_values(previous_comparison, current_comparison, path="", diffs=diffs)

        if diffs:
            print("Differences found in aggregate metrics:")
            pprint(diffs)

            conflicting_metrics_fpath = metrics_fpath.with_name(f"{metrics_fpath.stem}_conflict.json")
            with open(conflicting_metrics_fpath, "w") as f:
                json.dump(aggregate_metrics_dict, f, indent=4)

            return conflicting_metrics_fpath

    def validate_samples_and_aggregate_metrics(
        self,
        server_instance_configs: List[ServerInstanceConfig],
        overwrite_metrics_conflicts: bool,
        *,
        routed_tasksets: Collection[str] = (),
        task_data_validation: str = "warn",
    ) -> Dict[str, DatasetMetrics]:
        """Validate every dataset row and write each dataset's metrics sidecar.

        Each row is checked against the request model of the server that receives it.
        The row is checked in the shape that server validates: prompt template applied, and a taskset's flat row materialized.
        The receiver is found the way rollout collection routes the row.
        A task row goes to the environment server its ``environment_server_routes`` entry names.
        A flat row goes where ``environment_routing_mode`` sends it.
        A typed environment server validates with its task input module.
        An agent, or a relay, validates a flat row as a ``BaseRunRequest``.
        Rows that fail, or are not JSON, are reported per dataset with ``task_data_validation``'s mode.
        ``warn`` mode prints them, ``error`` mode raises once every dataset is read, and ``off`` mode reports nothing.
        They are left out of the metrics either way, and the metrics of the other rows come from the source rows.
        """
        conflicting_fpaths: List[str] = []
        rejection_summaries: list[str] = []
        dataset_type_to_aggregate_metrics: Dict[str, DatasetMetrics] = defaultdict(DatasetMetrics)
        for c in server_instance_configs:
            for d in c.datasets:
                dataset_metrics_hook = self._dataset_metrics_hook_for(
                    c, self._schema_lookup_configs(server_instance_configs)
                )
                request_check = self._request_check_for(
                    c, d, task_data_validation=task_data_validation, routed_tasksets=routed_tasksets
                )
                state = self._validate_samples_and_aggregate_metrics_single_dataset(
                    d, dataset_metrics_hook, request_check, routed_tasksets=routed_tasksets
                )

                if state.has_partial_checks and not state.number_of_rejected_source_rows:
                    if task_data_validation != "off":
                        print(f"[request validation]\n{state.rejection_summary(str(d.jsonl_fpath))}")
                if state.number_of_rejected_source_rows and task_data_validation != "off":
                    summary = state.rejection_summary(str(d.jsonl_fpath))
                    if task_data_validation == "error":
                        # Collation fails below, so write no sidecar: one that leaves out the rejected rows would
                        # conflict with the metrics of the fixed file on the next run.
                        rejection_summaries.append(summary)
                        continue
                    print(f"[request validation]\n{summary}")

                dataset_type_to_aggregate_metrics[d.type].add(state.metrics)

                aggregate_metrics = state.metrics.aggregate()

                aggregate_metrics_dict = aggregate_metrics.model_dump_for_output()
                aggregate_metrics_dict = (
                    d.model_dump(mode="json", exclude=_sidecar_excluded_dataset_fields(d)) | aggregate_metrics_dict
                )

                data_fpath = Path(d.jsonl_fpath)
                metrics_fpath = data_fpath.with_name(f"{data_fpath.stem}_metrics.json")

                maybe_conflicting_metrics_fpath = self._validate_aggregate_metrics(
                    aggregate_metrics_dict, metrics_fpath, source_metrics=True
                )
                if maybe_conflicting_metrics_fpath is not None:
                    conflicting_fpaths.append(str(maybe_conflicting_metrics_fpath))

                    if overwrite_metrics_conflicts:
                        pass
                    else:
                        continue
                elif metrics_fpath.exists():
                    # The sidecar already exists and matches the freshly computed metrics (no conflict was
                    # reported), so rewriting it would only reproduce identical bytes. Skip the write: when
                    # the dataset lives in a shared, read-only directory, the redundant open(..., "w")
                    # raises PermissionError for any user who does not own the pre-staged file.
                    print(f"Aggregate metrics for {metrics_fpath} already up to date")
                    continue

                # Ensure the artifact dir exists: the metrics file is written next to the dataset's
                # (cwd-relative) jsonl_fpath, which may not exist yet when collating from a fresh cwd.
                metrics_fpath.parent.mkdir(parents=True, exist_ok=True)
                with open(metrics_fpath, "w") as f:
                    json.dump(aggregate_metrics_dict, f, indent=4)

                print(f"Aggregate metrics for {metrics_fpath}")
                pprint(aggregate_metrics_dict)

        if rejection_summaries:
            raise ValueError("\n".join(rejection_summaries))

        if conflicting_fpaths:
            conflicting_fpaths_str = "\n- ".join([""] + conflicting_fpaths)
            target_fpaths_str = "\n- ".join(
                [""] + [fp.replace("_conflict.json", ".json") for fp in conflicting_fpaths]
            )
            print_str = f"""
Found conflicting aggregate metrics that need to be corrected:{conflicting_fpaths_str}

This could be due to a change in how metrics are calculated, leading to outdated metrics. Try deleting the below file(s) and rerunning data preparation:{target_fpaths_str}
"""

            if overwrite_metrics_conflicts:
                print(print_str)
            else:
                raise ValueError(print_str)

        return dict(dataset_type_to_aggregate_metrics)

    ########################################
    # Collate samples
    ########################################

    @staticmethod
    def _owning_resources_server_impl(
        c: ServerInstanceConfig, server_instance_configs: List[ServerInstanceConfig]
    ) -> Optional[str]:
        """The resources-server implementation (directory) that owns a declaring instance's data.

        Datasets declared by a resources server belong to its own implementation; datasets
        declared by an agent belong to the resources server the agent references. Self-contained
        agents (no resources_server reference) return None here; the validator lookup then falls
        back to the environment server that drives the agent, then to the agent's own directory.
        """
        if c.SERVER_TYPE == "resources_servers":
            return next(iter(c.resources_servers))
        if c.SERVER_TYPE != "responses_api_agents":
            return None
        rs_name = _ref_name(getattr(c.get_inner_run_server_config(), "resources_server", None))
        if rs_name is None:
            return None
        for other in server_instance_configs:
            if other.SERVER_TYPE == "resources_servers" and other.name == rs_name:
                return next(iter(other.resources_servers))
        return None

    @staticmethod
    def _environment_servers_naming(
        c: ServerInstanceConfig, server_instance_configs: List[ServerInstanceConfig]
    ) -> List[ServerInstanceConfig]:
        """Every environment-server instance whose ``agent_server`` is the agent ``c``, in config order."""
        if c.SERVER_TYPE != "responses_api_agents":
            return []
        return [
            other
            for other in server_instance_configs
            if other.SERVER_TYPE == "environment_servers"
            and _ref_name(getattr(other.get_inner_run_server_config(), "agent_server", None)) == c.name
        ]

    @classmethod
    def _owning_environment_server(
        cls,
        c: ServerInstanceConfig,
        server_instance_configs: List[ServerInstanceConfig],
        routed_instance: str | None = None,
    ) -> Optional[ServerInstanceConfig]:
        """The environment-server instance that drives a self-contained agent's episodes.

        An environment server that names the agent as its ``agent_server`` owns the rows the agent
        declares (the Harbor layout: the agent block carries ``datasets`` so rollout collection
        finds them, the environment server seeds and verifies them), so its ``task_data.py``,
        when it ships one, is the schema to validate against. Several environment servers may name
        one agent (one per taskset, each routing its own rows to one harness instance); they share
        the implementation the first one stands for here, and :meth:`_taskset_folder` tells them
        apart by the dataset's taskset.
        ``routed_instance``, the instance the dataset's taskset routes to, wins when it names the agent.
        That is the server that receives the rows.
        """
        naming = cls._environment_servers_naming(c, server_instance_configs)
        routed = next((other for other in naming if other.name == routed_instance), None)
        return routed or next(iter(naming), None)

    @classmethod
    def _owning_environment_server_impl(
        cls,
        c: ServerInstanceConfig,
        server_instance_configs: List[ServerInstanceConfig],
        routed_instance: str | None = None,
    ) -> Optional[str]:
        """The implementation key of :meth:`_owning_environment_server`, or None."""
        owner = cls._owning_environment_server(c, server_instance_configs, routed_instance)
        return next(iter(owner.environment_servers)) if owner is not None else None

    @classmethod
    def _taskset_folder(
        cls,
        c: ServerInstanceConfig,
        d: Union[DatasetConfig, BenchmarkDatasetConfig],
        server_instance_configs: List[ServerInstanceConfig],
    ) -> Optional[Path]:
        """The task folder of the Harbor taskset the agent ``c``'s dataset ``d`` was materialized from, or None.

        Rows route to the environment server whose ``tasksets`` carries their taskset (the generated run config
        names the agent's dataset after the taskset and routes by taskset), so that server's
        ``tasksets.<taskset>.folder`` is where the loader read the tasks from, whichever of the environment
        servers naming the agent comes first in the config. None for a dataset no such server carries.
        """
        taskset = d.taskset or d.name
        for owner in cls._environment_servers_naming(c, server_instance_configs):
            inner = owner.get_inner_run_server_config()
            tasksets = inner.get("tasksets") if isinstance(inner, Mapping) else getattr(inner, "tasksets", None)
            entry = tasksets.get(taskset) if isinstance(tasksets, Mapping) else None
            folder = entry.get("folder") if isinstance(entry, Mapping) else getattr(entry, "folder", None)
            if isinstance(folder, (str, Path)):
                return Path(folder)
        return None

    def _request_check_for(
        self,
        c: ServerInstanceConfig,
        d: DatasetConfig,
        *,
        task_data_validation: str,
        routed_tasksets: Collection[str] = (),
    ) -> _RequestCheck:
        """The request check for declaring instance ``c``'s dataset ``d``, routed as rollout collection routes."""
        prompt_config = load_prompt_config(d.prompt_config) if d.type == "benchmark" and d.prompt_config else None
        # Read once per dataset: the check looks up a route for every task row.
        routes = self._routes()
        # Keyed by routed instance name, which the run config bounds; never by a row's taskset, which the data controls.
        receivers: dict[str, _Receiver] = {}

        def task_receiver(taskset: str) -> _Receiver:
            return self._task_row_receiver(
                taskset, routes=routes, receivers=receivers, task_data_validation=task_data_validation
            )

        return _RequestCheck(
            dataset=d,
            taskset_is_routed=d.taskset is not None and d.taskset in routed_tasksets,
            prompt_config=prompt_config,
            flat_receivers=self._flat_row_receivers(c, routes=routes, task_data_validation=task_data_validation),
            task_receiver=task_receiver,
            task_source=c.name,
        )

    def _routes(self) -> dict[str, str]:
        """``environment_server_routes`` of the run config, empty without one."""
        routes = self._global_config_dict.get(ENVIRONMENT_SERVER_ROUTES_KEY_NAME) if self._global_config_dict else None
        return {str(k): str(v) for k, v in routes.items()} if isinstance(routes, Mapping) else {}

    def _routed_instance(self, d: DatasetConfig) -> str | None:
        """The environment server instance ``d``'s taskset routes to (a Harbor entry is named after its taskset)."""
        return self._routes().get(d.taskset or d.name)

    def _task_row_receiver(
        self,
        taskset: str,
        *,
        routes: Mapping[str, str],
        receivers: dict[str, _Receiver],
        task_data_validation: str,
    ) -> _Receiver:
        """The environment server a task row of ``taskset`` goes to, by ``environment_server_for_row``.

        ``receivers`` caches each routed instance's receiver for one dataset.
        """
        if self._global_config_dict is None:
            return _Receiver(name="no run config", task_rows_not_checked="no run config to route task rows by")
        try:
            instance_name = environment_server_for_row(
                taskset, routing_mode="agent", environment_server_name=None, routes=routes
            )
        except ValueError as e:
            # The receiver name stays fixed, so the report holds one entry however many tasksets lack a route.
            return _Receiver(
                name="no environment_server_routes entry", refusal=f"{e}, so rollout collection refuses it"
            )
        instance_name = str(instance_name)
        if instance_name not in receivers:
            receivers[instance_name] = self._environment_server_receiver(
                instance_name, task_data_validation=task_data_validation
            )
        return receivers[instance_name]

    def _flat_row_receivers(
        self, c: ServerInstanceConfig, *, routes: Mapping[str, str], task_data_validation: str
    ) -> tuple[_Receiver, ...]:
        """The servers a flat row of ``c``'s datasets goes to, routed as rollout collection routes it.

        ``environment_server_for_row`` applies ``environment_routing_mode``.
        In ``agent`` mode the row goes to its agents, each through the one environment server that fronts it.
        Collation strips ``agent_ref``, so the row routes by its ``task_source``, ``c.name``.
        """
        config = self._global_config_dict
        if config is None:
            return (_Receiver(name=f"{c.name} /run"),)
        try:
            instance_name = environment_server_for_row(
                None,
                routing_mode=config.get(ENVIRONMENT_ROUTING_MODE_KEY_NAME) or "agent",
                environment_server_name=config.get(ENVIRONMENT_SERVER_NAME_KEY_NAME),
                routes=routes,
            )
        except ValueError as e:
            return (_Receiver(name="no environment server", refusal=str(e)),)
        if instance_name is not None:
            return (self._environment_server_receiver(instance_name, task_data_validation=task_data_validation),)
        try:
            agents = self._flat_row_agents(c.name)
        except ConflictingAgentPinsError as e:
            return (_Receiver(name=f"{c.name} (conflicting agent pins)", refusal=f"{c.name!r}: {e}"),)
        except ConfigError as e:
            # The agent may come from another config at run time, so the receiver is unknown.
            # Every server that takes a flat row validates it as a run request at least.
            reason = f"no single agent runs the rows of {c.name}: {e}"
            return (_Receiver(name=f"{c.name} (no single agent)", run_request_only=reason),)
        if not agents:
            reason = f"no single agent runs the rows of {c.name}"
            return (_Receiver(name=f"{c.name} (no single agent)", run_request_only=reason),)
        servers_by_agent = environment_servers_by_agent(config)
        return tuple(
            self._agent_receiver(agent, servers_by_agent, task_data_validation=task_data_validation)
            for agent in agents
        )

    def _flat_row_agents(self, task_source: str) -> list[str]:
        """The agents rollout collection sends a collated flat row of ``task_source`` to.

        As rollout collection decides: ``fan_out[task_source]`` lists them all.
        Otherwise ``agent_map[task_source]``, ``agent_map._default`` or ``agent_name`` names one, else ``task_source_agent`` resolves it.
        Raises ``ConfigError`` when ``task_source_agent`` finds no agent.
        """
        config = self._global_config_dict
        fan_out = config.get("fan_out")
        if isinstance(fan_out, Mapping) and task_source in fan_out:
            return [str(agent) for agent in fan_out[task_source]]
        agent_map = config.get("agent_map")
        agent_map = agent_map if isinstance(agent_map, Mapping) else {}
        # agent_name is shorthand for agent_map._default, which rollout collection folds in the same way.
        mapped = agent_map.get(task_source, agent_map.get("_default", config.get("agent_name")))
        if mapped is not None:
            return [str(mapped)]
        agent = task_source_agent(config, task_source)
        return [agent] if agent is not None else []

    def _agent_receiver(
        self, agent: str, servers_by_agent: Mapping[str, list[str]], *, task_data_validation: str
    ) -> _Receiver:
        """The environment server that fronts ``agent``, or the agent's own ``/run`` when none does."""
        try:
            instance_name = environment_server_for_agent(agent, servers_by_agent)
        except AgentWithoutEnvironmentServerError:
            # Collation without the generated legacy_agent relay: the relay would pass the row to the agent's /run.
            return _Receiver(name=f"agent {agent} /run")
        except AmbiguousEnvironmentServerError as e:
            return _Receiver(name=f"agent {agent}", refusal=str(e))
        return self._environment_server_receiver(instance_name, task_data_validation=task_data_validation)

    def _environment_server_receiver(self, instance_name: str, *, task_data_validation: str) -> _Receiver:
        """Environment server instance ``instance_name`` as a receiver, with its task input contract."""
        block = self._global_config_dict.get(instance_name) if self._global_config_dict is not None else None
        servers = block.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME) if isinstance(block, DictConfig) else None
        if not isinstance(servers, DictConfig) or len(servers) != 1:
            return _Receiver(
                name=instance_name, refusal=f"{instance_name!r} is routed to but is not an environment server instance"
            )
        implementation = str(next(iter(servers)))
        name = f"{instance_name} ({implementation})"
        if implementation not in self._task_input_lookups:
            self._task_input_lookups[implementation] = self._find_task_input_contract(
                implementation, task_data_validation=task_data_validation
            )
        lookup = self._task_input_lookups[implementation]
        if isinstance(lookup, str):
            return _Receiver(name=name, task_rows_not_checked=lookup, run_request_only=lookup)
        if lookup.missing is not None:
            return _Receiver(name=name, task_rows_not_checked=lookup.missing, run_request_only=lookup.missing)
        return _Receiver(name=name, contract=lookup.contract)

    @staticmethod
    def _find_task_input_contract(implementation: str, *, task_data_validation: str) -> TaskInputLookup | str:
        """The implementation's task input lookup, or why its module does not load (outside ``error`` mode)."""
        try:
            return find_task_input_contract(implementation)
        except TaskInputModuleError as e:
            if task_data_validation == "error":
                raise
            if task_data_validation != "off":
                warnings.warn(f"Not checking rows sent to {implementation}: {e}", stacklevel=2)
            return f"the task input module of {implementation} does not load"

    @classmethod
    def _schema_home_for(
        cls,
        c: ServerInstanceConfig,
        server_instance_configs: List[ServerInstanceConfig],
        routed_instance: str | None = None,
    ) -> Optional[tuple[str, str]]:
        """``(implementation, base_folder)`` whose ``task_data.py`` validates ``c``'s datasets, or None.

        A resources server owns its own data and the data of agents that reference it. An agent
        without a reference is owned by the environment server that names it when that server
        ships a ``task_data.py`` (the Harbor layout), else by itself: a self-contained agent
        wrapped by a schema-less environment server (the ``legacy_agent`` layout) validates
        against its own ``task_data.py``. An agent whose reference is dangling is skipped: its
        schema home is the (missing) server.
        """
        impl_key = cls._owning_resources_server_impl(c, server_instance_configs)
        if impl_key is not None:
            return impl_key, "resources_servers"
        if c.SERVER_TYPE != "responses_api_agents":
            return None
        if getattr(c.get_inner_run_server_config(), "resources_server", None) is not None:
            return None
        impl_key = cls._owning_environment_server_impl(c, server_instance_configs, routed_instance)
        if impl_key is not None:
            env_dir = find_server_dir(impl_key, base_folder="environment_servers")
            if env_dir is not None and (env_dir / "task_data.py").is_file():
                return impl_key, "environment_servers"
        return next(iter(c.responses_api_agents)), "responses_api_agents"

    @classmethod
    def _task_data_validator_for(
        cls,
        c: ServerInstanceConfig,
        d: Union[DatasetConfig, BenchmarkDatasetConfig],
        server_instance_configs: List[ServerInstanceConfig],
        task_data_validation: str = "warn",
        routed_instance: str | None = None,
    ) -> Optional[TaskDataValidator]:
        """The validator for ``c``'s dataset ``d``, or None when no schema applies.

        ``task_data_validation`` is the collation's mode. A server schema that does not load is skipped with a
        warning in every mode, as before. A Harbor dataset's own ``task_data.py`` that does not load is a warning in
        ``warn`` mode too, and the rows are then checked for the server's reserved keys alone, as an untyped
        dataset's are (the seed refuses every episode of that taskset with the same error); in ``error`` mode it
        fails the collation, as a row the schema rejects would.
        ``routed_instance`` is the environment server the dataset's taskset routes to.
        It owns the schema when it names the agent.
        """
        home = cls._schema_home_for(c, server_instance_configs, routed_instance)
        if home is None:
            return None
        impl_key, base_folder = home
        server_dir = find_server_dir(impl_key, base_folder=base_folder)
        if server_dir is None:
            # Say so: a schema home that resolves to no server directory used to switch the gate off silently.
            warnings.warn(
                f"Skipping task_data validation for {d.jsonl_fpath}: "
                + _missing_server_dir_hint(impl_key, base_folder, c.name),
                stacklevel=2,
            )
            return None
        try:
            adapter = load_task_data_schema(server_dir)
        except TaskDataSchemaError as e:
            warnings.warn(f"Skipping task_data validation for {impl_key}: {e}", stacklevel=2)
            return None
        if adapter is None:
            return None
        if base_folder == "environment_servers":
            # A Harbor taskset's rows carry the dataset's own fields beside the server's reserved keys: the
            # server's schema checks the reserved keys alone, the dataset's TaskData, when it ships one, the fields.
            folder = cls._taskset_folder(c, d, server_instance_configs)
            if folder is not None:
                from nemo_gym.data.tasks.harbor.task_data import DatasetRowValidator, TaskDataError
                from nemo_gym.data.tasks.harbor.task_data import load_task_data_schema as load_dataset_schema

                try:
                    schema = load_dataset_schema(folder)
                except TaskDataError as e:
                    if task_data_validation == "error":
                        raise
                    warnings.warn(
                        f"{d.jsonl_fpath}: the dataset's task_data.py does not load, so its rows are checked for "
                        f"the reserved keys alone (the seed will refuse every episode of the taskset): {e}",
                        stacklevel=2,
                    )
                    schema = None
                return DatasetRowValidator(
                    server_name=impl_key, adapter=adapter, dataset_fpath=str(d.jsonl_fpath), schema=schema
                )
        return TaskDataValidator(server_name=impl_key, adapter=adapter, dataset_fpath=str(d.jsonl_fpath))

    @classmethod
    def _dataset_metrics_hook_for(
        cls,
        c: ServerInstanceConfig,
        server_instance_configs: List[ServerInstanceConfig],
    ) -> DatasetMetricHook | None:
        home = cls._schema_home_for(c, server_instance_configs)
        if home is None:
            return None
        impl_key, base_folder = home
        server_dir = find_server_dir(impl_key, base_folder=base_folder)
        if server_dir is None:
            warnings.warn(
                f"Skipping the dataset metrics hook lookup for {c.name}: "
                + _missing_server_dir_hint(impl_key, base_folder, c.name),
                stacklevel=2,
            )
            return None
        try:
            return load_dataset_metrics_hook(server_dir)
        except DatasetMetricsHookError as error:
            raise ValueError(f"Invalid dataset metrics hook for {impl_key}: {error}") from error

    def _collate_samples_single_type(
        self,
        type: DatasetType,
        server_instance_configs: List[ServerInstanceConfig],
        task_data_validation: str = "warn",
        num_repeats: Optional[Union[int, Dict[str, int]]] = None,
        *,
        output_dir: Path,
        routed_tasksets: Collection[str] = (),
    ) -> List[Path]:
        paths_to_collate = []
        used_prepare_paths: set[Path] = set()
        source_task_index = -1
        for c in server_instance_configs:
            for d in c.datasets:
                if d.type != type:
                    continue

                prompt_cfg = None
                if d.type == "benchmark" and d.prompt_config:
                    prompt_cfg = load_prompt_config(d.prompt_config)

                data_path = output_dir / Path(d.jsonl_fpath).name
                # Per-declaration output: every declaration of a jsonl_fpath gets its own prepared
                # file (previously a second declaration silently truncated the first, so all copies
                # carried the last declarer's stamp). Candidates are tried until one is unused, so
                # repeats WITHIN one instance also stay distinct: bare stem, then instance-
                # qualified, then instance+dataset-qualified, then numbered.
                candidates = chain(
                    (
                        data_path.with_name(f"{data_path.stem}_prepare.jsonl"),
                        data_path.with_name(f"{data_path.stem}_prepare.{c.name}.jsonl"),
                        data_path.with_name(f"{data_path.stem}_prepare.{c.name}.{d.name}.jsonl"),
                    ),
                    (data_path.with_name(f"{data_path.stem}_prepare.{c.name}.{d.name}.{k}.jsonl") for k in count(2)),
                )
                prepare_path = next(p for p in candidates if p not in used_prepare_paths)
                used_prepare_paths.add(prepare_path)
                # Prepared rows belong to this run; source datasets may be shared or read-only.
                prepare_path.parent.mkdir(parents=True, exist_ok=True)

                # The routing stamp: task_source names the declaring instance; the agent is
                # resolved from it at dispatch time. Collated output carries NO agent_ref — the
                # agent is a run-time choice, never part of the data. Incoming rows that still
                # carry a legacy agent_ref get it stripped (with one warning per file): routing
                # for this dataset comes from the declaration, and passing the stale field
                # through would leak the old coupling into the clean format.
                legacy_agent_ref_rows = 0
                validator = None
                if task_data_validation != "off":
                    validator = self._task_data_validator_for(
                        c,
                        d,
                        self._schema_lookup_configs(server_instance_configs),
                        task_data_validation=task_data_validation,
                        routed_instance=self._routed_instance(d),
                    )
                with open(prepare_path, "w") as target:
                    for row_index, line in enumerate(self._iter_dataset_lines(d)):
                        # --num-repeats replaces the dataset's num_repeats: keep one copy, rollout collection repeats it.
                        if num_repeats is not None and row_index % d.num_repeats:
                            continue
                        row = json.loads(line)

                        row, had_agent_ref = _prepared_row(row, prompt_cfg)
                        if had_agent_ref:
                            legacy_agent_ref_rows += 1
                        # A materialized task row routes by its taskset and names its dataset itself: its
                        # task_source is the dataset folder's name, written at preparation (Harbor rows), and it
                        # never resolves to an instance. Every other row is stamped with the declaring instance.
                        if not (is_materialized_task_row(row) and _own_task_source(row)):
                            row[TASK_SOURCE_KEY_NAME] = c.name
                        if row_index % d.num_repeats == 0:
                            source_task_index += 1
                        # Validate flat rows before conversion, which would hide misplaced fields.
                        # Count each source row once, using its original JSONL line index.
                        if validator is not None and row_index % d.num_repeats == 0:
                            validator.validate_row(row_index // d.num_repeats, row)
                        if d.taskset is not None and is_materialized_task_row(row):
                            # A prepared task row already names its taskset; it must be this dataset's.
                            try:
                                require_row_in_taskset(row, d.taskset)
                            except ValueError as error:
                                raise ValueError(f"{d.jsonl_fpath} row {row_index}: {error}") from error
                        elif d.taskset is not None and d.taskset in routed_tasksets:
                            row = _as_task_row(row, taskset=d.taskset, task_index=source_task_index)
                        elif d.taskset is not None:
                            # Without a route the taskset only names the tasks: the row stays flat and runs as one,
                            # and rollout collection copies this stamp onto its result.
                            row[TASKSET_STAMP_KEY_NAME] = d.taskset
                        target.write(f"{json.dumps(row)}\n")

                if validator is not None and (not validator.report.clean or validator.report.unknown_keys):
                    summary = validator.report.summary()
                    if task_data_validation == "error" and not validator.report.clean:
                        raise ValueError(summary)
                    print(f"[task_data validation]\n{summary}")

                if legacy_agent_ref_rows:
                    warnings.warn(
                        f"{d.jsonl_fpath}: stripped legacy agent_ref from {legacy_agent_ref_rows} rows "
                        "(deprecated in source datasets; routing comes from the config declaration).",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                paths_to_collate.append(prepare_path)

        return paths_to_collate

    def collate_samples(
        self,
        config: TrainDataProcessorConfig,
        server_instance_configs: List[ServerInstanceConfig],
        dataset_type_to_aggregate_metrics: Dict[str, DatasetMetrics],
    ) -> None:
        final_fpaths: Dict[DatasetType, Path] = dict()
        conflicting_fpaths: List[str] = []
        for type in config.in_scope_dataset_types:
            if type not in dataset_type_to_aggregate_metrics:
                continue

            aggregate_metrics = dataset_type_to_aggregate_metrics[type]
            aggregate_metrics = aggregate_metrics.aggregate()

            aggregate_metrics_dict = aggregate_metrics.model_dump_for_output()
            d = next(
                (dataset for c in server_instance_configs for dataset in c.datasets if dataset.type == type),
                None,
            )
            if d is not None:
                # Routing choices and catalog declarations do not change source metrics. The preparation fields
                # stay: this sidecar has always recorded them, and an existing one is validated key by key.
                aggregate_metrics_dict = (
                    d.model_dump(mode="json", exclude=_sidecar_excluded_dataset_fields(d, preparation=False))
                    | aggregate_metrics_dict
                )

            parent = Path(config.output_dirpath)
            parent.mkdir(exist_ok=True, parents=True)
            metrics_fpath = parent / f"{type}_metrics.json"
            maybe_conflicting_metrics_fpath = self._validate_aggregate_metrics(
                aggregate_metrics_dict=aggregate_metrics_dict,
                metrics_fpath=metrics_fpath,
            )
            if maybe_conflicting_metrics_fpath is not None:
                conflicting_fpaths.append(str(maybe_conflicting_metrics_fpath))

                if config.overwrite_metrics_conflicts:
                    pass
                else:
                    continue

            with open(metrics_fpath, "w") as f:
                json.dump(aggregate_metrics_dict, f, indent=4)

            paths_to_collate = self._collate_samples_single_type(
                type=type,
                server_instance_configs=server_instance_configs,
                task_data_validation=config.effective_task_data_validation,
                num_repeats=config.num_repeats,
                output_dir=parent / "prepared" / type,
                routed_tasksets=config.environment_server_routes.keys(),
            )
            collated_fpath = parent / f"{type}.jsonl"
            with open(collated_fpath, "wb") as outfile:
                for path in tqdm(paths_to_collate, desc=f"Collating {type} datasets"):
                    with open(path, "rb") as infile:
                        copyfileobj(infile, outfile)

            print(f"Aggregate metrics for {metrics_fpath}")
            pprint(aggregate_metrics_dict)

            final_fpaths[type] = collated_fpath

        if conflicting_fpaths:
            conflicting_fpaths_str = "\n- ".join([""] + conflicting_fpaths)
            target_fpaths_str = "\n- ".join(
                [""] + [fp.replace("_conflict.json", ".json") for fp in conflicting_fpaths]
            )
            print_str = f"""
Found conflicting aggregate metrics that need to be corrected:{conflicting_fpaths_str}

This could be due to a change in how metrics are calculated, leading to outdated metrics. Try deleting the below file(s) and rerunning data preparation:{target_fpaths_str}
"""
            if config.overwrite_metrics_conflicts:
                print(print_str)
            else:
                raise ValueError(print_str)

        final_fpaths_str = "\n- ".join([""] + [f"{type}: {fpath}" for type, fpath in final_fpaths.items()])
        print(f"View your final data!{final_fpaths_str}")


def validate_backend_credentials(backend: str) -> tuple[bool, str]:
    """Check if required env variables are present for the chosen backend"""
    global_config = get_global_config_dict()

    if backend == "gitlab":
        required = ["mlflow_tracking_uri", "mlflow_tracking_token"]
        missing = [k for k in required if k not in global_config or not global_config[k]]
        if missing:
            return False, (
                f"GitLab backend selected but missing credentials: {missing}\n"
                f"Add to env.yaml:\n"
                f"  mlflow_tracking_uri: <your_gitlab_uri>\n"
                f"  mlflow_tracking_token: <your_gitlab_token>"
            )

    elif backend == "huggingface":
        required = [HF_TOKEN_KEY_NAME]
        missing = [k for k in required if k not in global_config or not global_config[k]]
        if missing:
            return False, (
                f"HuggingFace backend selected but missing credentials: {missing}\n"
                f"Add to env.yaml:\n"
                f"  {HF_TOKEN_KEY_NAME}: <your_hf_token>\n"
            )

    return True, ""


# Backward-compatibility shim (CLI refactor): this CLI entry point moved to `nemo_gym.cli.dataset`.
# Re-exported lazily to avoid a circular import; accessing it emits a DeprecationWarning.
from nemo_gym.utils.compat import moved_attr_getter  # noqa: E402


__getattr__ = moved_attr_getter(
    __name__,
    {
        "prepare_data": "nemo_gym.cli.dataset",
    },
)
