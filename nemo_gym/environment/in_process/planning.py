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

"""Plan a benchmark: resolve it, prepare its data, build its plan and collate its rows."""

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf

from nemo_gym.config.config_types import ConfigError, ignoring_command_line
from nemo_gym.config.global_config import (
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    scoped_global_config_dict,
)
from nemo_gym.data.task_selection import row_task_id
from nemo_gym.data.tasks.harbor.prepare import HarborBenchmark
from nemo_gym.environment.assets import asset_config_path
from nemo_gym.environment.benchmark_preparation import (
    PrepareBenchmarkConfig,
    gym_relative_path,
    plan_for_config,
    read_jsonl_rows,
)
from nemo_gym.environment.in_process.harbor import HarborRun, prepare_harbor_run, resolve_harbor_benchmark
from nemo_gym.environment.in_process.overrides import _checked_overrides
from nemo_gym.eval.eval_plan import EvalPlan, PlanBenchmark, PlanGym, build_eval_plan
from nemo_gym.package_info import __version__
from nemo_gym.utils.decorators import experimental
from nemo_gym.utils.gym_commit import installed_gym_commit


@dataclass(frozen=True)
class PlannedBenchmark:
    """A prepared benchmark: its plan (task ids and input digests) and the collated rows to run."""

    plan: EvalPlan
    rows: list[dict[str, Any]]
    harbor: Optional[HarborRun] = None
    # The supporting images the runtime has to provide, by name: "model-sidecar" when an agent or environment
    # server runs the policy model as a sidecar of the task sandbox, then "tool-sidecar" when a Resources Server
    # runs its tools as one. Planning only reads the settings, never the images.
    required_images: tuple[str, ...] = ()

    def task_ids(self) -> list[str]:
        return [task.task_id.task_id for task in self.plan.tasks]

    def task_digests(self) -> dict[str, str]:
        """Each planned task's id mapped to the digest of its input, which changes when the input changes."""
        return {task.task_id.task_id: task.digest for task in self.plan.tasks}

    @property
    def gym_commit(self) -> Optional[str]:
        """The Gym commit the plan was made with, or None when Gym was not installed from a git checkout."""
        return self.plan.gym.commit

    def to_json(self) -> str:
        """The planned benchmark as JSON text, for handing it to another process; `from_json` reads it back."""
        saved: dict[str, Any] = {
            "plan": self.plan.model_dump(mode="json", by_alias=True),
            "rows": self.rows,
            "required_images": list(self.required_images),
        }
        if self.harbor is not None:
            saved["harbor"] = self.harbor.to_dict()
        return json.dumps(saved, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "PlannedBenchmark":
        saved = json.loads(text)
        harbor = saved.get("harbor")
        return cls(
            plan=EvalPlan.model_validate(saved["plan"]),
            rows=saved["rows"],
            harbor=None if harbor is None else HarborRun.from_dict(harbor),
            required_images=tuple(saved.get("required_images", ())),
        )


@experimental(once=True)
def plan_benchmark(
    benchmark: str,
    *,
    task_ids: Optional[Sequence[str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    work_dir: Optional[Path] = None,
    sandbox: Optional[str] = None,
) -> PlannedBenchmark:
    """Resolve the benchmark `NAME[/FLAVOR]`, prepare its data, build its plan and collate its rows.

    `overrides` are config keys merged on top, as a nested dict like the config file's; a dotted key is refused
    (`ConfigError`), because it would be one literal key here but a path on the command line.
    `work_dir` receives the collated files; a temporary directory is used when it is None.

    The caller's command line and active exporters are left alone. The benchmark's prepare script sees
    `overrides` as its Gym configuration, which is this process's configuration only while it runs.

    A benchmark whose config sets `harbor_target` (a Harbor-backed benchmark) is prepared as
    `gym eval run --benchmark NAME` prepares it: `task_ids` select tasks of the target by exact id, `sandbox` names
    the sandbox provider as `--sandbox` does, and the rows are the target's materialized tasks. The files the servers
    start from are written to `work_dir`, which is then required and must outlive `serve_benchmark`. The plan lists
    each task once, whatever `num_repeats` the benchmark sets. `PlannedBenchmark.harbor` records the dataset, the
    images and the configuration files.
    """
    harbor = resolve_harbor_benchmark(benchmark)
    if harbor is not None:
        return _plan_harbor_benchmark(benchmark, harbor, task_ids, overrides, work_dir, sandbox)
    if sandbox is not None:
        raise ConfigError(f"sandbox applies to a Harbor-backed benchmark; {benchmark!r} is not one")
    global_config_dict = _benchmark_config(asset_config_path("benchmark", benchmark), overrides)
    with ignoring_command_line(), scoped_global_config_dict(global_config_dict):
        plan = plan_for_config(global_config_dict, PrepareBenchmarkConfig.model_validate(global_config_dict), task_ids)
        if work_dir is None:
            with tempfile.TemporaryDirectory(prefix="gym-collate-") as directory:
                rows = _collated_rows(global_config_dict, Path(directory))
        else:
            rows = _collated_rows(global_config_dict, work_dir)
    if task_ids is not None:
        rows = [row for row in rows if row_task_id(row) in set(task_ids)]
    return PlannedBenchmark(plan=plan, rows=rows, required_images=_required_images(global_config_dict))


def _plan_harbor_benchmark(
    benchmark: str,
    harbor: HarborBenchmark,
    task_ids: Optional[Sequence[str]],
    overrides: Optional[Mapping[str, Any]],
    work_dir: Optional[Path],
    sandbox: Optional[str],
) -> PlannedBenchmark:
    if work_dir is None:
        raise ConfigError(
            f"Benchmark {benchmark!r} runs the Harbor target {harbor.target!r}: pass work_dir, which holds the "
            "configuration the servers start from and must outlive serve_benchmark"
        )
    with ignoring_command_line():
        prepared = prepare_harbor_run(
            harbor, task_ids=task_ids, overrides=_checked_overrides(overrides), sandbox=sandbox, work_dir=work_dir
        )
        plan = build_eval_plan(
            prepared.rows,
            benchmark=PlanBenchmark(name=benchmark, config_paths=[gym_relative_path(str(harbor.config_path))]),
            taskset=prepared.taskset,
            gym=PlanGym(version=__version__, commit=installed_gym_commit()),
            selected_task_ids=task_ids,
        )
    # The servers start from the run's files and the overrides (`serve_benchmark`), so those decide the sidecar.
    required_images = _required_images(_run_config(prepared.run.config_paths, overrides))
    return PlannedBenchmark(plan=plan, rows=prepared.rows, harbor=prepared.run, required_images=required_images)


def _required_images(global_config_dict: Mapping[str, Any]) -> tuple[str, ...]:
    """The images the runtime must provide, in a fixed order.

    "model-sidecar" comes first when an agent or environment server sets `model_sidecar`, then "tool-sidecar" when a
    Resources Server sets `tool_sidecar`. Each setting is selected as a node, which follows an alias to it but
    resolves none of its children: the sidecar's image may come from the runtime environment, which planning does
    not have.
    """
    config = global_config_dict if isinstance(global_config_dict, DictConfig) else OmegaConf.create(global_config_dict)
    sidecars = (
        ("model-sidecar", "model_sidecar", ("responses_api_agents", "environment_servers")),
        ("tool-sidecar", "tool_sidecar", ("resources_servers",)),
    )
    return tuple(
        image
        for image, setting, server_types in sidecars
        if any(_sets(config, server_type, setting) for server_type in server_types)
    )


def _sets(config: DictConfig, server_type: str, setting: str) -> bool:
    """Whether any server of this type sets `setting` to something other than null."""
    for instance, instance_config in OmegaConf.to_container(config, resolve=False).items():
        servers = instance_config.get(server_type) if isinstance(instance_config, Mapping) else None
        if not isinstance(servers, Mapping):
            continue
        for server, server_config in servers.items():
            if (
                isinstance(server_config, Mapping)
                and setting in server_config
                and OmegaConf.select(config[instance][server_type][server], setting) is not None
            ):
                return True
    return False


def _benchmark_config(config_path: str, overrides: Optional[Mapping[str, Any]]) -> DictConfig:
    """The resolved config for one benchmark, built without reading sys.argv or caching it process-wide."""
    initial = OmegaConf.merge(
        GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
        {"config_paths": [config_path]},
        _checked_overrides(overrides),
    )
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(initial_global_config_dict=initial, skip_load_from_cli=True, skip_exporters=True)
    )


def _run_config(config_paths: Sequence[str], overrides: Optional[Mapping[str, Any]]) -> DictConfig:
    """The config a Harbor run's servers start from, composed as `serve_benchmark` composes it but without a model."""
    initial = OmegaConf.merge(
        GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
        {"config_paths": list(config_paths)},
        _checked_overrides(overrides),
    )
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(initial_global_config_dict=initial, skip_load_from_cli=True, skip_exporters=True)
    )


def _collated_rows(global_config_dict: DictConfig, output_dir: Path) -> list[dict[str, Any]]:
    from nemo_gym.data.dataset_preparation import TrainDataProcessor

    TrainDataProcessor().run(
        OmegaConf.merge(global_config_dict, {"mode": "train_preparation", "output_dirpath": str(output_dir)})
    )
    collated = output_dir / "benchmark.jsonl"
    if not collated.exists():
        raise ConfigError(f"Collation did not produce {collated}")
    return read_jsonl_rows(collated)
