# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a Harbor-backed benchmark for the in-process API: the rows and the configuration that serves them.

A benchmark whose config sets `harbor_target` has no `datasets:` of its own. `gym eval run --benchmark NAME` resolves
the target into one row per task, writes a run config that binds those rows to the `harbor` environment server, and
starts the servers from that config. `prepare_harbor_run` does the same preparation for Python callers
(`plan_benchmark` and `serve_benchmark` in `nemo_gym.environment.in_process`) and records what it produced in a
`HarborRun`.
"""

import glob
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import CONFIG_PATHS_KEY_NAME
from nemo_gym.data.tasks.harbor.build_options import merged_config
from nemo_gym.data.tasks.harbor.build_plan import BuildError
from nemo_gym.data.tasks.harbor.errors import HarborTaskError
from nemo_gym.data.tasks.harbor.hub import HubError
from nemo_gym.data.tasks.harbor.manifest import ManifestError
from nemo_gym.data.tasks.harbor.prepare import (
    HARBOR_TARGET_KEY,
    HarborBenchmark,
    PreparedTaskset,
    _listed,
    harbor_benchmark,
    prepare_target,
    resolve_sandbox_config,
    write_run_configs,
)
from nemo_gym.data.tasks.harbor.prepare_settings import (
    config_source,
    pairing_override,
    preparation_settings,
    require_sandbox_provider,
)
from nemo_gym.data.tasks.harbor.registry import ImageConfigError
from nemo_gym.environment.assets import asset_config_path
from nemo_gym.environment.benchmark_preparation import read_jsonl_rows


@dataclass(frozen=True)
class HarborRun:
    """What preparing a Harbor-backed benchmark produced, beyond the rows.

    `dataset_digest` and `dataset_toml_digest` identify the dataset the task folders came from and the Gym settings
    applied to it; `images` lists every image a run starts (task, verifier and Compose service images, as recorded).
    A plan's task digests already change with a task folder's content; these also change when the dataset or its
    settings move, or an image reference does. `skipped` names the tasks preparation left out (a task folder that
    does not load, an image that does not build, a Compose file the sandbox provider cannot run) with the reason;
    they are not in the plan.

    `config_paths` are the files, in merge order, that start the servers. They live in the `work_dir` of the process
    that prepared the run, so they describe that process's files only: another process prepares again.
    """

    target: str
    agent: str
    sandbox: str | None
    dataset_digest: str | None
    dataset_toml_digest: str | None
    images: tuple[str, ...]
    config_paths: tuple[str, ...]
    skipped: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "agent": self.agent,
            "sandbox": self.sandbox,
            "dataset_digest": self.dataset_digest,
            "dataset_toml_digest": self.dataset_toml_digest,
            "images": list(self.images),
            "config_paths": list(self.config_paths),
            "skipped": dict(self.skipped),
        }

    @classmethod
    def from_dict(cls, saved: Mapping[str, Any]) -> "HarborRun":
        return cls(
            target=saved["target"],
            agent=saved["agent"],
            sandbox=saved["sandbox"],
            dataset_digest=saved["dataset_digest"],
            dataset_toml_digest=saved["dataset_toml_digest"],
            images=tuple(saved["images"]),
            config_paths=tuple(saved["config_paths"]),
            skipped=dict(saved["skipped"]),
        )


@dataclass(frozen=True)
class PreparedHarborRun:
    run: HarborRun
    rows: list[dict[str, Any]]
    taskset: str


def prepare_harbor_run(
    benchmark: HarborBenchmark,
    *,
    task_ids: Sequence[str] | None,
    overrides: Mapping[str, Any],
    sandbox: str | None,
    work_dir: Path,
) -> PreparedHarborRun:
    """Resolve the benchmark's Harbor target into rows and write the run config in a new directory under `work_dir`.

    `task_ids` selects tasks by exact id (None: every task); an empty selection is a `ConfigError`, raised before
    anything is prepared. `overrides` and `sandbox` play the roles of the command-line overrides and `--sandbox NAME`
    of `gym eval run`: the `builds:`, sandbox and Compose overlay settings preparation reads come from the `--sandbox`
    provider file, the benchmark's config, `env.yaml` and `overrides`, the last winning as a command-line override
    does. Task containers have no default sandbox provider, so either `sandbox` or a top-level `sandbox:` block in
    those sources must configure one; a missing or malformed sandbox configuration is refused as a `ConfigError` before
    anything is prepared. `overrides` cannot set `config_paths` or `harbor_target` (`checked_harbor_overrides`).

    A task that preparation leaves out is not planned and is listed in `HarborRun.skipped`, as
    `gym eval run --skip-unloadable` leaves it out. A selected id that is not a task of the target, or that
    preparation left out, is a `ConfigError`.

    Every call writes into a directory of its own under `work_dir`, so two plans prepared there never share, or
    overwrite, each other's files.
    """
    if task_ids is not None and not task_ids:
        raise ConfigError("task_ids is empty: pass None to plan every task, or at least one task id")
    checked_harbor_overrides(benchmark, overrides)
    if sandbox is not None and (not isinstance(sandbox, str) or not sandbox.strip()):
        raise ConfigError(
            f"Harbor target {benchmark.target!r}: `sandbox` must name a sandbox provider "
            "(for example `sandbox='docker'` or `sandbox='opensandbox'`)"
        )
    try:
        files = [resolve_sandbox_config(sandbox)] if sandbox is not None else []
        source = config_source(
            merged_config({**overrides, CONFIG_PATHS_KEY_NAME: [str(benchmark.config_path)]}, files)
        )
        provider = require_sandbox_provider(
            source,
            hint=(
                "pass `sandbox` (for example `sandbox='docker'` or `sandbox='opensandbox'`) "
                "or define a `sandbox:` block in the benchmark config, env.yaml or overrides"
            ),
        )
    except ValueError as error:
        raise ConfigError(f"Harbor target {benchmark.target!r}: {error}") from error
    work_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = Path(tempfile.mkdtemp(prefix="harbor-plan-", dir=work_dir))
    agent = benchmark.agent
    only = None if task_ids is None else [glob.escape(task_id) for task_id in task_ids]
    try:
        prepared = prepare_target(
            benchmark.target,
            only=only,
            output_root=plan_dir,
            rows_name=f"tasks_{agent.instance_name}.jsonl",
            agent=agent.impl_name,
            allow_unsupported_pairing=pairing_override(source),
            **preparation_settings(source),
        )
        _require_selection(prepared, task_ids)
        _, config_paths = write_run_configs(prepared, agent, sandbox=sandbox, benchmark_run=True)
    except (HarborTaskError, HubError, BuildError, ImageConfigError, ManifestError, ValueError) as error:
        raise ConfigError(f"Harbor target {benchmark.target!r}: {error}") from error
    run = HarborRun(
        target=benchmark.target,
        agent=agent.instance_name,
        sandbox=sandbox if sandbox is not None else provider,
        dataset_digest=prepared.dataset_digest,
        dataset_toml_digest=prepared.dataset_toml_digest,
        images=prepared.images,
        config_paths=tuple(str(path) for path in config_paths),
        skipped=dict(prepared.skipped),
    )
    return PreparedHarborRun(run=run, rows=read_jsonl_rows(prepared.rows_path), taskset=prepared.taskset)


def checked_harbor_overrides(benchmark: HarborBenchmark, overrides: Mapping[str, Any]) -> None:
    """Refuse overrides that would change what a Harbor-backed benchmark is rather than how it runs.

    `config_paths` would replace the files the benchmark is composed from, and `harbor_target` the tasks it runs; as
    under `gym eval run --benchmark NAME`, the benchmark's config decides both. Run another benchmark instead.
    """
    for key in (CONFIG_PATHS_KEY_NAME, HARBOR_TARGET_KEY):
        if key in overrides:
            raise ConfigError(
                f"Benchmark {benchmark.config_path} sets {key} itself; overrides cannot change it. "
                "Use a benchmark whose config sets the value you need."
            )


def _require_selection(prepared: PreparedTaskset, task_ids: Sequence[str] | None) -> None:
    if task_ids is None:
        return
    left_out = {task_id: prepared.skipped[task_id] for task_id in task_ids if task_id in prepared.skipped}
    if left_out:
        raise ValueError(f"{len(left_out)} selected task(s) could not be prepared:{_listed(left_out)}")
    unknown = sorted(set(task_ids) - {task.task_id for task in prepared.tasks})
    if unknown:
        raise ValueError(f"no tasks with ids {unknown}")


def require_run_files(run: HarborRun) -> None:
    """Refuse a `HarborRun` whose configuration files are not on this machine (it was prepared elsewhere)."""
    missing = [path for path in run.config_paths if not Path(path).is_file()]
    if missing:
        raise ConfigError(
            f"The configuration files of Harbor target {run.target!r} are missing: {missing}. "
            "They belong to the process that planned the benchmark; plan it again here before serving."
        )


def resolve_harbor_benchmark(benchmark: str) -> Optional[HarborBenchmark]:
    """The Harbor target the benchmark's config sets, or None for a benchmark that composes its own servers."""
    try:
        return harbor_benchmark(asset_config_path("benchmark", benchmark))
    except ValueError as error:
        raise ConfigError(str(error)) from error
