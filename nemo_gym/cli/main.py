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
import argparse
import importlib
import json
import logging
import os
import re
import shlex
import signal
import sys
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING

from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, _augment_sys_path
from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.artifacts.exporter_registry import DEFAULT_RUN_EXPORTER, RUN_EXPORTERS
from nemo_gym.cli.utils import exit_cleanly_on_config_error, exit_cleanly_on_job_error
from nemo_gym.environment.assets import asset_config_path
from nemo_gym.package_info import __description__


if TYPE_CHECKING:
    from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.utils.text import did_you_mean
from nemo_gym.utils.text import hydra_quote as _hydra_quote


logger = logging.getLogger(__name__)

VERSION_TARGET = "nemo_gym.cli.general:version"


class _GymArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that appends a difflib "did you mean?" hint to invalid-choice errors.

    Covers mistyped commands/groups and bad --flag choices (e.g. --storage), since argparse validates all of them
    as choices against the registry baked into the parser.
    """

    def error(self, message: str) -> None:
        match = re.search(r"invalid choice: '([^']+)' \(choose from (.+)\)", message)
        if match:
            typo = match.group(1)
            choices = re.findall(r"'([^']+)'", match.group(2))
            if not choices:
                choices = [choice.strip() for choice in match.group(2).split(",")]
            message += did_you_mean(typo, choices)
        super().error(message)


@dataclass(frozen=True)
class Flag:
    # Register this flag's argument(s) on a command's subparser.
    register: Callable[[argparse.ArgumentParser], None]
    # Turn the parsed value into leading Hydra override tokens (default: contributes nothing).
    translate_to_hydra: Callable[[argparse.Namespace], list[str]] = lambda args: []


@dataclass(frozen=True)
class Command:
    # What to run: either a "module:function" string (lazily imported and called with no args),
    # or a callable(args, overrides) that owns dispatch (e.g. picks the target from parsed flags).
    target: str | Callable[[argparse.Namespace, list[str]], None]
    # One-line help shown in the parent listing and atop this command's own --help.
    summary: str | None = None
    # Flags this command accepts; reusable ones (e.g. CONFIG) are shared across commands.
    flags: tuple[Flag, ...] = field(default_factory=tuple)


def dispatch(target: str, overrides: list[str]) -> None:
    module_path, func_name = target.split(":")
    # Drop the parsed command tokens so the downstream Hydra parsing only sees overrides.
    sys.argv = [sys.argv[0], *overrides]
    func = getattr(importlib.import_module(module_path), func_name)
    func()


def _value_flag(
    name: str,
    hydra_key: str,
    flag_help: str,
    *,
    aliases: tuple[str, ...] = (),
    choices: tuple[str, ...] | None = None,
    metavar: str | None = None,
    quote: bool = False,
) -> Flag:
    """A `--name VALUE` flag that maps to the Hydra override `+<hydra_key>=VALUE` (omitted when unset).

    `quote=True` passes VALUE as a literal string (see `_hydra_quote`), for filenames and free text.
    """
    dest = name.replace("-", "_")
    return Flag(
        register=lambda p: p.add_argument(
            f"--{name}", *aliases, dest=dest, choices=choices, metavar=metavar, help=flag_help
        ),
        translate_to_hydra=lambda args: (
            [f"+{hydra_key}={_hydra_quote(getattr(args, dest)) if quote else getattr(args, dest)}"]
            if getattr(args, dest) is not None
            else []
        ),
    )


def _bool_flag(name: str, hydra_key: str, flag_help: str) -> Flag:
    """A `--name` store_true flag that maps to the Hydra override `+<hydra_key>=true` when set."""
    dest = name.replace("-", "_")
    return Flag(
        register=lambda p: p.add_argument(f"--{name}", action="store_true", help=flag_help),
        translate_to_hydra=lambda args: [f"+{hydra_key}=true"] if getattr(args, dest) else [],
    )


def _split_comma_separated(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",")]
    if not all(values):
        raise argparse.ArgumentTypeError("check IDs must be a comma-separated list without empty entries")
    return values


def _limit_fraction_or_none(value: str) -> float | None:
    """A run-health limit: a fraction in [0, 1], or ``none`` (any case) for no limit."""
    if value.strip().lower() == "none":
        return None
    try:
        fraction = float(value)
    except ValueError:
        fraction = float("nan")
    if not 0 <= fraction <= 1:
        raise argparse.ArgumentTypeError(f"expected a fraction in [0, 1] or none, got {value!r}")
    return fraction


def _csv_list_flag(name: str, hydra_key: str, flag_help: str) -> Flag:
    """A comma-separated CLI value translated to a Hydra list override."""
    dest = name.replace("-", "_")
    return Flag(
        register=lambda p: p.add_argument(
            f"--{name}",
            dest=dest,
            type=_split_comma_separated,
            metavar="CHECK[,CHECK...]",
            help=flag_help,
        ),
        translate_to_hydra=lambda args: (
            [f"+{hydra_key}={json.dumps(getattr(args, dest), separators=(',', ':'))}"]
            if getattr(args, dest) is not None
            else []
        ),
    )


def _comma_list_flag(name: str, hydra_key: str, flag_help: str, *, metavar: str) -> Flag:
    """A `--name "A,B"` flag that maps to the Hydra override `+<hydra_key>=["A","B"]`"""
    dest = name.replace("-", "_")

    def to_hydra(args: argparse.Namespace) -> list[str]:
        raw = getattr(args, dest)
        if raw is None:
            return []
        items = [item.strip() for item in raw.split(",") if item.strip()]
        return [f"+{hydra_key}=[{','.join(json.dumps(item) for item in items)}]"]

    return Flag(
        register=lambda p: p.add_argument(f"--{name}", dest=dest, metavar=metavar, help=flag_help),
        translate_to_hydra=to_hydra,
    )


def _compare_candidates_flag() -> Flag:
    def to_hydra(args: argparse.Namespace) -> list[str]:
        if args.candidates is None:
            return []

        paths = args.candidates.strip()
        # [a] is a literal path. Leave lists such as [a,b] and [[a]] intact for ComparisonConfig.
        bracketed = paths.startswith("[") and paths.endswith("]")
        if bracketed and ("," in paths or paths[1:].lstrip().startswith("[")):
            value = _hydra_quote(paths)
        else:
            items = [_hydra_quote(path.strip()) for path in paths.split(",") if path.strip()]
            value = f"[{','.join(items)}]"
        return [f"+candidate_rollouts_jsonl_fpaths={value}"]

    return Flag(
        register=lambda p: p.add_argument(
            "--candidates",
            metavar="PATHS",
            help="Candidate rollout paths in checkpoint order. Use 'a,b' for two checkpoints or '[a,[b1,b2]]' to pool "
            "two runs of the second checkpoint. Multiple checkpoints are ranked by highest mean/reward by default.",
        ),
        translate_to_hydra=to_hydra,
    )


# Shared flag: load Gym config files. Reused by every command that reads server/benchmark configs.
CONFIG = Flag(
    register=lambda p: p.add_argument(
        "--config",
        action="append",
        metavar="PATH",
        help="Config file to load; repeatable. Maps to +config_paths=[...].",
    ),
    translate_to_hydra=lambda args: [f"+config_paths=[{','.join(args.config)}]"] if args.config else [],
)

# Shared flag: select the storage backend. Reused by `dataset upload` and `dataset download`.
STORAGE = Flag(
    register=lambda p: p.add_argument(
        "--storage", choices=("hf", "gitlab"), default="hf", help="Storage backend (default: hf)."
    )
)

# Shared model-server flags. Reused by commands that spin up / target a model server (`eval run`, `env start`).
# --model is the served model identifier across all backends: an API model name, an HF id, or a local checkpoint
# path, interpreted per --model-type (e.g. a path/HF id to serve with local_vllm_model).
MODEL = _value_flag(
    "model",
    "policy_model_name",
    "Model name, HF id, or local checkpoint path (interpreted per --model-type).",
    aliases=("-m",),
)
MODEL_URL = _value_flag("model-url", "policy_base_url", "Model server base URL.")
MODEL_API_KEY = _value_flag("model-api-key", "policy_api_key", "Model server API key.")


# Shared flag: select a single resources server by name. Reused by `env test`, `env init`, and `env packages`.
RESOURCES_SERVER = Flag(
    register=lambda p: p.add_argument("--resources-server", metavar="NAME", help="Name of the resources server."),
    translate_to_hydra=lambda args: (
        [f"+entrypoint=resources_servers/{args.resources_server}"] if args.resources_server else []
    ),
)

# Shared flag: emit machine-readable JSON instead of human output. Reused by reporting commands (version, list,
# env status). Each command reads the reserved `json` config key ad hoc via
# global_config_dict.get(JSON_OUTPUT_KEY_NAME) (see general.py, eval.py, env.py).
# SUPPRESS so an absent trailing `--json` can't overwrite one given before the subcommand (see build_parser).
JSON = Flag(
    register=lambda p: p.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="Output as machine-readable JSON."
    ),
    translate_to_hydra=lambda args: ["+json=true"] if getattr(args, "json", False) else [],
)

# `gym env validate --server-types`: text a caller put in the run args as a stand-in, so an error on it is not real.
IGNORE_INPUT_CONTAINING = Flag(
    register=lambda p: p.add_argument(
        "--ignore-input-containing",
        action="append",
        metavar="TEXT",
        help="With --server-types: report no error whose input contains TEXT. Repeatable.",
    ),
    translate_to_hydra=lambda args: (
        [f"+ignore_input_containing=[{','.join(_hydra_quote(text) for text in args.ignore_input_containing)}]"]
        if args.ignore_input_containing
        else []
    ),
)

# `gym list <type> [<name>]`: an optional component name. When given, the listing command inspects that one
# component (surfaced as the reserved `component_name` config key) instead of listing all.
NAME = Flag(
    register=lambda p: p.add_argument(
        "name", nargs="?", metavar="NAME", help="Inspect a single component by name instead of listing all."
    ),
    translate_to_hydra=lambda args: [f"+component_name={args.name}"] if getattr(args, "name", None) else [],
)

# `gym search [<type>] <query>`: an optional component type plus the query. The query is surfaced to the
# chosen listing command as the reserved `query` config key; the type only picks which command to run
# (see `_search`). A lone positional is the query, defaulting to the unified environment catalog.
_SEARCHABLE_TYPES = {
    "benchmarks": "nemo_gym.cli.eval:list_benchmarks",
    "environments": "nemo_gym.cli.env:list_environments",
    "agents": "nemo_gym.cli.agents:list_agents",
    "models": "nemo_gym.cli.models:list_models",
    "resources-servers": "nemo_gym.cli.resources_servers:list_resources_servers",
}

SEARCH_TERMS = Flag(
    register=lambda p: (
        p.add_argument(
            "component_type",
            nargs="?",
            choices=list(_SEARCHABLE_TYPES),
            help="Component type to search (default: environments).",
        ),
        p.add_argument(
            "query",
            metavar="QUERY",
            help="Text matched (substring or fuzzy) against a component's name, description, and key metadata.",
        ),
    ),
    translate_to_hydra=lambda args: [f"+query={_hydra_quote(args.query)}"] if getattr(args, "query", None) else [],
)


def _search(args: argparse.Namespace, overrides: list[str]) -> None:
    """`gym search [<type>] <query>`: dispatch to the chosen type's listing command (default environments),
    which filters itself to the `query` config key already in `overrides`."""
    component_type = getattr(args, "component_type", None)
    if component_type in {"environments", "benchmarks"}:
        kind = component_type.removesuffix("s")
        dispatch("nemo_gym.cli.env:list_environments", [f"+catalog_kind={kind}", *overrides])
        return
    dispatch(_SEARCHABLE_TYPES[component_type or "environments"], overrides)


def _list_benchmarks(_args: argparse.Namespace, overrides: list[str]) -> None:
    """List the benchmark view of the unified workload catalog."""
    dispatch("nemo_gym.cli.env:list_environments", ["+catalog_kind=benchmark", *overrides])


def _parsed_onboarding_name(args: argparse.Namespace) -> str | None:
    value = getattr(args, "onboarding_name", None)
    return value if value and "=" not in value else None


ONBOARDING_NAME = Flag(
    register=lambda p: p.add_argument("onboarding_name", nargs="?", metavar="NAME", help="Workload name."),
    translate_to_hydra=lambda args: (
        [f"+onboarding_name={json.dumps(name)}"]
        if (name := _parsed_onboarding_name(args))
        else ([args.onboarding_name] if getattr(args, "onboarding_name", None) else [])
    ),
)

CATALOG_KIND = _value_flag(
    "kind",
    "catalog_kind",
    "Workload kind.",
    choices=("environment", "benchmark"),
)


def _register_init_target(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resources-server", metavar="NAME", help="Name of the resources server.")
    group.add_argument("--environment", dest="scaffold_environment", metavar="NAME", help="Environment name.")
    group.add_argument("--benchmark", dest="scaffold_benchmark", metavar="NAME", help="Benchmark name.")


def _translate_init_target(args: argparse.Namespace) -> list[str]:
    if args.scaffold_environment:
        return ["+scaffold_kind=environment", f"+scaffold_name={json.dumps(args.scaffold_environment)}"]
    if args.scaffold_benchmark:
        return ["+scaffold_kind=benchmark", f"+scaffold_name={json.dumps(args.scaffold_benchmark)}"]
    return [f"+entrypoint=resources_servers/{args.resources_server}"] if args.resources_server else []


INIT_TARGET = Flag(register=_register_init_target, translate_to_hydra=_translate_init_target)

REWARD_RANGE = Flag(
    register=lambda p: p.add_argument(
        "--reward-range",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="Declared inclusive reward range.",
    ),
    translate_to_hydra=lambda args: (
        [f"+reward_range=[{args.reward_range[0]},{args.reward_range[1]}]"] if args.reward_range else []
    ),
)


def _register_reward_direction(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--higher-is-better",
        dest="higher_is_better",
        action="store_const",
        const=True,
        help="Declare that larger rewards are better.",
    )
    group.add_argument(
        "--lower-is-better",
        dest="higher_is_better",
        action="store_const",
        const=False,
        help="Declare that smaller rewards are better.",
    )


REWARD_DIRECTION = Flag(
    register=_register_reward_direction,
    translate_to_hydra=lambda args: (
        [f"+higher_is_better={str(args.higher_is_better).lower()}"] if args.higher_is_better is not None else []
    ),
)


def _asset_selector(flag: str, *, repeatable: bool = False) -> Flag:
    """A `--<flag> NAME` selector that resolves the named asset to a config and adds it to +config_paths.

    Repeatable selectors accumulate, composing several components the way `--config` does.
    """
    dest = flag.replace("-", "_")

    def translate_to_hydra(args: argparse.Namespace) -> list[str]:
        selected = getattr(args, dest)
        if not selected:
            return []
        names = selected if isinstance(selected, list) else [selected]
        return [f"+config_paths=[{','.join(asset_config_path(flag, name) for name in names)}]"]

    return Flag(
        register=lambda p: p.add_argument(
            f"--{flag}",
            metavar="NAME",
            action="append" if repeatable else "store",
            help=f"Load the named {flag} config." + (" Repeatable." if repeatable else ""),
        ),
        translate_to_hydra=translate_to_hydra,
    )


# Selecting several environments or benchmarks composes their configs, so these accumulate. A model type
# names the one policy model a run serves, so it does not.
BENCHMARK = _asset_selector("benchmark", repeatable=True)
ENVIRONMENT = _asset_selector("environment", repeatable=True)
RESOURCES_SERVER_CONFIG = _asset_selector("resources-server", repeatable=True)
MODEL_TYPE = _asset_selector("model-type")

# Override for verifier-side agent/model compatibility guards. Offered wherever runtime configs compose.
ALLOW_UNSUPPORTED_PAIRING = _bool_flag(
    "allow-unsupported-pairing",
    "allow_unsupported_pairing",
    "Run even if the environment's resources server does not declare support for the selected agent or model type.",
)

AGENT_TYPE = Flag(
    register=lambda p: p.add_argument(
        "--agent-type",
        metavar="NAME",
        help="Agent (NAME or NAME/FLAVOR) to run the selected environment or benchmark.",
    ),
    translate_to_hydra=lambda args: _translate_agent_type(args),
)


def _translate_agent_type(args: argparse.Namespace) -> list[str]:
    """`--agent-type` picks the harness to compose, which is already fixed once the servers are up."""
    name = getattr(args, "agent_type", None)
    if not name:
        return []
    if getattr(args, "no_serve", False):
        raise ValueError(
            "`--agent-type` chooses which agent runs the task, which is settled once the servers are "
            "running, so it cannot be combined with `--no-serve`. Use `--agent` to name one of them."
        )
    config_path = asset_config_path("agent-type", name)
    # The parser reads the selected config to compose its LangGraph agent (null-bound LangGraph configs also serve
    # independently wired session agents, so only an explicit selection replaces the workload's agent), and to refuse
    # a selection the composed config would not run, such as a session agent the workload's routes never bind.
    return [f"+config_paths=[{config_path}]", f"+_selected_agent_config={_hydra_quote(config_path)}"]


# `--search-dir`: extra component-search roots. `main()` folds these into the `NEMO_GYM_EXTRA_ROOTS` env
# var before dispatch (see there), so a single register-only flag suffices for every command — the roots
# reach discovery, the `--<component> NAME` selectors, deep path resolution, and spawned servers alike.
SEARCH_DIR = Flag(
    register=lambda p: p.add_argument(
        "--search-dir",
        action="append",
        metavar="DIR",
        help="Extra root directory to search for components; repeatable.",
    ),
)


def _merge_config_paths(overrides: list[str]) -> list[str]:
    """Coalesce all `+config_paths=[...]` tokens (from --config and asset selectors) into one (Hydra rejects dupes)."""
    prefix = "+config_paths=["
    paths: list[str] = []
    rest: list[str] = []
    for token in overrides:
        if token.startswith(prefix) and token.endswith("]"):
            paths.extend(p for p in token[len(prefix) : -1].split(",") if p)
        else:
            rest.append(token)
    return ([f"+config_paths=[{','.join(paths)}]"] if paths else []) + rest


# Root-level keys prefixed with `_` are scratch namespaces: not part of SubmitConfig's schema, only
# present so other parts of the config can interpolate into them (e.g. `${_image_tags.vllm}`). They must
# be fully defined in the config file itself — `+`/`++` overrides are rejected here so a typo'd scratch
# field (e.g. `+_image_tags.vllmm=...`) fails loudly instead of silently creating an unused field that
# nothing interpolates against. Overriding an *existing* scratch leaf with a bare `key=value` still works,
# and Hydra itself already rejects bare overrides of nonexistent keys, so typos there are caught for free.
def _reject_scratch_namespace_additions(overrides: list[str]) -> None:
    for token in overrides:
        prefix = "++" if token.startswith("++") else "+" if token.startswith("+") else ""
        if not prefix:
            continue
        key = token[len(prefix) :].split("=", 1)[0]
        root = key.split(".", 1)[0]
        if root.startswith("_"):
            raise ValueError(
                f"Refusing override {token!r}: scratch namespace {root!r} must be fully defined in the "
                "config file. Only pre-existing fields may be overridden — use a bare 'key=value' override "
                "instead of '+'/'++' so a typo is rejected rather than silently adding an unused field."
            )


def _submit_config(config_path: Path, overrides: list[str], select: str | None = None) -> "SubmitConfig":
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    from pydantic import ValidationError

    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.orchestration.api import SubmitConfig

    _reject_scratch_namespace_additions(overrides)
    config_path = config_path.resolve()
    # Hydra composes by stem, so a missing path would surface from `compose` as a `MissingConfigException`
    # traceback whose search-path dump never names the offending path. Check up front instead.
    if not config_path.is_file():
        what = "is a directory, not a file" if config_path.is_dir() else "was not found"
        raise ConfigError(
            f"Submit config '{config_path}' {what}. "
            "Check the path is spelled correctly and is relative to your working directory."
        )
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        composed = compose(config_name=config_path.stem, overrides=overrides)
    # Resolve interpolations (e.g. `${_scratch.value}`) before dropping scratch namespaces (root keys
    # prefixed with `_`) — any other unrecognized root key is a real typo and must reach SubmitConfig's
    # strict validation so it fails loudly instead of being silently dropped.
    resolved = OmegaConf.to_container(composed, resolve=True)
    scratch_keys = {key for key in resolved if key.startswith("_")}
    # Malformed driver/benchmarks shapes are left for SubmitConfig validation to report.
    driver = resolved.get("driver")
    available = driver.get("benchmarks") if isinstance(driver, dict) else None
    if (
        select is not None
        and isinstance(available, dict)
        and available
        and all(isinstance(name, str) for name in available)
    ):
        selected = [name.strip() for name in select.split(",") if name.strip()]
        if not selected:
            raise ConfigError(
                f"--select was given no benchmark names. Available: {', '.join(available)}. "
                "Omit --select to submit all of them."
            )
        unknown = [name for name in selected if name not in available]
        if unknown:
            raise ConfigError(
                f"--select named {', '.join(unknown)}, which {'is' if len(unknown) == 1 else 'are'} not under "
                f"driver.benchmarks in '{config_path}'. Available: {', '.join(available)}."
            )
        resolved["driver"]["benchmarks"] = {name: available[name] for name in selected}
    # SubmitConfig is an orchestration model: report schema errors against its YAML file
    # rather than using the generic CLI handler's +key=<value> hint.
    try:
        config = SubmitConfig.model_validate(
            {key: value for key, value in resolved.items() if key not in scratch_keys}
        )
    except ValidationError as e:
        missing, invalid = _describe_validation_errors(e)
        parts: list[str] = []
        if missing:
            parts.append(f"missing required configuration: {', '.join(missing)}")
        if invalid:
            parts.append(f"invalid configuration: {'; '.join(invalid)}")
        raise ConfigError(f"Submit config '{config_path}' is invalid: {'. '.join(parts)}.") from e

    return config


@exit_cleanly_on_config_error
def _eval_sweep(args: argparse.Namespace, overrides: list[str]) -> None:
    """Validate every cell before dispatch and journal each independent submission."""
    from uuid import uuid4

    import yaml
    from pydantic import BaseModel, ConfigDict, Field

    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.orchestration.executors.base import SubmissionReplyLostError
    from nemo_gym.orchestration.executors.slurm.scheduler import is_sbatch_unanswered
    from nemo_gym.orchestration.submit import submit, validate_submission

    class Cell(BaseModel):
        model_config = ConfigDict(extra="forbid")
        config: Path
        overrides: list[str] = []
        select: str | None = None

    class Sweep(BaseModel):
        model_config = ConfigDict(extra="forbid")
        cells: dict[str, Cell] = Field(min_length=1)

    path = Path(args.config).resolve()
    try:
        sweep = Sweep.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValueError) as exc:
        raise ConfigError(
            f"Invalid sweep manifest {path}. Expected named cells with config, overrides and select."
        ) from exc
    configs = {
        name: _submit_config(path.parent / cell.config, [*cell.overrides, *overrides], cell.select)
        for name, cell in sweep.cells.items()
    }
    if args.resolve_only:
        print(json.dumps({"cells": {name: list(config.driver.benchmarks) for name, config in configs.items()}}))
        return
    for name, config in configs.items():
        try:
            if args.dry_run:
                submit(config, dry_run=True)
            else:
                validate_submission(config)
        except (ValueError, RuntimeError, OSError) as error:
            raise ConfigError(f"Cannot submit sweep cell {name!r}: {error}") from error
    if args.dry_run:
        return
    sweep_id = f"sweep-{uuid4().hex}"
    journal = path.with_name(f"{sweep_id}.jsonl")
    failed = False
    with journal.open("x", encoding="utf-8") as stream:
        print(json.dumps({"sweep_id": sweep_id, "journal": str(journal)}), flush=True)
        for name, config in configs.items():
            entry = {"sweep_id": sweep_id, "cell": name}
            print(json.dumps({**entry, "status": "submitting"}), file=stream, flush=True)
            try:
                record = submit(config)
                if record is None:
                    raise RuntimeError("No submission receipt")
                status = "failed" if record.failed else "submitted"
                if any(job.submission_unconfirmed or is_sbatch_unanswered(job.error or "") for job in record.failed):
                    status = "unknown"
                receipt = {**entry, "gym_job_id": record.gym_job_id, "status": status}
            except SubmissionReplyLostError as exc:
                receipt = {**entry, "gym_job_id": exc.gym_job_id, "status": "unknown"}
            except Exception as exc:
                # A submission error alone cannot prove the scheduler rejected the job.
                receipt = {**entry, "status": "unknown", "error_type": type(exc).__name__}
            print(json.dumps(receipt), file=stream, flush=True)
            print(json.dumps(receipt), flush=True)
            failed |= receipt["status"] != "submitted"
    if failed:
        raise ConfigError(f"Some sweep cells have failed or uncertain submissions. Check {journal} before retrying.")


@exit_cleanly_on_config_error
def _eval_submit(args: argparse.Namespace, overrides: list[str]) -> None:
    import rich
    import yaml
    from rich.markup import escape

    from nemo_gym.orchestration.api import HOST_ENV_REFS
    from nemo_gym.orchestration.executors.slurm.scheduler import is_sbatch_unanswered
    from nemo_gym.orchestration.submit import is_inspectable, submit

    config = _submit_config(Path(args.config), overrides, args.select)
    if args.resolve_only:
        # Same form persist() writes as the run's record, so the two diff and hash alike.
        if args.json:
            print(config.model_dump_json(indent=2, context={HOST_ENV_REFS: True}))
        else:
            print(yaml.safe_dump(config.model_dump(mode="json", context={HOST_ENV_REFS: True}), sort_keys=False))
        return

    record = submit(config, dry_run=args.dry_run)
    if record is None:
        return

    # Slurm can queue a job and still time out answering, so "failed" would invite a second one.
    unanswered = [b.benchmark for b in record.failed if is_sbatch_unanswered(b.error or "")]
    if args.json:
        # The record alone, so the output parses.
        print(record.model_dump_json(indent=2))
    else:
        rich.print(f"Run directory: [bold]{record.run_dir}[/bold]")
        for benchmark in record.benchmarks:
            if benchmark.job_id is None:
                # sbatch's message is not ours to format: `escape` disables markup
                # for it, so an error carrying square brackets is printed as
                # written instead of being swallowed or raising MarkupError.
                outcome = "[yellow]unknown[/yellow]" if benchmark.benchmark in unanswered else "[red]failed[/red]"
                rich.print(f"{outcome} {benchmark.benchmark}: {escape(benchmark.error or '')}")
            else:
                executor_label = {"slurm": "Slurm job", "kubernetes": "Kubernetes Job"}.get(
                    record.executor, f"{record.executor} job"
                )
                rich.print(
                    f"[green]submitted[/green] {benchmark.benchmark} → {executor_label} "
                    f"[bold]{benchmark.job_id}[/bold]"
                )
        if any(benchmark.job_id for benchmark in record.benchmarks) and is_inspectable(record):
            # Plain print: rich would wrap a long id at 80 columns when stdout is not a terminal.
            print("\n".join(_next_steps(record.gym_job_id)))

    if record.failed:
        failed = [b.benchmark for b in record.failed if b.benchmark not in unanswered]
        if failed:
            print(f"Error: {len(failed)} benchmark(s) failed to submit: {', '.join(failed)}", file=sys.stderr)
        if unanswered:
            print(
                f"Error: Slurm did not say whether it queued {', '.join(unanswered)}. Before submitting again, check "
                f"`gym job status {record.gym_job_id}`.",
                file=sys.stderr,
            )
        sys.exit(1)


def _raise_keyboard_interrupt_on_sigterm() -> None:
    """Make SIGTERM unwind like Ctrl-C, so a stopped recovery stops its login-host reader and closes its connection."""

    def _on_sigterm(signum: int, frame: FrameType | None) -> None:
        raise KeyboardInterrupt("SIGTERM")

    signal.signal(signal.SIGTERM, _on_sigterm)


def _next_steps(gym_job_id: str) -> list[str]:
    """What to type after a submit: the id the other `gym job` commands take, and where to find them."""
    return [
        f"Submission: {gym_job_id}",
        f"Check on it: gym job status {gym_job_id}",
        "All job commands: gym job --help",
    ]


def _queue_again(args: argparse.Namespace) -> None:
    """Queue one benchmark of a submitted run again and print the new job id: the plain resubmit that
    `gym job resubmit` and `gym eval resubmit` share."""
    from nemo_gym.orchestration.submit import resubmit

    print(resubmit(args.gym_job_id, args.benchmark).job_id)


def _eval_resubmit(args: argparse.Namespace, overrides: list[str]) -> None:
    if overrides:
        args._parser.error("resubmit does not accept Hydra overrides")
    from nemo_gym.eval.recovery.gate import operator_verdict_line
    from nemo_gym.orchestration.executors.slurm.reader import RemoteReaderInterrupted
    from nemo_gym.orchestration.submit import inspect_recovery, load_original_submission_record, recover

    _raise_keyboard_interrupt_on_sigterm()

    inspect_only = getattr(args, "inspect", False)
    record_path = getattr(args, "record", None)
    if inspect_only and not getattr(args, "recover", False):
        args._parser.error("--inspect requires --recover")
    if record_path is not None and not inspect_only:
        args._parser.error("--record requires --inspect")
    run_dir = getattr(args, "run_dir", None)
    if run_dir is not None and record_path is not None:
        args._parser.error("--run-dir restores the local index; --record reads a record without it. Pass one.")
    repin, repin_reason = getattr(args, "repin", None), getattr(args, "repin_reason", None)
    if (repin is not None or repin_reason is not None) and not getattr(args, "recover", False):
        args._parser.error("--repin and --repin-reason need --recover")
    if (repin is None) != (repin_reason is None):
        args._parser.error("--repin and --repin-reason go together")
    no_auto_repin = getattr(args, "no_auto_repin", False)
    if no_auto_repin and (not getattr(args, "recover", False) or repin is not None):
        args._parser.error("--no-auto-repin needs --recover and cannot be used with --repin")
    if getattr(args, "extend_retries", None) is not None and not getattr(args, "recover", False):
        args._parser.error("--extend-retries needs --recover")
    extend_attempts = getattr(args, "extend_attempts", None)
    if extend_attempts is not None and not getattr(args, "recover", False):
        args._parser.error("--extend-attempts needs --recover")
    if extend_attempts is not None and not 0 < extend_attempts <= 100:
        args._parser.error("--extend-attempts needs a whole number from 1 to 100")
    max_walltime, walltime_reason = getattr(args, "max_walltime", None), getattr(args, "walltime_reason", None)
    if (max_walltime is not None or walltime_reason is not None) and (
        not getattr(args, "recover", False) or inspect_only
    ):
        args._parser.error("--max-walltime and --walltime-reason need --recover and cannot be used with --inspect")
    if (max_walltime is None) != (walltime_reason is None):
        args._parser.error("--max-walltime and --walltime-reason go together")
    allow_unsafe, unsafe_reason = (
        getattr(args, "allow_unsafe_resume", False),
        getattr(args, "unsafe_resume_reason", None),
    )
    if (allow_unsafe or unsafe_reason is not None) and (not getattr(args, "recover", False) or inspect_only):
        args._parser.error("--allow-unsafe-resume needs --recover and cannot be used with --inspect")
    if allow_unsafe and not (unsafe_reason or "").strip():
        args._parser.error("--allow-unsafe-resume needs a nonempty --unsafe-resume-reason")
    if unsafe_reason is not None and not allow_unsafe:
        args._parser.error("--unsafe-resume-reason goes with --allow-unsafe-resume")
    spinup_timeout, spinup_reason = (
        getattr(args, "server_spinup_timeout_seconds", None),
        getattr(args, "spinup_timeout_reason", None),
    )
    if (spinup_timeout is not None or spinup_reason is not None) and (
        not getattr(args, "recover", False) or inspect_only
    ):
        args._parser.error("--server-spinup-timeout-seconds needs --recover and cannot be used with --inspect")
    if spinup_timeout is not None and not (spinup_reason or "").strip():
        args._parser.error("--server-spinup-timeout-seconds needs a nonempty --spinup-timeout-reason")
    if spinup_reason is not None and spinup_timeout is None:
        args._parser.error("--spinup-timeout-reason goes with --server-spinup-timeout-seconds")
    if spinup_timeout is not None and spinup_timeout < 0:
        args._parser.error("--server-spinup-timeout-seconds is a number of seconds, 0 for no limit")
    judge_partition = getattr(args, "judge_partition", None)
    if judge_partition is not None and (not getattr(args, "recover", False) or inspect_only):
        args._parser.error("--judge-partition needs --recover and cannot be used with --inspect")
    judge_qos = getattr(args, "judge_qos", None)
    if judge_qos is not None and (not getattr(args, "recover", False) or inspect_only):
        args._parser.error("--judge-qos needs --recover and cannot be used with --inspect")
    rerun_masked = getattr(args, "rerun_masked_without_artifact", False)
    rerun_reason = getattr(args, "rerun_reason", None)
    if (rerun_masked or rerun_reason is not None) and not getattr(args, "recover", False):
        args._parser.error("--rerun-masked-without-artifact and --rerun-reason need --recover")
    if rerun_masked and not (rerun_reason or "").strip():
        args._parser.error("--rerun-masked-without-artifact needs a nonempty --rerun-reason")
    if rerun_reason is not None and not rerun_masked:
        args._parser.error("--rerun-reason goes with --rerun-masked-without-artifact")
    acknowledge_jobs = getattr(args, "acknowledge_failed_judge_jobs", False)
    acknowledge_reason = getattr(args, "acknowledge_reason", None)
    if (acknowledge_jobs or acknowledge_reason is not None) and not getattr(args, "recover", False):
        args._parser.error("--acknowledge-failed-judge-jobs and --acknowledge-reason need --recover")
    if acknowledge_jobs and not (acknowledge_reason or "").strip():
        args._parser.error("--acknowledge-failed-judge-jobs needs a nonempty --acknowledge-reason")
    if acknowledge_reason is not None and not acknowledge_jobs:
        args._parser.error("--acknowledge-reason goes with --acknowledge-failed-judge-jobs")

    try:
        if run_dir is not None:
            from nemo_gym.orchestration.jobs import restore_index_entry

            restore_index_entry(args.gym_job_id, run_dir)
        score_key = getattr(args, "score_key", None)
        if score_key is not None:
            score_key = json.loads(score_key)
            if (
                not isinstance(score_key, list)
                or not score_key
                or not all(isinstance(k, str) or (type(k) is int and k >= 0) for k in score_key)
            ):
                args._parser.error(
                    "--score-key must be a JSON list of object keys and non-negative array indices, "
                    'e.g. \'["agent_metrics", "mean/reward"]\''
                )
        if (
            score_key is not None
            or getattr(args, "score_agent", None) is not None
            or getattr(args, "score_environment", None) is not None
            or getattr(args, "max_unhealthy_fraction", None) is not None
            or getattr(args, "max_response_failure_fraction", None) is not None
            or getattr(args, "max_trial_failure_fraction", None) is not None
            or getattr(args, "policy_timeout_counts_as_model", None) is not None
            or getattr(args, "mlflow_status", None) is not None
            or getattr(args, "mlflow_run_id", None) is not None
        ) and not getattr(args, "recover", False):
            args._parser.error("--score-key and --max-unhealthy-fraction need --recover")
        if getattr(args, "recover", False):
            operation = inspect_recovery if inspect_only else recover
            extra = {} if repin is None else {"repin": repin, "repin_reason": repin_reason}
            if no_auto_repin:
                extra["auto_repin"] = False
            if getattr(args, "extend_retries", None) is not None:
                extra["extend_retries"] = args.extend_retries
            if getattr(args, "extend_attempts", None) is not None:
                extra["extend_attempts"] = args.extend_attempts
            if max_walltime is not None:
                extra |= {"max_walltime": max_walltime, "walltime_reason": walltime_reason}
            if allow_unsafe:
                extra["unsafe_resume_reason"] = unsafe_reason
            if spinup_timeout is not None:
                extra |= {"server_spinup_timeout_seconds": spinup_timeout, "spinup_timeout_reason": spinup_reason}
            if judge_partition is not None:
                extra["judge_partition"] = judge_partition
            if judge_qos is not None:
                extra["judge_qos"] = judge_qos
            if rerun_masked:
                extra |= {"rerun_masked_without_artifact": True, "rerun_reason": rerun_reason.strip()}
            if acknowledge_jobs:
                extra |= {"acknowledge_failed_judge_jobs": True, "acknowledge_reason": acknowledge_reason.strip()}
            record_digest = None
            if record_path is not None:
                original_record, record_digest = load_original_submission_record(record_path)
                extra["original_record"] = original_record
            outcome = operation(
                args.gym_job_id,
                args.benchmark,
                **extra,
                score_key=score_key,
                score_agent=getattr(args, "score_agent", None),
                score_environment=getattr(args, "score_environment", None),
                max_unhealthy_fraction=getattr(args, "max_unhealthy_fraction", None),
                max_response_failure_fraction=getattr(args, "max_response_failure_fraction", None),
                max_trial_failure_fraction=getattr(args, "max_trial_failure_fraction", None),
                policy_timeout_counts_as_model=(
                    None
                    if getattr(args, "policy_timeout_counts_as_model", None) is None
                    else args.policy_timeout_counts_as_model == "true"
                ),
                mlflow_status=getattr(args, "mlflow_status", None),
                mlflow_run_id=getattr(args, "mlflow_run_id", None),
            )
            if record_digest is not None:
                payload = outcome.model_dump(mode="json", exclude={"decision": {"evidence"}})
                payload["original_record_sha256"] = record_digest
                print(json.dumps(payload))
            else:
                print(outcome.model_dump_json(exclude={"decision": {"evidence"}}))
            if outcome.operator_verdict is not None:
                print(operator_verdict_line(outcome.operator_verdict), file=sys.stderr)
            requested_gate = inspect_only or any(
                getattr(args, name, None) is not None
                for name in (
                    "score_key",
                    "score_agent",
                    "score_environment",
                    "max_unhealthy_fraction",
                    "max_response_failure_fraction",
                    "max_trial_failure_fraction",
                    "policy_timeout_counts_as_model",
                    "mlflow_status",
                    "mlflow_run_id",
                )
            )
            # Only SUCCESS is accepted: UNVERIFIED, like FAILED, PLANNED or RUNNING, exits non-zero.
            gate_not_accepted = requested_gate and (outcome.gate_task or {}).get("status") != "SUCCESS"
            if not outcome.ok or gate_not_accepted:
                sys.exit(1)
            return
        _queue_again(args)
    except RemoteReaderInterrupted as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(128 + (signal.SIGTERM if "SIGTERM" in str(error) else signal.SIGINT))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


def _harbor_benchmark(args: argparse.Namespace):
    """The Harbor-backed benchmark `--benchmark` selects, if any (refused with a usage error when it cannot run)."""
    if not getattr(args, "benchmark", None):
        return None
    from yaml import YAMLError

    from nemo_gym.cli.eval import harbor_benchmark_from_args
    from nemo_gym.config.config_types import ConfigError

    try:
        return harbor_benchmark_from_args(args)
    except (ValueError, OSError, YAMLError, ConfigError) as exc:
        args._parser.error(str(exc))


def _eval_prepare(args: argparse.Namespace, overrides: list[str]) -> None:
    benchmark = _harbor_benchmark(args)
    if benchmark is not None:
        # The benchmark's config names a Harbor target: prepare its tasks as `gym eval run` would.
        from nemo_gym.cli.eval import prepare_harbor_benchmark

        prepare_harbor_benchmark(args, overrides, benchmark)
        return
    dispatch("nemo_gym.cli.eval:prepare_benchmark", overrides)


# `gym job` commands print JSON themselves, so they do not take the shared flag that also translates to a
# Hydra override.
JOB_JSON = Flag(
    register=lambda p: p.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="Output as machine-readable JSON."
    ),
)


def _reject_overrides(args: argparse.Namespace, overrides: list[str], command: str) -> None:
    # `-v` reaches every command as a `+verbose=true` override; anything else is a stray Hydra override.
    if [override for override in overrides if override != "+verbose=true"]:
        args._parser.error(f"{command} does not accept Hydra overrides")


def _split_names(value: str | None) -> list[str] | None:
    names = [name.strip() for name in value.split(",") if name.strip()] if value else []
    return names or None


def _add_limit_or_all(parser: argparse.ArgumentParser) -> None:
    how_many = parser.add_mutually_exclusive_group()
    how_many.add_argument(
        "--limit", type=int, default=10, metavar="N", help="With no ids, show the newest N submissions (default 10)."
    )
    how_many.add_argument("--all", action="store_true", help="With no ids, show every submission.")


def _job_list(args: argparse.Namespace, overrides: list[str]) -> None:
    _reject_overrides(args, overrides, "job list")
    from nemo_gym.orchestration import job_commands

    job_commands.list_command(limit=args.limit, as_json=getattr(args, "json", False))


@exit_cleanly_on_job_error
def _job_status(args: argparse.Namespace, overrides: list[str]) -> None:
    _reject_overrides(args, overrides, "job status")
    from nemo_gym.orchestration import job_commands

    job_commands.status_command(
        args.gym_job_ids,
        benchmarks=_split_names(args.benchmark),
        limit=None if args.all else args.limit,
        as_json=getattr(args, "json", False),
    )


@exit_cleanly_on_job_error
def _job_cancel(args: argparse.Namespace, overrides: list[str]) -> None:
    _reject_overrides(args, overrides, "job cancel")
    if args.all and args.benchmark:
        args._parser.error("give a benchmark or --all, not both")
    if not args.all and not args.benchmark:
        args._parser.error("give a benchmark, or --all to cancel every benchmark of the submission")
    if args.confirm is not None and not args.all:
        args._parser.error("--confirm only applies to --all")
    from nemo_gym.orchestration import job_commands

    code = job_commands.cancel_command(
        args.gym_job_id,
        args.benchmark,
        everything=args.all,
        confirm=args.confirm,
        as_json=getattr(args, "json", False),
    )
    if code:
        sys.exit(code)


@exit_cleanly_on_job_error
def _job_logs(args: argparse.Namespace, overrides: list[str]) -> None:
    _reject_overrides(args, overrides, "job logs")
    from nemo_gym.orchestration import job_commands

    job_commands.logs_command(
        args.gym_job_id, args.benchmark, source=args.source, instance=args.instance, tail=args.tail
    )


@exit_cleanly_on_job_error
def _job_resubmit(args: argparse.Namespace, overrides: list[str]) -> None:
    _reject_overrides(args, overrides, "job resubmit")
    _queue_again(args)


@exit_cleanly_on_job_error
def _job_info(args: argparse.Namespace, overrides: list[str]) -> None:
    _reject_overrides(args, overrides, "job info")
    from nemo_gym.orchestration import job_commands

    job_commands.info_command(
        args.gym_job_id, benchmark=args.benchmark, show_config=args.config, as_json=getattr(args, "json", False)
    )


def _eval_run(args: argparse.Namespace, overrides: list[str]) -> None:
    target = getattr(args, "target", None)
    if target:
        # A task folder or `harbor:<dataset>` reference: prepare it, then run end to end.
        from nemo_gym.cli.eval import run_target

        run_target(args, overrides)
        return
    benchmark = _harbor_benchmark(args)
    if benchmark is not None:
        # The benchmark's config names a Harbor target: run it like `gym eval run <target>` with its harness.
        from nemo_gym.cli.eval import run_target

        run_target(args, overrides, benchmark=benchmark)
        return
    if getattr(args, "only_tasks", None) or getattr(args, "exclude_tasks", None):
        # Register-only flags: without a TARGET nothing consumes them, and a silently ignored selection
        # would run every task.
        args._parser.error(
            "--only-tasks and --exclude-tasks apply to a task TARGET; pass a Harbor task folder or harbor: reference, "
            "or a --benchmark whose config names one"
        )
    from nemo_gym.cli.eval import harbor_config_from_overrides

    if (harbor := harbor_config_from_overrides(overrides)) is not None:
        # Collection would start the config's bare agent with no Harbor environment server or rows.
        path, harbor_target = harbor
        args._parser.error(
            f"{path} sets `harbor_target` ({harbor_target!r}); run it with `--benchmark <name>`, which composes its "
            f"Harbor environment server, or as `gym eval run {harbor_target} --agent <harness>`"
        )
    target = "nemo_gym.cli.eval:collect_rollouts" if args.no_serve else "nemo_gym.cli.eval:e2e_rollout_collection"
    dispatch(target, overrides)


# `gym eval export <exporter>`: which exporter handles the run. Register-only: `_eval_export` consumes it.
EXPORTER = Flag(
    register=lambda p: p.add_argument(
        "exporter",
        nargs="?",
        metavar="EXPORTER",
        help=f"Exporter to run: {', '.join(RUN_EXPORTERS)} (default: {DEFAULT_RUN_EXPORTER}). "
        "Exporter settings are `+key=value` overrides, e.g. `+rollouts_jsonl_fpath=results/rollouts.jsonl`.",
    ),
)


def _eval_export(args: argparse.Namespace, overrides: list[str]) -> None:
    exporter = args.exporter
    if args.format is not None:
        logger.warning("`--format` is deprecated; pass the exporter name instead: `gym eval export <exporter>`.")
        if exporter and exporter != args.format:
            args._parser.error(f"conflicting exporter: {exporter!r} and --format {args.format!r}")
        exporter = exporter or args.format
    exporter = exporter or DEFAULT_RUN_EXPORTER
    if exporter not in RUN_EXPORTERS:
        args._parser.error(f"unknown exporter {exporter!r}; choose from: {', '.join(RUN_EXPORTERS)}")
    dispatch("nemo_gym.cli.eval:export_run", [f"+exporter={exporter}", *overrides])


# `gym eval run <target>`: a Harbor task folder, a folder of task folders, or `harbor:<dataset>[@<version>]`.
# Register-only: the target is consumed by `_eval_run`, not translated to a Hydra override.
TASK_TARGET = Flag(
    register=lambda p: p.add_argument(
        "target",
        nargs="?",
        metavar="TARGET",
        help=(
            "Harbor task folder, folder of task folders, `harbor:<dataset>[@<version>]` hub reference, or the "
            "name of a committed entry under environments/harbor/ (e.g. terminal_bench_4) after `gym dataset pull`. "
            "Existing folders (including expanded ~user paths) and explicit ./, ../, /, or ~/ paths "
            "take precedence over Hydra overrides. Prefix an ambiguous relative path with ./; "
            "otherwise key=value and ~key are configuration overrides."
        ),
    ),
)

# `--sandbox <provider>`: load the named sandbox provider config (nemo_gym/sandbox/providers/<provider>/configs).
SANDBOX = Flag(
    register=lambda p: p.add_argument(
        "--sandbox",
        metavar="PROVIDER",
        help="Sandbox provider for task containers (e.g. opensandbox, docker). Used with a task TARGET.",
    ),
)

EXCLUDE_TASKS = Flag(
    register=lambda p: p.add_argument(
        "--exclude-tasks",
        metavar="PATTERNS",
        help="Comma-separated task names or globs to leave out of a task TARGET (e.g. `fp8-*,jax-speedrun-gpu`).",
    ),
)

ONLY_TASKS = Flag(
    register=lambda p: p.add_argument(
        "--only-tasks",
        metavar="PATTERNS",
        help="Comma-separated task names or globs; only matching tasks of a task TARGET run.",
    ),
)


def _eval_status(args: argparse.Namespace, overrides: list[str]) -> None:
    expected_overrides = ["+verbose=true"] if args.verbose else []
    if args.json:
        expected_overrides.append("+json=true")
    if overrides != expected_overrides:
        args._parser.error("status does not accept Hydra overrides")
    from nemo_gym.cli.eval import eval_status
    from nemo_gym.orchestration.jobs import benchmark_artifact_dirs

    try:
        eval_status(args.run, json_output=args.json, job_artifact_dirs=benchmark_artifact_dirs)
    except (OSError, ValueError) as exc:
        args._parser.error(str(exc))


def _eval_lustre_stats(args: argparse.Namespace, overrides: list[str]) -> None:
    expected_overrides = ["+verbose=true"] if args.verbose else []
    if args.json:
        expected_overrides.append("+json=true")
    if overrides != expected_overrides:
        args._parser.error("lustre-stats does not accept Hydra overrides")
    from nemo_gym.orchestration.executors.slurm.lustre_md_stats import print_lustre_md_stats

    try:
        print_lustre_md_stats(Path(args.target), json_output=args.json)
    except OSError as exc:
        args._parser.error(str(exc))


def _eval_health_check(args: argparse.Namespace, overrides: list[str]) -> None:
    expected_overrides = ["+verbose=true"] if args.verbose else []
    if args.json:
        expected_overrides.append("+json=true")
    if overrides != expected_overrides:
        args._parser.error("health-check does not accept Hydra overrides")
    from nemo_gym.cli.eval import health_check_rollouts
    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.rollouts.health.types import RunHealthLimits

    # A limit flag that is not given is absent from args, so the limit stays unset and keeps the run's persisted
    # value; `none` sets it to None, which removes it.
    given_limits = {
        field: getattr(args, flag)
        for field, flag in (
            ("max_not_final_failure_fraction", "health_max_not_final_failure_fraction"),
            ("max_final_failure_fraction", "health_max_final_failure_fraction"),
        )
        if hasattr(args, flag)
    }
    try:
        health_check_rollouts(
            args.run_dir,
            rollout_file=args.rollout_file,
            workers=args.workers,
            ignored_checks=args.ignore_checks or (),
            limits=RunHealthLimits(**given_limits),
            json_output=args.json,
            model_call_capture_dir=args.model_call_capture_dir,
        )
    except (FileNotFoundError, ValueError, ConfigError) as exc:
        args._parser.error(str(exc))


def _has_override(overrides: list[str], key: str) -> bool:
    return any(override.lstrip("+").split("=", 1)[0] == key for override in overrides)


def _env_init(args: argparse.Namespace, overrides: list[str]) -> None:
    scaffold_selected = bool(
        args.scaffold_environment or args.scaffold_benchmark or _has_override(overrides, "scaffold_kind")
    )
    legacy_selected = _has_override(overrides, "entrypoint")
    scaffold_options = any(
        _has_override(overrides, key) for key in ("profile", "reuse_verifier", "reward_range", "higher_is_better")
    )
    if scaffold_selected and legacy_selected:
        args._parser.error("select a resources server or a manifest-backed workload, not both")
    if scaffold_options and not scaffold_selected:
        args._parser.error("--profile, --reuse-verifier, and reward options require --environment or --benchmark")
    print(
        "`gym env init` is deprecated for new datasets: use `gym dataset init <name>` for a Harbor-shaped dataset. "
        "It remains for custom resources servers until tasksets can ship their own tools; it will then be removed.",
        file=sys.stderr,
    )
    target = "nemo_gym.cli.env:init_environment" if scaffold_selected else "nemo_gym.cli.env:init_resources_server"
    dispatch(target, overrides)


def _env_test(args: argparse.Namespace, overrides: list[str]) -> None:
    manifest_selected = bool(_parsed_onboarding_name(args) or _has_override(overrides, "onboarding_name"))
    legacy_selected = _has_override(overrides, "entrypoint")
    manifest_options = any(_has_override(overrides, key) for key in ("catalog_kind", "update_expected", "json"))
    if manifest_selected and legacy_selected:
        args._parser.error("select a workload name or --resources-server, not both")
    if args.all and (manifest_selected or legacy_selected):
        args._parser.error("--all tests every resources server, so it cannot be combined with a named target")
    if manifest_options and not manifest_selected:
        args._parser.error("--kind, --update-expected, and --json require a workload name")
    if manifest_selected:
        dispatch("nemo_gym.cli.env:test_environment_manifest", overrides)
        return

    # Run a single server's tests if +entrypoint was passed. No need to check for
    # --resources-server because it is translated to +entrypoint in the flag definition.
    if _has_override(overrides, "entrypoint"):
        dispatch("nemo_gym.cli.env:test", overrides)
        return

    if not args.all:
        args._parser.error(
            "requires a target: a workload name, --resources-server NAME, or --all to test every resources server."
        )
    dispatch("nemo_gym.cli.env:test_all", overrides)


def _dataset_upload(args: argparse.Namespace, overrides: list[str]) -> None:
    targets = {
        "hf": "nemo_gym.cli.dataset:upload_jsonl_dataset_to_hf_cli",
        "gitlab": "nemo_gym.cli.dataset:upload_jsonl_dataset_cli",
    }
    dispatch(targets[args.storage], overrides)


def _dataset_download(args: argparse.Namespace, overrides: list[str]) -> None:
    targets = {
        "hf": "nemo_gym.cli.dataset:download_jsonl_dataset_from_hf_cli",
        "gitlab": "nemo_gym.cli.dataset:download_jsonl_dataset_cli",
    }
    dispatch(targets[args.storage], overrides)


def _dataset_init(args: argparse.Namespace, overrides: list[str]) -> None:
    from nemo_gym.data.tasks.harbor.scaffold import init_dataset

    try:
        folder = init_dataset(Path(args.root), args.name, image=args.image, parameterized=args.parameterized)
    except (FileExistsError, ValueError) as exc:
        args._parser.error(str(exc))
    print(f"Wrote {folder}")
    # Copy-paste commands: a root with a space in it was accepted above, so the path is shell-quoted here.
    quoted = shlex.quote(str(folder))
    print(f"Next: gym dataset validate {quoted}  # the reference solution must score 1")
    print(f"      gym eval run {quoted} --agent <harness> --model-type openai_model --model <model> --model-url <url>")


def _dataset_validate(args: argparse.Namespace, overrides: list[str]) -> None:
    from nemo_gym.cli.eval import validate_target

    validate_target(args, overrides)


def _dataset_pull(args: argparse.Namespace, overrides: list[str]) -> None:
    """`gym dataset pull TARGET`: fetch a Harbor dataset into environments/harbor/ without preparing or running it."""
    from nemo_gym.data.tasks.harbor.prepare import pull_target

    pull_target(args, overrides)


def _dataset_publish(args: argparse.Namespace, overrides: list[str]) -> None:
    """`gym dataset publish --harbor TARGET --output DIR`: plain Harbor task folders, checked by Harbor's own loader."""
    from nemo_gym.data.tasks.harbor.errors import HarborTaskError
    from nemo_gym.data.tasks.harbor.publish import publish_harbor

    if not args.harbor:
        args._parser.error("`gym dataset publish` writes Harbor task folders: pass --harbor")
    try:
        report = publish_harbor(Path(args.target), Path(args.output))
    except (HarborTaskError, OSError) as exc:
        args._parser.error(str(exc))
    print(report.text())
    if not report.ok:
        sys.exit(1)


def _dev_compare(args: argparse.Namespace, overrides: list[str]) -> None:
    """`gym dev compare OLD NEW`: the paths and quoted options reach the command verbatim (as `gym eval run` passes
    its TARGET) rather than through Hydra's override grammar, which mangles non-ASCII and backslashes. The root
    `gym --json` toggle switches stdout to the JSON summary; `--json PATH` after the subcommand writes it to a file."""
    from nemo_gym.cli.dev import dev_compare

    # The remaining tokens (e.g. `+tail=3`, `+verbose=true`) are Hydra overrides, handed over as dispatch() does.
    sys.argv = [sys.argv[0], *overrides]
    dev_compare(
        json_stdout=getattr(args, "json", False),
        old_rollouts=args.old_rollouts,
        new_rollouts=args.new_rollouts,
        key=args.key,
        logs_root=args.logs_root,
        json_output=args.json_output,
    )


# One-line help for each command group, shown in `gym --help`.
GROUPS = {
    "list": "List available components (benchmarks, environments, agents, models, resources-servers).",
    "dataset": "Manage datasets.",
    "env": "Develop and run environments.",
    "eval": "Run evaluations.",
    "job": "Look at, stop and read the logs of the runs `gym eval submit` queued.",
    "dev": "Contributor helpers.",
}


# NOTE: none of the flags are argparse-required (every value can also be supplied as a Hydra `+key=value` override).
COMMANDS = {
    "list benchmarks": Command(
        target=_list_benchmarks,
        summary="List or inspect available benchmarks.",
        flags=(NAME, JSON, SEARCH_DIR),
    ),
    "list environments": Command(
        target="nemo_gym.cli.env:list_environments",
        summary="List or inspect the environment and benchmark catalog.",
        flags=(
            NAME,
            _value_flag("domain", "domain", "Filter by domain."),
            CATALOG_KIND,
            _value_flag("modality", "modality", "Filter by modality.", quote=True),
            _value_flag("licensing", "licensing", "Filter by licensing.", quote=True),
            _value_flag(
                "status",
                "status",
                "Filter by manifest status.",
                choices=("experimental", "no-manifest"),
            ),
            _value_flag("lifecycle", "lifecycle", "Filter by lifecycle.", choices=("active", "deprecated")),
            JSON,
            SEARCH_DIR,
        ),
    ),
    "list agents": Command(
        target="nemo_gym.cli.agents:list_agents",
        summary="List or inspect available agent harnesses.",
        flags=(NAME, JSON, SEARCH_DIR),
    ),
    "list models": Command(
        target="nemo_gym.cli.models:list_models",
        summary="List or inspect available model servers.",
        flags=(NAME, JSON, SEARCH_DIR),
    ),
    "list resources-servers": Command(
        target="nemo_gym.cli.resources_servers:list_resources_servers",
        summary="List or inspect available resources servers.",
        flags=(NAME, JSON, SEARCH_DIR),
    ),
    "search": Command(
        target=_search,
        summary="Search a component type (default environments) by name; like `list` filtered to a query.",
        flags=(SEARCH_TERMS, JSON, SEARCH_DIR),
    ),
    "dataset upload": Command(
        target=_dataset_upload,
        summary="Upload a prepared dataset to HF (default) or GitLab.",
        flags=(
            STORAGE,
            _value_flag("input", "input_jsonl_fpath", "Local JSONL file to upload.", aliases=("-i",)),
            _value_flag("name", "dataset_name", "Dataset name."),
            # GitLab stores it as `version`, HF as `revision`; emit both and let each backend keep its own.
            Flag(
                register=lambda p: p.add_argument(
                    "--revision", dest="revision", help="Dataset revision (version) to upload."
                ),
                translate_to_hydra=lambda args: (
                    # we set both version and revision because GitLab and HF use different keys
                    # and we extra="ignore" so it's safe to set both
                    [f"+version={args.revision}", f"+revision={args.revision}"] if args.revision is not None else []
                ),
            ),
            _value_flag("split", "split", "Dataset split (HF only)."),
            _bool_flag("create-pr", "create_pr", "Open a pull request instead of committing directly (HF only)."),
        ),
    ),
    "dataset download": Command(
        target=_dataset_download,
        summary="Download a dataset from HF (default) or GitLab.",
        flags=(
            STORAGE,
            _value_flag("repo-id", "repo_id", "HF repo id, e.g. org/dataset (HF only)."),
            _value_flag("name", "dataset_name", "Dataset name (GitLab only)."),
            # NOTE(martas): HF download does not allow to specify revision
            _value_flag("revision", "version", "Dataset version (GitLab only)."),
            _value_flag(
                "artifact", "artifact_fpath", "Remote file to fetch (GitLab: required; HF: optional raw file)."
            ),
            _value_flag("output", "output_fpath", "Local destination file.", aliases=("-o",)),
            _value_flag(
                "output-dir", "output_dirpath", "Local destination directory; needed for all splits (HF only)."
            ),
            _value_flag("split", "split", "Dataset split (HF only)."),
        ),
    ),
    "dataset rm": Command(
        target="nemo_gym.cli.dataset:delete_jsonl_dataset_from_gitlab_cli",
        summary="Delete a dataset from GitLab.",
        flags=(_value_flag("name", "dataset_name", "Name of the dataset to delete."),),
    ),
    "dataset migrate": Command(
        target="nemo_gym.cli.dataset:upload_jsonl_dataset_to_hf_and_delete_gitlab_cli",
        summary="Transfer a dataset from GitLab to HF.",
        flags=(
            _value_flag("input", "input_jsonl_fpath", "Local JSONL file to upload to HF.", aliases=("-i",)),
            _value_flag("name", "dataset_name", "Dataset name."),
            _value_flag("revision", "revision", "Dataset revision (HF)."),
            _value_flag("split", "split", "Dataset split."),
            _bool_flag("create-pr", "create_pr", "Open a pull request instead of committing directly."),
        ),
    ),
    "dataset render": Command(
        target="nemo_gym.cli.dataset:materialize_prompts_cli",
        summary="Generate a dataset preview.",
        flags=(
            _value_flag("input", "input_jsonl_fpath", "Raw input JSONL file.", aliases=("-i",)),
            _value_flag("prompt-config", "prompt_config", "Prompt template YAML to apply."),
            _value_flag("output", "output_jsonl_fpath", "Output JSONL file.", aliases=("-o",)),
            SEARCH_DIR,
        ),
    ),
    "dataset init": Command(
        target=_dataset_init,
        summary="Scaffold a Harbor-shaped dataset: dataset.toml and one task, ready to validate and run.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "name", metavar="NAME", help="Dataset name, `org/name`; a bare name becomes `local/<name>`."
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--root",
                    default=".",
                    metavar="DIR",
                    help="Where to create the folder (default: current directory).",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--image", default="python:3.12-slim", metavar="IMAGE", help="The task's prebuilt image."
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--parameterized",
                    action="store_true",
                    help="Scaffold a template folder (task.toml, instruction.template.md, tasks.jsonl, task_data.py, "
                    "a Python verifier, solution/answer.template.md) that prepare renders into one task per row.",
                )
            ),
        ),
    ),
    "dataset publish": Command(
        target=_dataset_publish,
        summary="Write a Gym-authored dataset as plain Harbor task folders and run Harbor's format check.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "target",
                    metavar="TARGET",
                    help="A dataset folder, a task folder, or a parameterized template folder (tasks.jsonl beside task.toml).",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--harbor",
                    action="store_true",
                    help="Publish in Harbor's task format: rows expanded, Python verifiers wrapped in tests/test.sh, "
                    "answer.md wrapped in solution/solve.sh.",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--output",
                    required=True,
                    metavar="DIR",
                    help="Where to write the task folders (new or empty). Harbor's format check runs over them when "
                    "the `harbor` package is importable.",
                )
            ),
        ),
    ),
    "dataset pull": Command(
        target=_dataset_pull,
        summary="Fetch a Harbor dataset into environments/harbor/ and report its folder, task count and digest.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "target",
                    metavar="TARGET",
                    help="`harbor:<org>/<name>[@<tag> | @sha256:<digest>]` (package store), "
                    "`harbor:<dataset>[@<version>]` (registry), or the name of a committed entry under "
                    "environments/harbor/ whose dataset.toml declares `[gym] source` (e.g. terminal_bench_4). "
                    "A reference an entry declares lands in that entry's folder.",
                )
            ),
        ),
    ),
    "dataset validate": Command(
        target=_dataset_validate,
        summary="Run each Harbor task's reference solution through the verifier and report the rewards.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "target",
                    metavar="TARGET",
                    help="Harbor task folder, folder of task folders, `harbor:<dataset>[@<version>]`, or the name "
                    "of a committed entry under environments/harbor/ (e.g. terminal_bench_4) after `gym dataset pull`.",
                )
            ),
            SANDBOX,
            CONFIG,
            MODEL_TYPE,
            SEARCH_DIR,
            _value_flag("concurrency", "num_samples_in_parallel", "Maximum number of concurrent tasks."),
            _value_flag("limit", "limit", "Maximum number of tasks to validate."),
            EXCLUDE_TASKS,
            ONLY_TASKS,
            # Quoted: a file name with parentheses or commas is not a Hydra expression.
            _value_flag("output", "output_jsonl_fpath", "Output rollouts JSONL file.", aliases=("-o",), quote=True),
        ),
    ),
    "dataset collate": Command(
        target="nemo_gym.cli.dataset:prepare_data",
        summary="Validate and collate the dataset.",
        flags=(
            CONFIG,
            RESOURCES_SERVER_CONFIG,
            MODEL_TYPE,
            SEARCH_DIR,
            _value_flag("mode", "mode", "Data preparation mode.", choices=("train_preparation", "example_validation")),
            _value_flag("output-dir", "output_dirpath", "Output directory for the prepared data."),
            _bool_flag("download", "should_download", "Download source datasets before collating."),
        ),
    ),
    "env init": Command(
        target=_env_init,
        summary="Scaffold a resources server, environment, or benchmark.",
        flags=(
            INIT_TARGET,
            _value_flag(
                "profile",
                "profile",
                "Integration profile for a manifest-backed scaffold.",
                choices=(
                    "custom-gym-verifier",
                    "custom-gym-agent-loop",
                    "external-agent-loop",
                    "external-rollout-driver",
                ),
            ),
            _value_flag("reuse-verifier", "reuse_verifier", "Existing verifier to reuse.", quote=True),
            REWARD_RANGE,
            REWARD_DIRECTION,
        ),
    ),
    "env describe": Command(
        target="nemo_gym.cli.env:describe_config",
        summary="Print active server configuration schemas and defaults as JSON.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "--config-paths",
                    "--config",
                    dest="config",
                    action="append",
                    required=True,
                    help="Comma-separated config paths, repeatable.",
                ),
                translate_to_hydra=lambda args: [f"+config_paths=[{','.join(args.config)}]"],
            ),
            SEARCH_DIR,
            JSON,
        ),
    ),
    "env resolve": Command(
        target="nemo_gym.cli.env:dump_config",
        summary="Resolve the final config from configs, flags, and overrides.",
        flags=(CONFIG, SEARCH_DIR),
    ),
    "env schema": Command(
        target="nemo_gym.cli.env:show_schema",
        summary="Print a resources server's task-data schema as JSON Schema.",
        flags=(RESOURCES_SERVER, SEARCH_DIR),
    ),
    "env validate": Command(
        target="nemo_gym.cli.env:validate",
        summary="Validate a manifest-backed workload or config without starting services.",
        flags=(
            ONBOARDING_NAME,
            CATALOG_KIND,
            _value_flag("manifest", "manifest_path", "Manifest path to validate.", quote=True),
            _bool_flag("sync", "sync", "Synchronize composition mirrors after validation."),
            _bool_flag("strict", "strict", "Fail instead of warning when model values are left undefined."),
            JSON,
            _comma_list_flag(
                "server-types",
                "server_types",
                "Check each block of these server types (resources_servers, responses_api_agents, "
                "responses_api_models, environment_servers) against its server's config class, composing the "
                "config from the run args as `gym eval run` does. Prints one finding per line (JSON with --json): "
                "invalid, unchecked or uncomposed. Exits 0 with no invalid finding, 1 with one, 2 when the config "
                "does not compose.",
                metavar="TYPE[,TYPE...]",
            ),
            _bool_flag(
                "allow-job-time-values",
                "allow_job_time_values",
                "With --server-types: read an unset ${oc.env:X} without a default and an unset ++key=<value> as "
                "a job-time stand-in, and report no error whose input holds one.",
            ),
            IGNORE_INPUT_CONTAINING,
            CONFIG,
            BENCHMARK,
            ENVIRONMENT,
            RESOURCES_SERVER_CONFIG,
            MODEL_TYPE,
            AGENT_TYPE,
            ALLOW_UNSUPPORTED_PAIRING,
            SEARCH_DIR,
            MODEL,
            MODEL_URL,
            MODEL_API_KEY,
        ),
    ),
    "env packages": Command(
        target="nemo_gym.cli.env:pip_list",
        summary="Print pip packages for the selected resources server.",
        flags=(
            RESOURCES_SERVER,
            SEARCH_DIR,
            _bool_flag("outdated", "outdated", "List only outdated packages."),
            Flag(
                register=lambda p: p.add_argument(
                    "--json", action="store_true", default=argparse.SUPPRESS, help="Output the package list as JSON."
                ),
                translate_to_hydra=lambda args: ["+format=json"] if getattr(args, "json", False) else [],
            ),
        ),
    ),
    "env test": Command(
        target=_env_test,
        summary="Test a manifest-backed workload or resources server.",
        flags=(
            ONBOARDING_NAME,
            CATALOG_KIND,
            _bool_flag("update-expected", "update_expected", "Update verifier fixture expectations."),
            JSON,
            RESOURCES_SERVER,
            SEARCH_DIR,
            Flag(
                register=lambda p: p.add_argument(
                    "--all",
                    action="store_true",
                    help="Test every resources server. Slow: builds one venv per server.",
                )
            ),
        ),
    ),
    "env publish": Command(
        target="nemo_gym.cli.env:publish_environment_manifest",
        summary="Run local publication checks and confirm catalog discovery.",
        flags=(ONBOARDING_NAME, CATALOG_KIND, JSON, SEARCH_DIR),
    ),
    "env start": Command(
        target="nemo_gym.cli.env:run",
        summary="Start the servers.",
        flags=(
            CONFIG,
            BENCHMARK,
            ENVIRONMENT,
            RESOURCES_SERVER_CONFIG,
            MODEL_TYPE,
            AGENT_TYPE,
            ALLOW_UNSUPPORTED_PAIRING,
            SEARCH_DIR,
            MODEL,
            MODEL_URL,
            MODEL_API_KEY,
        ),
    ),
    "env prefetch": Command(
        target="nemo_gym.cli.env:prefetch",
        summary="Pre-warm per-server venvs without starting servers.",
        flags=(
            CONFIG,
            BENCHMARK,
            ENVIRONMENT,
            RESOURCES_SERVER_CONFIG,
            MODEL_TYPE,
            AGENT_TYPE,
            ALLOW_UNSUPPORTED_PAIRING,
            SEARCH_DIR,
        ),
    ),
    "env status": Command(target="nemo_gym.cli.env:status", summary="Print the server status.", flags=(JSON,)),
    "eval prepare": Command(
        target=_eval_prepare,
        summary="Prepare benchmark data and dump it to disk.",
        flags=(CONFIG, BENCHMARK, SEARCH_DIR),
    ),
    "eval plan": Command(
        target="nemo_gym.cli.eval:plan_benchmark",
        summary="Prepare one benchmark and write its task list (stable ids, digests) to a plan file.",
        flags=(
            CONFIG,
            BENCHMARK,
            SEARCH_DIR,
            _value_flag("out", "plan_output_fpath", "Plan file to write.", quote=True),
            _comma_list_flag(
                "task-ids", "plan_task_ids", "Only plan these task ids (comma-separated).", metavar="ID[,ID...]"
            ),
            _bool_flag("schema", "print_plan_schema", "Print the plan file's JSON Schema and exit."),
        ),
    ),
    "eval run": Command(
        target=_eval_run,
        summary="Collate data, start servers, and collect rollouts.",
        flags=(
            TASK_TARGET,
            SANDBOX,
            Flag(
                register=lambda p: p.add_argument(
                    "--skip-unloadable",
                    action="store_true",
                    help="Run the loadable subset of a Harbor TARGET; record omitted tasks in skipped.json.",
                )
            ),
            CONFIG,
            BENCHMARK,
            ENVIRONMENT,
            RESOURCES_SERVER_CONFIG,
            MODEL_TYPE,
            SEARCH_DIR,
            Flag(
                register=lambda p: p.add_argument(
                    "--no-serve",
                    action="store_true",
                    help="Collect against already-running servers instead of starting them.",
                )
            ),
            _bool_flag("resume", "resume_from_cache", "Resume from cached rollouts instead of recollecting."),
            AGENT_TYPE,
            ALLOW_UNSUPPORTED_PAIRING,
            _value_flag("agent", "agent_name", "Agent to collect rollouts with.", aliases=("-a",)),
            EXCLUDE_TASKS,
            ONLY_TASKS,
            _value_flag("input", "input_jsonl_fpath", "Input tasks JSONL file.", aliases=("-i",)),
            _value_flag("output", "output_jsonl_fpath", "Output rollouts JSONL file.", aliases=("-o",)),
            _value_flag("limit", "limit", "Maximum number of tasks to run."),
            _comma_list_flag(
                "task-ids", "task_ids", "Only run these task ids (comma-separated): a subset.", metavar="ID[,ID...]"
            ),
            _value_flag(
                "task-ids-file",
                "task_ids_fpath",
                "File of task ids to run, one per line (# comments allowed).",
                quote=True,
            ),
            _value_flag("num-repeats", "num_repeats", "Number of rollouts per task."),
            _bool_flag(
                "interleave-repeats",
                "interleave_repeats",
                "Dispatch repeats round by round rather than each task's back to back.",
            ),
            _value_flag("prompt-config", "prompt_config", "Prompt template YAML to apply."),
            _value_flag("concurrency", "num_samples_in_parallel", "Maximum number of concurrent samples."),
            _value_flag("split", "split", "Dataset split to use (train, validation, or benchmark)."),
            MODEL,
            MODEL_URL,
            MODEL_API_KEY,
            _value_flag("temperature", "responses_create_params.temperature", "Sampling temperature."),
            _value_flag("top-p", "responses_create_params.top_p", "Nucleus sampling top-p."),
            _value_flag("max-output-tokens", "responses_create_params.max_output_tokens", "Maximum output tokens."),
            _bool_flag(
                "disable-aggregation",
                "disable_aggregation",
                "Skip post-run aggregate-metrics computation. Use with gym eval aggregate for sharded jobs.",
            ),
            _bool_flag("no-health-check", "disable_health_check", "Skip post-run rollout health checks."),
            _value_flag("health-check-workers", "health_check_workers", "Number of rollout-health worker processes."),
            _csv_list_flag(
                "health-check-ignore",
                "health_check_ignored_checks",
                "Comma-separated rollout-health check IDs to exclude from verdict derivation.",
            ),
            _value_flag(
                "health-max-not-final-failure-fraction",
                "health_check_max_not_final_failure_fraction",
                "Run health limit for not final (retryable) failures, as a share of expected rollouts (default: no limit).",
            ),
            _value_flag(
                "health-max-final-failure-fraction",
                "health_check_max_final_failure_fraction",
                "Run health limit for final (not retried) failures, as a share of expected rollouts (default: no limit).",
            ),
        ),
    ),
    "eval aggregate": Command(
        target="nemo_gym.cli.eval:aggregate_rollouts",
        summary="Aggregate sharded rollout results.",
        flags=(
            CONFIG,
            _value_flag(
                "input-glob",
                "input_glob",
                "Glob (or comma-separated globs) matching the rollout shards to aggregate.",
                aliases=("-i",),
                quote=True,
            ),
            _value_flag(
                "output",
                "output_jsonl_fpath",
                "Path for the merged rollouts and aggregate-metrics file.",
                aliases=("-o",),
            ),
            _bool_flag("no-health-check", "disable_health_check", "Skip post-aggregation rollout health checks."),
            _value_flag("health-check-workers", "health_check_workers", "Number of rollout-health worker processes."),
            _csv_list_flag(
                "health-check-ignore",
                "health_check_ignored_checks",
                "Comma-separated rollout-health check IDs to exclude from verdict derivation.",
            ),
            _value_flag(
                "health-max-not-final-failure-fraction",
                "health_check_max_not_final_failure_fraction",
                "Run health limit for not final (retryable) failures, as a share of expected rollouts (default: no limit).",
            ),
            _value_flag(
                "health-max-final-failure-fraction",
                "health_check_max_final_failure_fraction",
                "Run health limit for final (not retried) failures, as a share of expected rollouts (default: no limit).",
            ),
        ),
    ),
    "eval status": Command(
        target=_eval_status,
        summary="Show saved progress for a run directory or Gym job ID.",
        flags=(Flag(register=lambda p: p.add_argument("run", metavar="RUN_DIR_OR_JOB_ID")), JSON),
    ),
    "eval lustre-stats": Command(
        target=_eval_lustre_stats,
        summary="Summarize the Lustre metadata requests a submitted Slurm job made, per phase (lustre_md_stats).",
        flags=(Flag(register=lambda p: p.add_argument("target", metavar="BENCHMARK_DIR_OR_TSV")), JSON),
    ),
    "eval health-check": Command(
        target=_eval_health_check,
        summary="Verify rollout quality for an existing run directory.",
        flags=(
            Flag(register=lambda p: p.add_argument("run_dir", metavar="RUN_DIR")),
            Flag(
                register=lambda p: p.add_argument(
                    "--rollouts-file",
                    dest="rollout_file",
                    type=Path,
                    metavar="PATH",
                    help=(
                        "Rollout JSONL path, checked alone; relative paths resolve under RUN_DIR (default: "
                        "rollouts.jsonl, or the shards `gym eval aggregate` merged into it)."
                    ),
                )
            ),
            Flag(register=lambda p: p.add_argument("--workers", type=int, help="Number of worker processes.")),
            Flag(
                register=lambda p: p.add_argument(
                    "--model-call-capture-dir",
                    type=Path,
                    metavar="DIR",
                    help=(
                        "The run's model_call_capture_dir. With it, the captured calls of rollouts that failed "
                        "without a row (an episode deadline, say) count in run.stats.timeouts' time split."
                    ),
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--ignore-checks",
                    "--ignore",
                    type=_split_comma_separated,
                    metavar="CHECK[,CHECK...]",
                    help="Comma-separated check IDs to exclude from verdict derivation.",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--health-max-not-final-failure-fraction",
                    type=_limit_fraction_or_none,
                    default=argparse.SUPPRESS,
                    metavar="FRACTION|none",
                    help=(
                        "Override the run's persisted limit for not final (retryable) failures, as a share of expected "
                        "rollouts; none removes the limit. Overrides only this limit; a limit whose flag is not given "
                        "keeps its persisted value."
                    ),
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--health-max-final-failure-fraction",
                    type=_limit_fraction_or_none,
                    default=argparse.SUPPRESS,
                    metavar="FRACTION|none",
                    help=(
                        "Override the run's persisted limit for final (not retried) failures, as a share of "
                        "expected rollouts; none removes the limit. Overrides only this limit; a limit whose flag is "
                        "not given keeps its persisted value."
                    ),
                )
            ),
            JSON,
        ),
    ),
    "eval export": Command(
        target=_eval_export,
        summary="Export a finished run with an exporter (default: atif).",
        flags=(
            EXPORTER,
            Flag(
                register=lambda p: p.add_argument(
                    "--format", choices=tuple(RUN_EXPORTERS), help="Deprecated: pass the exporter name instead."
                )
            ),
            _value_flag("rollouts", "rollouts_jsonl_fpath", "Gym rollouts JSONL to export.", quote=True),
            _value_flag("output-dir", "output_dirpath", "New directory for exported trajectories.", quote=True),
            _value_flag("profile", "profile", "ATIF conversion profile (strict or diagnostic).", quote=True),
            _value_flag("session-id", "session_id", "Stable identifier for the source evaluation run.", quote=True),
            _value_flag(
                "agent-version", "agent_version", "Version of the agent that produced the rollouts.", quote=True
            ),
        ),
    ),
    "eval reverify": Command(
        target="nemo_gym.cli.eval:reverify_rollouts",
        summary="Re-verify existing rollouts to recompute rewards with an updated resources server",
        flags=(
            CONFIG,
            BENCHMARK,
            ENVIRONMENT,
            RESOURCES_SERVER_CONFIG,
            MODEL_TYPE,
            SEARCH_DIR,
            _value_flag(
                "input-format",
                "input_format",
                "Reverification input format.",
                choices=("gym", "atif"),
            ),
            _value_flag("inputs", "materialized_inputs_jsonl_fpath", "Materialized inputs JSONL."),
            _value_flag("rollouts", "rollouts_jsonl_fpath", "Rollouts JSONL to re-verify."),
            _value_flag(
                "atif-manifest",
                "atif_manifest_jsonl_fpath",
                "Manifest joining ATIF trajectories to materialized Gym inputs.",
            ),
            _value_flag("output", "output_jsonl_fpath", "Output JSONL with recomputed rewards.", aliases=("-o",)),
            _value_flag("concurrency", "num_samples_in_parallel", "Maximum number of concurrent samples."),
            _value_flag("limit", "limit", "Maximum number of examples to re-verify."),
            _bool_flag("force", "force", "Override UNSUPPORTED reverify_mode guard (output prefixed with unsafe_)."),
            _bool_flag(
                "overwrite", "overwrite", "Delete existing output file before writing, instead of raising an error."
            ),
            _bool_flag(
                "resume",
                "resume_from_cache",
                "Resume from a partially-completed output file: skip rows already done and re-verify only the rest.",
            ),
            _bool_flag(
                "disable-aggregation",
                "disable_aggregation",
                "Skip the post-reverification aggregate-metrics computation and file write.",
            ),
            _bool_flag(
                "judge-failed-only",
                "judge_failed_only",
                "Failure-recovery: carry successful rollouts through unchanged and re-verify only the run's "
                "previously judge-failed rollouts (auto-read from <rollouts_stem>_failures.jsonl).",
            ),
            _bool_flag(
                "append",
                "append",
                "With --judge-failed-only: append recovered results to an existing --output (never cleared) "
                "instead of seeding successes into a fresh file.",
            ),
            _value_flag(
                "settle-source-snapshot",
                "settle_source_snapshot_json",
                "Expected source artifact SHA256 snapshot, checked under the source lock before judging.",
                quote=True,
            ),
            _value_flag(
                "settle-receipt",
                "settle_receipt_fpath",
                "With --settle-into-source: write the judge-only recovery job's receipt to this file. The pass then "
                "recomputes the source run's aggregate metrics after the settlement and does not aggregate --output.",
                quote=True,
            ),
            _bool_flag(
                "settle-into-source",
                "settle_into_source",
                "With --judge-failed-only: settle each re-judged judge failure in the manifest-backed source run "
                "(same attempt and saved answer, no model attempt added).",
            ),
            _bool_flag(
                "withdraw-unresolved-admissions",
                "withdraw_unresolved_admissions",
                "With --settle-into-source, for a recovery that ruled out a live job of the run: withdraw each "
                "admitted re-judgment with no saved outcome and judge its judge failure again.",
            ),
        ),
    ),
    "eval profile": Command(
        target="nemo_gym.cli.eval:reward_profile",
        summary="Compute a reward profile from rollouts.",
        flags=(
            _value_flag(
                "inputs",
                "materialized_inputs_jsonl_fpath",
                "Materialized inputs JSONL fed to rollout collection.",
            ),
            _value_flag("rollouts", "rollouts_jsonl_fpath", "Rollouts JSONL produced by collection."),
        ),
    ),
    "eval sweep": Command(
        target=_eval_sweep,
        summary="Validate and submit named cells from a sweep manifest.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "--config",
                    "-c",
                    required=True,
                    help="YAML with cells.<name>.config and optional overrides and select.",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--resolve-only",
                    action="store_true",
                    help="Compose all cells and list selected benchmarks without running executor checks.",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--dry-run", action="store_true", help="Render every cell without submitting."
                )
            ),
        ),
    ),
    "eval submit": Command(
        target=_eval_submit,
        summary="Submit a job.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "--config", "-c", required=True, metavar="PATH", help="Submit config YAML file."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--select",
                    metavar="NAME[,NAME...]",
                    help="Submit only the named entries under driver.benchmarks (comma-separated). "
                    "Default: submit all of them.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--dry-run", action="store_true", help="Print generated job scripts without submitting."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--resolve-only",
                    action="store_true",
                    help="Compose, resolve, and validate the submit config, print it (YAML, or JSON with --json), "
                    "and stop before any job script is rendered or anything is submitted.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit the submission record (or, with --resolve-only, the resolved config) as JSON.",
                ),
            ),
        ),
    ),
    "eval resubmit": Command(
        target=_eval_resubmit,
        summary="Queue one benchmark of a submitted run again, in place.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "gym_job_id", metavar="GYM_JOB_ID", help="The submission's id, as printed by `gym eval submit`."
                ),
            ),
            Flag(register=lambda p: p.add_argument("benchmark", metavar="BENCHMARK", help="The benchmark to queue.")),
            Flag(
                register=lambda p: p.add_argument(
                    "--recover",
                    action="store_true",
                    help="Decide from the run's persisted evidence first: do nothing when it is complete, re-judge "
                    "saved answers when only judge failures remain, queue only within the stored retry budget.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--inspect",
                    action="store_true",
                    help="With --recover: inspect saved evidence and the gate without dispatching any action.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--record",
                    type=Path,
                    metavar="PATH",
                    help="With --inspect: read an original submission record without updating the local index.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--run-dir",
                    type=Path,
                    metavar="RUN_DIR",
                    help="The submission's run directory: when this machine's job index lacks the submission, its "
                    "entry is restored from the run's gym-job.json (checked to be this submission's and this "
                    "directory's) and the restore is journaled in the index. This writes the index, also with "
                    "--inspect. When the index has the submission in another run directory, the command is refused.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--repin",
                    metavar="SHA",
                    help="With --recover: continue the run on this full Gym commit. The launcher must be that "
                    "revision; job.sh and resolved-config.yaml are rendered again with it, the old files are kept "
                    "beside them, and saved rows and budgets stay as they are. With --inspect: report the plan a "
                    "recovery repinned to this commit would follow (its Store read at that commit) and change "
                    "nothing.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--max-walltime",
                    metavar="HH:MM:SS",
                    help="With --recover: raise this run's Slurm walltime (never below the recorded one) and its "
                    "chain cap to at least it; job.sh and the saved config are rendered again and journaled.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--walltime-reason",
                    metavar="TEXT",
                    help="Why --max-walltime raises the walltime; recorded in walltime-extension-journal.jsonl.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--allow-unsafe-resume",
                    action="store_true",
                    help="With --recover: resume even where the saved run identity refuses it (allow_unsafe_resume "
                    "for the job). Needs --unsafe-resume-reason; recorded in unsafe-resume-journal.jsonl.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--unsafe-resume-reason",
                    metavar="TEXT",
                    help="Why --allow-unsafe-resume overrides the run identity check; recorded with who asked.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--server-spinup-timeout-seconds",
                    type=int,
                    metavar="N",
                    help="With --recover: raise how long the run's Gym servers may take to become ready (0 for "
                    "no limit; never lowered); job.sh and the saved config are rendered again and journaled.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--spinup-timeout-reason",
                    metavar="TEXT",
                    help="Why --server-spinup-timeout-seconds raises the limit; recorded in the job dir's "
                    "spinup-timeout-journal.jsonl with who asked.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--extend-retries",
                    type=int,
                    metavar="N",
                    help="With --recover: record N more infra retries for this run on top of its configured cap; "
                    "the spent count is kept, the extension is journaled in the job dir and named in the decision.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--extend-attempts",
                    type=int,
                    metavar="N",
                    help="With --recover: record N more attempts for every rollout on top of the run's saved "
                    "max_rollout_attempts (1 to 100), so rollouts that used every attempt on infrastructure failures "
                    "or allocation cuts run again; a rollout that ended with a model failure never does. The spent "
                    "attempts are kept, and the extension is journaled in the job dir and named in the decision.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--judge-partition",
                    metavar="NAME",
                    help="With --recover: the CPU partition of the judge-only job that grades a model-served run's "
                    "saved answers again, when its saved config declares no CPU node pool (gpus_per_node 0) and the "
                    "launcher's reader placement (NEMO_GYM_REMOTE_READER_SRUN) names none. The job starts the run's "
                    "judge and verifier servers on one CPU node, never the policy. The run's GPU QOS does not "
                    "follow: the job takes --judge-qos, else the saved CPU pool's QOS, else the -q of "
                    "NEMO_GYM_REMOTE_READER_SRUN, else the partition's default. A run that serves its judge as a "
                    "service on a node pool of its own runs the job on that saved pool with the run's QOS instead; "
                    "--judge-partition and --judge-qos are not used there.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--judge-qos",
                    metavar="NAME",
                    help="With --recover: the QOS of the judge-only job, for a site where the CPU partition's default "
                    "QOS refuses it and neither a saved CPU node pool nor NEMO_GYM_REMOTE_READER_SRUN (-q) names one.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--no-auto-repin",
                    action="store_true",
                    help="With --recover: keep the run's Gym pin. A run pinned at another commit is planned with "
                    "this Gym's rules; when that plan needs this revision to run, the recovery refuses and names "
                    "--repin instead of moving the run to it automatically.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--rerun-masked-without-artifact",
                    action="store_true",
                    help="With --recover and --rerun-reason: run again the masked results that kept a saved answer "
                    "but have neither a gradeable artifact nor a recorded grade (a resume keeps them and re-verification "
                    "cannot grade them; --inspect names them). Each counts one failed attempt within its attempt cap. "
                    "The identities the plan finds qualifying are journaled with the reason in the run's artifacts "
                    "(rollouts_rerun_masked_journal.jsonl); nothing reopens them otherwise.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--rerun-reason",
                    metavar="TEXT",
                    help="With --rerun-masked-without-artifact: why those results run again; recorded in the journal.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--acknowledge-failed-judge-jobs",
                    action="store_true",
                    help="With --recover and --acknowledge-reason: after the last two judge-only jobs ended without "
                    "settling a saved answer (recovery then queues no third), read their receipts and logs and allow "
                    "exactly one more. The acknowledgement names those jobs and is journaled with the reason when the new "
                    "job is queued (judge-job-acknowledgement-journal.jsonl); if that job fails too, acknowledge again.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--acknowledge-reason",
                    metavar="TEXT",
                    help="With --acknowledge-failed-judge-jobs: why one more judge-only job may queue; recorded in the journal.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--repin-reason",
                    metavar="TEXT",
                    help="With --repin: why the run moves to that commit; recorded in the repin journal.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--score-key",
                    metavar="JSON",
                    help="With --recover: the metric path within the selected aggregate entry, as a JSON list; lists require an identity selector.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--score-agent",
                    metavar="NAME",
                    help="With --recover: select exactly one aggregate entry by agent_ref.name.",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--score-environment",
                    metavar="NAME",
                    help="With --recover: select by _ng_environment_server; combine with --score-agent if needed.",
                )
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--max-unhealthy-fraction",
                    type=float,
                    metavar="FRACTION",
                    help="With --recover: the rollout quality criterion, reported in warnings; it does not change the verdict.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--max-response-failure-fraction",
                    type=float,
                    metavar="FRACTION",
                    help="With --recover: reported under criteria with applied: false; it does not change the verdict.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--max-trial-failure-fraction",
                    type=float,
                    metavar="FRACTION",
                    help="With --recover: reported under criteria with applied: false; it does not change the verdict.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--policy-timeout-counts-as-model",
                    type=str.lower,
                    choices=("true", "false"),
                    help=(
                        "With --recover: whether a policy-model response timeout is the model's fault (default true; "
                        "a self-hosted evaluation may set false to count it as a server fault)."
                    ),
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--mlflow-status",
                    metavar="STATUS",
                    help="With --recover: the tracking run's terminal status as read from the MLflow server.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--mlflow-run-id",
                    metavar="RUN_ID",
                    help="With --recover: the id of the run whose --mlflow-status was read.",
                ),
            ),
        ),
    ),
    "eval compare": Command(
        target="nemo_gym.cli.eval:compare",
        summary="Compare a checkpoint with a baseline, or select the best of several checkpoints.",
        flags=(
            _value_flag(
                "baseline",
                "baseline_rollouts_jsonl_fpath",
                "Baseline rollout path, or a quoted list such as '[b1.jsonl,b2.jsonl]' to pool independent runs.",
                quote=True,
            ),
            _compare_candidates_flag(),
            _bool_flag(
                "all-candidates",
                "all_candidates",
                "Report each supplied checkpoint against the baseline in input order. "
                "Mark the selected checkpoint when ranking succeeds.",
            ),
            _value_flag(
                "candidates-without-runs",
                "candidates_without_runs",
                "Number of additional screened checkpoints with no supplied results (default: 0). "
                "Their imputed standard error is the median standard error of the supplied competitors.",
                metavar="N",
            ),
            _value_flag(
                "maximize",
                "maximize",
                "Select the checkpoint with the highest score on this metric.",
                metavar="METRIC",
                quote=True,
            ),
            _value_flag(
                "minimize",
                "minimize",
                "Select the checkpoint with the lowest score on this metric.",
                metavar="METRIC",
                quote=True,
            ),
            _value_flag(
                "screening-report",
                "screening_report",
                "Screening comparison JSON. Confirm the selection metric with fresh runs of the selected checkpoint "
                "and either the complete screening baseline or fresh baseline runs.",
                metavar="PATH",
                quote=True,
            ),
            _comma_list_flag(
                "baseline-runs",
                "baseline_rollouts_jsonl_fpaths",
                "Pool independent baseline runs into one repeat sample. Use instead of --baseline.",
                metavar="PATH[,PATH...]",
            ),
            _comma_list_flag(
                "candidate-runs",
                "pooled_candidate_rollouts_jsonl_fpaths",
                "Pool independent candidate runs into one repeat sample. Use instead of --candidates.",
                metavar="PATH[,PATH...]",
            ),
            _value_flag(
                "baseline-agg-metrics",
                "baseline_aggregate_metrics_fpath",
                "Baseline's aggregate-metrics JSON, when it is not the sibling of --baseline.",
                quote=True,
            ),
            _comma_list_flag(
                "baseline-runs-agg-metrics",
                "baseline_aggregate_metrics_fpaths",
                "Aggregate-metrics overrides, one per pooled baseline source in the same order.",
                metavar="PATH[,PATH...]",
            ),
            _comma_list_flag(
                "candidates-agg-metrics",
                "candidate_aggregate_metrics_fpaths",
                "Aggregate-metrics overrides, one per candidate rollout path in input order.",
                metavar="PATH[,PATH...]",
            ),
            _value_flag(
                "agent",
                "agent_name",
                "Agent to compare on both sides. When comparing several checkpoints or selecting the best, "
                "you can also use the environment server name.",
            ),
            _value_flag(
                "confidence-level",
                "confidence_level",
                "Delta confidence level as a fraction between 0 and 1 (default: 0.95). "
                "Side intervals stay at 95%% and are recomputed for pooled sides.",
            ),
            _value_flag("baseline-agent", "baseline_agent_name", "Agent to read from the baseline's metrics."),
            _comma_list_flag(
                "baseline-agents",
                "baseline_agent_names",
                "Agent names in pooled baseline source order. When comparing several checkpoints or selecting the "
                "best, you can name just the ambiguous files.",
                metavar="NAME[,NAME...]",
            ),
            _comma_list_flag(
                "candidate-agents",
                "candidate_agent_names",
                "Agent names in candidate source order. When comparing several checkpoints or selecting the "
                "best, you can name just the ambiguous files.",
                metavar="NAME[,NAME...]",
            ),
            _value_flag(
                "output-dir",
                "output_dirpath",
                "Where to write the report (default: the last candidate source's directory).",
                aliases=("-o",),
                quote=True,
            ),
            _value_flag(
                "report-format",
                "report_format",
                "Report artifacts to write (default: both).",
                choices=("md", "json", "both"),
            ),
        ),
    ),
    "eval compare-suite": Command(
        target="nemo_gym.cli.eval:compare_suite",
        summary="Compare baseline and candidate runs across a configured benchmark and model suite.",
        flags=(
            _value_flag("suite", "suite_fpath", "Path to the benchmark and model suite YAML (required).", quote=True),
            _value_flag(
                "confidence-level",
                "confidence_level",
                "Two-sided confidence level as a fraction between 0 and 1 (default: 0.95).",
            ),
            _value_flag(
                "output-dir",
                "output_dirpath",
                "Where to write the reports (default: the suite YAML's directory).",
                aliases=("-o",),
                quote=True,
            ),
            _value_flag(
                "report-format",
                "report_format",
                "Report artifacts to write (default: both).",
                choices=("md", "json", "both"),
            ),
        ),
    ),
    "eval plan-repeats": Command(
        target="nemo_gym.cli.eval:plan_repeats",
        summary="Plan fixed benchmark, model, or suite repeats from normalized standard deviations.",
        flags=(
            _value_flag(
                "plan", "repeat_plan_fpath", "Path to the direct-input repeat-planning YAML (required).", quote=True
            ),
            _value_flag(
                "output-dir",
                "output_dirpath",
                "Where to write the reports (default: the plan YAML's directory).",
                aliases=("-o",),
                quote=True,
            ),
            _value_flag(
                "report-format",
                "report_format",
                "Report artifacts to write (default: both).",
                choices=("md", "json", "both"),
            ),
        ),
    ),
    "job list": Command(
        target=_job_list,
        summary="List the submissions in this machine's job index (offline).",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "--limit", type=int, metavar="N", help="Show only the newest N submissions."
                ),
            ),
            JOB_JSON,
        ),
    ),
    "job status": Command(
        target=_job_status,
        summary="Show what is happening to submitted runs; the only job command that asks the scheduler.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "gym_job_ids",
                    nargs="*",
                    metavar="ID",
                    help="Submission ids, as printed by `gym eval submit`. With none, the newest submissions.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--benchmark",
                    metavar="NAME[,NAME...]",
                    help="Only these benchmarks. With ids, a submission that lacks one is an error; "
                    "without ids, only submissions that have all of them are shown.",
                ),
            ),
            Flag(register=lambda p: _add_limit_or_all(p)),
            JOB_JSON,
        ),
    ),
    "job info": Command(
        target=_job_info,
        summary="Describe one submission and where its parts are.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "gym_job_id", metavar="ID", help="The submission's id, as printed by `gym eval submit`."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "benchmark", nargs="?", metavar="BENCHMARK", help="Describe only this benchmark."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--config", action="store_true", help="Also print the resolved config the run was submitted with."
                ),
            ),
            JOB_JSON,
        ),
    ),
    "job cancel": Command(
        target=_job_cancel,
        summary="Stop a benchmark of a submitted run, or every benchmark of it with --all.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "gym_job_id", metavar="ID", help="The submission's id, as printed by `gym eval submit`."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "benchmark", nargs="?", metavar="BENCHMARK", help="The benchmark to stop."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--all",
                    action="store_true",
                    help="Stop every live benchmark of the submission. Its id has to be typed to confirm.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--confirm",
                    metavar="ID",
                    help="With --all, the submission's id, so there is no prompt. There is no --yes.",
                ),
            ),
            JOB_JSON,
        ),
    ),
    "job logs": Command(
        target=_job_logs,
        summary="Print one of a benchmark's logs.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "gym_job_id", metavar="ID", help="The submission's id, as printed by `gym eval submit`."
                ),
            ),
            Flag(register=lambda p: p.add_argument("benchmark", metavar="BENCHMARK", help="The benchmark to read.")),
            Flag(
                register=lambda p: p.add_argument(
                    "--source",
                    default="driver",
                    metavar="NAME",
                    help="Which log: the driver (default) or a service. `gym job info` lists them.",
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--instance", metavar="ID", help="Which instance, for a service that runs several."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--tail", type=int, metavar="N", help="Print only the last N lines (a log can be large)."
                ),
            ),
        ),
    ),
    "job resubmit": Command(
        target=_job_resubmit,
        summary="Plain resubmit of one benchmark, no recovery; for a decision use `gym eval resubmit --recover`.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "gym_job_id", metavar="ID", help="The submission's id, as printed by `gym eval submit`."
                ),
            ),
            Flag(register=lambda p: p.add_argument("benchmark", metavar="BENCHMARK", help="The benchmark to queue.")),
        ),
    ),
    "dev test": Command(target="nemo_gym.cli.dev:dev_test", summary="Run NeMo Gym's unit tests."),
    # Temporary migration aid: the parity gate before an old resources server is deleted for its Harbor path.
    # Register-only flags (no Hydra translation) are consumed by `_dev_compare`, like `gym eval run`'s TARGET.
    "dev compare": Command(
        target=_dev_compare,
        summary="Compare two rollout JSONL files task by task and show the losing verifier output for every flip.",
        flags=(
            Flag(
                register=lambda p: p.add_argument(
                    "old_rollouts", metavar="OLD_ROLLOUTS", help="Rollouts JSONL from the old (reference) side."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "new_rollouts", metavar="NEW_ROLLOUTS", help="Rollouts JSONL from the new (candidate) side."
                ),
            ),
            Flag(
                register=lambda p: p.add_argument(
                    "--key",
                    metavar="FIELD",
                    help="Dotted field holding the task id on both sides (default: detected, e.g. _ng_task_id or "
                    "task_name).",
                ),
            ),
            _value_flag("tail", "tail", "Lines of the losing side's verifier output to print per flip (default 15)."),
            Flag(
                register=lambda p: p.add_argument(
                    "--logs-root",
                    dest="logs_root",
                    metavar="DIR",
                    help="Directory against which a relative verifier_logs_dir is resolved (e.g. "
                    "environment_servers/harbor).",
                ),
            ),
            # `--json PATH` after the subcommand writes a file. The root `gym --json` toggle (before the subcommand)
            # is still honoured: it prints the same summary on stdout instead of the report.
            Flag(
                register=lambda p: p.add_argument(
                    "--json", dest="json_output", metavar="PATH", help="Also write a machine-readable summary here."
                ),
            ),
        ),
    ),
}


def _accepts_json(parser: argparse.ArgumentParser) -> bool:
    return any("--json" in action.option_strings for action in parser._actions)


def _add_leaf(subparsers: argparse._SubParsersAction, name: str, command: Command) -> None:
    leaf = subparsers.add_parser(name, help=command.summary, description=command.summary)
    # `_parser=leaf` so error reporting (and flag "did you mean?" hints) uses this command's own options/prog.
    leaf.set_defaults(_command=command, _parser=leaf)
    # SUPPRESS so an absent trailing `-v` can't overwrite one given before the subcommand (see build_parser).
    leaf.add_argument(
        "-v", "--verbose", action="store_true", default=argparse.SUPPRESS, help="Set logging level to DEBUG."
    )
    for flag in command.flags:
        flag.register(leaf)


def build_parser() -> argparse.ArgumentParser:
    # _GymArgumentParser propagates to every subparser (argparse defaults parser_class to type(self)).
    parser = _GymArgumentParser(prog="gym", description=__description__, add_help=True)
    parser.add_argument("--version", action="store_true", help="Show the NeMo Gym version and exit.")
    # Also registered on every command that emits JSON, so `--json` is accepted before or after the subcommand.
    parser.add_argument(
        "--json", action="store_true", help="Output as machine-readable JSON (--version and reporting commands)."
    )
    # Also registered on every leaf, so `-v` is accepted before or after the subcommand.
    parser.add_argument("-v", "--verbose", action="store_true", help="Set logging level to DEBUG.")
    parser.set_defaults(_parser=parser)

    subparsers = parser.add_subparsers()
    groups: dict[str, argparse._SubParsersAction] = {}

    for command_name, command in COMMANDS.items():
        parts = command_name.split()
        if len(parts) == 1:
            _add_leaf(subparsers, parts[0], command)
            continue

        group_name, action_name = parts
        if group_name not in groups:
            group_parser = subparsers.add_parser(
                group_name, help=GROUPS.get(group_name), description=GROUPS.get(group_name)
            )
            group_parser.set_defaults(_parser=group_parser)
            groups[group_name] = group_parser.add_subparsers()
        _add_leaf(groups[group_name], action_name, command)

    return parser


def _describe_validation_errors(exc) -> tuple[list[str], list[str]]:
    """Split a pydantic `ValidationError` into dotted paths of missing fields and `path (reason)` strings for
    every other failure, so each CLI error path renders schema mistakes the same way."""
    missing: list[str] = []
    invalid: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<config>"
        if error["type"] == "missing":
            missing.append(location)
        else:
            invalid.append(f"{location} ({error['msg']})")
    return missing, invalid


def _handle_pydantic_validation_error(exc, parser: argparse.ArgumentParser) -> None:
    # ckeck if the error is coming from a BaseNeMoGymCLIConfig subclass
    # pydantic sets ValidationError.title to the validated
    # model's name, so we match it against the CLI config classes.
    from nemo_gym.config.config_types import BaseNeMoGymCLIConfig

    config_names = {BaseNeMoGymCLIConfig.__name__}
    stack = [BaseNeMoGymCLIConfig]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            if sub.__name__ not in config_names:
                config_names.add(sub.__name__)
                stack.append(sub)
    if exc.title not in config_names:
        # if this is not a user's config validation error, raise the original error
        raise

    # For user's config validation, raise a descriptive error message
    missing, invalid = _describe_validation_errors(exc)

    parts: list[str] = []
    if missing:
        parts.append(
            f"missing required configuration: {', '.join(missing)}. "
            f"Provide each via its flag (see --help) or as a +{missing[0]}=<value> override."
        )
    if invalid:
        parts.append(f"invalid configuration: {'; '.join(invalid)}.")
    parser.error(" ".join(parts) if parts else str(exc))


@contextmanager
def _extra_roots_from_search_dir(search_dirs: list[str] | None):
    """Prepend ``--search-dir`` roots to ``NEMO_GYM_EXTRA_ROOTS`` for the duration of the command, then restore.

    Setting the env var lets the roots reach every resolver (discovery, the --<component> selectors,
    deep config/prompt/rollout resolution) and inherit into spawned server subprocesses.
    The original value is restored (or the var unset) on exit so main() leaves no global side effect.
    (sys.path is augmented with the new roots for plugin ``prepare.py`` imports and left as-is on exit.)
    """
    if not search_dirs:
        yield
        return
    original = os.environ.get(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME)
    value = os.pathsep.join([*search_dirs, *([original] if original else [])])
    os.environ[NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME] = value
    _augment_sys_path()  # re-read env so --search-dir roots are importable (e.g. a benchmark prepare.py)
    logger.debug(f"Set {NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME}={value} from --search-dir")
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, None)
            logger.debug(f"Unset {NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME}")
        else:
            os.environ[NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME] = original
            logger.debug(f"Restored {NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME}={original}")


def _is_positional_hydra_override(token: str) -> bool:
    # Explicit paths and existing folders win, even when '=' or '~' also fits Hydra's grammar.
    # Do not treat '/' inside an override value or a deletion's config-group name as a path prefix.
    if token == "~" or token.startswith(("./", "../", "/", "~/", "harbor:")):
        return False
    try:
        if Path(token).is_dir() or Path(token).expanduser().is_dir():
            return False
    except (OSError, RuntimeError):
        # Probing an override as a path can fail (e.g. a long value or unknown ~user).
        # A failed probe does not rule out a valid Hydra override.
        pass
    if "=" in token:
        return True
    if not token.startswith("~"):
        return False
    # Only syntactically valid, otherwise unclaimed deletions belong to Hydra.
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from hydra.errors import HydraException

    try:
        return OverridesParser.create().parse_override(token).is_delete()
    except HydraException:
        return False


def main() -> None:
    parser = build_parser()
    args, overrides = parser.parse_known_args()

    if getattr(args, "verbose", False):
        logging.basicConfig(level=logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG)

    # Hydra overrides never start with "-" so we treat them as unknown flags.
    unknown_flags = [token for token in overrides if token.startswith("-")]
    if unknown_flags:
        error_parser = getattr(args, "_parser", parser)
        known_options = [opt for action in error_parser._actions for opt in action.option_strings]
        hints = "".join(
            did_you_mean(name, known_options) for name in (flag.split("=", 1)[0] for flag in unknown_flags)
        )
        error_parser.error(f"unrecognized arguments: {' '.join(unknown_flags)}{hints}")

    # set NEMO_GYM_EXTRA_ROOTS from --search-dir for the duration of the command
    with _extra_roots_from_search_dir(getattr(args, "search_dir", None)):
        if args.version:
            dispatch(VERSION_TARGET, ["+json=true", *overrides] if args.json else overrides)
            return

        command = getattr(args, "_command", None)
        if command is None:
            args._parser.print_help()
            sys.exit(1)

        # A pre-subcommand `--json` reaches commands that emit no JSON, where it would otherwise be dropped
        # without a word. Reject it instead of pretending it applied.
        if getattr(args, "json", False) and not _accepts_json(args._parser):
            args._parser.error(
                "--json is not supported by this command; it applies to --version and to reporting commands "
                "such as `gym list benchmarks`, `gym search`, and `gym env status`"
            )

        try:
            translated = [token for flag in command.flags for token in flag.translate_to_hydra(args)]
        except ValueError as exc:
            getattr(args, "_parser", parser).error(str(exc))

        # argparse can capture a bare Hydra override in eval run's optional TARGET slot.
        # Restore it before coalescing, keeping translated flags before raw overrides.
        if command.target is _eval_run and args.target and _is_positional_hydra_override(args.target):
            overrides = [args.target, *overrides]
            args.target = None

        # Likewise for eval export's optional EXPORTER slot: restore the captured override ahead of the raw
        # overrides but after the translated flags, so a flag and a raw override of one key keep their order.
        if command.target is _eval_export and args.exporter and _is_positional_hydra_override(args.exporter):
            overrides = [args.exporter, *overrides]
            args.exporter = None

        # --config and the asset selectors all emit +config_paths; coalesce them into one token.
        overrides = _merge_config_paths(translated + overrides)
        # --verbose flows through the config (as +verbose=true) so it reaches spun-up servers, not just this process.
        if getattr(args, "verbose", False):
            overrides = ["+verbose=true", *overrides]

        # Local import keeps `gym --help` (which returns before this point) free of pydantic's import cost;
        # any real command loads pydantic anyway via its config's model_validate.
        from pydantic import ValidationError

        try:
            if callable(command.target):
                command.target(args, overrides)
            else:
                dispatch(command.target, overrides)
        except ValidationError as exc:
            _handle_pydantic_validation_error(exc, getattr(args, "_parser", parser))


__getattr__ = moved_names_getattr(__name__)
