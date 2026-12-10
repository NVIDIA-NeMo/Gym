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
"""Prompt configuration: YAML-based prompt templates applied at rollout time.

Prompt templates are mutually exclusive with pre-populated
``responses_create_params.input`` values. This separation enables prompt
sweeps without re-preparing data.
"""

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, ValidationError

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.config_types import BaseNeMoGymCLIConfig, ConfigPathNotFoundError, PromptConfigMalformedError
from nemo_gym.core.episode_types import is_materialized_task_row
from nemo_gym.data.tasks.harbor.digest import DIGEST_KEY


class PromptConfig(BaseModel):
    """Schema for a prompt YAML file. ``user`` is required, ``system`` is optional."""

    user: str
    system: Optional[str] = None


@lru_cache(maxsize=64)
def load_prompt_config(path: str) -> PromptConfig:
    """Load and validate a YAML prompt config file.

    Relative paths are resolved against the component-search roots (extra roots, cwd, then the Gym install
    root), consistent with how ``config_paths`` and other Gym paths are resolved.

    Returns a ``PromptConfig`` with required ``user`` and optional ``system`` fields.
    Each value is a string template with ``{placeholder}`` syntax.
    Results are cached so the same file is only parsed once.

    Raises ``ConfigPathNotFoundError`` when the file does not exist and ``PromptConfigMalformedError`` when it is not
    valid YAML or not a valid ``PromptConfig``. Both are ``ConfigError``s, so the CLI prints the message without a
    traceback, and they keep their ``FileNotFoundError`` / ``ValueError`` bases for callers that catch those.
    """
    resolved = _resolve_under_cwd_or_install(path)
    if not resolved.exists():
        raise ConfigPathNotFoundError(
            f"Prompt config '{path}' was not found. Check the path is spelled correctly and is relative to your "
            "working directory, an extra root (NEMO_GYM_EXTRA_ROOTS / --search-dir), or the Gym install root."
        )
    try:
        with open(resolved) as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise PromptConfigMalformedError(f"Prompt config '{resolved}' is not valid YAML: {e}") from e
    try:
        return PromptConfig.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}" if err["loc"] else err["msg"] for err in e.errors()
        )
        raise PromptConfigMalformedError(
            f"Prompt config '{resolved}' must be a mapping with a `user` template string and an optional `system` "
            f"string ({problems})."
        ) from e


def fill_prompt(prompt_config: PromptConfig, row: dict) -> List[Dict[str, str]]:
    """Apply a prompt template to a data row, producing message dicts.

    Placeholders (``{field_name}``) are filled from the row's top-level
    fields. Literal braces must be doubled (``{{`` / ``}}``).
    """
    try:
        messages = []
        if prompt_config.system is not None:
            messages.append({"role": "system", "content": prompt_config.system.format_map(row)})
        messages.append({"role": "user", "content": prompt_config.user.format_map(row)})
        return messages
    except KeyError as e:
        raise KeyError(
            f"Prompt template references field {e} but the data row only has fields: {list(row.keys())}"
        ) from None


def environment_implementations_by_taskset(
    routes: Mapping[str, str], implementations: Mapping[str, str]
) -> dict[str, str]:
    """Resolve taskset routes to the implementation names known to the deployment."""
    return {taskset: implementations[instance] for taskset, instance in routes.items() if instance in implementations}


def _prompt_target(row: dict, taskset_implementations: Mapping[str, str] | None) -> dict:
    if not is_materialized_task_row(row):
        return row
    taskset = row["task_id"].get("taskset")
    implementation = None
    if taskset_implementations is not None and isinstance(taskset, str):
        implementation = taskset_implementations.get(taskset)
    if implementation is not None and implementation not in {"single_agent_turn", "single_agent_turn_legacy"}:
        return row
    task_input = row["task_input"]
    if not isinstance(task_input, dict):
        raise ValueError("task_input must be an object in a materialized task row")
    if implementation is None:
        # Without deployment metadata, the folder digest identifies native Harbor rows.
        task_data = task_input.get("task_data")
        if DIGEST_KEY in task_input or (isinstance(task_data, dict) and DIGEST_KEY in task_data):
            return row
    return task_input


def validate_prompt_compatibility(
    rows: List[dict], prompt_config: PromptConfig, *, taskset_implementations: Mapping[str, str] | None = None
) -> None:
    """Validate that no rows have pre-populated responses_create_params.input when a prompt_config is provided.

    Collects all violating row indices and reports them in a single error.
    """
    conflicting_indices = [
        i
        for i, row in enumerate(rows)
        if _prompt_target(row, taskset_implementations).get("responses_create_params", {}).get("input")
    ]
    if conflicting_indices:
        raise ValueError(
            "Some rows have responses_create_params.input but prompt_config is also specified. "
            f"These are mutually exclusive. Use one or the other. Violating rows: {conflicting_indices}"
        )


def apply_prompt_to_row(
    row: dict, prompt_config: PromptConfig, *, taskset_implementations: Mapping[str, str] | None = None
) -> dict:
    """Build responses_create_params.input on a flat row or inside a materialized task.

    Other response parameters are preserved, and the original row is not modified.
    """
    target = _prompt_target(row, taskset_implementations)
    template_fields = row
    if target is not row:
        # Use task fields first when they share names with routing metadata such as task_id.
        template_fields = row.copy()
        if isinstance(task_data := target.get("task_data"), dict):
            template_fields.update(task_data)
        template_fields.update(target)
    messages = fill_prompt(prompt_config, template_fields)

    rcp = target.get("responses_create_params", {})
    if isinstance(rcp, dict):
        rcp = rcp.copy()
    else:
        rcp = {}
    rcp["input"] = messages
    rendered = {**target, "responses_create_params": rcp}
    return rendered if target is row else {**row, "task_input": rendered}


def materialize_prompts(input_jsonl: str, prompt_config: str, output_jsonl: str) -> None:
    """Apply a prompt template to raw JSONL data, producing materialized JSONL.

    Reads each row from ``input_jsonl``, validates that no row has pre-populated
    ``responses_create_params.input``, applies the prompt template, and writes
    the result to ``output_jsonl``.

    Args:
        input_jsonl: Path to raw JSONL (no responses_create_params.input).
        prompt_config: Path to prompt YAML file.
        output_jsonl: Path to write materialized JSONL (with responses_create_params.input).
    """
    prompt_cfg = load_prompt_config(prompt_config)
    resolved_prompt_path = str(_resolve_under_cwd_or_install(prompt_config))
    # Checked before the output directory is created, so a mistyped input path leaves nothing behind.
    if not Path(input_jsonl).exists():
        raise ConfigPathNotFoundError(
            f"Input file not found: '{input_jsonl}' (--input). Check the path is spelled correctly."
        )
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_jsonl) as f_in:
        rows = [json.loads(line) for line in f_in]

    validate_prompt_compatibility(rows, prompt_cfg)

    with open(output_path, "w") as f_out:
        for row in rows:
            materialized = apply_prompt_to_row(row, prompt_cfg)
            materialized["prompt_config_used"] = resolved_prompt_path
            f_out.write(json.dumps(materialized) + "\n")

    print(f"Materialized {len(rows)} rows to {output_path}")


class MaterializePromptsConfig(BaseNeMoGymCLIConfig):
    """
    Apply a prompt template to raw JSONL data, producing materialized JSONL
    with populated ``responses_create_params.input`` for RL training.

    Examples:

    ```bash
    gym dataset render \\
        +input_jsonl_fpath=data/my_dataset.jsonl \\
        +prompt_config=/path/to/my_prompt.yaml \\
        +output_jsonl_fpath=my_dataset_materialized.jsonl
    ```
    """

    input_jsonl_fpath: str = Field(description="Raw JSONL data (no responses_create_params.input).")
    prompt_config: str = Field(description="Path to prompt YAML file to apply.")
    output_jsonl_fpath: str = Field(description="Output path for materialized JSONL with populated prompts.")


# Backward-compatibility shim (CLI refactor): this CLI entry point moved to `nemo_gym.cli.dataset`.
# Re-exported lazily to avoid a circular import; accessing it emits a DeprecationWarning.
from nemo_gym.utils.compat import moved_attr_getter  # noqa: E402


__getattr__ = moved_attr_getter(
    __name__,
    {
        "materialize_prompts_cli": "nemo_gym.cli.dataset",
    },
)
