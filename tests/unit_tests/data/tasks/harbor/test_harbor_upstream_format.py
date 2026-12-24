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
"""Gym's mirror of Harbor's ``task.toml`` and its copy of Harbor's hashing follow Harbor at a recorded revision.

``fixtures/harbor_task_format.json`` is written by ``scripts/harbor_task_format_snapshot.py`` from a Harbor
checkout: Harbor's ``TaskConfig`` schema, the default each field resolves to, the hashes of the definitions
``harbor_compat.py`` copies, and the expressions Harbor builds a task image name with. These tests compare Gym
with that file, so they need neither the network nor the ``harbor`` package.

When Harbor changes its task format, refresh the snapshot (the script's docstring has the command). Every field
the mirror does not follow then fails here by name. Follow it in ``models.py``, or record it in
:data:`KNOWN_GAPS` (to fix) or :data:`ACCEPTED_DIFFERENCES` (kept on purpose).

The snapshot says which keys Harbor reads, what each accepts and its default. It does not carry the rules Harbor
checks in validators (for example which ``allowed_hosts`` entries are valid); the script's ``--check`` covers part
of that by parsing Harbor's own example tasks with the mirror.
"""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from nemo_gym.data.tasks.harbor import harbor_compat
from nemo_gym.data.tasks.harbor.build_compose import image_name
from nemo_gym.data.tasks.harbor.models import (
    HarborAgent,
    HarborArtifact,
    HarborCollectHook,
    HarborEnvironment,
    HarborHealthcheck,
    HarborMCPServer,
    HarborSettings,
    HarborSolution,
    HarborTaskConfig,
    HarborTaskStep,
    HarborTaskStepAgent,
    HarborTaskStepVerifier,
    HarborVerifier,
)


SNAPSHOT = json.loads((Path(__file__).parent / "fixtures" / "harbor_task_format.json").read_text())
HARBOR_SCHEMA = SNAPSHOT["task_config_schema"]
MIRROR_SCHEMA = HarborTaskConfig.model_json_schema()

SCRIPT = Path(__file__).resolve().parents[5] / "scripts" / "harbor_task_format_snapshot.py"
_spec = importlib.util.spec_from_file_location("harbor_task_format_snapshot", SCRIPT)
snapshot_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(snapshot_script)

# Each Harbor model with the mirror class that reads it. A step's agent and verifier are Harbor's `AgentConfig`
# and `VerifierConfig`; the mirror has a class of its own for each.
MIRRORED_MODELS: list[tuple[str, type[HarborSettings]]] = [
    ("TaskConfig", HarborTaskConfig),
    ("EnvironmentConfig", HarborEnvironment),
    ("AgentConfig", HarborAgent),
    ("AgentConfig", HarborTaskStepAgent),
    ("VerifierConfig", HarborVerifier),
    ("VerifierConfig", HarborTaskStepVerifier),
    ("VerifierCollectConfig", HarborCollectHook),
    ("StepConfig", HarborTaskStep),
    ("ArtifactConfig", HarborArtifact),
    ("HealthcheckConfig", HarborHealthcheck),
    ("MCPServerConfig", HarborMCPServer),
    ("SolutionConfig", HarborSolution),
]
# Harbor models the mirror has no class for: `[task]` is kept as a plain table (`PackageInfo` and its `Author`),
# and a `tpu` table is refused (`TpuSpec`).
# What Harbor says about each of their fields is pinned, so that a change inside them is looked at too.
UNMIRRORED_MODELS = {
    "Author": {
        "email": {"accepts": ["string"], "required": False, "default": None, "bounds": {}},
        "name": {"accepts": ["string"], "required": True, "bounds": {}},
    },
    "PackageInfo": {
        "authors": {"accepts": ["array<Author>"], "required": False, "default": [], "bounds": {}},
        "description": {"accepts": ["string"], "required": False, "default": "", "bounds": {}},
        "keywords": {"accepts": ["array<string>"], "required": False, "default": [], "bounds": {}},
        "name": {"accepts": ["string"], "required": True, "bounds": {}},
        "version": {"accepts": ["string"], "required": False, "default": None, "bounds": {"minLength": 1}},
    },
    "TpuSpec": {
        "topology": {"accepts": ["string"], "required": True, "bounds": {}},
        "type": {"accepts": ["string"], "required": True, "bounds": {"minLength": 1}},
    },
}

# Fields the mirror does not follow yet: how each differs today, and why it matters. Each is an expected failure,
# and the failure is strict: once the mirror follows the field its case passes, which fails the run until the entry
# is removed. The difference is pinned as well, so that a further change to the field in Harbor is not hidden.
KNOWN_GAPS = {
    "MCPServerConfig.headers in HarborMCPServer": (
        ["not in the mirror"],
        "Harbor forwards `[[environment.mcp_servers]].headers` to the agent (since 0.25.0); the mirror ignores the "
        "key with an unknown-key warning",
    ),
}
# Definitions `harbor_compat.py` copies that Harbor has changed since the copy was taken, if any: for each, the hash
# of the copy, the hash of Harbor's definition, and how the two differ. Both hashes are pinned, so an expected
# failure covers that pair alone: a further change to the copy or to Harbor's definition fails the run.
KNOWN_VENDORED_GAPS: dict[str, tuple[str, str, str]] = {}
# Harbor fields the mirror has no field for (a known gap, a refused table, or a legacy spelling it renames), with
# what Harbor says about each. The mirror cannot be compared with them, so a change to one in Harbor shows here.
UPSTREAM_ONLY_FIELDS = {
    # Read by the mirror as the legacy spelling of `network_mode`.
    "EnvironmentConfig.allow_internet": {"accepts": ["boolean"], "required": False, "default": None, "bounds": {}},
    # Refused by name.
    "EnvironmentConfig.tpu": {"accepts": ["TpuSpec"], "required": False, "default": None, "bounds": {}},
    # A known gap.
    "MCPServerConfig.headers": {"accepts": ["object<string>"], "required": False, "default": {}, "bounds": {}},
}

# Differences the mirror keeps on purpose, pinned so that a change on either side is noticed.
ACCEPTED_DIFFERENCES = {
    # `[task]` is not validated: Gym names a task after its folder, not after `[task].name`.
    "TaskConfig.task in HarborTaskConfig": [
        "Harbor accepts PackageInfo, the mirror object<any>",
        "Harbor's default is None, the mirror's {}",
    ],
    # The mirror resolves at load the defaults Harbor resolves at run time: no steps, and the `mean` roll-up.
    "TaskConfig.steps in HarborTaskConfig": ["Harbor's default is None, the mirror's []"],
    "TaskConfig.multi_step_reward_strategy in HarborTaskConfig": ["Harbor's default is None, the mirror's 'mean'"],
    # A bare string is read as the artifact's `source` by a validator, which the mirror's schema does not show.
    "TaskConfig.artifacts in HarborTaskConfig": [
        "Harbor accepts array<ArtifactConfig|string>, the mirror array<ArtifactConfig>"
    ],
    "StepConfig.artifacts in HarborTaskStep": [
        "Harbor accepts array<ArtifactConfig|string>, the mirror array<ArtifactConfig>"
    ],
    # A `tpu` table is refused by name ("TPU environments are not supported yet"), not ignored.
    "EnvironmentConfig.tpu in HarborEnvironment": ["not in the mirror"],
    # Harbor leaves an unset agent timeout to the job; a Gym episode always has one.
    "AgentConfig.timeout_sec in HarborAgent": [
        "Harbor's default is None, the mirror's 28800",
        "Harbor has no bounds, the mirror {'exclusiveMinimum': 0}",
    ],
    # Harbor's step verifier is a `VerifierConfig` with the 600 s default; the mirror leaves it unset and resolves
    # the same 600 s in `HarborTaskConfig.step_verifier_timeout_sec`.
    "VerifierConfig.timeout_sec in HarborTaskStepVerifier": [
        "Harbor's default is 600.0, the mirror's None",
        "Harbor has no bounds, the mirror {'exclusiveMinimum': 0}",
    ],
    # The mirror refuses a budget of zero or less at load; Harbor's model has no bound.
    "EnvironmentConfig.build_timeout_sec in HarborEnvironment": [
        "Harbor has no bounds, the mirror {'exclusiveMinimum': 0}"
    ],
    "AgentConfig.timeout_sec in HarborTaskStepAgent": ["Harbor has no bounds, the mirror {'exclusiveMinimum': 0}"],
    "VerifierConfig.timeout_sec in HarborVerifier": ["Harbor has no bounds, the mirror {'exclusiveMinimum': 0}"],
    "VerifierCollectConfig.timeout_sec in HarborCollectHook": [
        "Harbor has no bounds, the mirror {'exclusiveMinimum': 0}"
    ],
    # A Gym extension, set from `dataset.toml` (see `HarborVerifier`).
    "VerifierConfig.inputs in HarborVerifier": ["not in Harbor"],
}

# The schema keywords that say what a value is; `_accepted` and the default comparison read them. Every other
# keyword limits the value (`exclusiveMinimum`, `pattern`, `minItems`, `format`, ...) and is compared as a bound.
_SHAPE_KEYS = {"type", "anyOf", "$ref", "default", "items", "additionalProperties", "enum", "description", "title"}
# What a model's schema says besides its fields, such as `additionalProperties: false` for a model that refuses
# unknown keys.
_MODEL_SHAPE_KEYS = {"type", "properties", "required", "description", "title", "$defs"}
_MIRROR_NAMES = {mirror.__name__: harbor for harbor, mirror in MIRRORED_MODELS}


def _model_schema(schema: dict[str, Any], name: str) -> dict[str, Any]:
    return schema["$defs"].get(name, schema)


def _accepted(prop: dict[str, Any], schema: dict[str, Any], names: dict[str, str]) -> set[str]:
    """What a field accepts, in words both schemas share: JSON types, enum values, and models under Harbor's
    names. ``null`` is left out: TOML cannot write it, so it only says how an unset key is stored."""
    if "$ref" in prop:
        name = prop["$ref"].rsplit("/", 1)[1]
        target = schema["$defs"][name]
        return _accepted(target, schema, names) if "enum" in target else {names.get(name, name)}
    if "anyOf" in prop:
        return set().union(*(_accepted(option, schema, names) for option in prop["anyOf"]))
    if "enum" in prop:
        return {"enum(" + "|".join(sorted(prop["enum"])) + ")"}
    kind = prop.get("type", "any")
    if kind == "array":
        return {"array<" + "|".join(sorted(_accepted(prop.get("items", {}), schema, names))) + ">"}
    if kind == "object":
        values = prop.get("additionalProperties", True)
        return {"object<" + ("any" if values is True else "|".join(sorted(_accepted(values, schema, names)))) + ">"}
    return set() if kind == "null" else {kind}


def _bounds(prop: dict[str, Any]) -> dict[str, Any]:
    """The limits a field's value must meet, whichever of its accepted types states them; a limit on the items of
    an array or the values of a table is named ``items.<limit>``."""
    bounds = {key: value for key, value in prop.items() if key not in _SHAPE_KEYS}
    for option in prop.get("anyOf", []):
        bounds |= _bounds(option)
    for nested in (prop.get("items"), prop.get("additionalProperties")):
        if isinstance(nested, dict):
            bounds |= {f"items.{key}": value for key, value in _bounds(nested).items()}
    return bounds


# The mirror class that stands for a Harbor model: the first listed, except inside a step, whose agent and verifier
# have classes of their own.
_MIRROR_CLASS = {harbor: mirror.__name__ for harbor, mirror in reversed(MIRRORED_MODELS)}
_MIRROR_CLASS_IN_STEP = {"AgentConfig": "HarborTaskStepAgent", "VerifierConfig": "HarborTaskStepVerifier"}


def _in_mirror_classes(value: Any, harbor_name: str) -> Any:
    """Harbor's default ``value`` of a field of ``harbor_name``, with each model in it named by the mirror class that
    must stand there. The mirror's own default is compared with this as it is, so a default built from the wrong
    one of two classes that mirror the same Harbor model differs."""
    if isinstance(value, dict):
        named = {key: _in_mirror_classes(item, harbor_name) for key, item in value.items()}
        if "$model" in named:
            in_step = _MIRROR_CLASS_IN_STEP if harbor_name == "StepConfig" else {}
            named["$model"] = in_step.get(named["$model"], _MIRROR_CLASS.get(named["$model"], named["$model"]))
        return named
    return [_in_mirror_classes(item, harbor_name) for item in value] if isinstance(value, list) else value


# What a task that omits a key gets, on each side: plain defaults and the ones a factory builds, which a JSON schema
# leaves out. The mirror's are read from its classes by the function that wrote the snapshot's.
HARBOR_DEFAULTS: dict[str, dict[str, Any]] = SNAPSHOT["resolved_defaults"]
MIRROR_DEFAULTS: dict[str, dict[str, Any]] = snapshot_script.resolved_defaults(HarborTaskConfig)
_REQUIRED = object()
# Harbor fields the mirror has no field for, filled in by `_differences`.
UPSTREAM_ONLY: set[str] = set()


def _harbor_field(name: str) -> dict[str, Any]:
    """What Harbor says about its field ``Model.field``: what it accepts, whether a task must set it, its default
    when it need not, and its bounds."""
    model, field = name.split(".")
    prop = _model_schema(HARBOR_SCHEMA, model)["properties"][field]
    required = field not in HARBOR_DEFAULTS[model]
    return {
        "accepts": sorted(_accepted(prop, HARBOR_SCHEMA, {})),
        "required": required,
        **({} if required else {"default": HARBOR_DEFAULTS[model][field]}),
        "bounds": _bounds(prop),
    }


def _differences() -> dict[str, list[str]]:
    """Every field of every mirrored model, with how the mirror differs from Harbor (nothing when it does not)."""
    found: dict[str, list[str]] = {}
    for harbor_name, mirror in MIRRORED_MODELS:
        harbor = _model_schema(HARBOR_SCHEMA, harbor_name)
        ours = _model_schema(MIRROR_SCHEMA, mirror.__name__)
        harbor_fields, our_fields = harbor.get("properties", {}), ours.get("properties", {})
        for field in sorted(set(harbor_fields) | set(our_fields)):
            differences = found.setdefault(f"{harbor_name}.{field} in {mirror.__name__}", [])
            if field not in harbor_fields:
                differences.append("not in Harbor")
                continue
            if field not in our_fields:
                # A key the mirror renames before validation is read, under its current spelling. Either way the
                # mirror has no field to compare, so Harbor's own is pinned in `UPSTREAM_ONLY_FIELDS`.
                if field not in mirror.deprecated_keys:
                    differences.append("not in the mirror")
                UPSTREAM_ONLY.add(f"{harbor_name}.{field}")
                continue
            theirs, mine = harbor_fields[field], our_fields[field]
            accepted = [
                ", ".join(sorted(_accepted(theirs, HARBOR_SCHEMA, {}))),
                ", ".join(sorted(_accepted(mine, MIRROR_SCHEMA, _MIRROR_NAMES))),
            ]
            if accepted[0] != accepted[1]:
                differences.append(f"Harbor accepts {accepted[0]}, the mirror {accepted[1]}")
            # A field with no resolved default is required.
            defaults = [
                _in_mirror_classes(HARBOR_DEFAULTS[harbor_name].get(field, _REQUIRED), harbor_name),
                MIRROR_DEFAULTS[mirror.__name__].get(field, _REQUIRED),
            ]
            if (defaults[0] is _REQUIRED) != (defaults[1] is _REQUIRED):
                differences.append("required in one, optional in the other")
            elif defaults[0] != defaults[1]:
                differences.append(f"Harbor's default is {defaults[0]!r}, the mirror's {defaults[1]!r}")
            bounds = [_bounds(theirs), _bounds(mine)]
            if bounds[0] != bounds[1]:
                differences.append(f"Harbor has {bounds[0] or 'no bounds'}, the mirror {bounds[1] or 'no bounds'}")
    return found


DIFFERENCES = _differences()


def test_snapshot_names_its_harbor_revision():
    assert SNAPSHOT["source"] == "https://github.com/harbor-framework/harbor"
    assert SNAPSHOT["version"] and len(SNAPSHOT["commit"]) == 40 and SNAPSHOT["revision"]
    # The snapshot is Harbor's whole task model, with a field named like a schema annotation kept.
    assert "description" in HARBOR_SCHEMA["$defs"]["PackageInfo"]["properties"]
    assert len(DIFFERENCES) > 70


@pytest.mark.parametrize(
    "field",
    [
        pytest.param(field, marks=pytest.mark.xfail(strict=True, reason=KNOWN_GAPS[field][1]))
        if field in KNOWN_GAPS
        else field
        for field in DIFFERENCES
    ],
)
def test_mirror_reads_the_field_as_harbor_does(field):
    assert DIFFERENCES[field] == ACCEPTED_DIFFERENCES.get(field, [])


@pytest.mark.parametrize("field", sorted(KNOWN_GAPS))
def test_a_known_gap_differs_only_as_recorded(field):
    assert DIFFERENCES[field] == KNOWN_GAPS[field][0]


def test_recorded_gaps_and_differences_name_fields_that_exist():
    assert set(KNOWN_GAPS) | set(ACCEPTED_DIFFERENCES) <= set(DIFFERENCES)
    assert not set(KNOWN_GAPS) & set(ACCEPTED_DIFFERENCES)


def test_every_harbor_model_is_mirrored_or_named():
    harbor_models = {name for name, model in HARBOR_SCHEMA["$defs"].items() if "enum" not in model} | {"TaskConfig"}
    assert harbor_models == {name for name, _ in MIRRORED_MODELS} | set(UNMIRRORED_MODELS)
    for name, fields in UNMIRRORED_MODELS.items():
        harbor_fields = sorted(HARBOR_SCHEMA["$defs"][name]["properties"])
        assert {field: _harbor_field(f"{name}.{field}") for field in harbor_fields} == fields, name


@pytest.mark.parametrize(
    ("harbor_name", "mirror"), MIRRORED_MODELS, ids=lambda value: getattr(value, "__name__", value)
)
def test_mirror_model_has_harbors_model_level_rules(harbor_name, mirror):
    """Harbor ignores unknown keys, and so does the mirror: a model that starts to refuse them changes which tasks
    load."""
    harbor, ours = _model_schema(HARBOR_SCHEMA, harbor_name), _model_schema(MIRROR_SCHEMA, mirror.__name__)
    rules = [{key: value for key, value in model.items() if key not in _MODEL_SHAPE_KEYS} for model in (harbor, ours)]
    assert rules[0] == rules[1]


def test_cpus_load_as_a_whole_number_or_a_fraction():
    half = HarborTaskConfig.model_validate({"environment": {"cpus": 0.5}}).environment.cpus
    two = HarborTaskConfig.model_validate({"environment": {"cpus": 2}}).environment.cpus
    assert (half, type(half), two, type(two)) == (0.5, float, 2, int)
    # Harbor's `normalize_cpus`, which the schema does not carry: a whole number written as `2.0` is the integer,
    # so the limit is written out as "2" wherever Harbor writes "2".
    written_as_float = HarborTaskConfig.model_validate({"environment": {"cpus": 2.0}}).environment.cpus
    assert (written_as_float, type(written_as_float)) == (2, int)
    # Not a number, and not a finite one: refused, as Harbor refuses them.
    for refused in ("many", float("inf"), float("nan")):
        with pytest.raises(ValueError, match="cpus"):
            HarborTaskConfig.model_validate({"environment": {"cpus": refused}})


@pytest.mark.xfail(strict=True, reason=KNOWN_GAPS["MCPServerConfig.headers in HarborMCPServer"][1])
def test_mcp_server_headers_are_read():
    data = {"environment": {"mcp_servers": [{"name": "s", "url": "http://s", "headers": {"X-Team": "a"}}]}}
    assert HarborTaskConfig.unknown_keys(data) == []
    assert HarborTaskConfig.model_validate(data).environment.mcp_servers[0].model_dump()["headers"] == {"X-Team": "a"}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True, reason=KNOWN_VENDORED_GAPS[name][2]))
        if name in KNOWN_VENDORED_GAPS
        else name
        for name in sorted(snapshot_script.VENDORED_DEFINITIONS)
    ],
)
def test_vendored_definition_is_harbors(name):
    """``harbor_compat.py`` promises Harbor's bodies unchanged, so that both name the same image for a task."""
    source = Path(harbor_compat.__file__).read_text()
    assert snapshot_script.definition_hash(source, name) == SNAPSHOT["vendored_definitions"][name]


@pytest.mark.parametrize("name", sorted(KNOWN_VENDORED_GAPS))
def test_a_known_vendored_gap_is_between_the_two_recorded_definitions(name):
    local, upstream, _ = KNOWN_VENDORED_GAPS[name]
    assert snapshot_script.definition_hash(Path(harbor_compat.__file__).read_text(), name) == local
    assert SNAPSHOT["vendored_definitions"][name] == upstream


def test_harbor_fields_the_mirror_has_no_field_for_are_as_recorded():
    assert {name: _harbor_field(name) for name in sorted(UPSTREAM_ONLY)} == UPSTREAM_ONLY_FIELDS


def test_task_image_is_named_as_harbor_names_it():
    """Harbor's Docker environment names a task's image ``hb__<environment id>`` through its sanitiser; an image
    either framework built is found by the other only while both compose that name. The snapshot holds every
    expression there that builds a name with that prefix, whole: a suffix or a wrapping call would be a change."""
    assert SNAPSHOT["image_name_expressions"] == ["_sanitize_docker_image_name(f'hb__{self.environment_id}')"]
    assert image_name("0123ABCD", None) == harbor_compat.sanitize_docker_image_name("hb__0123ABCD") == "hb__0123abcd"
