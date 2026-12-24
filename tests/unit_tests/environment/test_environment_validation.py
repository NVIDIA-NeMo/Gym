# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import logging
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from nemo_gym.config.config_types import AlmostServerError, ConfigError, ConfigInterpolationError
from nemo_gym.environment.manifest import EnvironmentManifest, dump_manifest, load_manifest
from nemo_gym.environment.validation import (
    EnvironmentValidationError,
    ResolvedComponent,
    ResolvedComposition,
    _base_name,
    _infer_profile,
    _only_delegates_to_super,
    _only_raises_not_implemented,
    _resolve_manifest_composition,
    _with_component_root,
    resolve_config_servers,
    validate_environment,
)


@pytest.mark.parametrize(
    "name",
    [
        "terminal_bench_4",
        "terminal_bench_science",
        "terminal_bench_science/all_tasks",
        "deepsearchqa",
        "deepsearchqa/long_run",
        "widesearch",
        "widesearch/long_run",
        "fukuyamabench",
        "moldetox",
        "scicodepile",
        "partner_if",
        # Its user simulator's endpoint is a deployment setting, so composition resolves without it.
        "bird_interact/lite/c_interact",
        "bird_interact/lite/a_interact",
        "bird_interact/full/c_interact",
        "bird_interact/full/a_interact",
    ],
)
def test_current_benchmark_manifests_match_runtime_composition(name: str) -> None:
    from nemo_gym.environment.manifest import resolve_manifest_config_path
    from nemo_gym.environment.validation import _mirror_differences

    path = Path(__file__).parents[3] / "benchmarks" / name / "manifest.yaml"
    manifest = load_manifest(path)
    composition = _resolve_manifest_composition(
        resolve_manifest_config_path(path, manifest), dataset_owner=manifest.dataset_owner
    )
    assert _mirror_differences(manifest, composition) == {}


def test_static_wiring_fills_an_auxiliary_models_endpoint_but_no_other_missing_value() -> None:
    from omegaconf import OmegaConf

    from nemo_gym.environment.validation import _StaticWiringParser

    config = OmegaConf.create(
        {
            "user_model_base_url": "???",
            "user_model_api_key": "???",
            "user_model_name": "???",
            "unrelated_setting": "???",
            "user_model": {
                "responses_api_models": {
                    "vllm_model": {
                        "base_url": "${user_model_base_url}",
                        "api_key": "${user_model_api_key}",
                        "model": "${user_model_name}",
                    }
                }
            },
        }
    )

    _StaticWiringParser()._recursively_swap_keys(config)

    assert OmegaConf.to_container(config.user_model, resolve=True) == {
        "responses_api_models": {
            "vllm_model": {
                "base_url": "https://model.invalid/v1",
                "api_key": "static-validation",
                "model": "static-validation",
            }
        }
    }
    assert OmegaConf.is_missing(config, "unrelated_setting")


def test_static_wiring_keeps_a_supplied_model_setting() -> None:
    from omegaconf import OmegaConf

    from nemo_gym.environment.validation import _StaticWiringParser

    config = OmegaConf.create(
        {
            "user_model_base_url": "https://simulator.example/v1",
            "user_model": {"responses_api_models": {"vllm_model": {"base_url": "${user_model_base_url}"}}},
        }
    )

    _StaticWiringParser()._recursively_swap_keys(config)

    assert config.user_model.responses_api_models.vllm_model.base_url == "https://simulator.example/v1"


def test_manifest_resolves_dataset_interpolation_against_its_config(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = _asset(tmp_path)
    config = path.with_name("config.yaml")
    text = config.read_text().replace(
        "jsonl_fpath: environments/demo/data/example.jsonl", "jsonl_fpath: ${fixture_data_path}"
    )
    config.write_text("fixture_data_path: environments/demo/data/example.jsonl\n" + text)
    report = validate_environment(path)
    assert report.datasets[0].rows == 1


@pytest.mark.parametrize("source", ["prepared", "agent"])
def test_benchmark_prompt_ownership_preserves_prepared_rows(tmp_path: Path, source: str) -> None:
    path = _asset(tmp_path, kind="benchmark")
    raw = yaml.safe_load(path.read_text())
    raw["prompt_source"] = source
    raw.pop("standard_prompt_config")
    path.write_text(yaml.safe_dump(raw))
    data = path.parent / "data/example.jsonl"
    original = json.dumps({"responses_create_params": {"input": [{"role": "user", "content": "Already rendered"}]}})
    data.write_text(original + "\n")

    report = validate_environment(path)

    assert report.datasets[0].rows == 1
    assert report.datasets[0].prompt_config is None
    assert data.read_text() == original + "\n"


def test_agent_prompt_is_checked_but_not_applied_to_dataset_rows(tmp_path: Path) -> None:
    path = _asset(tmp_path, kind="benchmark")
    raw = yaml.safe_load(path.read_text())
    raw["prompt_source"] = "agent"
    path.write_text(yaml.safe_dump(raw))
    prompt = path.parent / "prompts/default.yaml"
    prompt.write_text("user: '{runtime_step}'\n")
    (path.parent / "data/example.jsonl").write_text('{"responses_create_params": {"input": []}}\n')
    assert validate_environment(path).datasets[0].rows == 1
    prompt.unlink()
    with pytest.raises(EnvironmentValidationError, match="prompt"):
        validate_environment(path)


def test_prepared_prompt_source_rejects_rows_without_input(tmp_path: Path) -> None:
    path = _asset(tmp_path, kind="benchmark")
    raw = yaml.safe_load(path.read_text())
    raw.update(prompt_source="prepared")
    raw.pop("standard_prompt_config")
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(EnvironmentValidationError, match="prepared.*input"):
        validate_environment(path)


def _benchmark_rows(
    tmp_path: Path,
    rows: list[dict],
    *,
    prompt_source: str = "prepared",
    environment_server: str | None = "single_agent_turn",
) -> Path:
    """A benchmark whose dataset holds ``rows``; taskset ``demo`` routes to an ``environment_server`` server."""
    path = _asset(tmp_path, kind="benchmark")
    if prompt_source != "template":
        raw = yaml.safe_load(path.read_text())
        raw["prompt_source"] = prompt_source
        raw.pop("standard_prompt_config")
        path.write_text(yaml.safe_dump(raw))
    if environment_server is not None:
        config_path = path.with_name("config.yaml")
        config = yaml.safe_load(config_path.read_text())
        config["demo_task_environment_server"] = {
            "environment_servers": {
                environment_server: {
                    "entrypoint": "app.py",
                    "agent_server": {"type": "responses_api_agents", "name": "demo_agent"},
                    "resources_server": {"type": "resources_servers", "name": "demo_resources"},
                }
            }
        }
        config["environment_server_routes"] = {"demo": "demo_task_environment_server"}
        config_path.write_text(yaml.safe_dump(config))
    (path.parent / "data/example.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in rows))
    return path


def _task_row(task_id: str = "1", **task_input: object) -> dict:
    task_input.setdefault("responses_create_params", {"input": [{"role": "user", "content": "What is 1 + 1?"}]})
    task_input.setdefault("task_data", {"expected_answer": "2"})
    return {"task_id": {"taskset": "demo", "task_id": task_id}, "task_input": task_input}


@pytest.mark.parametrize("environment_server", ["single_agent_turn", "single_agent_turn_legacy"])
def test_prepared_materialized_task_rows_are_valid_rollout_inputs(tmp_path: Path, environment_server: str) -> None:
    path = _benchmark_rows(tmp_path, [_task_row("1"), _task_row("2")], environment_server=environment_server)

    report = validate_environment(path)

    assert report.datasets[0].rows == 2


@pytest.mark.parametrize("prompt_source", ["prepared", "agent"])
@pytest.mark.parametrize("environment_server", ["swe_together", None])
def test_tasks_of_another_environment_server_are_checked_as_task_envelopes(
    tmp_path: Path, prompt_source: str, environment_server: str | None
) -> None:
    # As swe_together's prepare writes them: the server builds the request, so the task input holds task_data only.
    row = {"task_id": {"taskset": "demo", "task_id": "1"}, "task_input": {"task_data": {"instance_id": "1"}}}
    path = _benchmark_rows(tmp_path, [row], prompt_source=prompt_source, environment_server=environment_server)

    report = validate_environment(path)

    assert report.datasets[0].rows == 1


@pytest.mark.parametrize("environment_server", ["single_agent_turn", "swe_together", None])
@pytest.mark.parametrize(
    ("row", "location"),
    [
        ({"task_id": {"taskset": "demo"}, "task_input": {"task_data": {}}}, "task_id.task_id"),
        ({"task_id": {"taskset": "demo", "task_id": "2"}, "task_input": "not an object"}, "task_input"),
    ],
)
def test_a_broken_task_envelope_fails_whatever_server_its_taskset_routes_to(
    tmp_path: Path, environment_server: str | None, row: dict, location: str
) -> None:
    path = _benchmark_rows(tmp_path, [_task_row(), row], prompt_source="agent", environment_server=environment_server)

    with pytest.raises(
        EnvironmentValidationError, match=rf"^Dataset 'example' row 2 is not a valid task at {location}:"
    ):
        validate_environment(path)


def test_prepared_materialized_task_row_without_input_names_the_dataset_and_row(tmp_path: Path) -> None:
    path = _benchmark_rows(tmp_path, [_task_row("1"), _task_row("2", responses_create_params={"input": []})])

    with pytest.raises(EnvironmentValidationError) as raised:
        validate_environment(path)

    assert str(raised.value) == (
        "Benchmark dataset 'example' row 2 declares prepared prompts but has no task_input.responses_create_params.input."
    )


@pytest.mark.parametrize(
    ("row", "location"),
    [
        ({"task_id": {"taskset": "demo"}, "task_input": _task_row()["task_input"]}, "task_id.task_id"),
        (_task_row(task_data="not an object"), "task_input.task_data"),
        (
            _task_row(responses_create_params={"input": "Hi", "temperature": "warm"}),
            "task_input.responses_create_params",
        ),
    ],
)
def test_materialized_task_rows_are_checked_as_the_environment_server_reads_them(
    tmp_path: Path, row: dict, location: str
) -> None:
    path = _benchmark_rows(tmp_path, [_task_row(), row], prompt_source="agent")

    with pytest.raises(
        EnvironmentValidationError, match=rf"^Dataset 'example' row 2 is not a valid task at {location}"
    ):
        validate_environment(path)


def _prepared_row(**fields: object) -> dict:
    return {"responses_create_params": {"input": [{"role": "user", "content": "What is 1 + 1?"}]}, **fields}


@pytest.mark.parametrize("id_field", ["task_id", "problem_id", "instance_id"])
def test_benchmark_rows_with_their_own_task_id_are_not_reported(tmp_path: Path, id_field: str) -> None:
    path = _benchmark_rows(
        tmp_path, [_prepared_row(**{id_field: "a"}), _prepared_row(**{id_field: 7})], environment_server=None
    )

    report = validate_environment(path)

    assert report.datasets[0].rows_without_task_id == 0
    assert report.warnings == ()


def test_benchmark_rows_without_a_task_id_are_reported_as_a_warning(tmp_path: Path) -> None:
    # An id inside verifier_metadata or under another name is not the row's own id, as `gym eval plan` reads it.
    rows = [
        _prepared_row(task_id="a"),
        _prepared_row(verifier_metadata={"task_id": "b"}),
        _prepared_row(id="c"),
        _prepared_row(task_id=None),
    ]
    path = _benchmark_rows(tmp_path, rows, environment_server=None)

    report = validate_environment(path)

    assert report.datasets[0].rows == 4
    assert report.datasets[0].rows_without_task_id == 3
    assert report.warnings == (
        "Benchmark dataset 'example': 3 of 4 rows have no task id (none of ['task_id', 'problem_id', 'instance_id']), "
        "so `gym eval plan` and `plan_benchmark` refuse them. Write a `task_id` in prepare.py that does not depend on "
        "row order: the source's own id, or else the row's position in the pinned source.",
    )


def test_template_benchmark_rows_are_checked_for_a_task_id_before_the_template_applies(tmp_path: Path) -> None:
    path = _asset(tmp_path, kind="benchmark")

    assert validate_environment(path).datasets[0].rows_without_task_id == 1

    (path.parent / "data/example.jsonl").write_text(
        json.dumps({"task_id": "0", "question": "What is 1 + 1?", "expected_answer": "2"}) + "\n"
    )

    assert validate_environment(path).warnings == ()


def test_materialized_benchmark_rows_are_not_reported_for_a_task_id(tmp_path: Path) -> None:
    path = _benchmark_rows(tmp_path, [_task_row("1"), _task_row("2")])

    report = validate_environment(path)

    assert report.datasets[0].rows_without_task_id == 0
    assert report.warnings == ()


def test_example_dataset_rows_are_not_checked_for_a_task_id(tmp_path: Path) -> None:
    # An environment's example rows feed no plan, so only benchmark datasets are checked.
    report = validate_environment(_asset(tmp_path))

    assert report.datasets[0].type == "example"
    assert report.datasets[0].rows_without_task_id == 0
    assert report.warnings == ()


def test_prompt_templates_are_refused_for_materialized_task_rows(tmp_path: Path) -> None:
    path = _benchmark_rows(tmp_path, [_task_row()], prompt_source="template")

    with pytest.raises(EnvironmentValidationError) as raised:
        validate_environment(path)

    assert str(raised.value) == (
        "Benchmark dataset 'example' row 1 is a materialized task, and prompt templates are not supported for "
        "materialized task rows."
    )


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            {"responses_create_params": {"input": []}},
            "Benchmark dataset 'example' row 1 declares prepared prompts but has no responses_create_params.input.",
        ),
        (
            {"responses_create_params": {"input": "Hi", "temperature": "warm"}},
            "Dataset 'example' row 1 is not a valid rollout input at responses_create_params.temperature: "
            "Input should be a valid number, unable to parse string as a number",
        ),
    ],
)
def test_flat_rows_keep_their_checks_and_messages(tmp_path: Path, row: dict, message: str) -> None:
    path = _benchmark_rows(tmp_path, [row])

    with pytest.raises(EnvironmentValidationError) as raised:
        validate_environment(path)

    assert str(raised.value) == message


def test_manifest_selects_named_config_and_dataset_owner(tmp_path: Path) -> None:
    path = _asset(tmp_path, kind="benchmark")
    config = path.with_name("config.yaml")
    config.rename(path.with_name("variant.yaml"))
    selected_config = path.with_name("variant.yaml")
    raw_config = yaml.safe_load(selected_config.read_text())
    raw_config["other_agent"] = raw_config["demo_agent"]
    raw_config["other_environment_server"] = {
        "environment_servers": {
            "legacy_agent": {
                "entrypoint": "app.py",
                "agent_server": {"type": "responses_api_agents", "name": "other_agent"},
            }
        }
    }
    selected_config.write_text(yaml.safe_dump(raw_config))
    raw = yaml.safe_load(path.read_text())
    raw.update(config_path="variant.yaml", dataset_owner="demo_agent")
    path.write_text(yaml.safe_dump(raw))

    report = validate_environment(path)

    assert report.config_path == str(selected_config)
    assert next(c.name for c in report.components if c.role == "agent_server") == "demo_agent"
    with pytest.raises(EnvironmentValidationError, match="exactly one"):
        _resolve_manifest_composition(selected_config)
    with pytest.raises(EnvironmentValidationError, match="dataset_owner"):
        _resolve_manifest_composition(selected_config, dataset_owner="missing")


def test_resolve_config_servers_reads_the_wiring_of_a_config(tmp_path: Path) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")

    assert resolve_config_servers(config_path) == ("demo", "simple_agent")


@pytest.mark.parametrize("route", ["agent", "taskset", "legacy"])
@pytest.mark.parametrize("agent_resources", [None, "other_resources"])
def test_resolve_config_servers_uses_selected_environment_resources(
    tmp_path: Path, route: str, agent_resources: str | None
) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    agent = config["demo_agent"]["responses_api_agents"]["simple_agent"]
    agent.pop("resources_server")
    if agent_resources:
        agent["resources_server"] = {"type": "resources_servers", "name": agent_resources}
    config["other_resources"] = {"resources_servers": {"other": {"entrypoint": "app.py", "domain": "math"}}}
    environment = {
        "entrypoint": "app.py",
        "agent_server": {"type": "responses_api_agents", "name": "demo_agent"},
        "resources_server": {"type": "resources_servers", "name": "demo_resources"},
    }
    implementation = "single_agent_turn" if route == "taskset" else "single_agent_turn_legacy"
    config["demo_environment_server"] = {"environment_servers": {implementation: environment}}
    if route != "agent":
        # A second environment fronts the same agent, so only the explicit route identifies the binding.
        config["a_decoy_environment_server"] = {
            "environment_servers": {
                implementation: environment
                | {"resources_server": {"type": "resources_servers", "name": "other_resources"}}
            }
        }
    if route == "taskset":
        agent["datasets"][0]["taskset"] = "demo:test"
        config["environment_server_routes"] = {"demo:test": "demo_environment_server"}
        # A materialized taskset takes precedence even over the flat-row route.
        config.update(environment_routing_mode="legacy", environment_server_name="a_decoy_environment_server")
    elif route == "legacy":
        config.update(environment_routing_mode="legacy", environment_server_name="demo_environment_server")
    config_path.write_text(yaml.safe_dump(config))

    assert resolve_config_servers(config_path) == ("demo", "simple_agent")
    # Catalog correction must not silently change the manifest's existing composition contract.
    assert _resolve_manifest_composition(config_path).resources_server == ("other" if agent_resources else None)


@pytest.mark.parametrize("second_resources", ["demo_resources", "other_resources"])
def test_resolve_config_servers_checks_every_taskset_binding(tmp_path: Path, second_resources: str) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    agent = config["demo_agent"]["responses_api_agents"]["simple_agent"]
    dataset = agent["datasets"][0]
    agent["datasets"] = [dict(dataset, name=taskset, taskset=taskset) for taskset in ("demo:first", "demo:second")]
    config["other_resources"] = {"resources_servers": {"other": {"entrypoint": "app.py", "domain": "math"}}}
    for name, resources in (("demo_environment_server", "demo_resources"), ("second_environment", second_resources)):
        config[name] = {
            "environment_servers": {
                "single_agent_turn": {
                    "entrypoint": "app.py",
                    "agent_server": {"type": "responses_api_agents", "name": "demo_agent"},
                    "resources_server": {"type": "resources_servers", "name": resources},
                }
            }
        }
    config["environment_server_routes"] = {
        "demo:first": "demo_environment_server",
        "demo:second": "second_environment",
    }
    config_path.write_text(yaml.safe_dump(config))

    expected = "demo" if second_resources == "demo_resources" else None
    assert resolve_config_servers(config_path) == (expected, "simple_agent")


@pytest.mark.parametrize("route", [None, "other_environment", "missing", "demo_resources"])
def test_resolve_config_servers_rejects_routes_that_do_not_front_the_selected_agent(
    tmp_path: Path, route: str | None
) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    other_agent = deepcopy(config["demo_agent"])
    other_agent["responses_api_agents"]["simple_agent"].pop("datasets")
    config["other_agent"] = other_agent
    config["other_resources"] = {"resources_servers": {"other": {"entrypoint": "app.py", "domain": "math"}}}
    config["other_environment"] = {
        "environment_servers": {
            "single_agent_turn_legacy": {
                "entrypoint": "app.py",
                "agent_server": {"type": "responses_api_agents", "name": "other_agent"},
                "resources_server": {"type": "resources_servers", "name": "other_resources"},
            }
        }
    }
    if route is not None:
        config.update(environment_routing_mode="legacy", environment_server_name=route)
    config_path.write_text(yaml.safe_dump(config))

    # An unrelated environment does not make the agent's implicit route ambiguous, but cannot be its explicit route.
    expected = "demo" if route is None else None
    assert resolve_config_servers(config_path) == (expected, "simple_agent")


@pytest.mark.parametrize("include_taskset", [False, True])
def test_resolve_config_servers_keeps_resources_unknown_for_unroutable_flat_datasets(
    tmp_path: Path, include_taskset: bool
) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    config["environment_routing_mode"] = "taskset"
    if include_taskset:
        datasets = config["demo_agent"]["responses_api_agents"]["simple_agent"]["datasets"]
        datasets.insert(0, dict(datasets[0], name="routed", taskset="demo:test"))
        config["environment_server_routes"] = {"demo:test": "demo_environment_server"}
    config_path.write_text(yaml.safe_dump(config))

    # A successful first route must not hide the next dataset's missing route or permit the raw-name fallback.
    assert resolve_config_servers(config_path) == (None, "simple_agent")


def test_resolve_config_servers_does_not_guess_between_environment_routes(tmp_path: Path) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    config["second_environment"] = config["demo_environment_server"]
    config_path.write_text(yaml.safe_dump(config))

    # Both relays front the same agent and even share its resource binding, but flat-row routing is ambiguous.
    assert resolve_config_servers(config_path) == (None, "simple_agent")


def test_resolve_config_servers_keeps_self_contained_agent_without_resources(tmp_path: Path) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    del config["demo_agent"]["responses_api_agents"]["simple_agent"]["resources_server"]
    config_path.write_text(yaml.safe_dump(config))

    # The unrelated resources block in the file must not become the self-contained agent's binding.
    assert resolve_config_servers(config_path) == (None, "simple_agent")


def test_resolve_config_servers_is_unknown_when_the_config_needs_run_time_servers(tmp_path: Path) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    # A judge model server that only a run defines, as in environments/abstention.
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "      grading_mode: exact\n",
            "      grading_mode: exact\n"
            "      judge_model_server:\n"
            "        type: responses_api_models\n"
            "        name: judge_model\n",
        ),
        encoding="utf-8",
    )

    assert resolve_config_servers(config_path) is None


def test_resolve_config_servers_does_not_apply_manifest_dataset_rules(tmp_path: Path) -> None:
    config_path = _asset(tmp_path, kind="benchmark").with_name("config.yaml")
    # A benchmark whose data already exists may omit prepare_script; only a manifest requires it.
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("        prepare_script: benchmarks/demo/prepare.py\n", ""),
        encoding="utf-8",
    )

    assert resolve_config_servers(config_path) == ("demo", "simple_agent")
    with pytest.raises(ValidationError):
        _resolve_manifest_composition(config_path)


@pytest.mark.parametrize(
    "text",
    [b"demo: ${unclosed\n", b"- a list\n- not a mapping\n", b"\xff\xfe not utf-8\n"],
    ids=["interpolation-syntax", "top-level-list", "not-utf-8"],
)
def test_resolve_config_servers_is_unknown_for_a_malformed_config(tmp_path: Path, text: bytes) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_bytes(text)

    assert resolve_config_servers(config_path) is None


@pytest.mark.parametrize(
    ("field_path", "value"),
    [
        (("config_paths",), 1),
        (("demo_agent", "responses_api_agents", "simple_agent", "_inherit_from"), 1),
        (("demo_resources", "resources_servers", "demo"), "not a mapping"),
    ],
    ids=["config-paths-not-a-list", "inherit-from-not-a-path", "server-block-not-a-mapping"],
)
def test_resolve_config_servers_is_unknown_for_a_field_of_the_wrong_type(
    tmp_path: Path, field_path: tuple[str, ...], value: object
) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parent = config
    for key in field_path[:-1]:
        parent = parent[key]
    parent[field_path[-1]] = value
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert resolve_config_servers(config_path) is None


@pytest.mark.parametrize(
    ("case", "error_type"),
    [("policy_model_port", StopIteration), ("unknown_home", RuntimeError), ("recursive_alias", ConfigError)],
)
def test_resolve_config_servers_logs_unresolvable_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    error_type: type[Exception],
) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    if case == "policy_model_port":
        config["policy_model"] = {"port": 12345}
    elif case == "unknown_home":
        config["results_dir"] = "~nemo_gym_missing_user/out"
        original_expanduser = Path.expanduser

        def expanduser(path: Path) -> Path:
            # Exercise the parser's home expansion without depending on the machine's user directory service.
            if str(path) == config["results_dir"]:
                raise RuntimeError("Could not determine home directory.")
            return original_expanduser(path)

        monkeypatch.setattr(Path, "expanduser", expanduser)
    else:
        config["recursive"] = config
    config_path.write_text(yaml.safe_dump(config))

    with caplog.at_level(logging.DEBUG, logger="nemo_gym.environment.validation"):
        assert resolve_config_servers(config_path) is None
    [record] = [record for record in caplog.records if record.name == "nemo_gym.environment.validation"]
    assert record.levelno == logging.DEBUG
    assert str(config_path) in record.getMessage()
    assert record.exc_info is not None and record.exc_info[0] is error_type
    # Only best-effort catalog lookup catches these failures; manifest composition stays strict.
    with pytest.raises(error_type):
        _resolve_manifest_composition(config_path)


@pytest.mark.parametrize("error_on_almost_servers", [True, False])
def test_resolve_config_servers_rejects_unreferenced_almost_servers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], error_on_almost_servers: bool
) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    config["unreferenced_resources"] = {
        "resources_servers": {"other": {"entrypoint": "app.py", "domain": "not_a_domain"}}
    }
    config["error_on_almost_servers"] = error_on_almost_servers
    config_path.write_text(yaml.safe_dump(config))

    assert resolve_config_servers(config_path) is None
    assert capsys.readouterr() == ("", "")


def test_resolve_config_servers_prints_nothing_for_a_server_block_that_fails_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _asset(tmp_path).with_name("config.yaml")
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("domain: math", "domain: not_a_domain"), encoding="utf-8"
    )

    assert resolve_config_servers(config_path) is None
    assert capsys.readouterr() == ("", "")
    # Validating the config still reports the block.
    with pytest.raises(AlmostServerError):
        _resolve_manifest_composition(config_path)
    assert "Almost-Server Detected: 'demo_resources'" in capsys.readouterr().err


def test_manifest_accepts_external_agent_without_resources(tmp_path: Path) -> None:
    path = _asset(tmp_path, kind="benchmark", profile="external-agent-loop")
    raw = yaml.safe_load(path.read_text())
    raw.update(resources_server=None, grading_mode=None, model_server="policy_model")
    path.write_text(yaml.safe_dump(raw))
    config = yaml.safe_load(path.with_name("config.yaml").read_text())
    del config["demo_resources"]
    del config["demo_agent"]["responses_api_agents"]["simple_agent"]["resources_server"]
    path.with_name("config.yaml").write_text(yaml.safe_dump(config))
    report = validate_environment(path)
    assert all(c.role != "resources_server" for c in report.components)


@pytest.mark.parametrize("tasksets", [["demo:test"], ["demo:test", "demo:other"], ["demo:test", None]])
def test_manifest_resolves_taskset_datasets_through_environment(tmp_path: Path, tasksets: list[str | None]) -> None:
    path = _asset(tmp_path)
    config_path = path.with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    agent = config["demo_agent"]["responses_api_agents"]["simple_agent"]
    (dataset,) = agent.pop("datasets")
    config["demo_resources"]["resources_servers"]["demo"]["datasets"] = [
        dict(dataset, name=f"dataset-{index}", taskset=taskset) for index, taskset in enumerate(tasksets)
    ]
    if None not in tasksets:
        del agent["resources_server"]
    config["demo_environment_server"] = {
        "environment_servers": {
            "single_agent_turn": {
                "entrypoint": "app.py",
                "agent_server": {"type": "responses_api_agents", "name": "demo_agent"},
                "resources_server": {"type": "resources_servers", "name": "demo_resources"},
            }
        }
    }
    config["environment_server_routes"] = {taskset: "demo_environment_server" for taskset in tasksets if taskset}
    config_path.write_text(yaml.safe_dump(config))

    report = validate_environment(path, sync=True)
    assert next(c.name for c in report.components if c.role == "agent_server") == "demo_agent"
    assert len(report.datasets) == len(tasksets)
    assert resolve_config_servers(config_path) == ("demo", "simple_agent")

    # Every declared taskset's route must be checked, even if another route already resolved.
    config["environment_server_routes"]["demo:test"] = "demo_agent"
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(EnvironmentValidationError, match="route 'demo_agent' must name an Environment Server"):
        validate_environment(path)


def test_manifest_resolves_an_unrouted_taskset_like_a_flat_dataset(tmp_path: Path) -> None:
    # Without a route, a taskset only names the tasks: the dataset resolves through the agent that binds its resources
    # server, as a dataset without a taskset does.
    path = _asset(tmp_path)
    config_path = path.with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    agent = config["demo_agent"]["responses_api_agents"]["simple_agent"]
    (dataset,) = agent.pop("datasets")
    config["demo_resources"]["resources_servers"]["demo"]["datasets"] = [dict(dataset, taskset="demo")]
    config_path.write_text(yaml.safe_dump(config))

    report = validate_environment(path, sync=True)

    assert next(c.name for c in report.components if c.role == "agent_server") == "demo_agent"
    assert resolve_config_servers(config_path) == ("demo", "simple_agent")


def _manifest(*, kind: str = "environment", profile: str = "custom-gym-verifier") -> dict:
    root = f"{'benchmarks' if kind == 'benchmark' else 'environments'}/demo"
    dataset = {
        "name": "example",
        "type": "benchmark" if kind == "benchmark" else "example",
        "jsonl_fpath": f"{root}/data/example.jsonl",
        "num_repeats": 1,
    }
    manifest = {
        "name": "demo",
        "version": "1.0.0",
        "kind": kind,
        "integration_profile": profile,
        "domain": "math",
        "description": "A small exact-match evaluation.",
        "modality": ["text"],
        "licensing": "Apache-2.0",
        "authors": ["contributor"],
        "reward": {"range": [0, 1], "higher_is_better": True},
        "determinism": "seeded",
        "resources_server": "demo",
        "agent_server": "simple_agent",
        "datasets": [dataset],
        "grading_mode": "exact",
    }
    if profile in {"custom-gym-verifier", "custom-gym-agent-loop"}:
        manifest["model_server"] = "policy_model"
    if kind == "benchmark":
        dataset["prepare_script"] = f"{root}/prepare.py"
        manifest.update(canonical_split="test", standard_prompt_config=f"{root}/prompts/default.yaml")
    if profile == "external-rollout-driver":
        manifest["rollout_driver"] = "environments.demo.rollout_driver:run_rollout_collection"
    return manifest


def test_ast_helpers_and_config_outside_catalog(tmp_path: Path) -> None:
    tree = ast.parse(
        "class Agent(pkg.SimpleAgent):\n"
        "    async def responses(self):\n"
        "        'unavailable'\n"
        "        raise NotImplementedError()\n"
        "    async def run(self):\n"
        "        'fallback'\n"
        "        return await super().run()\n"
    )
    server = tree.body[0]
    assert isinstance(server, ast.ClassDef)
    responses, run = server.body

    assert _base_name(server.bases[0]) == "SimpleAgent"
    assert _only_raises_not_implemented(responses)
    assert _only_delegates_to_super(run)
    with _with_component_root(tmp_path / "config.yaml"):
        pass


def _config(*, kind: str = "environment", profile: str = "custom-gym-verifier") -> str:
    root = f"{'benchmarks' if kind == 'benchmark' else 'environments'}/demo"
    dataset = f"""      - name: example
        type: {"benchmark" if kind == "benchmark" else "example"}
        jsonl_fpath: {root}/data/example.jsonl
"""
    if kind == "benchmark":
        dataset += f"        prepare_script: {root}/prepare.py\n"
    model_server = (
        ""
        if profile == "external-rollout-driver"
        else """      model_server:
        type: responses_api_models
        name: policy_model
"""
    )
    rollout_driver = (
        "rollout_collection_driver: environments.demo.rollout_driver:run_rollout_collection\n"
        if profile == "external-rollout-driver"
        else ""
    )
    return f"""demo_resources:
  resources_servers:
    demo:
      entrypoint: app.py
      domain: math
      grading_mode: exact
demo_agent:
  responses_api_agents:
    simple_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: demo_resources
{model_server.rstrip()}
      datasets:
{dataset.rstrip()}
demo_environment_server:
  environment_servers:
    legacy_agent:
      entrypoint: app.py
      agent_server:
        type: responses_api_agents
        name: demo_agent
{rollout_driver}"""


def _asset(tmp_path: Path, *, kind: str = "environment", profile: str = "custom-gym-verifier") -> Path:
    directory = tmp_path / ("benchmarks" if kind == "benchmark" else "environments") / "demo"
    (directory / "data").mkdir(parents=True)
    manifest_path = directory / "manifest.yaml"
    manifest_path.write_text(dump_manifest(_manifest(kind=kind, profile=profile)), encoding="utf-8")
    (directory / "config.yaml").write_text(_config(kind=kind, profile=profile), encoding="utf-8")

    if kind == "benchmark":
        row = {"question": "What is 1 + 1?", "expected_answer": "2"}
        (directory / "prompts").mkdir()
        (directory / "prompts/default.yaml").write_text("user: '{question}'\n", encoding="utf-8")
        (directory / "prepare.py").write_text(
            "from pathlib import Path\n\ndef prepare(output: Path) -> Path:\n    return output\n",
            encoding="utf-8",
        )
    else:
        row = {"responses_create_params": {"input": "What is 1 + 1?"}, "expected_answer": "2"}
    (directory / "data/example.jsonl").write_text(f"{json.dumps(row)}\n", encoding="utf-8")

    if profile == "external-rollout-driver":
        (directory / "rollout_driver.py").write_text(
            "def run_rollout_collection():\n    pass\n",
            encoding="utf-8",
        )
    return manifest_path


def _replace_manifest(path: Path, **changes: object) -> EnvironmentManifest:
    manifest = load_manifest(path)
    updated = manifest.model_copy(update=changes)
    path.write_text(dump_manifest(updated), encoding="utf-8")
    return manifest


def _custom_agent_asset(tmp_path: Path, *, profile: str, source: str) -> Path:
    manifest_path = _asset(tmp_path, profile=profile)
    changes: dict[str, object] = {"agent_server": "custom_agent"}
    if profile == "external-agent-loop":
        changes["model_server"] = "policy_model"
    _replace_manifest(manifest_path, **changes)

    config_path = manifest_path.with_name("config.yaml")
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("    simple_agent:\n", "    custom_agent:\n"),
        encoding="utf-8",
    )
    agent_dir = tmp_path / "responses_api_agents/custom_agent"
    agent_dir.mkdir(parents=True)
    (agent_dir / "app.py").write_text(source, encoding="utf-8")
    return manifest_path


def test_reports_resolved_composition_and_declared_profile(tmp_path: Path) -> None:
    report = validate_environment(_asset(tmp_path))

    assert report.name == "demo"
    assert report.declared_profile == "custom-gym-verifier"
    assert report.inferred_profile == "custom-gym-verifier"
    assert report.profile_evidence == "selected agent implementation is simple_agent"
    assert report.warnings == ()
    assert "integration_profile" not in report.to_dict()
    assert report.datasets[0].rows == 1
    assert report.grading_mode == "exact"
    assert report.rollout_driver is None
    assert [(item.role, item.implementation) for item in report.components] == [
        ("resources_server", "demo"),
        ("agent_server", "simple_agent"),
        ("model_server", "runtime-selected"),
    ]
    assert report.components[0].entrypoint == "app.py"


@pytest.mark.parametrize(
    ("profile", "responses_body", "evidence"),
    [
        (
            "custom-gym-agent-loop",
            "return None",
            "agent overrides responses() with measured behavior",
        ),
        (
            "external-agent-loop",
            "raise NotImplementedError",
            "agent responses() raises NotImplementedError",
        ),
    ],
)
def test_infers_custom_agent_profile_from_entrypoint_ast(
    tmp_path: Path,
    profile: str,
    responses_body: str,
    evidence: str,
) -> None:
    manifest_path = _custom_agent_asset(
        tmp_path,
        profile=profile,
        source=(
            "raise RuntimeError('must not import')\n\n"
            "class CustomAgent:\n"
            "    async def responses(self):\n"
            f"        {responses_body}\n\n"
            "    async def run(self):\n"
            "        pass\n\n"
            "CustomAgent.run_webserver()\n"
        ),
    )

    report = validate_environment(manifest_path)

    assert report.inferred_profile == profile
    assert report.profile_evidence == evidence
    assert report.warnings == ()


@pytest.mark.parametrize(
    ("implementation", "profile"),
    [
        ("browsecomp_agent", "custom-gym-agent-loop"),
        ("harbor_agent", "external-agent-loop"),
        ("labbench2_vlm_agent", "custom-gym-verifier"),
    ],
)
def test_infers_representative_builtin_agent_profiles(implementation: str, profile: str) -> None:
    component = ResolvedComponent(
        role="agent_server",
        name=implementation,
        implementation=implementation,
        boundary="responses_api_agents",
        entrypoint=str(Path(__file__).parents[3] / "responses_api_agents" / implementation / "app.py"),
    )
    composition = ResolvedComposition(
        resources_server=None,
        agent_server=implementation,
        model_server=None,
        datasets=(),
        rollout_driver=None,
        grading_mode=None,
        components=(component,),
    )

    assert _infer_profile(composition)[0] == profile


def test_profile_mismatch_is_reported_as_a_warning(tmp_path: Path) -> None:
    manifest_path = _custom_agent_asset(
        tmp_path,
        profile="custom-gym-verifier",
        source=("class CustomAgent:\n    async def responses(self):\n        pass\n\nCustomAgent.run_webserver()\n"),
    )

    report = validate_environment(manifest_path)

    assert report.inferred_profile == "custom-gym-agent-loop"
    assert report.warnings == (
        "Declared integration_profile 'custom-gym-verifier' does not match inferred profile 'custom-gym-agent-loop' "
        "(agent overrides responses() with measured behavior).",
    )


def test_modality_written_as_text_validates_and_asks_for_the_list(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path)
    _replace_manifest(manifest_path, modality="vision")

    report = validate_environment(manifest_path)

    assert report.warnings == (
        f"{manifest_path.resolve()}: modality 'vision' is text; write the list [text, image] instead. Gym reads the "
        "text form until 0.9.0.",
    )


def test_inconclusive_profile_is_unknown_and_warns(tmp_path: Path) -> None:
    manifest_path = _custom_agent_asset(
        tmp_path,
        profile="custom-gym-agent-loop",
        source="class CustomAgent:\n    pass\n\nCustomAgent.run_webserver()\n",
    )

    report = validate_environment(manifest_path)

    assert report.inferred_profile == "unknown"
    assert report.profile_evidence == "agent server does not declare an inspectable responses() behavior"
    assert report.warnings == (
        "Could not infer integration_profile (agent server does not declare an inspectable responses() behavior); "
        "declared profile is 'custom-gym-agent-loop'.",
    )


def test_conditionally_external_agent_profile_is_unknown(tmp_path: Path) -> None:
    manifest_path = _custom_agent_asset(
        tmp_path,
        profile="custom-gym-agent-loop",
        source=(
            "class CustomAgent:\n"
            "    async def responses(self):\n"
            "        if self.external:\n"
            "            raise NotImplementedError\n"
            "        return None\n\n"
            "CustomAgent.run_webserver()\n"
        ),
    )

    report = validate_environment(manifest_path)

    assert report.inferred_profile == "unknown"
    assert report.profile_evidence == "agent responses() behavior depends on runtime configuration"


def test_multiple_dataset_agents_are_actionable(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path)
    config_path = manifest_path.with_name("config.yaml")
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + """
second_demo_agent:
  responses_api_agents:
    simple_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: demo_resources
      model_server:
        type: responses_api_models
        name: policy_model
      datasets:
      - name: duplicate
        type: example
        jsonl_fpath: environments/demo/data/example.jsonl
second_demo_environment_server:
  environment_servers:
    legacy_agent:
      entrypoint: app.py
      agent_server:
        type: responses_api_agents
        name: second_demo_agent
""",
        encoding="utf-8",
    )

    with pytest.raises(
        EnvironmentValidationError,
        match=r"exactly one dataset-bearing agent instance.*demo_agent \(simple_agent\).*second_demo_agent",
    ):
        validate_environment(manifest_path)


def test_benchmark_uses_root_prompt_without_executing_prepare(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path, kind="benchmark")
    prepare_path = manifest_path.parent / "prepare.py"
    prepare_path.write_text(
        "from pathlib import Path\n\ndef prepare(source: Path) -> Path:\n    raise RuntimeError('must not execute')\n",
        encoding="utf-8",
    )

    report = validate_environment(manifest_path)

    assert report.datasets[0].type == "benchmark"
    assert report.datasets[0].prompt_config.endswith("prompts/default.yaml")


def test_unresolved_interpolation_is_reported_cleanly_not_as_a_traceback(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path)
    config_path = manifest_path.with_name("config.yaml")
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "jsonl_fpath: environments/demo/data/example.jsonl",
            "jsonl_fpath: environments/demo/data/example.jsonl\n      num_repeats: ${undefined_key}",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigInterpolationError, match="undefined_key"):
        validate_environment(manifest_path)


def test_malformed_benchmark_prompt_is_an_actionable_validation_error(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path, kind="benchmark")
    manifest_path.parent.joinpath("prompts/default.yaml").write_text("user: [broken\n", encoding="utf-8")

    with pytest.raises(EnvironmentValidationError, match="Could not materialize benchmark dataset"):
        validate_environment(manifest_path)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("async def prepare() -> Path:\n    pass\n", "synchronous prepare"),
        ("def prepare(\n", "Could not parse dataset prepare script"),
    ],
)
def test_prepare_contract_is_checked_statically(source: str, message: str, tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path, kind="benchmark")
    manifest_path.parent.joinpath("prepare.py").write_text(source, encoding="utf-8")

    with pytest.raises(EnvironmentValidationError, match=message):
        validate_environment(manifest_path)


def test_prepare_annotations_are_not_a_runtime_requirement(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path, kind="benchmark")
    manifest_path.parent.joinpath("prepare.py").write_text("def prepare():\n    return 'output'\n", encoding="utf-8")

    validate_environment(manifest_path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "other"}, "identity"),
        ({"kind": "benchmark", "canonical_split": "test", "standard_prompt_config": "prompt.yaml"}, "kind"),
    ],
)
def test_manifest_identity_matches_its_catalog_path(changes: dict, message: str, tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path)
    raw = load_manifest(manifest_path).model_dump(mode="json", exclude_none=True)
    raw.update(changes)
    if changes.get("kind") == "benchmark":
        raw["datasets"][0].update(type="benchmark", prepare_script="prepare.py")
    manifest_path.write_text(dump_manifest(raw), encoding="utf-8")

    with pytest.raises(EnvironmentValidationError, match=message):
        validate_environment(manifest_path)


@pytest.mark.parametrize(("kind", "other_tree"), [("environment", "benchmarks"), ("benchmark", "environments")])
def test_a_name_the_other_catalog_tree_has_is_refused(kind: str, other_tree: str, tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path, kind=kind)
    validate_environment(manifest_path)
    # A folder without a manifest takes the name too: its config is listed under its folder path.
    (tmp_path / other_tree / "demo").mkdir(parents=True)
    (tmp_path / other_tree / "demo" / "config.yaml").write_text("{}\n", encoding="utf-8")

    with pytest.raises(EnvironmentValidationError, match=f"also used by .*{other_tree}/demo\\. A top-level folder"):
        validate_environment(manifest_path)


def test_a_nested_name_whose_top_level_folder_the_other_tree_has_is_refused(tmp_path: Path) -> None:
    config_manifest_path = _asset(tmp_path)
    nested_manifest_path = tmp_path / "environments/acme/demo/manifest.yaml"
    nested_manifest_path.parent.mkdir(parents=True)
    manifest = load_manifest(config_manifest_path).model_copy(update={"name": "acme/demo"})
    nested_manifest_path.write_text(dump_manifest(manifest), encoding="utf-8")
    (tmp_path / "benchmarks/acme/other").mkdir(parents=True)

    with pytest.raises(EnvironmentValidationError, match="Name 'acme/demo' is also used by .*benchmarks/acme\\."):
        validate_environment(nested_manifest_path, config_manifest_path.with_name("config.yaml"))


def test_slash_qualified_name_matches_nested_catalog_path(tmp_path: Path) -> None:
    config_manifest_path = _asset(tmp_path)
    nested_manifest_path = tmp_path / "environments/acme/demo/manifest.yaml"
    nested_manifest_path.parent.mkdir(parents=True)
    manifest = load_manifest(config_manifest_path).model_copy(update={"name": "acme/demo"})
    nested_manifest_path.write_text(dump_manifest(manifest), encoding="utf-8")

    report = validate_environment(nested_manifest_path, config_manifest_path.with_name("config.yaml"))

    assert report.name == "acme/demo"


def test_config_defaults_to_sibling_and_must_exist(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path)
    config_path = manifest_path.with_name("config.yaml")
    validate_environment(manifest_path)
    config_path.unlink()

    with pytest.raises(EnvironmentValidationError, match="config.yaml"):
        validate_environment(manifest_path)


def test_stale_mirrors_are_reported_and_sync_changes_only_them(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path)
    original = load_manifest(manifest_path)
    stale_dataset = original.datasets[0].model_copy(update={"jsonl_fpath": "wrong.jsonl"})
    _replace_manifest(
        manifest_path,
        resources_server="wrong",
        agent_server="wrong",
        datasets=[stale_dataset],
    )

    with pytest.raises(EnvironmentValidationError, match="resources_server") as caught:
        validate_environment(manifest_path)
    assert '"jsonl_fpath": "wrong.jsonl"' in str(caught.value)

    report = validate_environment(manifest_path, sync=True)
    synchronized = load_manifest(manifest_path)
    assert report.synchronized_fields == ("resources_server", "agent_server", "datasets")
    assert synchronized.resources_server == "demo"
    assert synchronized.agent_server == "simple_agent"
    assert synchronized.description == original.description


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "is empty"),
        ("[broken\n", "Malformed JSON"),
        ("[]\n", "must contain a JSON object"),
        ('{"responses_create_params": {"input": 42}}\n', "responses_create_params.input"),
    ],
)
def test_dataset_row_errors_are_actionable(tmp_path: Path, content: str, message: str) -> None:
    manifest_path = _asset(tmp_path)
    manifest_path.parent.joinpath("data/example.jsonl").write_text(content, encoding="utf-8")

    with pytest.raises(EnvironmentValidationError, match=message):
        validate_environment(manifest_path)


def test_invalid_dataset_encoding_is_an_actionable_error(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path)
    manifest_path.parent.joinpath("data/example.jsonl").write_bytes(b"\xff\n")

    with pytest.raises(EnvironmentValidationError, match="Could not read dataset"):
        validate_environment(manifest_path)


def test_custom_driver_is_checked_without_scaffolding(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path, profile="external-rollout-driver")
    report = validate_environment(manifest_path)
    assert report.rollout_driver == "environments.demo.rollout_driver:run_rollout_collection"
    assert report.inferred_profile == "external-rollout-driver"
    assert report.profile_evidence == "rollout_collection_driver is configured"
    assert report.warnings == ()

    driver_path = manifest_path.parent / "rollout_driver.py"
    driver_path.write_text("def other_function():\n    pass\n", encoding="utf-8")
    with pytest.raises(EnvironmentValidationError, match="Rollout driver.*was not found"):
        validate_environment(manifest_path)

    driver_path.unlink()
    with pytest.raises(EnvironmentValidationError, match="Rollout driver module was not found"):
        validate_environment(manifest_path)


HARBOR_HARNESSES = {
    "mini_swe_agent": (
        "responses_api_agents/mini_swe_agent/configs/mini_swe_agent_sandboxed.yaml",
        {"step_limit": 500},
    ),
    # Its shipped template leaves `resources_server.name` for benchmark composition; the Harbor run clears it.
    "terminus_2_sandboxed_agent": (
        "responses_api_agents/terminus_2_sandboxed_agent/configs/terminus_2_sandboxed_agent.yaml",
        {},
    ),
}


def _harbor_asset(
    tmp_path: Path, *, config_target: str, manifest_target: str | None = None, harness: str = "mini_swe_agent"
) -> Path:
    directory = tmp_path / "benchmarks" / "harbor_demo"
    directory.mkdir(parents=True)
    shipped, settings = HARBOR_HARNESSES[harness]
    config = {
        "harbor_target": config_target,
        "config_paths": [shipped],
        harness: {"responses_api_agents": {harness: settings}},
    }
    (directory / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = _manifest(kind="benchmark", profile="custom-gym-agent-loop")
    manifest.update(
        name="harbor_demo",
        harbor_target=manifest_target or config_target,
        resources_server=None,
        agent_server=harness,
        datasets=[],
        prompt_source="agent",
        grading_mode=None,
    )
    manifest.pop("standard_prompt_config")
    path = directory / "manifest.yaml"
    path.write_text(dump_manifest(manifest), encoding="utf-8")
    return path


@pytest.mark.parametrize("harness", sorted(HARBOR_HARNESSES))
def test_harbor_backed_manifest_validates_its_harness_and_target(tmp_path: Path, harness: str) -> None:
    path = _harbor_asset(tmp_path, config_target="terminal_bench_4", harness=harness)
    report = validate_environment(path)
    assert report.datasets == ()
    assert [(c.role, c.name) for c in report.components] == [
        ("agent_server", harness),
        ("model_server", "policy_model"),
    ]
    assert report.components[0].implementation == harness
    assert resolve_config_servers(path.parent / "config.yaml") == (None, harness)


def test_dataset_owner_does_not_apply_to_a_harbor_target(tmp_path: Path) -> None:
    path = _harbor_asset(tmp_path, config_target="terminal_bench_4")
    manifest = yaml.safe_load(path.read_text())
    manifest["dataset_owner"] = "mini_swe_agent"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    with pytest.raises(EnvironmentValidationError, match="dataset_owner does not apply to harbor_target"):
        validate_environment(path)


def test_a_harbor_target_only_an_include_sets_is_refused(tmp_path: Path) -> None:
    path = _harbor_asset(tmp_path, config_target="terminal_bench_4")
    config = path.parent / "config.yaml"
    base = path.parent / "base.yaml"
    base.write_text(config.read_text(), encoding="utf-8")
    config.write_text(yaml.safe_dump({"config_paths": [str(base)]}), encoding="utf-8")
    with pytest.raises(EnvironmentValidationError, match="set `harbor_target` in the benchmark file itself"):
        validate_environment(path)


def test_harbor_target_is_mirrored_from_the_config(tmp_path: Path) -> None:
    path = _harbor_asset(tmp_path, config_target="terminal_bench_4", manifest_target="terminal_bench_2_1")
    with pytest.raises(EnvironmentValidationError, match="harbor_target"):
        validate_environment(path)


def test_harbor_target_must_resolve_without_a_fetch(tmp_path: Path) -> None:
    with pytest.raises(EnvironmentValidationError, match="not an entry under environments/harbor/"):
        validate_environment(_harbor_asset(tmp_path, config_target="no_such_harbor_entry"))
    folder = tmp_path / "tasks"
    folder.mkdir()
    assert validate_environment(_harbor_asset(tmp_path / "local", config_target=str(folder))).datasets == ()


@pytest.mark.parametrize("target", ["harbor:", "harbor:org/name/extra"])
def test_a_malformed_harbor_reference_is_refused(tmp_path: Path, target: str) -> None:
    with pytest.raises(EnvironmentValidationError):
        validate_environment(_harbor_asset(tmp_path, config_target=target))


def test_a_well_formed_harbor_reference_is_accepted_without_a_fetch(tmp_path: Path) -> None:
    path = _harbor_asset(tmp_path, config_target="harbor:terminal-bench/terminal-bench@4.0.0")
    assert validate_environment(path).datasets == ()


def test_a_file_is_not_a_task_folder_target(tmp_path: Path) -> None:
    task_file = tmp_path / "task.toml"
    task_file.write_text("")
    with pytest.raises(EnvironmentValidationError, match="not an entry under environments/harbor/"):
        validate_environment(_harbor_asset(tmp_path / "file", config_target=str(task_file)))


def test_component_verifier_validation_does_not_require_full_dataset(tmp_path: Path) -> None:
    manifest_path = _asset(tmp_path, kind="benchmark")
    (manifest_path.parent / "data/example.jsonl").unlink()
    with pytest.raises(EnvironmentValidationError, match="Dataset file was not found"):
        validate_environment(manifest_path)
    report = validate_environment(manifest_path, validate_datasets=False)
    assert report.datasets == ()
    assert report.components
    # Dataset-free validation must still catch a stale manifest composition.
    _replace_manifest(manifest_path, resources_server="wrong_server")
    with pytest.raises(EnvironmentValidationError, match="composition is stale"):
        validate_environment(manifest_path, validate_datasets=False)


@pytest.mark.parametrize("selected_input", [None, "benchmarks/demo/data/selected.jsonl"])
def test_manifest_composition_resolves_dynamic_dataset_defaults(tmp_path: Path, selected_input: str | None) -> None:
    manifest_path = _asset(tmp_path, kind="benchmark")
    config_path = manifest_path.with_name("config.yaml")
    config_path.write_text(
        config_path.read_text().replace(
            "jsonl_fpath: benchmarks/demo/data/example.jsonl",
            "jsonl_fpath: ${oc.select:prepare_script_args.input,benchmarks/demo/data/example.jsonl}",
        )
    )
    expected_path = "benchmarks/demo/data/example.jsonl"
    expected_rows = 1
    if selected_input is not None:
        config_path.write_text(config_path.read_text() + f"\nprepare_script_args:\n  input: {selected_input}\n")
        manifest = load_manifest(manifest_path)
        _replace_manifest(
            manifest_path,
            datasets=[manifest.datasets[0].model_copy(update={"jsonl_fpath": selected_input})],
        )
        original_data = (manifest_path.parent / "data/example.jsonl").read_text()
        (manifest_path.parent / "data/selected.jsonl").write_text(original_data * 2)
        expected_path = selected_input
        expected_rows = 2

    report = validate_environment(manifest_path)

    assert Path(report.datasets[0].path) == tmp_path / expected_path
    assert report.datasets[0].rows == expected_rows


@pytest.mark.parametrize("value", ["${undefined_key}", "${oc.env:LAB_TEST_UNSET_VARIABLE}"])
def test_dataset_path_resolution_uses_validation_error(
    tmp_path: Path, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LAB_TEST_UNSET_VARIABLE", raising=False)
    manifest = _asset(tmp_path, kind="benchmark")
    config = manifest.with_name("config.yaml")
    config.write_text(
        config.read_text().replace("jsonl_fpath: benchmarks/demo/data/example.jsonl", f"jsonl_fpath: {value}")
    )
    with pytest.raises(ConfigInterpolationError):
        validate_environment(manifest)


def test_dataset_validation_ignores_undeclared_runtime_fields(tmp_path: Path) -> None:
    manifest = _asset(tmp_path, kind="benchmark")
    config = manifest.with_name("config.yaml")
    from omegaconf import OmegaConf

    raw = OmegaConf.load(config)
    raw.demo_agent.responses_api_agents.simple_agent.datasets[0].ignored = "${runtime_only_value}"
    OmegaConf.save(raw, config)

    assert validate_environment(manifest).datasets[0].rows == 1


@pytest.mark.parametrize("mutation", [None, "missing_params", "empty_id", "extra_envelope"])
def test_catalog_validates_materialized_single_agent_turn_rows(tmp_path, mutation):
    from nemo_gym.environment.manifest import ManifestDataset
    from nemo_gym.environment.validation import _validate_dataset

    row = {
        "task_id": {"taskset": "environment:codex", "task_id": "task-1"},
        "task_input": {
            "responses_create_params": {"input": [{"role": "user", "content": "Prepared prompt"}]},
            "task_data": {"private_reference": "verifier-owned"},
        },
    }
    if mutation == "missing_params":
        row["task_input"].pop("responses_create_params")
    elif mutation == "empty_id":
        row["task_id"]["task_id"] = ""
    elif mutation == "extra_envelope":
        row["responses_create_params"] = {"input": "must not fall back to flat"}
    path = tmp_path / "tasks.jsonl"
    original = json.dumps(row) + "\n"
    path.write_text(original)
    dataset = ManifestDataset(name="example", type="example", jsonl_fpath=str(path))
    routing = {"environment:codex": "single_agent_turn"}
    if mutation is None:
        report = _validate_dataset(
            dataset, standard_prompt_config=None, prompt_source="prepared", taskset_environment_servers=routing
        )
        assert report.rows == 1 and path.read_text() == original
    else:
        with pytest.raises(EnvironmentValidationError, match="valid task"):
            _validate_dataset(
                dataset, standard_prompt_config=None, prompt_source="prepared", taskset_environment_servers=routing
            )


@pytest.mark.parametrize("complete", [True, False])
def test_a_row_prepared_under_an_old_taskset_is_checked_as_its_new_route_reads_it(tmp_path, complete):
    # Collation runs a `swebench:verified` row as `swebench/verified`, which this config routes to single_agent_turn,
    # so validation checks the row as that server reads it: without responses_create_params it cannot run.
    from nemo_gym.environment.manifest import ManifestDataset
    from nemo_gym.environment.validation import _validate_dataset

    task_input = {"task_data": {"instance_id": "repo-1"}}
    if complete:
        task_input["responses_create_params"] = {"input": [{"role": "user", "content": "Fix the bug"}]}
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        json.dumps({"task_id": {"taskset": "swebench:verified", "task_id": "repo-1"}, "task_input": task_input}) + "\n"
    )
    dataset = ManifestDataset(name="example", type="example", jsonl_fpath=str(path))
    routing = {"swebench/verified": "single_agent_turn"}

    def validate():
        return _validate_dataset(
            dataset, standard_prompt_config=None, prompt_source="prepared", taskset_environment_servers=routing
        )

    if complete:
        assert validate().rows == 1
    else:
        with pytest.raises(EnvironmentValidationError, match="valid task"):
            validate()


@pytest.mark.parametrize("task_input", ["bad", [1], 42, True, None])
def test_prepared_benchmark_rejects_non_mapping_task_input_with_row_context(tmp_path, task_input):
    from nemo_gym.environment.manifest import ManifestDataset
    from nemo_gym.environment.validation import _validate_dataset

    prepare = tmp_path / "prepare.py"
    prepare.write_text("from pathlib import Path\ndef prepare(output: Path) -> Path:\n    return output\n")
    data = tmp_path / "tasks.jsonl"
    data.write_text(json.dumps({"task_id": {"taskset": "demo", "task_id": "1"}, "task_input": task_input}) + "\n")
    dataset = ManifestDataset(
        name="bad-nested-row", type="benchmark", jsonl_fpath=str(data), prepare_script=str(prepare)
    )
    with pytest.raises(EnvironmentValidationError, match="bad-nested-row.*row 1.*task_input"):
        _validate_dataset(dataset, standard_prompt_config=None, prompt_source="prepared")
