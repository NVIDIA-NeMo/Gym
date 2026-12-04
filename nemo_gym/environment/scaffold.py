# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate manifest-backed environment and benchmark skeletons."""

from __future__ import annotations

import ast
import json
import keyword
import re
import tomllib
from dataclasses import dataclass
from importlib.metadata import version
from os.path import relpath
from pathlib import Path
from textwrap import dedent
from typing import Any, Mapping

import yaml
from pydantic import ValidationError

from nemo_gym import PARENT_DIR, component_search_roots
from nemo_gym.config import ConfigError
from nemo_gym.environment.manifest import (
    Determinism,
    EnvironmentKind,
    EnvironmentManifest,
    IntegrationProfile,
    ManifestDataset,
    ManifestRequirements,
    Reward,
    dump_manifest,
)
from nemo_gym.environment.registry import folder_in_other_catalog_tree


_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_TODO = "TODO"
_SINGLE_AGENT_TURN = "single_agent_turn"
_SINGLE_AGENT_TURN_CONFIG = f"environment_servers/{_SINGLE_AGENT_TURN}/configs/{_SINGLE_AGENT_TURN}.yaml"


class ScaffoldError(ConfigError):
    """A scaffold request cannot be completed safely."""


class ScaffoldConflictError(ScaffoldError):
    """Generated files would replace different content."""

    def __init__(self, paths: tuple[Path, ...]):
        self.paths = paths
        rendered = "\n".join(f"  - {path}" for path in paths)
        super().__init__(f"Scaffolding would overwrite existing content:\n{rendered}")


@dataclass(frozen=True)
class ScaffoldResult:
    """Files handled by a scaffold operation."""

    asset_dir: Path
    created: tuple[Path, ...]
    existing: tuple[Path, ...]


@dataclass(frozen=True)
class _ReusedEnvironmentServer:
    """The environment server a reused config puts in front of its bundled agent."""

    instance: str
    implementation: str
    agent_fields: tuple[str, ...]


@dataclass(frozen=True)
class _ReusedVerifier:
    selector: str
    config_reference: str
    resource_instance: str
    agent_instance: str | None
    environment_server: _ReusedEnvironmentServer | None


@dataclass(frozen=True)
class _Composition:
    kind: EnvironmentKind
    name: str
    profile: IntegrationProfile
    module_name: str
    asset_dir: Path
    resource_implementation: str
    resource_instance: str
    agent_implementation: str
    agent_instance: str
    environment_instance: str
    dataset: ManifestDataset
    # The taskset that routes the dataset's rows to a single_agent_turn Environment Server, or None when the
    # agent stays behind the server a reused config bundles or behind a legacy_agent relay.
    taskset: str | None
    reward: Reward
    config_reference: str
    prompt_path: str | None
    rollout_driver: str | None
    reused_verifier: _ReusedVerifier | None


def scaffold_environment(
    *,
    kind: EnvironmentKind | str,
    name: str,
    profile: IntegrationProfile | str = IntegrationProfile.CUSTOM_GYM_VERIFIER,
    reuse_verifier: str | None = None,
    reward_range: tuple[float, float] | None = None,
    higher_is_better: bool | None = None,
    root: str | Path | None = None,
) -> ScaffoldResult:
    """Create a profile-aware skeleton without replacing user content.

    Profiles select authoring extension points only. The generated ``config.yaml``
    remains the sole source of runtime wiring. Custom-loop templates delegate to
    default behavior until their generated extension point is replaced.
    """

    environment_kind = _parse_kind(kind)
    integration_profile = _parse_profile(profile)
    creates_python_component = reuse_verifier is None or integration_profile != IntegrationProfile.CUSTOM_GYM_VERIFIER
    _validate_name(name, requires_python_module=creates_python_component)
    scaffold_root = _resolve_root(root)

    reused = None
    if reuse_verifier is not None:
        if not _NAME_PATTERN.fullmatch(reuse_verifier) or keyword.iskeyword(reuse_verifier):
            raise ScaffoldError("reuse_verifier must be a canonical resources-server name")
        reused = _resolve_reused_verifier(scaffold_root, reuse_verifier)

    if reused:
        if reward_range is None or higher_is_better is None:
            raise ScaffoldError("reuse_verifier requires reward_range and higher_is_better")
    elif reward_range is not None or higher_is_better is not None:
        raise ScaffoldError("reward_range and higher_is_better are only accepted with reuse_verifier")
    try:
        reward = Reward(
            range=(0.0, 1.0) if reward_range is None else reward_range,
            higher_is_better=True if higher_is_better is None else higher_is_better,
        )
    except ValidationError as error:
        issue = error.errors(include_url=False, include_context=False, include_input=False)[0]
        raise ScaffoldError(f"invalid reward contract: {issue['msg']}") from error

    composition = _composition(
        root=scaffold_root,
        kind=environment_kind,
        name=name,
        profile=integration_profile,
        reused=reused,
        reward=reward,
    )
    other_folder = folder_in_other_catalog_tree(composition.asset_dir.parent, name)
    if other_folder is not None:
        raise ScaffoldError(
            f"{other_folder} already exists. A top-level folder name is used in only one of benchmarks/ and "
            "environments/, so choose another name."
        )
    files = _render_manifest_composition(scaffold_root, composition)
    return _write_files(scaffold_root, composition.asset_dir, files)


def scaffold_resources_server(
    *,
    directory: str | Path,
    checkout_root: str | Path | None = None,
) -> ScaffoldResult:
    """Create a standalone resources-server scaffold."""
    resource_dir = Path(directory).expanduser().resolve()
    module_name = resource_dir.name
    _validate_name(module_name, requires_python_module=True)
    resolved_checkout_root = Path(checkout_root).resolve() if checkout_root is not None else None
    files = _standalone_resources_server_files(resource_dir, module_name, resolved_checkout_root)
    return _write_files(resource_dir.parent, resource_dir, files)


def _parse_kind(value: EnvironmentKind | str) -> EnvironmentKind:
    try:
        return EnvironmentKind(value)
    except ValueError as error:
        choices = ", ".join(kind.value for kind in EnvironmentKind)
        raise ScaffoldError(f"kind must be one of: {choices}; got {value!r}") from error


def _parse_profile(value: IntegrationProfile | str) -> IntegrationProfile:
    try:
        return IntegrationProfile(value)
    except ValueError as error:
        choices = ", ".join(profile.value for profile in IntegrationProfile)
        raise ScaffoldError(f"profile must be one of: {choices}; got {value!r}") from error


def _validate_name(name: str, *, requires_python_module: bool) -> None:
    if not _NAME_PATTERN.fullmatch(name) or keyword.iskeyword(name):
        raise ScaffoldError("name must be one lowercase path segment containing letters, digits, '.', '_' or '-'")
    if requires_python_module and not name.isidentifier():
        raise ScaffoldError("a scaffold that creates Python components requires a lowercase Python identifier")


def _resolve_root(root: str | Path | None) -> Path:
    requested = Path.cwd() if root is None else Path(root).expanduser()
    if requested.is_symlink():
        raise ScaffoldError(f"scaffold root must not be a symlink: {requested}")
    if requested.exists() and not requested.is_dir():
        raise ScaffoldError(f"scaffold root must be a directory: {requested}")
    return requested.resolve()


def _class_name(module_name: str) -> str:
    return "".join(part.capitalize() for part in module_name.split("_") if part)


def _composition(
    *,
    root: Path,
    kind: EnvironmentKind,
    name: str,
    profile: IntegrationProfile,
    reused: _ReusedVerifier | None,
    reward: Reward,
) -> _Composition:
    module_name = name
    parent_name = "benchmarks" if kind == EnvironmentKind.BENCHMARK else "environments"
    asset_dir = root / parent_name / name
    resource_implementation = reused.selector if reused else module_name
    resource_instance = reused.resource_instance if reused else f"{module_name}_resources_server"
    custom_agent = profile in {
        IntegrationProfile.CUSTOM_GYM_AGENT_LOOP,
        IntegrationProfile.EXTERNAL_AGENT_LOOP,
    }
    agent_implementation = f"{module_name}_agent" if custom_agent else "simple_agent"
    reused_server = reused.environment_server if reused else None
    reused_instances = {reused.resource_instance, reused.agent_instance} if reused else set()
    if reused_server:
        reused_instances.add(reused_server.instance)
    agent_instance = f"{module_name}_agent"
    if agent_instance in reused_instances:
        agent_instance = f"{module_name}_catalog_agent"
    # The workload inherits the reused server under its own name, never in place: another workload reusing the
    # same scorer in one run would otherwise retire that shared name and leave this agent without a server.
    environment_instance = f"{module_name}_environment_server"
    if environment_instance in reused_instances:
        environment_instance = f"{module_name}_catalog_environment_server"
    if {agent_instance, environment_instance} & reused_instances:
        raise ScaffoldError(f"name {name!r} collides with instances in reused verifier {reused.selector!r}")

    base_path = f"{parent_name}/{name}"
    prompt_path = f"{base_path}/prompt.yaml" if kind == EnvironmentKind.BENCHMARK else None
    prepare_path = f"{base_path}/prepare.py" if kind == EnvironmentKind.BENCHMARK else None
    rollout_driver = (
        f"{parent_name}.{name}.rollout_driver:run_rollout_collection"
        if profile == IntegrationProfile.EXTERNAL_ROLLOUT_DRIVER
        else None
    )
    dataset = ManifestDataset.model_validate(
        {
            "name": name,
            "type": "benchmark" if kind == EnvironmentKind.BENCHMARK else "example",
            "jsonl_fpath": f"{base_path}/data/example.jsonl",
            "prepare_script": prepare_path,
            "prompt_config": prompt_path,
            "num_repeats": 1,
        }
    )
    # An external agent loop runs its episode in the agent's /run, which only a legacy_agent relay calls.
    runs_single_agent_turn = reused_server is None and profile != IntegrationProfile.EXTERNAL_AGENT_LOOP
    taskset = None
    if runs_single_agent_turn:
        taskset = name if kind == EnvironmentKind.BENCHMARK else f"{name}_example"
    return _Composition(
        kind=kind,
        name=name,
        profile=profile,
        module_name=module_name,
        asset_dir=asset_dir,
        resource_implementation=resource_implementation,
        resource_instance=resource_instance,
        agent_implementation=agent_implementation,
        agent_instance=agent_instance,
        environment_instance=environment_instance,
        dataset=dataset,
        taskset=taskset,
        reward=reward,
        config_reference=(
            reused.config_reference if reused else f"resources_servers/{module_name}/configs/{module_name}.yaml"
        ),
        prompt_path=prompt_path,
        rollout_driver=rollout_driver,
        reused_verifier=reused,
    )


def _manifest(composition: _Composition) -> EnvironmentManifest:
    data: dict[str, Any] = {
        "name": composition.name,
        "version": "0.1.0",
        "kind": composition.kind,
        "integration_profile": composition.profile,
        "domain": "other",
        "description": f"{_TODO}: Describe the {composition.name} {composition.kind.value}.",
        "modality": ["text"],
        "licensing": "unknown",
        "authors": [_TODO],
        # Written out so the author sees every selection field; "unknown" stays valid until someone knows.
        "maintainers": [_TODO],
        "capabilities": "unknown",
        "domains": "unknown",
        "requirements": dict.fromkeys(ManifestRequirements.model_fields, "unknown"),
        "reward": composition.reward,
        "determinism": Determinism.UNKNOWN,
        "resources_server": composition.resource_implementation,
        "agent_server": composition.agent_implementation,
        "model_server": "policy_model",
        "datasets": [composition.dataset],
        "rollout_driver": composition.rollout_driver,
    }
    if composition.kind == EnvironmentKind.BENCHMARK:
        data.update(canonical_split=_TODO, standard_prompt_config=composition.prompt_path, primary_metric=_TODO)
    return EnvironmentManifest.model_validate(data)


def _asset_config(composition: _Composition) -> str:
    # Datasets are declared on the resources server (which defines what the rows mean and how
    # they are scored), never on the agent — the agent is a run-time choice. A dataset's taskset
    # routes its rows to the Environment Server that binds the agent; without one (behind a reused
    # or relay server), the config's one agent referencing the resources server runs them, and the
    # dataset-level `agent:` key stays reserved for genuinely ambiguous configs.
    dataset_dict = composition.dataset.model_dump(mode="json", exclude_none=True)
    if composition.taskset is not None:
        # Collation turns each row into task_id and task_input; the route below sends the task to the server.
        dataset_dict["taskset"] = composition.taskset
    agent_config: dict[str, Any] = {
        "resources_server": {"type": "resources_servers", "name": composition.resource_instance},
        "model_server": {"type": "responses_api_models", "name": "policy_model"},
    }
    # When reusing a verifier from another config we do not know its inner implementation key, so
    # a partial resources-server override could not be merged safely; the dataset stays on the
    # agent block there (still supported).
    if composition.reused_verifier is not None:
        agent_config["datasets"] = [dataset_dict]
    reused_agent = composition.reused_verifier.agent_instance if composition.reused_verifier else None
    if reused_agent:
        agent_entry: dict[str, Any] = {
            "_inherit_from": reused_agent,
            "responses_api_agents": {composition.agent_implementation: agent_config},
        }
    else:
        agent_entry = {
            "responses_api_agents": {composition.agent_implementation: {"entrypoint": "app.py", **agent_config}}
        }
    config: dict[str, Any] = {"config_paths": [composition.config_reference]}
    if composition.taskset is not None:
        config["config_paths"].append(_SINGLE_AGENT_TURN_CONFIG)
        config["environment_server_routes"] = {composition.taskset: composition.environment_instance}
    config[composition.agent_instance] = agent_entry
    if composition.reused_verifier is None:
        config[composition.resource_instance] = {
            "resources_servers": {composition.resource_implementation: {"datasets": [dataset_dict]}}
        }
    # Rollout collection dispatches to environment servers, so the agent needs exactly one in front of it.
    reused_server = composition.reused_verifier.environment_server if composition.reused_verifier else None
    if reused_server is not None:
        # The reused config already fronts the agent that `_inherit_from` moves to a new name above. Move
        # its environment server the same way and point it at the new name, as the benchmark configs that
        # reuse a scorer do. A fresh server beside it would leave the inherited one naming a deleted agent.
        environment_entry: dict[str, Any] = {
            "_inherit_from": reused_server.instance,
            "environment_servers": {
                reused_server.implementation: {
                    field: {"name": composition.agent_instance} for field in reused_server.agent_fields
                }
            },
        }
    elif composition.taskset is not None:
        # Seed the resources and agent sessions, run one agent turn, verify, and close both sessions.
        environment_entry = {
            "_inherit_from": _SINGLE_AGENT_TURN,
            "environment_servers": {
                _SINGLE_AGENT_TURN: {
                    "resources_server": {"type": "resources_servers", "name": composition.resource_instance},
                    "agent_server": {"type": "responses_api_agents", "name": composition.agent_instance},
                    # Lets the agent call any tools the scaffolded resources server grows.
                    "resources_tool_transports": ["direct_http"],
                }
            },
        }
    else:
        # An external agent loop delegates the whole episode from the agent's /run, which agent sessions never
        # call, so its agent stays behind a legacy_agent relay until that profile serves agent sessions.
        environment_entry = {
            "environment_servers": {
                "legacy_agent": {
                    "entrypoint": "app.py",
                    "agent_server": {"type": "responses_api_agents", "name": composition.agent_instance},
                }
            }
        }
    config[composition.environment_instance] = environment_entry
    if composition.rollout_driver:
        config["rollout_collection_driver"] = composition.rollout_driver

    # One block per top-level key, separated by blank lines.
    blocks = (yaml.safe_dump({key: value}, sort_keys=False, allow_unicode=True) for key, value in config.items())
    return "\n".join(blocks)


def _render_manifest_composition(root: Path, composition: _Composition) -> dict[Path, str]:
    asset = composition.asset_dir
    files = {
        asset / "__init__.py": _license_header().removesuffix("\n"),
        asset / "manifest.yaml": dump_manifest(_manifest(composition)),
        asset / "config.yaml": _asset_config(composition),
        asset / "README.md": _asset_readme(composition),
    }
    if composition.kind == EnvironmentKind.BENCHMARK:
        source = json.dumps({"question": "What is 6 x 7?", "expected_answer": "42"}) + "\n"
        files.update(
            {
                asset / "data" / "source.jsonl": source,
                asset / "data" / "example.jsonl": source,
                asset / "prompt.yaml": _benchmark_prompt(),
                asset / "prepare.py": _benchmark_prepare(composition.name),
            }
        )
    else:
        files[asset / "data" / "example.jsonl"] = _environment_example()

    if composition.reused_verifier is None:
        resource_dir = root / "resources_servers" / composition.module_name
        files.update(
            _resource_component_files(
                resource_dir,
                module_name=composition.module_name,
                config=_manifest_resources_server_config(composition),
                readme=f"# {composition.module_name} resources server\n\n{_TODO}: Document the verifier.\n",
                requirements=_requirements(resource_dir, _gym_checkout_root(root)),
            )
        )
    if composition.profile in {
        IntegrationProfile.CUSTOM_GYM_AGENT_LOOP,
        IntegrationProfile.EXTERNAL_AGENT_LOOP,
    }:
        agent_dir = root / "responses_api_agents" / composition.agent_implementation
        files.update(_agent_files(root, agent_dir, composition))
    if composition.rollout_driver:
        files[asset / "rollout_driver.py"] = _rollout_driver()
    return files


def _asset_readme(composition: _Composition) -> str:
    scorer = (
        composition.reused_verifier.selector
        if composition.reused_verifier
        else f"resources_servers/{composition.module_name}"
    )
    return dedent(
        f"""\
        # {composition.name}

        {_TODO}: Describe this {composition.kind.value} and replace the sample data.

        - Integration profile: `{composition.profile.value}`
        - Scorer: `{scorer}`
        """
    )


def _environment_example() -> str:
    return (
        json.dumps(
            {
                "responses_create_params": {
                    "input": [{"role": "user", "content": "What is 6 x 7? Reply with only the answer."}]
                },
                "expected_answer": "42",
            }
        )
        + "\n"
    )


def _benchmark_prompt() -> str:
    return dedent(
        """\
        user: |-
          Answer the question. Return only the final answer.

          {question}
        """
    )


def _benchmark_prepare(name: str) -> str:
    return _license_header() + dedent(
        f'''\
        """Prepare source rows for the {name} benchmark."""

        import json
        from pathlib import Path


        BENCHMARK_DIR = Path(__file__).parent
        SOURCE_PATH = BENCHMARK_DIR / "data" / "source.jsonl"
        OUTPUT_PATH = BENCHMARK_DIR / "data" / "example.jsonl"


        def prepare(source: Path = SOURCE_PATH, output: Path = OUTPUT_PATH) -> Path:
            output.parent.mkdir(parents=True, exist_ok=True)
            with (
                source.open(encoding="utf-8") as source_stream,
                output.open("w", encoding="utf-8") as output_stream,
            ):
                for line_number, line in enumerate(source_stream, start=1):
                    row = json.loads(line)
                    if (
                        not isinstance(row, dict)
                        or not isinstance(row.get("question"), str)
                        or not isinstance(row.get("expected_answer"), str)
                    ):
                        raise ValueError(f"invalid source row {{line_number}}")
                    output_stream.write(
                        json.dumps({{"question": row["question"], "expected_answer": row["expected_answer"]}}) + "\\n"
                    )
            return output


        if __name__ == "__main__":
            prepare()
        '''
    )


def _resource_component_files(
    directory: Path,
    *,
    module_name: str,
    config: str,
    readme: str,
    requirements: str,
) -> dict[Path, str]:
    return {
        directory / "__init__.py": _license_header().removesuffix("\n"),
        directory / "README.md": readme,
        directory / "app.py": _resources_server_app(module_name),
        directory / "configs" / f"{module_name}.yaml": config,
        directory / "pyproject.toml": requirements,
        directory / "tests" / "__init__.py": _license_header().removesuffix("\n"),
        directory / "tests" / "test_app.py": _resources_server_test(),
        directory / "tests" / "verifier_cases.jsonl": _verifier_cases(),
        directory / "example.jsonl": _environment_example(),
    }


def _manifest_resources_server_config(composition: _Composition) -> str:
    return yaml.safe_dump(
        {
            composition.resource_instance: {
                "resources_servers": {
                    composition.resource_implementation: {
                        "entrypoint": "app.py",
                        "domain": "other",
                        "verified": False,
                    }
                }
            }
        },
        sort_keys=False,
        allow_unicode=True,
    )


def _standalone_resources_server_files(
    directory: Path,
    module_name: str,
    checkout_root: Path | None,
) -> dict[Path, str]:
    files = _resource_component_files(
        directory,
        module_name=module_name,
        config=_standalone_resources_server_config(module_name),
        readme=_standalone_resources_server_readme(),
        requirements=_requirements(directory, checkout_root),
    )
    files[directory / "data" / ".gitignore"] = _standalone_data_gitignore()
    return files


def _standalone_resources_server_config(module_name: str) -> str:
    return dedent(
        f"""\
        # Each episode runs through the single_agent_turn Environment Server: it seeds the resources and agent
        # sessions, runs one agent turn, verifies, and closes both sessions.
        config_paths:
          - {_SINGLE_AGENT_TURN_CONFIG}

        # Each dataset's taskset sends its rows to an Environment Server. Collate the rows first, so each becomes
        # a task_id and task_input, for example:
        #   gym dataset collate --resources-server {module_name} --mode example_validation --output-dir <dir>
        environment_server_routes:
          {module_name}_train: {module_name}_environment_server
          {module_name}_validation: {module_name}_environment_server
          {module_name}_example: {module_name}_environment_server

        # Resources server: owns this environment's task verification (verify()) and reward.
        # Datasets are declared here — the resources server defines what the rows mean and how
        # they are scored. The Environment Server below chooses the agent that runs them.
        {module_name}_resources_server:          # instance name — how servers/CLI refer to this server
          resources_servers:                    # server type: resources_servers | responses_api_agents | responses_api_models
            {module_name}:                      # implementation directory under resources_servers/
              entrypoint: app.py                # server entry module
              domain: other                     # task domain; change to the closest supported domain
              verified: false                   # set true once the benchmark has been baselined and reviewed
              datasets:
              - name: train
                type: train
                taskset: {module_name}_train
                jsonl_fpath: resources_servers/{module_name}/data/train.jsonl
                num_repeats: 1
                license: Apache 2.0
                # To fetch this split from a registry, add a source: block.
              - name: validation
                type: validation
                taskset: {module_name}_validation
                jsonl_fpath: resources_servers/{module_name}/data/validation.jsonl
                num_repeats: 1
                license: Apache 2.0
              - name: example
                type: example
                taskset: {module_name}_example
                jsonl_fpath: resources_servers/{module_name}/data/example.jsonl
                num_repeats: 1

        # The default agent, which runs the agent turn.
        {module_name}_simple_agent:
          responses_api_agents:
            simple_agent:
              entrypoint: app.py
              resources_server:
                type: resources_servers
                name: {module_name}_resources_server
              model_server:
                type: responses_api_models
                name: policy_model

        # The Environment Server that pairs the resources server with the agent for each episode.
        {module_name}_environment_server:
          _inherit_from: {_SINGLE_AGENT_TURN}
          environment_servers:
            {_SINGLE_AGENT_TURN}:
              resources_server:
                type: resources_servers
                name: {module_name}_resources_server
              agent_server:
                type: responses_api_agents
                name: {module_name}_simple_agent
              # Grants the agent this server's tools; leave it out when the model calls none.
              resources_tool_transports:
              - direct_http
        """
    )


def _standalone_resources_server_readme() -> str:
    return dedent(
        """\
        # Description

        Data links: ?

        # Licensing information
        Code: ?
        Data: ?

        Before first setup, run `uv lock` in this directory and commit `pyproject.toml` and `uv.lock`.

        Dependencies
        - nemo_gym: Apache 2.0
        ?
        """
    )


def _standalone_data_gitignore() -> str:
    return dedent(
        """\
        *train.jsonl
        *validation.jsonl
        *_prepare.jsonl
        *_prepare.*.jsonl
        """
    )


def _resources_server_app(module_name: str) -> str:
    class_name = _class_name(module_name)
    return _license_header() + dedent(
        f"""\
        from pathlib import Path
        from typing import ClassVar

        from pydantic import ConfigDict

        from nemo_gym.server_runtime.base_resources_server import (
            BaseResourcesServerConfig,
            BaseVerifyRequest,
            BaseVerifyResponse,
            ReverifyMode,
            SimpleResourcesServer,
        )
        from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
        from nemo_gym.verification import VerifierFixture


        class {class_name}ResourcesServerConfig(BaseResourcesServerConfig):
            REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


        class {class_name}VerifyRequest(BaseVerifyRequest):
            model_config = ConfigDict(extra="allow")
            expected_answer: str


        class {class_name}Verifier:
            async def verify(self, body: {class_name}VerifyRequest) -> BaseVerifyResponse:
                reward = float(body.response.output_text.strip() == body.expected_answer.strip())
                return BaseVerifyResponse(**body.model_dump(), reward=reward)


        class {class_name}ResourcesServer({class_name}Verifier, SimpleResourcesServer):
            config: {class_name}ResourcesServerConfig


        VERIFIER_FIXTURE = VerifierFixture(
            server_factory={class_name}Verifier,
            request_model={class_name}VerifyRequest,
            cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
        )


        if __name__ == "__main__":
            {class_name}ResourcesServer.run_webserver()
        elif is_nemo_gym_fastapi_entrypoint(__file__):
            # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
            app = {class_name}ResourcesServer.run_webserver()  # noqa: F401
        """
    )


def _resources_server_test() -> str:
    return _license_header() + dedent(
        """\
        import asyncio

        from nemo_gym.verification import exercise_verifier_fixture

        from ..app import VERIFIER_FIXTURE


        def test_verifier_fixture() -> None:
            asyncio.run(
                exercise_verifier_fixture(
                    VERIFIER_FIXTURE,
                    reward_range=(0.0, 1.0),
                    higher_is_better=True,
                    determinism="unknown",
                )
            )
        """
    )


def _verifier_cases() -> str:
    def response(text: str) -> dict[str, Any]:
        return {
            "id": "fixture_response",
            "created_at": 0,
            "model": "fixture",
            "object": "response",
            "output": [
                {
                    "id": "fixture_message",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
        }

    def request(text: str) -> dict[str, Any]:
        return {
            "responses_create_params": {"input": "What is 6 x 7?"},
            "response": response(text),
            "expected_answer": "42",
        }

    cases = [
        {"name": "correct", "kind": "full_reward", "request": request("42"), "expected_reward": 1.0},
        {"name": "incorrect", "kind": "zero_reward", "request": request("41"), "expected_reward": 0.0},
        {
            "name": "missing response",
            "kind": "malformed",
            "request": {"responses_create_params": {"input": "missing response"}, "expected_answer": "42"},
            "expected_error": "response",
        },
    ]
    return "".join(json.dumps(case) + "\n" for case in cases)


def _agent_files(root: Path, directory: Path, composition: _Composition) -> dict[Path, str]:
    instruction = f"{_TODO}: Implement the `{composition.profile.value}` agent behavior."
    if composition.profile == IntegrationProfile.EXTERNAL_AGENT_LOOP:
        instruction += (
            " Replace run() with external episode delegation, then make responses() raise NotImplementedError."
        )
    return {
        directory / "__init__.py": _license_header().removesuffix("\n"),
        directory / "README.md": f"# {composition.agent_implementation}\n\n{instruction}\n",
        directory / "app.py": _agent_app(composition.module_name, composition.profile),
        directory / "pyproject.toml": _requirements(directory, _gym_checkout_root(root)),
    }


def _agent_app(module_name: str, profile: IntegrationProfile) -> str:
    class_name = _class_name(module_name)
    if profile == IntegrationProfile.CUSTOM_GYM_AGENT_LOOP:
        body = f"""\
        from fastapi import Request, Response

        from nemo_gym.agents import Body
        from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
        from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
        from responses_api_agents.simple_agent.app import SimpleAgent


        class {class_name}Agent(SimpleAgent):
            async def responses(
                self,
                request: Request,
                response: Response,
                body: NeMoGymResponseCreateParamsNonStreaming = Body(),
            ) -> NeMoGymResponse:
                # TODO: Implement the custom Gym agent strategy.
                return await super().responses(request, response, body)
        """
    else:
        body = f"""\
        from fastapi import Request, Response

        from nemo_gym.agents import Body
        from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
        from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
        from responses_api_agents.simple_agent.app import (
            SimpleAgent,
            SimpleAgentRunRequest,
            SimpleAgentVerifyResponse,
        )


        class {class_name}Agent(SimpleAgent):
            async def responses(
                self,
                request: Request,
                response: Response,
                body: NeMoGymResponseCreateParamsNonStreaming = Body(),
            ) -> NeMoGymResponse:
                # TODO: Replace this fallback with raise NotImplementedError after implementing run().
                return await super().responses(request, response, body)

            async def run(self, request: Request, body: SimpleAgentRunRequest) -> SimpleAgentVerifyResponse:
                # TODO: Replace this fallback with external episode delegation.
                return await super().run(request, body)
        """
    return (
        _license_header()
        + dedent(body)
        + dedent(
            f"""\


        if __name__ == "__main__":
            {class_name}Agent.run_webserver()
        elif is_nemo_gym_fastapi_entrypoint(__file__):
            # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
            app = {class_name}Agent.run_webserver()  # noqa: F401
        """
        )
    )


def _rollout_driver() -> str:
    return _license_header() + dedent(
        '''\
        from collections.abc import Mapping
        from typing import Any


        async def run_rollout_collection(
            rollout_collection_config: Any,
            _global_config_dict: Mapping[str, Any],
        ) -> None:
            """TODO: Replace this delegation with custom rollout coordination."""
            from nemo_gym.rollouts import RolloutCollectionHelper

            await RolloutCollectionHelper().run_from_config(rollout_collection_config)
        '''
    )


def _gym_checkout_root(root: Path) -> Path | None:
    return root if (root / "pyproject.toml").is_file() and (root / "nemo_gym").is_dir() else None


def _requirements(directory: Path, checkout_root: Path | None) -> str:
    project_name = "gym-" + directory.name.replace("_", "-")
    gym_dependency = "nemo-gym[dev]"
    if checkout_root is None:
        # Generated code uses the installed Gym API, including APIs not yet on PyPI.
        gym_dependency += f"=={version('nemo-gym')}"
    text = (
        _license_header()
        + f'\n[project]\nname = "{project_name}"\nversion = "0.0.0"\n'
        + f'requires-python = ">=3.13.14"\ndependencies = [{json.dumps(gym_dependency)}]\n'
        + "\n[tool.uv]\npackage = false\n"
    )
    metadata_path = PARENT_DIR / "pyproject.toml"
    if not metadata_path.is_file():
        metadata_path = PARENT_DIR / "nemo_gym/resources/locked_project/pyproject.toml"
    policy = tomllib.loads(metadata_path.read_text())["tool"]["uv"]
    text += f"required-version = {json.dumps(policy['required-version'])}\n"
    for key in ("constraint-dependencies", "override-dependencies", "exclude-dependencies"):
        text += f"{key} = {json.dumps(policy.get(key, []))}\n"
    sources = dict(policy.get("sources", {}))
    if checkout_root is not None:
        sources["nemo-gym"] = {"path": relpath(checkout_root, directory), "editable": True}
    if sources:
        text += "\n[tool.uv.sources]\n"
        for name, source in sources.items():
            fields = ", ".join(f"{key} = {json.dumps(value)}" for key, value in source.items())
            text += f"{json.dumps(name)} = {{ {fields} }}\n"
    text += '\n[project.optional-dependencies]\ntelemetry = ["nemo-gym[telemetry]"]\n'
    text += "\n[tool.uv.workspace]\nmembers = []\n"
    return text + "\n# Add dependencies here, then run `uv lock` and commit pyproject.toml and uv.lock.\n"


def _server_entries(raw: Mapping[str, Any], server_type: str) -> list[tuple[str, str, Mapping[str, Any]]]:
    entries = []
    for instance_name, value in raw.items():
        implementations = value.get(server_type) if isinstance(value, Mapping) else None
        if not isinstance(implementations, Mapping):
            continue
        for implementation, config in implementations.items():
            if not isinstance(config, Mapping):
                raise ScaffoldError(f"{server_type} config for {implementation!r} is not a mapping")
            entries.append((str(instance_name), str(implementation), config))
    return entries


def _resolve_reused_verifier(root: Path, selector: str) -> _ReusedVerifier:
    config_reference = f"resources_servers/{selector}/configs/{selector}.yaml"
    candidates = list(
        dict.fromkeys((search_root / config_reference).resolve() for search_root in (root, *component_search_roots()))
    )
    config_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if config_path is None:
        searched = "\n".join(f"  - {candidate}" for candidate in candidates)
        raise ScaffoldError(f"reuse_verifier {selector!r} was not found. Looked in:\n{searched}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ScaffoldError(f"could not read reused verifier config {config_path}: {error}") from error
    if not isinstance(raw, Mapping):
        raise ScaffoldError(f"reused verifier config {config_path} is not a mapping")

    resources = _server_entries(raw, "resources_servers")
    if len(resources) != 1 or resources[0][1] != selector:
        raise ScaffoldError(
            f"reused verifier {selector!r} config must define exactly one resources-server instance of that type"
        )
    if _server_entries(raw, "responses_api_models"):
        raise ScaffoldError(f"reused verifier {selector!r} config may not bundle a model server")
    resource_instance, _implementation, resource_config = resources[0]
    entrypoint = resource_config.get("entrypoint")
    if not isinstance(entrypoint, str) or not entrypoint:
        raise ScaffoldError(f"reused verifier {selector!r} does not define a resources-server entrypoint")
    app_path = Path(entrypoint)
    if not app_path.is_absolute():
        app_path = config_path.parent.parent / app_path
    _require_fixture_export(app_path.resolve(), selector)

    agents = _server_entries(raw, "responses_api_agents")
    if len(agents) > 1 or (agents and agents[0][1] != "simple_agent"):
        raise ScaffoldError(f"reused verifier {selector!r} config may bundle only one simple_agent")
    agent_instance = None
    environment_server = None
    if agents:
        agent_instance, _agent_implementation, agent_config = agents[0]
        resource_ref = agent_config.get("resources_server")
        if not isinstance(resource_ref, Mapping) or resource_ref.get("name") != resource_instance:
            raise ScaffoldError(
                f"reused verifier {selector!r} simple_agent must reference resources instance {resource_instance!r}"
            )
        environment_server = _reused_environment_server(raw, selector, agent_instance)
    return _ReusedVerifier(selector, config_reference, resource_instance, agent_instance, environment_server)


def _agent_reference_fields(server_config: Mapping[str, Any], agent_instance: str) -> tuple[str, ...]:
    """Fields of an environment-server config that reference ``agent_instance``.

    ``agent_server`` may leave its type out; any other field references an agent only when typed as one.
    """
    fields = []
    for field, value in server_config.items():
        if not isinstance(value, Mapping) or value.get("name") != agent_instance:
            continue
        default_type = "responses_api_agents" if field == "agent_server" else None
        if value.get("type", default_type) == "responses_api_agents":
            fields.append(str(field))
    return tuple(fields)


def _reused_environment_server(
    raw: Mapping[str, Any], selector: str, agent_instance: str
) -> _ReusedEnvironmentServer | None:
    """The environment server in a reused config that fronts its bundled agent, if any.

    The workload inherits this server under its own name, so only a server that can be inherited that way
    is accepted.
    """
    fronting = [
        _ReusedEnvironmentServer(instance, implementation, fields)
        for instance, implementation, server_config in _server_entries(raw, "environment_servers")
        if (fields := _agent_reference_fields(server_config, agent_instance))
    ]
    if not fronting:
        return None
    manual = "; compose the workload config by hand instead of using --reuse-verifier"
    if len(fronting) > 1:
        names = ", ".join(sorted(server.instance for server in fronting))
        raise ScaffoldError(
            f"reused verifier {selector!r} simple_agent must be fronted by at most one environment server, "
            f"found: {names}{manual}"
        )
    server = fronting[0]
    # Gym resolves `_inherit_from` against the configs as written, so inheriting a server that is itself
    # inherited or copied would leave its own source unresolved.
    if raw[server.instance].keys() & {"_inherit_from", "_copy"}:
        raise ScaffoldError(
            f"reused verifier {selector!r} environment server {server.instance!r} is itself derived with "
            f"_inherit_from or _copy and cannot be inherited again{manual}"
        )
    # Inheriting retires the server's name, so a taskset route to that name would stop resolving.
    routes = raw.get("environment_server_routes")
    if isinstance(routes, Mapping) and server.instance in routes.values():
        raise ScaffoldError(
            f"reused verifier {selector!r} routes tasksets to environment server {server.instance!r}, "
            f"which reuse would rename{manual}"
        )
    return server


def _require_fixture_export(app_path: Path, selector: str) -> None:
    try:
        tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
    except FileNotFoundError as error:
        raise ScaffoldError(f"reused verifier {selector!r} entrypoint was not found: {app_path}") from error
    except (OSError, UnicodeError, SyntaxError) as error:
        raise ScaffoldError(f"could not inspect reused verifier entrypoint {app_path}: {error}") from error
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if any((alias.asname or alias.name) == "VERIFIER_FIXTURE" for alias in node.names):
                return
            continue
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        constructor = value.func if isinstance(value, ast.Call) else None
        declares_fixture = isinstance(constructor, ast.Name) and constructor.id == "VerifierFixture"
        declares_fixture |= isinstance(constructor, ast.Attribute) and constructor.attr == "VerifierFixture"
        if declares_fixture and any(
            isinstance(target, ast.Name) and target.id == "VERIFIER_FIXTURE" for target in targets
        ):
            return
    raise ScaffoldError(f"reused verifier {selector!r} must declare a VERIFIER_FIXTURE from {app_path}")


def _validate_target(root: Path, path: Path) -> None:
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise ScaffoldError(f"scaffold target traverses symlink {current}")


def _write_files(root: Path, asset_dir: Path, files: Mapping[Path, str]) -> ScaffoldResult:
    ordered = sorted(files.items(), key=lambda item: str(item[0]))
    conflicts: set[Path] = set()
    existing: list[Path] = []
    for path, content in ordered:
        _validate_target(root, path)
        parent = path.parent
        while parent != root:
            if parent.exists() and not parent.is_dir():
                conflicts.add(parent)
                break
            parent = parent.parent
        if path.exists():
            try:
                matches = path.is_file() and path.read_text(encoding="utf-8") == content
            except (OSError, UnicodeError) as error:
                raise ScaffoldError(f"could not inspect scaffold target {path}: {error}") from error
            if matches:
                existing.append(path)
            else:
                conflicts.add(path)
    if conflicts:
        raise ScaffoldConflictError(tuple(sorted(conflicts, key=str)))

    created: list[Path] = []
    for path, content in ordered:
        if path in existing:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
        created.append(path)
    return ScaffoldResult(asset_dir=asset_dir, created=tuple(created), existing=tuple(existing))


def _license_header() -> str:
    return dedent(
        """\
        # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
        # SPDX-License-Identifier: Apache-2.0

        """
    )


__all__ = [
    "ScaffoldConflictError",
    "ScaffoldError",
    "ScaffoldResult",
    "scaffold_environment",
    "scaffold_resources_server",
]
