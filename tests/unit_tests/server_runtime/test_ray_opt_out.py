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

import ast
import re
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

import nemo_gym.server_runtime.base_server
import nemo_gym.server_runtime.ray_support
from nemo_gym import PARENT_DIR
from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME
from nemo_gym.server_runtime.base_server import SimpleServer
from nemo_gym.server_runtime.entrypoint_flags import entrypoint_class_flag
from nemo_gym.server_runtime.ray_support import _connect_server_to_ray, _declared_ray_enabled, entrypoint_ray_enabled
from nemo_gym.server_runtime.supervisor.server_supervisor import _ray_server_names


WITH_CLUSTER = OmegaConf.create({"ray_head_node_address": "10.0.0.1:6379"})
WITHOUT_CLUSTER = OmegaConf.create({})


DIRECT_RAY_COMPONENTS = {
    "resources_servers": {
        "code_fim",
        "cuagym",
        "evalplus",
        "longmt_eval",
        "swerl_gen",
        "wmt_translation",
    },
    "responses_api_agents": {
        "anyterminal_agent",
        "harbor_agent",
        "harbor_agent_general",
        "mini_swe_agent",
        "mini_swe_agent_2",
        "osworld_agent",
        "swe_agents",
    },
    "responses_api_models": {"local_vllm_model"},
    "environment_servers": set(),
}

INHERITED_RAY_DECLARATIONS = {
    # Compatibility entrypoint inherits sandbox-only execution.
    ("resources_servers/code_gen/sandbox_app.py", "CompCodingSandboxResourcesServer"): False,
    ("resources_servers/legal_agent_bench/harbor_bridge.py", "LegalAgentBenchHarborBridge"): True,
    ("responses_api_models/genrm_model/app.py", "GenRMModel"): True,
    # Serves an external GenRM vLLM pool; app.py keeps Ray to launch vLLM locally.
    ("responses_api_models/genrm_model/external_app.py", "GenRMExternalModel"): False,
    # Serves an external vLLM endpoint; app.py keeps Ray to launch vLLM locally.
    ("responses_api_models/local_vllm_model/external_app.py", "LocalVLLMExternalModel"): False,
    # Serves agent sessions only and refuses /run; app.py keeps Ray for the SWE-Gym /run path.
    ("responses_api_agents/mini_swe_agent/sessions_app.py", "MiniSWESessionsAgent"): False,
}


def _component_imports_ray(component_dir: Path) -> bool:
    for path in component_dir.rglob("*.py"):
        relative_path = path.relative_to(component_dir)
        if any(part.startswith(".") or part in {"scripts", "tests"} for part in relative_path.parts):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name == "ray" or alias.name.startswith("ray.") for alias in node.names
            ):
                return True
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "ray" or node.module.startswith("ray."))
            ):
                return True
    return False


def _server_class_declarations(root: Path = PARENT_DIR) -> list[tuple[Path, ast.ClassDef, bool]]:
    declarations: list[tuple[Path, ast.ClassDef, bool]] = []
    for server_type, ray_backed_components in DIRECT_RAY_COMPONENTS.items():
        component_root = root / server_type
        for path in component_root.glob("*/**/*.py"):
            relative_path = path.relative_to(component_root)
            if any(part.startswith(".") or part in {"scripts", "tests"} for part in relative_path.parts):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                try:
                    tree = ast.parse(path.read_text())
                except (SyntaxError, UnicodeDecodeError):
                    continue
            classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
            invoked_classes = {
                node.func.value.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "run_webserver"
                and isinstance(node.func.value, ast.Name)
            }
            component = relative_path.parts[0]
            for name in invoked_classes:
                if name not in classes:
                    continue
                key = (str(path.relative_to(root)), name)
                expected = INHERITED_RAY_DECLARATIONS.get(key, component in ray_backed_components)
                declarations.append((path, classes[name], expected))
    return declarations


class TestConnectServerToRay:
    class RayServer:
        ray_enabled = True

    class NonRayServer:
        ray_enabled = False

    def _patch(self, monkeypatch: pytest.MonkeyPatch, *, launched_by_gym: bool) -> MagicMock:
        initialize_ray = MagicMock()
        monkeypatch.setattr(nemo_gym.server_runtime.ray_support, "initialize_ray", initialize_ray)
        if launched_by_gym:
            monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "{}")
        else:
            monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
        return initialize_ray

    def test_joins_the_configured_cluster(self, monkeypatch: pytest.MonkeyPatch) -> None:
        initialize_ray = self._patch(monkeypatch, launched_by_gym=True)
        _connect_server_to_ray(self.RayServer, WITH_CLUSTER)
        initialize_ray.assert_called_once()

    def test_non_ray_server_never_connects(self, monkeypatch: pytest.MonkeyPatch) -> None:
        initialize_ray = self._patch(monkeypatch, launched_by_gym=True)
        _connect_server_to_ray(self.NonRayServer, WITH_CLUSTER)
        initialize_ray.assert_not_called()

    def test_undeclared_server_never_connects(self, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
        class UndeclaredServer(SimpleServer):
            pass

        initialize_ray = self._patch(monkeypatch, launched_by_gym=True)
        _connect_server_to_ray(UndeclaredServer, WITH_CLUSTER)
        initialize_ray.assert_not_called()
        assert caplog.text == ""

    def test_gym_launched_ray_server_without_a_cluster_fails_instead_of_starting_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        initialize_ray = self._patch(monkeypatch, launched_by_gym=True)
        with pytest.raises(RuntimeError, match="no Ray cluster"):
            _connect_server_to_ray(self.RayServer, WITHOUT_CLUSTER)
        initialize_ray.assert_not_called()

    def test_standalone_ray_server_may_start_its_own_cluster(self, monkeypatch: pytest.MonkeyPatch) -> None:
        initialize_ray = self._patch(monkeypatch, launched_by_gym=False)
        _connect_server_to_ray(self.RayServer, WITHOUT_CLUSTER)
        initialize_ray.assert_called_once()


def test_ray_backed_inventory_matches_production_imports() -> None:
    discovered = {
        server_type: {
            component_dir.name
            for component_dir in (PARENT_DIR / server_type).iterdir()
            if component_dir.is_dir() and _component_imports_ray(component_dir)
        }
        for server_type in DIRECT_RAY_COMPONENTS
    }

    assert discovered == DIRECT_RAY_COMPONENTS


def test_inventory_uses_paths_relative_to_the_checkout(tmp_path: Path) -> None:
    root = tmp_path / ".worktrees" / "review"
    component_dir = root / "resources_servers" / "example"
    component_dir.mkdir(parents=True)
    (component_dir / "app.py").write_text(
        "import ray\n"
        "class ExampleServer:\n"
        "    ray_enabled = False\n"
        "if __name__ == '__main__':\n"
        "    ExampleServer.run_webserver()\n"
    )

    assert _component_imports_ray(component_dir) is True
    declarations = _server_class_declarations(root)
    assert [(node.name, expected) for _path, node, expected in declarations] == [("ExampleServer", False)]


def test_only_ray_servers_declare_ray_enabled_true() -> None:
    # ray_enabled defaults to False, so only servers that use Ray declare it, and they must declare True on the
    # class their entrypoint runs. Other servers may leave it undeclared.
    problems: list[str] = []
    declarations = _server_class_declarations()
    assert declarations
    for path, class_node, uses_ray in declarations:
        declared = _declared_ray_enabled(class_node)
        if declared is None:
            declared = INHERITED_RAY_DECLARATIONS.get((str(path.relative_to(PARENT_DIR)), class_node.name))
        if uses_ray and declared is not True:
            problems.append(
                f"{path.relative_to(PARENT_DIR)}:{class_node.name} uses Ray but doesn't declare ray_enabled = True"
            )
        if not uses_ray and declared is True:
            problems.append(
                f"{path.relative_to(PARENT_DIR)}:{class_node.name} declares ray_enabled = True but doesn't use Ray"
            )

    assert not problems, "Server classes must declare ray_enabled = True exactly when they use Ray:\n" + "\n".join(
        problems
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "class Server:\n    ray_enabled = False\nServer.run_webserver()\n",
            False,
            id="declared-false",
        ),
        pytest.param(
            "class Server:\n    ray_enabled = True\nServer.run_webserver()\n",
            True,
            id="declared-true",
        ),
        pytest.param(
            "from typing import ClassVar\nclass Server:\n    ray_enabled: ClassVar[bool] = True\nServer.run_webserver()\n",
            True,
            id="declared-annotated",
        ),
        pytest.param("class Server:\n    pass\nServer.run_webserver()\n", None, id="undeclared"),
        pytest.param(
            "from elsewhere import Server\nServer.run_webserver()\n",
            None,
            id="imported-class",
        ),
        pytest.param(
            "class Base:\n    ray_enabled = False\nclass Server(Base):\n    pass\nServer.run_webserver()\n",
            None,
            id="inherited-declaration",
        ),
        pytest.param(
            "class A:\n    ray_enabled = False\nclass B:\n    ray_enabled = True\n"
            "A.run_webserver() if flag else B.run_webserver()\n",
            True,
            id="one-of-several-uses-ray",
        ),
        pytest.param(
            "class A:\n    ray_enabled = False\nfrom elsewhere import B\n"
            "A.run_webserver() if flag else B.run_webserver()\n",
            None,
            id="one-of-several-unknown",
        ),
        pytest.param("import uvicorn\nuvicorn.run(app)\n", None, id="no-run-webserver"),
        pytest.param("class Server(:\n", None, id="unparseable"),
    ],
)
def test_entrypoint_ray_enabled_reads_only_literal_declarations(
    tmp_path: Path, source: str, expected: bool | None
) -> None:
    entrypoint = tmp_path / "app.py"
    entrypoint.write_text(source)

    assert entrypoint_ray_enabled(entrypoint) is expected


def test_missing_entrypoint_has_unknown_ray_declaration(tmp_path: Path) -> None:
    assert entrypoint_ray_enabled(tmp_path / "missing.py") is None


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "class Agent:\n    calls_model_from_sandbox = True\nAgent.run_webserver()\n",
            True,
            id="declared",
        ),
        pytest.param(
            "from typing import ClassVar\nclass Agent:\n    calls_model_from_sandbox: ClassVar[bool] = True\n"
            "Agent.run_webserver()\n",
            True,
            id="declared-annotated",
        ),
        pytest.param(
            "class Agent:\n    calls_model_from_sandbox = False\nAgent.run_webserver()\n",
            False,
            id="declared-false",
        ),
        pytest.param("class Agent:\n    ray_enabled = True\nAgent.run_webserver()\n", None, id="not-declared"),
        pytest.param(
            "class Base:\n    calls_model_from_sandbox = True\nclass Agent(Base):\n    pass\nAgent.run_webserver()\n",
            None,
            id="inherited-default-not-seen",
        ),
        pytest.param(
            "class Agent:\n    calls_model_from_sandbox: bool\nAgent.run_webserver()\n",
            None,
            id="annotation-without-value",
        ),
        pytest.param(
            "class Agent:\n    calls_model_from_sandbox = flag\nAgent.run_webserver()\n",
            None,
            id="not-a-literal",
        ),
    ],
)
def test_entrypoint_class_flag_reads_the_named_literal(tmp_path: Path, source: str, expected: bool | None) -> None:
    """The reader behind `ray_enabled` serves any boolean class declaration, such as `calls_model_from_sandbox`."""
    entrypoint = tmp_path / "app.py"
    entrypoint.write_text(source)

    assert entrypoint_class_flag(entrypoint, "calls_model_from_sandbox") is expected
    assert entrypoint_class_flag(entrypoint, "ray_enabled") is entrypoint_ray_enabled(entrypoint)


def test_entrypoint_detection_matches_shipped_server_declarations() -> None:
    expected_by_path: dict[Path, bool] = {}
    for path, _class_node, expected in _server_class_declarations():
        expected_by_path[path] = expected_by_path.get(path, False) or expected

    mismatches = [
        f"{path.relative_to(PARENT_DIR)}: expected {expected}"
        for path, expected in expected_by_path.items()
        if (entrypoint_ray_enabled(path) is True) is not expected
    ]
    assert not mismatches, "Orchestrator Ray detection disagrees with shipped declarations:\n" + "\n".join(mismatches)


_NEMO_GYM_EXTRAS_RE = re.compile(r"nemo[-_]gym\[([^\]]*)\]")


def _requested_nemo_gym_extras(component_dir: Path) -> set[str]:
    extras: set[str] = set()
    for manifest in ("requirements.txt", "pyproject.toml", "setup.py"):
        manifest_path = component_dir / manifest
        if manifest_path.exists():
            for match in _NEMO_GYM_EXTRAS_RE.finditer(manifest_path.read_text()):
                extras.update(extra.strip() for extra in match.group(1).split(","))
    return extras


def test_ray_servers_request_the_ray_extra() -> None:
    # Ray is installed into a server venv only when that server asks for it, so every server that declares
    # ray_enabled = True must request nemo-gym's `ray` extra in its manifest.
    ray_components = {
        Path(*path.relative_to(PARENT_DIR).parts[:2])
        for path, _class_node, expected in _server_class_declarations()
        if expected
    }
    assert ray_components

    missing = sorted(str(c) for c in ray_components if "ray" not in _requested_nemo_gym_extras(PARENT_DIR / c))
    assert not missing, "Servers declaring ray_enabled = True must request nemo-gym[ray]:\n" + "\n".join(missing)


@pytest.mark.parametrize("entrypoint", ["app.py", "sandbox_app.py"])
def test_sandbox_entrypoint_does_not_require_parent_ray(monkeypatch, entrypoint):
    def unexpected_ray_check():
        pytest.fail("sandbox-only server must not check or initialize Ray")

    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_supervisor.ray_is_installed", unexpected_ray_check)
    monkeypatch.setattr("nemo_gym.server_runtime.ray_support.initialize_ray", unexpected_ray_check)
    server = SimpleNamespace(
        top_level_path="code_gen",
        dir_path=PARENT_DIR / "resources_servers/code_gen",
        entrypoint_fpath=Path(entrypoint),
    )
    assert _ray_server_names([server]) == []


@pytest.mark.parametrize("model_dir", ["responses_api_models/local_vllm_model", "responses_api_models/genrm_model"])
def test_vllm_model_starts_ray_only_for_the_local_launch_entrypoint(
    monkeypatch: pytest.MonkeyPatch, model_dir: str
) -> None:
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_supervisor.ray_is_installed", lambda: True)

    def server(name: str, entrypoint: str) -> SimpleNamespace:
        return SimpleNamespace(
            top_level_path=name,
            dir_path=PARENT_DIR / model_dir,
            entrypoint_fpath=Path(entrypoint),
        )

    # A missing entrypoint also reads as no declaration,
    # so check that the file declares False before trusting the names below.
    # The supervisor launches every server it does not name with RAY_ENABLE_AUTO_CONNECT=0.
    # It starts no Ray cluster when it names no server.
    assert entrypoint_ray_enabled(PARENT_DIR / model_dir / "external_app.py") is False
    assert _ray_server_names([server("external_judge", "external_app.py")]) == []
    assert _ray_server_names([server("external_judge", "external_app.py"), server("local_judge", "app.py")]) == [
        "local_judge"
    ]
