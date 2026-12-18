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
import re
import tomllib
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[3]
OPENCODE_CONFIG = REPO / "benchmarks/nl2repobench/opencode_sandboxed_agent.yaml"
OPENHANDS_CONFIG = REPO / "benchmarks/nl2repobench/openhands.yaml"


def test_the_shipped_preset_references_no_private_runtime() -> None:
    text = OPENCODE_CONFIG.read_text()
    agent = yaml.safe_load(text)["nl2repobench_opencode_sandboxed_agent"]["responses_api_agents"][
        "opencode_sandboxed_agent"
    ]

    assert "/mnt/s3-data" not in text
    # with the fields unset the agent downloads the installer, which is what open-egress modes need
    assert not agent.get("remote_opencode_install_script_path")
    assert not agent.get("remote_opencode_binary_path")
    assert not agent.get("preinstalled_opencode")
    assert not agent.get("require_opencode_runtime")


# Upstream NL2RepoBench's tasks (the cache prepare.py writes is not in the repository), and the PyPI distribution of
# each whose name differs from its task ID.
_UPSTREAM_TASKS = (
    "aiofiles arguably arxiv-mcp-server asteval autojump autopep8 autorccar binaryalert bleach boltons boto box cachier "
    "cerberus cherry cookiecutter coverage_shield databases dbutils decouple deepdiff deslib dictdatabase docopt-ng "
    "emoji fastapi-users flask-restful flasky freezegun frontmatter ftfy funcy fuzzywuzzy gitingest "
    "google-images-download graphneuralnetwork humanize icecream ipytest jinja jsonlines justext markdownify markupsafe "
    "math-verify mechanicalsoup mootdx more-Itertools paillier pandarallel parse pathlib2 pdfplumber-stable plac pss "
    "pyautogui pyjwt pylama pyperclip pypinyin pyquery pysondb-v2 pytest-cov pytestify python-dotenv python-fsutil "
    "python-jose python-pathspec python-patterns pythonprojecttemplate python-pytest-cases python-slugify "
    "pytorch-grad-cam pytz records requests-html retrying rich-click schedule-master schema six sklearn "
    "sortedcontainers sqlparse stable-baselines3 stamina structlog synthetic tablib tenacity tinydb tqdm trimming "
    "tsfresh typing_extensions uiautomator unidecode unittest-parametrize verifiers voluptuous wifiphisher wsgidav xlrd "
    "ydata-profiling"
).split()
_TASK_DISTRIBUTIONS = {
    "boto": "boto3",
    "box": "python-box",
    "decouple": "python-decouple",
    "frontmatter": "python-frontmatter",
    "jinja": "jinja2",
    "paillier": "phe",
    "pdfplumber-stable": "pdfplumber",
    "python-pathspec": "pathspec",
    "pythonprojecttemplate": "fastvector",
    "pytorch-grad-cam": "grad-cam",
    "schedule-master": "schedule",
    "sklearn": "scikit-learn",
    "synthetic": "synthetic-data-kit",
    "trimming": "csv-trimming",
}


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _openhands_runtime_distributions() -> set[str]:
    """Every distribution the OpenHands runtime installs on Linux, from openhands_agent's lock: the dependency closure
    of the runtime's requirements, extras included."""
    from responses_api_agents.openhands_agent.sandbox import RUNTIME

    lock = tomllib.loads((REPO / "responses_api_agents/openhands_agent/uv.lock").read_text())
    packages: dict[str, list[dict]] = {}
    for package in lock["package"]:
        packages.setdefault(_normalize(package["name"]), []).append(package)
    other_platforms = ("sys_platform == 'win32'", "sys_platform == 'darwin'", "platform_system == 'Windows'")
    pending = [
        (_normalize(re.split(r"[=@\s\[]", requirement, maxsplit=1)[0]), ()) for requirement in RUNTIME.requirements
    ]
    seen: set[tuple[str, tuple[str, ...]]] = set()
    while pending:
        name, extras = pending.pop()
        if (name, extras) in seen:
            continue
        seen.add((name, extras))
        for package in packages.get(name, []):
            dependencies = list(package.get("dependencies", []))
            for extra in extras:
                dependencies += package.get("optional-dependencies", {}).get(extra, [])
            for dependency in dependencies:
                marker = dependency.get("marker", "")
                if any(platform in marker for platform in other_platforms) and "linux" not in marker:
                    continue
                pending.append((_normalize(dependency["name"]), tuple(dependency.get("extra", []))))
    return {name for name, _ in seen}


def test_the_openhands_preset_gives_no_clean_score_to_the_tasks_whose_packages_its_runtime_installs() -> None:
    """openhands_agent uploads its runtime after the resources server's target scrubs, so a task whose own package is
    in that runtime can read its implementation: it gets no clean score."""
    server = yaml.safe_load(OPENHANDS_CONFIG.read_text())["nl2repobench_opencode_resources_server"][
        "resources_servers"
    ]["nl2repobench"]
    runtime = _openhands_runtime_distributions()
    in_runtime = {task for task in _UPSTREAM_TASKS if _normalize(_TASK_DISTRIBUTIONS.get(task, task)) in runtime}

    assert "pyperclip" in in_runtime and "sortedcontainers" in in_runtime  # the check sees extras and nested deps
    assert in_runtime <= set(server["clean_exclude_tasks"])
    # and the OpenCode preset keeps the server's default
    opencode = yaml.safe_load(OPENCODE_CONFIG.read_text())["nl2repobench_opencode_resources_server"][
        "resources_servers"
    ]
    assert "clean_exclude_tasks" not in opencode["nl2repobench"]


def test_the_openhands_preset_runs_openhands_agent_and_the_server_allows_it() -> None:
    config = yaml.safe_load(OPENHANDS_CONFIG.read_text())
    assert "openhands_agent" in config["nl2repobench_openhands_agent"]["responses_api_agents"]
    assert (
        config["nl2repobench_environment_server"]["environment_servers"]["single_agent_turn_legacy"]["agent_server"][
            "name"
        ]
        == "nl2repobench_openhands_agent"
    )
    shared = yaml.safe_load(
        (OPENHANDS_CONFIG.parents[2] / "resources_servers/nl2repobench/configs/nl2repobench.yaml").read_text()
    )
    assert (
        "openhands_agent"
        in shared["nl2repobench_resources_server"]["resources_servers"]["nl2repobench"]["allowed_agents"]
    )
