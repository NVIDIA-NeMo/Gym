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

"""Check the credentials referenced by GitHub workflows and local actions."""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
SECRET_REFERENCE = re.compile(r"\bsecrets\s*(?:\.\s*(\w+)|\[\s*([^\]]*)\])", re.IGNORECASE)


def _secret_names(dot_name: str, index: str, matrix: dict | str) -> list[str]:
    """Resolve direct names and selectors over a literal include-only job matrix."""
    if dot_name:
        return [dot_name]
    if literal := re.fullmatch(r"""(['"])(\w+)\1""", index.strip()):
        return [literal[2]]
    field = re.fullmatch(r"matrix\.(\w+)", index.strip(), re.IGNORECASE)
    if field and isinstance(matrix, dict) and matrix.keys() == {"include"} and isinstance(matrix["include"], list):
        return [row.get(field[1], "") if isinstance(row, dict) else "" for row in matrix["include"]]
    return []


def _credential_violations(node: dict | list | str, matrix: dict | str = "") -> Iterator[str]:
    """Yield inherited secrets and references to personal or retired GitHub credentials."""
    if isinstance(node, dict):
        if node.get("secrets") == "inherit":
            yield "secrets: inherit"
        if isinstance(node.get("strategy"), dict):
            matrix = node["strategy"].get("matrix", "")
        for value in node.values():
            yield from _credential_violations(value, matrix)
    elif isinstance(node, list):
        for item in node:
            yield from _credential_violations(item, matrix)
    elif isinstance(node, str):
        for expression in re.findall(r"\$\{\{(.*?)\}\}", node, flags=re.DOTALL):
            if re.search(r"\btoJSON\s*\(\s*secrets\s*\)", expression, re.IGNORECASE):
                yield "toJSON(secrets)"
            for dot_name, index in SECRET_REFERENCE.findall(expression):
                names = _secret_names(dot_name, index, matrix)
                if not names or not all(isinstance(name, str) and re.fullmatch(r"\w+", name) for name in names):
                    yield "dynamic secret reference"
                else:
                    for name in map(str.upper, names):
                        if (
                            "PAT" in name.split("_")
                            or "PERSONAL_ACCESS_TOKEN" in name
                            or name
                            in {
                                "BOT_KEY",
                                "GYM_PR_APP_PRIVATE_KEY",
                                "PR_APP_PRIVATE_KEY",
                                "PR_AUTOMATION_SIGNING_KEY",
                                "NVSKILLS_CI_DISPATCH_TOKEN",
                            }
                        ):
                            yield name


def test_workflow_credentials() -> None:
    """Check referenced secrets in every workflow and action manifest in the checkout."""
    paths = [*(ROOT / ".github/workflows").glob("*.y*ml"), *(ROOT / ".github/actions").rglob("action.y*ml")]
    violations = []
    for path in sorted(paths):
        relative_path = path.relative_to(ROOT).as_posix()
        definition = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        violations.extend(f"{relative_path}: {violation}" for violation in _credential_violations(definition))
    assert not violations, "\n".join(violations)


def test_membership_workflow_preserves_selected_ref_and_credentials() -> None:
    """Check the membership schedule, the OIDC exchange grant and that no PAT is passed."""
    path = ROOT / ".github/workflows/validate-codeowners-membership.yml"
    membership = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert membership["on"] == {"schedule": [{"cron": "0 13 * * *"}], "workflow_dispatch": ""}
    assert membership["permissions"] == {"contents": "read"}
    job = membership["jobs"]["validate-codeowners-membership"]
    assert job["uses"] == (
        "NVIDIA-NeMo/FW-CI-templates/.github/workflows/_validate_codeowners_membership.yml"
        "@6c566beb85bf6597c6f8653f5136e9eae3eade3f"
    )
    assert "with" not in job and "environment" not in job
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert job["secrets"] == {
        "OIDC_EXCHANGE_URL": "${{ secrets.OIDC_EXCHANGE_URL }}",
        "SLACK_TEAM_CHANNEL_WEBHOOK": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}",
    }


@pytest.mark.parametrize(
    ("expression", "violations"),
    [
        ("toJSON(secrets)", ["toJSON(secrets)"]),
        ("secrets[matrix.name]", ["dynamic secret reference"]),
        ("secrets['GITHUB_PAT']", ["GITHUB_PAT"]),
        ("secrets.BOT_KEY", ["BOT_KEY"]),
        ("secrets.GYM_PR_APP_PRIVATE_KEY", ["GYM_PR_APP_PRIVATE_KEY"]),
        ("secrets.PR_APP_PRIVATE_KEY", ["PR_APP_PRIVATE_KEY"]),
        ("secrets.PR_AUTOMATION_SIGNING_KEY", ["PR_AUTOMATION_SIGNING_KEY"]),
        ("secrets.NVSKILLS_CI_DISPATCH_TOKEN", ["NVSKILLS_CI_DISPATCH_TOKEN"]),
        ("secrets.DOCS_FERN_TOKEN || secrets['PROVIDER_PATH']", []),
    ],
)
def test_secret_expressions(expression: str, violations: list[str]) -> None:
    """Check literal, dynamic and whole-context secret references."""
    assert list(_credential_violations("${{ " + expression + " }}")) == violations


def test_matrix_secret_candidates() -> None:
    """Inspect each provider's selected secret, including added providers."""
    job = {
        "strategy": {"matrix": {"include": [{"key": "FIREWORKS"}, {"key": "GITHUB_PAT"}]}},
        "env": {"MODEL_API_KEY": "${{ secrets[matrix.key] }}"},
    }
    assert list(_credential_violations(job)) == ["GITHUB_PAT"]
