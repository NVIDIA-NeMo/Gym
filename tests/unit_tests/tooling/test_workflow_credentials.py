# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the credentials referenced by GitHub workflows and local actions."""

import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
SECRET_REFERENCE = re.compile(r"\bsecrets\s*(?:\.\s*(\w+)|\[\s*([^\]]*)\])", re.IGNORECASE)
EXTERNAL_CREDENTIALS = {
    (".github/workflows/cicd-main.yml", "pre-flight"): (
        "NVIDIA-NeMo/FW-CI-templates/.github/workflows/_cicd_preflight.yml",
        {"NVIDIA_MANAGEMENT_ORG_PAT": "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}"},
    ),
    (".github/workflows/community-bot.yml", "community-bot"): (
        "NVIDIA-NeMo/FW-CI-templates/.github/workflows/_community_label.yml",
        {"NVIDIA_MANAGEMENT_ORG_PAT": "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}"},
    ),
    (".github/workflows/suggest-reviewers.yml", "suggest-reviewers"): (
        "NVIDIA-NeMo/FW-CI-templates/.github/workflows/_suggest_reviewers.yml",
        {"PR_AUTOMATION_SIGNING_KEY": "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}"},
    ),
    (".github/workflows/suggest-reviewers.yml", "suggest-reviewers-selected-ref"): (
        "NVIDIA-NeMo/FW-CI-templates/.github/workflows/_suggest_reviewers.yml",
        {"BOT_KEY": "${{ secrets.GYM_PR_APP_PRIVATE_KEY }}"},
    ),
    (".github/workflows/validate-codeowners-membership.yml", "validate-codeowners-membership"): (
        "NVIDIA-NeMo/FW-CI-templates/.github/workflows/_validate_codeowners_membership.yml",
        {
            "ROSTER_TOKEN": "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}",
            "PR_AUTOMATION_SIGNING_KEY": "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}",
            "MEMBERSHIP_APP_PRIVATE_KEY": (
                "${{ needs.select-credential.outputs.source == 'repository' && secrets.GYM_PR_APP_PRIVATE_KEY || '' }}"
            ),
        },
    ),
    (".github/workflows/request-nvskills-ci.yml", "request"): (
        "NVIDIA/skills/.github/workflows/team-request.yml",
        {"NVSKILLS_CI_DISPATCH_TOKEN": "${{ secrets.NVSKILLS_CI_DISPATCH_TOKEN }}"},
    ),
}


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


def _workflow_violations(path: str, definition: dict) -> Iterator[str]:
    """Exclude an explicitly approved binding only at its designated external call site."""
    for (workflow, job_id), (callee, allowed) in EXTERNAL_CREDENTIALS.items():
        if path != workflow:
            continue
        jobs = definition.get("jobs", {})
        job = jobs.get(job_id, {})
        bindings = job.get("secrets", {})
        if job.get("uses", "").partition("@")[0] == callee and isinstance(bindings, dict):
            remaining = {key: value for key, value in bindings.items() if key not in allowed or value != allowed[key]}
            definition = {**definition, "jobs": {**jobs, job_id: {**job, "secrets": remaining}}}
    yield from _credential_violations(definition)


def test_workflow_credentials() -> None:
    """Check referenced secrets in every workflow and action manifest in the checkout."""
    paths = [*(ROOT / ".github/workflows").glob("*.y*ml"), *(ROOT / ".github/actions").rglob("action.y*ml")]
    violations = []
    for path in sorted(paths):
        relative_path = path.relative_to(ROOT).as_posix()
        definition = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        violations.extend(
            f"{relative_path}: {violation}" for violation in _workflow_violations(relative_path, definition)
        )
    assert not violations, "\n".join(violations)


def test_reviewer_workflow_uses_the_protected_app() -> None:
    """Use the protected App after checking the reviewer handoff."""
    workflows = ROOT / ".github/workflows"
    reviewers = yaml.load((workflows / "suggest-reviewers.yml").read_text(), Loader=yaml.BaseLoader)
    ci_name = yaml.load((workflows / "cicd-main.yml").read_text(), Loader=yaml.BaseLoader)["name"]
    assert set(reviewers["on"]) == {"workflow_run", "workflow_dispatch"}
    assert reviewers["on"]["workflow_run"] == {
        "workflows": [ci_name],
        "types": ["requested"],
        "branches": ["pull-request/[0-9]+"],
    }
    route = reviewers["jobs"]["route-reviewers"]
    writer = reviewers["jobs"]["suggest-reviewers"]
    assert reviewers["concurrency"] == {
        "group": (
            "${{ github.event_name == 'workflow_dispatch' && format('{0}-{1}', github.workflow, "
            "inputs.pr_number || github.ref) || format('route-{0}-{1}', github.workflow, github.run_id) }}"
        ),
        "cancel-in-progress": "true",
    }
    assert "concurrency" not in route
    assert reviewers["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert "secrets" not in route and "permissions" not in route
    assert route["outputs"] == {
        "protected-handoff": "${{ steps.source.outputs.protected-handoff }}",
        "selected-ref": "${{ steps.dispatch.outputs.selected-ref }}",
    }
    dispatch, source = route["steps"]
    assert dispatch["id"] == "dispatch" and dispatch["if"] == "github.event_name == 'workflow_dispatch'"
    assert dispatch["env"] == {"DEFAULT_BRANCH": "${{ github.event.repository.default_branch }}"}
    assert source == {
        "id": "source",
        "if": "steps.dispatch.outputs.selected-ref != 'true'",
        "uses": writer["uses"].replace(
            ".github/workflows/_suggest_reviewers.yml", ".github/actions/verify-review-context"
        ),
        "with": {"operation": "reviewer-handoff", "pr-number": "${{ inputs.pr_number }}"},
    }
    assert writer["needs"] == "route-reviewers"
    assert writer["if"] == "needs.route-reviewers.outputs.protected-handoff == 'true'"
    assert writer["permissions"] == {"contents": "read", "pull-requests": "write"}
    assert writer["concurrency"] == {
        "group": (
            "${{ github.event_name == 'workflow_run' && format('{0}-refs/heads/{1}', github.workflow, "
            "github.event.workflow_run.head_branch) || format('writer-{0}-{1}', github.workflow, github.run_id) }}"
        ),
        "cancel-in-progress": "true",
    }
    assert writer["secrets"] == {
        "PR_AUTOMATION_SIGNING_KEY": "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}",
        "SLACK_TEAM_CHANNEL_WEBHOOK": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}",
    }
    assert writer["with"] == {
        "pr_number": "${{ inputs.pr_number }}",
        "protected-pr-app": "true",
    }


@pytest.mark.parametrize(
    ("ref", "selected"),
    [
        ("refs/heads/main", False),
        ("refs/heads/MAIN", True),
        ("refs/heads/topic", True),
        ("refs/heads/pull-request/42", True),
        ("refs/tags/main", True),
        ("refs/tags/v1", True),
    ],
)
def test_manual_reviewer_dispatch_uses_the_selected_ref(ref: str, selected: bool, tmp_path: Path) -> None:
    """Keep every manual branch and tag outside the exact default branch on the selected ref."""
    workflow = yaml.load((ROOT / ".github/workflows/suggest-reviewers.yml").read_text(), Loader=yaml.BaseLoader)
    dispatch = workflow["jobs"]["route-reviewers"]["steps"][0]
    output = tmp_path / "output"
    output.touch()
    subprocess.run(
        ["bash", "-eu", "-o", "pipefail", "-c", dispatch["run"]],
        env={"DEFAULT_BRANCH": "main", "GITHUB_REF": ref, "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    assert output.read_text().splitlines() == (["selected-ref=true"] if selected else [])


def test_selected_ref_reviewer_job_uses_the_gym_app() -> None:
    """Retain the pinned reviewer implementation and its existing credential on manual alternate refs."""
    workflow = yaml.load((ROOT / ".github/workflows/suggest-reviewers.yml").read_text(), Loader=yaml.BaseLoader)
    assert workflow["jobs"]["suggest-reviewers-selected-ref"] == {
        "needs": "route-reviewers",
        "if": "github.event_name == 'workflow_dispatch' && needs.route-reviewers.outputs.selected-ref == 'true'",
        "permissions": {"contents": "read", "pull-requests": "write"},
        "uses": workflow["jobs"]["suggest-reviewers"]["uses"],
        "with": {"pr_number": "${{ inputs.pr_number }}", "app-id": "${{ vars.GYM_PR_APP_ID }}"},
        "secrets": {
            "BOT_KEY": "${{ secrets.GYM_PR_APP_PRIVATE_KEY }}",
            "SLACK_TEAM_CHANNEL_WEBHOOK": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}",
        },
    }


@pytest.mark.parametrize(
    ("ref", "source"),
    [
        ("refs/heads/main", "environment"),
        ("refs/heads/Main", "repository"),
        ("refs/heads/r0.5.0", "repository"),
        ("refs/heads/pull-request/42", "repository"),
        ("refs/tags/main", "repository"),
    ],
)
def test_membership_workflow_preserves_selected_ref_and_credentials(ref: str, source: str, tmp_path: Path) -> None:
    """Run the actual ref selector and verify the signer, roster and alert bindings."""
    path = ROOT / ".github/workflows/validate-codeowners-membership.yml"
    membership = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert membership["on"] == {"schedule": [{"cron": "0 13 * * *"}], "workflow_dispatch": ""}
    route = membership["jobs"]["select-credential"]
    assert route["permissions"] == {} and "secrets" not in route
    assert route["outputs"] == {"source": "${{ steps.select.outputs.source }}"}
    (select,) = route["steps"]
    assert select["id"] == "select" and select["env"] == {
        "DEFAULT_BRANCH": "${{ github.event.repository.default_branch }}"
    }
    output = tmp_path / "output"
    subprocess.run(
        ["bash", "-eu", "-o", "pipefail", "-c", select["run"]],
        env={"DEFAULT_BRANCH": "main", "GITHUB_REF": ref, "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    assert output.read_text().splitlines() == ["source=" + source]
    job = membership["jobs"]["validate-codeowners-membership"]
    assert job["needs"] == "select-credential"
    assert job["uses"] == (
        "NVIDIA-NeMo/FW-CI-templates/.github/workflows/_validate_codeowners_membership.yml"
        "@60ab30e64eef6e68648a3c6c31c7521ac686420b"
    )
    assert job["with"] == {
        "protected-pr-app": "${{ needs.select-credential.outputs.source == 'environment' }}",
        "membership_app_id": "${{ needs.select-credential.outputs.source == 'repository' && vars.GYM_PR_APP_ID || '' }}",
    }
    assert job["secrets"] == {
        "PR_AUTOMATION_SIGNING_KEY": "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}",
        "MEMBERSHIP_APP_PRIVATE_KEY": (
            "${{ needs.select-credential.outputs.source == 'repository' && secrets.GYM_PR_APP_PRIVATE_KEY || '' }}"
        ),
        "ROSTER_TOKEN": "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}",
        "SLACK_TEAM_CHANNEL_WEBHOOK": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}",
    }
    job["secrets"]["MEMBERSHIP_APP_PRIVATE_KEY"] = "${{ secrets.GYM_PR_APP_PRIVATE_KEY }}"
    assert list(_workflow_violations(".github/workflows/validate-codeowners-membership.yml", membership)) == [
        "GYM_PR_APP_PRIVATE_KEY"
    ]


def test_guardwords_receives_only_its_catalog_deploy_key() -> None:
    """Keep broader App credentials out of the Guardwords scanner."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/guardwords-check.yml").read_text())
    assert workflow["jobs"]["guardwords-check"]["secrets"] == {
        "GUARDWORDS_DEPLOY_KEY": "${{ secrets.GUARDWORDS_DEPLOY_KEY }}",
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


@pytest.mark.parametrize(
    ("path", "job_id", "parameter", "reference"),
    [
        (path, job_id, name, value)
        for (path, job_id), (_, bindings) in EXTERNAL_CREDENTIALS.items()
        for name, value in bindings.items()
    ],
)
def test_external_credential_is_limited_to_its_call_site(
    path: str, job_id: str, parameter: str, reference: str
) -> None:
    """Other jobs, aliases, files and callees must not inherit an integration exception."""
    callee, _ = EXTERNAL_CREDENTIALS[path, job_id]
    (secret,) = _credential_violations(reference)
    other_parameter = secret if secret != parameter else "OTHER"
    job = {"uses": callee + "@main", "secrets": {parameter: reference, other_parameter: reference}}
    workflow = {"jobs": {job_id: job, "extra": {"steps": [{"env": {"TOKEN": reference}}]}}}
    assert list(_workflow_violations(path, workflow)) == [secret] * 2
    assert list(_workflow_violations(".github/workflows/other.yml", workflow)) == [secret] * 3
    job["uses"] = "./.github/workflows/other.yml"
    assert list(_workflow_violations(path, workflow)) == [secret] * 3
