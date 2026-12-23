# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep periodic updates tied to their source run without blocking unrelated docs."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from scripts.harness_conformance import publish


RUN = {
    "id": 12,
    "run_attempt": 2,
    "status": "completed",
    "conclusion": "failure",
    "head_branch": "main",
    "event": "schedule",
    "head_repository": {"full_name": "NVIDIA-NeMo/Gym"},
    "run_started_at": "2026-10-13T08:00:00Z",
}


def actions_api(*, renderer: str, artifacts: tuple[int, ...], filler_jobs: int = 0):
    """Serve run 12's attempt-2 jobs and its artifacts by name, as gh api would."""

    def api(command, **kwargs):
        endpoint = command[-1]
        if "/attempts/2/jobs?" in endpoint:
            jobs = [{"name": f"Unit tests / shard {index}", "conclusion": "success"} for index in range(filler_jobs)]
            renderer_job = {"name": f"Harness conformance (non-blocking) / {publish.RENDERER}", "conclusion": renderer}
            jobs.append(renderer_job)
            page = int(endpoint.rsplit("page=", 1)[1])
            return json.dumps({"jobs": jobs[(page - 1) * 100 : page * 100]})
        name = endpoint.rsplit("?name=", 1)[1]
        uploaded = int(name.rsplit("-", 1)[1]) in artifacts
        return json.dumps({"artifacts": [{"name": name}] if uploaded else []})

    return api


@pytest.fixture
def page(tmp_path):
    page = tmp_path / "reference.mdx"
    page.write_text(f"Introduction\n{publish.BEGIN}\nold measurement\n{publish.END}\nATIF reference\n")
    return page


def test_publish_downloads_one_rendered_artifact_from_exact_attempt(page, monkeypatch):
    commands = []
    block = publish.BEGIN + "\n| pi | Failed |\n" + publish.END

    def download(command, *, check):
        assert check
        commands.append(command)
        (Path(command[command.index("--dir") + 1]) / "table.mdx").write_text(block)

    monkeypatch.setattr(publish.subprocess, "run", download)
    monkeypatch.setattr(publish.subprocess, "check_output", actions_api(renderer="success", artifacts=(1, 2)))
    publish.publish(page=page, run=RUN, repo="NVIDIA-NeMo/Gym")
    assert len(commands) == 1 and "harness-conformance-docs-12-2" in commands[0]
    assert page.read_text() == f"Introduction\n{block}\nATIF reference\n"


@pytest.mark.parametrize("filler_jobs", [0, 150])
def test_publication_only_retry_uses_the_renderers_earlier_attempt(page, monkeypatch, filler_jobs):
    commands = []

    def download(command, *, check):
        commands.append(command)
        (Path(command[command.index("--dir") + 1]) / "table.mdx").write_text(publish.BEGIN + "\n" + publish.END)

    api = actions_api(renderer="success", artifacts=(1,), filler_jobs=filler_jobs)
    monkeypatch.setattr(publish.subprocess, "check_output", api)
    monkeypatch.setattr(publish.subprocess, "run", download)
    publish.publish(page=page, run=RUN, repo="NVIDIA-NeMo/Gym")
    assert len(commands) == 1 and "harness-conformance-docs-12-1" in commands[0]


@pytest.mark.parametrize("renderer", ["failure", "cancelled", "skipped"])
def test_failed_renderer_rerun_rejects_the_older_artifact(page, monkeypatch, capsys, renderer):
    original = page.read_text()
    downloads = []
    monkeypatch.setattr(publish.subprocess, "check_output", actions_api(renderer=renderer, artifacts=(1,)))
    monkeypatch.setattr(publish.subprocess, "run", lambda *a, **kw: downloads.append(a))
    with pytest.raises(ValueError, match="renderer did not succeed in attempt 2"):
        publish.publish(page=page, run=RUN, repo="NVIDIA-NeMo/Gym")
    monkeypatch.setattr(publish, "source_run", lambda **kw: RUN)
    assert publish.main(["--page", str(page), "--run-id", "12", "--run-attempt", "2", "--strict"]) == 2
    assert downloads == [] and page.read_text() == original and "::error::" in capsys.readouterr().err


def test_missing_rendered_artifact_is_rejected(page, monkeypatch):
    monkeypatch.setattr(publish.subprocess, "check_output", actions_api(renderer="success", artifacts=()))
    with pytest.raises(ValueError, match="artifact is missing"):
        publish.publish(page=page, run=RUN, repo="NVIDIA-NeMo/Gym")


def test_default_target_embeds_results_before_the_conformance_guide(tmp_path, monkeypatch):
    original = (publish.ROOT / publish.PAGE).read_text()
    page = tmp_path / publish.PAGE
    page.parent.mkdir(parents=True)
    page.write_text(original)
    block = publish.BEGIN + "\n| Harness | P0 | P1 | P2 |\n| pi | 7/7 | — | — |\n" + publish.END

    def download(command, *, check):
        assert check
        (Path(command[command.index("--dir") + 1]) / "table.mdx").write_text(block)

    monkeypatch.setattr(publish, "ROOT", tmp_path)
    monkeypatch.setattr(publish, "source_run", lambda **kw: RUN)
    monkeypatch.setattr(publish.subprocess, "check_output", actions_api(renderer="success", artifacts=(2,)))
    monkeypatch.setattr(publish.subprocess, "run", download)
    assert publish.main(["--run-id", "12", "--run-attempt", "2", "--strict"]) == 0
    updated = page.read_text()
    assert updated.index("## Results") < updated.index(block) < updated.index("## Inspect rollout evidence")
    assert updated.split(publish.BEGIN)[0] == original.split(publish.BEGIN)[0]
    assert updated.split(publish.END)[1] == original.split(publish.END)[1]


def test_periodic_publication_uses_its_cicd_run_without_latest_lookup(monkeypatch):
    commands = []

    def api(command, **kwargs):
        commands.append(command)
        return json.dumps(RUN)

    monkeypatch.setattr(publish.subprocess, "check_output", api)
    assert publish.source_run(repo="NVIDIA-NeMo/Gym", run_id=12) == RUN
    assert commands == [["gh", "api", "repos/NVIDIA-NeMo/Gym/actions/runs/12"]]


def test_calling_cicd_run_is_eligible_while_it_publishes(monkeypatch):
    running = {**RUN, "status": "in_progress", "conclusion": None}
    monkeypatch.setattr(publish.subprocess, "check_output", lambda *a, **kw: json.dumps(running))
    assert publish.source_run(repo="NVIDIA-NeMo/Gym", run_id=12, run_attempt=2) == running


def test_triggering_attempt_remains_pinned_if_the_run_is_rerun(monkeypatch):
    commands = []

    def api(command, **kwargs):
        commands.append(command)
        return json.dumps(RUN)

    monkeypatch.setattr(publish.subprocess, "check_output", api)
    result = publish.source_run(repo="NVIDIA-NeMo/Gym", run_id=12, run_attempt=2)
    assert result["run_attempt"] == 2
    assert commands == [["gh", "api", "repos/NVIDIA-NeMo/Gym/actions/runs/12/attempts/2"]]


@pytest.mark.parametrize(
    "change",
    [
        {"head_branch": "pull-request/123"},
        {"conclusion": "cancelled"},
        {"status": "queued"},
        {"head_repository": {"full_name": "elsewhere/Gym"}},
        {"event": "push"},
    ],
)
def test_untrusted_or_cancelled_source_runs_are_rejected(monkeypatch, change):
    monkeypatch.setattr(publish.subprocess, "check_output", lambda *a, **kw: json.dumps({**RUN, **change}))
    with pytest.raises(ValueError, match="upstream main"):
        publish.source_run(repo="NVIDIA-NeMo/Gym", run_id=12)


def test_latest_lookup_filters_main_server_side_and_skips_cancelled_runs(monkeypatch):
    commands = []

    def api(command, **kwargs):
        commands.append(command)
        return json.dumps({"workflow_runs": [RUN, {**RUN, "id": 13, "conclusion": "cancelled"}]})

    monkeypatch.setattr(publish.subprocess, "check_output", api)
    assert publish.source_run(repo="NVIDIA-NeMo/Gym", run_id=None)["id"] == 12
    assert all("branch=main" in command[-1] and "status=completed" in command[-1] for command in commands)


@pytest.mark.parametrize("strict", [True, False])
def test_artifact_outage_stops_only_periodic_publication(page, monkeypatch, capsys, strict):
    original = page.read_text()
    monkeypatch.setattr(publish, "source_run", lambda **kw: RUN)

    def missing(**kwargs):
        raise subprocess.CalledProcessError(1, ["gh", "run", "download"])

    monkeypatch.setattr(publish, "publish", missing)
    args = ["--page", str(page), "--run-id", "12"] + (["--strict"] if strict else [])
    assert publish.main(args) == (2 if strict else 0)
    if strict:
        assert page.read_text() == original and "::error::" in capsys.readouterr().err
    else:
        assert "currently unavailable" in page.read_text()
        assert page.read_text().startswith("Introduction") and page.read_text().endswith("ATIF reference\n")
        assert "::warning::" in capsys.readouterr().err


def test_old_release_without_generated_block_can_still_publish(page, monkeypatch):
    page.write_text("Older release documentation\n")

    def missing(**kwargs):
        raise ValueError("no measurement")

    monkeypatch.setattr(publish, "source_run", missing)
    assert publish.main(["--page", str(page)]) == 0
    assert page.read_text() == "Older release documentation\n"


@pytest.mark.parametrize("response", [{**RUN, "head_repository": None}, {}, None])
def test_unexpected_api_responses_do_not_block_ordinary_publication(page, monkeypatch, response):
    monkeypatch.setattr(publish.subprocess, "check_output", lambda *a, **kw: json.dumps(response))
    assert publish.main(["--page", str(page), "--run-id", "12"]) == 0
    assert "currently unavailable" in page.read_text()


@pytest.mark.parametrize("error", [TypeError("unexpected API data"), RuntimeError("unexpected API failure")])
def test_non_strict_boundary_tolerates_unexpected_errors(page, monkeypatch, error):
    def unexpected(**kwargs):
        raise error

    monkeypatch.setattr(publish, "source_run", unexpected)
    assert publish.main(["--page", str(page)]) == 0
    assert "currently unavailable" in page.read_text()
    with pytest.raises(type(error)):
        publish.main(["--page", str(page), "--strict"])


def test_invalid_rendered_artifact_leaves_page_untouched(page, monkeypatch):
    original = page.read_text()

    def invalid(command, **kwargs):
        (Path(command[command.index("--dir") + 1]) / "table.mdx").write_text("content without markers")

    monkeypatch.setattr(publish.subprocess, "check_output", actions_api(renderer="success", artifacts=(2,)))
    monkeypatch.setattr(publish.subprocess, "run", invalid)
    with pytest.raises(ValueError, match="markers"):
        publish.publish(page=page, run=RUN, repo="NVIDIA-NeMo/Gym")
    assert page.read_text() == original


def test_workflow_renders_in_ci_and_publishes_from_trusted_helper():
    root = Path(__file__).resolve().parents[3]
    text = (root / ".github/workflows/publish-fern-docs.yml").read_text()
    workflow = yaml.safe_load(text)
    events = workflow[True]
    assert "workflow_run" not in events and {"push", "workflow_dispatch"} <= set(events)
    assert "tags" not in events["push"]
    assert events["workflow_dispatch"]["inputs"]["tag"]["required"] is False
    assert events["workflow_call"]["inputs"]["periodic"] == {
        "description": "Publish from main with the calling CICD run's harness measurements",
        "type": "boolean",
        "default": False,
    }
    assert events["workflow_call"]["secrets"] == {"OIDC_EXCHANGE_URL": {"required": True}}
    job = workflow["jobs"]["publish"]
    assert "if" not in job
    assert job["permissions"] == {"contents": "read", "actions": "read", "id-token": "write"}
    assert "concurrency" not in workflow and job["concurrency"]["cancel-in-progress"] is False
    checkout = next(s for s in job["steps"] if s.get("name") == "Checkout repository")
    assert checkout["with"]["ref"] == "${{ steps.tag.outputs.sha || (inputs.periodic && 'main') || '' }}"
    helper = next(s for s in job["steps"] if s.get("name") == "Checkout current table publishing helper")
    assert helper["with"]["ref"] == "main" and helper["with"]["persist-credentials"] is False
    insert = next(s for s in job["steps"] if s.get("name") == "Insert rendered harness measurements")
    assert insert["working-directory"] == "./publisher-source"
    assert f'--page "$GITHUB_WORKSPACE/{publish.PAGE}"' in insert["run"]
    assert "--run-id" in insert["run"] and "--strict" in insert["run"]
    assert insert["env"]["PERIODIC"] == "${{ inputs.periodic }}"
    assert insert["env"]["SOURCE_RUN_ID"] == "${{ github.run_id }}"
    assert insert["env"]["SOURCE_RUN_ATTEMPT"] == "${{ github.run_attempt }}"
    assert "--run-attempt" in insert["run"]
    caller = yaml.safe_load((root / ".github/workflows/cicd-main.yml").read_text())["jobs"]
    final = caller["publish_docs"]
    assert set(final["needs"]) == set(caller) - {"publish_docs"}
    assert " ".join(final["if"].split()) == (
        "always() && !cancelled() && github.ref == 'refs/heads/main' && "
        "(github.event_name == 'schedule' || github.event_name == 'workflow_dispatch')"
    )
    assert final["uses"] == "$/.github/workflows/publish-fern-docs.yml"
    assert final["permissions"] == {"contents": "read", "actions": "read", "id-token": "write"}
    assert final["with"] == {"periodic": True}
    assert final["secrets"] == {"OIDC_EXCHANGE_URL": "${{ secrets.OIDC_EXCHANGE_URL }}"}
    probes = yaml.safe_load((root / ".github/workflows/harness-conformance.yml").read_text())
    assert probes["permissions"] == {"contents": "read"}
    report = probes["jobs"]["report"]
    assert report["timeout-minutes"] == 5
    assert report["permissions"] == {"contents": "read", "actions": "read", "checks": "write"}
    assert len(report["steps"]) == 2
    assert "setup_dev" not in str(report["steps"]) and "ci_table" not in str(report["steps"])
    docs = probes["jobs"]["docs_table"]
    assert docs["name"] == publish.RENDERER
    assert docs["needs"] == ["select", "probe"]
    assert docs["permissions"] == {"contents": "read", "actions": "read"}
    assert "always()" in docs["if"] and "schedule" in docs["if"] and "workflow_dispatch" in docs["if"]
    render = next(s for s in docs["steps"] if s.get("name") == "Download and render this attempt's measurements")
    assert "scripts.harness_conformance.ci_table" in render["run"] and "--run-attempt" in render["run"]
    assert "conformance-evidence" not in render["run"]
    upload = docs["steps"][-1]
    assert upload["with"]["name"] == "harness-conformance-docs-${{ github.run_id }}-${{ github.run_attempt }}"


TAG = "refs/tags/docs/v1.2.0"
TAG_COMMIT = "a" * 40
MAIN_HEAD = "b" * 40
RELEASE_HEAD = "c" * 40
OTHER_HEAD = "d" * 40
WIDE_RELEASE_HEAD = "e" * 40
API = "repos/NVIDIA-NeMo/Gym"
FAKE_GH = """#!/usr/bin/env python3
import json, os, sys
with open(os.environ["GH_CALLS"], "a") as calls:
    calls.write(" ".join(sys.argv[1:]) + "\\n")
endpoint = next(arg for arg in sys.argv[2:] if arg.startswith("repos/"))
answer = json.loads(os.environ["GH_ANSWERS"]).get(endpoint)
if answer is None:
    sys.exit("gh: Not Found (HTTP 404)")
print(answer)
"""


def tag_answers(
    *, main_status: str, release_status: str, other_status: str = "diverged", wide_release_status: str = "diverged"
) -> dict[str, str]:
    """Answer gh api like GitHub for a docs tag; protected main, r0.7.0, r0.10.0 and three others may hold it."""
    protected = ["main", "r0.10.0", "r0.7.0", "deploy-release/x", "fake-release/x", "v1-train-client"]
    heads = {"main": MAIN_HEAD, "r0.7.0": RELEASE_HEAD, "r0.10.0": WIDE_RELEASE_HEAD}
    return {
        f"{API}/commits/{TAG}": TAG_COMMIT,
        f"{API}/branches/main": MAIN_HEAD,
        f"{API}/compare/{TAG_COMMIT}...{MAIN_HEAD}": main_status,
        f"{API}/branches?protected=true&per_page=100": "\n".join(f"{n} {heads.get(n, OTHER_HEAD)}" for n in protected),
        f"{API}/compare/{TAG_COMMIT}...{RELEASE_HEAD}": release_status,
        f"{API}/compare/{TAG_COMMIT}...{OTHER_HEAD}": other_status,
        f"{API}/compare/{TAG_COMMIT}...{WIDE_RELEASE_HEAD}": wide_release_status,
    }


def run_tag_step(tmp_path: Path, tag: str, answers: dict[str, str]) -> tuple[subprocess.CompletedProcess, str, str]:
    """Run the publish job's tag verification step against a fake gh; return the result, outputs and calls."""
    root = Path(__file__).resolve().parents[3]
    job = yaml.safe_load((root / ".github/workflows/publish-fern-docs.yml").read_text())["jobs"]["publish"]
    step = next(s for s in job["steps"] if s.get("id") == "tag")
    gh = tmp_path / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    calls = tmp_path / "calls"
    calls.touch()
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GH_TOKEN": "token",
            "GITHUB_REPOSITORY": "NVIDIA-NeMo/Gym",
            "GITHUB_OUTPUT": str(output),
            "GH_CALLS": str(calls),
            "GH_ANSWERS": json.dumps(answers),
            "TAG": tag,
        },
        capture_output=True,
        text=True,
    )
    return result, output.read_text(), calls.read_text()


def test_tag_is_verified_before_the_publish_job_checks_out_its_code():
    root = Path(__file__).resolve().parents[3]
    steps = yaml.safe_load((root / ".github/workflows/publish-fern-docs.yml").read_text())["jobs"]["publish"]["steps"]
    names = [step.get("name") for step in steps]
    verify = steps[names.index("Verify the docs tag commit is on main or a release branch")]
    assert verify["id"] == "tag" and verify["if"] == "inputs.tag != ''"
    assert names.index("Verify the docs tag commit is on main or a release branch") < names.index(
        "Checkout repository"
    )
    assert "inputs.tag" not in steps[names.index("Checkout repository")]["with"]["ref"]
    assert verify["run"].count("select(.protected == true)") == 2


@pytest.mark.parametrize(
    ("main_status", "release_status", "accepted"),
    [
        ("identical", "diverged", True),
        ("ahead", "diverged", True),
        ("diverged", "ahead", True),
        ("behind", "identical", True),
        ("diverged", "diverged", False),
        ("behind", "behind", False),
    ],
)
def test_tag_publishes_only_a_commit_on_main_or_a_release_branch(tmp_path, main_status, release_status, accepted):
    answers = tag_answers(main_status=main_status, release_status=release_status)
    result, output, calls = run_tag_step(tmp_path, TAG, answers)

    assert (result.returncode == 0) == accepted, result.stdout + result.stderr
    assert output == (f"sha={TAG_COMMIT}\n" if accepted else "")
    assert calls.splitlines()[0] == f"api {API}/commits/{TAG} --jq .sha"
    assert ("branches?protected=true" in calls) == (main_status not in ("identical", "ahead"))
    if not accepted:
        assert "::error::The docs tag must point to a commit on main or a release branch." in result.stdout


def test_tag_on_a_protected_branch_that_is_not_main_or_a_release_branch_is_refused(tmp_path):
    answers = tag_answers(main_status="diverged", release_status="diverged", other_status="ahead")
    result, output, calls = run_tag_step(tmp_path, TAG, answers)

    assert result.returncode != 0 and output == ""
    assert "::error::The docs tag must point to a commit on main or a release branch." in result.stdout
    assert OTHER_HEAD not in calls


def test_tag_on_a_release_branch_with_multi_digit_parts_is_accepted(tmp_path):
    answers = tag_answers(main_status="diverged", release_status="diverged", wide_release_status="ahead")
    result, output, _ = run_tag_step(tmp_path, TAG, answers)

    assert result.returncode == 0, result.stdout + result.stderr
    assert output == f"sha={TAG_COMMIT}\n"


def test_tag_on_an_unprotected_main_is_refused(tmp_path):
    answers = tag_answers(main_status="identical", release_status="diverged")
    answers[f"{API}/branches/main"] = ""
    result, output, calls = run_tag_step(tmp_path, TAG, answers)

    assert result.returncode != 0 and output == ""
    assert f"compare/{TAG_COMMIT}...{MAIN_HEAD}" not in calls


def test_tag_that_resolves_to_no_commit_is_refused(tmp_path):
    answers = tag_answers(main_status="identical", release_status="identical")
    del answers[f"{API}/commits/{TAG}"]
    result, output, calls = run_tag_step(tmp_path, TAG, answers)

    assert result.returncode != 0 and output == ""
    assert "::error::The docs tag does not resolve to a commit." in result.stdout
    assert "compare" not in calls


@pytest.mark.parametrize(
    "tag",
    ["refs/heads/main", "docs/v1.2.0", "refs/tags/docs/v1 2", "refs/tags/docs/v1;ls", "refs/tags/docs/v1/../main"],
)
def test_malformed_tag_is_refused_without_api_calls_or_echo(tmp_path, tag):
    result, output, calls = run_tag_step(
        tmp_path, tag, tag_answers(main_status="identical", release_status="identical")
    )

    assert result.returncode != 0 and output == "" and calls == ""
    assert "::error::Input tag must be a docs tag ref" in result.stdout
    assert tag not in result.stdout + result.stderr
