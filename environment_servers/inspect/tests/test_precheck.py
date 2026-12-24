# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every reason the pre-run check can give, and that a worker gives it before any model call."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from environment_servers.inspect.inspect_worker import precheck, task_loading
from environment_servers.inspect.inspect_worker.precheck import Finding
from environment_servers.inspect.tests.conftest import TOY_TASKS, prepare, requires_worker, toy_ref


CURATED = {"kind": "package", "package": "inspect_evals", "name": "bbq", "task_args": {}}
THIRD_PARTY = {"kind": "package", "package": "some_evals", "name": "quiz", "task_args": {}}
FILE = {"kind": "file", "file": "/work/quiz.py", "name": "quiz", "task_args": {}}
PLAIN = {"name": "quiz", "sandbox": False, "model_roles": {}}


class GatedRepoError(Exception):
    """Named as the Hugging Face error a gated dataset raises."""


def _task(spec: dict, facts: dict, *, roles: list[str] = (), judge: bool = False) -> tuple[list, list]:
    return precheck.check_task(spec, facts, mapped_roles=list(roles), has_judge_model_server=judge)


def _gated() -> list[Finding]:
    try:
        try:
            raise GatedRepoError(
                "Access to dataset org/quiz is restricted. Visit https://hub.example/org/quiz to ask."
            )
        except GatedRepoError as cause:
            raise RuntimeError("could not load the dataset") from cause
    except RuntimeError as error:
        found = task_loading._gated_dataset(error)
    return [Finding(found.code, str(found), found.fix)]


def _not_listable() -> list[Finding]:
    with pytest.raises(task_loading.TaskLoadError) as raised:
        task_loading.listable_samples(SimpleNamespace(sample_source=object(), dataset=[]))
    return [Finding(raised.value.code, str(raised.value), raised.value.fix)]


# code -> the findings of a case that must produce it.
STOPS: dict[str, Callable[[], list[Finding]]] = {
    "inspect_ai_below_floor": lambda: precheck.check_version("0.3.100")[0],
    "sandbox_required": lambda: _task(CURATED, {**PLAIN, "sandbox": True})[0],
    "model_not_routed": lambda: _task(CURATED, {**PLAIN, "model_roles": {"critic": "anthropic/some-model"}})[0],
    "dataset_access_required": _gated,
    "dataset_not_listable": _not_listable,
    "untrusted_package": lambda: precheck.check_settings(THIRD_PARTY, worker_location="host", trusted=False),
    "sandbox_worker_unavailable": lambda: precheck.check_settings(CURATED, worker_location="sandbox", trusted=True),
}
NOTICES: dict[str, Callable[[], list[Finding]]] = {
    "eval_names_judge": lambda: _task(CURATED, {**PLAIN, "model_roles": {"grader": "openai/gpt-4o"}}, judge=True)[1],
    "inspect_ai_above_tested": lambda: precheck.check_version("0.99.0")[1],
    "harbor_wrapped_task": lambda: _task({**THIRD_PARTY, "package": "inspect_harbor"}, PLAIN)[1],
}


def test_every_reason_of_the_check_has_a_case_here():
    assert set(STOPS) == set(precheck.STOP_CODES)
    assert set(NOTICES) == set(precheck.NOTICE_CODES)


@pytest.mark.parametrize("code", sorted(STOPS))
def test_stop_reason_names_what_was_found_and_how_to_fix_it(code: str):
    findings = STOPS[code]()
    assert [finding.code for finding in findings] == [code]
    assert findings[0].message
    assert findings[0].fix


@pytest.mark.parametrize("code", sorted(NOTICES))
def test_notice_lets_the_run_go_ahead(code: str):
    assert [finding.code for finding in NOTICES[code]()] == [code]
    # The same case gives no reason to stop.
    if code == "inspect_ai_above_tested":
        assert precheck.check_version("0.99.0")[0] == []


def test_the_supported_range_itself_passes_without_a_notice():
    assert precheck.check_version(precheck.SUPPORTED_FLOOR) == ([], [])
    assert precheck.check_version(precheck.TESTED_CEILING) == ([], [])
    assert precheck.check_version(precheck.TESTED_CEILING + ".dev1") == ([], [])


def test_the_curated_suite_runs_on_the_host_without_the_trust_flag_and_nothing_else_does():
    assert precheck.check_settings(CURATED, worker_location="host", trusted=False) == []
    assert precheck.check_settings(THIRD_PARTY, worker_location="host", trusted=True) == []
    for spec in (THIRD_PARTY, FILE):
        assert [finding.code for finding in precheck.check_settings(spec, worker_location="host", trusted=False)] == [
            "untrusted_package"
        ]


def test_a_mapped_role_is_routed_and_a_role_without_a_judge_server_is_not():
    facts = {**PLAIN, "model_roles": {"grader": "openai/gpt-4o", "critic": "anthropic/some-model"}}
    # Both roles mapped to Model Servers: nothing to report.
    assert _task(CURATED, facts, roles=["grader", "critic"]) == ([], [])
    # An OpenAI-compatible role model with no judge Model Server cannot be routed either.
    stops, notices = _task(CURATED, {**PLAIN, "model_roles": {"grader": "openai/gpt-4o"}})
    assert [finding.code for finding in stops] == ["model_not_routed"]
    assert "judge_model_server" in stops[0].fix
    assert notices == []


def test_a_model_call_found_while_running_is_reported_as_not_routed():
    by_name = precheck.unrouted_call("openai/gpt-4o-mini")
    assert by_name.code == "model_not_routed"
    assert "judge_model_server" in by_name.fix
    other_provider = precheck.unrouted_call("ollama/llama3")
    assert other_provider.code == "model_not_routed"
    assert "ollama/llama3" in other_provider.message


def _stopped(tmp_path: Path, task: str, **settings) -> list[str]:
    message = prepare(tmp_path, task, **settings)
    assert message["type"] == "stopped", message
    assert not (tmp_path / "prepare" / "samples.jsonl").exists()
    return [finding["code"] for finding in message["findings"]]


@requires_worker
def test_a_worker_stops_a_task_that_needs_a_sandbox(tmp_path: Path):
    assert _stopped(tmp_path, toy_ref("toy_sandbox")) == ["sandbox_required"]


@requires_worker
def test_a_worker_stops_a_task_whose_model_role_cannot_be_routed(tmp_path: Path):
    assert _stopped(tmp_path, toy_ref("toy_task_role")) == ["model_not_routed"]


@requires_worker
def test_a_worker_stops_a_task_that_generates_its_samples_while_it_runs(tmp_path: Path):
    assert _stopped(tmp_path, toy_ref("toy_generated")) == ["dataset_not_listable"]


@requires_worker
def test_a_worker_refuses_an_untrusted_file_before_importing_it(tmp_path: Path):
    marker = tmp_path / "imported"
    task_file = tmp_path / "side_effect.py"
    task_file.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n" + TOY_TASKS.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    assert _stopped(tmp_path, f"inspect:{task_file}@toy", trusted=False) == ["untrusted_package"]
    assert not marker.exists()
    # With the flag the same file loads, which is what runs its code.
    assert prepare(tmp_path, f"inspect:{task_file}@toy", trusted=True)["type"] == "prepared"
    assert marker.read_text() == "ran"


@requires_worker
def test_a_worker_refuses_to_run_anywhere_but_the_host(tmp_path: Path):
    assert _stopped(tmp_path, toy_ref("toy"), worker_location="sandbox") == ["sandbox_worker_unavailable"]


@requires_worker
def test_prepare_reports_the_versions_and_facts_a_result_records(tmp_path: Path):
    message = prepare(tmp_path, toy_ref("toy_epochs"), task_args={"count": 2})
    assert message["type"] == "prepared"
    assert message["count"] == 2
    assert message["facts"]["epochs"] == 2
    assert message["facts"]["sandbox"] is False
    assert precheck.version_tuple(message["versions"]["inspect_ai"]) >= precheck.version_tuple(
        precheck.SUPPORTED_FLOOR
    )
    assert all(len(row["task_input"]["sample_hash"]) == 64 for row in message["rows"])


def test_the_untrusted_package_stop_never_shows_the_credential_of_a_package_address():
    secret = "ghp_a_token_that_must_not_be_shown"
    packages = [f"my-evals @ git+https://{secret}@example.com/org/my-evals", f"https://user:p@{secret}@host/pkg.whl"]

    [stop] = precheck.check_settings(CURATED, worker_location="host", trusted=False, worker_packages=packages)

    assert stop.code == "untrusted_package"
    assert secret not in stop.text()
    assert "git+https://***@example.com/org/my-evals" in stop.message and "https://***@host/pkg.whl" in stop.message
