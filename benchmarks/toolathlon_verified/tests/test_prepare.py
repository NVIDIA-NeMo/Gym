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

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmarks.toolathlon_verified import prepare as prepare_module
from benchmarks.toolathlon_verified.prepare import AGENT_WORKSPACE, PINNED_COMMIT, account_lock, prepare
from resources_servers.toolathlon_verified.app import ToolathlonSeedRequest, ToolathlonVerifyRequest
from resources_servers.toolathlon_verified.checkout import head_commit
from resources_servers.toolathlon_verified.sandbox import AGENT_WORKSPACE as SERVER_AGENT_WORKSPACE
from resources_servers.toolathlon_verified.task_data import TaskData


def tool(name: str) -> dict:
    return {"name": name, "description": f"{name} description", "parameters": {"type": "object", "properties": {}}}


CATALOG = {
    "servers": {
        "filesystem": [tool("filesystem_read_file"), tool("filesystem_write_file")],
        "github": [tool("github_create_repository")],
        "emails": [tool("emails_send_email")],
    },
    "local_tools": {"claim_done": [tool("local_claim_done")], "python_execute": [tool("local_python_execute")]},
    "local_tool_aliases": {"local-claim_done": "local_claim_done", "local-python-execute": "local_python_execute"},
    "errors": {"snowflake": "did not connect within 240s"},
    "checkout_commit": PINNED_COMMIT,
}
TASKS = {
    "tidy-desk": (["filesystem"], ["claim_done", "python_execute", "manage_context", "history"]),
    "make-repo": (["filesystem", "github"], ["claim_done", "handle_overlong_tool_outputs"]),
    "fork-repo": (["github"], ["claim_done"]),
    "query-sales": (["snowflake"], ["claim_done"]),
    "send-mail": (["filesystem", "emails"], ["claim_done"]),
}


@pytest.fixture
def checkout(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(prepare_module, "EXPECTED_TASKS", len(TASKS))
    monkeypatch.setattr(prepare_module, "head_commit", lambda _checkout: PINNED_COMMIT)
    collection = tmp_path / "Toolathlon" / "tasks" / "finalpool"
    for task, (servers, local_tools) in TASKS.items():
        (collection / task / "docs").mkdir(parents=True)
        (collection / task / "task_config.json").write_text(
            json.dumps({"needed_mcp_servers": servers, "needed_local_tools": local_tools})
        )
        (collection / task / "docs" / "task.md").write_text(f"Please {task}.")
        (collection / task / "docs" / "agent_system_prompt.md").write_text(
            "Accessible workspace directory: !!<<<<||||workspace_dir||||>>>>!!\n"
            "Now is !!<<<<||||time||||>>>>!!. Call the `local-claim_done` tool when done; local-claim_done-x is not a tool."
        )
    (collection / "task_conflict.json").write_text(json.dumps({"conflict_groups": [["make-repo", "fork-repo"]]}))
    (tmp_path / "catalog.json").write_text(json.dumps(CATALOG))
    return tmp_path / "Toolathlon"


def rows(path: Path) -> dict[str, dict]:
    return {row["task_id"]: row for row in map(json.loads, path.read_text().splitlines())}


def test_rows_carry_the_upstream_prompt_the_tasks_tools_and_what_the_server_needs(checkout, tmp_path, capsys) -> None:
    output = prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl")
    prepared = rows(output)
    assert sorted(prepared) == ["fork-repo", "make-repo", "tidy-desk"]
    row = prepared["tidy-desk"]
    system, user = row["responses_create_params"]["input"]
    assert system["role"] == "system" and user == {"role": "user", "content": "Please tidy-desk."}
    assert f"Accessible workspace directory: {AGENT_WORKSPACE}\n" in system["content"]
    assert "!!<<<<" not in system["content"]
    # Tool names read as the model sees them, and only whole names are rewritten.
    assert "Call the `local_claim_done` tool when done; local-claim_done-x is not a tool." in system["content"]
    assert system["content"].endswith("as the user will not provide any further information.")
    # The context tools of the upstream scaffold are not offered.
    names = ["filesystem_read_file", "filesystem_write_file", "local_claim_done", "local_python_execute"]
    assert [tool["name"] for tool in row["responses_create_params"]["tools"]] == names
    assert row["responses_create_params"]["tools"][0] == {
        "type": "function",
        "name": "filesystem_read_file",
        "description": "filesystem_read_file description",
        "parameters": {"type": "object", "properties": {}},
        "strict": False,
    }
    assert row["verifier_metadata"] == {
        "task_id": "tidy-desk",
        "tools": names,
        "mcp_servers": ["filesystem"],
        "local_tools": ["claim_done", "python_execute"],
        "local_services": [],
        "account_lock": None,
        "checkout_commit": PINNED_COMMIT,
    }
    printed = capsys.readouterr().out
    assert "wrote 3 of 5 tasks" in printed
    assert "left out query-sales: the tool catalog has no tools for ['snowflake']" in printed
    assert "left out send-mail: needs the local services of ['emails']" in printed


def test_local_service_tasks_are_prepared_only_on_request(checkout, tmp_path, monkeypatch) -> None:
    prepared = rows(
        prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl", include_local_service_tasks=True)
    )
    assert prepared["send-mail"]["verifier_metadata"]["local_services"] == ["emails"]
    assert prepared["send-mail"]["verifier_metadata"]["account_lock"] == "send-mail"
    monkeypatch.setenv("TOOLATHLON_INCLUDE_LOCAL_SERVICE_TASKS", "1")
    assert "send-mail" in rows(prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl"))


def test_tasks_that_change_a_shared_account_share_a_lock_with_their_conflict_group(checkout, tmp_path) -> None:
    prepared = rows(prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl"))
    assert prepared["make-repo"]["verifier_metadata"]["account_lock"] == "fork-repo+make-repo"
    assert prepared["fork-repo"]["verifier_metadata"]["account_lock"] == "fork-repo+make-repo"
    assert account_lock("solo", ["github", "filesystem"], []) == "solo"
    assert account_lock("solo", ["filesystem", "terminal"], []) is None


def test_a_task_list_restricts_the_rows_and_rejects_names_the_checkout_lacks(checkout, tmp_path) -> None:
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text("# smoke subset\ntidy-desk\n\n")
    prepared = rows(prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl", tasks_file))
    assert list(prepared) == ["tidy-desk"]
    tasks_file.write_text("tidy-desk\nno-such-task\n")
    with pytest.raises(SystemExit, match="no-such-task"):
        prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl", tasks_file)


def test_preparation_stops_when_an_input_is_missing_or_nothing_can_be_prepared(
    checkout, tmp_path, monkeypatch
) -> None:
    with pytest.raises(SystemExit, match="export_tool_catalog.py"):
        prepare(checkout, tmp_path / "missing.json", tmp_path / "rows.jsonl")
    unlisted = {name: "did not connect within 240s" for name in [*CATALOG["servers"], *CATALOG["errors"]]}
    (tmp_path / "empty.json").write_text(json.dumps(CATALOG | {"servers": {}, "errors": unlisted}))
    with pytest.raises(SystemExit, match="no task could be prepared"):
        prepare(checkout, tmp_path / "empty.json", tmp_path / "rows.jsonl")
    monkeypatch.setattr(prepare_module, "EXPECTED_TASKS", 108)
    with pytest.raises(SystemExit, match="expected 108 tasks"):
        prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl")


def test_the_environment_supplies_the_checkout_catalog_and_task_list(checkout, tmp_path, monkeypatch) -> None:
    (tmp_path / "tasks.txt").write_text("fork-repo\n")
    monkeypatch.setenv("TOOLATHLON_CHECKOUT", str(checkout))
    monkeypatch.setenv("TOOLATHLON_TOOL_CATALOG", str(tmp_path / "catalog.json"))
    monkeypatch.setenv("TOOLATHLON_TASKS", str(tmp_path / "tasks.txt"))
    assert list(rows(prepare(output=tmp_path / "rows.jsonl"))) == ["fork-repo"]


def test_a_task_whose_tools_collide_is_left_out(checkout, tmp_path, capsys) -> None:
    clash = CATALOG | {"local_tools": CATALOG["local_tools"] | {"python_execute": [tool("filesystem_read_file")]}}
    (tmp_path / "clash.json").write_text(json.dumps(clash))
    prepared = rows(prepare(checkout, tmp_path / "clash.json", tmp_path / "rows.jsonl"))
    assert "tidy-desk" not in prepared and "duplicate tool names" in capsys.readouterr().out


def test_a_server_name_the_checkout_does_not_configure_is_skipped_as_the_harness_does(checkout, tmp_path) -> None:
    config = checkout / "tasks" / "finalpool" / "tidy-desk" / "task_config.json"
    config.write_text(json.dumps({"needed_mcp_servers": ["filesystem", "web_search"], "needed_local_tools": []}))
    prepared = rows(prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl"))
    assert [tool["name"] for tool in prepared["tidy-desk"]["responses_create_params"]["tools"]] == [
        "filesystem_read_file",
        "filesystem_write_file",
    ]
    assert "query-sales" not in prepared  # configured, but its tools could not be listed


def test_preparing_again_removes_the_statistics_of_the_previous_rows(checkout, tmp_path) -> None:
    (tmp_path / "rows_metrics.json").write_text('{"Number of examples": 63}')
    (tmp_path / "rows_metrics_conflict.json").write_text("{}")
    (tmp_path / "other_metrics.json").write_text("{}")
    prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl")
    assert not (tmp_path / "rows_metrics.json").exists() and not (tmp_path / "rows_metrics_conflict.json").exists()
    assert (tmp_path / "other_metrics.json").exists()


def test_without_a_checkout_of_the_operator_the_rows_come_from_the_clone_of_the_pinned_commit(
    checkout, tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("TOOLATHLON_CHECKOUT", raising=False)
    monkeypatch.setattr(prepare_module, "clone_pinned_commit", lambda: checkout)
    assert "tidy-desk" in rows(prepare(None, tmp_path / "catalog.json", tmp_path / "rows.jsonl"))


OTHER_COMMIT = "f" * 40


@pytest.mark.parametrize("checkout_commit", [None, OTHER_COMMIT])
def test_a_checkout_that_is_not_at_the_pinned_commit_is_refused(
    checkout, tmp_path, monkeypatch, checkout_commit
) -> None:
    monkeypatch.setattr(prepare_module, "head_commit", lambda _checkout: checkout_commit)
    with pytest.raises(SystemExit, match="not the pinned"):
        prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl")
    assert not (tmp_path / "rows.jsonl").exists()


@pytest.mark.parametrize("catalog_commit", [None, OTHER_COMMIT])
def test_a_catalog_captured_at_another_commit_than_the_checkout_is_refused(checkout, tmp_path, catalog_commit) -> None:
    (tmp_path / "other.json").write_text(json.dumps(CATALOG | {"checkout_commit": catalog_commit}))
    with pytest.raises(SystemExit, match="capture it again"):
        prepare(checkout, tmp_path / "other.json", tmp_path / "rows.jsonl")


def test_rows_prepared_from_another_commit_on_request_record_that_commit(checkout, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(prepare_module, "head_commit", lambda _checkout: OTHER_COMMIT)
    monkeypatch.setenv("TOOLATHLON_ALLOW_OTHER_COMMIT", "1")
    prepared = rows(prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl"))
    assert {row["verifier_metadata"]["checkout_commit"] for row in prepared.values()} == {OTHER_COMMIT}


def test_the_commit_of_a_folder_that_is_not_a_git_checkout_is_unknown(tmp_path) -> None:
    assert head_commit(tmp_path) is None


def test_prepared_rows_are_what_the_schema_declares_and_what_seed_and_verify_parse(checkout, tmp_path) -> None:
    """One model owns the task fields: a field the preparer adds must be declared, and the server parses that model."""
    prepared = rows(prepare(checkout, tmp_path / "catalog.json", tmp_path / "rows.jsonl"))
    assert ToolathlonSeedRequest.model_fields["verifier_metadata"].annotation is TaskData
    assert ToolathlonVerifyRequest.model_fields["verifier_metadata"].annotation is TaskData
    for row in prepared.values():
        assert set(row["verifier_metadata"]) == set(TaskData.model_fields)
        task = ToolathlonSeedRequest.model_validate(row).verifier_metadata
        assert task.model_dump() == row["verifier_metadata"]
    for broken in ({"mcp_servers": 42}, {"local_tools": None}, {"tools": "filesystem_read_file"}):
        with pytest.raises(ValidationError):
            ToolathlonSeedRequest.model_validate(
                {"verifier_metadata": prepared["tidy-desk"]["verifier_metadata"] | broken}
            )


def test_the_dataset_and_the_server_agree_on_the_workspace() -> None:
    assert AGENT_WORKSPACE == SERVER_AGENT_WORKSPACE
