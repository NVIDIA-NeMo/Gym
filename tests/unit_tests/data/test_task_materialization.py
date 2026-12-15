# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import re
import warnings
from copy import deepcopy

import pytest
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from nemo_gym.config.global_config import (
    TASK_DIGEST_KEY_NAME,
    TASK_ID_STAMP_KEY_NAME,
    TASKSET_STAMP_KEY_NAME,
    GlobalConfigDictParser,
)
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.data.dataset_preparation import TrainDataProcessor, TrainDataProcessorConfig
from nemo_gym.data.task_data import TaskDataValidator, validate_jsonl_rows
from nemo_gym.data.task_materialization import (
    TaskIdCheck,
    canonical_json,
    flat_row_task_id,
    materialize_task,
    require_row_in_taskset,
    task_digest,
)
from nemo_gym.rollouts.rollout_collection import (
    RolloutCollectionConfig,
    RolloutCollectionHelper,
    _environment_server_for_config_row,
    _episode_request_body,
)
from nemo_gym.server_runtime.single_agent_turn_types import SingleAgentTurnRequest, SingleAgentTurnTaskInput


@pytest.mark.parametrize(
    "identity, expected",
    [
        ({"task_id": 0, "problem_id": "problem", "instance_id": "instance"}, "0"),
        ({"task_id": None, "problem_id": "problem", "instance_id": "instance"}, "problem"),
        ({"problem_id": None, "instance_id": "instance"}, "instance"),
        ({"_ng_task_index": 0}, "0"),
        ({}, "5"),
        # The ID collation recorded on the row comes first, so every later reader names the task the same way.
        ({TASK_ID_STAMP_KEY_NAME: {"taskset": "test", "task_id": "3"}, "_ng_task_index": 0}, "3"),
    ],
)
def test_identity_precedence_and_prompt_edit_stability(identity: dict[str, JsonValue], expected: str) -> None:
    row = {**identity, "responses_create_params": {"input": "original prompt"}}
    task = materialize_task(row, taskset="test", task_index=5)
    assert task["task_id"]["task_id"] == expected

    row["responses_create_params"] = {"input": "edited prompt"}
    assert materialize_task(row, taskset="test", task_index=5)["task_id"] == task["task_id"]
    # Rollout collection names a flat row's task with the same rule, so both paths give one task the same ID.
    assert flat_row_task_id(row, task_index=5) == expected


def _collate(tmp_path, datasets, *, routed_tasksets=()):
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("resources", datasets))
    )
    paths = TrainDataProcessor()._collate_samples_single_type(
        "example",
        configs,
        task_data_validation="off",
        output_dir=tmp_path / "prepared",
        routed_tasksets=routed_tasksets,
    )
    return [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]


def _source(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def test_a_taskset_row_without_an_id_is_numbered_by_its_line_in_its_own_file(tmp_path) -> None:
    """Each file counts its own lines from 0, so a dataset keeps its IDs whatever other datasets the run collates
    before it, whether its rows stay flat or become episode requests. A row's own ID comes first."""
    first = _source(tmp_path / "first.jsonl", [{"responses_create_params": {"input": f"q{i}"}} for i in range(3)])
    second = _source(
        tmp_path / "second.jsonl",
        [{"responses_create_params": {"input": "r0"}}, {"task_id": "own", "responses_create_params": {"input": "r1"}}],
    )
    routed = _source(tmp_path / "routed.jsonl", [{"responses_create_params": {"input": f"s{i}"}} for i in range(2)])
    datasets = [
        {"name": "first", "type": "example", "jsonl_fpath": first, "taskset": "first"},
        {"name": "second", "type": "example", "jsonl_fpath": second, "taskset": "second"},
        {"name": "routed", "type": "example", "jsonl_fpath": routed, "taskset": "routed"},
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first_rows, second_rows, routed_rows = _collate(tmp_path, datasets, routed_tasksets={"routed"})

    assert [row[TASK_ID_STAMP_KEY_NAME] for row in first_rows] == [
        {"taskset": "first", "task_id": str(i)} for i in range(3)
    ]
    assert [row[TASK_ID_STAMP_KEY_NAME] for row in second_rows] == [
        {"taskset": "second", "task_id": "0"},
        {"taskset": "second", "task_id": "own"},
    ]
    assert [row["task_id"] for row in routed_rows] == [{"taskset": "routed", "task_id": str(i)} for i in range(2)]
    # The recorded ID is what rollout collection and the trajectory read back.
    assert flat_row_task_id(second_rows[0] | {"_ng_task_index": 3}) == "0"


def test_copies_of_one_row_share_the_first_copys_line(tmp_path) -> None:
    """Rollout collection gives identical collated rows one _ng_task_index; their task ID is one too. A dataset's
    repeats and a later row that collates the same (here once its legacy agent_ref is stripped) are both copies. The
    row after a copy keeps its own line."""
    row = {"responses_create_params": {"input": "What is 2+2?"}, "verifier_metadata": {"answer": "4"}}
    other = {"responses_create_params": {"input": "What is 3+3?"}, "verifier_metadata": {"answer": "6"}}
    source = _source(tmp_path / "source.jsonl", [row, row | {"agent_ref": {"name": "old-agent"}}, other])
    dataset = {"name": "tasks", "type": "example", "jsonl_fpath": source, "taskset": "aime24", "num_repeats": 2}

    with pytest.warns(DeprecationWarning, match="stripped legacy agent_ref") as caught:
        (prepared,) = _collate(tmp_path, [dataset])

    assert not [warning for warning in caught if issubclass(warning.category, UserWarning)]
    assert [r[TASK_ID_STAMP_KEY_NAME]["task_id"] for r in prepared] == ["0", "0", "0", "0", "2", "2"]
    collated = tmp_path / "collated.jsonl"
    collated.write_text("".join(json.dumps(r) + "\n" for r in prepared))
    loaded = RolloutCollectionHelper()._preprocess_rows_from_config(
        RolloutCollectionConfig(input_jsonl_fpath=str(collated), output_jsonl_fpath="unused")
    )
    assert sorted({(r["_ng_task_index"], r[TASK_ID_STAMP_KEY_NAME]["task_id"]) for r in loaded}) == [
        (0, "0"),
        (1, "2"),
    ]


def test_flat_rows_and_episode_requests_name_the_same_rows_alike(tmp_path) -> None:
    """The same source rows get the same task IDs whether they stay flat or become episode requests, copies
    included, so a comparison of a flat run with an episode run pairs each task with itself."""
    row = {"responses_create_params": {"input": "What is 2+2?"}}
    other = {"responses_create_params": {"input": "What is 3+3?"}}
    dataset = {
        "name": "tasks",
        "type": "example",
        "jsonl_fpath": _source(tmp_path / "source.jsonl", [row, row, other]),
        "taskset": "aime24",
    }

    (flat,) = _collate(tmp_path, [dataset])
    (episodes,) = _collate(tmp_path, [dataset], routed_tasksets={"aime24"})

    assert [r[TASK_ID_STAMP_KEY_NAME]["task_id"] for r in flat] == ["0", "0", "2"]
    assert [r["task_id"]["task_id"] for r in episodes] == ["0", "0", "2"]


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("index", [None, -1, True, "bad"])
def test_a_row_with_an_invalid_task_index_is_rejected(tmp_path, index, routed) -> None:
    """Rollout collection keeps a row's own `_ng_task_index`, so a row with an invalid one is malformed, not a row
    without an ID: numbering it by its line would give two tasks one collector index."""
    rows = [{"responses_create_params": {"input": f"q{n}"}, "_ng_task_index": index} for n in range(2)]
    dataset = {"name": "tasks", "type": "example", "jsonl_fpath": _source(tmp_path / "s.jsonl", rows), "taskset": "t"}

    with pytest.raises(ValueError, match="_ng_task_index must be a non-negative integer"):
        _collate(tmp_path, [dataset], routed_tasksets={"t"} if routed else ())


@pytest.mark.parametrize("routed", [False, True])
def test_a_valid_task_index_from_upstream_names_the_task(tmp_path, routed) -> None:
    rows = [{"responses_create_params": {"input": f"q{n}"}, "_ng_task_index": 7 + n} for n in range(2)]
    dataset = {"name": "tasks", "type": "example", "jsonl_fpath": _source(tmp_path / "s.jsonl", rows), "taskset": "t"}

    (prepared,) = _collate(tmp_path, [dataset], routed_tasksets={"t"} if routed else ())

    task_ids = [r["task_id"] if routed else r[TASK_ID_STAMP_KEY_NAME] for r in prepared]
    assert task_ids == [{"taskset": "t", "task_id": "7"}, {"taskset": "t", "task_id": "8"}]


def test_task_id_check_reports_different_rows_that_share_an_id() -> None:
    """Copies of one row share their ID; two different rows with one ID are reported, with the file and line of
    each."""
    check = TaskIdCheck()
    question = {"task_id": "q1", "responses_create_params": {"input": "What is 2+2?"}}
    check.add(question | {"answer": "4", "task_source": "a"}, taskset="math", source="math.jsonl", line=1)
    # A copy of the first row, routed by another instance: still the same task.
    check.add(question | {"answer": "4", "task_source": "b"}, taskset="math", source="math.jsonl", line=2)
    # The same ID in another taskset is another task.
    check.add(question | {"answer": "5"}, taskset="other", source="other.jsonl", line=1)
    assert check.report() is None

    check.add(question | {"answer": "5"}, taskset="math", source="more.jsonl", line=3)

    assert check.conflicts == [
        "taskset 'math': task ID 'q1' names different rows, math.jsonl line 1 and more.jsonl line 3"
    ]
    report = check.report()
    assert report is not None and "give the rows a task_id" in report and check.conflicts[0] in report


def test_task_id_check_compares_materialized_rows_by_their_task_input() -> None:
    check = TaskIdCheck()
    task = materialize_task({"task_id": "t", "responses_create_params": {"input": "x"}}, taskset="s")
    check.add(task | {"_ng_task_index": 0}, taskset="s", source="s.jsonl", line=1)
    check.add(task | {"_ng_task_index": 1}, taskset="s", source="s.jsonl", line=2)
    assert check.report() is None
    other = materialize_task({"task_id": "t", "responses_create_params": {"input": "y"}}, taskset="s")
    check.add(other, taskset="s", source="s.jsonl", line=3)
    assert check.conflicts == ["taskset 's': task ID 't' names different rows, s.jsonl line 1 and s.jsonl line 3"]
    check.add({"task_id": {"taskset": "s"}, "task_input": {}}, taskset="s", source="s.jsonl", line=4)
    assert check.missing == ["taskset 's': s.jsonl line 4 has no task ID"]
    # The report lists both kinds, each case under its count, and at most `limit` cases of each.
    report = check.report()
    assert report is not None
    assert "1 task ID(s) name more than one task" in report and f"  {check.conflicts[0]}" in report
    assert report.endswith(f"1 row(s) have no task ID.\n  {check.missing[0]}")
    assert check.report(limit=0).splitlines()[-1] == "1 row(s) have no task ID."


@pytest.mark.parametrize(("mode", "dataset_type"), [("example_validation", "example"), ("train_preparation", "train")])
def test_collation_warns_when_two_files_of_a_taskset_share_line_numbers(tmp_path, mode, dataset_type) -> None:
    """Two files of one taskset without IDs of their own both number their rows from 0. The PR gate and preparing
    data for a run alike warn, naming each file and line, and collate every row all the same."""
    files = [
        _source(tmp_path / f"{name}.jsonl", [{"responses_create_params": {"input": f"{name} {i}"}} for i in range(2)])
        for name in ("algebra", "geometry")
    ]
    datasets = [
        {
            "name": f"tasks{i}",
            "type": dataset_type,
            "jsonl_fpath": path,
            "taskset": "math",
            "license": "Apache 2.0",  # a train dataset needs one
        }
        for i, path in enumerate(files)
    ]
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("resources", datasets))
    )
    config = TrainDataProcessorConfig(
        output_dirpath=str(tmp_path / "collated"), mode=mode, should_download=False, task_data_validation="off"
    )
    processor = TrainDataProcessor()
    metrics = processor.validate_samples_and_aggregate_metrics(configs, config.overwrite_metrics_conflicts)

    expected = f"task ID '1' names different rows, {files[0]} line 2 and {files[1]} line 2"
    with pytest.warns(UserWarning, match=re.escape(expected)):
        processor.collate_samples(config, configs, metrics)
    collated = (tmp_path / "collated" / f"{dataset_type}.jsonl").read_text().splitlines()
    assert [json.loads(line)[TASK_ID_STAMP_KEY_NAME]["task_id"] for line in collated] == ["0", "1", "0", "1"]


@pytest.mark.parametrize("copy_first", [True, False])
def test_copies_of_a_row_in_two_files_that_get_different_ids_are_reported(tmp_path, copy_first) -> None:
    """A row without an ID in two files of one taskset is numbered by its line in each, so its copies can get two IDs
    and count as two tasks. Collation warns, naming both lines and IDs; giving the copies one ID ends the warning and
    makes them one task again."""
    copy = {"responses_create_params": {"input": "A"}}
    other = {"task_id": "B", "responses_create_params": {"input": "B"}}

    def collate(copy_row):
        first, second = [copy_row], [other, copy_row]
        files = [
            _source(tmp_path / f"{name}.jsonl", rows)
            for name, rows in zip(("one", "two"), (first, second) if copy_first else (second, first), strict=True)
        ]
        datasets = [
            {"name": f"tasks{i}", "type": "example", "jsonl_fpath": path, "taskset": "letters"}
            for i, path in enumerate(files)
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rows = [row for prepared in _collate(tmp_path, datasets) for row in prepared]
        return files, rows, [str(warning.message) for warning in caught]

    files, rows, messages = collate(copy)
    one, two = ("0", "1") if copy_first else ("1", "0")
    expected = f"{files[0]} line {int(one) + 1} is task ID {one!r} and its copy at {files[1]} line {int(two) + 1}"
    assert any(
        "copies of a row received different task IDs" in message and expected in message for message in messages
    )
    copies = [row for row in rows if row["responses_create_params"] == copy["responses_create_params"]]
    assert sorted(row[TASK_ID_STAMP_KEY_NAME]["task_id"] for row in copies) == ["0", "1"]

    files, rows, messages = collate({"task_id": "A", **copy})
    assert not any("task ID" in message for message in messages)
    copies = [json.dumps(row) for row in rows if row["responses_create_params"] == copy["responses_create_params"]]
    # Identical collated rows: rollout collection gives them one task index, so they are one task again.
    assert len(copies) == 2 and copies[0] == copies[1]
    assert {row[TASK_ID_STAMP_KEY_NAME]["task_id"] for row in rows} == {"A", "B"}


@pytest.mark.parametrize("num_repeats", [1, 3])
def test_a_row_stored_many_times_in_one_file_is_reported_once(tmp_path, num_repeats) -> None:
    """Copies of a row within one file share its first line's number, so the warning names the row once per file
    and its examples still reach the other rows whose copies were split."""
    a = {"responses_create_params": {"input": "A"}}
    c = {"responses_create_params": {"input": "C"}}
    b = {"task_id": "B", "responses_create_params": {"input": "B"}}
    d = {"task_id": "D", "responses_create_params": {"input": "D"}}
    files = [_source(tmp_path / "one.jsonl", [a, c]), _source(tmp_path / "two.jsonl", [b, d] + [a] * 10 + [c])]
    datasets = [
        {"name": f"tasks{i}", "type": "example", "jsonl_fpath": path, "taskset": "letters", "num_repeats": num_repeats}
        for i, path in enumerate(files)
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepared = _collate(tmp_path, datasets)
    [message] = [str(w.message) for w in caught if "copies of a row received different task IDs" in str(w.message)]

    assert "(2 affected)" in message
    assert f"{files[0]} line 1 is task ID '0' and its copy at {files[1]} line 3 is task ID '2'" in message
    assert f"{files[0]} line 2 is task ID '1' and its copy at {files[1]} line 13 is task ID '12'" in message
    # Collation itself is unchanged: every copy of A in the second file is still numbered by its first line.
    second = [row[TASK_ID_STAMP_KEY_NAME]["task_id"] for row in prepared[1]]
    assert second == [task_id for task_id in ["B", "D"] + ["2"] * 10 + ["12"] for _ in range(num_repeats)]


def test_conversion_preserves_model_and_verifier_fields_without_mutating_source() -> None:
    row = {
        "task_id": "task",
        "responses_create_params": {"input": "fix it", "temperature": 0.0, "instructions": None},
        "run_script": "verifier\nscript\n",
        "verifier_metadata": {"answer": None, "enabled": False},
        "agent_ref": {"name": "agent"},
        "skills_ref": "skills",
        "task_source": "source",
        "_ng_task_index": 7,
        "_ng_rollout_index": 2,
        "_ng_attempt_index": 1,
        "_ng_rollout_id": "rollout",
        "_ng_custom_metadata": "collector-only",
        "_rowidx": 7,
    }
    original = deepcopy(row)
    task = materialize_task(row, taskset="test")

    assert task["task_input"] == {
        "responses_create_params": row["responses_create_params"],
        **{key: row[key] for key in ("task_id", "run_script", "verifier_metadata")},
    }
    assert row == original


@pytest.mark.parametrize("index", [None, -1, True, "5"])
def test_missing_identity_requires_valid_source_index(index: JsonValue) -> None:
    with pytest.raises(ValueError, match="_ng_task_index must be a non-negative integer"):
        materialize_task({"_ng_task_index": index, "responses_create_params": {"input": "task"}}, taskset="test")


def test_requires_identity_when_source_index_is_unavailable() -> None:
    with pytest.raises(ValueError, match="task_index"):
        materialize_task({"responses_create_params": {"input": "task"}}, taskset="test")


def test_already_materialized_task_is_not_converted_twice() -> None:
    task = materialize_task({"task_id": "task", "responses_create_params": {"input": "task"}}, taskset="test")
    with pytest.raises(ValueError, match="already materialized"):
        materialize_task(task, taskset="test")


def _prepared(taskset: str) -> dict[str, JsonValue]:
    return {"task_id": {"taskset": taskset, "task_id": "7"}, "task_input": {"q": 1}}


def test_a_row_of_the_datasets_taskset_keeps_its_task_id(caplog) -> None:
    assert require_row_in_taskset(_prepared("aime24"), "aime24", source="a.jsonl") == {
        "taskset": "aime24",
        "task_id": "7",
    }
    assert not caplog.records


def test_a_row_under_an_old_name_with_one_new_name_runs_as_the_new_name(caplog) -> None:
    # `terminal-bench-2.1` was renamed to `terminal_bench_2_1` alone.
    row = _prepared("terminal-bench-2.1")
    task_id = require_row_in_taskset(row, "terminal_bench_2_1", source="tb21_one.jsonl")

    assert task_id == {"taskset": "terminal_bench_2_1", "task_id": "7"}
    assert row["task_id"]["taskset"] == "terminal-bench-2.1"  # the prepared row is not rewritten
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert all(
        part in record.getMessage() for part in ("tb21_one.jsonl", "'terminal-bench-2.1'", "'terminal_bench_2_1'")
    )


def test_a_row_under_an_old_name_with_several_new_names_runs_as_its_datasets_one(caplog) -> None:
    # `bird_interact:a_interact` became the Lite and the Full a-Interact tasksets; the dataset says which applies.
    for taskset in ("bird_interact/lite/a_interact", "bird_interact/full/a_interact"):
        task_id = require_row_in_taskset(_prepared("bird_interact:a_interact"), taskset, source=f"{taskset}.jsonl")
        assert task_id["taskset"] == taskset
    assert len(caplog.records) == 2


def test_the_warning_is_given_once_per_file_and_name(caplog) -> None:
    for _ in range(3):
        require_row_in_taskset(_prepared("swebench:verified"), "swebench/verified", source="verified_once.jsonl")
    assert len(caplog.records) == 1


@pytest.mark.parametrize(
    "named, taskset",
    [
        ("other", "aime24"),  # an unrelated name
        ("bird_interact:a_interact", "swebench/verified"),  # an old name, but not one this dataset's taskset replaced
        (None, "aime24"),  # no taskset at all
    ],
)
def test_a_row_of_any_other_taskset_is_refused(named: str | None, taskset: str) -> None:
    with pytest.raises(ValueError, match="differs from the dataset taskset"):
        require_row_in_taskset(_prepared(named), taskset, source="other.jsonl")


def test_response_parameters_are_validated_by_the_environment_request() -> None:
    task = materialize_task({"task_id": "task", "responses_create_params": {"input": 123}}, taskset="test")
    with pytest.raises(ValidationError):
        SingleAgentTurnRequest.model_validate({"episode_id": {"rollout_id": "r"}, "task": task})


def _row():
    return {
        "problem_id": "problem-1",
        "instance_id": "instance-1",
        "responses_create_params": {"input": "fix it", "temperature": 0.4},
        "run_script": "verifier\nscript\n",
        "verifier_metadata": {"answer": "expected"},
        "agent_ref": {"name": "old-agent"},
        "skills_ref": "old-skills",
        "task_source": "old-source",
        "_ng_task_index": 7,
        "_ng_rollout_index": 2,
        "_ng_attempt_index": 1,
    }


@pytest.mark.parametrize("benchmark", [False, True])
def test_collation_routes_declared_taskset_without_rewriting_shared_source(tmp_path, benchmark):
    source = tmp_path / "prepared.jsonl"
    rows = [_row(), {"responses_create_params": {"input": "second"}}]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    original = source.read_bytes()
    dataset = {
        "name": "tasks",
        "type": "benchmark" if benchmark else "example",
        "jsonl_fpath": str(source),
        "num_repeats": 2,
    }
    if benchmark:
        dataset["prepare_script"] = "benchmarks/swebench/pro/prepare.py"
    global_config = OmegaConf.create(
        {
            "materialized": {
                "resources_servers": {
                    "test": {
                        "entrypoint": "app.py",
                        "domain": "coding",
                        "datasets": [dict(dataset, taskset="swe:test")],
                    }
                }
            },
            "flat": {
                "resources_servers": {"test": {"entrypoint": "app.py", "domain": "coding", "datasets": [dataset]}}
            },
        }
    )
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(global_config)
    assert len(configs) == 2
    with pytest.warns(DeprecationWarning, match="stripped legacy agent_ref"):
        paths = TrainDataProcessor()._collate_samples_single_type(
            dataset["type"],
            configs,
            task_data_validation="off",
            output_dir=tmp_path / "prepared",
            routed_tasksets={"swe:test"},
        )
    materialized, flat = ([json.loads(line) for line in path.read_text().splitlines()] for path in paths)
    assert len(materialized) == len(flat) == 4
    assert materialized[0] == materialized[1]
    assert materialized[2] == materialized[3]
    assert materialized[2]["task_id"]["task_id"] == "1"
    assert "task_input" not in flat[0]
    assert flat[0]["task_source"] == "flat"
    assert source.read_bytes() == original
    routing = RolloutCollectionConfig(
        input_jsonl_fpath="unused",
        output_jsonl_fpath="unused",
        environment_routing_mode="taskset",
        environment_server_routes={"swe:test": "swe-environment"},
    )
    assert _environment_server_for_config_row(materialized[0], routing) == "swe-environment"
    assert materialized[0]["task_input"]["run_script"] == "verifier\nscript\n"
    # Exercise the preparation and file-loading path used by gym eval run, not only the converter.
    output = tmp_path / "collated"
    global_config.update(
        {
            "mode": "train_preparation" if benchmark else "example_validation",
            "output_dirpath": str(output),
            "should_download": False,
            "environment_server_routes": {"swe:test": "swe-environment"},
            "agent": {"responses_api_agents": {"test": {"entrypoint": "app.py"}}},
            "swe-environment": {
                "environment_servers": {
                    "single_agent_turn": {
                        "entrypoint": "app.py",
                        "agent_server": {"type": "responses_api_agents", "name": "agent"},
                        "resources_server": {"type": "resources_servers", "name": "materialized"},
                    }
                }
            },
        }
    )
    with pytest.warns(DeprecationWarning, match="stripped legacy agent_ref"):
        TrainDataProcessor().run(global_config)
    routing.input_jsonl_fpath = str(output / f"{dataset['type']}.jsonl")
    routing.environment_routing_mode = "agent"  # One batch can contain both declarations.
    loaded = RolloutCollectionHelper()._preprocess_rows_from_config(routing)
    assert len(loaded) == 8
    assert loaded[0]["_ng_environment_server"] == "swe-environment"
    request = SingleAgentTurnRequest.model_validate(_episode_request_body(loaded[0]))
    assert request.task.task_input.task_data["run_script"] == "verifier\nscript\n"
    assert loaded[-1]["task_source"] == "flat"
    assert source.read_bytes() == original


@pytest.mark.parametrize("task_index", [100, 200])
@pytest.mark.parametrize("explicit_rollout_id", [False, True])
@pytest.mark.parametrize("skip_token_capture", [False, True])
def test_collation_preserves_shard_and_retry_identity(tmp_path, task_index, explicit_rollout_id, skip_token_capture):
    row = {
        "responses_create_params": {"input": "same prompt across shards"},
        "_ng_task_index": task_index,
        "_ng_attempt_index": 2,
        "_ng_rollout_index": 0,
    }
    if explicit_rollout_id:
        row["_ng_rollout_id"] = f"shard-{task_index}"
    if skip_token_capture:
        row["_ng_skip_token_capture"] = True
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "collated"
    TrainDataProcessor().run(
        OmegaConf.create(
            {
                "resources": {
                    "resources_servers": {
                        "test": {
                            "entrypoint": "app.py",
                            "domain": "coding",
                            "datasets": [
                                {
                                    "name": "tasks",
                                    "type": "example",
                                    "jsonl_fpath": str(source),
                                    "taskset": "tasks",
                                }
                            ],
                        }
                    }
                },
                "mode": "example_validation",
                "output_dirpath": str(output),
                "task_data_validation": "off",
                "environment_server_routes": {"tasks": "environment"},
                "agent": {"responses_api_agents": {"test": {"entrypoint": "app.py"}}},
                "environment": {
                    "environment_servers": {
                        "single_agent_turn": {
                            "entrypoint": "app.py",
                            "agent_server": {"type": "responses_api_agents", "name": "agent"},
                            "resources_server": {"type": "resources_servers", "name": "resources"},
                        }
                    }
                },
            }
        )
    )
    prepared = json.loads((output / "example.jsonl").read_text())
    for key, value in row.items():
        if key.startswith("_ng_"):
            assert prepared[key] == value
            assert key not in prepared["task_input"]
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(output / "example.jsonl"),
        output_jsonl_fpath="unused",
        environment_server_routes={"tasks": "environment"},
    )
    (loaded,) = RolloutCollectionHelper()._preprocess_rows_from_config(config)
    assert loaded["_ng_task_index"] == task_index
    request = SingleAgentTurnRequest.model_validate(_episode_request_body(loaded))
    assert request.episode_id.rollout_id == (f"shard-{task_index}" if explicit_rollout_id else f"{task_index}-0")
    assert request.episode_id.attempt == 2
    assert request.skip_token_capture is skip_token_capture


@pytest.mark.parametrize(
    "identity, expected",
    [
        # A restored attempt carries its attempt in the explicit id.
        ({"_ng_rollout_id": "restored-a1"}, EpisodeId(rollout_id="restored", attempt=1)),
        # Gym's own retries stamp the attempt index.
        (
            {"_ng_task_index": 3, "_ng_rollout_index": 2, "_ng_attempt_index": 2},
            EpisodeId(rollout_id="3-2", attempt=2),
        ),
        ({"_ng_task_index": 3, "_ng_rollout_index": 2}, EpisodeId(rollout_id="3-2", attempt=0)),
    ],
)
def test_episode_request_decodes_the_capture_key_like_the_agent(identity, expected):
    row = {"task_id": {"taskset": "tasks", "task_id": "task"}, "task_input": {}, **identity}

    assert EpisodeId.model_validate(_episode_request_body(row)["episode_id"]) == expected


def _resources_server(name, datasets, implementation="test"):
    return {
        name: {
            "resources_servers": {implementation: {"entrypoint": "app.py", "domain": "coding", "datasets": datasets}}
        }
    }


def test_prompt_config_is_applied_before_materialization(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"instance_id": "i1", "question": "What is 2+2?"}) + "\n")
    prompt = tmp_path / "prompt.yaml"
    prompt.write_text("system: Be brief.\nuser: 'Q: {question}'\n")
    dataset = {
        "name": "bench",
        "type": "benchmark",
        "jsonl_fpath": str(source),
        "prepare_script": "prepare.py",
        "prompt_config": str(prompt),
        "taskset": "bench",
    }
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("rs", [dataset]))
    )
    (path,) = TrainDataProcessor()._collate_samples_single_type(
        "benchmark", configs, task_data_validation="off", output_dir=tmp_path / "prepared", routed_tasksets={"bench"}
    )
    row = json.loads(path.read_text())
    assert row["task_id"] == {"taskset": "bench", "task_id": "i1"}
    assert row["task_input"]["responses_create_params"]["input"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Q: What is 2+2?"},
    ]


def _benchmark_rows(tmp_path, name, rows, template, *, routed):
    prompt = tmp_path / f"{name}.yaml"
    prompt.write_text(f"user: '{template}'\n")
    dataset = {
        "name": name,
        "type": "benchmark",
        "jsonl_fpath": _source(tmp_path / f"{name}.jsonl", rows),
        "prepare_script": "prepare.py",
        "prompt_config": str(prompt),
        "taskset": "bench",
    }
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("rs", [dataset]))
    )
    (path,) = TrainDataProcessor()._collate_samples_single_type(
        "benchmark",
        configs,
        task_data_validation="off",
        output_dir=tmp_path / name,
        routed_tasksets={"bench"} if routed else (),
    )
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_collation_records_each_tasks_digest_before_the_prompt_template(tmp_path):
    """`_ng_digest` is the SHA-256 of the row's task fields as canonical JSON, answer key included. Collation takes it
    before the prompt template, so one task under two templates keeps one digest, whether its rows stay flat or
    become episode requests; fixing the answer changes it and keeps the task ID."""
    row = {"instance_id": "i1", "question": "What is 2+2?", "expected_answer": "4"}
    expected = hashlib.sha256(b'{"expected_answer":"4","instance_id":"i1","question":"What is 2+2?"}').hexdigest()

    (brief,) = _benchmark_rows(tmp_path, "brief", [row], "Q: {question}", routed=True)
    (verbose,) = _benchmark_rows(tmp_path, "verbose", [row], "Answer briefly. {question}", routed=False)

    assert brief["task_input"]["responses_create_params"] != verbose["responses_create_params"]
    assert brief[TASK_DIGEST_KEY_NAME] == verbose[TASK_DIGEST_KEY_NAME] == expected
    # It rides beside the episode request's identity, not in the task input its environment reads.
    assert TASK_DIGEST_KEY_NAME not in brief["task_input"]
    (fixed,) = _benchmark_rows(tmp_path, "fixed", [row | {"expected_answer": "four"}], "Q: {question}", routed=True)
    assert fixed["task_id"] == brief["task_id"]
    assert fixed[TASK_DIGEST_KEY_NAME] != expected


def _collate_benchmarks(tmp_path, declarations, *, routed=False):
    """Collate benchmark datasets of taskset ``bench``, each given as (name, rows, prompt template or None)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    datasets = []
    for name, rows, template in declarations:
        dataset = {
            "name": name,
            "type": "benchmark",
            "jsonl_fpath": _source(tmp_path / f"{name}.jsonl", rows),
            "prepare_script": "prepare.py",
            "taskset": "bench",
        }
        if template is not None:
            prompt = tmp_path / f"{name}.yaml"
            prompt.write_text(f"user: '{template}'\n")
            dataset["prompt_config"] = str(prompt)
        datasets.append(dataset)
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("rs", datasets))
    )
    paths = TrainDataProcessor()._collate_samples_single_type(
        "benchmark",
        configs,
        task_data_validation="off",
        output_dir=tmp_path / "prepared",
        routed_tasksets={"bench"} if routed else (),
    )
    return [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]


# A template fills in the prompt, so these rows carry none of their own.
_QUESTIONS = [{"task_id": f"q{i}", "question": f"What is {i}+{i}?", "expected_answer": str(2 * i)} for i in range(3)]


@pytest.mark.parametrize("routed", [False, True])
def test_the_task_id_check_reuses_the_digest_unless_a_prompt_template_changed_the_fields(
    tmp_path, monkeypatch, routed
) -> None:
    """Collation hashes a row's task fields once for `_ng_digest`, and the check of its task ID reuses that digest.
    A prompt template changes the fields after the digest is taken, so the check then hashes the fields collated."""
    hashed = []
    monkeypatch.setattr(
        "nemo_gym.data.task_materialization.canonical_json",
        lambda value: hashed.append(value) or canonical_json(value),
    )

    (plain,) = _collate_benchmarks(tmp_path / "plain", [("plain", _QUESTIONS, None)], routed=routed)
    assert len(hashed) == len(_QUESTIONS)

    hashed.clear()
    (templated,) = _collate_benchmarks(
        tmp_path / "templated", [("templated", _QUESTIONS, "Q: {question}")], routed=routed
    )
    assert len(hashed) == 2 * len(_QUESTIONS)
    # The digest is still the source row's, whatever the template.
    assert [row[TASK_DIGEST_KEY_NAME] for row in templated] == [row[TASK_DIGEST_KEY_NAME] for row in plain]


def test_the_task_id_check_compares_rows_as_their_prompt_templates_rendered_them(tmp_path) -> None:
    """One task under two prompt templates keeps one digest, but its ID then names two different prompts in one
    taskset, which the check reports. The same files without templates collate without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _collate_benchmarks(tmp_path / "plain", [("brief", _QUESTIONS, None), ("verbose", _QUESTIONS, None)])

    expected = f"task ID 'q0' names different rows, {tmp_path / 'templated' / 'brief.jsonl'} line 1 and "
    with pytest.warns(UserWarning, match=re.escape(expected)):
        brief, verbose = _collate_benchmarks(
            tmp_path / "templated",
            [("brief", _QUESTIONS, "Q: {question}"), ("verbose", _QUESTIONS, "Answer briefly. {question}")],
        )
    assert [row[TASK_DIGEST_KEY_NAME] for row in brief] == [row[TASK_DIGEST_KEY_NAME] for row in verbose]


def test_flat_and_taskset_declarations_share_metrics_sidecar(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"responses_create_params": {"input": "x"}}) + "\n")
    dataset = {"name": "d", "type": "example", "jsonl_fpath": str(source)}
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(
            {**_resources_server("flat", [dataset]), **_resources_server("materialized", [dict(dataset, taskset="t")])}
        )
    )
    TrainDataProcessor().validate_samples_and_aggregate_metrics(configs, overwrite_metrics_conflicts=False)
    assert "taskset" not in json.loads((tmp_path / "source_metrics.json").read_text())
    assert not (tmp_path / "source_metrics_conflict.json").exists()


@pytest.mark.parametrize("taskset", [None, "code"])
def test_collation_rejects_misplaced_fields_before_materialization(tmp_path, taskset):
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps({"responses_create_params": {"input": "code"}, "unit_tests": {"inputs": ["1"], "outputs": ["1"]}})
        + "\n"
    )
    dataset = {"name": "code", "type": "example", "jsonl_fpath": str(source), "taskset": taskset, "num_repeats": 2}
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("resources", [dataset], implementation="code_gen"))
    )
    # The named case routes its taskset, so the row is bound for materialization and must fail before conversion.
    with pytest.raises(ValueError, match=r"wire reads from verifier_metadata.*unit_tests \(1 rows\)"):
        TrainDataProcessor()._collate_samples_single_type(
            "example",
            configs,
            task_data_validation="error",
            output_dir=tmp_path / "prepared",
            routed_tasksets={"code"},
        )


@pytest.mark.parametrize("dataset_type", ["example", "benchmark"])
def test_a_taskset_without_a_route_only_names_the_tasks(tmp_path, dataset_type):
    # Without an environment_server_routes entry, declaring a taskset changes no row's shape or route: the rows stay
    # flat, as if no taskset were declared, and each carries the taskset name and its task ID for its result.
    rows = [
        {"instance_id": "a", "responses_create_params": {"input": "first"}},
        {"responses_create_params": {"input": "2"}},
    ]
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dataset = {"name": "tasks", "type": dataset_type, "jsonl_fpath": str(source), "taskset": "aime24"}
    if dataset_type == "benchmark":
        dataset["prepare_script"] = "prepare.py"
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("resources", [dataset]))
    )

    (path,) = TrainDataProcessor()._collate_samples_single_type(
        dataset_type, configs, task_data_validation="off", output_dir=tmp_path / "prepared", routed_tasksets={"other"}
    )

    collated = [json.loads(line) for line in path.read_text().splitlines()]
    assert collated == [
        row
        | {
            "task_source": "resources",
            TASKSET_STAMP_KEY_NAME: "aime24",
            TASK_ID_STAMP_KEY_NAME: {"taskset": "aime24", "task_id": task_id},
            TASK_DIGEST_KEY_NAME: task_digest(row),
        }
        for row, task_id in zip(rows, ("a", "1"))
    ]
    routing = RolloutCollectionConfig(input_jsonl_fpath=str(path), output_jsonl_fpath="unused")
    assert [_environment_server_for_config_row(row, routing) for row in collated] == [None, None]


@pytest.mark.parametrize("routed", [False, True])
def test_the_repeats_of_a_source_line_share_its_digest(tmp_path, monkeypatch, routed) -> None:
    """Collation hashes a source line once, and every repeat of it records that digest in place of a stale one."""
    rows = [
        {
            "responses_create_params": {"input": f"q{n}"},
            "verifier_metadata": {"answer": str(n)},
            TASK_DIGEST_KEY_NAME: "f" * 64,
        }
        for n in range(2)
    ]
    dataset = {
        "name": "tasks",
        "type": "example",
        "jsonl_fpath": _source(tmp_path / "source.jsonl", rows),
        "taskset": "aime24",
        "num_repeats": 32,
    }
    hashed = []
    monkeypatch.setattr(
        "nemo_gym.data.dataset_preparation.task_digest", lambda row: hashed.append(row) or task_digest(row)
    )

    (prepared,) = _collate(tmp_path, [dataset], routed_tasksets={"aime24"} if routed else ())

    assert len(hashed) == 2
    digests = [task_digest({key: value for key, value in row.items() if key != TASK_DIGEST_KEY_NAME}) for row in rows]
    assert "f" * 64 not in digests
    assert [row[TASK_DIGEST_KEY_NAME] for row in prepared] == [digests[0]] * 32 + [digests[1]] * 32


class StrictAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


@pytest.mark.parametrize("routed_on_second_pass", [False, True])
def test_named_flat_output_collates_again_under_a_strict_schema(tmp_path, monkeypatch, routed_on_second_pass):
    # The taskset stamp is collation's own metadata, not a task field. A strict schema accepts collated output as a
    # new source, and a route added on the second pass keeps the stamp out of the episode's task_input.
    monkeypatch.setattr(
        TrainDataProcessor,
        "_task_data_validator_for",
        classmethod(
            lambda cls, c, d, configs, task_data_validation="warn": TaskDataValidator(
                "strict", TypeAdapter(StrictAnswer), str(d.jsonl_fpath)
            )
        ),
    )
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"responses_create_params": {"input": "2+2?"}, "answer": "4"}) + "\n")

    def collate(path, routed_tasksets):
        dataset = {"name": "tasks", "type": "example", "jsonl_fpath": str(path), "taskset": "aime24"}
        configs = GlobalConfigDictParser().filter_for_server_instance_configs(
            OmegaConf.create(_resources_server("resources", [dataset]))
        )
        (collated,) = TrainDataProcessor()._collate_samples_single_type(
            "example",
            configs,
            task_data_validation="error",
            output_dir=tmp_path / f"{path.stem}_collated",
            routed_tasksets=routed_tasksets,
        )
        return collated

    first = collate(source, set())
    assert json.loads(first.read_text())[TASKSET_STAMP_KEY_NAME] == "aime24"

    second = json.loads(collate(first, {"aime24"} if routed_on_second_pass else set()).read_text())

    if routed_on_second_pass:
        assert second["task_id"]["taskset"] == "aime24"
        assert second["task_input"]["answer"] == "4"
        assert TASKSET_STAMP_KEY_NAME not in second["task_input"]
    else:
        assert second[TASKSET_STAMP_KEY_NAME] == "aime24"


def test_a_prepared_flat_row_validates_under_a_strict_schema(tmp_path) -> None:
    """Collation's stamps on a flat row, its taskset, task ID and task digest, are no task fields: a strict schema
    accepts the prepared file, as `gym dataset validate` reads it."""
    source = _source(tmp_path / "source.jsonl", [{"responses_create_params": {"input": "2+2?"}, "answer": "4"}])
    dataset = {"name": "tasks", "type": "example", "jsonl_fpath": source, "taskset": "aime24"}

    (prepared,) = _collate(tmp_path, [dataset])
    report = validate_jsonl_rows(
        "resources", TypeAdapter(StrictAnswer), "prepared.jsonl", [json.dumps(row) for row in prepared]
    )

    assert {TASKSET_STAMP_KEY_NAME, TASK_ID_STAMP_KEY_NAME, TASK_DIGEST_KEY_NAME} <= prepared[0].keys()
    assert (report.error_rows, report.unknown_keys) == (0, {})


@pytest.mark.parametrize("routed, offending", [(set(), [0]), ({"custom"}, [])])
def test_validation_requires_responses_only_when_the_taskset_has_no_route(tmp_path, routed, offending):
    # A flat row needs `responses_create_params`; an episode request's input belongs to its Environment Server.
    source = tmp_path / "custom.jsonl"
    source.write_text(json.dumps({"scenario": "order"}) + "\n")
    dataset = {"name": "custom", "type": "example", "jsonl_fpath": str(source), "taskset": "custom"}
    (config,) = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("resources", [dataset]))
    )

    state = TrainDataProcessor()._validate_samples_and_aggregate_metrics_single_dataset(
        config.datasets[0], routed_tasksets=routed
    )

    assert state.offending_example_idxs == offending


class CustomTaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: str
    user_profile: dict[str, str]


def test_custom_task_collation_metrics_validation_and_dispatch(tmp_path):
    from nemo_gym.core.episode_types import BaseEpisodeRequest

    row = {"scenario": "order", "user_profile": {"name": "Example"}}
    source = tmp_path / "custom.jsonl"
    source.write_text(json.dumps(row) + "\n")
    original = source.read_bytes()
    dataset = {"name": "custom", "type": "example", "jsonl_fpath": str(source), "taskset": "custom", "num_repeats": 2}
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(_resources_server("resources", [dataset], implementation="external_custom"))
    )
    processor = TrainDataProcessor()
    metrics = processor._validate_samples_and_aggregate_metrics_single_dataset(
        configs[0].datasets[0], routed_tasksets={"custom"}
    )
    assert metrics.offending_example_idxs == []
    assert metrics.metrics.number_of_examples == 2
    (path,) = processor._collate_samples_single_type(
        "example", configs, task_data_validation="error", output_dir=tmp_path / "prepared", routed_tasksets={"custom"}
    )
    prepared = [json.loads(line) for line in path.read_text().splitlines()]
    assert (
        prepared
        == [
            {
                "task_id": {"taskset": "custom", "task_id": "0"},
                "task_input": row,
                TASK_DIGEST_KEY_NAME: task_digest(row),
            }
        ]
        * 2
    )
    validator = TaskDataValidator("external_custom", TypeAdapter(CustomTaskInput), str(path))
    validator.validate_row(0, prepared[0])
    assert validator.report.clean
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(path),
        output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
        environment_server_routes={"custom": "environment"},
    )
    loaded = RolloutCollectionHelper()._preprocess_rows_from_config(config)
    requests = [BaseEpisodeRequest[CustomTaskInput].model_validate(_episode_request_body(row)) for row in loaded]
    assert [request.episode_id.rollout_id for request in requests] == ["0-0", "0-1"]
    assert all(request.task.task_input.model_dump() == row for request in requests)
    assert source.read_bytes() == original


@pytest.mark.parametrize("nested", [False, True])
def test_single_agent_input_accepts_flat_and_canonical_shapes_without_mutation(nested):
    fields = {"instance_id": "i1", "verifier_metadata": {"answer": "ok"}}
    row = {"responses_create_params": {"input": "x"}, **({"task_data": fields} if nested else fields)}
    original = deepcopy(row)
    parsed = SingleAgentTurnTaskInput.model_validate(row)
    assert parsed.task_data == fields
    assert parsed.responses_create_params.input == "x"
    assert row == original


def test_single_agent_task_data_container_merges_flat_fields_and_rejects_conflicts():
    row = {"responses_create_params": {"input": "x"}, "task_data": {"answer": "ok"}, "instance_id": "i1"}
    original = deepcopy(row)
    assert SingleAgentTurnTaskInput.model_validate(row).task_data == {"answer": "ok", "instance_id": "i1"}
    assert row == original
    with pytest.raises(ValidationError, match="Conflicting task field 'answer'"):
        SingleAgentTurnTaskInput.model_validate(row | {"answer": "wrong"})


@pytest.mark.parametrize("invalid", [None, [], "bad", False])
def test_single_agent_input_rejects_invalid_task_data_container(invalid):
    with pytest.raises(ValidationError):
        SingleAgentTurnTaskInput.model_validate({"responses_create_params": {"input": "x"}, "task_data": invalid})


@pytest.mark.parametrize("unexpected", [None, "unknown_task_field"])
def test_rl_stream_index_stays_outside_strict_seed_task(unexpected: str | None) -> None:
    class StrictSeed(BaseModel):
        model_config = ConfigDict(extra="forbid")
        question: str

    row = {
        "_rowidx": 7,
        "_ng_task_index": 3,
        "_ng_rollout_index": 7,
        "_ng_rollout_id": "rollout",
        "responses_create_params": {"input": "Answer the question"},
        "question": "What is 2 + 2?",
    }
    if unexpected is not None:
        row[unexpected] = "must remain visible to schema validation"
    request = SingleAgentTurnRequest.model_validate(
        {"episode_id": {"rollout_id": "rollout"}, "task": materialize_task(row, taskset="test")}
    )
    assert row["_rowidx"] == 7
    task_data = request.task.task_input.task_data
    assert "_rowidx" not in task_data
    if unexpected is None:
        assert StrictSeed.model_validate(task_data).question == row["question"]
    else:
        with pytest.raises(ValidationError, match="extra_forbidden"):
            StrictSeed.model_validate(task_data)
