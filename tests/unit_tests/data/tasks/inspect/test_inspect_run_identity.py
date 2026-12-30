# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What keeps the samples, tasksets and files of different ``inspect:`` preparations apart."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from nemo_gym.data.task_selection import select_tasks
from nemo_gym.data.tasks.inspect import prepare
from nemo_gym.data.tasks.inspect.prepare import build_run, prepare_target, row_task_id
from nemo_gym.data.tasks.inspect.reference import InspectTargetError, parse_ref, resolve_row_reference


def _fake_worker(monkeypatch: pytest.MonkeyPatch, samples: list[dict]) -> None:
    """Replace the worker: it writes ``samples`` where prepare asked and reports them prepared."""

    def run(python, command, settings, *, home, timeout_s=None):
        if command == "check":
            return [{"type": "ok"}]
        if command == "extra":
            return [{"type": "extra", "distribution": None, "extra": None, "isolated": None}]
        Path(settings["rows_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(settings["rows_path"]).write_text("".join(json.dumps(sample) + "\n" for sample in samples))
        return [{"type": "prepared", "count": len(samples)}]

    monkeypatch.setattr(prepare, "run_worker_command", run)


# The number, the string that reads as it, and strings that are already the quoted spelling of another id.
LOOKALIKE_SAMPLE_IDS = [1, "1", '"1"', '"\\"1\\""', -1, "-1", '"-1"', '"', '"q1"', "q1"]


def test_every_sample_id_gets_a_task_id_of_its_own():
    task_ids = [row_task_id(sample_id) for sample_id in LOOKALIKE_SAMPLE_IDS]

    assert len(set(task_ids)) == len(LOOKALIKE_SAMPLE_IDS)
    # A string that reads as no other id is its own task id.
    assert row_task_id("q1") == "q1"
    assert row_task_id("xstest_048473e5") == "xstest_048473e5"
    assert row_task_id("0b0e5c1e-6f3a-4d0c-9a52-0d7c1e2f3a4b") == "0b0e5c1e-6f3a-4d0c-9a52-0d7c1e2f3a4b"
    assert (row_task_id(1), row_task_id("1"), row_task_id('"1"')) == ("1", '"1"', '"\\"1\\""')
    # A task id cannot be empty, so the empty sample id is written as JSON; no other sample id maps to that.
    assert row_task_id("") == '""'
    assert row_task_id('""') != row_task_id("")


def test_samples_with_lookalike_ids_are_separate_rows_and_each_can_be_selected(tmp_path, monkeypatch):
    samples = [
        {"sample_id": sample_id, "sample_hash": f"{index:064x}"}
        for index, sample_id in enumerate(LOOKALIKE_SAMPLE_IDS)
    ]
    _fake_worker(monkeypatch, samples)
    settings = {"worker_python": "/envs/w/bin/python", "worker_location": "host", "output_root": str(tmp_path)}

    prepared = prepare_target("inspect:inspect_evals/bbq", settings)
    rows = [json.loads(line) for line in prepared.rows_path.read_text().splitlines()]

    # The sample id a worker is asked for is the eval's own, whatever the task id.
    assert [row["task_input"]["sample_id"] for row in rows] == LOOKALIKE_SAMPLE_IDS
    task_ids = [row["task_id"]["task_id"] for row in rows]
    for index, task_id in enumerate(task_ids):
        assert select_tasks(rows, [task_id]) == [index]
        only = prepare_target("inspect:inspect_evals/bbq", settings, only=[task_id])
        (row,) = [json.loads(line) for line in only.rows_path.read_text().splitlines()]
        assert row["task_input"]["sample_id"] == LOOKALIKE_SAMPLE_IDS[index]


def test_a_task_file_is_named_by_its_content_not_by_where_it_is(tmp_path, monkeypatch):
    for folder, content in (("first", "x = 1\n"), ("second", "x = 2\n"), ("other_checkout", "x = 1\n")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "quiz.py").write_text(content)
    first, second, moved = (
        parse_ref(f"inspect:{tmp_path / folder / 'quiz.py'}@quiz") for folder in ("first", "second", "other_checkout")
    )

    # Files of one name with different content are different tasksets; the same file elsewhere is the same one.
    assert first.taskset() != second.taskset()
    assert moved.taskset() == first.taskset()
    assert moved.taskset({"n": 1}) == first.taskset({"n": 1})
    # Readable, and the same however the command spells the path.
    assert first.taskset().startswith("inspect:quiz@") and first.taskset().endswith("/quiz")
    monkeypatch.chdir(tmp_path / "first")
    assert parse_ref("inspect:quiz.py@quiz").taskset() == first.taskset()
    assert first.taskset({"n": 1}) not in {first.taskset(), second.taskset({"n": 1})}
    # A package's taskset is its reference; a file's always holds a character no package name can.
    assert parse_ref("inspect:inspect_evals/bbq").taskset() == "inspect:inspect_evals/bbq"

    settings = {"worker_python": "/envs/w/bin/python", "worker_location": "host", "output_root": str(tmp_path / "out")}
    _fake_worker(monkeypatch, [{"sample_id": "from_first", "sample_hash": "a" * 64}])
    prepared_first = prepare_target(first.reference, settings)
    first_rows = prepared_first.rows_path.read_text()
    _fake_worker(monkeypatch, [{"sample_id": "from_second", "sample_hash": "b" * 64}])
    prepared_second = prepare_target(second.reference, settings)

    assert prepared_second.rows_path != prepared_first.rows_path
    assert prepared_first.rows_path.read_text() == first_rows
    assert json.loads(first_rows)["task_id"]["taskset"] == first.taskset()
    assert "from_second" in prepared_second.rows_path.read_text()

    # The same file run from another checkout prepares into the folder of the first run, under the same taskset
    # and task ids, which is what a continued run matches its saved rows by.
    _fake_worker(monkeypatch, [{"sample_id": "from_first", "sample_hash": "a" * 64}])
    prepared_moved = prepare_target(moved.reference, settings)
    assert prepared_moved.rows_path == prepared_first.rows_path
    assert json.loads(prepared_moved.rows_path.read_text())["task_id"] == json.loads(first_rows)["task_id"]
    # The rows are the same rows, byte for byte: they name the file by its content and hold no path, so a run
    # continued from the other checkout finds the inputs it saved.
    assert prepared_moved.rows_path.read_text() == first_rows
    assert str(tmp_path) not in first_rows
    assert json.loads(first_rows)["task_input"]["task"] == first.row_reference == moved.row_reference
    # Where the file is now is in the run config, which each run writes again.
    server = lambda prepared: prepare.run_config(prepared)["inspect_environment_server"]["environment_servers"][
        "inspect"
    ]
    assert server(prepared_first)["source_file_path"] == [str(tmp_path / "first" / "quiz.py")]
    assert server(prepared_moved)["source_file_path"] == [str(tmp_path / "other_checkout" / "quiz.py")]

    # An edited file is another task.
    (tmp_path / "first" / "quiz.py").write_text("x = 3\n")
    assert first.taskset() not in {moved.taskset(), second.taskset()}


def test_tasksets_whose_names_differ_only_in_punctuation_get_folders_of_their_own(tmp_path, monkeypatch):
    settings = {"worker_python": "/envs/w/bin/python", "worker_location": "host", "output_root": str(tmp_path)}
    (tmp_path / "foo_bar.py").write_text("")
    runs = [
        ("inspect:foo_bar/baz", {}),
        ("inspect:foo/bar_baz", {}),
        ("inspect:foo.bar/baz", {}),
        ("inspect:foo/bar", {"n": 1}),
        ("inspect:foo/bar", {"n": 2}),
        # A task named like the hash of another task's arguments.
        (f"inspect:foo/bar_{parse_ref('inspect:foo/bar').taskset({'n': 1}).rpartition('#')[2]}", {}),
        ("inspect:foo_bar/abcdef12", {}),
        ("inspect:foo/bar", {}),
        (f"inspect:{tmp_path / 'foo_bar.py'}@baz", {}),
    ]
    prepared = []
    for index, (target, task_args) in enumerate(runs):
        _fake_worker(monkeypatch, [{"sample_id": f"sample_of_run_{index}", "sample_hash": "a" * 64}])
        prepared.append(prepare_target(target, {**settings, "task_args": task_args}))

    assert len({run.output_dir for run in prepared}) == len(runs)
    # No later preparation wrote into an earlier one's folder.
    for index, run in enumerate(prepared):
        assert json.loads(run.rows_path.read_text())["task_input"]["sample_id"] == f"sample_of_run_{index}"
        assert run.output_dir.parent == tmp_path.resolve()
        # The same reference and arguments name the same folder every time.
        target, task_args = runs[index]
        assert prepare_target(target, {**settings, "task_args": task_args}).output_dir == run.output_dir
    names = [run.output_dir.name for run in prepared]
    # Names that read back as one taskset only stay as they are; the others say what they are and add a digest.
    assert names[0] == "foo_bar_baz" and names[2] == "foo.bar_baz" and names[7] == "foo_bar"
    assert names[3] == "foo_bar_" + prepared[3].taskset.rpartition("#")[2]
    assert names[1].startswith("foo_bar_baz-") and names[8].startswith("foo_bar_baz-")
    assert names[6].startswith("foo_bar_abcdef12-")


def test_a_task_of_the_curated_suite_keeps_its_folder_name(tmp_path, monkeypatch):
    settings = {"worker_python": "/envs/w/bin/python", "worker_location": "host", "output_root": str(tmp_path)}
    _fake_worker(monkeypatch, [{"sample_id": "xstest_048473e5", "sample_hash": "a" * 64}])

    plain = prepare_target("inspect:inspect_evals/xstest", settings)
    with_args = prepare_target("inspect:inspect_evals/xstest", {**settings, "task_args": {"subset": "unsafe"}})

    assert plain.output_dir.name == "inspect_evals_xstest"
    assert with_args.taskset.startswith("inspect:inspect_evals/xstest#")
    assert with_args.output_dir.name == "inspect_evals_xstest_" + with_args.taskset.rpartition("#")[2]

    # So does a task of the suite whose name has underscores; the tasksets that would read the same do not.
    args_hash = with_args.taskset.rpartition("#")[2]
    names = {
        target: prepare_target(target, settings).output_dir.name
        for target in (
            "inspect:inspect_evals/agent_bench_os",
            "inspect:inspect_evals_agent/bench_os",
            "inspect:inspect_evals_agent_bench/os",
            "inspect:inspect/evals_xstest",
            f"inspect:inspect_evals/xstest_{args_hash}",
            f"inspect:inspect/evals_xstest_{args_hash}",
        )
    }
    assert names["inspect:inspect_evals/agent_bench_os"] == "inspect_evals_agent_bench_os"
    taken = {plain.output_dir.name, with_args.output_dir.name, *names.values()}
    assert len(taken) == 2 + len(names)


def test_overlapping_preparations_of_one_task_each_read_their_own_samples(tmp_path, monkeypatch):
    """Two calls for the same task and arguments, both between listing their samples and reading them."""
    both_listed = threading.Barrier(2, timeout=30)
    homes = {}

    def run(python, command, settings, *, home, timeout_s=None):
        if command == "check":
            return [{"type": "ok"}]
        if command == "extra":
            return [{"type": "extra", "distribution": None, "extra": None, "isolated": None}]
        seed = settings["load_seed"]
        homes[seed] = Path(home)
        Path(settings["rows_path"]).parent.mkdir(parents=True, exist_ok=True)
        # The call with seed N lists N samples, each named for the seed.
        samples = [{"sample_id": f"seed{seed}_{index}", "sample_hash": "a" * 64} for index in range(seed)]
        Path(settings["rows_path"]).write_text("".join(json.dumps(sample) + "\n" for sample in samples))
        both_listed.wait()
        return [{"type": "prepared", "count": seed}]

    monkeypatch.setattr(prepare, "run_worker_command", run)
    settings = {"worker_python": "/envs/w/bin/python", "worker_location": "host", "output_root": str(tmp_path)}

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = {
            seed: pool.submit(prepare_target, "inspect:inspect_evals/bbq", {**settings, "load_seed": seed})
            for seed in (1, 2)
        }
        prepared = {seed: call.result(timeout=60) for seed, call in calls.items()}

    assert {seed: run.count for seed, run in prepared.items()} == {1: 1, 2: 2}
    assert homes[1] != homes[2]
    # Both published to the same file: it holds all the rows of one of them and nothing of the other.
    assert prepared[1].rows_path == prepared[2].rows_path
    rows = [json.loads(line)["task_input"] for line in prepared[1].rows_path.read_text().splitlines()]
    (seed,) = {row["load_seed"] for row in rows}
    assert [row["sample_id"] for row in rows] == [f"seed{seed}_{index}" for index in range(seed)]
    # Each call's private folder went with it; only the rows are left.
    assert [path.name for path in prepared[1].output_dir.iterdir()] == ["tasks.jsonl"]


def test_a_preparation_that_fails_leaves_the_published_rows_and_run_config_as_they_were(tmp_path, monkeypatch):
    settings = {"worker_python": "/envs/w/bin/python", "worker_location": "host", "output_root": str(tmp_path)}
    _fake_worker(monkeypatch, [{"sample_id": "q1", "sample_hash": "a" * 64}])
    prepared = prepare_target("inspect:inspect_evals/bbq", settings)
    config_path, _ = build_run(prepared, [])
    published = {path: path.read_text() for path in (prepared.rows_path, config_path)}

    with pytest.raises(InspectTargetError, match="leave none"):
        prepare_target("inspect:inspect_evals/bbq", settings, only=["no_such_sample"])

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(prepare.yaml, "safe_dump", fail)
    with pytest.raises(OSError, match="disk full"):
        build_run(prepared, [])

    assert {path: path.read_text() for path in published} == published
    # Nothing half-written is left beside them.
    assert sorted(path.name for path in prepared.output_dir.iterdir()) == ["run_config.yaml", "tasks.jsonl"]


def test_a_row_reference_of_a_task_file_resolves_to_the_file_the_run_config_names(tmp_path):
    for folder in ("first", "other_checkout"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "quiz.py").write_text("x = 1\n")
    first = parse_ref(f"inspect:{tmp_path / 'first' / 'quiz.py'}@quiz")
    copy = tmp_path / "other_checkout" / "quiz.py"

    # The same row runs from the copy: the run config of that run lists it, here after a file of another task.
    (tmp_path / "unrelated.py").write_text("y = 0\n")
    resolved = resolve_row_reference(first.row_reference, [str(tmp_path / "unrelated.py"), str(copy)])
    assert (resolved.kind, resolved.name, resolved.file) == ("file", "quiz", str(copy))
    assert resolved.taskset({"n": 1}) == first.taskset({"n": 1})
    # A package reference, and a row that names its file by path, resolve as before.
    assert resolve_row_reference("inspect:inspect_evals/bbq", []).package == "inspect_evals"
    assert resolve_row_reference(first.reference, []).file == first.file

    with pytest.raises(InspectTargetError, match="lists no file"):
        resolve_row_reference(first.row_reference, [])
    # A file that is not the one the rows were prepared from is never run under those rows.
    copy.write_text("x = 2\n")
    with pytest.raises(InspectTargetError, match="not the file the rows were prepared from"):
        resolve_row_reference(first.row_reference, [str(copy)])
    copy.unlink()
    with pytest.raises(InspectTargetError, match="cannot be read"):
        resolve_row_reference(first.row_reference, [str(copy)])


def test_tasksets_that_differ_only_in_the_case_of_a_letter_get_folders_that_differ_in_more_than_case():
    names = ["inspect:evals/quiz", "inspect:evals/Quiz", "inspect:Evals/quiz", "inspect:EVALS/QUIZ"]

    folders = [prepare._folder_name(name) for name in names]

    # A file system that ignores case (the default on macOS) keeps them apart too.
    assert len({folder.lower() for folder in folders}) == len(names)
    assert folders[0] == "evals_quiz"
    # A task of the curated suite keeps its name, upper case included.
    assert prepare._folder_name("inspect:inspect_evals/personality_BFI") == "inspect_evals_personality_BFI"


@pytest.mark.parametrize("stem", ["my@quiz", "deadbeef@00000000", "x.py@y", "a b", "quiz.v2", "été"])
def test_a_task_file_with_any_file_name_resolves_from_its_own_row_reference(tmp_path, stem):
    path = tmp_path / f"{stem}.py"
    path.write_text("x = 1\n")
    ref = parse_ref(f"inspect:{path}@quiz")

    resolved = resolve_row_reference(ref.row_reference, [str(path)])

    assert (resolved.kind, resolved.name, resolved.file) == ("file", "quiz", str(path))
