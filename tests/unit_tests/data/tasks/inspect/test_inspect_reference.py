# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parsing of ``inspect:`` task references."""

from pathlib import Path

import pytest

from nemo_gym.data.tasks.inspect.reference import InspectTargetError, is_inspect_ref, parse_ref


def test_a_package_reference_names_the_package_and_the_task():
    ref = parse_ref("inspect:inspect_evals/bbq")
    assert (ref.kind, ref.package, ref.name, ref.file) == ("package", "inspect_evals", "bbq", None)
    assert ref.reference == "inspect:inspect_evals/bbq"
    assert ref.spec({"subsets": "Age"}) == {
        "kind": "package",
        "name": "bbq",
        "package": "inspect_evals",
        "file": None,
        "task_args": {"subsets": "Age"},
    }


def test_a_file_reference_is_recorded_by_its_absolute_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "quiz.py").write_text("")
    monkeypatch.chdir(tmp_path)
    ref = parse_ref("inspect:quiz.py@quiz")
    assert (ref.kind, ref.name, ref.package) == ("file", "quiz", None)
    assert ref.file == str((tmp_path / "quiz.py").resolve())
    # A row prepared from a relative path names the same file from any working directory.
    assert parse_ref(ref.reference) == ref


@pytest.mark.parametrize(
    "target",
    [
        "inspect:",
        "inspect:bbq",
        "inspect:inspect_evals/",
        "inspect:inspect_evals/bbq/extra",
        "inspect:inspect evals/bbq",
        "inspect:inspect_evals/bbq;rm",
        "harbor:terminal-bench",
    ],
)
def test_a_malformed_reference_is_refused_with_the_expected_form(target: str):
    with pytest.raises(InspectTargetError, match="inspect:<package>/<task>"):
        parse_ref(target)


def test_a_file_reference_to_a_missing_file_is_refused(tmp_path: Path):
    with pytest.raises(InspectTargetError, match="no task file"):
        parse_ref(f"inspect:{tmp_path / 'missing.py'}@quiz")


def test_only_the_inspect_prefix_is_an_inspect_reference():
    assert is_inspect_ref("inspect:inspect_evals/bbq")
    assert not is_inspect_ref("harbor:inspect")
    assert not is_inspect_ref("./inspect:bbq")


def test_the_taskset_name_includes_the_task_arguments_that_select_its_samples():
    ref = parse_ref("inspect:inspect_evals/bbq")
    assert ref.taskset() == "inspect:inspect_evals/bbq"
    age = ref.taskset({"subsets": "Age"})
    assert age.startswith("inspect:inspect_evals/bbq#")
    # The same arguments in another order are the same taskset; other arguments are another one.
    assert ref.taskset({"shuffle": False, "subsets": "Age"}) == ref.taskset({"subsets": "Age", "shuffle": False})
    assert ref.taskset({"subsets": "Gender"}) != age
