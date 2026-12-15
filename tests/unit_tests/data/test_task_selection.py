# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nemo_gym.config.config_types import ConfigError
from nemo_gym.data.task_selection import (
    row_task_id,
    sample_tasks,
    select_task_rows,
    select_tasks,
    shard_tasks,
    task_ids_digest,
)


def _row(task_id: str, prompt: str = "solve it", **extra: object) -> dict:
    return {"task_id": task_id, "responses_create_params": {"input": [{"role": "user", "content": prompt}]}, **extra}


class TestRowTaskId:
    def test_flat_rows_use_task_id_problem_id_instance_id_in_order(self) -> None:
        assert row_task_id({"task_id": "t", "problem_id": "p"}) == "t"
        assert row_task_id({"problem_id": "p", "instance_id": "i"}) == "p"
        assert row_task_id({"instance_id": "i"}) == "i"
        assert row_task_id({"task_name": "x"}) is None

    def test_materialized_rows_use_their_task_id(self) -> None:
        row = {"task_id": {"taskset": "bench", "task_id": "a"}, "task_input": _row("other")}

        assert row_task_id(row) == "a"


class TestSelectTasks:
    def test_selects_first_row_of_each_task_in_input_order(self) -> None:
        rows = [_row("b"), _row("a"), _row("b"), _row("c")]

        assert select_tasks(rows, ["c", "b"]) == [0, 3]

    def test_repeats_differing_only_in_bookkeeping_are_one_task(self) -> None:
        rows = [_row("a", _ng_rollout_index=0), _row("a", _ng_rollout_index=1)]

        assert select_tasks(rows, ["a"]) == [0]

    def test_materialized_rows_are_selected_by_their_task_id(self) -> None:
        rows = [
            {"task_id": {"taskset": "bench", "task_id": "a"}, "task_input": _row("a"), "task_source": "env"},
            {"task_id": {"taskset": "bench", "task_id": "b"}, "task_input": _row("b"), "task_source": "env"},
        ]

        assert select_tasks(rows, ["b"]) == [1]

    def test_refuses_unknown_task_ids(self) -> None:
        with pytest.raises(ConfigError, match=r"No input rows for task ids \['z'\]"):
            select_tasks([_row("a")], ["z"])

    def test_refuses_rows_without_ids(self) -> None:
        with pytest.raises(ConfigError, match="have no task id"):
            select_tasks([_row("a"), {"responses_create_params": {"input": []}}], ["a"])

    def test_refuses_different_rows_with_the_same_id(self) -> None:
        with pytest.raises(ConfigError, match="share a task id"):
            select_tasks([_row("a", prompt="x"), _row("a", prompt="y")], ["a"])

    def test_differing_rows_of_an_unselected_task_do_not_block_selection(self) -> None:
        rows = [_row("a", prompt="x"), _row("a", prompt="y"), _row("b")]

        assert select_tasks(rows, ["b"]) == [2]


class TestSelectTaskRows:
    def test_keeps_every_copy_of_each_selected_task_in_input_order(self) -> None:
        # A prepared benchmark writes its repeat count as copies of each row: a subset keeps that count.
        rows = [_row("a"), _row("a"), _row("b"), _row("b"), _row("c"), _row("c")]

        assert select_task_rows(rows, ["c", "a"]) == [0, 1, 4, 5]

    def test_an_id_the_input_does_not_hold_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="No input rows for task ids \\['z'\\]"):
            select_task_rows([_row("a")], ["a", "z"])

    def test_rows_without_an_id_cannot_be_selected(self) -> None:
        with pytest.raises(ConfigError, match="tasks can only be selected by an id stored in the row"):
            select_task_rows([_row("a"), {"question": "q"}], ["a"])


def test_the_digest_depends_only_on_the_set_of_ids() -> None:
    assert task_ids_digest(["b", "a", "a"]) == task_ids_digest(["a", "b"])
    assert task_ids_digest(["a"]) != task_ids_digest(["a", "b"])


def _rows(task_ids: list[str], copies: int = 1) -> list[dict]:
    return [{"task_id": task_id} for task_id in task_ids for _ in range(copies)]


class TestSampleTasks:
    IDS = [f"t{i}" for i in range(40)]

    def test_keeps_count_tasks_in_input_order(self) -> None:
        sample = sample_tasks(_rows(self.IDS, copies=2), count=5, seed=0)

        assert len(sample) == 5
        assert sample == [task_id for task_id in self.IDS if task_id in sample]

    def test_a_larger_sample_with_the_same_seed_contains_the_smaller_one(self) -> None:
        assert set(sample_tasks(_rows(self.IDS), count=5, seed=3)) <= set(
            sample_tasks(_rows(self.IDS), count=12, seed=3)
        )

    def test_the_sample_does_not_depend_on_row_order(self) -> None:
        shuffled = list(reversed(self.IDS))

        assert set(sample_tasks(_rows(shuffled), count=7, seed=1)) == set(
            sample_tasks(_rows(self.IDS), count=7, seed=1)
        )

    def test_the_seed_changes_the_sample(self) -> None:
        assert sample_tasks(_rows(self.IDS), count=7, seed=1) != sample_tasks(_rows(self.IDS), count=7, seed=2)

    @pytest.mark.parametrize("count", [0, 41])
    def test_a_count_outside_the_tasks_is_refused(self, count: int) -> None:
        with pytest.raises(ConfigError, match="Cannot sample"):
            sample_tasks(_rows(self.IDS), count=count, seed=0)

    def test_rows_without_a_task_id_are_refused(self) -> None:
        with pytest.raises(ConfigError, match="have no task id"):
            sample_tasks([{"question": "q"}], count=1, seed=0)


class TestShardTasks:
    def test_the_shards_are_contiguous_disjoint_and_cover_every_task(self) -> None:
        ids = [f"t{i}" for i in range(10)]

        shards = [shard_tasks(_rows(ids, copies=3), index=index, count=3) for index in (1, 2, 3)]

        assert shards == [["t0", "t1", "t2", "t3"], ["t4", "t5", "t6"], ["t7", "t8", "t9"]]

    @pytest.mark.parametrize(
        ("index", "count", "message"), [(0, 2, "runs from 1"), (3, 2, "runs from 1"), (1, 4, "into 4 shards")]
    )
    def test_an_impossible_shard_is_refused(self, index: int, count: int, message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            shard_tasks(_rows(["a", "b", "c"]), index=index, count=count)
