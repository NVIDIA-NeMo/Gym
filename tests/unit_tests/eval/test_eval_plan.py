# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf
from yaml import safe_load

import nemo_gym.config.global_config
from nemo_gym.cli.eval import plan_benchmark
from nemo_gym.config.config_types import ConfigError
from nemo_gym.data.task_materialization import materialize_task
from nemo_gym.eval.eval_plan import (
    EvalPlan,
    PlanBenchmark,
    PlanGym,
    build_eval_plan,
    canonical_json,
    eval_plan_json,
    eval_plan_json_schema,
)


def _row(task_id: str, prompt: str = "solve it", **extra: object) -> dict:
    return {"task_id": task_id, "responses_create_params": {"input": [{"role": "user", "content": prompt}]}, **extra}


def _typed(task_id: str, taskset: str = "bench", **task_input: object) -> dict:
    return {"task_id": {"taskset": taskset, "task_id": task_id}, "task_input": task_input or {"prompt": "solve it"}}


def _plan(rows: list[dict], **kwargs: object) -> EvalPlan:
    return build_eval_plan(
        rows,
        benchmark=PlanBenchmark(name="bench", config_paths=["benchmarks/bench/config.yaml"]),
        taskset=kwargs.pop("taskset", "bench"),
        gym=PlanGym(version="0.0.0", commit="abc"),
        **kwargs,
    )


class TestBuildEvalPlan:
    def test_tasks_are_sorted_by_id_with_taskset_and_digest(self) -> None:
        plan = _plan([_row("b"), _row("a")])

        assert [task.task_id.task_id for task in plan.tasks] == ["a", "b"]
        assert {task.task_id.taskset for task in plan.tasks} == {"bench"}
        assert plan.tasks[0].digest == "sha256:" + hashlib.sha256(canonical_json(_row("a"))).hexdigest()
        assert plan.selected_task_ids is None

    def test_plan_records_ids_and_digests_but_not_task_inputs(self) -> None:
        document = json.loads(eval_plan_json(_plan([_row("a")])))

        assert set(document["tasks"][0]) == {"task_id", "digest"}

    def test_task_ids_use_the_given_taskset(self) -> None:
        plan = _plan([_row("a")], taskset="declared_taskset")

        assert plan.tasks[0].task_id.taskset == "declared_taskset"

    def test_routing_and_bookkeeping_fields_are_not_part_of_the_task(self) -> None:
        plain = _plan([_row("a")]).tasks[0]
        routed = _plan([_row("a", task_source="agent_1", agent_ref={"name": "agent_1"}, _ng_task_index=7)]).tasks[0]

        assert routed.digest == plain.digest

    def test_digest_changes_with_task_content(self) -> None:
        assert _plan([_row("a", "one")]).tasks[0].digest != _plan([_row("a", "two")]).tasks[0].digest

    def test_problem_id_and_instance_id_are_accepted(self) -> None:
        rows = [
            {"problem_id": "p1", "responses_create_params": {"input": []}},
            {"instance_id": "repo__repo-1", "responses_create_params": {"input": []}},
        ]

        assert [task.task_id.task_id for task in _plan(rows).tasks] == ["p1", "repo__repo-1"]

    def test_rows_without_an_id_are_refused(self) -> None:
        rows = [_row("a"), {"task_name": "terminal-bench/x", "responses_create_params": {"input": []}}]

        with pytest.raises(ConfigError, match=r"1 of 2 tasks have no task id .*rows \[1\]"):
            _plan(rows)

    def test_a_row_with_a_task_input_but_a_plain_task_id_is_refused(self) -> None:
        row = {"task_id": "a", "task_input": {"prompt": "solve it"}}

        with pytest.raises(ConfigError, match=r"Benchmark 'bench': Expected a flat dataset row"):
            _plan([row])

    def test_materialized_rows_keep_their_identity_and_digest_their_task_input(self) -> None:
        plan = _plan([_typed("b", "set_one"), _typed("a", "set_one")], taskset=None)

        assert [(task.task_id.taskset, task.task_id.task_id) for task in plan.tasks] == [
            ("set_one", "a"),
            ("set_one", "b"),
        ]
        assert (
            plan.tasks[0].digest == "sha256:" + hashlib.sha256(canonical_json(_typed("a")["task_input"])).hexdigest()
        )

    def test_the_plan_of_materialized_rows_is_the_plan_of_the_flat_rows_they_come_from(self) -> None:
        flat = [_row("b", "two"), _row("a", "one", task_source="agent_1", _ng_task_index=3)]
        collated = [materialize_task(row, taskset="bench") for row in flat]

        assert eval_plan_json(_plan(flat)) == eval_plan_json(_plan(collated, taskset="bench"))

    def test_flat_and_materialized_rows_can_share_a_dataset(self) -> None:
        plan = _plan([_row("a"), _typed("b", "bench")], taskset="bench")

        assert [task.task_id.task_id for task in plan.tasks] == ["a", "b"]

    def test_materialized_rows_must_name_the_declared_taskset(self) -> None:
        with pytest.raises(ConfigError, match=r"Benchmark 'bench': task_id.taskset 'other' differs from the dataset"):
            _plan([_typed("a", "bench"), _typed("b", "other")], taskset="bench")

    def test_without_a_declared_taskset_materialized_rows_keep_theirs_and_flat_rows_take_the_name(self) -> None:
        plan = _plan([_typed("a", "set_one"), _row("b")], taskset=None)

        assert {task.task_id.task_id: task.task_id.taskset for task in plan.tasks} == {"a": "set_one", "b": "bench"}

    def test_duplicate_materialized_ids_are_refused(self) -> None:
        with pytest.raises(ConfigError, match=r"not unique: \['a'\]"):
            _plan([_typed("a", prompt="one"), _typed("a", prompt="two"), _typed("b")])

    def test_selected_task_ids_limit_a_plan_of_materialized_rows(self) -> None:
        plan = _plan([_typed("a"), _typed("b"), _typed("c")], selected_task_ids=["c", "a"])

        assert [task.task_id.task_id for task in plan.tasks] == ["a", "c"]
        assert plan.selected_task_ids == ["a", "c"]

    def test_unknown_selected_ids_of_materialized_rows_are_refused(self) -> None:
        with pytest.raises(ConfigError, match=r"no tasks with ids \['z'\]"):
            _plan([_typed("a")], selected_task_ids=["z"])

    @pytest.mark.parametrize(
        "task_id",
        [{"taskset": "bench"}, {"task_id": "a"}, {"taskset": "", "task_id": "a"}, {"taskset": "bench", "task_id": ""}],
    )
    def test_a_malformed_task_id_envelope_is_refused(self, task_id: dict) -> None:
        with pytest.raises(ConfigError, match=r"Benchmark 'bench'"):
            _plan([{"task_id": task_id, "task_input": {"prompt": "solve it"}}], taskset=None)

    def test_flat_rows_without_an_id_are_still_refused_next_to_materialized_rows(self) -> None:
        rows = [_typed("a"), {"responses_create_params": {"input": []}}, _row("c")]

        with pytest.raises(ConfigError, match=r"1 of 3 tasks have no task id .*rows \[1\]"):
            _plan(rows)

    def test_the_digest_covers_the_task_input_and_not_the_rest_of_the_row(self) -> None:
        plain = _plan([_typed("a")]).tasks[0]
        outside = _plan([{**_typed("a"), "responses_create_params": {"input": []}}]).tasks[0]
        inside = _plan([_typed("a", prompt="another")]).tasks[0]

        assert outside.digest == plain.digest
        assert inside.digest != plain.digest

    def test_duplicate_ids_are_refused(self) -> None:
        with pytest.raises(ConfigError, match=r"not unique: \['a'\]"):
            _plan([_row("a", "one"), _row("a", "two"), _row("b")])

    def test_selected_task_ids_limit_the_plan(self) -> None:
        plan = _plan([_row("a"), _row("b"), _row("c")], selected_task_ids=["c", "a"])

        assert [task.task_id.task_id for task in plan.tasks] == ["a", "c"]
        assert plan.selected_task_ids == ["a", "c"]

    def test_unknown_selected_task_ids_are_refused(self) -> None:
        with pytest.raises(ConfigError, match=r"no tasks with ids \['z'\]"):
            _plan([_row("a")], selected_task_ids=["a", "z"])


class TestEvalPlanJson:
    def test_row_order_does_not_change_the_file(self) -> None:
        rows = [_row("a", "one"), _row("b", "two"), _row("c", "three")]

        assert eval_plan_json(_plan(rows)) == eval_plan_json(_plan(list(reversed(rows))))

    def test_file_round_trips_with_schema_label(self) -> None:
        plan = _plan([_row("a")])
        document = json.loads(eval_plan_json(plan))

        assert document["schema"] == "nemo-gym.eval-plan.v1"
        assert EvalPlan.model_validate(document) == plan

    def test_json_schema_describes_the_file(self) -> None:
        schema = json.loads(eval_plan_json_schema())

        assert schema["properties"]["schema"]["const"] == "nemo-gym.eval-plan.v1"
        assert set(schema["required"]) >= {"gym", "benchmark", "tasks"}


@pytest.fixture(autouse=True)
def _mock_port_allocation(monkeypatch):
    monkeypatch.setattr(nemo_gym.config.global_config, "_find_open_port_using_range", lambda **_: 12345)


class TestPlanBenchmarkCommand:
    def _config(self, tmp_path: Path, taskset: str | None = None, **plan_args: object) -> dict:
        prepare_script = tmp_path / "prepare.py"
        prepare_script.write_text("")
        dataset = {
            "name": "fake_bench",
            "type": "benchmark",
            "jsonl_fpath": str(tmp_path / "benchmark.jsonl"),
            "prepare_script": str(prepare_script),
            **({"taskset": taskset} if taskset is not None else {}),
        }
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            json.dumps({"fake_agent": {"responses_api_agents": {"simple_agent": {"datasets": [dataset]}}}})
        )
        routes = (
            {
                "environment_routing_mode": "taskset",
                "environment_server_routes": {taskset: "fake_env"},
                "fake_env": {
                    "environment_servers": {
                        "fake_server": {
                            "entrypoint": "app.py",
                            "agent_server": {"type": "responses_api_agents", "name": "fake_agent"},
                        }
                    }
                },
            }
            if taskset is not None
            else {}
        )
        return {"config_paths": [str(config_path)], **safe_load(config_path.read_text()), **routes, **plan_args}

    def _prepare_module(self, tmp_path: Path, rows: list[dict]) -> MagicMock:
        def prepare() -> Path:
            output = tmp_path / "benchmark.jsonl"
            output.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return output

        module = MagicMock()
        module.prepare.side_effect = prepare
        return module

    def _run(self, config: dict, module: MagicMock | None = None) -> None:
        with (
            patch("nemo_gym.cli.eval.get_global_config_dict", return_value=OmegaConf.create(config)),
            patch(
                "nemo_gym.server_runtime.supervisor._prepare_worker.load_preparer", return_value=module or MagicMock()
            ),
        ):
            plan_benchmark()

    def test_writes_the_plan_file(self, tmp_path: Path) -> None:
        out = tmp_path / "plans" / "plan.json"
        rows = [_row("b"), _row("a")]

        self._run(self._config(tmp_path, plan_output_fpath=str(out)), self._prepare_module(tmp_path, rows))

        plan = EvalPlan.model_validate_json(out.read_text())
        assert [task.task_id.task_id for task in plan.tasks] == ["a", "b"]
        assert plan.benchmark.name == "fake_bench"

    def test_materialized_prepared_rows_are_planned_by_the_declared_taskset(self, tmp_path: Path) -> None:
        out = tmp_path / "plan.json"
        rows = [_typed("b", "fake_set"), _typed("a", "fake_set")]

        self._run(
            self._config(tmp_path, taskset="fake_set", plan_output_fpath=str(out)),
            self._prepare_module(tmp_path, rows),
        )

        plan = EvalPlan.model_validate_json(out.read_text())
        assert [(task.task_id.taskset, task.task_id.task_id) for task in plan.tasks] == [
            ("fake_set", "a"),
            ("fake_set", "b"),
        ]

    def test_materialized_prepared_rows_of_another_taskset_are_refused(self, tmp_path: Path, capsys) -> None:
        config = self._config(tmp_path, taskset="fake_set", plan_output_fpath=str(tmp_path / "p"))

        with pytest.raises(SystemExit):
            self._run(config, self._prepare_module(tmp_path, [_typed("a", "other_set")]))

        assert "differs from the dataset taskset" in " ".join(capsys.readouterr().out.split())

    def test_task_ids_select_a_subset(self, tmp_path: Path) -> None:
        out = tmp_path / "plan.json"
        config = self._config(tmp_path, plan_output_fpath=str(out), plan_task_ids=["b"])

        self._run(config, self._prepare_module(tmp_path, [_row("a"), _row("b")]))

        assert [task["task_id"]["task_id"] for task in json.loads(out.read_text())["tasks"]] == ["b"]

    def test_a_sample_and_shard_plan_the_tasks_a_run_with_them_selects(self, tmp_path: Path) -> None:
        from nemo_gym.data.task_selection import selected_task_ids

        rows = [_row(f"t{i}") for i in range(12)]
        out = tmp_path / "plan.json"
        config = self._config(
            tmp_path, plan_output_fpath=str(out), plan_task_sample=6, plan_task_sample_seed=3, plan_task_shard="2/2"
        )

        self._run(config, self._prepare_module(tmp_path, rows))

        planned = [task["task_id"]["task_id"] for task in json.loads(out.read_text())["tasks"]]
        assert planned == sorted(selected_task_ids(rows, sample=(6, 3), shard=(2, 2)))
        assert len(planned) == 3

    def test_given_data_is_planned_without_preparing_and_its_rows_keep_their_task_index(self, tmp_path: Path) -> None:
        hosted = tmp_path / "hosted.jsonl"
        hosted.write_text("".join(json.dumps(row) + "\n" for row in [_row("a"), _row("b"), _row("c"), _row("d")]))
        ids = tmp_path / "ids.txt"
        ids.write_text("c\nb\n")
        out, rows_out = tmp_path / "plan.json", tmp_path / "subset" / "rows.jsonl"
        module = MagicMock()
        config = self._config(
            tmp_path,
            plan_output_fpath=str(out),
            plan_task_ids_fpath=str(ids),
            plan_rows_output_fpath=str(rows_out),
            benchmark_data={"jsonl": str(hosted)},
        )

        self._run(config, module)

        module.prepare.assert_not_called()
        assert [task["task_id"]["task_id"] for task in json.loads(out.read_text())["tasks"]] == ["b", "c"]
        written = [json.loads(line) for line in rows_out.read_text().splitlines()]
        assert [(row["task_id"], row["_ng_task_index"]) for row in written] == [("b", 1), ("c", 2)]

    def test_a_planned_subset_file_plans_the_same_tasks_and_digests(self, tmp_path: Path) -> None:
        rows = [_row(f"t{i}", prompt=f"p{i}") for i in range(6)]
        full_plan, subset_plan, rows_out = tmp_path / "full.json", tmp_path / "subset.json", tmp_path / "rows.jsonl"
        self._run(
            self._config(
                tmp_path,
                plan_output_fpath=str(full_plan),
                plan_task_ids=["t4", "t1"],
                plan_rows_output_fpath=str(rows_out),
            ),
            self._prepare_module(tmp_path, rows),
        )

        self._run(
            self._config(tmp_path, plan_output_fpath=str(subset_plan), benchmark_data={"jsonl": str(rows_out)}),
            MagicMock(),
        )

        assert json.loads(subset_plan.read_text())["tasks"] == json.loads(full_plan.read_text())["tasks"]

    def test_several_benchmarks_are_refused(self, tmp_path: Path, capsys) -> None:
        config = self._config(tmp_path, plan_output_fpath=str(tmp_path / "p"))
        second = json.loads(json.dumps(config["fake_agent"]))
        second["responses_api_agents"]["simple_agent"]["datasets"][0]["name"] = "other_bench"
        config["other_agent"] = second

        with pytest.raises(SystemExit):
            self._run(config)

        assert "A plan covers exactly one benchmark, but the config declares 2" in " ".join(
            capsys.readouterr().out.split()
        )
        assert not (tmp_path / "p").exists()

    def test_out_is_required(self, tmp_path: Path, capsys) -> None:
        with pytest.raises(SystemExit):
            self._run(self._config(tmp_path))

        assert "--out" in capsys.readouterr().out

    def test_schema_flag_prints_the_schema(self, tmp_path: Path, capsys) -> None:
        self._run({"print_plan_schema": True})

        assert json.loads(capsys.readouterr().out)["title"] == "EvalPlan"
