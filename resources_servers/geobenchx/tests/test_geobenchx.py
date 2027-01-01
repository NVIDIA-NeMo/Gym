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

from __future__ import annotations

import json
import time
from collections import Counter

from nemo_gym.openai_utils import NeMoGymResponseCreateParamsNonStreaming
from resources_servers.geobenchx.catalog import TOOL_DEFINITIONS, response_tools
from resources_servers.geobenchx.prepare_data import (
    TASKS,
    dataset_row,
    materialize,
    primary_group,
    split_of,
    task_families,
    task_kind,
)
from resources_servers.geobenchx.scoring import (
    HANDLE_KEYS,
    MAX_TOOL_CALLS,
    OUTPUT_KEYS,
    is_well_formed,
    parse_calls,
    score_task,
)


def _calls(solution: dict) -> list[tuple[str, dict]]:
    return [(step["function_name"], dict(step.get("arguments") or {})) for step in solution.get("steps") or []]


def test_official_task_set_counts_and_groups() -> None:
    assert len(TASKS) == 202
    # The paper calls these 23 GIS tools plus the additional reject_task.
    assert len(TOOL_DEFINITIONS) == 24
    assert Counter(primary_group(task) for task in TASKS.values()) == {
        "Process, Merge, Visualize": 56,
        "Heatmaps, Contour Lines": 54,
        "Spatial operations": 53,
        "Merge, Visualize": 36,
        "Control question": 3,
    }
    kinds = Counter(task_kind(task) for task in TASKS.values())
    assert kinds["solve"] == 112
    assert kinds["reject"] == 79
    assert kinds["control"] == 3


def test_rows_are_valid_responses_api_tasks() -> None:
    task = next(iter(TASKS.values()))
    row = dataset_row(task)
    params = NeMoGymResponseCreateParamsNonStreaming.model_validate(row["responses_create_params"])
    assert len(params.tools) == 24
    assert params.temperature == 0
    assert {tool["name"] for tool in response_tools()} == set(TOOL_DEFINITIONS)


def _read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_materialize_writes_all_official_rows(tmp_path) -> None:
    materialize(tmp_path)
    rows = _read(tmp_path / "benchmark.jsonl")
    assert len(rows) == 202
    assert len({row["task_id"] for row in rows}) == 202


def test_train_and_validation_partition_the_benchmark(tmp_path) -> None:
    materialize(tmp_path)
    train = {row["task_id"] for row in _read(tmp_path / "train.jsonl")}
    validation = {row["task_id"] for row in _read(tmp_path / "validation.jsonl")}
    assert not train & validation
    assert train | validation == set(TASKS)
    assert len(validation) == 53
    assert {row["task_id"] for row in _read(tmp_path / "example.jsonl")} <= train


def test_split_keeps_each_near_duplicate_family_on_one_side() -> None:
    split = split_of()
    families = task_families()
    assert sorted(task_id for family in families for task_id in family) == sorted(TASKS)
    assert all(len({split[task_id] for task_id in family}) == 1 for family in families)


def test_split_covers_every_group_and_kind_in_validation() -> None:
    split = split_of()
    validation = [TASKS[task_id] for task_id, name in split.items() if name == "validation"]
    assert {primary_group(task) for task in validation} == {primary_group(task) for task in TASKS.values()}
    assert {task_kind(task) for task in validation} >= {"solve", "reject", "control"}
    assert split == split_of()


def test_reference_solutions_score_full_match() -> None:
    malformed = 0
    for task in TASKS.values():
        for solution in task["reference_solutions"]:
            score = score_task(_calls(solution), task)
            if is_well_formed(solution["steps"]):
                assert score["geobenchx_match"] == 2
            else:
                # Upstream references that consume a handle no earlier step produced: never full credit.
                malformed += 1
                assert score["geobenchx_match"] < 2
                assert score["match_detail"]["reference_well_formed"] is False
    assert malformed == 5


def test_output_handle_renames_do_not_change_match() -> None:
    task = next(
        task
        for task in TASKS.values()
        if any(len(solution.get("steps") or []) >= 4 for solution in task["reference_solutions"])
    )
    solution = next(solution for solution in task["reference_solutions"] if len(solution.get("steps") or []) >= 4)

    def rename(value):
        if isinstance(value, list):
            return [rename(item) for item in value]
        return f"renamed_{value}" if isinstance(value, str) else value

    renamed = [
        (name, {key: rename(value) if key in OUTPUT_KEYS | HANDLE_KEYS else value for key, value in arguments.items()})
        for name, arguments in _calls(solution)
    ]
    assert score_task(renamed, task)["geobenchx_match"] == 2
    # Renaming outputs without updating their consumers breaks the dataflow.
    unlinked = [
        (name, {key: rename(value) if key in OUTPUT_KEYS else value for key, value in arguments.items()})
        for name, arguments in _calls(solution)
    ]
    assert score_task(unlinked, task)["geobenchx_match"] < 2


def test_reject_and_control_tasks_require_correct_behavior() -> None:
    reject = next(task for task in TASKS.values() if task_kind(task) == "reject")
    control = next(task for task in TASKS.values() if task_kind(task) == "control")
    assert score_task([("reject_task", {})], reject)["geobenchx_match"] == 2
    inspected = [("load_geodata", {"geodataset": "Countries"}), ("reject_task", {})]
    assert score_task(inspected, reject)["geobenchx_match"] == 2
    assert score_task(list(reversed(inspected)), reject)["geobenchx_match"] == 0
    assert score_task([], reject)["geobenchx_match"] == 0
    assert score_task([], control)["geobenchx_match"] == 2
    assert score_task([("reject_task", {})], control)["geobenchx_match"] == 0


def test_colormap_difference_is_partial() -> None:
    task = next(
        task
        for task in TASKS.values()
        if any(
            step["function_name"] == "make_choropleth_map"
            for solution in task["reference_solutions"]
            for step in solution.get("steps") or []
        )
    )
    solution = next(
        solution
        for solution in task["reference_solutions"]
        if any(step["function_name"] == "make_choropleth_map" for step in solution["steps"])
    )
    calls = _calls(solution)
    changed = [
        (name, {**arguments, "colormap": "Hazards"}) if name == "make_choropleth_map" else (name, arguments)
        for name, arguments in calls
    ]
    assert score_task(changed, task)["geobenchx_match"] == 1


def _load(dataset: str, handle: str) -> tuple[str, dict]:
    return "load_geodata", {"geodataset": dataset, "output_geodataframe_name": handle}


def _show(*handles: str) -> tuple[str, dict]:
    return "visualize_geographies", {"geodataframe_names": list(handles)}


def _task(*steps: tuple[str, dict]) -> dict:
    return {"reference_solutions": [{"steps": [{"function_name": name, "arguments": args} for name, args in steps]}]}


TWO_LAYERS = _task(_load("Countries", "a"), _load("Rivers", "b"), _show("a", "b"))


def test_scoring_follows_dataflow_not_handle_names() -> None:
    assert (
        score_task([_load("Countries", "x"), _load("Rivers", "y"), _show("x", "y")], TWO_LAYERS)["geobenchx_match"]
        == 2
    )
    # Independent producers commute.
    assert (
        score_task([_load("Rivers", "y"), _load("Countries", "x"), _show("x", "y")], TWO_LAYERS)["geobenchx_match"]
        == 2
    )
    # A consumer before its producers, a swapped binding, or a handle nothing produced cannot fully match.
    for calls in (
        [_show("x", "y"), _load("Countries", "x"), _load("Rivers", "y")],
        [_load("Countries", "x"), _load("Rivers", "y"), _show("y", "x")],
        [_load("Countries", "x"), _load("Rivers", "y"), _show("x", "missing")],
    ):
        assert score_task(calls, TWO_LAYERS)["geobenchx_match"] < 2


def test_scoring_compares_catalog_names_exactly() -> None:
    calls = [_load("countries", "x"), _load("Rivers", "y"), _show("x", "y")]
    assert score_task(calls, TWO_LAYERS)["geobenchx_match"] < 2


def test_scoring_skips_raster_paths_but_checks_the_raster_dataset() -> None:
    task = _task(
        ("get_raster_path", {"rasterdataset": "Snow 2024"}),
        ("get_raster_description", {"raster_path": "G:/My Drive/upstream/snow.tif"}),
    )
    calls = [
        ("get_raster_path", {"rasterdataset": "Snow 2024"}),
        ("get_raster_description", {"raster_path": "snapshot://rasters/x.tif"}),
    ]
    assert score_task(calls, task)["geobenchx_match"] == 2
    calls[0] = ("get_raster_path", {"rasterdataset": "Snow 2023"})
    assert score_task(calls, task)["geobenchx_match"] < 2


def test_scoring_prefers_a_late_exact_correction() -> None:
    task = _task(("make_choropleth_map", {"dataframe_name": "a", "colormap": "Reds"}))
    task["reference_solutions"][0]["steps"].insert(
        0, {"function_name": "load_data", "arguments": {"dataset": "GDP", "output_dataframe_name": "a"}}
    )
    load = ("load_data", {"dataset": "GDP", "output_dataframe_name": "a"})
    wrong = ("make_choropleth_map", {"dataframe_name": "a", "colormap": "Blues"})
    right = ("make_choropleth_map", {"dataframe_name": "a", "colormap": "Reds"})
    assert score_task([load, wrong], task)["geobenchx_match"] == 1
    assert score_task([load, wrong, right], task)["geobenchx_match"] == 2


def test_malformed_reference_caps_at_partial_but_alternatives_still_score() -> None:
    malformed = _task(_load("Countries", "a"), _load("Rivers", "b"), _show("never_produced"))["reference_solutions"][0]
    well_formed = TWO_LAYERS["reference_solutions"][0]
    calls = [_load("Countries", "a"), _load("Rivers", "b"), _show("never_produced")]
    assert score_task(calls, {"reference_solutions": [malformed]})["geobenchx_match"] == 1
    good = [_load("Countries", "x"), _load("Rivers", "y"), _show("x", "y")]
    assert score_task(good, {"reference_solutions": [malformed, well_formed]})["geobenchx_match"] == 2


def test_scoring_rejects_malformed_and_over_limit_calls() -> None:
    assert (
        score_task([_load("Countries", "x"), _load("Rivers", "y"), ("visualize_geographies", None)], TWO_LAYERS)[
            "geobenchx_match"
        ]
        < 2
    )
    good = [_load("Countries", "x"), _load("Rivers", "y"), _show("x", "y")]
    padding = [("get_unique_values", {"dataframe_name": "x", "column": "NAME_EN"})] * (MAX_TOOL_CALLS - len(good) + 1)
    assert score_task(good + padding, TWO_LAYERS)["geobenchx_match"] == 0
    assert score_task(good + padding[1:], TWO_LAYERS)["geobenchx_match"] == 2
    assert parse_calls([{"type": "function_call", "name": "reject_task", "arguments": "{not json"}]) == [
        ("reject_task", None)
    ]
    reject = _task(("reject_task", {}))
    assert score_task([("reject_task", None)], reject)["geobenchx_match"] == 0
    assert score_task([("reject_task", {"reason": "no data for Mars"})], reject)["geobenchx_match"] == 2


def test_scoring_time_is_bounded_for_interchangeable_calls() -> None:
    task = _task(*[_load("Countries", f"g{i}") for i in range(8)], _show(*[f"g{i}" for i in range(8)]))
    calls = [_load("Countries", f"c{i}") for i in range(MAX_TOOL_CALLS - 1)] + [_show(*["c0"] * 8)]
    started = time.monotonic()
    result = score_task(calls, task)
    assert time.monotonic() - started < 5
    assert result["geobenchx_match"] == 1


def _table(dataset: str, handle: str) -> tuple[str, dict]:
    return "load_data", {"dataset": dataset, "output_dataframe_name": handle}


def _filter(source: str, target: str, **filters) -> tuple[str, dict]:
    return "filter_categorical", {"dataframe_name": source, "filters": filters, "output_dataframe_name": target}


def _map(source: str, mappingkey: str = "2022") -> tuple[str, dict]:
    return "make_choropleth_map", {"dataframe_name": source, "mappingkey": mappingkey, "colormap": "Reds"}


FILTERED_MAP = _task(
    _table("GDP", "t"),
    _load("Countries", "g"),
    _filter("g", "africa", CONTINENT="Africa"),
    _map("t"),
)


def test_tool_names_alone_earn_no_partial_credit() -> None:
    names_only = [("load_data", {}), ("load_geodata", {}), ("filter_categorical", {}), ("make_choropleth_map", {})]
    assert score_task(names_only, FILTERED_MAP)["geobenchx_match"] == 0
    # Right tools, right arguments, a wrong dataset: the step that loads the data is wrong.
    wrong_data = [
        _table("Population", "t"),
        _load("Countries", "g"),
        _filter("g", "africa", CONTINENT="Africa"),
        _map("t"),
    ]
    assert score_task(wrong_data, FILTERED_MAP)["geobenchx_match"] == 0
    # The categorical filter is not repeated: no partial credit either.
    wrong_filter = [_table("GDP", "t"), _load("Countries", "g"), _filter("g", "africa", CONTINENT="Asia"), _map("t")]
    assert score_task(wrong_filter, FILTERED_MAP)["geobenchx_match"] == 0
    # Data and filters are right and most steps match: a wrong map argument keeps partial credit.
    right_data = [
        _table("GDP", "t"),
        _load("Countries", "g"),
        _filter("g", "africa", CONTINENT="Africa"),
        _map("t", "2000"),
    ]
    assert score_task(right_data, FILTERED_MAP)["geobenchx_match"] == 1
    # A map with the right arguments but no data loaded earns nothing.
    assert score_task([_map("t")], FILTERED_MAP)["geobenchx_match"] == 0


def test_a_call_that_overwrites_a_handle_breaks_the_dataflow() -> None:
    overwritten = [
        _load("Countries", "x"),
        _load("Rivers", "y"),
        _load("Lakes", "x"),
        _show("x", "y"),
    ]
    assert score_task(overwritten, TWO_LAYERS)["geobenchx_match"] < 2
    # Overwriting before the producer is fine: the producer is then the latest writer.
    reordered = [_load("Lakes", "x"), _load("Countries", "x"), _load("Rivers", "y"), _show("x", "y")]
    assert score_task(reordered, TWO_LAYERS)["geobenchx_match"] == 2


def _merge(statkey: str, geokey: str) -> tuple[str, dict]:
    return "merge_dataframes", {
        "dataframe_name": "t",
        "geodataframe_name": "g",
        "statkey": statkey,
        "geokey": geokey,
        "output_dataframe_name": "m",
    }


def test_valid_country_join_keys_are_interchangeable() -> None:
    task = _task(_table("GDP", "t"), _load("Countries", "g"), _merge("Country Code", "WB_A3"), _map("m"))

    def score(statkey: str, geokey: str) -> int:
        calls = [_table("GDP", "t"), _load("Countries", "g"), _merge(statkey, geokey), _map("m")]
        return score_task(calls, task)["geobenchx_match"]

    assert score("Country Code", "WB_A3") == 2
    assert score("Country Code", "ISO_A3") == 2
    assert score("Country Name", "NAME_EN") == 2
    # An invalid pairing joins nothing.
    assert score("Country Name", "WB_A3") < 2
    assert score("Country Code", "NAME_EN") < 2


def test_steps_the_reference_marks_optional_may_be_left_out() -> None:
    task = _task(_load("Countries", "a"), _show("a"))
    task["reference_solutions"][0]["steps"][1]["comment"] = "Optional step."
    assert score_task([_load("Countries", "a")], task)["geobenchx_match"] == 2
    assert score_task([_load("Countries", "a"), _show("a")], task)["geobenchx_match"] == 2
    # A required step is never skipped, and a mismatched optional step costs nothing.
    assert score_task([], task)["geobenchx_match"] == 0
    wrong_layer = [_load("Countries", "a"), _show("missing")]
    assert score_task(wrong_layer, task)["geobenchx_match"] == 2


def test_arguments_the_task_text_does_not_fix_do_not_cost_credit() -> None:
    source = _table("GDP", "t")
    reference = {
        "dataframe_name": "t",
        "var1": "2018_x",
        "var2": "2018_y",
        "var1_name": "Freshwater withdrawals",
        "var2_name": "Rail lines",
    }
    task = _task(source, ("make_bivariate_map", reference))
    renamed = {**reference, "var1_name": "Water", "var2_name": "Railways"}
    assert score_task([source, ("make_bivariate_map", renamed)], task)["geobenchx_match"] == 2
    contours = _task(
        (
            "generate_contours_display",
            {"output_filename": "c.shp", "contour_interval": 36, "min_value": 0, "column_title": "snow"},
        )
    )
    other = {"output_filename": "c.shp", "contour_interval": 20, "max_value": 900, "column_title": "depth"}
    assert score_task([("generate_contours_display", other)], contours)["geobenchx_match"] == 2
    points = _load("Stations", "p")
    heatmap = _task(points, ("make_heatmap", {"geodataframe_name": "p", "value_column": "A", "output_html_name": "a"}))
    html = ("make_heatmap", {"geodataframe_name": "p", "value_column": "A", "output_html_name": "b"})
    assert score_task([points, html], heatmap)["geobenchx_match"] == 2
    # The column a heatmap is weighted by is not free.
    column = ("make_heatmap", {"geodataframe_name": "p", "value_column": "B", "output_html_name": "a"})
    assert score_task([points, column], heatmap)["geobenchx_match"] < 2


def test_numeric_conditions_ignore_spaces_around_comparison_operators() -> None:
    def condition(text: str) -> tuple[str, dict]:
        return "filter_numerical", {"dataframe_name": "t", "conditions": text, "output_dataframe_name": "r"}

    source = _table("Population", "t")
    task = _task(source, condition("pop_2010 > 5000"))
    for spelled in ("pop_2010>5000", "pop_2010  >  5000", "pop_2010 >5000"):
        assert score_task([source, condition(spelled)], task)["geobenchx_match"] == 2
    assert score_task([source, condition("pop_2010 > 6000")], task)["geobenchx_match"] < 2
    assert score_task([source, condition("pop_2010 >= 5000")], task)["geobenchx_match"] < 2


def test_call_limit_scores_zero_with_a_reference_index() -> None:
    good = [_load("Countries", "x"), _load("Rivers", "y"), _show("x", "y")]
    padding = [("get_unique_values", {"dataframe_name": "x", "column": "NAME_EN"})] * MAX_TOOL_CALLS
    scored = score_task(good + padding, TWO_LAYERS)
    assert scored["reward"] == 0.0
    assert scored["matched_reference_index"] == -1


def test_family_signature_ignores_the_order_of_the_tools() -> None:
    from resources_servers.geobenchx.prepare_data import _solution_signature

    def task(order: list[str]) -> dict:
        steps = [{"function_name": name, "arguments": {"dataset": "Population"}} for name in order]
        return {"reference_solutions": [{"steps": steps}]}

    assert _solution_signature(task(["load_data", "merge_dataframes"])) == _solution_signature(
        task(["merge_dataframes", "load_data"])
    )
