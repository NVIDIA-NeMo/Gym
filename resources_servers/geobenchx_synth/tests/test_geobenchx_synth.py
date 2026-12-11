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

from resources_servers.geobenchx_synth import templates as T
from resources_servers.geobenchx_synth.catalog import dataset_row, offered_entries
from resources_servers.geobenchx_synth.scoring import parse_answer, score


def _call(name):
    return {"type": "function_call", "name": name, "arguments": "{}", "call_id": name}


def _message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


SOLVE = {"task_kind": "solve", "answers": [412.0, 415.0], "rel_tol": 0.0, "abs_tol": 0.0}


def test_parse_answer_takes_last_answer_line():
    assert parse_answer("Answer: 3\nOn reflection...\nAnswer: 1,204.5") == 1204.5
    assert parse_answer("**Answer:** 17") == 17.0
    assert parse_answer("There are 17 schools.") is None


def test_solve_accepts_any_replayed_answer():
    assert score(SOLVE, [_call("load_geodata"), _message("Answer: 415")])["reward"] == 1.0
    assert score(SOLVE, [_call("load_geodata"), _message("Answer: 413")])["reward"] == 0.0


def test_solve_with_reject_scores_zero():
    out = [_call("load_geodata"), _call("reject_task"), _message("Answer: 412")]
    assert score(SOLVE, out)["reward"] == 0.0


def test_reject_requires_reject_last():
    task = {"task_kind": "reject", "answers": [], "rel_tol": 0.0, "abs_tol": 0.0}
    assert score(task, [_call("load_geodata"), _call("reject_task"), _message("Rejected.")])["reward"] == 1.0
    assert score(task, [_call("reject_task"), _call("load_geodata"), _message("Answer: 3")])["reward"] == 0.0
    assert score(task, [_message("Answer: 3")])["reward"] == 0.0


def test_control_needs_no_tools():
    task = {"task_kind": "control", "answers": [640.0], "rel_tol": 0.005, "abs_tol": 0.0}
    assert score(task, [_message("Answer: 640")])["reward"] == 1.0
    assert score(task, [_call("load_geodata"), _message("Answer: 640")])["reward"] == 0.0


ENTRIES = [
    {"name": "Counties, Iowa study counties", "kind": "counties", "state": "Iowa"},
    {"name": "OpenStreetMap points of interest, Iowa study counties", "kind": "osm_pois", "state": "Iowa"},
    {
        "name": "Microsoft building footprints, Story County, Iowa",
        "kind": "buildings",
        "state": "Iowa",
        "county": "Story County",
    },
    {
        "name": "USDA Cropland Data Layer 2022, Story County, Iowa, 30 m",
        "kind": "cdl",
        "state": "Iowa",
        "county": "Story County",
        "year": 2022,
    },
    {"name": "Counties, Kansas study counties", "kind": "counties", "state": "Kansas"},
    {"name": "Counties, Georgia study counties", "kind": "counties", "state": "Georgia"},
    {"name": "Cropland Data Layer acreage, Iowa", "kind": "table", "state": "Iowa"},
    {"name": "Cropland Data Layer acreage, Georgia", "kind": "table", "state": "Georgia"},
]


def test_offered_entries_stay_in_split():
    offered = offered_entries(ENTRIES, "Iowa", ["Iowa", "Kansas"])
    assert {e["state"] for e in offered} == {"Iowa", "Kansas"}


def test_dataset_row_restricts_catalog_enums():
    cat = T.Catalog(tuple(ENTRIES))
    task = T.buildings_on_crop(cat, "Iowa", "Story County", 2022, "corn")
    record = {**task.__dict__, "task_id": task.task_id, "split": "train", "answers": [5.0]}
    row = dataset_row(record, offered_entries(ENTRIES, "Iowa", ["Iowa", "Kansas"]))
    tools = {t["name"]: t for t in row["responses_create_params"]["tools"]}
    assert tools["load_data"]["parameters"]["properties"]["dataset"]["enum"] == ["Cropland Data Layer acreage, Iowa"]
    assert (
        "Cropland Data Layer acreage, Iowa"
        not in tools["load_geodata"]["parameters"]["properties"]["geodataset"]["enum"]
    )
    assert tools["get_raster_path"]["parameters"]["properties"]["rasterdataset"]["enum"] == [
        "USDA Cropland Data Layer 2022, Story County, Iowa, 30 m"
    ]
    assert (
        "Counties, Georgia study counties"
        not in tools["load_geodata"]["parameters"]["properties"]["geodataset"]["enum"]
    )
    assert task.plans[0][-1]["arguments"]["raster_path"] == {
        "raster": "USDA Cropland Data Layer 2022, Story County, Iowa, 30 m"
    }


def test_evaluate_combines_sub_results():
    from resources_servers.geobenchx_synth.synth_worker import _evaluate

    store = {"a": [1, 2, 3], "b": [1], "length": {"total_length_km": 4.0}, "y2020": [1, 2], "y2021": [1]}
    rows = lambda n: {"type": "rows", "name": n}  # noqa: E731
    assert _evaluate(store, {"type": "sub", "a": rows("b"), "b": rows("a")}) == -2
    assert _evaluate(store, {"type": "div", "a": rows("a"), "b": {"type": "length_km", "name": "length"}}) == 0.75
    assert _evaluate(store, {"type": "pct", "a": rows("b"), "b": rows("a")}) == 100 / 3
    assert _evaluate(store, {"type": "max", "items": [rows("a"), rows("missing")]}) == 3
    assert _evaluate(store, {"type": "argmax", "options": {"2020": rows("y2020"), "2021": rows("y2021")}}) == 2020.0
    assert _evaluate(store, {"type": "argmax", "options": {"2020": rows("b"), "2021": rows("y2021")}}) is None
    assert _evaluate(store, {"type": "div", "a": rows("a"), "b": rows("missing")}) is None


def test_evaluate_reads_table_columns():
    import pandas as pd

    from resources_servers.geobenchx_synth.synth_worker import _evaluate

    store = {"one": pd.DataFrame({"Corn acres": [120]}), "many": pd.DataFrame({"Corn acres": [100, 300, None]})}
    column = lambda n, agg: {"type": "column", "name": n, "column": "Corn acres", "agg": agg}  # noqa: E731
    assert _evaluate(store, column("one", "single")) == 120
    assert _evaluate(store, column("many", "single")) is None
    assert _evaluate(store, column("many", "sum")) == 400
    assert _evaluate(store, column("many", "mean")) == 200
    assert _evaluate(store, column("many", "max")) == 300
    assert _evaluate({"one": pd.DataFrame({"County": ["Story"]})}, column("one", "single")) is None


def test_inferred_prompts_name_no_dataset_or_class():
    cat = T.Catalog(tuple(ENTRIES))
    task = T.inferred_buildings_on_crop(cat, "Iowa", "Story County", 2022, "corn")
    assert "Cropland Data Layer" not in task.prompt and "code" not in task.prompt
    assert task.task_id != T.buildings_on_crop(cat, "Iowa", "Story County", 2022, "corn").task_id


def test_reject_prompts_name_counties_outside_catalog():
    for task in T.reject_tasks("Iowa", ["Story County"]):
        assert task.task_kind == "reject"
        assert task.plans == [[{"tool": "reject_task", "arguments": {}}]]


def _full_catalog(state, counties, years=(2020, 2021, 2022, 2023)):
    entries = [
        {"name": f"{kind} {state}", "kind": kind, "state": state}
        for kind in ("counties", "osm_roads", "osm_pois", "table")
    ]
    for county in counties:
        entries.append({"name": f"buildings {county}", "kind": "buildings", "state": state, "county": county})
        for year in years:
            entries.append(
                {"name": f"cdl {year} {county}", "kind": "cdl", "state": state, "county": county, "year": year}
            )
    return entries


def test_subtle_rejects_come_with_solvable_twins():
    cat = T.Catalog(
        tuple(_full_catalog("Iowa", ["Story County", "Polk County"]) + _full_catalog("Nebraska", ["Hall County"]))
    )
    tasks = T.subtle_rejects(
        cat,
        "Iowa",
        "Story County",
        "Polk County",
        "corn",
        ("Kansas", "Riley County"),
        ("Nebraska", "Hall County"),
        "school",
    )
    for reject, twin in zip(tasks[::2], tasks[1::2]):
        assert reject.task_kind == "reject" and twin.task_kind == "solve"
        assert twin.template == f"{reject.template}_twin"
    offered = [t for t in tasks if t.template.startswith("subtle_not_offered")]
    assert "Riley County, Kansas" in offered[0].prompt and "Hall County, Nebraska" in offered[1].prompt


def test_table_largest_change_takes_the_max_difference():
    import pandas as pd

    from resources_servers.geobenchx_synth.synth_worker import _evaluate

    cat = T.Catalog(tuple(_full_catalog("Iowa", ["Story County", "Polk County"])))
    task = T.table_largest_change(cat, "Iowa", ["Story County", "Polk County"], 2020, 2023, "corn")
    assert task.plans[0][1]["arguments"]["filters"] == {"County": ["Story"], "Year": [2020]}
    frame = lambda v: pd.DataFrame({"Corn acres": [v]})  # noqa: E731
    store = {"f0": frame(100), "l0": frame(90), "f1": frame(50), "l1": frame(80)}
    assert _evaluate(store, task.extract) == 30


def test_answer_reads_the_session_and_reports_lost_state() -> None:
    from resources_servers.geobenchx_synth.synth_worker import SynthWorker, upstream_worker

    worker = object.__new__(SynthWorker)
    worker._sessions = {"live": ({"data_store": {}}, 0.0)}

    assert worker.answer("live", {"type": "rows", "name": "missing"}) == {"ok": True, "value": 0}
    lost = worker.answer("gone", {"type": "rows", "name": "missing"})
    assert lost == {"ok": False, "result": upstream_worker.LOST_STATE, "lost_state": True}


def test_parse_answer_accepts_bold_label_before_colon():
    assert parse_answer("**Answer**: 17") == 17.0
    assert parse_answer("**Final Answer**: 17") == 17.0


def test_solve_requires_at_least_one_tool_call():
    assert score(SOLVE, [_message("Answer: 412")])["reward"] == 0.0


def test_dataset_rows_validate_against_the_verify_request():
    from resources_servers.geobenchx_synth.app import GeoBenchXSynthVerifyRequest
    from resources_servers.geobenchx_synth.task_data import TaskData

    cat = T.Catalog(tuple(ENTRIES))
    offered = offered_entries(ENTRIES, "Iowa", ["Iowa", "Kansas"])
    solve = T.buildings_on_crop(cat, "Iowa", "Story County", 2022, "corn")
    tasks = [(solve, [5.0]), (T.reject_tasks("Iowa", ["Story County"])[0], []), (T.control_tasks("Iowa")[0], None)]
    response = {
        "id": "r",
        "created_at": 0,
        "model": "m",
        "object": "response",
        "output": [
            {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Answer: 5", "annotations": []}],
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }
    for task, answers in tasks:
        record = {**task.__dict__, "task_id": task.task_id, "split": "train"}
        if answers is not None:
            record["answers"] = answers
        row = dataset_row(record, offered)
        TaskData.model_validate(row)
        request = GeoBenchXSynthVerifyRequest.model_validate({**row, "response": response})
        assert request.task_kind == task.task_kind and request.split == "train"


SYNTH_TOOLS = """
import json

import pandas as pd

GEO_CATALOG = {"upstream layer": "upstream.shp"}
RASTER_CATALOG = {"upstream raster": "upstream.tif"}
DATA_CATALOG = {"upstream table": "upstream.csv"}
GEO_CATALOG_PATH = DATA_CATALOG_PATH = "/upstream"


def show_catalogs(state):
    return json.dumps([GEO_CATALOG, RASTER_CATALOG, DATA_CATALOG, GEO_CATALOG_PATH, DATA_CATALOG_PATH])


def select_features_by_spatial_relationship(features_geodataframe_name, output_geodataframe_name, state):
    state["data_store"][output_geodataframe_name] = pd.DataFrame({"index_right": [0, 1, 2]}, index=[7, 7, 8])
    return "Selected 3 features"


def describe(name, state):
    frame = state["data_store"][name]
    return f"{len(frame)} {list(frame.columns)}"
"""

CATALOG = [
    {"name": "Counties, Iowa study counties", "kind": "counties", "state": "Iowa", "file": "iowa/counties.gpkg"},
    {"name": "USDA Cropland Data Layer 2022, Iowa", "kind": "cdl", "state": "Iowa", "file": "iowa/cdl_2022.tif"},
    {"name": "Cropland Data Layer acreage, Iowa", "kind": "table", "state": "Iowa", "file": "iowa/acreage.csv"},
]


def _server(tmp_path):
    import json
    import sys
    from unittest.mock import MagicMock

    from nemo_gym.client import ServerClient
    from resources_servers.geobenchx_synth.app import (
        GeoBenchXSynthResourcesServer,
        GeoBenchXSynthResourcesServerConfig,
    )

    tools = tmp_path / "upstream" / "geobenchx"
    tools.mkdir(parents=True)
    (tools / "__init__.py").write_text("")
    (tools / "tools.py").write_text(SYNTH_TOOLS)
    (tmp_path / "geo").mkdir()
    (tmp_path / "geo" / "catalog.json").write_text(json.dumps(CATALOG))
    config = GeoBenchXSynthResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        upstream_python=sys.executable,
        upstream_src=str(tmp_path / "upstream"),
        geo_data_path=str(tmp_path / "geo"),
        scratch_path=str(tmp_path / "scratch"),
        num_tool_workers=1,
        tool_timeout_s=30,
    )
    return GeoBenchXSynthResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


async def test_synth_worker_serves_the_task_catalog(tmp_path) -> None:
    import json

    pool = _server(tmp_path)._pool
    try:
        await pool.reset("a")
        out = await pool.call("a", "show_catalogs", {})
        assert out["ok"], out["result"]
        geo = str(tmp_path / "geo")
        assert json.loads(out["result"]) == [
            {"Counties, Iowa study counties": "iowa/counties.gpkg"},
            {"USDA Cropland Data Layer 2022, Iowa": "iowa/cdl_2022.tif"},
            {"Cropland Data Layer acreage, Iowa": "iowa/acreage.csv"},
            geo,
            geo,
        ]
        names = {"features_geodataframe_name": "pois", "output_geodataframe_name": "near"}
        assert (await pool.call("a", "select_features_by_spatial_relationship", names))[
            "result"
        ] == "Selected 2 features"
        assert (await pool.call("a", "describe", {"name": "near"}))["result"] == "2 []"
    finally:
        await pool.close()


def test_lost_tool_state_is_masked_in_verify(tmp_path) -> None:
    import json

    from fastapi.testclient import TestClient

    server = _server(tmp_path)

    class FakePool:
        def __init__(self, reply):
            self.reply = reply
            self.resets = []
            self.releases = []

        async def start(self):
            pass

        async def close(self):
            pass

        async def reset(self, sid):
            self.resets.append(sid)
            return {"ok": True}

        async def release(self, sid):
            self.releases.append(sid)
            return {"ok": True}

        async def call(self, sid, tool, args):
            return self.reply

    pool = FakePool({"ok": False, "result": "Error: session state was lost", "lost_state": True})
    server._pool = pool
    client = TestClient(server.setup_webserver())
    assert client.post("/seed_session", json={}).status_code == 200
    lost_call = client.post("/load_geodata", json={"geodataset": "Counties"})
    assert lost_call.status_code == 404
    body = {
        "task_id": "synth-lost-1",
        "activity": "geobenchx_synth",
        "template": "building_count",
        "task_kind": "solve",
        "state": "Iowa",
        "county": "Story County",
        "split": "train",
        "answers": [42.0],
        "rel_tol": 0.01,
        "abs_tol": 0.0,
        "responses_create_params": {"input": [{"role": "user", "content": "q"}]},
        "response": {
            "id": "r",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "output": [
                {"id": "fc", "call_id": "c", "type": "function_call", "name": "load_geodata", "arguments": "{}"},
                {"id": "fco", "call_id": "c", "type": "function_call_output", "output": json.dumps(lost_call.json())},
                {
                    "id": "m",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Answer: 0", "annotations": []}],
                },
            ],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        },
    }
    reply = client.post("/verify", json=body).json()
    assert reply["mask_sample"] is True
    assert reply["reward"] == 0.0
    assert len(pool.releases) == 1
