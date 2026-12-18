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
"""Exercise v1.1 reviewer cases through grading, preparation and cleanup."""

import ast
import importlib
import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from responses_api_agents.saas_bench_agent.tests.test_wrapper_actor import native as native
from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


@pytest.mark.parametrize("missing_summary", [False, True])
def test_verifier_requires_summary_and_retains_task_failures(native, tmp_path, missing_summary):
    runner = importlib.import_module("saas_bench.verify_runner")
    script = tmp_path / "verify.py"
    report = "[PASS] (1pt) completed check\n"
    if not missing_summary:
        report += "[FAIL] (3pt) required user field  (exception: Status field not found)\n"
        report += "SCORE: 0.250 PASS: False (1/4)\n"
    script.write_text(f"import sys\nprint({report!r},file=sys.stderr)\nsys.exit(1)\n")
    result = runner.run_verify(
        {"task_id": "fixture", "verify_py_path": str(script)}, 0, {}, "localhost", str(tmp_path)
    )
    if missing_summary:
        assert result["status"] == "ERROR" and result["score"] == 0
        assert "SCORE line" in result["error"]
    else:
        assert result["status"] == "FAIL" and result["score"] == 0.25
        assert result["checks"][1]["status"] == "FAIL"


@pytest.mark.parametrize("purpose", ["evaluation", "grpo"])
def test_prepared_rows_bind_routing_and_seed_context(native, tmp_path, monkeypatch, purpose):
    from benchmarks.saas_bench_v11 import prepare

    bundle = tmp_path / "bundle"
    for name in ["saas_bench/__init__.py", "saas_bench/opencode/__init__.py"]:
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("")
    for name in ["loader.py", "opencode/core.py", "opencode/prompts.py"]:
        shutil.copy2(RELEASE / "saas_bench" / name, bundle / "saas_bench" / name)
    (bundle / "saas_bench/apps.yaml").write_text("apps:\n  fixture: {}\n")
    (bundle / "environment-manifest.json").write_text(json.dumps({"training_tasks_dir": "custom"}))
    task = bundle / ("tasks" if purpose == "evaluation" else "custom") / "fixture"
    task.mkdir(parents=True)
    (task / "meta.json").write_text(json.dumps({"task_id": "fixture", "meta_data": {"sites": ["fixture"]}}))
    (task / "description.md").write_text("Create the requested record")
    (task / "verify.py").write_text("print('SCORE: 0.000 PASS: False (0/1)')\n")
    monkeypatch.setattr(prepare, "prepare_bundle", lambda **kwargs: bundle)
    output = prepare.prepare(
        data_dir=tmp_path,
        image_dir=tmp_path,
        raw_images_dir=tmp_path,
        bundle_root=bundle,
        output_fpath=tmp_path / "rows.jsonl",
        training_tasks=task.parent if purpose == "grpo" else None,
        task_selector="fixture",
        purpose=purpose,
    )
    (row,) = [json.loads(line) for line in output.read_text().splitlines()]
    assert row["agent_ref"] == {"type": "responses_api_agents", "name": "saas_bench_agent"}
    assert row["task_source"] == row["agent_ref"]["name"]
    assert row["task_id"] == row["verifier_metadata"]["task_id"] == "fixture"
    assert row["agent_context"]["agent"]["values"]["row"] == {
        key: row[key] for key in ("responses_create_params", "verifier_metadata")
    }


@pytest.mark.parametrize("invalid", ["json", "description"])
def test_public_training_preparation_rejects_partial_inventory(native, tmp_path, monkeypatch, invalid):
    from benchmarks.saas_bench_v11 import prepare

    bundle = tmp_path / "bundle"
    for name in ["saas_bench/__init__.py", "saas_bench/opencode/__init__.py"]:
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("")
    for name in ["loader.py", "opencode/core.py", "opencode/prompts.py"]:
        shutil.copy2(RELEASE / "saas_bench" / name, bundle / "saas_bench" / name)
    (bundle / "saas_bench/apps.yaml").write_text("apps:\n  fixture: {}\n")
    (bundle / "environment-manifest.json").write_text(json.dumps({"training_tasks_dir": "custom"}))
    for name in ["valid", "broken"]:
        task = bundle / "custom" / name
        task.mkdir(parents=True)
        (task / "meta.json").write_text(json.dumps({"task_id": name, "meta_data": {"sites": ["fixture"]}}))
        (task / "description.md").write_text("Create the requested record")
    bad = bundle / "custom/broken"
    if invalid == "json":
        (bad / "meta.json").write_text("{invalid")
    else:
        (bad / "description.md").unlink()
    monkeypatch.setattr(prepare, "prepare_bundle", lambda **kwargs: bundle)
    output = tmp_path / "train.jsonl"
    with pytest.raises(subprocess.CalledProcessError):
        prepare.prepare(
            data_dir=tmp_path,
            image_dir=tmp_path,
            raw_images_dir=tmp_path,
            bundle_root=bundle,
            output_fpath=output,
            training_tasks=bundle / "custom",
            purpose="grpo",
        )
    assert not output.exists()


def test_hosted_pacer_reservations_survive_a_second_read(native, tmp_path, monkeypatch):
    path = RELEASE / "saas_bench/sdg/agent_exploration.py"
    function = next(
        node for node in ast.parse(path.read_text()).body if getattr(node, "name", "") == "_take_hosted_request_slot"
    )
    clock = SimpleNamespace(now=100.0, delays=[])

    def sleep(delay):
        clock.delays.append(delay)
        clock.now += delay

    namespace = {"os": os, "Path": Path, "time": SimpleNamespace(time=lambda: clock.now, sleep=sleep)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setenv("SAAS_EXPLORATION_API_PACE_FILE", str(tmp_path / "pace"))
    monkeypatch.setenv("SAAS_EXPLORATION_API_MIN_INTERVAL_SECONDS", "10")
    assert namespace["_take_hosted_request_slot"]() == 0
    assert namespace["_take_hosted_request_slot"]() == 10
    assert clock.delays == [10]
    assert float((tmp_path / "pace").read_text()) == 110


@pytest.mark.parametrize("date,passed", [(None, False), ("2025-05-13", False), ("2025-05-14", True)])
def test_captured_at_null_does_not_satisfy_the_required_date(native, date, passed):
    path = RELEASE / "tasks/uni-m/Software/software_025/verify.py"
    function = next(
        node for node in ast.parse(path.read_text()).body if getattr(node, "name", "") == "check_6_captured_at"
    )
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE TABLE database_field (id INTEGER, table_id INTEGER, name TEXT)")
        database.execute("INSERT INTO database_field VALUES (2, 1, 'Captured At')")
        database.execute("CREATE TABLE database_table_1 (trashed BOOLEAN, field_2 TEXT)")
        database.execute("INSERT INTO database_table_1 VALUES (false, ?)", (date,))
        results = []

        def query(sql):
            return str(database.execute(sql.replace("::text", "")).fetchone()[0])

        namespace = {
            "_get_baserow_table_id": lambda: 1,
            "baserow_db_query": query,
            "get_lint_truth": lambda: {"total": 1},
            "check": lambda *args: results.append(args),
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        namespace["check_6_captured_at"]()
        assert len(results) == 1 and results[0][2] is passed


def test_failed_enroot_removal_retains_the_cleanup_journal(native, tmp_path, monkeypatch):
    slots = importlib.import_module("saas_bench.enroot_slot")
    state, data = tmp_path / "state", tmp_path / "worker-data"
    state.mkdir()
    (data / "fixture").mkdir(parents=True)
    journal = state / "fixture.enroot.pid"
    journal.write_text("0")
    monkeypatch.setattr(slots, "_STATE_DIR", state)
    monkeypatch.setattr(slots, "_ENROOT_DATA_PATH", str(data))
    monkeypatch.setattr(slots, "_kill_process_group", lambda *args: None)
    monkeypatch.setattr(slots, "_kill_pid", lambda *args: None)
    monkeypatch.setattr(slots.time, "sleep", lambda *args: None)
    monkeypatch.setattr(slots.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
    with pytest.raises(RuntimeError, match="journal retained"):
        slots.stop_enroot_app("fixture")
    assert journal.exists() and (data / "fixture").exists()


def test_v11_benchmark_catalog_manifest(native):
    from nemo_gym.environment import load_manifest

    manifest = load_manifest(RELEASE.parents[2] / "benchmarks/saas_bench_v11/manifest.yaml")
    assert manifest.name == "saas_bench_v11" and manifest.experimental


def test_healthcare_missing_form_and_workbook_fail_without_recursive_exception(native):
    path = RELEASE / "tasks/uni-m/Healthcare/healthcare_045/verify.py"
    names = {"CheckFail", "_exc_detail", "_get_form", "_get_workbook"}
    nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names]
    namespace = {
        "json": json,
        "opnform_sql": lambda *args: "",
        "FORM_TITLE": "fixture",
        "_form_cache": None,
        "_wb_cache": {"err": "workbook absent"},
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    failure = namespace["CheckFail"]
    assert namespace["_exc_detail"](failure("missing")) == "missing"
    assert namespace["_exc_detail"](RuntimeError("db unavailable")) == "exception: db unavailable"
    for name in ["_get_form", "_get_workbook"]:
        with pytest.raises(failure):
            namespace[name]()


def test_stop_apps_attempts_every_app_and_retains_errors(native, monkeypatch):
    slot = importlib.import_module("saas_bench.slot")
    manager = slot.SlotManager.__new__(slot.SlotManager)
    stopped = []

    def stop(app):
        stopped.append(app)
        if app == "failed":
            raise RuntimeError("removal failed")

    monkeypatch.setattr(manager, "_stop_one", stop)
    monkeypatch.setattr(manager, "_release_ports", lambda apps: None)
    with pytest.raises(ExceptionGroup):
        manager.stop_apps(["failed", "healthy"])
    assert stopped == ["failed", "healthy"]


def test_app_registry_markers_and_extra_readiness_paths_are_probed(native, monkeypatch):
    slot = importlib.import_module("saas_bench.slot")
    monkeypatch.setattr(slot, "_ENROOT", False)
    monkeypatch.setattr(slot, "_NRT", False)
    monkeypatch.setattr(slot.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    probes = []

    def ready(port, path, timeout, hostname, **kwargs):
        probes.append((path, kwargs))
        return 0

    monkeypatch.setattr(slot, "_wait_ready", ready)
    manager = slot.SlotManager(
        {
            "fixture": {
                "app_index": 0,
                "start": "true",
                "health_path": "/health",
                "health_bad_markers": ["booting"],
                "health_required_markers": ["ready"],
                "extra_health_paths": ["/api/ready"],
            }
        },
        0,
    )
    manager._start_one("fixture", "localhost")
    assert [path for path, _ in probes] == ["/health", "/api/ready"]
    assert all(options["contains"] == ["ready"] and options["not_contains"] == ["booting"] for _, options in probes)


@pytest.mark.parametrize("fault", ["bad_marker", "missing_marker", "extra_path"])
def test_grading_rechecks_readiness_after_successful_startup(native, tmp_path, monkeypatch, fault):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    slot = importlib.import_module("saas_bench.slot")
    runner = importlib.import_module("saas_bench.verify_runner")
    verifier = importlib.import_module("saas_bench.opencode.verifier")
    state = {"healthy": True}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            broken = not state["healthy"]
            self.send_response(503 if broken and fault == "extra_path" and self.path == "/api/ready" else 200)
            self.end_headers()
            body = "ready"
            if broken and fault == "bad_marker":
                body = "ready Internal Server Error"
            elif broken and fault == "missing_marker":
                body = "booting"
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    probe = slot._wait_ready
    monkeypatch.setattr(slot, "_READY_INTERVAL", 0.001)
    monkeypatch.setattr(
        slot, "_wait_ready", lambda port, path, timeout, host, **kw: probe(port, path, 0.04, host, **kw)
    )
    cfg = {
        "health_path": "/",
        "health_bad_markers": ["Internal Server Error"],
        "health_required_markers": ["ready"],
        "extra_health_paths": ["/api/ready"],
    }
    import yaml

    load = yaml.safe_load
    monkeypatch.setattr(
        yaml, "safe_load", lambda text: {"apps": {"fixture": cfg}} if "roundcubemail:" in text else load(text)
    )
    script = tmp_path / "verify.py"
    script.write_text("import sys\nprint('[PASS] (1pt) state\\nSCORE: 1.000 PASS: True (1/1)',file=sys.stderr)\n")
    task = {"task_id": "fixture", "verify_py_path": str(script), "meta": {"meta_data": {"sites": ["fixture"]}}}
    try:
        slot._wait_app_ready(http.server_port, cfg, 1, "127.0.0.1")
        state["healthy"] = False
        result = runner.run_verify(task, 0, {"fixture": http.server_port}, "127.0.0.1", str(tmp_path))
        assert result["status"] == "ERROR" and result["score"] == 0
        outcome = verifier.native_verification_outcome(result)
        assert outcome["mask_sample"] is True
        assert outcome["reward"] == 0
        assert outcome["verifier_diagnostics"]["unavailable"] is True
        state["healthy"] = True
        recovered = runner.run_verify(task, 0, {"fixture": http.server_port}, "127.0.0.1", str(tmp_path))
        assert recovered["score"] == 1 and recovered["status"] == "PASS"
    finally:
        http.shutdown()
        http.server_close()
        thread.join()
