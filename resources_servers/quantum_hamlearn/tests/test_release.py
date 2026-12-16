# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test the launch protocol and public file boundary without simulator dependencies."""

import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path

import pytest

from resources_servers.quantum_hamlearn import release
from resources_servers.quantum_hamlearn.lab import LabError


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path.resolve()
    for task in release.TASKS:
        bundle = root / "harbor_tasks" / task
        bundle.mkdir(parents=True)
        (bundle / "task.toml").write_text("[verifier]\ntimeout_sec = 10\n")
        (bundle / "instruction.md").write_text(f"Public {task}")
        data = root / "configs" / "task_materials" / task
        (data / "public").mkdir(parents=True)
        (data / "public" / "index.json").write_text("12345")
        (data / "hidden").mkdir()
        (data / "hidden" / "answers.json").write_text("private")
    monkeypatch.setattr(release, "checkout", lambda: root)
    monkeypatch.setenv("QUANTUM_HARBOR_PYTHON", sys.executable)
    monkeypatch.setenv("QUANTUM_HAMLEARN_KEY", "must-never-reach-worker")
    script = root / "worker.py"
    script.write_text("""
import json, os, sys
from pathlib import Path
assert 'QUANTUM_HAMLEARN_KEY' not in os.environ
Path('submission').mkdir()
for line in sys.stdin:
    request = json.loads(line)
    op = request['op']
    if op == 'list':
        reply = {'tools': [{'name': n} for n in ('measure', 'submit_final_answer')]}
    elif op == 'stall':
        import time
        time.sleep(60)
    elif op == 'grade':
        reply = {'reward': 0}
    elif op == 'call':
        reply = {'result': request['arguments']['value']}
    else:
        reply = {'error': 'bad worker'}
    print(json.dumps(reply), flush=True)
""")
    monkeypatch.setattr(release, "WORKER", script)
    return root


def test_all_public_examples(root: Path) -> None:
    rows = release.release_rows()
    assert len(rows) == len({r["instance_id"] for r in rows}) == 5
    assert len({r["public_sha256"] for r in rows}) == 5
    for row, task in zip(rows, release.TASKS, strict=True):
        params = row["responses_create_params"]
        assert row["split"] == "eval" and params["input"][1]["content"] == "Public " + task
        assert "index.json" in params["input"][0]["content"] and "answers.json" not in json.dumps(row)
        assert [tool["name"] for tool in params["tools"]] == ["qsim"]
        with pytest.raises(LabError):
            release.ReleaseLab(row["instance_id"], "0" * 64)
    with pytest.raises(LabError):
        release.ReleaseLab("release-unknown", "")
    with pytest.raises(LabError):
        release.task_row(root, "../unknown")
    (root / "harbor_tasks" / release.TASKS[0] / "task.toml").unlink()
    with pytest.raises(RuntimeError, match="task list"):
        release.release_rows()


def test_private_paths_pagination_and_grading(root: Path) -> None:
    item = release.release_rows()[0]
    with closing(release.ReleaseLab(item["instance_id"], item["public_sha256"])) as lab:
        scratch = lab.scratch
        assert lab.call("list_tools", {})["names"] == ["measure", "submit_final_answer"]
        assert lab.call("list_tools", {"name": "measure"}) == {"name": "measure"}
        assert lab.call("measure", {"value": [1, 2]}) == {"result": [1, 2]}
        text = "a" * (release.PAGE_SIZE - 2) + "Ω" * 16
        page = lab.call("measure", {"value": text})
        next_page = lab.call("read_file", {"path": page["path"], "offset": page["next_offset"]})
        assert next_page["next_offset"] is None and json.loads(page["text"] + next_page["text"]) == text
        assert lab.call("read_file", {"path": "/task_materials/index.json", "offset": 2})["text"] == "345"
        (lab.public / "alias").symlink_to(lab.public.parent / "hidden" / "answers.json")
        for path in (
            "/qsim_logs/experiment_log.jsonl",
            "/task_materials/alias",
            "/task_materials/../hidden/answers.json",
            "/task_materials//etc/passwd",
            "/replies/unknown",
        ):
            with pytest.raises(LabError):
                lab.call("read_file", {"path": path})
        for name, args in [
            ("grade", {}),
            ("list_tools", {"name": "grade"}),
            ("read_file", {}),
            ("read_file", {"path": "/task_materials/index.json", "offset": -1}),
            ("read_file", {"path": "/task_materials/index.json", "offset": 6}),
            ("write_submission", {"filename": "answer", "text": "abc"}),
            ("measure", {"value": float("nan")}),
        ]:
            with pytest.raises(LabError):
                lab.call(name, args)
        with pytest.raises(RuntimeError, match="operation failed"):
            lab._request({"op": "bad"})
        assert lab.verify() == {"reward": 0.0, "passed": False, "status": "rejected"}
    lab.close()
    assert not scratch.exists()
    with pytest.raises(RuntimeError, match="unavailable"):
        lab.verify()


def test_file_submission_and_invalid_verdict(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    item = release.task_row(root, "time_budgeted_hamlearn_10q")
    with closing(release.ReleaseLab(item["instance_id"], item["public_sha256"])) as lab:
        args = {"filename": "answer.json", "text": '{"x":'}
        first = lab.call("write_submission", args)
        last = lab.call("write_submission", {**args, "text": "1}", "offset": first["next_offset"]})
        assert last["answer_sha256"] == hashlib.sha256(b'{"x":1}').hexdigest()
        for changes in ({"filename": "../escape"}, {"offset": 1}, {"text": ""}, {"offset": True}):
            with pytest.raises(LabError):
                lab.call("write_submission", args | changes)
        monkeypatch.setattr(release, "MAX_BYTES", 3)
        with pytest.raises(LabError, match="storage"):
            lab.call("write_submission", args)
        monkeypatch.setattr(lab, "_request", lambda *a, **kw: {"reward": True})
        with pytest.raises(RuntimeError, match="verdict"):
            lab.verify()


def test_pinned_revision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("QUANTUM_HARBOR_ROOT", str(tmp_path))
    for revision, status in (("other", b""), (release.REVISION, b"M tests/test.sh"), (release.REVISION, b"")):
        outputs = iter((revision, status))
        monkeypatch.setattr(release.subprocess, "check_output", lambda *a, **kw: next(outputs))
        if revision == release.REVISION and not status:
            assert release.checkout() == tmp_path.resolve()
        else:
            with pytest.raises(RuntimeError, match="clean"):
                release.checkout()


def test_missing_submission_tool_and_dead_worker(root: Path) -> None:
    item = release.release_rows()[0]
    release.WORKER.write_text("print('{\"tools\":[]}', flush=True)\n")
    with pytest.raises(RuntimeError, match="submission tool"):
        release.ReleaseLab(item["instance_id"], item["public_sha256"])
    release.WORKER.write_text("raise SystemExit(1)\n")
    with pytest.raises(RuntimeError, match="Incomplete Qsim reply|unavailable"):
        release.ReleaseLab(item["instance_id"], item["public_sha256"])


def test_timeout_reaps_worker_without_a_grade(root: Path) -> None:
    item = release.release_rows()[0]
    with closing(release.ReleaseLab(item["instance_id"], item["public_sha256"])) as lab:
        worker = lab._process
        with pytest.raises(RuntimeError, match="Incomplete Qsim reply"):
            lab._request({"op": "stall"}, timeout=1)
        assert worker.wait(timeout=3) != 0
    assert not lab.scratch.exists()
