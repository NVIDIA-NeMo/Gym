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

import hashlib
import io
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.three_d_codebench import prepare, score_views


@pytest.mark.parametrize("single_turn", [True, False])
@pytest.mark.parametrize("track", prepare.TRACKS)
def test_track_preparation(tmp_path, monkeypatch, track, single_turn):
    case = "Chair_seed0"
    release_track = track.replace("3d", "3D") + "_agent"
    prompt = f"Working directory: /lab/yipeng/infinigen/eval/results/{release_track}/gpt-5.5/{case}. Hard time budget: 600s."
    renderer = b"renderer fixture"
    monkeypatch.setattr(prepare, "RENDER_SHA256", hashlib.sha256(renderer).hexdigest())

    def fetch(url, *, timeout):
        if "/api/datasets/" in url:
            names = [case] + [f"Object{i}_seed0" for i in range(211)]
            data = json.dumps([{"path": "3DCodeBench/" + name, "type": "directory"} for name in names]).encode()
        elif url == prepare.RENDER_URL:
            data = renderer
        elif url.endswith("/LICENSE"):
            data = b"license"
        elif url.endswith("/prompt_description.txt"):
            data = b"Describe a chair"
        elif url.endswith(f"/{track}_system_prompt.txt"):
            data = b"Published system prompt"
        elif url.endswith("/agent_prompt.txt"):
            data = prompt.encode()
        elif url.endswith(f"/{case}.py"):
            data = b"hidden reference solution"
        elif url.endswith(prepare.VIEWS):
            data = Path(url).name.encode()
        else:
            pytest.fail(f"Unexpected download {url}")
        return io.BytesIO(data)

    monkeypatch.setattr(prepare, "urlopen", fetch)
    dataset = prepare.prepare(
        tmp_path / track, track=track, image="runtime:pin", cases=[case], single_turn=single_turn
    )
    task = dataset / case
    step = task / "steps/model"
    assert (task / "solution/reference.py").read_bytes() == b"hidden reference solution"
    assert (task / "tests/render.py").read_bytes() == renderer
    for name in ("build_scene.py", "load_scene.py", "verify.py"):
        assert (task / "tests" / name).read_bytes() == (prepare.TEMPLATES / name).read_bytes()
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["artifacts"] == ["/workspace/Chair_seed0.py"]
    assert config["verifier"]["network_mode"] == "no-network"
    assert config["steps"][0]["agent"]["timeout_sec"] == 600
    instruction = (step / "instruction.md").read_text()
    if single_turn:
        assert (task / "single_turn_track.txt").read_text() == track
        assert (task / "system_prompt.txt").read_text() == "Published system prompt"
        assert instruction == (prepare.IMAGE_TASK_USER_TEXT if track == "image_to_3d" else "Describe a chair")
        assert tomllib.loads((dataset / "dataset.toml").read_text())["gym"]["allowed_agents"] == ["simple_agent"]
    else:
        expected = "Working directory: /workspace. Hard time budget: 600s."
        if track == "image_to_3d":
            expected += "\n\nUse the Read tool on these four published reference images before writing code:\n"
            expected += "\n".join(f"/workspace/views/{name}" for name in prepare.VIEWS) + "\n"
        assert instruction == expected
    files = sorted(p.name for p in (step / "workdir").rglob("*") if p.is_file())
    assert files == (list(prepare.VIEWS) if track == "image_to_3d" else [])
    assert "hidden reference solution" not in instruction


@pytest.fixture
def view_rollouts(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "tasks"
    rows = []
    for case, status, rendered in (
        ("Chair_seed0", "OK", prepare.VIEWS),
        ("Table_seed0", "ERR_TIMEOUT", prepare.VIEWS[:2]),
        ("Bowl_seed0", "MISSING", ()),
    ):
        views = dataset / case / "steps/model/workdir/views"
        views.mkdir(parents=True)
        (dataset / case / "task.toml").touch()
        for name in prepare.VIEWS:
            (views / name).write_bytes(b"reference")
        logs = tmp_path / "logs" / case
        logs.mkdir(parents=True)
        (logs / "execution.json").write_text(json.dumps({"case": case, "status": status}))
        if rendered:
            (logs / "renders").mkdir()
            for name in rendered:
                (logs / "renders" / name).write_bytes(name.encode())
        rows.append(
            {
                "_ng_task_id": {"task_id": case},
                "turns": [{"verifier_logs_dir": f"logs/{case}"}],
                "reward": int(status == "OK"),
            }
        )
    path = tmp_path / "rollouts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return dataset, path


@pytest.mark.parametrize("encoder", ["siglip2", "dinov3"])
def test_view_scorer_receives_all_available_views(tmp_path, monkeypatch, view_rollouts, encoder):
    dataset, path = view_rollouts
    scorer = tmp_path / "metrics/image_similarity.py"
    scorer.parent.mkdir()
    scorer.touch()
    monkeypatch.setattr(score_views, "SCORER_SHA256", hashlib.sha256(scorer.read_bytes()).hexdigest())
    output = tmp_path / "report.json"
    argv = [
        "score_views",
        f"--dataset={dataset}",
        f"--rollouts={path}",
        f"--checkout={tmp_path}",
        f"--output={output}",
        f"--encoder={encoder}",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    def run(cmd, *, check):
        assert check and cmd[cmd.index("--encoder") + 1] == encoder
        results = Path(cmd[cmd.index("--results-root") + 1]) / "opencode"
        references = Path(cmd[cmd.index("--data-root") + 1])
        assert len(list(references.glob("*/images/*.png"))) == 12
        assert {p.name for p in (results / "Chair_seed0/renders").iterdir()} == set(prepare.VIEWS)
        partial = results / "Table_seed0/renders"
        assert {p.name: p.read_text() for p in partial.iterdir()} == {name: name for name in prepare.VIEWS[:2]}
        assert list((results / "Bowl_seed0/renders").iterdir()) == []
        (results / "_metrics").mkdir()
        (results / "_metrics" / f"image_similarity_{encoder}.json").write_text("{}")

    monkeypatch.setattr(score_views.subprocess, "run", run)
    score_views.main()
    assert output.is_file()


def test_view_scores_refuse_masked_rows(tmp_path, view_rollouts):
    dataset, path = view_rollouts
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["mask_sample"] = True
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Missing executability"):
        score_views.collect_views(dataset, path, results=tmp_path / "masked", references=tmp_path / "unused")


def test_missing_script_is_a_measured_zero(tmp_path):
    from benchmarks.three_d_codebench.harbor.verify import grade

    logs = tmp_path / "logs"
    grade("Chair_seed0", workspace=tmp_path, logs=logs, renderer=tmp_path / "renderer")
    assert json.loads((logs / "execution.json").read_text())["status"] == "MISSING"
    assert json.loads((logs / "reward.json").read_text()) == {"executability": 0, "reward": 0}


def test_unavailable_renderer_does_not_write_a_zero(tmp_path, monkeypatch):
    from benchmarks.three_d_codebench.harbor import verify

    script = tmp_path / "Chair_seed0.py"
    script.touch()
    logs = tmp_path / "logs"
    monkeypatch.setattr(verify.subprocess, "check_output", lambda *args, **kwargs: "Blender 5.2.0\n")
    with pytest.raises(RuntimeError, match="Expected Blender 5.0.0"):
        verify.grade("Chair_seed0", workspace=tmp_path, logs=logs, renderer=tmp_path / "renderer")
    assert not (logs / "reward.json").exists()


@pytest.mark.parametrize("handoff", ["missing", "symlink", "empty", "failed", "timeout", "no_mesh", "valid"])
def test_only_renderer_evidence_counts(tmp_path, monkeypatch, handoff):
    from benchmarks.three_d_codebench.harbor import verify

    (tmp_path / "Chair_seed0.py").write_text("pass")
    for name in ("render.py", "build_scene.py", "load_scene.py"):
        (tmp_path / name).touch()
    logs = tmp_path / "logs"
    calls = []
    cleanups = []

    def run(command, *, cwd, user, **kwargs):
        assert len(cleanups) == len(calls)
        assert "--disable-autoexec" in command
        assert cwd.stat().st_mode & 0o777 == 0o700
        control = cwd.parent.name == "control"
        calls.append((control, cwd.name, user))
        source = Path(command[command.index("--python") + 1])
        if cwd.name == "build":
            assert source.name == "build_scene.py"
            assert Path(command[-1]).name == ("cube.py" if control else "Chair_seed0.py")
            write_views(cwd, "build")
            path = cwd / "scene.blend"
            if control or handoff in {"valid", "no_mesh", "failed"}:
                path.write_bytes(b"scene")
            elif handoff == "symlink":
                path.symlink_to(source)
            elif handoff == "empty":
                path.touch()
            elif handoff == "timeout":
                raise subprocess.TimeoutExpired(command, 240)
            if handoff == "failed" and not control:
                return SimpleNamespace(returncode=1)
        else:
            assert source.name == "render.py"
            assert Path(command[command.index("--script") + 1]).name == "load_scene.py"
            assert (cwd.parent / "scene.blend").read_bytes() == b"scene"
            assert list(cwd.iterdir()) == []
            if handoff == "no_mesh" and not control:
                (cwd / "render_log.json").write_text('{"status":"ERR_NO_MESH"}')
            else:
                write_views(cwd, "control" if control else "render")
        return SimpleNamespace(returncode=0)

    def write_views(directory, label):
        record = {"status": "OK", "n_views_rendered": 4, "n_meshes": 1}
        (directory / "render_log.json").write_text(json.dumps(record))
        for name in verify.VIEWS:
            (directory / name).write_text(label)

    monkeypatch.setattr(verify.subprocess, "check_output", lambda *args, **kwargs: "Blender 5.0.0\n")
    monkeypatch.setattr(verify.subprocess, "run", run)
    monkeypatch.setattr(verify.os, "chown", lambda *args: None)
    monkeypatch.setattr(verify, "_reap_descendants", lambda: cleanups.append(calls[-1]))
    monkeypatch.setattr(verify, "_valid_view", lambda path, size: path.is_file())
    verify.grade("Chair_seed0", workspace=tmp_path, logs=logs, renderer=tmp_path / "render.py")
    expected = {"valid": "OK", "no_mesh": "ERR_NO_MESH", "timeout": "ERR_TIMEOUT"}.get(handoff, "ERR_EXEC")
    assert json.loads((logs / "execution.json").read_text())["status"] == expected
    assert json.loads((logs / "reward.json").read_text())["reward"] == int(handoff == "valid")
    assert cleanups == calls
    assert len({uid for _, _, uid in calls}) == len(calls)
    assert [step for control, step, _ in calls if control] == (
        [] if handoff in {"valid", "no_mesh"} else ["build", "renders"]
    )
    images = sorted((logs / "renders").glob("*.png"))
    assert [p.read_text() for p in images] == (["render"] * 4 if handoff == "valid" else [])
    if handoff not in {"valid", "no_mesh"}:
        assert not (logs / "renders/render_log.json").exists()


def test_failed_control_leaves_the_submission_ungraded(tmp_path, monkeypatch):
    from benchmarks.three_d_codebench.harbor import verify

    (tmp_path / "Chair_seed0.py").touch()
    logs = tmp_path / "logs"
    monkeypatch.setattr(verify.subprocess, "check_output", lambda *args, **kwargs: "Blender 5.0.0\n")
    monkeypatch.setattr(verify, "render", lambda *args, **kwargs: "ERR_TIMEOUT")
    with pytest.raises(RuntimeError, match="control mesh"):
        verify.grade("Chair_seed0", workspace=tmp_path, logs=logs, renderer=tmp_path / "render.py")
    assert not (logs / "reward.json").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="The verifier runs in a Linux container")
def test_supervisor_reaps_detached_descendants():
    # Use a private subprocess so the test cannot adopt or signal any of pytest's other children.
    from benchmarks.three_d_codebench.harbor import verify

    program = """
import runpy, subprocess, sys
from pathlib import Path
verifier = runpy.run_path(sys.argv[1])
verifier["_configure_supervisor"]()
child = "import subprocess; print(subprocess.Popen(['sleep', '30'], start_new_session=True, stdout=subprocess.DEVNULL).pid)"
pid = int(subprocess.check_output([sys.executable, "-c", child], text=True))
path = Path(f"/proc/{pid}")
assert path.exists()
verifier["_reap_descendants"]()
assert not path.exists()
"""
    subprocess.run([sys.executable, "-I", "-c", program, verify.__file__], timeout=10, check=True)
