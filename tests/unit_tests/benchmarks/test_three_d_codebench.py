# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import hashlib
import io
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
        from environment_servers.harbor.three_d_single_turn import single_request

        request = single_request(task, {"input": []}).model_dump(mode="json", exclude_none=True)
        system, user = request["input"]
        assert system == {"type": "message", "role": "system", "content": "Published system prompt"}
        assert request["tools"] == []
        assert user["content"][0]["text"] == (
            prepare.IMAGE_TASK_USER_TEXT if track == "image_to_3d" else "Describe a chair"
        )
        assert [part["type"] for part in user["content"][1:]] == (
            ["input_image"] * 4 if track == "image_to_3d" else []
        )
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
def single_turn_server(tmp_path):
    from environment_servers.harbor.app import HarborEnvironmentServerConfig
    from environment_servers.harbor.three_d_single_turn import SingleTurnBlender

    config = HarborEnvironmentServerConfig(
        name="harbor",
        host="127.0.0.1",
        port=8080,
        entrypoint="three_d_single_turn.py",
        agent_server={"type": "responses_api_agents", "name": "simple_agent"},
        tasksets={},
        artifacts_dir=tmp_path,
    )
    return SingleTurnBlender.model_construct(config=config)


def test_single_turn_sends_views_without_exposing_the_sandbox_or_masking_the_harbor_transcript(
    tmp_path, monkeypatch, single_turn_server
):
    from environment_servers.harbor.app import HarborEnvironmentServer
    from nemo_gym.data.tasks.harbor.materialize import HarborTurnInput

    step = tmp_path / "steps/model"
    step.mkdir(parents=True)
    views = step / "workdir/views"
    views.mkdir(parents=True)
    for name in prepare.VIEWS:
        (views / name).write_bytes(name.encode())
    (tmp_path / "single_turn_track.txt").write_text("image_to_3d")
    (tmp_path / "system_prompt.txt").write_text("Return a Blender script.")
    (step / "instruction.md").write_text("Model a wooden chair.")
    turn = HarborTurnInput(name="model", responses_create_params={"input": "Original Harbor instruction"})
    request = SimpleNamespace(task=SimpleNamespace(task_input=SimpleNamespace(turns=[turn])))
    task = SimpleNamespace(path=tmp_path)
    send = AsyncMock()
    monkeypatch.setattr(HarborEnvironmentServer, "_agent_turn", send)
    asyncio.run(
        single_turn_server._agent_turn(
            request, object(), turn.responses_create_params, None, task, None, agent_timeout_sec=900
        )
    )

    sent = send.await_args.args[2]
    assert send.await_args.args[1] is None
    assert turn.responses_create_params.input == "Original Harbor instruction"
    assert sent.tools == []
    messages = sent.model_dump(mode="json")["input"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == "Return a Blender script."
    assert messages[1]["content"][0]["text"] == "Model a wooden chair."
    assert [part["type"] for part in messages[1]["content"][1:]] == ["input_image"] * 4


def test_single_turn_rejects_an_unknown_track(tmp_path):
    from environment_servers.harbor.three_d_single_turn import single_request

    step = tmp_path / "steps/model"
    step.mkdir(parents=True)
    (step / "instruction.md").write_text("Model a chair.")
    (tmp_path / "single_turn_track.txt").write_text("unknown")
    with pytest.raises(ValueError, match="Unknown 3DCodeBench track"):
        single_request(tmp_path, {"input": []})


def _response(*parts: str):
    from nemo_gym.core.responses_api_types import NeMoGymResponse

    output = [{"type": "reasoning", "id": "plan", "summary": [{"type": "summary_text", "text": "Use a cube."}]}]
    if parts:
        output.append(
            {
                "type": "message",
                "id": "answer",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": part, "annotations": []} for part in parts],
            }
        )
    return NeMoGymResponse(
        id="response",
        object="response",
        created_at=0,
        model="model",
        output=output,
        tool_choice="none",
        parallel_tool_calls=False,
        tools=[],
    )


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (
            ("```python\nimport bpy\n", "bpy.ops.mesh.primitive_cube_add()\n```"),
            "import bpy\nbpy.ops.mesh.primitive_cube_add()",
        ),
        (("import bpy",), "import bpy"),
        (("```python\n\n```",), None),
        ((), None),
    ],
    ids=["fenced-script", "plain-script", "empty-fence", "reasoning-only"],
)
async def test_single_turn_submission_preserves_the_transcript(single_turn_server, monkeypatch, parts, expected):
    from environment_servers.harbor.app import HarborEnvironmentServer

    destination = "/workspace/Chair_seed0.py"
    task = SimpleNamespace(
        path=Path("Chair_seed0"), config=SimpleNamespace(artifacts=[SimpleNamespace(source=destination)])
    )
    uploaded = {}

    async def upload(local: Path, remote: str) -> None:
        uploaded[remote] = local.read_text()

    session = SimpleNamespace(task=task, sandbox=SimpleNamespace(upload=upload))
    task_input = SimpleNamespace(responses_create_params={"input": "Model a chair."})
    request = SimpleNamespace(
        task=SimpleNamespace(task_input=task_input), episode_id=SimpleNamespace(capture_key="0-0")
    )
    response = _response(*parts)
    original = response.model_dump()
    verify = AsyncMock()
    monkeypatch.setattr(HarborEnvironmentServer, "_run_verifier", verify)

    await single_turn_server._verified_outcome(session, request, response)

    assert uploaded == ({destination: expected} if expected else {})
    verify.assert_awaited_once()
    assert verify.await_args.kwargs["response"].model_dump() == original
    user, agent = json.loads(verify.await_args.args[1])["steps"]
    assert user["message"] == "Model a chair."
    assert agent["reasoning_content"] == "Use a cube."
    if len(parts) == 1:
        assert agent["message"] == parts[0]
    elif parts:
        assert agent["message"] == [{"type": "text", "text": part} for part in parts]


@pytest.mark.parametrize(
    ("case", "destination"),
    [("Other_seed0", "/workspace/Chair_seed0.py"), ("Chair_seed1", "/workspace/Chair_seed1.py")],
)
async def test_single_turn_rejects_an_unexpected_submission_path(single_turn_server, case, destination):
    task = SimpleNamespace(path=Path(case), config=SimpleNamespace(artifacts=[SimpleNamespace(source=destination)]))
    session = SimpleNamespace(task=task, sandbox=SimpleNamespace(upload=AsyncMock()))
    with pytest.raises(ValueError, match="prepared task artifact"):
        await single_turn_server._verified_outcome(session, None, _response("import bpy"))
    session.sandbox.upload.assert_not_awaited()


def test_view_scores_keep_failed_categories_and_refuse_masked_rows(tmp_path):
    cases = ("Chair_seed0", "Table_seed0")
    dataset = tmp_path / "tasks"
    for case in cases:
        views = dataset / case / "steps/model/workdir/views"
        views.mkdir(parents=True)
        (dataset / case / "task.toml").touch()
        for name in prepare.VIEWS:
            (views / name).write_bytes(b"reference")
    logs = tmp_path / "logs"
    (logs / "renders").mkdir(parents=True)
    for name in prepare.VIEWS:
        (logs / "renders" / name).write_bytes(b"model render")
    (logs / "execution.json").write_text(json.dumps({"case": cases[0], "status": "OK"}))
    partial = tmp_path / "partial"
    (partial / "renders").mkdir(parents=True)
    (partial / "renders" / prepare.VIEWS[0]).write_bytes(b"one completed view")
    (partial / "execution.json").write_text(json.dumps({"case": cases[1], "status": "ERR_TIMEOUT"}))
    rows = [
        {"_ng_task_id": {"task_id": cases[0]}, "turns": [{"verifier_logs_dir": "logs"}], "reward": 1},
        {"_ng_task_id": {"task_id": cases[1]}, "turns": [{"verifier_logs_dir": "partial"}], "reward": 0},
    ]
    path = tmp_path / "rollouts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "result"
    references = tmp_path / "references"
    score_views.collect_views(dataset, path, results=output, references=references)
    assert (output / cases[0] / "renders" / prepare.VIEWS[0]).read_bytes() == b"model render"
    assert [v.name for v in (output / cases[1] / "renders").iterdir()] == [prepare.VIEWS[0]]
    assert len(list(references.glob("*/images/*.png"))) == 8
    siglip = tmp_path / "siglip"
    score_views.collect_views(
        dataset, path, results=siglip, references=tmp_path / "siglip_references", include_failed_views=False
    )
    assert {p.name for p in (siglip / cases[0] / "renders").iterdir()} == set(prepare.VIEWS)
    assert list((siglip / cases[1] / "renders").iterdir()) == []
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
