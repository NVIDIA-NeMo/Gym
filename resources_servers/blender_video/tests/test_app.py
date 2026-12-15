# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import hashlib
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from nemo_gym.core import EpisodeId
from nemo_gym.sandbox import create_provider
from nemo_gym.server_runtime import BaseSeedSessionRequest, ResourcesCloseSessionRequest, ResourcesSessionLostError
from resources_servers.blender_video import app as bv
from resources_servers.blender_video.reward import frame_reward, rollout_reward
from resources_servers.blender_video.task_data import TaskData


FRAMES = [1, 16, 32, 48]
FIX = Path()  # synthetic reference frames, written once per module by the frames fixture


def synthetic_frame(f: int) -> Image.Image:
    """A small scene-like frame: vertical sky gradient, a ground band, a box and a disc that moves with the frame."""
    h, w = 108, 192
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3))
    img[...] = np.stack([0.35 + 0.4 * y / h, 0.5 + 0.3 * y / h, 0.9 - 0.2 * y / h], -1)
    img[y > 70] = [0.30, 0.45, 0.20]
    img[(40 < y) & (y < 75) & (120 < x) & (x < 160)] = [0.75, 0.30, 0.25]
    cx = 30 + 2 * f
    img[(x - cx) ** 2 + (y - 50) ** 2 < 15**2] = [0.95, 0.85, 0.30]
    return Image.fromarray((img * 255).astype(np.uint8))


@pytest.fixture(autouse=True, scope="module")
def frames(tmp_path_factory):
    global FIX
    FIX = tmp_path_factory.mktemp("frames")
    for f in FRAMES:
        synthetic_frame(f).save(FIX / f"f{f:04d}.png")


def test_extract_script_takes_last_python_block_after_reasoning():
    text = "<think>draft ```python\nbad\n```</think>Plan.\n```python\nfirst\n```\ntext\n```py\nimport bpy\n```"
    assert bv.extract_script(text) == "import bpy"
    with pytest.raises(ValueError):
        bv.extract_script("<think>never closed ```python\nimport bpy\n```")
    with pytest.raises(ValueError):
        bv.extract_script("no code here")


def test_task_rejects_escaping_reference_paths():
    base = dict(
        task_id="t",
        source_split="example",
        frames=[1],
        width=192,
        height=108,
        reference_sha256=["0" * 64],
        license="CC0-1.0",
        attribution="synthetic",
        source_url="none",
    )
    with pytest.raises(ValueError):
        bv.ShotTask(reference_frames=["../x.png"], **base)
    with pytest.raises(ValueError):
        bv.ShotTask(reference_frames=["a.png", "b.png"], **base)


def test_reward_orders_exact_above_flat_and_flat_gray_is_zero():
    ref = np.asarray(Image.open(FIX / "f0001.png").convert("RGB"), np.float64) / 255
    assert frame_reward(ref, ref)[0] == pytest.approx(1.0)
    assert frame_reward(ref, np.full_like(ref, 0.5))[0] == pytest.approx(0.0)
    flat = np.broadcast_to(ref.mean((0, 1)), ref.shape).copy()
    shifted = np.roll(ref, 4, axis=1)
    assert 0.0 < frame_reward(ref, flat)[0] < frame_reward(ref, shifted)[0] < 1.0
    refs = [FIX / f"f{f:04d}.png" for f in FRAMES]
    reward, per = rollout_reward(refs, refs, (192, 108))
    assert reward == pytest.approx(1.0) and len(per) == 4


@pytest.mark.parametrize("anchor", ["gray", "mean"])
def test_reward_exact_match_scores_one_when_the_reference_equals_the_anchor(anchor):
    gray, red = np.full((108, 192, 3), 0.5), np.zeros((108, 192, 3))
    red[...] = [0.8, 0.1, 0.1]
    for ref in (gray, red):  # gray collides with the gray anchor, every flat frame with the mean anchor
        assert frame_reward(ref, ref, anchor)[0] == pytest.approx(1.0)
    assert frame_reward(red, gray, anchor)[0] < 0.5
    assert frame_reward(gray, red, anchor)[0] < 0.5


def test_task_data_validates_rows_and_rejects_bad_tasks():
    task = dict(
        task_id="t", source_split="example", frames=[1], width=192, height=108, reference_frames=["t/f0001.png"],
        reference_sha256=["0" * 64], license="CC0-1.0", attribution="synthetic", source_url="none",
    )  # fmt: skip
    row = TaskData.model_validate({"task": task, "instruction_author": "person", "split_note": "kept"})
    assert row.task.frames == [1] and row.instruction_author == "person" and row.model_extra == {"split_note": "kept"}
    with pytest.raises(ValueError):
        TaskData.model_validate({"task": {**task, "reference_frames": ["/abs.png"]}})
    with pytest.raises(ValueError):
        TaskData.model_validate({})


class FakeSandbox:
    """Stands in for the provider. Each run uses two sandboxes: the build box answers its blender command with the next
    planned (exit code, error type), and so does the render box, which 'renders' by copying the reference frames."""

    plan: list = []
    scene_saved = True
    scene = b"BLENDER-v405"
    setup_code = 0
    boxes: list = []
    started = stopped = failed_stops = 0
    held = gate = None  # events: the candidate's run is reached, and is let through

    def __init__(self, provider, spec):
        self.spec, self.commands, self.downloads = spec, [], []
        FakeSandbox.boxes.append(self)

    async def start(self):
        FakeSandbox.started += 1
        await asyncio.sleep(0)  # yield, as a real start does, so overlapping requests interleave

    async def exec(self, command, cwd=None, timeout_s=None):
        self.commands.append((command, cwd))
        if command == bv.BOX_SETUP:
            return SimpleNamespace(return_code=FakeSandbox.setup_code, error_type=None, stdout="", stderr="")
        if command.startswith("[ -f "):  # the root copy of the saved scene
            return SimpleNamespace(return_code=0 if FakeSandbox.scene_saved else 1, error_type=None)
        if not command.startswith("timeout "):
            return SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")
        if FakeSandbox.gate is not None:
            FakeSandbox.held.set()
            await FakeSandbox.gate.wait()
        code, err = FakeSandbox.plan.pop(0)
        return SimpleNamespace(return_code=code, error_type=err, stdout="KeyError: 'Specular'\nquit", stderr="")

    async def download(self, remote, local):
        name = Path(remote).name
        self.downloads.append(name)
        if name == "receipt.json":
            Path(local).write_text('{"objects": 3}')
        elif name == "scene.blend":
            Path(local).write_bytes(FakeSandbox.scene)
        else:
            shutil.copy(FIX / f"f{int(name[6:10]):04d}.png", local)

    async def upload(self, local, remote):
        pass

    async def stop(self):
        if FakeSandbox.failed_stops:
            FakeSandbox.failed_stops -= 1
            raise RuntimeError("provider close failed")
        FakeSandbox.stopped += 1


class FakeProvider:
    def network_options(self, rule, hosts, provider_options):
        return {**provider_options, "network_policy": {"rule": rule, "hosts": list(hosts)}}


def make_server(monkeypatch, tmp_path):
    monkeypatch.setattr(bv, "AsyncSandbox", FakeSandbox)
    monkeypatch.setattr(bv, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(bv, "resolve_provider_config", lambda p, g: {"opensandbox": {}})
    monkeypatch.setattr(bv, "create_provider", lambda config: FakeProvider())
    FakeSandbox.gate = None
    FakeSandbox.boxes, FakeSandbox.scene_saved, FakeSandbox.failed_stops = [], True, 0
    FakeSandbox.scene, FakeSandbox.setup_code = b"BLENDER-v405", 0
    monkeypatch.setattr(bv, "resolve_provider_metadata", lambda p, g: {})
    root = tmp_path / "refs"
    (root / "clip").mkdir(parents=True)
    for f in FRAMES:
        shutil.copy(FIX / f"f{f:04d}.png", root / "clip" / f"f{f:04d}.png")
    server = bv.BlenderVideoServer.model_construct(
        config=bv.BlenderVideoConfig.model_construct(
            name="blender_video",
            reference_root=root,
            sandbox_provider="sandbox",
            sandbox_image="img",
            blender_path="/opt/blender/blender",
            blender_archive=None,
            render_save_dir=tmp_path / "keep",
            sandbox_cpus=4,
            sandbox_memory_mib=8192,
            sandbox_ttl_s=3600,
            sandbox_ready_timeout_s=600,
            script_timeout_s=180,
            execution_timeout_s=420,
            render_samples=16,
            anchor="gray",
            max_source_bytes=65536,
            max_scene_bytes=1 << 20,
            inconclusive_verification_retries=1,
            verification_concurrency=4,
            max_script_runs=2,
        )
    )
    server._slots = asyncio.Semaphore(4)
    server._runs = {}
    task = bv.ShotTask(
        task_id="clip", source_split="example", frames=FRAMES, width=192, height=108,
        reference_frames=[f"clip/f{f:04d}.png" for f in FRAMES],
        reference_sha256=[hashlib.sha256((root / "clip" / f"f{f:04d}.png").read_bytes()).hexdigest() for f in FRAMES],
        license="CC0-1.0", attribution="synthetic", source_url="none",
    )  # fmt: skip
    return server, task


def body(task, text, status="completed"):
    msg = SimpleNamespace(type="message", role="assistant", content=[SimpleNamespace(type="output_text", text=text)])
    return SimpleNamespace(
        task=task,
        response=SimpleNamespace(status=status, output=[msg]),
        model_dump=lambda: {"task": task.model_dump(), "responses_create_params": {}, "response": {}},
    )


class FakeResponse(SimpleNamespace):
    def __init__(self, **kw):
        super().__init__(
            **{
                "failure_kind": None,
                "failure_reason": None,
                "frame_rewards": [],
                "frame_details": [],
                "receipt": None,
                "render_pngs_sha256": [],
                "script": None,
                "script_sha256": None,
                "box_timings_s": {},
                "evaluation_completed": False,
                **kw,
            }
        )


@pytest.fixture(autouse=True)
def plain_grading(monkeypatch):
    monkeypatch.setattr(bv, "observe_programmatic_grading", lambda f: f())
    monkeypatch.setattr(bv, "BlenderVideoResponse", FakeResponse)


def request(session_id="s1", call_id=None):
    return SimpleNamespace(
        session={bv.SESSION_ID_KEY: session_id}, headers={bv.TOOL_CALL_ID_HEADER: call_id} if call_id else {}
    )


def seed(server, session_id="s1"):
    asyncio.run(server.seed_session(BaseSeedSessionRequest(), request=request(session_id)))


def run(server, b):
    return asyncio.run(server.verify(request(), b))


def test_verify_paths(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.started = FakeSandbox.stopped = 0
    code = "```python\nimport bpy\n```"
    FakeSandbox.plan = [(0, None), (0, None)]
    r = run(server, body(task, code))
    assert r.reward == pytest.approx(1.0) and r.evaluation_completed and not r.mask_sample
    assert sorted(p.name for p in (tmp_path / "keep" / "clip" / r.script_sha256[:16]).iterdir()) == [
        f"frame_{f:04d}.png" for f in FRAMES
    ]
    FakeSandbox.plan = [(3, None)]
    r = run(server, body(task, code))
    assert r.reward == 0.0 and r.failure_kind == "blender_video:script_error" and not r.mask_sample
    assert r.failure_reason.startswith("KeyError: 'Specular'")
    FakeSandbox.plan = [(None, "timeout"), (None, "timeout")]  # no exit code twice: inconclusive, masked
    r = run(server, body(task, code))
    assert r.mask_sample and r.reward == 0.0
    FakeSandbox.plan = [(None, "timeout"), (0, None), (0, None)]  # one retry on a fresh sandbox
    r = run(server, body(task, code))
    assert r.reward == pytest.approx(1.0) and not r.mask_sample
    FakeSandbox.plan = [(0, None), (4, None)]
    r = run(server, body(task, code))
    assert r.failure_kind == "blender_video:no_camera" and r.reward == 0.0 and not r.mask_sample
    r = run(server, body(task, "no code"))
    assert r.failure_kind == "blender_video:no_script" and r.reward == 0.0 and not r.mask_sample
    assert FakeSandbox.started == FakeSandbox.stopped == 10


@pytest.mark.parametrize("code", [42, 0, 137])
def test_candidate_controlled_exits_are_measured_failures(monkeypatch, tmp_path, code):
    """os._exit(42), os._exit(0) before the scene is saved, or a killed build: all score 0 and none is masked."""
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan, FakeSandbox.scene_saved = [(code, None)], code != 0
    r = run(server, body(task, "```python\nimport os\nos._exit(42)\n```"))
    kind = "no_scene" if code == 0 else "script_error"
    assert (r.failure_kind, r.reward, r.mask_sample) == (f"blender_video:{kind}", 0.0, False)
    assert len(FakeSandbox.boxes) == 1 and FakeSandbox.plan == []  # nothing was rendered, nothing retried


def test_candidate_code_runs_as_nobody_and_ends_within_the_exec(monkeypatch, tmp_path):
    """The build step runs the candidate as an unprivileged user, so it cannot change the root tools and folder the scene
    copy uses, and SIGKILLs it after the grace, so a script that ignores SIGTERM still ends before the exec does."""
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan = [(0, None), (0, None)]
    assert run(server, body(task, "```python\nimport bpy\n```")).reward == pytest.approx(1.0)
    build, render = FakeSandbox.boxes
    (setup, _), (blender, cwd), (copy, _) = build.commands
    assert setup == bv.BOX_SETUP and "chown 65534:65534 /workspace/out" in setup and "--no-new-privs" in setup
    assert blender.startswith(
        "timeout -k 10 180 setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs env HOME=/tmp "
        "/opt/blender/blender -b"
    )
    assert " > /workspace/handoff/log 2>&1; rc=$?; " in blender and blender.endswith("handoff/log; exit $rc")
    assert cwd == "/workspace/out" and copy.endswith("> /workspace/handoff/scene.blend")
    assert render.commands[1][0].startswith("timeout -k 10 180 /opt/blender/blender -b")
    assert server.config.execution_timeout_s > server.config.script_timeout_s + bv.KILL_GRACE_S
    with pytest.raises(ValueError, match="kill grace"):
        bv.BlenderVideoConfig(
            name="b", host="127.0.0.1", port=1, entrypoint="app.py", reference_root=tmp_path, sandbox_provider="docker",
            sandbox_image="img",
            script_timeout_s=180, execution_timeout_s=185,
        )  # fmt: skip


@pytest.mark.skipif(os.geteuid() == 0, reason="as root the line also kills every uid 65534 process")
def test_a_detached_child_does_not_hold_the_build_step_open(tmp_path):
    """The real build line: a child the script starts in its own session keeps the script's output open, yet the line
    returns with the script's exit code and output tail as soon as the script ends."""
    script = f"setsid sleep 60 & echo $! > {tmp_path}/pid; echo traceback; exit 3"
    t = time.monotonic()
    try:
        done = subprocess.run(
            ["sh", "-c", bv.run_candidate(["sh", "-c", script], str(tmp_path / "log"))],
            capture_output=True,
            timeout=30,
        )
    finally:
        os.kill(int((tmp_path / "pid").read_text()), signal.SIGKILL)
    assert (done.returncode, done.stdout) == (3, b"traceback\n") and time.monotonic() - t < 10


def test_timeout_exits_after_sigterm_or_the_forced_kill():
    assert bv.timed_out(124, 3.0, 180) and bv.timed_out(137, 190.2, 180)
    assert not bv.timed_out(137, 2.0, 180) and not bv.timed_out(3, 500.0, 180)  # a SIGKILL before the limit


def test_a_box_that_cannot_switch_users_is_inconclusive(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.setup_code, FakeSandbox.plan = 1, [(0, None), (0, None)]
    r = run(server, body(task, "```python\nimport bpy\n```"))
    assert r.mask_sample and r.reward == 0.0 and len(FakeSandbox.plan) == 2  # the script never ran


@pytest.mark.parametrize("scene", ["dir", "link", "fifo", "missing"])
def test_only_a_regular_scene_file_is_copied(tmp_path, scene):
    """The real copy line: a directory, a link (even to a real file), a FIFO or nothing at the scene path exits
    non-zero, which the server scores as no_scene, instead of failing the download or blocking."""
    src, dst = tmp_path / "scene.blend", tmp_path / "copy.blend"
    (tmp_path / "real.blend").write_bytes(b"BLENDER")
    {"dir": src.mkdir, "link": lambda: src.symlink_to(tmp_path / "real.blend"), "fifo": lambda: os.mkfifo(src)}.get(
        scene, lambda: None
    )()
    done = subprocess.run(["sh", "-c", bv.copy_out(str(src), str(dst), 1024)], timeout=20)
    assert done.returncode != 0


def test_the_scene_copy_is_bounded_and_an_oversized_scene_is_measured(monkeypatch, tmp_path):
    src, dst = tmp_path / "scene.blend", tmp_path / "copy.blend"
    src.write_bytes(b"B" * 5000)
    assert subprocess.run(["sh", "-c", bv.copy_out(str(src), str(dst), 1024)]).returncode == 0
    assert dst.read_bytes() == b"B" * 1025  # one byte over the limit is enough to see it, the rest is never read
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan, FakeSandbox.scene = [(0, None)], b"B" * ((1 << 20) + 1)
    r = run(server, body(task, "```python\nimport bpy\n```"))
    assert (r.failure_kind, r.reward, r.mask_sample) == ("blender_video:scene_too_large", 0.0, False)
    assert len(FakeSandbox.boxes) == 1  # never rendered


def test_frames_come_only_from_a_fresh_render_sandbox(monkeypatch, tmp_path):
    """A candidate that writes frame PNGs and exits cannot reach the graded frames: they are downloaded only from the
    second sandbox, which holds the saved scene and the trusted render script and never the candidate's code."""
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan = [(0, None), (0, None)]
    r = run(server, body(task, "```python\nopen('/workspace/out/frame_0001.png', 'wb')\n```"))
    assert r.reward == pytest.approx(1.0)
    build, render = FakeSandbox.boxes
    assert "/workspace/candidate.py" in build.spec.files and "/workspace/candidate.py" not in render.spec.files
    assert render.spec.files["/workspace/scene.blend"] == b"BLENDER-v405"
    assert build.downloads == ["scene.blend"] and render.downloads == ["receipt.json"] + [
        f"frame_{f:04d}.png" for f in FRAMES
    ]
    blender = [c for c, _ in render.commands if c.startswith("timeout ")]
    assert len(blender) == 1 and "--disable-autoexec /workspace/scene.blend" in blender[0]
    assert "candidate.py" not in blender[0]
    for box in (build, render):
        assert box.spec.provider_options == {"network_policy": {"rule": "no_network", "hosts": []}}


def test_providers_without_a_no_network_rule_are_refused(monkeypatch, tmp_path):
    server, _ = make_server(monkeypatch, tmp_path)
    monkeypatch.setattr(
        bv, "resolve_provider_config", lambda p, g: {"opensandbox": {"networking": {"enforces_network_policy": False}}}
    )
    with pytest.raises(ValueError, match="no network"):
        server._sandbox({})
    monkeypatch.setattr(bv, "resolve_provider_config", lambda p, g: {"docker": {}})
    monkeypatch.setattr(bv, "create_provider", create_provider)  # the real Docker provider
    assert server._sandbox({}).spec.provider_options == {"run_args": ["--network", "none"]}


def test_run_script_tool_and_fallback_grade(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    seed(server)
    FakeSandbox.started = FakeSandbox.stopped = 0
    call = lambda code: asyncio.run(server.run_script(request(), bv.RunScriptRequest(code=code)))
    FakeSandbox.plan = [(None, "timeout"), (3, None), (0, None), (0, None)]
    assert call("import bpy").status == "sandbox_error"  # inconclusive: not counted
    r = call("import bpy")
    assert (r.status, r.returncode) == ("script_error", 3) and r.output.startswith("KeyError: 'Specular'")
    r = call("import bpy")
    assert (r.status, r.returncode, r.output) == ("rendered", 0, "")
    assert call("import bpy").status == "no_tries_left" and FakeSandbox.started == FakeSandbox.stopped == 4
    # No python block in the final reply: the last run_script code is graded, and the session's count is reset.
    tool = SimpleNamespace(type="function_call", name="run_script", arguments='{"code": "import bpy"}')
    b = body(task, "done")
    b.response.output.insert(0, tool)
    FakeSandbox.plan = [(0, None), (0, None)]
    r = run(server, b)
    assert r.reward == pytest.approx(1.0) and r.script == "import bpy" and server._runs == server._calls == {}


def test_overlapping_run_script_calls_share_one_budget(monkeypatch, tmp_path):
    server, _ = make_server(monkeypatch, tmp_path)
    server.config.max_script_runs = 1
    seed(server)

    async def five_calls():
        calls = [server.run_script(request(), bv.RunScriptRequest(code="import bpy")) for _ in range(5)]
        return [r.status for r in await asyncio.gather(*calls)]

    FakeSandbox.plan = [(0, None), (0, None)]
    statuses = asyncio.run(five_calls())
    assert sorted(statuses) == ["no_tries_left"] * 4 + ["rendered"] and len(FakeSandbox.boxes) == 2


def test_a_resent_call_joins_the_first_without_using_a_try(monkeypatch, tmp_path):
    """An agent resends a call whose connection dropped under the same tool call ID: during the run or after it, the
    resend gets the first call's result without another run or try."""
    server, _ = make_server(monkeypatch, tmp_path)
    server.config.max_script_runs = 1
    seed(server)

    def calls(*ids):
        async def together():
            script = bv.RunScriptRequest(code="import bpy")
            return await asyncio.gather(*(server.run_script(request(call_id=i), script) for i in ids))

        return asyncio.run(together())

    FakeSandbox.plan = [(0, None), (0, None)]
    first, resent = calls("c1", "c1")
    assert first.status == "rendered" and resent == first and calls("c1") == [first]
    assert calls("c2")[0].status == "no_tries_left" and len(FakeSandbox.boxes) == 2


def test_closing_the_session_stops_its_run_script(monkeypatch, tmp_path):
    """A close during the build cancels the call: its sandbox stops, no second sandbox starts, the session's tries are
    dropped, and its later calls and verify are refused as lost."""
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.started = FakeSandbox.stopped = 0
    seed(server)
    close = ResourcesCloseSessionRequest(resources_session_id="s1", episode_id=EpisodeId(rollout_id="r1"))

    async def close_during_build():
        FakeSandbox.held, FakeSandbox.gate = asyncio.Event(), asyncio.Event()
        call = asyncio.create_task(server.run_script(request(), bv.RunScriptRequest(code="import bpy")))
        await FakeSandbox.held.wait()
        await server.close_resources_session(close)
        with pytest.raises(ResourcesSessionLostError):
            await call

    FakeSandbox.plan = [(0, None), (0, None)]
    asyncio.run(close_during_build())
    assert len(FakeSandbox.boxes) == FakeSandbox.started == FakeSandbox.stopped == 1 and len(FakeSandbox.plan) == 2
    assert server._calls == server._runs == {}
    FakeSandbox.gate = None
    with pytest.raises(ResourcesSessionLostError):
        asyncio.run(server.run_script(request(), bv.RunScriptRequest(code="import bpy")))
    assert run(server, body(task, "```python\nimport bpy\n```")).mask_sample


def test_tool_episodes_restart_after_a_checkpoint_restore(monkeypatch, tmp_path):
    """The run_script budget is not in a checkpoint, so a restored tool episode must start over, not continue."""
    server, _ = make_server(monkeypatch, tmp_path)
    assert server.checkpoint_mode_in_effect() == "restart_only"
    server.config.max_script_runs = 0
    assert server.checkpoint_mode_in_effect() == "stateless"


def test_a_failed_stop_keeps_the_grade_and_is_retried_at_shutdown(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.started = FakeSandbox.stopped = 0
    FakeSandbox.plan, FakeSandbox.failed_stops = [(0, None), (0, None)], 2
    r = run(server, body(task, "```python\nimport bpy\n```"))
    assert r.reward == pytest.approx(1.0) and not r.mask_sample and FakeSandbox.stopped == 0
    assert server._unstopped == FakeSandbox.boxes
    asyncio.run(server.aclose_sandboxes())
    assert server._unstopped == [] and FakeSandbox.stopped == 2


def test_the_locked_daytona_sdk_has_what_the_daytona_provider_imports():
    """uv.lock pins a Daytona SDK series that still exports the names nemo_gym's daytona provider imports."""
    import daytona

    for name in ("AsyncDaytona", "CreateSandboxFromImageParams", "CreateSandboxFromSnapshotParams", "DaytonaConfig"):
        assert hasattr(daytona, name), name
