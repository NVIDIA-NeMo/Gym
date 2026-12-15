# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from resources_servers.blender_video import app as bv
from resources_servers.blender_video.reward import frame_reward, rollout_reward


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


class FakeSandbox:
    """Stands in for the provider: 'renders' by copying the reference frames, or returns a set exit code."""

    plan: list = []
    started = stopped = 0

    def __init__(self, provider, spec):
        self.spec = spec

    async def start(self):
        FakeSandbox.started += 1

    async def exec(self, command, cwd=None, timeout_s=None):
        if "box_render.py" not in command:
            return SimpleNamespace(return_code=0, error_type=None)
        code, err = FakeSandbox.plan.pop(0)
        return SimpleNamespace(
            return_code=code, error_type=err, stdout="Blender quit", stderr="KeyError: 'Specular'\n"
        )

    async def download(self, remote, local):
        name = Path(remote).name
        if name == "receipt.json":
            Path(local).write_text('{"objects": 3}')
        else:
            shutil.copy(FIX / f"f{int(name[6:10]):04d}.png", local)

    async def upload(self, local, remote):
        pass

    async def stop(self):
        FakeSandbox.stopped += 1


def make_server(monkeypatch, tmp_path):
    monkeypatch.setattr(bv, "AsyncSandbox", FakeSandbox)
    monkeypatch.setattr(bv, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(bv, "resolve_provider_config", lambda p, g: {"opensandbox": {}})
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


def request(session_id="s1"):
    return SimpleNamespace(session={bv.SESSION_ID_KEY: session_id})


def run(server, b):
    return asyncio.run(server.verify(request(), b))


def test_verify_paths(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    code = "```python\nimport bpy\n```"
    FakeSandbox.plan = [(0, None)]
    r = run(server, body(task, code))
    assert r.reward == pytest.approx(1.0) and r.evaluation_completed and not r.mask_sample
    assert sorted(p.name for p in (tmp_path / "keep" / "clip" / r.script_sha256[:16]).iterdir()) == [
        f"frame_{f:04d}.png" for f in FRAMES
    ]
    FakeSandbox.plan = [(3, None)]
    r = run(server, body(task, code))
    assert r.reward == 0.0 and r.failure_kind == "blender_video:script_error" and not r.mask_sample
    assert r.failure_reason.startswith("KeyError: 'Specular'")
    FakeSandbox.plan = [(137, None), (None, "timeout")]
    r = run(server, body(task, code))
    assert r.mask_sample and r.reward == 0.0
    FakeSandbox.plan = [(None, "timeout"), (0, None)]
    r = run(server, body(task, code))
    assert r.reward == pytest.approx(1.0) and not r.mask_sample
    r = run(server, body(task, "no code"))
    assert r.failure_kind == "blender_video:no_script" and r.reward == 0.0 and not r.mask_sample
    assert FakeSandbox.started == FakeSandbox.stopped == 6


def test_run_script_tool_and_fallback_grade(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.started = FakeSandbox.stopped = 0
    call = lambda code: asyncio.run(server.run_script(request(), bv.RunScriptRequest(code=code)))
    FakeSandbox.plan = [(None, "timeout"), (3, None), (0, None)]
    assert call("import bpy").status == "sandbox_error"  # inconclusive: not counted
    r = call("import bpy")
    assert (r.status, r.returncode) == ("script_error", 3) and r.output.startswith("KeyError: 'Specular'")
    r = call("import bpy")
    assert (r.status, r.returncode, r.output) == ("rendered", 0, "")
    assert call("import bpy").status == "no_tries_left" and FakeSandbox.started == FakeSandbox.stopped == 3
    # No python block in the final reply: the last run_script code is graded, and the session's count is reset.
    tool = SimpleNamespace(type="function_call", name="run_script", arguments='{"code": "import bpy"}')
    b = body(task, "done")
    b.response.output.insert(0, tool)
    FakeSandbox.plan = [(0, None)]
    r = run(server, b)
    assert r.reward == pytest.approx(1.0) and r.script == "import bpy" and server._runs == {}
