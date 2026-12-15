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

from resources_servers.deck_recon import app as dr
from resources_servers.deck_recon.reward import SCORE, deck_reward, load_rgb, slide_reward


FIX = Path()  # synthetic slides, written once per module by the slides fixture


def synthetic_slide(i: int) -> Image.Image:
    """A slide-like image: light background, a title bar, a coloured box and a few text-like lines."""
    img = np.full((540, 960, 3), 0.96)
    img[40:120, 60:900] = [0.15, 0.25, 0.55]
    img[180:460, 520 + 20 * i : 880, :] = [0.85, 0.45, 0.20]
    for k in range(5):
        img[190 + 50 * k : 205 + 50 * k, 80 : 420 - 30 * k] = 0.2
    return Image.fromarray((img * 255).astype(np.uint8))


@pytest.fixture(autouse=True, scope="module")
def slides(tmp_path_factory):
    global FIX
    FIX = tmp_path_factory.mktemp("slides")
    for i in (1, 2):
        synthetic_slide(i).save(FIX / f"slide-{i}.png")


def test_extract_script_takes_last_python_block_after_reasoning():
    text = "<think>```python\nbad\n```</think>Plan.\n```python\nfirst\n```\n```py\nfrom pptx import Presentation\n```"
    assert dr.extract_script(text) == "from pptx import Presentation"
    with pytest.raises(ValueError):
        dr.extract_script("<think>never closed ```python\nx = 1\n```")
    with pytest.raises(ValueError):
        dr.extract_script("no code here")


def test_task_checks_slide_counts_and_paths():
    base = dict(task_id="t", source_split="example", width_in=13.333, height_in=7.5, license="CC0-1.0",
                attribution="synthetic", source_url="none")  # fmt: skip
    with pytest.raises(ValueError):
        dr.DeckTask(slides=1, reference_slides=["../x.png"], reference_sha256=["0" * 64], **base)
    with pytest.raises(ValueError):
        dr.DeckTask(slides=2, reference_slides=["a.png"], reference_sha256=["0" * 64], **base)


def test_reward_orders_exact_above_flat_and_counts_missing_slides():
    ref = load_rgb(FIX / "slide-1.png", SCORE)
    assert slide_reward(ref, ref) == pytest.approx(1.0)
    assert slide_reward(ref, np.broadcast_to(ref.mean((0, 1)), ref.shape).copy()) == pytest.approx(0.0)
    assert 0.0 < slide_reward(ref, load_rgb(FIX / "slide-2.png", SCORE)) < 1.0
    refs = [FIX / "slide-1.png", FIX / "slide-2.png"]
    assert deck_reward(refs, refs)[0] == pytest.approx(1.0)
    assert deck_reward(refs, refs[:1])[0] == pytest.approx(0.5)  # a missing slide scores 0


class FakeSandbox:
    """Stands in for the provider: 'renders' by listing the fixture slides, or returns a set exit code."""

    plan: list = []
    started = stopped = 0

    def __init__(self, provider, spec):
        self.spec = spec

    async def start(self):
        FakeSandbox.started += 1

    async def upload(self, local, remote):
        pass

    async def exec(self, command, cwd=None, timeout_s=None):
        if "candidate.py" not in command:
            return SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")
        code, err = FakeSandbox.plan.pop(0)
        out = "slide-2.png\nslide-1.png\n" if code == 0 else "KeyError: 'layout'\n\n__rc=1\n" if code == 3 else ""
        return SimpleNamespace(return_code=code, error_type=err, stdout=out, stderr="")

    async def download(self, remote, local):
        shutil.copy(FIX / Path(remote).name, local)

    async def stop(self):
        FakeSandbox.stopped += 1


def make_server(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "AsyncSandbox", FakeSandbox)
    monkeypatch.setattr(dr, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(dr, "resolve_provider_config", lambda p, g: {"opensandbox": {}})
    monkeypatch.setattr(dr, "resolve_provider_metadata", lambda p, g: {})
    monkeypatch.setattr(dr, "observe_programmatic_grading", lambda f: f())
    root = tmp_path / "refs"
    (root / "deck").mkdir(parents=True)
    for i in (1, 2):
        shutil.copy(FIX / f"slide-{i}.png", root / "deck" / f"slide-{i}.png")
    server = dr.DeckReconServer.model_construct(
        config=dr.DeckReconConfig.model_construct(
            name="deck_recon", reference_root=root, sandbox_provider="sandbox", sandbox_image="img",
            deck_archive=tmp_path / "deckbox.tgz", render_save_dir=None, sandbox_cpus=2, sandbox_memory_mib=8192,
            sandbox_ttl_s=3600, sandbox_ready_timeout_s=600, script_timeout_s=120, execution_timeout_s=420,
            max_source_bytes=65536, inconclusive_verification_retries=1, verification_concurrency=4,
            max_script_runs=2,
        )
    )  # fmt: skip
    server._slots, server._runs = asyncio.Semaphore(4), {}
    task = dr.DeckTask(
        task_id="deck", source_split="example", slides=2, width_in=13.333, height_in=7.5,
        reference_slides=["deck/slide-1.png", "deck/slide-2.png"],
        reference_sha256=[hashlib.sha256((root / "deck" / f"slide-{i}.png").read_bytes()).hexdigest() for i in (1, 2)],
        license="CC0-1.0", attribution="synthetic", source_url="none",
    )  # fmt: skip
    return server, task


class FakeResponse(SimpleNamespace):
    def __init__(self, **kw):
        defaults = dict(failure_kind=None, failure_reason=None, script=None, script_sha256=None, slides_rendered=0,
                        slide_rewards=[], render_pngs_sha256=[], box_timings_s={}, evaluation_completed=False)  # fmt: skip
        super().__init__(**{**defaults, **kw})


def request(session_id="s1"):
    return SimpleNamespace(session={dr.SESSION_ID_KEY: session_id})


def body(task, text, output=()):
    msg = SimpleNamespace(type="message", role="assistant", content=[SimpleNamespace(type="output_text", text=text)])
    return SimpleNamespace(task=task, response=SimpleNamespace(status="completed", output=[*output, msg]),
                           model_dump=lambda: {"task": task.model_dump()})  # fmt: skip


def run(server, b):
    return asyncio.run(server.verify(request(), b))


def test_verify_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "DeckReconResponse", FakeResponse)
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.started = FakeSandbox.stopped = 0
    code = "```python\nfrom pptx import Presentation\n```"
    FakeSandbox.plan = [(0, None)]
    r = run(server, body(task, code))
    assert r.reward == pytest.approx(1.0) and r.slides_rendered == 2 and not r.mask_sample
    FakeSandbox.plan = [(3, None)]
    r = run(server, body(task, code))
    assert (r.reward, r.failure_kind, r.mask_sample) == (0.0, "deck_recon:script_error", False)
    assert r.failure_reason.startswith("KeyError: 'layout'")
    FakeSandbox.plan = [(4, None)]
    assert run(server, body(task, code)).failure_kind == "deck_recon:no_output"
    FakeSandbox.plan = [(137, None), (None, "timeout")]
    r = run(server, body(task, code))
    assert r.mask_sample and r.reward == 0.0
    r = run(server, body(task, "no code"))
    assert r.failure_kind == "deck_recon:no_script" and not r.mask_sample
    assert FakeSandbox.started == FakeSandbox.stopped == 5


def test_run_script_tool_and_fallback_grade(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "DeckReconResponse", FakeResponse)
    server, task = make_server(monkeypatch, tmp_path)
    call = lambda code: asyncio.run(server.run_script(request(), dr.RunScriptRequest(code=code)))  # noqa: E731
    FakeSandbox.plan = [(None, "timeout"), (3, None), (0, None)]
    assert call("x = 1").status == "sandbox_error"  # inconclusive: not counted
    r = call("x = 1")
    assert (r.status, r.returncode) == ("script_error", 1) and r.output.startswith("KeyError: 'layout'")
    r = call("x = 1")
    assert (r.status, r.returncode, r.slides_rendered) == ("rendered", 0, 2)
    assert call("x = 1").status == "no_tries_left"
    tool = SimpleNamespace(type="function_call", name="run_script", arguments='{"code": "x = 1"}')
    FakeSandbox.plan = [(0, None)]
    r = run(server, body(task, "done", output=[tool]))
    assert r.reward == pytest.approx(1.0) and r.script == "x = 1" and server._runs == {}
