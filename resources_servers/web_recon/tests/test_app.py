# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from resources_servers.web_recon import app as wr
from resources_servers.web_recon.reward import edge_visual, load_rgb, slide_reward, text_f1, words


W, H = 640, 400
FIX = Path()  # synthetic page images, written once per module by the pages fixture
REF_TEXT = ["Spring sale", "Shop the new range", "Sign up"]


def synthetic_page(shift: int) -> Image.Image:
    """A page-like image: white background, a header bar, a coloured card and a few text-like lines."""
    img = np.full((H, W, 3), 0.98)
    img[0:60, :] = [0.12, 0.20, 0.45]
    img[100:300, 360 + shift : 600] = [0.90, 0.50, 0.15]
    for k in range(5):
        img[110 + 40 * k : 122 + 40 * k, 40 : 300 - 30 * k] = 0.15
    return Image.fromarray((img * 255).astype(np.uint8))


def text_line(texts: list[str] | None) -> str:
    return "TEXT " + ("none" if texts is None else base64.b64encode(json.dumps(texts).encode()).decode())


@pytest.fixture(autouse=True, scope="module")
def pages(tmp_path_factory):
    global FIX
    FIX = tmp_path_factory.mktemp("pages")
    synthetic_page(0).save(FIX / "ref.png")
    synthetic_page(60).save(FIX / "near.png")
    Image.new("RGB", (W, H), (250, 250, 250)).save(FIX / "blank.png")


def test_extract_answer_takes_last_block_of_the_mode_after_reasoning():
    text = "<think>```html\nbad\n```</think>Plan.\n```html\n<p>a</p>\n```\n```html\n<h1>Sale</h1>\n```"
    assert wr.extract_answer(text, "html") == "<h1>Sale</h1>"
    assert wr.extract_answer('```json\n{"elements": []}\n```', "excalidraw") == '{"elements": []}'
    with pytest.raises(ValueError):
        wr.extract_answer("<think>never closed ```html\n<p>a</p>\n```", "html")
    with pytest.raises(ValueError):
        wr.extract_answer("```html\n<p>a</p>\n```", "excalidraw")


def test_parse_text_line_reads_the_last_text_line():
    assert wr.parse_text_line(f"{text_line(['old'])}\nlog\n{text_line(REF_TEXT)}\n") == REF_TEXT
    assert wr.parse_text_line(text_line(None)) is None
    assert wr.parse_text_line("no text line here") is None


def test_task_rejects_a_reference_outside_the_root():
    with pytest.raises(ValueError):
        wr.WebTask(task_id="t", source_split="example", domain="website", mode="html", width=W, height=H,
                   reference_image="../ref.png", reference_sha256="0" * 64, license="CC0-1.0",
                   attribution="synthetic", source_url="none")  # fmt: skip


def test_reward_orders_exact_above_near_above_blank():
    ref, near, blank = (load_rgb(FIX / f"{name}.png", (W, H)) for name in ("ref", "near", "blank"))
    assert edge_visual(ref, ref) == pytest.approx(1.0)
    assert 0.0 < edge_visual(ref, near) < 1.0
    assert edge_visual(ref, blank) == pytest.approx(0.0)
    assert slide_reward(ref, ref) == pytest.approx(1.0)
    ref_words = words(REF_TEXT)
    assert text_f1(words(REF_TEXT), ref_words) == pytest.approx(1.0)
    assert 0.0 < text_f1(words(["Spring sale"]), ref_words) < 1.0
    assert text_f1(words(["lorem ipsum"]), ref_words) == 0.0
    assert text_f1(words([]), ref_words) == 0.0


class FakeSandbox:
    """Stands in for the provider: each render pops (exit code, error type, stdout, image) from plan."""

    plan: list = []
    started = stopped = 0
    image: str | None = None

    def __init__(self, provider, spec):
        self.spec = spec

    async def start(self):
        FakeSandbox.started += 1

    async def upload(self, local, remote):
        pass

    async def exec(self, command, cwd=None, timeout_s=None):
        if not command.startswith("timeout "):  # the archive install
            return SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")
        code, err, stdout, FakeSandbox.image = FakeSandbox.plan.pop(0)
        return SimpleNamespace(return_code=code, error_type=err, stdout=stdout, stderr="")

    async def download(self, remote, local):
        shutil.copy(FIX / FakeSandbox.image, local)

    async def stop(self):
        FakeSandbox.stopped += 1


class FakeResponse(SimpleNamespace):
    def __init__(self, **kw):
        defaults = dict(failure_kind=None, failure_reason=None, answer=None, answer_sha256=None, box_timings_s={},
                        render_png_sha256=None, visual=None, text_f1=None, candidate_words=None,
                        reference_words=None, evaluation_completed=False)  # fmt: skip
        super().__init__(**{**defaults, **kw})


def make_server(monkeypatch, tmp_path):
    monkeypatch.setattr(wr, "AsyncSandbox", FakeSandbox)
    monkeypatch.setattr(wr, "WebReconResponse", FakeResponse)
    monkeypatch.setattr(wr, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(wr, "resolve_provider_config", lambda p, g: {"opensandbox": {}})
    monkeypatch.setattr(wr, "resolve_provider_metadata", lambda p, g: {})
    monkeypatch.setattr(wr, "observe_programmatic_grading", lambda f: f())
    root = tmp_path / "refs"
    for name in ("page", "art"):
        (root / name).mkdir(parents=True)
        shutil.copy(FIX / "ref.png", root / name / "ref.png")
    (root / "page" / "ref_text.json").write_text(json.dumps(REF_TEXT))
    server = wr.WebReconServer.model_construct(
        config=wr.WebReconConfig.model_construct(
            name="web_recon", reference_root=root, sandbox_provider="sandbox", sandbox_image="img",
            web_archive=tmp_path / "webbox.tgz", render_save_dir=None, sandbox_cpus=2, sandbox_memory_mib=8192,
            sandbox_ttl_s=3600, sandbox_ready_timeout_s=600, execution_timeout_s=300, max_source_bytes=65536,
            inconclusive_verification_retries=1, verification_concurrency=4, painting_visual="edge",
            min_reference_words=1,
        )
    )  # fmt: skip
    server._slots = asyncio.Semaphore(4)
    sha = hashlib.sha256((FIX / "ref.png").read_bytes()).hexdigest()
    common = dict(source_split="example", width=W, height=H, reference_sha256=sha, license="CC0-1.0",
                  attribution="synthetic", source_url="none")  # fmt: skip
    page = wr.WebTask(task_id="page", domain="website", mode="html", reference_image="page/ref.png", **common)
    art = wr.WebTask(task_id="art", domain="painting", mode="html", reference_image="art/ref.png", **common)
    return server, page, art


def body(task, text):
    msg = SimpleNamespace(type="message", role="assistant", content=[SimpleNamespace(type="output_text", text=text)])
    return SimpleNamespace(task=task, response=SimpleNamespace(status="completed", output=[msg]),
                           model_dump=lambda: {"task": task.model_dump()})  # fmt: skip


def test_verify_paths(monkeypatch, tmp_path):
    server, page, art = make_server(monkeypatch, tmp_path)
    FakeSandbox.started = FakeSandbox.stopped = 0
    html = "```html\n<h1>Spring sale</h1>\n```"

    def verify(task, text, *plan):
        FakeSandbox.plan = list(plan)
        result = asyncio.run(server.verify(None, body(task, text)))
        assert FakeSandbox.plan == []
        return result

    exact = verify(page, html, (0, None, text_line(REF_TEXT), "ref.png"))
    assert exact.reward == pytest.approx(1.0) and exact.text_f1 == pytest.approx(1.0) and exact.evaluation_completed
    assert exact.reference_words == exact.candidate_words == 8

    # Same picture but no visible text: the text term zeroes the reward.
    no_text = verify(page, html, (0, None, text_line(None), "ref.png"))
    assert no_text.visual == pytest.approx(1.0) and no_text.text_f1 == 0.0 and no_text.reward == 0.0

    near = verify(page, html, (0, None, text_line(REF_TEXT[:1]), "near.png"))
    assert 0.0 < near.reward < near.visual < 1.0

    # Paintings score the picture alone and need no reference text.
    painting = verify(art, html, (0, None, "", "ref.png"))
    assert painting.reward == pytest.approx(1.0) and painting.text_f1 is None

    broken = verify(page, html, (3, None, "SyntaxError: bad scene", None))
    assert broken.failure_kind == "web_recon:answer_error" and broken.reward == 0.0 and broken.evaluation_completed

    no_answer = verify(page, "I would write a page.")
    assert no_answer.failure_kind == "web_recon:no_answer" and not no_answer.mask_sample

    # A sandbox that never reports an exit code is retried once, then the sample is masked, not scored.
    lost = verify(page, html, (None, "timeout", "", None), (None, "timeout", "", None))
    assert lost.mask_sample and lost.failure_kind == wr.VERIFIER_ERROR

    assert FakeSandbox.started == FakeSandbox.stopped == 7
