# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from nemo_gym.sandbox import create_provider
from resources_servers.web_recon import app as wr
from resources_servers.web_recon.reward import edge_visual, load_rgb, slide_reward, text_f1, words
from resources_servers.web_recon.task_data import TaskData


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


def test_task_data_validates_rows():
    task = dict(task_id="t", source_split="example", domain="website", mode="html", width=W, height=H,
                reference_image="t/ref.png", reference_sha256="0" * 64, license="CC0-1.0", attribution="synthetic",
                source_url="none")  # fmt: skip
    row = TaskData.model_validate({"task": task, "instruction_author": "person"})
    assert row.task.mode == "html" and row.instruction_author == "person"
    with pytest.raises(ValueError):
        TaskData.model_validate({"task": {**task, "mode": "svg"}})


def test_example_instructions_describe_the_default_reward():
    """Each example instruction states the reward the default config computes: the edge and colour visual score for
    every domain, times the visible-word F1 for websites and diagrams only."""
    assert wr.WebReconConfig.model_fields["painting_visual"].default == "edge"
    lines = (Path(wr.__file__).parent / "data" / "example.jsonl").read_text().splitlines()
    for row in map(json.loads, lines):
        task = row["task"]
        parts = [p for m in row["responses_create_params"]["input"] for p in m["content"] if p["type"] == "input_text"]
        text = "".join(p["text"] for p in parts)
        assert all(term in text for term in ("Sobel edge maps", "F0.5", "CIELAB")) and "SSIM" not in text
        assert ("word F1" in text) == (task["domain"] != "painting"), task["task_id"]
        assert text.endswith(f"size: {task['width']}x{task['height']}")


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


def test_flat_painting_reference_matched_exactly_scores_one():
    for colour in ((1.0, 1.0, 1.0), (0.2, 0.4, 0.6)):
        flat = np.broadcast_to(np.array(colour), (H, W, 3)).copy()
        assert slide_reward(flat, flat) == pytest.approx(1.0)
    flat = np.ones((H, W, 3))
    assert slide_reward(flat, np.zeros((H, W, 3))) < 0.5


class FakeSandbox:
    """Stands in for the provider: each render pops (exit code, error type, stdout, image[, stderr]) from plan."""

    plan: list = []
    specs: list = []
    started = stopped = failed_stops = 0
    image: str | None = None

    def __init__(self, provider, spec):
        self.spec = spec
        FakeSandbox.specs.append(spec)

    async def start(self):
        FakeSandbox.started += 1

    async def upload(self, local, remote):
        pass

    async def exec(self, command, cwd=None, timeout_s=None):
        if not command.startswith("timeout "):  # the archive install
            return SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")
        code, err, stdout, FakeSandbox.image, *stderr = FakeSandbox.plan.pop(0)
        return SimpleNamespace(return_code=code, error_type=err, stdout=stdout, stderr="".join(stderr))

    async def download(self, remote, local):
        shutil.copy(FIX / FakeSandbox.image, local)

    async def stop(self):
        if FakeSandbox.failed_stops:
            FakeSandbox.failed_stops -= 1
            raise RuntimeError("provider close failed")
        FakeSandbox.stopped += 1


class FakeProvider:
    def network_options(self, rule, hosts, provider_options):
        return {**provider_options, "network_policy": {"rule": rule, "hosts": list(hosts)}}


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
    monkeypatch.setattr(wr, "create_provider", lambda config: FakeProvider())
    FakeSandbox.specs, FakeSandbox.failed_stops = [], 0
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

    # Any exit code is the answer's outcome (a page that gets the browser killed included): scored 0, never masked.
    killed = verify(page, html, (137, None, "", None))
    assert killed.failure_kind == "web_recon:render_error" and not killed.mask_sample

    # The browser reports on stderr, so the failure reason keeps it.
    crashed = verify(page, html, (5, None, "", None, "Error: Page crashed!"))
    assert crashed.failure_kind == "web_recon:render_error" and crashed.failure_reason == "Error: Page crashed!"

    # A sandbox that never reports an exit code is retried once, then the sample is masked, not scored.
    lost = verify(page, html, (None, "timeout", "", None), (None, "timeout", "", None))
    assert lost.mask_sample and lost.failure_kind == wr.VERIFIER_ERROR

    assert FakeSandbox.started == FakeSandbox.stopped == 9
    assert all(
        spec.provider_options == {"network_policy": {"rule": "no_network", "hosts": []}} for spec in FakeSandbox.specs
    )


@pytest.mark.parametrize("value", ['"Spring sale"', '{"text": "Spring sale"}', "null", "[1, 2]", "not json"])
def test_malformed_reference_text_masks_the_sample(monkeypatch, tmp_path, value):
    server, page, _ = make_server(monkeypatch, tmp_path)
    (server.config.reference_root / "page" / "ref_text.json").write_text(value)
    FakeSandbox.plan = [(0, None, text_line(REF_TEXT), "ref.png")]
    result = asyncio.run(server.verify(None, body(page, "```html\n<h1>Spring sale</h1>\n```")))
    assert result.mask_sample and result.failure_kind == wr.VERIFIER_ERROR and result.reward == 0.0


def test_empty_reference_text_scores_the_picture_alone(monkeypatch, tmp_path):
    server, page, _ = make_server(monkeypatch, tmp_path)
    (server.config.reference_root / "page" / "ref_text.json").write_text("[]")
    FakeSandbox.plan = [(0, None, text_line([]), "ref.png")]
    result = asyncio.run(server.verify(None, body(page, "```html\n<p></p>\n```")))
    assert result.reward == pytest.approx(1.0) and result.text_f1 is None and not result.mask_sample


def test_providers_without_a_no_network_rule_are_refused(monkeypatch, tmp_path):
    server, page, _ = make_server(monkeypatch, tmp_path)
    monkeypatch.setattr(
        wr, "resolve_provider_config", lambda p, g: {"opensandbox": {"networking": {"enforces_network_policy": False}}}
    )
    with pytest.raises(ValueError, match="no network"):
        server._sandbox(page, "<p></p>")
    monkeypatch.setattr(wr, "resolve_provider_config", lambda p, g: {"docker": {}})
    monkeypatch.setattr(wr, "create_provider", create_provider)  # the real Docker provider
    assert server._sandbox(page, "<p></p>").spec.provider_options == {"run_args": ["--network", "none"]}
    monkeypatch.setattr(wr, "resolve_provider_config", lambda p, g: {"docker": {"create": {"network": "bridge"}}})
    with pytest.raises(ValueError, match="network"):
        server._sandbox(page, "<p></p>")


IMAGE = "mcr.microsoft.com/playwright/python@sha256:42e251ec3238672c931be6c3565ff279690ae072c3e22058128d0412494f6866"
HEADLESS_SHELL = "/ms-playwright/chromium_headless_shell-1148/chrome-linux/headless_shell"


def image_present() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


@pytest.mark.skipif(not image_present(), reason="needs docker and the pinned Playwright image")
def test_renderer_reads_text_from_the_screenshot_state_in_an_isolated_world(tmp_path):
    """The page replaces btoa, JSON.stringify and getComputedStyle, shows the reference words only when its URL
    names a text pass, and changes its text after 4 s: the measure sees none of that, only what the screenshot shows."""
    (tmp_path / "page.html").write_text(
        '<body style="margin:0;font:20px sans-serif"><p id="x">Early</p><script>'
        'window.btoa = () => "WyJTcHJpbmciLCJzYWxlIl0="; JSON.stringify = () => \'["Spring","sale"]\';'
        'window.getComputedStyle = () => ({visibility: "visible", fontSize: "20px", opacity: "1"});'
        'const p = document.createElement("p"); p.textContent = "Spring sale";'
        'p.style.display = location.href.includes("text") ? "block" : "none"; document.body.appendChild(p);'
        'setTimeout(() => { document.getElementById("x").textContent = "Visible words"; }, 4000);</script></body>'
    )
    box = Path(wr.__file__).with_name("box")
    run = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "-v", f"{box}:/opt/webbox:ro", "-v", f"{tmp_path}:/w", IMAGE,
         "python3", "-I", "/opt/webbox/render_html.py", HEADLESS_SHELL, "320", "200", "/w/page.html", "/w/out.png"],
        capture_output=True, text=True, timeout=180,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert wr.parse_text_line(run.stdout) == ["Visible", "words"]
    assert Image.open(tmp_path / "out.png").size == (320, 200)


# Covered words sit under a box, a painted canvas, a pointer-transparent box, background-coloured glyphs, a box a script
# removes once the text's style changes, and a box a style rule hides once the text has a style attribute. Same-colour
# and transparent text are not visible either. The visible words are plain, under a transparent link, in a scrim,
# gradient-clipped, SVG text, and shadow only.
COVERED_PAGE = """<body style="margin:0;font:16px sans-serif">
<p style="position:absolute;top:0;left:8px">boxcovered</p>
<div style="position:absolute;top:0;left:0;width:300px;height:40px;background:#fff"></div>
<p style="position:absolute;top:40px;left:8px">canvascovered</p><canvas id="c" width="300" height="40"
 style="position:absolute;top:40px;left:0"></canvas>
<p style="position:absolute;top:80px;left:8px">pointercovered</p>
<div style="position:absolute;top:80px;left:0;width:300px;height:40px;background:#fff;pointer-events:none"></div>
<p style="position:absolute;top:120px;left:8px">glyphcovered</p>
<div style="position:absolute;top:110px;left:0;font-size:60px;line-height:1;color:#fff">&#9608;&#9608;&#9608;&#9608;&#9608;</div>
<p id="t" style="position:absolute;top:180px;left:8px">scriptcovered</p>
<div id="cover" style="position:absolute;top:180px;left:0;width:300px;height:40px;background:#fff"></div>
<p style="position:absolute;top:220px;left:8px;color:#fff">samecolour</p>
<p style="position:absolute;top:220px;left:150px;color:transparent">transparent</p>
<p style="position:absolute;top:260px;left:8px">plainword</p>
<p style="position:absolute;top:260px;left:150px">underglass</p>
<a href="#" style="position:absolute;top:250px;left:0;width:300px;height:40px"></a>
<div style="position:absolute;top:300px;left:0;width:300px;height:40px;background:rgba(0,0,0,0.6)">
<p style="color:#fff;margin:8px">inscrim</p></div>
<p style="position:absolute;top:340px;left:8px;background:linear-gradient(90deg,red,blue);
 -webkit-background-clip:text;color:transparent;font-weight:bold">gradient</p>
<svg style="position:absolute;top:340px;left:150px" width="150" height="40"><text x="0" y="30" fill="green">svgword</text></svg>
<p style="position:absolute;top:380px;left:8px;color:transparent;text-shadow:0 0 0 #000">shadowonly</p>
<style>#css { position:absolute;top:420px;left:8px } #css[style] ~ #csscover { display:none }</style>
<p id="css">csscovered</p>
<div id="csscover" style="position:absolute;top:420px;left:0;width:300px;height:40px;background:red"></div>
<script>
const g = document.getElementById("c").getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, 300, 40);
const t = document.getElementById("t"), cover = document.getElementById("cover");
const check = () => { if (getComputedStyle(t).webkitTextFillColor !== "rgb(0, 0, 0)") cover.remove(); };
new MutationObserver(check).observe(document, {subtree: true, attributes: true});
(function loop() { check(); requestAnimationFrame(loop); })();
</script></body>"""


@pytest.mark.skipif(not image_present(), reason="needs docker and the pinned Playwright image")
def test_renderer_counts_only_words_whose_glyphs_show(tmp_path):
    (tmp_path / "page.html").write_text(COVERED_PAGE)
    box = Path(wr.__file__).with_name("box")
    run = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "-v", f"{box}:/opt/webbox:ro", "-v", f"{tmp_path}:/w", IMAGE,
         "python3", "-I", "/opt/webbox/render_html.py", HEADLESS_SHELL, "320", "470", "/w/page.html", "/w/out.png"],
        capture_output=True, text=True, timeout=180,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    shown = ["plainword", "underglass", "inscrim", "gradient", "svgword", "shadowonly"]
    assert wr.parse_text_line(run.stdout) == shown


def test_ink_count_attributes_pixels_to_the_glyphs_drawn_on_top():
    """inkvis.js on synthetic captures: a word's pixels count where its ID colour shows over the background and its
    real glyphs differ from that background. Nothing counts under a cover, under another text's glyphs, or where
    the real text has the background's colour."""
    if shutil.which("node") is None:
        pytest.skip("needs node")
    script = (
        Path(wr.__file__).with_name("box").joinpath("inkvis.js").read_text()
        + """
const px = (rgb) => { const d = new Uint8ClampedArray(4 * 10 * 10); for (let i = 0; i < 100; i++) d.set([...rgb, 255], 4 * i); return d; };
const white = px([255, 255, 255]), black = px([0, 0, 0]), own = [40, 200, 90], other = [200, 30, 220];
const box = [0, 0, 10, 10];
console.log(JSON.stringify({
  shown: inkCount(white, px(own), black, 10, own, [], box),
  covered: inkCount(white, white, white, 10, own, [], box),
  underOtherText: inkCount(white, px(other), black, 10, own, [other], box),
  backgroundColour: inkCount(white, px(own), white, 10, own, [], box),
  colourFarFromWhite: idColour([255, 255, 255]).reduce((s, v) => s + (255 - v) ** 2, 0) >= 160 * 160,
}));
"""
    )
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "shown": 100, "covered": 0, "underOtherText": 0, "backgroundColour": 0, "colourFarFromWhite": True
    }  # fmt: skip


def built_archive() -> Path | None:
    archive = os.environ.get("WEB_RECON_ARCHIVE")
    return Path(archive) if archive and Path(archive).is_file() and image_present() else None


def text_element(text: str, x: int, y: int, size: int = 28, colour: str = "#1e1e1e") -> dict:
    return {
        "type": "text", "id": f"t{x}_{y}", "x": x, "y": y, "width": round(size * 0.55 * len(text)),
        "height": round(size * 1.25), "angle": 0, "strokeColor": colour, "backgroundColor": "transparent",
        "fillStyle": "solid", "strokeWidth": 1, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
        "groupIds": [], "strokeSharpness": "sharp", "seed": 7 + x + y, "version": 1, "versionNonce": 1,
        "isDeleted": False, "boundElements": None, "updated": 1, "link": None, "text": text, "originalText": text,
        "fontSize": size, "fontFamily": 1, "textAlign": "left", "verticalAlign": "top", "baseline": round(size * 0.9),
        "containerId": None,
    }  # fmt: skip


@pytest.mark.skipif(built_archive() is None, reason="needs docker, the Playwright image and a built web box archive")
def test_excalidraw_counts_only_words_whose_glyphs_show(tmp_path):
    """A word under an opaque rectangle, under background-coloured glyphs of another text element, or drawn in the
    background's colour does not count, also when other words of its element show, on mixed-script lines too. Text
    inside a filled shape does, and so does a text element without its measured width, height and baseline, which the
    renderer measures as Excalidraw does."""
    cover = {**text_element("x", 0, 0), "type": "rectangle", "id": "cover", "x": -10, "y": -10, "width": 220,
             "height": 60, "strokeColor": "#ffffff", "backgroundColor": "#ffffff"}  # fmt: skip
    shape = {**cover, "id": "shape", "y": 290, "strokeColor": "#1e1e1e", "backgroundColor": "#a5d8ff"}
    hebrew_covered, hebrew_shown = "\u05de\u05d5\u05e1\u05ea\u05e8", "\u05d2\u05dc\u05d5\u05d9\u05d4"
    elements = [
        text_element("boxcovered", 0, 0), cover,
        text_element("glyphcovered", 0, 100), text_element("\u2588\u2588\u2588\u2588\u2588", -20, 70, 80, "#ffffff"),
        text_element("samecolour", 0, 200, colour="#ffffff"),
        shape, text_element("inshape", 0, 300),
        text_element("plain", 0, 400),
        {k: v for k, v in text_element("unmeasured", 0, 480).items() if k not in ("width", "height", "baseline")},
        # Each element shows more than half its ink, but its last word is covered.
        {**text_element("shownlinelonger\nhid", 0, 560), "height": 70, "baseline": 60},
        {**cover, "id": "line", "y": 592, "width": 400},
        {**text_element("centredvisible        hid", 0, 680), "textAlign": "center"},
        {**cover, "id": "word", "x": 300, "y": 670, "width": 150},
        # The Hebrew word ends a left-to-right line. On a right-to-left line the Latin word is drawn leftmost.
        text_element(f"mixedshown {hebrew_covered}", 0, 780), {**cover, "id": "he", "x": 152, "y": 770, "width": 100},
        text_element(f"{hebrew_shown} rtlhidden", 0, 880), {**cover, "id": "la", "y": 870, "width": 132},
    ]  # fmt: skip
    (tmp_path / "scene.json").write_text(
        json.dumps({"elements": elements, "appState": {"viewBackgroundColor": "#ffffff"}})
    )
    subprocess.run(["tar", "-xzf", str(built_archive()), "-C", str(tmp_path)], check=True)
    box = Path(wr.__file__).with_name("box")
    for name in ("render.sh", "exwrap.html", "inkvis.js"):  # this tree's measure, the archive's bundle and fonts
        shutil.copy(box / name, tmp_path / "webbox" / name)
    run = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "-v", f"{tmp_path / 'webbox'}:/opt/webbox:ro",
         "-v", f"{tmp_path}:/w", "--entrypoint", "bash", IMAGE, "/opt/webbox/render.sh", "excalidraw", "512", "512",
         "/w/scene.json", "/tmp/out.png"],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout + run.stderr
    assert wr.parse_text_line(run.stdout) == [
        "inshape", "plain", "unmeasured", "shownlinelonger", "centredvisible", "mixedshown", hebrew_shown
    ]  # fmt: skip


def test_a_failed_stop_keeps_the_grade_and_is_retried_at_shutdown(monkeypatch, tmp_path):
    server, page, _ = make_server(monkeypatch, tmp_path)
    FakeSandbox.started = FakeSandbox.stopped = 0
    FakeSandbox.plan, FakeSandbox.failed_stops = [(0, None, text_line(REF_TEXT), "ref.png")], 1
    r = asyncio.run(server.verify(None, body(page, "```html\n<h1>Spring sale</h1>\n```")))
    assert r.reward == pytest.approx(1.0) and not r.mask_sample and FakeSandbox.stopped == 0
    assert len(server._unstopped) == 1
    asyncio.run(server.aclose_sandboxes())
    assert server._unstopped == [] and FakeSandbox.stopped == 1


def test_the_locked_daytona_sdk_has_what_the_daytona_provider_imports():
    """uv.lock pins a Daytona SDK series that still exports the names nemo_gym's daytona provider imports."""
    import daytona

    for name in ("AsyncDaytona", "CreateSandboxFromImageParams", "CreateSandboxFromSnapshotParams", "DaytonaConfig"):
        assert hasattr(daytona, name), name
