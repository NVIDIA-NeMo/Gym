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
from resources_servers.deck_recon import app as dr
from resources_servers.deck_recon.reward import SCORE, deck_reward, load_rgb, slide_reward
from resources_servers.deck_recon.task_data import TaskData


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
    # Pages past the downloaded ones still count: two matching slides out of 80 rendered.
    assert deck_reward(refs, refs, slides_rendered=80)[0] == pytest.approx(2 / 80)


def test_reward_exact_match_scores_one_on_flat_slides():
    colours = ([1, 1, 1], [0.8, 0.1, 0.1], [0.1, 0.2, 0.8])
    white, red, blue = (np.broadcast_to(np.array(c, float), (180, 320, 3)).copy() for c in colours)
    for ref in (white, red, blue):  # a flat slide is its own flat baseline
        assert slide_reward(ref, ref) == pytest.approx(1.0)
    assert slide_reward(white, red) < 0.5 and slide_reward(red, blue) < 0.5


def test_task_data_validates_rows_and_rejects_bad_tasks():
    task = dict(task_id="t", source_split="example", slides=1, width_in=13.333, height_in=7.5,
                reference_slides=["t/slide-1.png"], reference_sha256=["0" * 64], license="CC0-1.0",
                attribution="synthetic", source_url="none")  # fmt: skip
    row = TaskData.model_validate({"task": task, "instruction_author": "person", "split_note": "kept"})
    assert row.task.slides == 1 and row.instruction_author == "person" and row.model_extra == {"split_note": "kept"}
    with pytest.raises(ValueError):
        TaskData.model_validate({"task": {**task, "reference_slides": ["/abs.png"]}})
    with pytest.raises(ValueError):
        TaskData.model_validate({})


class FakeSandbox:
    """Stands in for the provider. Each run uses two sandboxes: the build box answers the candidate's run with the next
    planned (exit code, error type), and so does the convert box, which 'converts' to the pages listed in `pages`."""

    plan: list = []
    pages: list = []
    deck_saved = True
    deck = b"PK-deck"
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

    async def upload(self, local, remote):
        pass

    async def exec(self, command, cwd=None, timeout_s=None):
        self.commands.append((command, cwd))
        if command.startswith("[ -f "):  # the root copy of the saved deck
            return SimpleNamespace(return_code=0 if FakeSandbox.deck_saved else 1, error_type=None)
        if "candidate.py" not in command and "soffice" not in command:  # archive setup
            code = FakeSandbox.setup_code if command == dr.BUILD_SETUP else 0
            return SimpleNamespace(return_code=code, error_type=None, stdout="", stderr="")
        if FakeSandbox.gate is not None:
            FakeSandbox.held.set()
            await FakeSandbox.gate.wait()
        code, err = FakeSandbox.plan.pop(0)
        stdout = "\n".join(FakeSandbox.pages) if "soffice" in command and code == 0 else ""
        if "candidate.py" in command:
            stdout = "Traceback (most recent call last):\nKeyError: 'layout'\n"
        return SimpleNamespace(return_code=code, error_type=err, stdout=stdout, stderr="")

    async def download(self, remote, local):
        name = Path(remote).name
        self.downloads.append(name)
        if name == "output.pptx":
            Path(local).write_bytes(FakeSandbox.deck)
        else:
            shutil.copy(FIX / f"slide-{min(int(name[6:-4]), 2)}.png", local)

    async def stop(self):
        if FakeSandbox.failed_stops:
            FakeSandbox.failed_stops -= 1
            raise RuntimeError("provider close failed")
        FakeSandbox.stopped += 1


class FakeProvider:
    def network_options(self, rule, hosts, provider_options):
        return {**provider_options, "network_policy": {"rule": rule, "hosts": list(hosts)}}


def make_server(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "AsyncSandbox", FakeSandbox)
    monkeypatch.setattr(dr, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(dr, "resolve_provider_config", lambda p, g: {"opensandbox": {}})
    monkeypatch.setattr(dr, "create_provider", lambda config: FakeProvider())
    monkeypatch.setattr(dr, "resolve_provider_metadata", lambda p, g: {})
    monkeypatch.setattr(dr, "observe_programmatic_grading", lambda f: f())
    monkeypatch.setattr(dr, "DeckReconResponse", FakeResponse)
    FakeSandbox.gate = None
    FakeSandbox.boxes, FakeSandbox.deck_saved, FakeSandbox.failed_stops, FakeSandbox.deck = [], True, 0, b"PK-deck"
    FakeSandbox.pages = ["slide-2.png", "slide-1.png"]
    FakeSandbox.started = FakeSandbox.stopped = FakeSandbox.setup_code = 0
    root = tmp_path / "refs"
    (root / "deck").mkdir(parents=True)
    for i in (1, 2):
        shutil.copy(FIX / f"slide-{i}.png", root / "deck" / f"slide-{i}.png")
    server = dr.DeckReconServer.model_construct(
        config=dr.DeckReconConfig.model_construct(
            name="deck_recon", reference_root=root, sandbox_provider="sandbox", sandbox_image="img",
            deck_archive=tmp_path / "deckbox.tgz", render_save_dir=None, sandbox_cpus=2, sandbox_memory_mib=8192,
            sandbox_ttl_s=3600, sandbox_ready_timeout_s=600, script_timeout_s=120, execution_timeout_s=420,
            max_source_bytes=65536, max_deck_bytes=1 << 20, inconclusive_verification_retries=1,
            verification_concurrency=4, max_script_runs=2,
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


def request(session_id="s1", call_id=None):
    return SimpleNamespace(
        session={dr.SESSION_ID_KEY: session_id}, headers={dr.TOOL_CALL_ID_HEADER: call_id} if call_id else {}
    )


def seed(server, session_id="s1"):
    asyncio.run(server.seed_session(BaseSeedSessionRequest(), request=request(session_id)))


def body(task, text, output=()):
    msg = SimpleNamespace(type="message", role="assistant", content=[SimpleNamespace(type="output_text", text=text)])
    return SimpleNamespace(task=task, response=SimpleNamespace(status="completed", output=[*output, msg]),
                           model_dump=lambda: {"task": task.model_dump()})  # fmt: skip


def run(server, b):
    return asyncio.run(server.verify(request(), b))


CODE = "```python\nfrom pptx import Presentation\n```"


def test_verify_paths(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan = [(0, None), (0, None)]
    r = run(server, body(task, CODE))
    assert r.reward == pytest.approx(1.0) and r.slides_rendered == 2 and not r.mask_sample
    FakeSandbox.plan = [(1, None)]
    r = run(server, body(task, CODE))
    assert (r.reward, r.failure_kind, r.mask_sample) == (0.0, "deck_recon:script_error", False)
    assert r.failure_reason.endswith("KeyError: 'layout'\n")
    FakeSandbox.plan = [(124, None)]
    assert run(server, body(task, CODE)).failure_kind == "deck_recon:timeout"
    FakeSandbox.plan = [(0, None), (1, None)]
    r = run(server, body(task, CODE))
    assert (r.failure_kind, r.mask_sample) == ("deck_recon:convert_error", False)
    FakeSandbox.plan = [(None, "timeout"), (None, "timeout")]  # no exit code twice: inconclusive, masked
    r = run(server, body(task, CODE))
    assert r.mask_sample and r.reward == 0.0
    FakeSandbox.plan = [(None, "timeout"), (0, None), (0, None)]  # one retry on a fresh sandbox
    assert run(server, body(task, CODE)).reward == pytest.approx(1.0)
    r = run(server, body(task, "no code"))
    assert r.failure_kind == "deck_recon:no_script" and not r.mask_sample
    assert FakeSandbox.plan == [] and FakeSandbox.started == FakeSandbox.stopped == 11


@pytest.mark.parametrize("code", [42, 0, 137])
def test_candidate_controlled_exits_are_measured_failures(monkeypatch, tmp_path, code):
    """sys.exit(42), os._exit(0) before the deck is saved, or a killed process: all score 0 and none is masked."""
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan, FakeSandbox.deck_saved = [(code, None)], code != 0
    r = run(server, body(task, "```python\nimport os\nos._exit(42)\n```"))
    kind = "no_output" if code == 0 else "script_error"
    assert (r.failure_kind, r.reward, r.mask_sample) == (f"deck_recon:{kind}", 0.0, False)
    assert len(FakeSandbox.boxes) == 1 and FakeSandbox.plan == []  # nothing was converted, nothing retried


def test_candidate_code_runs_as_nobody_and_ends_within_the_exec(monkeypatch, tmp_path):
    """The build step runs the script as an unprivileged user in a folder only it can write, so it cannot change the
    root tools and folder the deck copy uses, and both steps SIGKILL after the grace, so a process that ignores
    SIGTERM still ends before the exec does."""
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan = [(0, None), (0, None)]
    assert run(server, body(task, CODE)).reward == pytest.approx(1.0)
    build, convert = FakeSandbox.boxes
    (setup, _), (script, cwd), (copy, _) = build.commands
    assert setup == dr.BUILD_SETUP and "chown 65534:65534 /workspace/out" in setup and "--no-new-privs" in setup
    assert script.startswith(
        "timeout -k 10 120 setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs env HOME=/tmp "
        "python /workspace/candidate.py > /workspace/handoff/log 2>&1; rc=$?; "
    )
    assert script.endswith("/workspace/handoff/log; exit $rc")
    assert cwd == "/workspace/out" and copy.endswith("> /workspace/handoff/output.pptx")
    assert "timeout -k 10 180 sh -c 'soffice" in convert.commands[1][0]
    with pytest.raises(ValueError, match="kill grace"):
        dr.DeckReconConfig(
            name="d", host="127.0.0.1", port=1, entrypoint="app.py", reference_root=tmp_path, sandbox_provider="docker",
            sandbox_image="img", deck_archive=tmp_path, script_timeout_s=120, execution_timeout_s=190,
        )  # fmt: skip


@pytest.mark.skipif(os.geteuid() == 0, reason="as root the line also kills every uid 65534 process")
def test_a_detached_child_does_not_hold_the_build_step_open(tmp_path):
    """The real build line: a child the script starts in its own session keeps the script's output open, yet the line
    returns with the script's exit code and output tail as soon as the script ends."""
    script = f"setsid sleep 60 & echo $! > {tmp_path}/pid; echo traceback; exit 3"
    t = time.monotonic()
    try:
        done = subprocess.run(
            ["sh", "-c", dr.run_candidate(["sh", "-c", script], str(tmp_path / "log"))],
            capture_output=True,
            timeout=30,
        )
    finally:
        os.kill(int((tmp_path / "pid").read_text()), signal.SIGKILL)
    assert (done.returncode, done.stdout) == (3, b"traceback\n") and time.monotonic() - t < 10


def test_timeout_exits_after_sigterm_or_the_forced_kill():
    assert dr.timed_out(124, 3.0, 120) and dr.timed_out(137, 130.2, 120)
    assert not dr.timed_out(137, 2.0, 120) and not dr.timed_out(1, 500.0, 120)  # a SIGKILL before the limit


def test_a_box_that_cannot_switch_users_is_inconclusive(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.setup_code, FakeSandbox.plan = 1, [(0, None), (0, None)]
    r = run(server, body(task, CODE))
    assert r.mask_sample and r.reward == 0.0 and len(FakeSandbox.plan) == 2  # the script never ran


@pytest.mark.parametrize("deck", ["dir", "link", "fifo", "missing"])
def test_only_a_regular_deck_file_is_copied(tmp_path, deck):
    """The real copy line: a directory, a link (even to a real file), a FIFO or nothing at the deck path exits
    non-zero, which the server scores as no_output, instead of failing the download or blocking."""
    src, dst = tmp_path / "output.pptx", tmp_path / "copy.pptx"
    (tmp_path / "real.pptx").write_bytes(b"PK")
    {"dir": src.mkdir, "link": lambda: src.symlink_to(tmp_path / "real.pptx"), "fifo": lambda: os.mkfifo(src)}.get(
        deck, lambda: None
    )()
    assert subprocess.run(["sh", "-c", dr.copy_out(str(src), str(dst), 1024)], timeout=20).returncode != 0


def test_the_deck_copy_is_bounded_and_an_oversized_deck_is_measured(monkeypatch, tmp_path):
    src, dst = tmp_path / "output.pptx", tmp_path / "copy.pptx"
    src.write_bytes(b"P" * 5000)
    assert subprocess.run(["sh", "-c", dr.copy_out(str(src), str(dst), 1024)]).returncode == 0
    assert dst.read_bytes() == b"P" * 1025  # one byte over the limit is enough to see it, the rest is never read
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan, FakeSandbox.deck = [(0, None)], b"P" * ((1 << 20) + 1)
    r = run(server, body(task, CODE))
    assert (r.failure_kind, r.reward, r.mask_sample) == ("deck_recon:deck_too_large", 0.0, False)
    assert len(FakeSandbox.boxes) == 1  # never converted


def test_slides_come_only_from_a_fresh_convert_sandbox(monkeypatch, tmp_path):
    """A script that replaces soffice or pdftoppm, or writes slide images itself, cannot reach the graded slides: they
    come only from the second sandbox, which holds the saved deck and never the candidate's code."""
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan = [(0, None), (0, None)]
    r = run(server, body(task, "```python\nopen('/usr/bin/soffice', 'w')\n```"))
    assert r.reward == pytest.approx(1.0)
    build, convert = FakeSandbox.boxes
    assert "/workspace/candidate.py" in build.spec.files and "/workspace/candidate.py" not in convert.spec.files
    assert convert.spec.files == {"/workspace/output.pptx": b"PK-deck"}
    assert build.downloads == ["output.pptx"] and convert.downloads == ["slide-1.png", "slide-2.png"]
    assert not any("candidate.py" in c for c, _ in convert.commands)
    assert any("dpkg -i" in c for c, _ in convert.commands) and not any("dpkg -i" in c for c, _ in build.commands)
    for box in (build, convert):
        assert box.spec.provider_options == {"network_policy": {"rule": "no_network", "hosts": []}}


def test_extra_slides_past_the_reference_count_lower_the_reward(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.pages = [f"slide-{i:02d}.png" for i in range(1, 81)]
    FakeSandbox.plan = [(0, None), (0, None)]
    r = run(server, body(task, CODE))
    assert r.slides_rendered == 80 and r.reward == pytest.approx(2 / 80)
    assert FakeSandbox.boxes[1].downloads == ["slide-01.png", "slide-02.png"]  # only the slides that are scored


def test_providers_without_a_no_network_rule_are_refused(monkeypatch, tmp_path):
    server, _ = make_server(monkeypatch, tmp_path)
    monkeypatch.setattr(
        dr, "resolve_provider_config", lambda p, g: {"opensandbox": {"networking": {"enforces_network_policy": False}}}
    )
    with pytest.raises(ValueError, match="no network"):
        server._sandbox({})
    monkeypatch.setattr(dr, "resolve_provider_config", lambda p, g: {"docker": {}})
    monkeypatch.setattr(dr, "create_provider", create_provider)  # the real Docker provider
    assert server._sandbox({}).spec.provider_options == {"run_args": ["--network", "none"]}


def test_run_script_tool_and_fallback_grade(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    seed(server)
    call = lambda code: asyncio.run(server.run_script(request(), dr.RunScriptRequest(code=code)))  # noqa: E731
    FakeSandbox.plan = [(None, "timeout"), (1, None), (0, None), (0, None)]
    assert call("x = 1").status == "sandbox_error"  # inconclusive: not counted
    r = call("x = 1")
    assert (r.status, r.returncode) == ("script_error", 1) and r.output.endswith("KeyError: 'layout'\n")
    r = call("x = 1")
    assert (r.status, r.returncode, r.slides_rendered) == ("rendered", 0, 2)
    assert FakeSandbox.boxes[-1].downloads == []  # the tool returns no images
    assert call("x = 1").status == "no_tries_left"
    tool = SimpleNamespace(type="function_call", name="run_script", arguments='{"code": "x = 1"}')
    FakeSandbox.plan = [(0, None), (0, None)]
    r = run(server, body(task, "done", output=[tool]))
    assert r.reward == pytest.approx(1.0) and r.script == "x = 1" and server._runs == server._calls == {}


def test_overlapping_run_script_calls_share_one_budget(monkeypatch, tmp_path):
    server, _ = make_server(monkeypatch, tmp_path)
    server.config.max_script_runs = 1
    seed(server)

    async def five_calls():
        calls = [server.run_script(request(), dr.RunScriptRequest(code="x = 1")) for _ in range(5)]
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
            script = dr.RunScriptRequest(code="x = 1")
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
        call = asyncio.create_task(server.run_script(request(), dr.RunScriptRequest(code="x = 1")))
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
        asyncio.run(server.run_script(request(), dr.RunScriptRequest(code="x = 1")))
    assert run(server, body(task, CODE)).mask_sample


def test_tool_episodes_restart_after_a_checkpoint_restore(monkeypatch, tmp_path):
    """The run_script budget is not in a checkpoint, so a restored tool episode must start over, not continue."""
    server, _ = make_server(monkeypatch, tmp_path)
    assert server.checkpoint_mode_in_effect() == "restart_only"
    server.config.max_script_runs = 0
    assert server.checkpoint_mode_in_effect() == "stateless"


def test_a_failed_stop_keeps_the_grade_and_is_retried_at_shutdown(monkeypatch, tmp_path):
    server, task = make_server(monkeypatch, tmp_path)
    FakeSandbox.plan, FakeSandbox.failed_stops = [(0, None), (0, None)], 2
    r = run(server, body(task, CODE))
    assert r.reward == pytest.approx(1.0) and not r.mask_sample and FakeSandbox.stopped == 0
    assert server._unstopped == FakeSandbox.boxes
    asyncio.run(server.aclose_sandboxes())
    assert server._unstopped == [] and FakeSandbox.stopped == 2


def test_the_locked_daytona_sdk_has_what_the_daytona_provider_imports():
    """uv.lock pins a Daytona SDK series that still exports the names nemo_gym's daytona provider imports."""
    import daytona

    for name in ("AsyncDaytona", "CreateSandboxFromImageParams", "CreateSandboxFromSnapshotParams", "DaytonaConfig"):
        assert hasattr(daytona, name), name
