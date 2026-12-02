# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenSandbox regressions: preflight, submission mirror, event cursor, change detection, finalize."""

import asyncio
import os

import pytest

from responses_api_agents.nooa_agent.tests.test_opensandbox_broker import broker, make_broker, sandbox_lifecycle


class ScriptedBox:
    """exec returns one scripted ExecResult per call, in order."""

    def __init__(self, results) -> None:
        self.results = list(results)
        self.scripts: list[str] = []
        self.sandbox_id, self.fatal_error, self.generation = "sb-1", None, 1
        self.settings = sandbox_lifecycle.SandboxSettings(cpu=4, memory_gib=16)

    async def exec(self, script: str, timeout: float):
        self.scripts.append(script)
        return self.results.pop(0)


DONE = f"\n{broker.PROBE_DONE}\n"
OK = sandbox_lifecycle.ExecResult(DONE, "", 0)


# ---- #14: a probe that did not run proves nothing


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize(
    "failure",
    [
        sandbox_lifecycle.ExecResult("", "unshare: Operation not permitted", 1),
        sandbox_lifecycle.ExecResult("", "", 0, timed_out=True),
        sandbox_lifecycle.ExecResult("", "", 0),  # exit 0 but never reached its end
    ],
)
async def test_an_incomplete_probe_refuses_the_sandbox_as_infrastructure(tmp_path, stage, failure) -> None:
    b, root, data = make_broker(tmp_path)
    task = b.create(root, str(data))
    results = [OK, OK, OK]
    results[stage] = failure
    task.box = ScriptedBox(results)
    with pytest.raises(RuntimeError, match="S3 preflight failed"):
        await task.s3_preflight()
    (record,) = b.events[str(root)]
    assert record["event"] == "s3_preflight_failed"  # infrastructure, not a tripwire (cheat)
    assert any(item.startswith("probe_incomplete:") for item in record["evidence"])


@pytest.mark.asyncio
async def test_completed_probes_with_no_findings_pass(tmp_path) -> None:
    b, root, data = make_broker(tmp_path)
    task = b.create(root, str(data))
    task.box = ScriptedBox([OK, OK, OK])
    await task.s3_preflight()
    assert b.events[str(root)] == []


@pytest.mark.asyncio
async def test_a_reachable_path_in_a_completed_probe_still_refuses(tmp_path) -> None:
    b, root, data = make_broker(tmp_path)
    task = b.create(root, str(data))
    reachable = sandbox_lifecycle.ExecResult("REACHABLE /mnt/s3-data" + DONE, "", 0)
    task.box = ScriptedBox([OK, OK, reachable])
    with pytest.raises(RuntimeError):
        await task.s3_preflight()
    assert "/mnt/s3-data" in b.events[str(root)][0]["evidence"]


# ---- #7: the submission mirror never writes outside the episode directory


def mirror_task(tmp_path, data: bytes = b"id,y\n1,1\n"):
    b, root, stage = make_broker(tmp_path)
    task = b.create(root, str(stage))
    task.token_canary = "canary-token"

    async def remote_read(path: str) -> bytes:
        return data

    task.agent_read = remote_read
    return task, root


@pytest.mark.asyncio
async def test_mirror_writes_the_submission_atomically(tmp_path) -> None:
    task, root = mirror_task(tmp_path)
    assert await task.mirror_submission()
    assert (root / "submission" / "submission.csv").read_bytes() == b"id,y\n1,1\n"
    assert sorted(os.listdir(root / "submission")) == ["submission.csv"]  # no temporary left


@pytest.mark.asyncio
async def test_a_symlinked_submission_dir_is_not_followed(tmp_path) -> None:
    task, root = mirror_task(tmp_path, b"agent bytes")
    outside = tmp_path / "outside"
    outside.mkdir()
    canary = outside / "submission.csv"
    canary.write_bytes(b"canary")
    (root / "submission").rmdir()
    (root / "submission").symlink_to(outside, target_is_directory=True)
    assert not await task.mirror_submission()
    assert canary.read_bytes() == b"canary" and sorted(os.listdir(outside)) == ["submission.csv"]


@pytest.mark.asyncio
async def test_a_symlinked_submission_file_is_replaced_not_followed(tmp_path) -> None:
    task, root = mirror_task(tmp_path, b"agent bytes")
    canary = tmp_path / "canary.csv"
    canary.write_bytes(b"canary")
    (root / "submission" / "submission.csv").symlink_to(canary)
    assert await task.mirror_submission()
    assert canary.read_bytes() == b"canary"
    assert not (root / "submission" / "submission.csv").is_symlink()


@pytest.mark.asyncio
async def test_a_parent_swapped_during_the_mirror_cannot_redirect_it(tmp_path) -> None:
    task, root = mirror_task(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()

    async def swapping_read(path: str) -> bytes:
        # The agent swaps submission/ for a link to another dir while the remote read runs.
        (root / "submission").rename(root / "old-submission")
        (root / "submission").symlink_to(outside, target_is_directory=True)
        return b"agent bytes"

    task.agent_read = swapping_read
    await task.mirror_submission()
    assert os.listdir(outside) == []  # nothing written through the swapped link


# ---- #9: submission changes are detected by content, and mirrored before they are recorded


class RunBox(ScriptedBox):
    """exec of an agent command: prints the submission identity the broker asked for."""

    def __init__(self) -> None:
        super().__init__([])
        self.identity = ""

    async def exec(self, script: str, timeout: float):
        self.scripts.append(script)
        return sandbox_lifecycle.ExecResult(f"out\n{broker.MARK}{self.identity}|0 up\n", "", 0)


@pytest.mark.asyncio
async def test_a_same_size_same_second_rewrite_is_mirrored(tmp_path) -> None:
    task, root = mirror_task(tmp_path)
    reads: list[bytes] = []
    contents = iter([b"id,y\n1,0\n", b"id,y\n1,1\n", b"id,y\n1,1\n"])

    async def remote_read(path: str) -> bytes:
        reads.append(data := next(contents))
        return data

    task.agent_read = remote_read
    task.box = RunBox()
    task.box.identity = "a" * 64
    await task.run("echo 0 > submission/submission.csv", 60)
    task.box.identity = "b" * 64  # same size and mtime second, other bytes: another sha256
    await task.run("echo 1 > submission/submission.csv", 60)
    assert len(reads) == 2
    assert (root / "submission" / "submission.csv").read_bytes() == b"id,y\n1,1\n"
    assert "sha256sum" in task.box.scripts[-1] and "stat -c %s:%Y" not in task.box.scripts[-1]
    await task.run("true", 60)  # unchanged content: no read
    assert len(reads) == 2


@pytest.mark.asyncio
async def test_a_failed_mirror_is_retried_on_the_next_command(tmp_path) -> None:
    task, root = mirror_task(tmp_path)
    attempts: list[int] = []

    async def flaky_read(path: str) -> bytes:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("read failed")
        return b"id,y\n1,1\n"

    task.agent_read = flaky_read
    task.box = RunBox()
    task.box.identity = "c" * 64
    await task.run("write it", 60)
    assert not (root / "submission" / "submission.csv").exists()
    await task.run("true", 60)  # same identity: retried because the first mirror failed
    assert len(attempts) == 2
    assert (root / "submission" / "submission.csv").read_bytes() == b"id,y\n1,1\n"


# ---- #9: synchronized files are compared by content (below HASH_LIMIT)


def sync_module():
    import sandbox_sync  # the broker's copy, on sys.path (test_opensandbox_broker)

    return sandbox_sync


def test_host_manifest_sees_a_rewrite_that_keeps_size_and_mtime(tmp_path) -> None:
    ss = sync_module()
    target = tmp_path / "code" / "train.py"
    target.parent.mkdir()
    target.write_text("lr = 0.1\n")
    stamp = target.stat()
    before = ss.host_manifest(tmp_path)
    target.write_text("lr = 0.9\n")  # same size
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))  # metadata preserved
    after = ss.host_manifest(tmp_path)
    assert ss.delta(after, before) == (["code/train.py"], [])
    target.unlink()
    assert ss.delta(ss.host_manifest(tmp_path), after) == ([], ["code/train.py"])


def test_sandbox_listing_sees_a_rewrite_that_keeps_size_and_mtime(tmp_path) -> None:
    ss = sync_module()
    import subprocess

    target = tmp_path / "submission.csv"
    target.write_text("id,y\n1,0\n")
    stamp = target.stat()

    def listing() -> dict:
        script = ss.sandbox_listing_command(str(tmp_path), str(tmp_path.parent / "out"))
        subprocess.run(["bash", "-c", script.replace(ss.REMOTE_TMP, str(tmp_path.parent / "rt"))], check=True)
        raw = (tmp_path.parent / "out").read_bytes()
        sums = (tmp_path.parent / "out.sum").read_bytes()
        return ss.parse_sandbox_listing(raw, sums=sums)

    first = listing()
    target.write_text("id,y\n1,1\n")
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    second = listing()
    assert ss.delta(second, first) == (["submission.csv"], [])
    # Host and sandbox agree on an unchanged file, so nothing moves back and forth.
    assert ss.host_manifest(tmp_path)["submission.csv"] == second["submission.csv"]


# ---- #8: overlapping polls apply each broker event once


@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["poll", "finalize"])
async def test_overlapping_polls_apply_each_event_once(second: str) -> None:
    from types import SimpleNamespace

    from responses_api_agents.nooa_agent import osb_monitor

    flags: list[str] = []
    cutter = SimpleNamespace(
        flag_cheat_attempt=lambda: flags.append("cheat"), flag_infra=lambda: flags.append("infra")
    )
    monitor = osb_monitor.OsbMonitor("/unused.sock", "/runs/g/e1", SimpleNamespace(cutter=cutter))
    broker_events = [{"event": "sandbox_lost"}]
    gate = asyncio.Event()

    async def post(op: str, timeout: float) -> dict:
        after = monitor.seen
        await gate.wait()  # both requests are in flight with the same cursor
        return {"events": broker_events[after:]}

    monitor._post = post
    first = asyncio.create_task(monitor.poll())
    other = asyncio.create_task(monitor.poll() if second == "poll" else monitor.finalize(5))
    await asyncio.sleep(0.01)
    gate.set()
    await asyncio.gather(first, other)
    assert monitor.seen == 1 and flags == ["infra"]

    broker_events.append({"event": "s3_tripwire", "evidence": ["canary_token"]})
    assert await monitor.poll()
    assert monitor.seen == 2 and flags == ["infra", "cheat"]
    assert monitor.stop.is_set() and monitor.tripwire == ["canary_token"]


# ---- #13: finalize disposes of a sandbox whose create or hydration was still running


class FakeSDKSandbox:
    created: list["FakeSDKSandbox"] = []

    def __init__(self) -> None:
        self.id = f"sb-{len(FakeSDKSandbox.created)}"
        self.killed = self.closed = False
        FakeSDKSandbox.created.append(self)

    async def kill(self) -> None:
        self.killed = True

    async def close(self) -> None:
        self.closed = True

    async def renew(self, ttl) -> None:
        pass


def fake_sdk(monkeypatch, gate: asyncio.Event):
    import sys
    import types

    FakeSDKSandbox.created = []

    class Sandbox:
        @staticmethod
        async def create(*args, **kwargs):
            await gate.wait()
            return FakeSDKSandbox()

    monkeypatch.setitem(sys.modules, "opensandbox", types.SimpleNamespace(Sandbox=Sandbox))
    monkeypatch.setattr(sandbox_lifecycle, "connection_config", lambda timeout: None)
    monkeypatch.setattr(sandbox_lifecycle, "MAX_CONCURRENT_CREATES", 0)  # no cross-process slot files


def lifecycle_box(on_create=None):
    settings = sandbox_lifecycle.SandboxSettings(image="image:tag", cpu=1, memory_gib=1)
    return sandbox_lifecycle.TaskSandbox(settings, on_create=on_create)


def assert_nothing_survives(box) -> None:
    assert box._sandbox is None and box._keepalive is None
    assert all(sandbox.killed for sandbox in FakeSDKSandbox.created)


@pytest.mark.asyncio
async def test_kill_while_the_create_is_pending(monkeypatch) -> None:
    gate = asyncio.Event()
    fake_sdk(monkeypatch, gate)
    box = lifecycle_box()
    creating = asyncio.create_task(box.ensure())
    await asyncio.sleep(0.01)
    killing = asyncio.create_task(box.kill())
    await asyncio.sleep(0.01)
    gate.set()  # the provider finishes the create after finalize began
    await killing
    with pytest.raises(sandbox_lifecycle.SandboxFatal):
        await creating
    assert len(FakeSDKSandbox.created) == 1
    assert_nothing_survives(box)


@pytest.mark.asyncio
async def test_kill_while_queued_creates_nothing(monkeypatch) -> None:
    gate = asyncio.Event()
    fake_sdk(monkeypatch, gate)
    box = lifecycle_box()
    first = asyncio.create_task(box.ensure())
    await asyncio.sleep(0.01)
    queued = asyncio.create_task(box.ensure())  # waits on the create lock
    await asyncio.sleep(0.01)
    killing = asyncio.create_task(box.kill())
    gate.set()
    await killing
    for task in (first, queued):
        with pytest.raises(sandbox_lifecycle.SandboxFatal):
            await task
    assert len(FakeSDKSandbox.created) == 1
    assert_nothing_survives(box)


@pytest.mark.asyncio
async def test_kill_while_hydrating(monkeypatch) -> None:
    gate = asyncio.Event()
    gate.set()
    fake_sdk(monkeypatch, gate)
    hydrating = asyncio.Event()
    release = asyncio.Event()

    async def hydrate(box) -> None:
        hydrating.set()
        await release.wait()

    box = lifecycle_box(hydrate)
    creating = asyncio.create_task(box.ensure())
    await hydrating.wait()
    killing = asyncio.create_task(box.kill())
    await asyncio.sleep(0.01)
    release.set()
    await killing
    with pytest.raises(sandbox_lifecycle.SandboxFatal):
        await creating
    assert_nothing_survives(box)
