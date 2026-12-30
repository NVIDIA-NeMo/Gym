# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The check every worker runs before its first sample: a failing model call is sent once, with its episode."""

import json
import subprocess
from pathlib import Path

import pytest

from environment_servers.inspect.app import InspectEnvironmentServer
from environment_servers.inspect.inspect_worker import task_loading
from environment_servers.inspect.tests.conftest import requires_worker, worker_python
from environment_servers.inspect.workers import WorkerFailed
from nemo_gym.data.tasks.inspect import worker_environment


# Runs in the worker's Python: build a worker around a one-sample task and run only its start-up check.
SELF_TEST = """
import asyncio, json, sys
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_worker import __main__ as worker, hooks

class Quiet:
    def emit(self, message): pass
    def fatal(self, *args, **kwargs): pass

if sys.argv[1] == "send-once":
    worker._send_once()
task = Task(dataset=[Sample(id="a", input="x", target="y")])
settings = {"task": {"kind": "file"}, "model": "openai-api/gym/policy", "log_dir": sys.argv[2]}
server = worker.Server(Quiet(), settings, task, list(task.dataset))
hooks.install()
print(json.dumps({"failed": asyncio.run(server.self_test())}))
"""


def _self_test(tmp_path: Path, mode: str) -> str | None:
    done = subprocess.run(
        [str(worker_python()), "-c", SELF_TEST, mode, str(tmp_path / "logs")],
        env=worker_environment(home=tmp_path / "home"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])["failed"]


@requires_worker
def test_the_start_up_check_passes_once_the_sdk_default_is_turned_off(tmp_path: Path):
    assert _self_test(tmp_path, "send-once") is None


@requires_worker
def test_the_start_up_check_catches_a_client_that_sends_a_failed_request_again(tmp_path: Path):
    # Without the worker's setting the OpenAI SDK re-sends a failed request twice by itself.
    assert _self_test(tmp_path, "sdk-default") == "a failing model request was sent 3 times, not once"


def test_a_worker_that_fails_its_start_up_check_stops_the_run():
    failed = WorkerFailed(
        "check failed",
        {"type": "fatal", "code": "send_once_check_failed", "message": "sent 3 times", "fix": "use a tested version"},
    )
    finding = InspectEnvironmentServer._stop_for(failed)
    assert finding.code == "send_once_check_failed"
    assert finding.text() == "sent 3 times use a tested version"
    # A worker that only crashed fails its episode, not the run.
    assert InspectEnvironmentServer._stop_for(WorkerFailed("exited")) is None
    assert (
        InspectEnvironmentServer._stop_for(WorkerFailed("crash", {"type": "fatal", "code": "worker_crashed"})) is None
    )


def test_an_escaped_sample_id_matches_only_itself():
    ids = ["q*", "q[1]", "q1", "q?", "q2", "a[b]c*?"]
    for sample_id in ids:
        assert task_loading.matches_only_itself(sample_id, ids)
    # Unescaped, the first id is a pattern for all of them.
    assert task_loading.escape_sample_id("q*") == "q[*]"
    assert task_loading.escape_sample_id(7) == 7


def test_the_sample_hash_ignores_message_ids_and_machine_local_folders():
    class Sample:
        def __init__(self, message_id: str, image: str) -> None:
            self.dumped = {
                "id": "s1",
                "input": [{"id": message_id, "role": "user", "content": "look"}],
                "files": {"image.png": image},
                "target": "cat",
            }

        def model_dump(self, mode: str) -> dict:
            return json.loads(json.dumps(self.dumped))

    here = task_loading.sample_hash(Sample("m-1", "/home/a/cache/img/1.png"), [("cache", "/home/a/cache")])
    there = task_loading.sample_hash(Sample("m-2", "/mnt/b/cache/img/1.png"), [("cache", "/mnt/b/cache")])
    assert here == there
    # A different file, or a path outside any known folder, is a different sample.
    assert here != task_loading.sample_hash(Sample("m-1", "/home/a/cache/img/2.png"), [("cache", "/home/a/cache")])
    assert here != task_loading.sample_hash(Sample("m-1", "/home/a/cache/img/1.png"), [])


def test_a_load_failure_that_may_clear_is_told_apart_from_one_that_repeats():
    def wrapped(cause: BaseException) -> Exception:
        try:
            try:
                raise cause
            except type(cause) as inner:
                raise RuntimeError("could not build the dataset") from inner
        except RuntimeError as outer:
            return outer

    # Errors of HTTP clients that are not OSErrors, and a download cut short, by class name.
    named = [
        type(name, (Exception,), {})("x")
        for name in (
            "ReadError",
            "ConnectError",
            "RemoteProtocolError",
            "JSONDecodeError",
            "BadZipFile",
            "ServerDisconnectedError",
            "ClientPayloadError",
            "MaxRetryError",
            "ProxyError",
        )
    ]

    class LocalEntryNotFoundError(FileNotFoundError):
        """As a dataset hub raises when it cannot reach the network and has no cached copy."""

    transient = [ConnectionResetError("reset by peer"), TimeoutError("timed out"), OSError("disk")]
    for cause in (*transient, *named, LocalEntryNotFoundError("no cached copy")):
        failure = task_loading.load_failure(wrapped(cause))
        assert failure.code == "task_load_transient", cause
    for cause in (
        ModuleNotFoundError("No module named 'some_evals'"),
        TypeError("unexpected argument"),
        KeyError("x"),
        FileNotFoundError("data.csv"),
        PermissionError("data.csv"),
    ):
        failure = task_loading.load_failure(wrapped(cause))
        assert failure.code == "task_load_failed", cause


def test_only_a_load_failure_that_repeats_stops_the_run():
    def stop_for(code: str):
        return InspectEnvironmentServer._stop_for(
            WorkerFailed("load", {"type": "fatal", "code": code, "message": "m"})
        )

    assert stop_for("task_load_failed").code == "task_load_failed"
    # One dataset-hub error on one sample fails that episode, which can be tried again; the run goes on.
    assert stop_for("task_load_transient") is None


# Runs in the worker's Python: Inspect returns an error log without ever starting the sample.
EVAL_ERROR = """
import asyncio, json, sys, types
import inspect_ai
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_worker import __main__ as worker, hooks, task_loading

class Recorder:
    def __init__(self): self.messages = []
    def emit(self, message): self.messages.append(message)
    def fatal(self, *args, **kwargs): self.messages.append({"type": "fatal", "args": args})

async def error_log(*args, **kwargs):
    return [types.SimpleNamespace(status="error", error=types.SimpleNamespace(message="the scorer could not be built"))]

inspect_ai.eval_async = error_log
task = Task(dataset=[Sample(id="a", input="x", target="y")])
samples = list(task.dataset)
recorder = Recorder()
settings = {"task": {"kind": "file"}, "model": "openai-api/gym/policy", "log_dir": sys.argv[1]}
server = worker.Server(recorder, settings, task, samples)
command = {"episode": "e1", "sample_id": "a", "sample_hash": task_loading.sample_hash(samples[0], server.roots)}
asyncio.run(server._run_single(command))
print(json.dumps(recorder.messages))
"""


@requires_worker
def test_the_evals_own_error_is_reported_when_inspect_never_started_the_sample(tmp_path: Path):
    done = subprocess.run(
        [str(worker_python()), "-c", EVAL_ERROR, str(tmp_path / "logs")],
        env=worker_environment(home=tmp_path / "home"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    messages = json.loads(done.stdout.strip().splitlines()[-1])
    assert [(message["error"], message["message"]) for message in messages] == [
        ("sample_not_run", "Inspect returned without running the sample: the scorer could not be built")
    ]


def test_a_client_set_up_that_cannot_be_applied_is_reported_under_its_own_code_and_stops_the_run(monkeypatch):
    from environment_servers.inspect.app import InspectEnvironmentServer
    from environment_servers.inspect.inspect_worker import __main__ as worker_main
    from environment_servers.inspect.workers import WorkerFailed

    def moved(strict: bool) -> None:
        # What a moved provider module gives: the import inside the patch fails.
        raise ModuleNotFoundError("No module named 'inspect_ai.model._providers.openai_compatible'")

    monkeypatch.setattr(worker_main, "_send_once", lambda: None)
    monkeypatch.setattr(worker_main, "_strict_tools", moved)

    with pytest.raises(worker_main._SetupFailed) as raised:
        worker_main._set_up_clients({"strict_tools": False})

    assert raised.value.code == "strict_tools_setup_failed"
    assert "ModuleNotFoundError" in str(raised.value) and "strict_tools" in str(raised.value)
    assert "inspect_ai==" in raised.value.fix

    def no_default() -> None:
        raise RuntimeError("The installed openai SDK has no max_retries default to turn off")

    monkeypatch.setattr(worker_main, "_send_once", no_default)
    with pytest.raises(worker_main._SetupFailed) as sdk:
        worker_main._set_up_clients({})
    # What to change is the SDK, not Inspect.
    assert sdk.value.code == "send_once_check_failed" and "openai SDK" in sdk.value.fix
    # The server stops the run on it: every worker would load the task and fail the same way.
    for code in ("strict_tools_setup_failed", "metrics_setup_failed", "send_once_check_failed"):
        stop = InspectEnvironmentServer._stop_for(
            WorkerFailed("set-up", {"type": "fatal", "code": code, "message": "why"})
        )
        assert stop is not None and stop.code == code
    assert (
        InspectEnvironmentServer._stop_for(WorkerFailed("crash", {"type": "fatal", "code": "worker_crashed"})) is None
    )
