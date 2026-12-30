# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenCode's grep and glob searches stop at ``search_timeout_seconds``; the model's own rg does not."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from responses_api_agents.opencode_agent import app
from responses_api_agents.opencode_agent.observability import opencode_tool_outcome
from responses_api_agents.opencode_agent.tests.test_sandbox_extensions import (
    episode,
    intercept,
    launch_config,
    positional,
    record,
    result,
)
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import setup  # noqa: F401


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the script runs in Linux sandboxes")
STOPPED = "Search stopped after 1 seconds without finishing. Search a smaller directory.\n"


@pytest.fixture
def rg(tmp_path):
    """Install the limited rg with the seed's own command over a sandbox rg with the given body; returns its environment."""

    def install(body: str, *, seconds: int = 1, cached: bool = False) -> dict[str, str]:
        limited, cache = tmp_path / "limited-ripgrep", tmp_path / "cache"
        real = (cache / "opencode/bin" if cached else tmp_path / "image bin") / "rg"
        real.parent.mkdir(parents=True)
        real.write_text(f"#!/usr/bin/env bash\n{body}\n")
        real.chmod(0o755)
        # A PATH without the test host's own rg.
        tools = tmp_path / "tools"
        tools.mkdir()
        for name in ("bash", "env", "cat", "cp", "chmod", "mkdir", "mkfifo", "rm", "setsid", "sleep", "head"):
            (tools / name).symlink_to(shutil.which(name))
        env = {"HOME": str(tmp_path), "XDG_CACHE_HOME": str(cache), "PATH": f"{real.parent}:{tools}"}
        if cached:
            env["PATH"] = str(tools)
        arguments = [app._LIMITED_RIPGREP_SOURCE, limited, str(seconds), cache / "opencode/bin/rg"]
        subprocess.run(["bash", "-c", app._INSTALL_LIMITED_RIPGREP, "sh", *arguments], env=env, check=True)
        return env | {"PATH": f"{limited}:{env['PATH']}"}

    return install


def search(env, *args, **options):
    # Resolved as OpenCode does it: the first rg on its PATH.
    executable = shutil.which("rg", path=env["PATH"])
    assert "limited-ripgrep" in executable
    return subprocess.run([executable, *args], env=env, capture_output=True, text=True, timeout=20, **options)


@pytest.mark.parametrize("cached", [False, True], ids=["on PATH", "in OpenCode's cache"])
@pytest.mark.parametrize("status", [0, 1, 2])
def test_a_search_that_ends_in_time_is_unchanged(rg, status, cached):
    env = rg(f"""printf '%s\\n' "$@"; cat; echo unreadable >&2; exit {status}""", cached=cached)
    done = search(env, "--glob", "a b", "", input="stdin\n")
    assert (done.returncode, done.stdout, done.stderr) == (status, "--glob\na b\n\nstdin\n", "unreadable\n")


def test_a_large_result_arrives_whole(rg):
    done = search(rg("head -c 5000000 /dev/zero", seconds=15))
    assert done.returncode == 0 and len(done.stdout) == 5_000_000


def test_output_written_after_rg_ends_still_arrives(rg):
    done = search(rg("{ sleep 0.3; echo late; } & echo early; exit 1", seconds=15))
    assert (done.returncode, done.stdout, done.stderr) == (1, "early\nlate\n", "")


@pytest.mark.parametrize(
    "body",
    [
        "echo first; exec sleep 60",
        # A search stuck in the kernel survives SIGKILL and keeps its output open, as this child does.
        "setsid sleep 5 & sleep 60",
        # rg itself has ended, but a process it started still holds the output.
        "sleep 5 &",
    ],
    ids=["slow", "unkillable", "left behind"],
)
def test_a_search_past_the_limit_is_stopped_and_says_so(rg, body, tmp_path):
    started = time.monotonic()
    done = search(rg(body))
    # Not 1 or 2, which OpenCode reads as an answer.
    assert (done.returncode, done.stderr) == (124, STOPPED)
    assert time.monotonic() - started < 4
    assert sorted(path.name for path in (tmp_path / "limited-ripgrep").iterdir()) == ["rg", "seconds"]


def test_stopping_the_limited_rg_stops_the_search(rg, tmp_path):
    env = rg(f'echo "$$" >"{tmp_path}/pid"; echo started; exec sleep 60', seconds=30)
    process = subprocess.Popen(
        ["rg"], env=env, stdout=subprocess.PIPE, text=True, executable=shutil.which("rg", path=env["PATH"])
    )
    assert process.stdout.readline() == "started\n"
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=5) == 143
    pid = int((tmp_path / "pid").read_text())
    for _ in range(50):
        stat = Path(f"/proc/{pid}/stat")
        if not stat.exists() or stat.read_text().rpartition(")")[2].split()[0] == "Z":
            break
        time.sleep(0.1)
    else:
        pytest.fail("the search outlived its limited rg")


async def test_a_session_runs_opencode_with_the_limited_rg(setup):
    agent, sandbox = setup
    agent.config.search_timeout_seconds = 45
    events = record(sandbox)
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    install = next(event for event in events if app._INSTALL_LIMITED_RIPGREP in event)
    limited = f"{sandbox.directory}/limited-ripgrep"
    assert positional(install) == [
        f"{sandbox.directory}/limited_ripgrep.sh",
        limited,
        "45",
        f"{sandbox.directory}/cache/opencode/bin/rg",
    ]
    assert launch_config(sandbox)[0]["setup"].endswith(f"PATH={limited}:$PATH\n")


async def test_without_the_option_a_session_runs_as_if_it_did_not_exist(setup):
    """The shipped config, which the benchmarks inherit, leaves the option unset."""
    shipped = yaml.safe_load(Path(app.__file__).with_name("configs").joinpath("opencode_agent.yaml").read_text())
    assert shipped["opencode_agent"]["responses_api_agents"]["opencode_agent"]["search_timeout_seconds"] is None
    agent, sandbox = setup
    assert agent.config.search_timeout_seconds is None
    agent.config.sandbox_path_prefix = ["/tools/bin"]
    events = record(sandbox)
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    assert not any("limited" in event for event in events)
    assert launch_config(sandbox)[0]["setup"].endswith("PATH=/tools/bin:$PATH\n")


async def test_the_limit_never_hides_an_rg_that_opencode_would_download(setup, caplog):
    """An rg on PATH with nothing to run would keep OpenCode from downloading one, so every search would fail."""
    agent, sandbox = setup
    agent.config.sandbox_ripgrep_download = True
    agent.config.search_timeout_seconds = 120

    async def no_rg(command, **_):
        return result(app._RIPGREP_MISSING)

    intercept(sandbox, app._INSTALL_LIMITED_RIPGREP, no_rg)
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    assert "search_timeout_seconds does not apply" in caplog.text


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the OpenCode plugin")
@pytest.mark.parametrize("limited", [True, False])
def test_the_model_shell_keeps_the_sandbox_path(tmp_path, limited):
    shutil.copyfile(app.TASK_ENVIRONMENT_PLUGIN_SOURCE, tmp_path / "task_environment.mjs")
    directories = {
        key: "/task" for key in ("HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME")
    }
    (tmp_path / "task-env.json").write_text(json.dumps(directories))
    (tmp_path / "probe.mjs").write_text(
        'import { TaskEnvironment } from "./task_environment.mjs";\n'
        "const output = {env: {}};\n"
        'await (await TaskEnvironment())["shell.env"]({}, output);\n'
        "console.log(JSON.stringify(output.env));\n"
    )
    path = "/tools:/usr/bin:/bin"
    env = os.environ | {"PATH": f"/session/limited-ripgrep:{path}" if limited else path}
    run = subprocess.run(
        [shutil.which("node"), str(tmp_path / "probe.mjs")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    assert json.loads(run.stdout) == directories | ({"PATH": path} if limited else {})


@pytest.mark.parametrize("tool", ["grep", "glob"])
def test_a_stopped_search_is_recorded_as_a_tool_timeout(tool):
    outcome = opencode_tool_outcome(tool, {"status": "error", "error": STOPPED.strip()})
    assert (outcome.status, outcome.error_type, outcome.output) == ("timeout", "tool_timeout", STOPPED.strip())
    other = opencode_tool_outcome(tool, {"status": "error", "error": "No such directory"})
    assert (other.status, other.error_type) == ("failed", "tool_error")
    # The same words in what a search found are only text.
    assert opencode_tool_outcome(tool, {"status": "completed", "output": STOPPED}).status == "completed"
