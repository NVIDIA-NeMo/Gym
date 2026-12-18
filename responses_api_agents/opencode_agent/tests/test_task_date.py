# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""With pin_task_date, task_date.mjs states the task's date where OpenCode states the sandbox clock's ("Today's date",
in the system prompt of every model call): the date of the time the system text states ("It is now <ISO 8601>"), the
same on every call, and a run the plugin did not load in fails."""

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.agents import AgentCloseSessionRequest
from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig, _task_day
from responses_api_agents.opencode_agent.legacy_app import OpenCodeLegacyAgent
from responses_api_agents.opencode_agent.runtime import (
    TASK_DATE_PLUGIN_FILE,
    TASK_DATE_PLUGIN_SOURCE,
    TASK_ENVIRONMENT_PLUGIN_FILE,
)
from responses_api_agents.opencode_agent.sandbox import runner_setup
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (
    activate,
    active_sessions,
    close_body,
    seed,
    setup,  # noqa: F401
)


ROLLOUT_PATH = "/ng-rollout/opencode-smoke-a2/v1/responses"
SYSTEM = "You work at the company. It is now 2026-09-02T09:00:00Z; read times and states from the apps. Be brief."
NOW = datetime(2026, 11, 18, 23, 59, tzinfo=timezone.utc)
# OpenCode 1.19.6's environment block, as its system prompt states it on every call (the date from the sandbox's clock).
ENVIRONMENT = (
    "Here is some useful information about the environment you are running in:\n<env>\n"
    "  Working directory: /app\n  Workspace root folder: /app\n  Is directory a git repo: no\n  Platform: linux\n"
    "  Today's date: Wed Nov 18 2026\n</env>"
)
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the OpenCode plugin")


@pytest.mark.parametrize(
    "system,day",
    [
        (SYSTEM, "Wed Sep 02 2026"),
        # The task's own day at the time's offset (UTC is already Mar 15, and still Dec 31).
        ("It is now 2026-03-14T23:30:00-05:00; read times", "Sat Mar 14 2026"),
        ("It is now 2027-01-01T00:00:00+14:00; read times", "Fri Jan 01 2027"),
        ("It is now 2026-09-02.", "Wed Sep 02 2026"),
        # No time stated, or none that parses: the activation's start.
        ("You work at the company.", "Wed Nov 18 2026"),
        ("It is now mid-morning; read times", "Wed Nov 18 2026"),
        ("It is now 2026-13-45T09:00:00Z; read times", "Wed Nov 18 2026"),
    ],
)
def test_the_day_is_the_one_the_system_text_states(system, day):
    assert _task_day(system, NOW) == day


@needs_node
def test_the_day_is_stated_as_opencode_states_a_date():
    times = ["2026-09-02T09:00:00Z", "2024-02-29T12:00:00Z", "2031-12-07T00:00:00Z", "2026-01-05T23:59:59Z"]
    script = f"for (const time of {json.dumps(times)}) console.log(new Date(time).toDateString());"
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True, timeout=60, env={**os.environ, "TZ": "UTC"}
    )
    assert [_task_day(f"It is now {time};", NOW) for time in times] == result.stdout.splitlines()


def load_staged_task_date(sandbox, receipt: str | None = "ready\n") -> None:
    """Have the fake OpenCode load the task_date.mjs staged in its launch directory, as OpenCode loads the plugins its
    configuration names: the plugin leaves ``receipt`` (None: none, as a plugin that failed to load)."""
    wait_exit = sandbox.wait_exit

    async def exit_after_loading():
        code = await wait_exit()
        if receipt is not None and f"{sandbox.directory}/{TASK_DATE_PLUGIN_FILE}" in sandbox.files:
            sandbox.files[f"{sandbox.directory}/task-date.ready"] = receipt
        return code

    sandbox.wait_exit = exit_after_loading


def _activate(agent, system: str = SYSTEM):
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        body = {"input": [{"role": "system", "content": system}, {"role": "user", "content": "task"}]}
        result = client.post(ROLLOUT_PATH, json=body)
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
    return result


def test_the_plugin_and_the_task_date_are_staged_and_loaded(setup):
    agent, sandbox = setup
    agent.config.pin_task_date = True
    load_staged_task_date(sandbox)
    result = _activate(agent)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "completed"
    directory = sandbox.directory
    assert sandbox.files[f"{directory}/{TASK_DATE_PLUGIN_FILE}"] == TASK_DATE_PLUGIN_SOURCE.read_text()
    assert json.loads(sandbox.files[f"{directory}/task-date.json"]) == {"day": "Wed Sep 02 2026"}
    plugins = json.loads(sandbox.params()["env"]["OPENCODE_CONFIG_CONTENT"])["plugin"]
    # Beside the plugin and its day, right after the task environment's.
    environment = plugins.index((Path(directory) / TASK_ENVIRONMENT_PLUGIN_FILE).as_uri())
    assert plugins[environment + 1] == (Path(directory) / TASK_DATE_PLUGIN_FILE).as_uri()


def test_a_task_that_states_no_time_gets_the_activations_date(setup):
    agent, sandbox = setup
    agent.config.pin_task_date = True
    load_staged_task_date(sandbox)
    before = _task_day("", datetime.now(timezone.utc))
    assert _activate(agent, system="You work at the company.").status_code == 200
    after = _task_day("", datetime.now(timezone.utc))
    assert json.loads(sandbox.files[f"{sandbox.directory}/task-date.json"])["day"] in {before, after}


def test_without_the_pin_nothing_is_staged_and_no_receipt_is_needed(setup):
    agent, sandbox = setup
    result = _activate(agent)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "completed"
    assert not any(
        path.endswith((TASK_DATE_PLUGIN_FILE, "task-date.json", "task-date.ready")) for path in sandbox.files
    )
    plugins = json.loads(sandbox.params()["env"]["OPENCODE_CONFIG_CONTENT"])["plugin"]
    assert not any(plugin.endswith(TASK_DATE_PLUGIN_FILE) for plugin in plugins)


@pytest.mark.parametrize("receipt", [None, "", "partial", "ready"])
async def test_a_run_whose_task_date_did_not_load_fails(setup, receipt):
    agent, sandbox = setup
    agent.config.pin_task_date = True
    load_staged_task_date(sandbox, receipt)
    request, session_id, task = await activate(agent, sandbox)
    state = active_sessions(agent)[session_id]
    with pytest.raises(RuntimeError, match="OpenCode's task date was not confirmed: task_date.mjs did not load"):
        await task
    assert state.session.artifacts is None
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


def test_each_launch_needs_receipts_of_its_own(tmp_path):
    # A receipt an earlier launch left in the directory never confirms this one's plugins.
    for receipt in ("task-environment.ready", "task-date.ready"):
        (tmp_path / receipt).write_text("ready\n")
    setup = runner_setup(str(tmp_path), [str(tmp_path / "data")])
    subprocess.run(["bash", "-c", setup], check=True, timeout=60, env={**os.environ, "HOME": str(tmp_path)})
    assert not (tmp_path / "task-environment.ready").exists()
    assert not (tmp_path / "task-date.ready").exists()


def test_the_setting_refuses_opencode_2():
    with pytest.raises(ValidationError, match="pin_task_date works only in OpenCode 1 agent sessions"):
        OpenCodeAgentConfig(
            name="opencode",
            host="localhost",
            port=8001,
            entrypoint="app.py",
            opencode_version="2.3.2",
            pin_task_date=True,
        )


def test_a_local_run_refuses_the_setting(setup):
    agent, sandbox = setup
    agent.config.pin_task_date = True
    agent = OpenCodeLegacyAgent(config=agent.config, server_client=agent.server_client)
    detail = "OpenCode states the task's date only in agent sessions. Set pin_task_date=false to run locally."
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/responses", json={"input": "task"})
        assert (response.status_code, response.json()["detail"]) == (422, detail)
        run = client.post("/run", json={"responses_create_params": {"input": "task"}})
        assert (run.status_code, run.json()["detail"]) == (422, detail)
    agent.server_client.post.assert_not_called()
    sandbox.exec.assert_not_awaited()


def _transform(tmp_path: Path, day: object, calls: list[list[str]]) -> list[list[str]]:
    """Load task_date.mjs as OpenCode does and pass each call's system texts through its transform hook."""
    shutil.copy(TASK_DATE_PLUGIN_SOURCE, tmp_path / TASK_DATE_PLUGIN_FILE)
    (tmp_path / "task-date.json").write_text(json.dumps({"day": day}))
    script = tmp_path / "check.mjs"
    script.write_text(
        f'import {{ TaskDate }} from "./{TASK_DATE_PLUGIN_FILE}";\n'
        "const hooks = await TaskDate({});\n"
        f"for (const system of {json.dumps(calls)}) {{\n"
        "  const output = { system: [...system] };\n"
        "  await hooks['experimental.chat.system.transform']({}, output);\n"
        "  console.log(JSON.stringify(output.system));\n"
        "}\n"
    )
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True, timeout=60)
    return [json.loads(line) for line in result.stdout.splitlines()]


@needs_node
def test_the_plugin_states_the_task_date_on_every_call(tmp_path):
    other = "You work at the company. It is now 2026-09-02T09:00:00Z; read times and states from the apps."
    crossed = ENVIRONMENT.replace("Wed Nov 18 2026", "Thu Nov 19 2026")
    calls = _transform(tmp_path, "Wed Sep 02 2026", [[f"{ENVIRONMENT}\n{other}"], [f"{crossed}\n{other}"]])
    pinned = ENVIRONMENT.replace("Wed Nov 18 2026", "Wed Sep 02 2026")
    # The same prompt on both calls, though the sandbox's clock crossed midnight between them; other text unchanged.
    assert calls == [[f"{pinned}\n{other}"], [f"{pinned}\n{other}"]]
    assert (tmp_path / "task-date.ready").read_text() == "ready\n"


@needs_node
def test_the_plugin_states_the_task_date_in_the_new_day_notice(tmp_path):
    [system] = _transform(tmp_path, "Wed Sep 02 2026", [["Today's date is now: Thu Nov 19 2026. Carry on."]])
    assert system == ["Today's date is now: Wed Sep 02 2026. Carry on."]


@needs_node
@pytest.mark.parametrize("day", ["2026-09-02", "wed sep 02 2026", None, 20260902])
def test_the_plugin_refuses_to_load_with_a_bad_day(tmp_path, day):
    shutil.copy(TASK_DATE_PLUGIN_SOURCE, tmp_path / TASK_DATE_PLUGIN_FILE)
    (tmp_path / "task-date.json").write_text(json.dumps({"day": day}))
    script = tmp_path / "load.mjs"
    script.write_text(f'import {{ TaskDate }} from "./{TASK_DATE_PLUGIN_FILE}";\nawait TaskDate({{}});\n')
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "task-date.json must hold day" in result.stderr
    # No receipt: the adapter fails a run whose date was not stated.
    assert not (tmp_path / "task-date.ready").exists()
