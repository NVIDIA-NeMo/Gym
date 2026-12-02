# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Where the sandbox may write ``timeoutSeconds`` in ``openclaw.json``.

OpenClaw validates ``agents.list`` entries with a strict schema, so an unknown
``timeoutSeconds`` there fails the whole document and the agent never starts.
Only the provider and ``agents.defaults`` accept it, and ``agents.defaults``
already applies to every list entry that does not override it.

These run the config script the sandbox wrapper carries and assert on the JSON
it produces, so they fail if either write moves back onto a list entry.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from responses_api_agents.pinchbench.tests.test_app import make_agent


_SEEDED_AGENT_ID = "bench-seeded"
_BAKED_PATCH = Path(__file__).resolve().parents[1] / "setup_scripts" / "nvidia-pinchbench.patch"
_CEILING_WRITE = 'agents_cfg.setdefault("defaults", {})["timeoutSeconds"]'


def _generate_openclaw_config(tmp_path: Path, **agent_kwargs) -> dict:
    agent = make_agent(**agent_kwargs)
    script = (
        agent._write_direct_exec_wrapper(tmp_path)
        .read_text()
        .split("python3 - <<'PYCFG'\n", 1)[1]
        .split("\nPYCFG", 1)[0]
    )

    work_base = tmp_path / "sandbox"
    config_path = work_base / "home" / ".openclaw" / "openclaw.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps({"agents": {"list": [{"id": _SEEDED_AGENT_ID, "model": "custom/seeded"}]}}))

    subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, **agent._task_env("task_x"), "PINCHBENCH_WORK_BASE": str(work_base)},
        check=True,
    )
    return json.loads(config_path.read_text())


@pytest.mark.parametrize(("overrides", "replay"), [({}, False), ({"strip_reasoning": False}, True)])
def test_inline_reasoning_replay(tmp_path, overrides, replay):
    config = _generate_openclaw_config(tmp_path, **overrides)
    model = config["models"]["providers"]["custom"]["models"][0]
    assert model["reasoning"] is replay
    assert model["compat"].get("requiresReasoningContentOnAssistantMessages", False) is replay


def _seeded_agent(config: dict) -> dict:
    return next(entry for entry in config["agents"]["list"] if entry["id"] == _SEEDED_AGENT_ID)


def test_agents_list_entries_never_carry_a_timeout(tmp_path):
    config = _generate_openclaw_config(tmp_path, openclaw_provider_timeout_seconds=14400)

    assert "timeoutSeconds" not in _seeded_agent(config)


def test_the_watchdog_lands_on_the_provider(tmp_path):
    config = _generate_openclaw_config(tmp_path, openclaw_provider_timeout_seconds=300)

    assert config["models"]["providers"]["custom"]["timeoutSeconds"] == 300


def test_the_ceiling_lands_on_agent_defaults(tmp_path):
    config = _generate_openclaw_config(tmp_path, openclaw_agent_timeout_seconds=86400)

    assert config["agents"]["defaults"]["timeoutSeconds"] == 86400


def test_the_watchdog_does_not_move_the_ceiling(tmp_path):
    config = _generate_openclaw_config(tmp_path, openclaw_provider_timeout_seconds=300)

    assert "timeoutSeconds" not in config["agents"]["defaults"]


def test_the_ceiling_does_not_move_the_watchdog(tmp_path):
    config = _generate_openclaw_config(tmp_path, openclaw_agent_timeout_seconds=86400)

    assert "timeoutSeconds" not in config["models"]["providers"]["custom"]


def test_no_timeout_is_written_when_it_is_unset(tmp_path):
    config = _generate_openclaw_config(tmp_path)

    assert "timeoutSeconds" not in _seeded_agent(config)
    assert "timeoutSeconds" not in config["agents"]["defaults"]
    assert "timeoutSeconds" not in config["models"]["providers"]["custom"]


def test_the_baked_patch_only_sets_the_ceiling_from_its_own_knob():
    """The patch runs at image build, so it has no in-repo runtime to exercise.

    Driving the ceiling off the provider knob clamps OpenClaw's gateway run
    timeout to the 120s provider default, cutting long tasks short and grading
    the partial work as a failure.
    """
    added = [line[1:] for line in _BAKED_PATCH.read_text().splitlines() if line.startswith("+")]
    ceiling_write = next(index for index, line in enumerate(added) if _CEILING_WRITE in line)

    assert added[ceiling_write - 1].strip() == "if agent_timeout_override:"


def test_the_judge_timeout_reaches_the_sandbox():
    env = make_agent(openclaw_judge_timeout_seconds=600)._task_env("task_x")

    assert env["PINCHBENCH_JUDGE_TIMEOUT_SECONDS"] == "600"


def test_the_judge_timeout_is_absent_when_unset():
    env = make_agent()._task_env("task_x")

    assert "PINCHBENCH_JUDGE_TIMEOUT_SECONDS" not in env


def test_provider_headers_reach_the_openclaw_provider(tmp_path):
    headers = {"X-Inference-Priority": "batch", "X-Custom-Route": "pinchbench"}
    agent = make_agent(provider_headers=headers)

    assert json.loads(agent._task_env("task_x")["PINCHBENCH_PROVIDER_HEADERS"]) == headers

    config = _generate_openclaw_config(tmp_path, provider_headers=headers)
    assert config["models"]["providers"]["custom"]["headers"] == headers


def test_provider_headers_are_absent_when_unset(tmp_path):
    env = make_agent()._task_env("task_x")
    config = _generate_openclaw_config(tmp_path)

    assert "PINCHBENCH_PROVIDER_HEADERS" not in env
    assert "headers" not in config["models"]["providers"]["custom"]


def test_the_baked_patch_reads_the_judge_timeout_from_the_environment():
    """lib_grading hardcodes DEFAULT_JUDGE_TIMEOUT_SECONDS, so the patch must
    make it configurable; the judge runs a full OpenClaw session and its
    timeout is otherwise unreachable from the benchmark config."""
    added = [line[1:] for line in _BAKED_PATCH.read_text().splitlines() if line.startswith("+")]

    assert any("PINCHBENCH_JUDGE_TIMEOUT_SECONDS" in line for line in added)
