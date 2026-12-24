# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A model role that holds several models is checked model by model before the first model call."""

import json
import subprocess
from pathlib import Path

from environment_servers.inspect.inspect_worker import precheck
from environment_servers.inspect.tests.conftest import requires_worker, worker_python


# A task whose ``grader`` role is whatever the task argument names, and a model provider of the file's own, whose
# requests Gym does not route. No model is called: the roles only have to resolve to model objects.
ROLE_FROM_AN_ARGUMENT = """
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelAPI, modelapi


@modelapi(name="elsewhere")
class Elsewhere(ModelAPI):
    async def generate(self, input, tools, tool_choice, config):
        raise RuntimeError("no model is called")


@task
def graded(grader: str | list[str] = "mockllm/model") -> Task:
    return Task(dataset=[Sample(input="1 + 1", target="2")], model_roles={"grader": grader})
"""

CHECKS_EACH_CASE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from inspect_worker.__main__ import _load_checked

class Seen:
    findings = None
    def stopped(self, findings):
        self.findings = [[finding.code, finding.message] for finding in findings]
    def __getattr__(self, name):
        return lambda *args, **kwargs: None

found = {}
for label, case in json.loads(sys.argv[3]).items():
    seen = Seen()
    spec = {"kind": "file", "file": sys.argv[2], "name": "graded", "task_args": {"grader": case["grader"]}}
    settings = {"task": spec, "worker_location": "host", "trusted": True, "has_judge_model_server": True}
    loaded = _load_checked(seen, {**settings, "mapped_roles": case.get("mapped_roles", [])})
    if loaded is None:
        found[label] = {"stops": seen.findings}
    else:
        found[label] = {"roles": loaded[2]["model_roles"], "notices": [notice.code for notice in loaded[3]]}
print(json.dumps(found))
"""


@requires_worker
def test_every_model_of_a_role_that_holds_several_is_checked_for_routing(tmp_path: Path):
    task_file = tmp_path / "tasks.py"
    task_file.write_text(ROLE_FROM_AN_ARGUMENT)
    cases = {
        "several, one not routed": {"grader": ["mockllm/model", "elsewhere/judge"]},
        "several, none routed": {"grader": ["elsewhere/first", "elsewhere/second"]},
        "several, all routed": {"grader": ["mockllm/first", "mockllm/second"]},
        "several, one not routed, role mapped": {
            "grader": ["mockllm/model", "elsewhere/judge"],
            "mapped_roles": ["grader"],
        },
        "one, not routed": {"grader": "elsewhere/judge"},
        "one, routed": {"grader": "mockllm/model"},
    }

    done = subprocess.run(
        [
            str(worker_python()),
            "-c",
            CHECKS_EACH_CASE,
            str(Path(__file__).parents[1]),
            str(task_file),
            json.dumps(cases),
        ],
        capture_output=True,
        cwd=tmp_path,
        timeout=300,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")[-2000:]
    found = json.loads(done.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
    # One model outside Gym's routing stops the run, and the stop names that model only.
    [[code, message]] = found["several, one not routed"]["stops"]
    assert code == "model_not_routed" and "'elsewhere/judge'" in message and "mockllm" not in message
    [[code, message]] = found["several, none routed"]["stops"]
    assert code == "model_not_routed" and "'elsewhere/first', 'elsewhere/second'" in message
    # Every model routed: the run goes on with the notice a single model gets, and the role keeps each name.
    assert found["several, all routed"] == {
        "roles": {"grader": ["mockllm/first", "mockllm/second"]},
        "notices": ["eval_names_judge"],
    }
    # A role the run maps to a Model Server is not checked, whatever the task set it to.
    assert found["several, one not routed, role mapped"]["notices"] == []
    # A role with one model is checked as before.
    [[code, message]] = found["one, not routed"]["stops"]
    assert code == "model_not_routed" and "'elsewhere/judge'" in message
    assert found["one, routed"] == {"roles": {"grader": "mockllm/model"}, "notices": ["eval_names_judge"]}


def test_a_role_with_several_routed_models_needs_a_judge_model_server_as_a_role_with_one_does():
    facts = {"name": "graded", "model_roles": {"grader": ["mockllm/first", "mockllm/second"]}}

    stops, notices = precheck.check_task({}, facts, mapped_roles=[], has_judge_model_server=False)

    assert [stop.code for stop in stops] == ["model_not_routed"] and notices == []
    assert "'grader' (mockllm/first, mockllm/second)" in stops[0].message
