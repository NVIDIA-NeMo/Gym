# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A single-turn episode whose ``test.sh`` wrote a valid reward returns the verifier's grading record.

The Harbor environment server runs the task's own verifier, so it records the grade the way the shared verify path
records a resources server's: one completed verifier invocation whose grading record names this server, carries the
score and binds the graded response and score as the saved row holds them.
"""

import json

import pytest

from environment_servers.harbor.app import HarborEpisodeRequest
from environment_servers.harbor.tests.conftest import (
    IMAGE_CONFIGS,
    SEPARATE_IN_TASK_IMAGE_TOML,
    TASK_TOML,
    AgentSandbox,
    FakeCompose,
    FakeSandbox,
    agent_response,
    episode,
    make_server,
    run_episode,
)
from nemo_gym.data.tasks.harbor import load_task
from nemo_gym.sandbox import SandboxExecResult
from nemo_gym.trajectory import grading_result_binding
from tests.unit_tests.eval.recovery.test_harbor_verifier_record_coverage import (
    _check_cut_answer_recorded,
    _collect_episode,
)


async def _graded(tmp_path, monkeypatch, sandbox, **kwargs):
    server, task, _, _ = make_server(tmp_path, monkeypatch, sandbox, **kwargs)
    response = await run_episode(server, task)
    assert response.failure is None
    return server, response


@pytest.mark.parametrize(
    ("files", "exit_code", "reward"),
    [
        ({"reward.txt": "1\n"}, 0, 1.0),
        ({"reward.txt": "0\n"}, 1, 0.0),
        ({"reward.json": json.dumps({"a": 0.75, "b": 0.25})}, 0, 1.0),
    ],
)
async def test_a_graded_episode_records_the_grade_bound_to_the_saved_row(
    tmp_path, monkeypatch, files, exit_code, reward
):
    sandbox = FakeSandbox(
        verifier_files=files, test_result=SandboxExecResult(stdout="", stderr="", return_code=exit_code)
    )
    server, response = await _graded(tmp_path, monkeypatch, sandbox)
    result = response.result
    assert result.reward == reward and result.failure_kind is None and result.verifier_return_code == exit_code
    (invocation,) = result.ng_verifier_invocations
    assert invocation.status == "completed" and invocation.failure_kind is None and invocation.model_calls == []
    record = invocation.grading_record
    assert record.verifier == server.config.name and record.score == reward and record.verdict == "scored"
    # The binding is the one rollout collection computes from the row it saves (``_ng_collected_grading_binding``):
    # the result's JSON form on the wire, reward components included.
    saved = response.model_dump(mode="json")["result"]
    assert record.result_binding_sha256 == grading_result_binding(saved)
    assert saved["ng_verifier_invocations"][0]["grading_record"]["result_binding_sha256"] == grading_result_binding(
        saved
    )


@pytest.mark.parametrize(
    ("sandbox", "kind"),
    [
        # test.sh wrote no reward, or one that is not a number: a measured 0 with a failure kind, no grade.
        (
            FakeSandbox(
                verifier_files={"test-stdout.txt": "pytest exploded"},
                test_result=SandboxExecResult(stdout="", stderr="", return_code=1),
            ),
            "harbor:missing_reward",
        ),
        (FakeSandbox(verifier_files={"reward.txt": "maybe"}), "harbor:invalid_reward"),
        # The verifier wrapper did not run to its end: the sample is masked.
        (
            FakeSandbox(
                verifier_files={},
                test_result=SandboxExecResult(stdout="", stderr="", return_code=127),
                wrapper_ran=False,
            ),
            None,
        ),
    ],
)
async def test_an_episode_test_sh_did_not_grade_records_no_grade(tmp_path, monkeypatch, sandbox, kind):
    _, response = await _graded(tmp_path, monkeypatch, sandbox)
    result = response.result
    assert result.reward == 0.0
    assert result.mask_sample if kind is None else result.failure_kind == kind
    assert result.ng_verifier_invocations == []
    assert "ng_verifier_invocations" not in response.model_dump(mode="json")["result"]


@pytest.mark.parametrize("table", ["verifier.env", "environment.env"])
async def test_a_verifier_handed_a_host_or_secret_value_records_no_grade(tmp_path, monkeypatch, table):
    # A judge's API key reaches test.sh through a template, in its own table or one its sandbox inherits: the
    # server cannot see whether it asked a model.
    toml = TASK_TOML + f'\n[{table}]\nJUDGE_API_KEY = "${{JUDGE_API_KEY:-unset}}"\n'
    _, response = await _graded(tmp_path, monkeypatch, FakeSandbox(), toml=toml)
    assert response.result.reward == 1.0 and response.result.ng_verifier_invocations == []
    # A literal value is the task's own and hands the verifier nothing from outside.
    toml = TASK_TOML + '\n[verifier.env]\nCHECK = "strict"\n'
    _, response = await _graded(tmp_path / "literal", monkeypatch, FakeSandbox(), toml=toml)
    (invocation,) = response.result.ng_verifier_invocations
    assert invocation.grading_record.score == 1.0


@pytest.mark.parametrize(
    ("table", "value", "recorded"),
    [
        ("verifier.environment.env", "${JUDGE_API_KEY:-unset}", False),
        ("verifier.environment.env", "strict", True),
        # The agent's own table never reaches a verifier sandbox built from its own image.
        ("environment.env", "${JUDGE_API_KEY:-unset}", True),
    ],
)
async def test_a_separate_verifier_records_no_grade_for_a_template_in_its_environment(
    tmp_path, monkeypatch, table, value, recorded
):
    toml = SEPARATE_IN_TASK_IMAGE_TOML + '\n[verifier.environment]\ndocker_image = "org/verifier:1"\n'
    toml += f'\n[{table}]\nJUDGE_API_KEY = "{value}"\n'
    server, task, _, _ = make_server(tmp_path, monkeypatch, AgentSandbox(), toml=toml)

    async def create_verifier(task, *, episode_key=None):
        server._sandboxes[f"{episode_key}/verifier"] = verifier = FakeSandbox()
        return verifier

    monkeypatch.setattr(server, "_create_verifier_sandbox", create_verifier)
    result = (await run_episode(server, task)).result
    assert result.verifier_mode == "separate" and result.reward == 1.0
    assert len(result.ng_verifier_invocations) == int(recorded)


@pytest.mark.parametrize(
    ("environment", "recorded"),
    [
        ("JUDGE_SOURCE: ${SAMPLE_INPUT}", False),
        ("JUDGE_API_KEY:", False),
        ("CHECK: strict", True),
        # Gym's infrastructure set, as Harbor's terminal-bench mapper writes it: not a host value.
        ("TEST_DIR: ${TEST_DIR}", True),
    ],
)
@pytest.mark.parametrize("separate", [False, True])
async def test_a_shared_verifier_records_no_grade_when_compose_hands_main_a_host_value(
    tmp_path, monkeypatch, environment, recorded, separate
):
    # A shared verifier's test.sh inherits the main service's environment; a separate one starts without it.
    environment_dir = tmp_path / "datasets" / "ds" / "hello" / "environment"
    environment_dir.mkdir(parents=True)
    (environment_dir / "docker-compose.yaml").write_text(
        f"services:\n  main:\n    environment:\n      {environment}\n"
    )
    separate_toml = SEPARATE_IN_TASK_IMAGE_TOML + '\n[verifier.environment]\ndocker_image = "org/verifier:1"\n'
    toml = separate_toml if separate else TASK_TOML
    server, task, _, _ = make_server(tmp_path, monkeypatch, AgentSandbox() if separate else FakeSandbox(), toml=toml)
    assert task.needs_compose
    # The group's start is not under test: the agent runs in the fake sandbox.
    monkeypatch.setattr(server, "_uses_compose", lambda task: False)

    async def create_verifier(task, *, episode_key=None):
        server._sandboxes[f"{episode_key}/verifier"] = verifier = FakeSandbox()
        return verifier

    monkeypatch.setattr(server, "_create_verifier_sandbox", create_verifier)
    result = (await run_episode(server, task)).result
    assert result.verifier_mode == ("separate" if separate else "shared") and result.reward == 1.0
    assert len(result.ng_verifier_invocations) == int(recorded or separate)


@pytest.mark.parametrize(
    ("judge", "host_value"),
    [
        ("environment:\n      KEY: ${JUDGE_KEY}", True),
        ("command: [serve, --key, '${JUDGE_KEY}']", True),
        ("command: [serve, --key, literal]", False),
    ],
)
# The provider that runs Compose groups, with its shipped setup (no environment, no commands), and Docker.
@pytest.mark.parametrize("provider", [{"opensandbox": {"setup": {"commands": [], "env": {}}}}, {"docker": {}}])
@pytest.mark.parametrize("separate", [False, True])
async def test_a_shared_verifier_records_no_grade_when_a_sidecar_it_can_call_holds_a_host_value(
    tmp_path, monkeypatch, judge, host_value, provider, separate
):
    # test.sh can call a judge sidecar by service name; main itself stays literal.
    monkeypatch.setattr("environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": provider})
    environment_dir = tmp_path / "datasets" / "ds" / "hello" / "environment"
    environment_dir.mkdir(parents=True)
    (environment_dir / "docker-compose.yaml").write_text(
        f"services:\n  main:\n    environment:\n      CHECK: strict\n  judge:\n    image: org/judge:1\n    {judge}\n"
    )
    separate_toml = SEPARATE_IN_TASK_IMAGE_TOML + '\n[verifier.environment]\ndocker_image = "org/verifier:1"\n'
    toml = separate_toml if separate else TASK_TOML
    server, task, _, _ = make_server(tmp_path, monkeypatch, AgentSandbox() if separate else FakeSandbox(), toml=toml)
    monkeypatch.setattr(server, "_uses_compose", lambda task: False)

    async def create_verifier(task, *, episode_key=None):
        server._sandboxes[f"{episode_key}/verifier"] = verifier = FakeSandbox()
        return verifier

    monkeypatch.setattr(server, "_create_verifier_sandbox", create_verifier)
    result = (await run_episode(server, task)).result
    assert result.reward == 1.0
    # A separate verifier stops the group before it runs, so it reaches no sidecar.
    assert len(result.ng_verifier_invocations) == int(separate or not host_value)


_JUDGE_ENDPOINT = {"env_var": "JUDGE_URL", "url": "http://127.0.0.1:8080/v1"}


@pytest.mark.parametrize(
    ("name", "provider", "options", "recorded"),
    [
        ("ecs_fargate", {"cluster": "c"}, {}, True),
        ("ecs_fargate", {"cluster": "c", "extra_env": {"JUDGE_KEY": "marker"}}, {}, False),
        # A base task definition's container environment is inherited and unknown to Gym.
        ("ecs_fargate", {"cluster": "c", "task_definition": "base:3"}, {}, False),
        # An outside endpoint reaches the sandbox as a URL in a variable.
        ("ecs_fargate", {"cluster": "c"}, {"outside_endpoints": [_JUDGE_ENDPOINT]}, False),
        ("ecs_fargate", {"cluster": "c"}, {"outside_endpoints": []}, True),
        ("docker", {}, {}, True),
        ("docker", {"create": {"extra_run_args": ["--env", "JUDGE_KEY=marker"]}}, {}, False),
        ("docker", {}, {"run_args": ["-e", "JUDGE_KEY=marker"]}, False),
        ("openshell", {}, {}, True),
        # A credential provider authorizes the sandbox's requests to an outside service.
        ("openshell", {}, {"providers": ["judge"]}, False),
        # The shipped OpenSandbox block sets no environment and runs no commands.
        ("opensandbox", {"setup": {"commands": [], "timeout_s": 600, "env": {}}}, {}, True),
        ("opensandbox", {}, {}, True),
        ("opensandbox", {"setup": {"env": {"JUDGE_KEY": "marker"}}}, {}, False),
        ("opensandbox", {"setup": {"commands": ["echo marker > /etc/judge"]}}, {}, False),
        ("daytona", {}, {}, True),
        # Apptainer starts the container from the server's own environment.
        ("apptainer", {}, {}, False),
    ],
)
@pytest.mark.parametrize("separate", [False, True])
async def test_a_provider_that_may_add_environment_records_no_grade(
    tmp_path, monkeypatch, name, provider, options, recorded, separate
):
    monkeypatch.setattr(
        "environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": {name: provider}}
    )
    separate_toml = SEPARATE_IN_TASK_IMAGE_TOML + '\n[verifier.environment]\ndocker_image = "org/verifier:1"\n'
    toml = separate_toml if separate else TASK_TOML
    server, task, _, _ = make_server(
        tmp_path,
        monkeypatch,
        AgentSandbox() if separate else FakeSandbox(),
        toml=toml,
        sandbox_provider_options=options,
    )

    async def create_verifier(task, *, episode_key=None):
        server._sandboxes[f"{episode_key}/verifier"] = verifier = FakeSandbox()
        return verifier

    monkeypatch.setattr(server, "_create_verifier_sandbox", create_verifier)
    result = (await run_episode(server, task)).result
    assert result.verifier_mode == ("separate" if separate else "shared") and result.reward == 1.0
    assert len(result.ng_verifier_invocations) == int(recorded)


# A judge sidecar that reserves a GPU, so startup runs it on the GPU block while main stays on the task's.
_GPU_JUDGE_COMPOSE = """
services:
  main:
    image: org/agent:1
  judge:
    image: org/api:1
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              capabilities: [gpu]
              count: 1
"""


@pytest.mark.parametrize(("injected", "recorded"), [(None, True), ("sandbox", False), ("sandbox_gpu", False)])
async def test_a_shared_verifier_records_no_grade_when_any_block_its_group_runs_on_may_add_environment(
    tmp_path, monkeypatch, injected, recorded
):
    # test.sh can call the judge by service name, so a key the GPU block alone sets reaches it as much as main's.
    blocks = {
        ref: {"opensandbox": {"setup": {"env": {"JUDGE_KEY": "marker"}}} if ref == injected else {}}
        for ref in ("sandbox", "sandbox_gpu")
    }
    monkeypatch.setattr("environment_servers.harbor.sandboxes.get_global_config_dict", lambda: blocks)
    server, task, _, _ = make_server(
        tmp_path,
        monkeypatch,
        toml=TASK_TOML.replace("cpus = 1", 'docker_image = "org/agent:1"\ncpus = 1'),
        gpu_sandbox_provider="sandbox_gpu",
    )
    (task.path / "environment" / "docker-compose.yaml").write_text(_GPU_JUDGE_COMPOSE)
    (task.path.parent / "compose-images.json").write_text(json.dumps(IMAGE_CONFIGS))
    task = load_task(task.path)
    server.config.tasksets["ds"].tasks["hello"] = task.digest
    compose = FakeCompose({"main": FakeSandbox(), "judge": FakeSandbox()})

    async def start_compose(task, episode_key):
        # The group starts from the document startup routes each service by.
        compose.document = server._compose_document(task)
        return compose

    monkeypatch.setattr(server, "_create_compose", start_compose)
    result = (await run_episode(server, task)).result
    assert server._provider_ref(task) == "sandbox"
    assert server._sidecar_provider_ref(task, compose.document["services"]["judge"]) == "sandbox_gpu"
    assert result.verifier_mode == "shared" and result.reward == 1.0
    assert len(result.ng_verifier_invocations) == int(recorded)


async def test_a_compose_check_that_fails_leaves_the_grade_unrecorded(tmp_path, monkeypatch):
    # Normal substitution skips the unset alternative; the check, reading every name as set, recurses past the limit.
    environment_dir = tmp_path / "datasets" / "ds" / "hello" / "environment"
    environment_dir.mkdir(parents=True)
    value = "${UNSET:+" * 600 + "x" + "}" * 600
    (environment_dir / "docker-compose.yaml").write_text(f"services:\n  main:\n    environment:\n      X: '{value}'\n")
    server, task, _, _ = make_server(tmp_path, monkeypatch, FakeSandbox())
    monkeypatch.setattr(server, "_uses_compose", lambda task: False)
    response = await run_episode(server, task)
    assert response.failure is None and response.result.reward == 1.0
    assert response.result.ng_verifier_invocations == []


@pytest.mark.parametrize("reward", [0.0, 1.0])
async def test_a_harbor_episode_cut_at_its_deadline_is_recorded_for_the_answer_it_saved(tmp_path, monkeypatch, reward):
    # A run collects the episode, saves the row and runs its health check; the collector then reads that row.
    sandbox = FakeSandbox(verifier_files={"reward.txt": f"{reward:g}\n"})
    server, task, _, _ = make_server(tmp_path / "environment", monkeypatch, sandbox)
    # The agent ran out of its own time: an incomplete answer with no assistant message.
    cut = agent_response().model_dump(mode="json")
    cut |= {"status": "incomplete", "output": [], "metadata": {"stop_reason": "wall_time"}}
    server.server_client.turn_response = cut

    async def run(body: dict) -> dict:
        # The episode request collection built from the saved task, run by the environment server.
        response = await server.run_request(HarborEpisodeRequest.model_validate(body))
        return response.model_dump(mode="json")

    output = await _collect_episode(
        tmp_path,
        monkeypatch,
        run=run,
        task_row=episode(task).task.model_dump_json(),
        environment_server=server.config.name,
    )
    _check_cut_answer_recorded(tmp_path, output, reward=reward)
