# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which network policy each phase's sandbox gets, and the refusals the seed makes for it."""

import pytest

from environment_servers.harbor.sandboxes import HarborSandboxMixin
from environment_servers.harbor.tests.conftest import (
    OVERLAY_DOCKERFILE,
    SEPARATE_TOML,
    TASK_TOML,
    AgentSandbox,
    FakeSandbox,
    OverlaySandbox,
    make_server,
    run_episode,
)
from nemo_gym.data.tasks.harbor import OverlayRun, load_task
from nemo_gym.sandbox import SandboxSpec


AGENT_NO_NETWORK_TOML = SEPARATE_TOML.replace("[agent]\n", '[agent]\nnetwork_mode = "no-network"\n')
ENVIRONMENT_ALLOWLIST_TOML = SEPARATE_TOML.replace(
    "[environment]\n", '[environment]\nnetwork_mode = "allowlist"\nallowed_hosts = ["pypi.org"]\n'
)
# An OpenSandbox deployment that does not enforce egress policy applies only `inherit`.
UNENFORCED = {"opensandbox": {"networking": {"enforces_network_policy": False}}}
NO_NETWORK_RULE = {"opensandbox": {"create": {"network_rule": "no_network"}}}
HOSTS_ONLY_RULE = {"opensandbox": {"create": {"network_rule": "hosts_only", "allowed_hosts": ["files.example"]}}}


@pytest.mark.parametrize(
    ("toml", "block", "config", "reason"),
    [
        (AGENT_NO_NETWORK_TOML, {"docker": {}}, {}, "requires the OpenSandbox network-policy provider"),
        (
            ENVIRONMENT_ALLOWLIST_TOML,
            {"opensandbox": {}},
            {"sandbox_provider_options": {"network_policy": {"defaultAction": "deny", "egress": []}}},
            "would widen this deployment's deny-by-default sandbox_provider_options.network_policy",
        ),
        (ENVIRONMENT_ALLOWLIST_TOML, NO_NETWORK_RULE, {}, "deny-by-default create.network_rule no_network"),
        (ENVIRONMENT_ALLOWLIST_TOML, HOSTS_ONLY_RULE, {}, "deny-by-default create.network_rule hosts_only"),
        (AGENT_NO_NETWORK_TOML, UNENFORCED, {}, "does not enforce network 'no_network'"),
        (ENVIRONMENT_ALLOWLIST_TOML, UNENFORCED, {}, "does not enforce network 'hosts_only'"),
    ],
    ids=[
        "docker-provider",
        "deny-by-default-options",
        "no-network-rule",
        "hosts-only-rule",
        "unenforced-no-network",
        "unenforced-allowlist",
    ],
)
async def test_an_agent_policy_the_deployment_cannot_apply_is_a_terminal_seed_refusal(
    tmp_path, monkeypatch, toml, block, config, reason
):
    """Refused at the seed precheck (422, terminal), as a `[verifier]` policy is, never a retried sandbox setup."""
    agent = AgentSandbox()
    server, task, _, _ = make_server(tmp_path, monkeypatch, agent, **config)
    (task.path / "task.toml").write_text(toml)
    task = load_task(task.path)  # the loader admits the agent phase policy for this single-turn separate task
    server.config.tasksets["ds"].tasks["hello"] = task.digest
    monkeypatch.setattr("environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": block})
    # The real agent-sandbox create (it builds the spec), with the provider start faked.
    monkeypatch.setattr(server, "_create_sandbox", HarborSandboxMixin._create_sandbox.__get__(server))
    starts = []

    async def start_with_pull_retries(task, *, key, what, make, start):
        starts.append(key)
        server._sandboxes[key] = agent
        return agent

    monkeypatch.setattr(server, "_start_with_pull_retries", start_with_pull_retries)

    response = await run_episode(server, task)

    failure = response.failure
    assert response.result is None and failure is not None
    assert reason in failure.failure_reason, failure.failure_reason
    assert starts == []
    assert failure.stage == "seed"
    assert failure.terminal, (failure.failure_kind, failure.failure_reason)


VERIFIER_OWN_ALLOWLIST_TOML = SEPARATE_TOML.replace(
    "[verifier]\n", '[verifier]\nnetwork_mode = "allowlist"\nallowed_hosts = ["pypi.org"]\n'
)


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        (NO_NETWORK_RULE, "deny-by-default create.network_rule no_network for the verifier"),
        (HOSTS_ONLY_RULE, "deny-by-default create.network_rule hosts_only for the verifier"),
        (UNENFORCED, "does not enforce network 'hosts_only' for the verifier"),
    ],
    ids=["no-network", "hosts-only", "unenforced"],
)
async def test_a_verifier_allowlist_the_deployment_would_not_honor_is_a_terminal_seed_refusal(
    tmp_path, monkeypatch, block, reason
):
    """The separate verifier's policy gets the agent's checks: refused at the seed precheck, before any sandbox."""
    agent = AgentSandbox()
    server, task, _, _ = make_server(tmp_path, monkeypatch, agent)
    (task.path / "task.toml").write_text(VERIFIER_OWN_ALLOWLIST_TOML)
    task = load_task(task.path)
    server.config.tasksets["ds"].tasks["hello"] = task.digest
    monkeypatch.setattr("environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": block})

    response = await run_episode(server, task)

    assert response.result is None and response.failure is not None
    assert response.failure.stage == "seed" and response.failure.terminal
    assert "[verifier] network policy" in response.failure.failure_reason, response.failure.failure_reason
    assert reason in response.failure.failure_reason, response.failure.failure_reason
    assert agent.execs == []


async def test_a_no_network_phase_passes_under_a_restricted_deployment(tmp_path, monkeypatch):
    """Deny-all only narrows the deployment's own restriction, so it is applied, not refused."""
    server, task, _, _ = make_server(tmp_path, monkeypatch, AgentSandbox())
    (task.path / "task.toml").write_text(AGENT_NO_NETWORK_TOML)
    task = load_task(task.path)
    for block in (NO_NETWORK_RULE, HOSTS_ONLY_RULE):
        monkeypatch.setattr(
            "environment_servers.harbor.sandboxes.get_global_config_dict", lambda block=block: {"sandbox": block}
        )
        assert server._agent_network_policy(task) == {"defaultAction": "deny", "egress": []}


IN_TASK_IMAGE_TOML = """
schema_version = "1.4"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"
{verifier_network}

[agent]
timeout_sec = 120.0
network_mode = "no-network"

[environment]
docker_image = "org/agent:1"
cpus = 1
"""


@pytest.mark.parametrize("verifier_network", ["", 'network_mode = "public"'], ids=["unset", "explicit-public"])
async def test_a_public_verifier_in_the_task_image_is_not_given_the_agent_phase_policy(
    tmp_path, monkeypatch, verifier_network
):
    """A separate verifier grading in the task's own image keeps its own policy, none when public."""
    server, task, _, _ = make_server(tmp_path, monkeypatch, AgentSandbox())
    (task.path / "task.toml").write_text(IN_TASK_IMAGE_TOML.format(verifier_network=verifier_network))
    task = load_task(task.path)
    assert task.config.verifier.environment is None and task.verifier_image is None
    monkeypatch.setattr(
        "environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}}
    )
    # The agent's own sandbox is no-network, as the task says.
    assert server._sandbox_spec(task, "/app").provider_options["network_policy"] == {
        "defaultAction": "deny",
        "egress": [],
    }
    specs: list[SandboxSpec] = []

    async def start_with_pull_retries(task, *, key, what, make, start):
        class Starter:
            async def start(self, spec):
                specs.append(spec)

        await start(Starter())
        return FakeSandbox()

    monkeypatch.setattr(server, "_start_with_pull_retries", start_with_pull_retries)
    await server._create_verifier_sandbox(task, episode_key="e1")
    (spec,) = specs
    assert spec.image == "org/agent:1"
    assert server._verifier_network_policy(task) is None  # the verifier phase is public
    # It keeps that internet where the provider denies egress by default, never the agent phase's deny-all.
    assert spec.provider_options["network_policy"] == {"defaultAction": "allow", "egress": []}, spec.provider_options


OVERLAY_SEPARATE_TOML = TASK_TOML.replace(
    "[verifier]\n",
    '[verifier]\nenvironment_mode = "separate"\n\n[verifier.environment]\ndocker_image = "org/verifier:1"\n',
).replace("[agent]\n", '[agent]\nnetwork_mode = "no-network"\n')


async def test_overlay_run_lines_under_a_no_network_agent_phase_fail_the_seed_loudly(tmp_path, monkeypatch):
    """Without `builds.force` an overlay mode task keeps its RUN lines, which the seed replays in the agent's sandbox
    under the agent phase's deny policy: a line that needs the network fails there, and the seed fails saying so."""
    sandbox = OverlaySandbox(failing="apt-get")  # what `apt-get update` does with no egress
    server, task, _, _ = make_server(tmp_path, monkeypatch, sandbox, dockerfile=OVERLAY_DOCKERFILE)
    (task.path / "task.toml").write_text(OVERLAY_SEPARATE_TOML)
    task = load_task(task.path)
    server.config.tasksets["ds"].tasks["hello"] = task.digest
    monkeypatch.setattr(
        "environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}}
    )
    assert any(isinstance(step, OverlayRun) and "apt-get" in step.command for step in task.overlay)
    assert server._sandbox_spec(task, None).provider_options["network_policy"] == {
        "defaultAction": "deny",
        "egress": [],
    }

    response = await run_episode(server, task)

    assert response.result is None and response.failure is not None
    assert response.failure.stage == "seed" and "Dockerfile overlay failed" in response.failure.failure_reason


IN_TASK_IMAGE_NO_NETWORK_TOML = """
schema_version = "1.4"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"

[agent]
timeout_sec = 120.0

[environment]
docker_image = "org/agent:1"
cpus = 1
network_mode = "no-network"
"""


async def test_a_verifier_in_the_task_image_keeps_the_environment_no_network_policy(tmp_path, monkeypatch):
    """Harbor's verifier environment is then a copy of `[environment]`, so the verifier keeps its restriction."""
    server, task, _, _ = make_server(tmp_path, monkeypatch, AgentSandbox())
    (task.path / "task.toml").write_text(IN_TASK_IMAGE_NO_NETWORK_TOML)
    task = load_task(task.path)
    assert task.config.verifier.environment is None and task.verifier_image is None
    assert task.config.verifier.network_mode is None and task.config.agent.network_mode is None
    monkeypatch.setattr(
        "environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}}
    )
    deny_all = {"defaultAction": "deny", "egress": []}
    assert server._sandbox_spec(task, "/app").provider_options["network_policy"] == deny_all
    specs: list[SandboxSpec] = []

    async def start_with_pull_retries(task, *, key, what, make, start):
        class Starter:
            async def start(self, spec):
                specs.append(spec)

        await start(Starter())
        return FakeSandbox()

    monkeypatch.setattr(server, "_start_with_pull_retries", start_with_pull_retries)
    await server._create_verifier_sandbox(task, episode_key="e1")
    (spec,) = specs
    assert spec.image == "org/agent:1"
    # The verifier runs the agent's submission in a copy of [environment]: it keeps that no-network baseline.
    assert spec.provider_options.get("network_policy") == deny_all, spec.provider_options


VERIFIER_ALLOWLIST_TOML = """
schema_version = "1.4"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"
network_mode = "allowlist"
allowed_hosts = ["judge.example.com"]

[agent]
timeout_sec = 120.0

[environment]
docker_image = "org/agent:1"
cpus = 1
network_mode = "no-network"
"""


WILDCARD_ALLOWLIST_TOML = """
schema_version = "1.4"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"
network_mode = "allowlist"
allowed_hosts = ["api.example.com"]

[agent]
timeout_sec = 120.0

[environment]
docker_image = "org/agent:1"
cpus = 1
network_mode = "allowlist"
allowed_hosts = ["*.example.com"]
"""


@pytest.mark.parametrize(
    "toml", [VERIFIER_ALLOWLIST_TOML, WILDCARD_ALLOWLIST_TOML], ids=["allowlist-vs-no-network", "host-vs-wildcard"]
)
async def test_a_verifier_policy_that_differs_from_its_environment_copy_is_refused_at_seed(
    tmp_path, monkeypatch, toml
):
    """A verifier without `[verifier.environment]` starts under `[environment]`'s policy, and Harbor would switch to a
    different `[verifier]` one for grading. A sandbox keeps its creation policy, so the task is refused at the seed
    precheck (terminal), never graded under a policy narrowed or widened from the one it declares."""
    agent = AgentSandbox()
    server, task, _, _ = make_server(tmp_path, monkeypatch, agent)
    (task.path / "task.toml").write_text(toml)
    task = load_task(task.path)
    server.config.tasksets["ds"].tasks["hello"] = task.digest
    assert task.config.verifier.environment is None and task.verifier_image is None
    monkeypatch.setattr(
        "environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}}
    )
    with pytest.raises(ValueError, match=r"differs from the restricted \[environment\] one"):
        server._verifier_network_policy(task)

    response = await run_episode(server, task)

    assert response.result is None and response.failure is not None
    assert response.failure.stage == "seed" and response.failure.terminal
    assert "differs from the restricted [environment] one" in response.failure.failure_reason
    assert agent.execs == []


async def test_a_deny_all_task_image_verifier_is_not_reported_public(tmp_path, monkeypatch):
    """A verifier in the task image under a no-network `[environment]` runs deny-all, and the row reports it so."""
    agent = AgentSandbox()
    server, task, _, _ = make_server(tmp_path, monkeypatch, agent)
    (task.path / "task.toml").write_text(IN_TASK_IMAGE_NO_NETWORK_TOML)
    task = load_task(task.path)
    server.config.tasksets["ds"].tasks["hello"] = task.digest
    assert task.config.verifier.environment is None and task.config.verifier.network_mode is None
    monkeypatch.setattr(
        "environment_servers.harbor.sandboxes.get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}}
    )
    verifier = FakeSandbox()
    specs: list[SandboxSpec] = []

    async def start_with_pull_retries(task, *, key, what, make, start):
        class Starter:
            async def start(self, spec):
                specs.append(spec)

        await start(Starter())
        server._sandboxes[key] = verifier
        return verifier

    monkeypatch.setattr(server, "_start_with_pull_retries", start_with_pull_retries)
    response = await run_episode(server, task)
    result = response.result
    assert result is not None, response.failure
    (spec,) = specs
    # The verifier's sandbox really is deny-all ...
    assert spec.provider_options.get("network_policy") == {"defaultAction": "deny", "egress": []}
    # ... so the reported verifier network must say so.
    assert result.verifier_network == "no-network", (result.verifier_mode, result.verifier_network)
