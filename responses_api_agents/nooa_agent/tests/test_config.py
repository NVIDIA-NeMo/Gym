# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any

import pytest
from nooa import Agent
from pydantic import ValidationError

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.nooa_agent.config import (
    NOOAAgentConfig,
    NOOAInvocationConfig,
    load_agent_class,
    load_invocation_adapter,
    validate_invocation,
)
from responses_api_agents.nooa_agent.policy_settings import PolicySettings


# A fully declared policy model, as every Gym run must provide one.
POLICY_FIELDS: dict[str, Any] = {
    "context_window": 262144,
    "max_output_tokens": 32768,
    "temperature": 1.0,
    "top_p": 0.95,
    "reasoning_effort": "high",
    "media_inputs": [],
}


def policy_settings(**overrides: Any) -> PolicySettings:
    return PolicySettings.model_validate({**POLICY_FIELDS, **overrides})


class ExampleAgent(Agent):
    pass


class NotAnAgent:
    pass


class ConstructorAgent(Agent):
    def __init__(self, *, llm: Any, label: str) -> None:
        super().__init__(llm=llm)
        self.label = label


async def invoke(agent: Agent, request: NeMoGymResponseCreateParamsNonStreaming) -> object:
    return agent, request


class MCPServersAgent(Agent):
    def __init__(self, *, llm: Any, mcp_servers: dict[str, Any] | None = None) -> None:
        super().__init__(llm=llm)


def synchronous_adapter(agent: Agent, request: NeMoGymResponseCreateParamsNonStreaming) -> object:
    return agent, request


async def one_argument_adapter(agent: Agent) -> object:
    return agent


NOT_AN_ADAPTER = object()


def invocation_config(**overrides: Any) -> NOOAInvocationConfig:
    values = {
        "agent_class": f"{__name__}:ExampleAgent",
        "invocation_adapter": f"{__name__}:invoke",
    }
    values.update(overrides)
    return NOOAInvocationConfig.model_validate(values)


def agent_config(**overrides: Any) -> NOOAAgentConfig:
    values = {
        "name": "nooa",
        "host": "127.0.0.1",
        "port": 9000,
        "entrypoint": "app.py",
        "model_server": {"type": "responses_api_models", "name": "policy"},
        "nooa": invocation_config().model_dump(),
        **POLICY_FIELDS,
    }
    values.update(overrides)
    return NOOAAgentConfig.model_validate(values)


@pytest.mark.parametrize("field", ["agent_class", "invocation_adapter"])
def test_rejects_malformed_import_path(field: str) -> None:
    with pytest.raises(ValidationError, match="must use the format"):
        invocation_config(**{field: "missing-colon"})


def test_agent_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError) as exc_info:
        agent_config(max_step=20)

    error = exc_info.value.errors()[0]
    assert error["type"] == "extra_forbidden"
    assert error["loc"] == ("max_step",)


def test_agent_config_accepts_the_datasets_a_harbor_taskset_declares() -> None:
    # `gym eval run <task folder>` declares the taskset's rows on the agent block, as nemo_gym.data.tasks.harbor
    # writes them; rollout collection reads them from there.
    entry = {"name": "mercor", "type": "benchmark", "verified": False, "jsonl_fpath": "/runs/tasks_agent.jsonl"}

    datasets = agent_config(datasets=[entry]).datasets

    assert [(dataset.name, dataset.type, str(dataset.jsonl_fpath)) for dataset in datasets] == [
        ("mercor", "benchmark", "/runs/tasks_agent.jsonl")
    ]
    assert agent_config().datasets is None


def test_agent_config_rejects_a_malformed_dataset_entry() -> None:
    with pytest.raises(ValidationError, match="jsonl_fpath"):
        agent_config(datasets=[{"name": "mercor", "type": "benchmark"}])


def test_agent_config_accepts_and_validates_dataset_metadata() -> None:
    assert agent_config().datasets is None
    config = agent_config(datasets=[{"name": "harbor", "type": "benchmark", "jsonl_fpath": "tasks.jsonl"}])
    assert config.datasets[0].jsonl_fpath == Path("tasks.jsonl")
    with pytest.raises(ValidationError, match="jsonl_fpath"):
        agent_config(datasets=[{"name": "harbor", "type": "benchmark"}])


def test_agent_config_names_policy_call_budget_explicitly() -> None:
    assert agent_config().max_policy_calls is None
    assert agent_config(max_policy_calls=None).max_policy_calls is None
    assert agent_config(max_policy_calls=6).max_policy_calls == 6

    with pytest.raises(ValidationError, match="max_steps"):
        agent_config(max_steps=6)


@pytest.mark.parametrize("limit", [0, -1])
def test_agent_config_rejects_nonpositive_policy_call_limits(limit: int) -> None:
    with pytest.raises(ValidationError, match="max_policy_calls"):
        agent_config(max_policy_calls=limit)


@pytest.mark.parametrize("field", sorted(POLICY_FIELDS))
def test_every_policy_model_setting_is_required(field: str) -> None:
    values = {
        "name": "nooa",
        "host": "127.0.0.1",
        "port": 9000,
        "entrypoint": "app.py",
        "model_server": {"type": "responses_api_models", "name": "policy"},
        "nooa": invocation_config().model_dump(),
        **{name: value for name, value in POLICY_FIELDS.items() if name != field},
    }
    with pytest.raises(ValidationError, match=field):
        NOOAAgentConfig.model_validate(values)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("context_window", 0),
        ("max_output_tokens", -1),
        ("temperature", -0.1),
        ("top_p", 0.0),
        ("top_p", 1.5),
        ("reasoning_effort", "ultra"),
        ("media_inputs", ["file"]),
    ],
)
def test_policy_model_settings_reject_values_the_model_cannot_take(field: str, invalid: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        agent_config(**{field: invalid})


def test_policy_settings_carry_the_declared_model_and_its_request_defaults() -> None:
    config = agent_config(media_inputs=["image", "pdf"], reasoning_effort="low")
    settings = config.policy_settings
    assert settings.context_window == 262144
    assert settings.media_inputs == ("image", "pdf")
    assert settings.request_defaults() == {
        "temperature": 1.0,
        "top_p": 0.95,
        "max_output_tokens": 32768,
        "reasoning": {"effort": "low"},
    }
    # `none` declares a model or route without a reasoning setting: nothing is sent for it.
    assert "reasoning" not in agent_config(reasoning_effort="none").policy_settings.request_defaults()


def test_sandboxed_execution_mode_is_reserved_for_a_future_runner() -> None:
    assert invocation_config(execution_mode="sandboxed").execution_mode == "sandboxed"


def test_validate_invocation_returns_agent_and_adapter() -> None:
    agent_class, adapter = validate_invocation(invocation_config())

    assert agent_class is ExampleAgent
    assert adapter is invoke


def test_validate_invocation_checks_constructor_with_injected_llm() -> None:
    config = invocation_config(
        agent_class=f"{__name__}:ConstructorAgent",
        init_kwargs={"label": "production"},
    )

    agent_class, _ = validate_invocation(config)

    assert agent_class is ConstructorAgent


def test_validate_invocation_rejects_invalid_constructor_kwargs() -> None:
    config = invocation_config(
        agent_class=f"{__name__}:ConstructorAgent",
        init_kwargs={"unknown": True},
    )

    with pytest.raises(ValueError, match="init_kwargs"):
        validate_invocation(config)


def test_rejects_static_llm_override() -> None:
    with pytest.raises(ValidationError, match="Gym always injects"):
        invocation_config(init_kwargs={"llm": "provider-model"})


def test_load_invocation_adapter_rejects_missing_function() -> None:
    with pytest.raises(ValueError, match="has no attribute"):
        load_invocation_adapter(f"{__name__}:missing")


@pytest.mark.parametrize("name", ["synchronous_adapter", "NOT_AN_ADAPTER"])
def test_load_invocation_adapter_requires_async_function(name: str) -> None:
    with pytest.raises(ValueError, match="async function"):
        load_invocation_adapter(f"{__name__}:{name}")


def test_load_invocation_adapter_requires_agent_and_request_arguments() -> None:
    with pytest.raises(ValueError, match="agent and request"):
        load_invocation_adapter(f"{__name__}:one_argument_adapter")


def test_load_agent_class_rejects_non_agent_class() -> None:
    with pytest.raises(ValueError, match="subclass of nooa.Agent"):
        load_agent_class(f"{__name__}:NotAnAgent")


def test_load_agent_class_reports_relative_import_as_config_error() -> None:
    with pytest.raises(ValueError, match="could not import NOOA agent module") as exc_info:
        load_agent_class(".relative.agents:Agent")

    assert isinstance(exc_info.value.__cause__, TypeError)


@pytest.mark.parametrize("field", ["resources_server", "run_timeout_secs"])
def test_episode_policy_is_not_agent_configuration(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        agent_config(**{field: 1})


def test_several_workers_are_accepted() -> None:
    assert agent_config(num_workers=2).num_workers == 2


@pytest.mark.parametrize("field", ["sandbox_runner_timeout_seconds", "session_close_timeout_seconds"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_session_timeouts_must_be_positive_and_finite(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        agent_config(**{field: value})


def test_session_timeout_defaults_and_fractional_budgets() -> None:
    default = agent_config()
    assert default.sandbox_runner_timeout_seconds == 21420
    assert default.session_close_timeout_seconds == 30
    configured = agent_config(sandbox_runner_timeout_seconds=0.5, session_close_timeout_seconds=0.25)
    assert configured.sandbox_runner_timeout_seconds == 0.5
    assert configured.session_close_timeout_seconds == 0.25


def test_shipped_yaml_declares_worker_and_close_defaults_below_episode_timeout() -> None:
    from pathlib import Path

    import yaml

    config = yaml.safe_load((Path(__file__).parents[1] / "configs/nooa_agent.yaml").read_text())
    agent = config["nooa_agent"]["responses_api_agents"]["nooa_agent"]
    environment = config["nooa_environment_server"]["environment_servers"]["single_agent_turn"]
    defaults = agent_config()
    assert agent["sandbox_runner_timeout_seconds"] == defaults.sandbox_runner_timeout_seconds
    assert agent["session_close_timeout_seconds"] == defaults.session_close_timeout_seconds
    # These clocks start at different times; this does not reserve cleanup time within the episode.
    assert agent["sandbox_runner_timeout_seconds"] < environment["default_episode_timeout_seconds"]


def test_runtime_wheelhouse_expands_user_and_resolves_absolute_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert agent_config(runtime_wheelhouse="~/bundle/../runtime").runtime_wheelhouse == tmp_path / "runtime"
    assert agent_config(runtime_wheelhouse=tmp_path / "runtime").runtime_wheelhouse == tmp_path / "runtime"
    for relative in ["bundle", "../bundle", Path(".")]:
        with pytest.raises(ValidationError, match="must be an absolute path"):
            agent_config(runtime_wheelhouse=relative)
    with pytest.raises(ValidationError, match="Set runtime_wheelhouse or runtime_wheelhouse_musl"):
        agent_config(runtime_wheelhouse_required=True)
    assert (
        agent_config(
            runtime_wheelhouse_required=True, runtime_wheelhouse_musl=tmp_path / "musl-runtime"
        ).runtime_wheelhouse_musl
        == tmp_path / "musl-runtime"
    )


def test_mcp_grants_need_sandboxed_mode_and_an_agent_class_that_takes_mcp_servers() -> None:
    with pytest.raises(ValidationError, match="mcp_grants requires execution_mode: sandboxed"):
        invocation_config(mcp_grants=True)
    with pytest.raises(ValueError, match="has no mcp_servers parameter"):
        validate_invocation(invocation_config(mcp_grants=True, execution_mode="sandboxed"))
    agent_class, _ = validate_invocation(
        invocation_config(agent_class=f"{__name__}:MCPServersAgent", mcp_grants=True, execution_mode="sandboxed")
    )
    assert agent_class is MCPServersAgent
