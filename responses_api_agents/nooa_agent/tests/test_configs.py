# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every config that binds this agent is one the agent accepts, once the run describes its policy model."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from omegaconf import OmegaConf

from nemo_gym.config import GlobalConfigDictParser
from responses_api_agents.nooa_agent.app import NOOAAgentConfig
from responses_api_agents.nooa_agent.tests.test_app import POLICY_MODEL


ROOT = Path(__file__).resolve().parents[3]
AGENT_CONFIG = "responses_api_agents/nooa_agent/configs/nooa_agent.yaml"

# Each case is the config paths a run names, in order. `nooa_atom_agent.yaml` inherits from an entry it
# does not load itself, so it is named after the config that defines that entry.
CONFIGS = [
    [AGENT_CONFIG],
    [AGENT_CONFIG, "responses_api_agents/nooa_agent/configs/nooa_atom_agent.yaml"],
    ["responses_api_agents/nooa_agent/configs/nooa_sandboxed.yaml"],
    ["benchmarks/swebench/pro/nooa.yaml"],
    ["benchmarks/swebench/pro/atom.yaml"],
    ["benchmarks/terminal_bench_2_1/nooa.yaml"],
    ["benchmarks/terminal_bench_2_1/atom.yaml"],
    ["benchmarks/terminal_bench_2_1/nooa_single_agent_turn.yaml"],
    ["benchmarks/terminal_bench_2_1/atom_single_agent_turn.yaml"],
    ["benchmarks/gdpval/nooa.yaml"],
    ["benchmarks/gdpval/atom.yaml"],
    ["benchmarks/terminal_bench_4/nooa.yaml"],
    ["benchmarks/terminal_bench_4/bench_agent.yaml"],
    ["benchmarks/officeqa_pro/configs/nooa.yaml"],
    ["benchmarks/officeqa_pro/configs/atom.yaml"],
    ["benchmarks/babyvision_opencode_question_only/nooa.yaml"],
    ["benchmarks/babyvision_opencode_question_only/bench_agent.yaml"],
    ["resources_servers/example_session_state_mgmt/configs/example_session_state_mgmt_nooa.yaml"],
]

# What a benchmark asks of Atom: one unattended agent, with the features that would add model calls off.
ATOM_BENCHMARK_KWARGS = {
    "turn_method": "handle_batch",
    "benchmark_policy": "no_reflection_no_titles_v1",
    "experimental_done_reflection": False,
    "benchmark_allow_session_titles": False,
}
# The live-context policy a benchmark config states, so that a run does not depend on a default.
SNAPSHOT_EVERY_FIVE_TURNS = {
    "render_config": {"live_context": {"kind": "append", "every_n_turns": 5}},
}
# Every benchmark config states the live-context policy. A BenchAgent config sets nothing else.
BENCH_AGENT_KWARGS = {
    path: SNAPSHOT_EVERY_FIVE_TURNS
    for path in (
        "benchmarks/swebench/pro/nooa.yaml",
        "benchmarks/terminal_bench_2_1/nooa.yaml",
        "benchmarks/gdpval/nooa.yaml",
        "benchmarks/terminal_bench_4/bench_agent.yaml",
        "benchmarks/officeqa_pro/configs/nooa.yaml",
        "benchmarks/babyvision_opencode_question_only/bench_agent.yaml",
    )
}
ATOM_ON_A_BENCHMARK = ATOM_BENCHMARK_KWARGS | SNAPSHOT_EVERY_FIVE_TURNS
ATOM_CONFIGS = {
    "responses_api_agents/nooa_agent/configs/nooa_atom_agent.yaml": ATOM_BENCHMARK_KWARGS,
    "benchmarks/terminal_bench_2_1/atom_single_agent_turn.yaml": ATOM_BENCHMARK_KWARGS,
    "benchmarks/swebench/pro/atom.yaml": ATOM_ON_A_BENCHMARK,
    "benchmarks/terminal_bench_2_1/atom.yaml": ATOM_ON_A_BENCHMARK,
    "benchmarks/gdpval/atom.yaml": ATOM_ON_A_BENCHMARK,
    "benchmarks/terminal_bench_4/nooa.yaml": ATOM_ON_A_BENCHMARK,
    "benchmarks/officeqa_pro/configs/atom.yaml": ATOM_ON_A_BENCHMARK,
    "benchmarks/babyvision_opencode_question_only/nooa.yaml": ATOM_ON_A_BENCHMARK,
}


def _agent_blocks(paths: list[str]) -> dict[str, dict[str, Any]]:
    """The settings of every `nooa_agent` server the merged config declares, by instance name.

    A setting the config leaves for the run to give (`???`) takes the test's policy model; one the config
    sets itself is kept.
    """
    parser = GlobalConfigDictParser()
    try:
        _, configs = parser.load_extra_config_paths([str(ROOT / path) for path in paths])
    except ImportError as error:
        pytest.skip(f"loading {paths[-1]} needs a package this environment lacks: {error}")
    config = OmegaConf.merge(*configs)
    parser._recursively_swap_keys(config)
    blocks: dict[str, dict[str, Any]] = {}
    for name, instance in config.items():
        servers = instance.get("responses_api_agents") if OmegaConf.is_dict(instance) else None
        if not servers or "nooa_agent" not in servers:
            continue
        block = servers.nooa_agent
        left_to_the_run = {key for key in block if OmegaConf.is_missing(block, key)}
        assert left_to_the_run <= set(POLICY_MODEL), f"{name} leaves more than the policy model to the run"
        settings = {key: value for key, value in POLICY_MODEL.items() if key in left_to_the_run}
        blocks[str(name)] = OmegaConf.to_container(OmegaConf.merge(block, settings), resolve=True)
    return blocks


@pytest.mark.parametrize("paths", CONFIGS, ids=[paths[-1] for paths in CONFIGS])
def test_a_config_that_binds_this_agent_loads_once_the_policy_model_is_given(paths):
    blocks = _agent_blocks(paths)
    assert blocks, "the config declares no nooa_agent server"
    for name, block in blocks.items():
        config = NOOAAgentConfig(**{"name": name, "host": "localhost", "port": 8001, **block})
        assert config.entrypoint == "app.py" and config.model_server.name == "policy_model"
        assert config.context_window == POLICY_MODEL["context_window"]
        expected = ATOM_CONFIGS.get(paths[-1])
        if expected is None:
            bench_kwargs = BENCH_AGENT_KWARGS.get(paths[-1], {})
            assert (config.agent, config.agent_kwargs) == ("nooa_bench.gym:BenchAgentHarness", bench_kwargs)
        else:
            assert (config.agent, config.agent_kwargs) == ("nooa_atom.gym:AtomHarness", expected)
        # Every config keeps the agent's session databases with the rollout's artifacts.
        assert config.artifact_sessions is True and config.artifacts_dir is not None


def test_the_atom_config_does_not_load_without_the_config_it_inherits_from():
    """It names no `config_paths` of its own: a run lists `nooa_agent.yaml` before it."""
    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths(
        [str(ROOT / "responses_api_agents/nooa_agent/configs/nooa_atom_agent.yaml")]
    )
    with pytest.raises(Exception, match="nooa_agent"):
        parser._recursively_swap_keys(OmegaConf.merge(*configs))


def test_a_config_keeps_the_policy_settings_and_limits_it_sets_itself():
    (vision,) = _agent_blocks(["benchmarks/babyvision_opencode_question_only/nooa.yaml"]).values()
    assert (vision["media_inputs"], vision["timeout"]) == (["image"], 1800)
    (terminal,) = _agent_blocks(["benchmarks/terminal_bench_4/nooa.yaml"]).values()
    assert terminal["timeout"] == 28800
    # GDPVal's time limit per task, the same in every GDPVal preset, in place of this agent's 21,420 s. atom.yaml
    # loads nooa.yaml and keeps it.
    for preset in ("nooa", "atom"):
        (gdpval,) = _agent_blocks([f"benchmarks/gdpval/{preset}.yaml"]).values()
        assert gdpval["timeout"] == 12600, preset
    (example,) = _agent_blocks(
        ["resources_servers/example_session_state_mgmt/configs/example_session_state_mgmt_nooa.yaml"]
    ).values()
    assert example["sandbox_provider"] == "example_session_state_mgmt_nooa_sandbox"


def _scripted_model(log: list[dict]):
    """A model server that answers every request with a short final message."""
    app = FastAPI()

    @app.post("/ng-rollout/{rollout_id}/v1/responses")
    async def responses(rollout_id: str, request: Request):
        log.append(await request.json())
        return JSONResponse(
            {
                "id": f"resp_{len(log)}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "model": "gym-policy",
                "output": [
                    {
                        "type": "message",
                        "id": f"msg_{len(log)}",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Nothing to do.", "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            }
        )

    return app


async def _run_worker(payload: dict, directory: Path):
    """Run NOOA's worker on one payload the way the agent starts it in a sandbox: as a process of its own."""
    from responses_api_agents.nooa_agent.app import read_episode, worker_argv

    inputs, result = directory / "input.json", directory / "result.json"
    inputs.write_text(json.dumps(payload))
    process = await asyncio.create_subprocess_exec(
        *worker_argv(sys.executable, [], str(inputs), str(result)),
        cwd=directory,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    output, _ = await asyncio.wait_for(process.communicate(), 300)
    assert result.exists(), f"the worker left no result: {output.decode(errors='replace')[-3000:]}"
    return read_episode(result.read_text())


@pytest.mark.parametrize("path", list(ATOM_CONFIGS), ids=list(ATOM_CONFIGS))
async def test_the_worker_starts_a_rollout_with_the_settings_an_atom_config_ships(path, tmp_path, monkeypatch):
    """The config's own settings reach NOOA's worker, and the worker gets as far as the model.

    Atom's harness refuses a rollout whose benchmark policy settings are missing, before the first model
    request. A config that loads is therefore not yet a config that runs: this runs each one's settings
    through the worker the agent ships, against a scripted model.
    """
    pytest.importorskip("nooa_atom")
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from responses_api_agents.nooa_agent.app import NOOAAgent, NOOASession
    from responses_api_agents.nooa_agent.tests.test_app import _seed_request
    from responses_api_agents.nooa_agent.tests.test_budget_stop import QUIET_TRACING, _serve

    paths = next(paths for paths in CONFIGS if paths[-1] == path)
    (block,) = [block for block in _agent_blocks(paths).values() if block["agent"] == "nooa_atom.gym:AtomHarness"] or [
        None
    ]
    assert block is not None, "the config declares no Atom agent"
    for key, value in QUIET_TRACING.items():
        monkeypatch.setenv(key, value)
    config = NOOAAgentConfig(**{"name": "agent", "host": "localhost", "port": 8001, **block})
    agent = NOOAAgent.model_construct(config=config)
    log: list[dict] = []
    server, task, port = await _serve(_scripted_model(log))
    try:
        state = NOOASession(request=_seed_request(), workdir=str(tmp_path))
        payload = agent._payload(
            state,
            "Reply that there is nothing to do.",
            f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            NeMoGymResponseCreateParamsNonStreaming(input="task"),
        )
        # Two model calls are enough to show the rollout started; the scripted model never finishes a task.
        payload["max_policy_calls"] = 2
        episode = await _run_worker(payload, tmp_path)
    finally:
        server.should_exit = True
        await task
    violations = episode.runtime.get("benchmark_policy_violations") or ""
    assert "configuration_invalid" not in violations, (episode.stop_reason, episode.error, violations)
    assert log, f"the worker made no model request: {episode.stop_reason}: {episode.error}"


BENCH_AGENT_CONFIGS = [AGENT_CONFIG, *BENCH_AGENT_KWARGS]


@pytest.mark.parametrize("path", BENCH_AGENT_CONFIGS, ids=BENCH_AGENT_CONFIGS)
async def test_the_worker_keeps_session_records_with_the_settings_a_bench_agent_config_ships(
    path, tmp_path, monkeypatch
):
    """The config's own settings, with the artifact settings this agent adds, reach NOOA's worker; the
    worker starts the rollout and BenchAgent leaves a session database in the folder this agent copies out.

    The worker refuses a setting that belongs to the task's set-up, and a harness that keeps no session
    records would leave the folder empty: a config that loads is not yet a config that keeps them.
    """
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from responses_api_agents.nooa_agent.app import NOOAAgent, NOOASession
    from responses_api_agents.nooa_agent.tests.test_app import _seed_request
    from responses_api_agents.nooa_agent.tests.test_budget_stop import QUIET_TRACING, _serve

    paths = next(paths for paths in CONFIGS if paths[-1] == path)
    (block,) = [
        block for block in _agent_blocks(paths).values() if block["agent"] == "nooa_bench.gym:BenchAgentHarness"
    ]
    for key, value in QUIET_TRACING.items():
        monkeypatch.setenv(key, value)
    agent = NOOAAgent.model_construct(
        config=NOOAAgentConfig(**{"name": "agent", "host": "localhost", "port": 8001, **block})
    )
    artifacts = tmp_path / "artifacts"
    log: list[dict] = []
    server, task, port = await _serve(_scripted_model(log))
    try:
        state = NOOASession(request=_seed_request(), workdir=str(tmp_path))
        payload = agent._payload(
            state,
            "Reply that there is nothing to do.",
            f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            NeMoGymResponseCreateParamsNonStreaming(input="task"),
        )
        payload.update(agent._artifact_settings(str(artifacts)))
        # Two model calls are enough to show the rollout started; the scripted model never finishes a task.
        payload["max_policy_calls"] = 2
        episode = await _run_worker(payload, tmp_path)
    finally:
        server.should_exit = True
        await task
    assert log, f"the worker made no model request: {episode.stop_reason}: {episode.error}"
    databases = list((artifacts / "sessions").glob("*.db"))
    assert databases and all(database.stat().st_size > 0 for database in databases), episode.runtime.get("setup")


async def test_a_model_that_only_replies_in_text_is_graded_as_an_unfinished_attempt(tmp_path, monkeypatch):
    """Through NOOA's own worker: Atom gives up on a model that keeps replying in plain text without a tool
    call. That is the model's result on the task, so Gym grades what the sandbox holds, as the earlier agent
    did. It is not a broken run to be run again."""
    pytest.importorskip("nooa_atom")
    from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from responses_api_agents.nooa_agent.app import NOOAAgent, NOOASession
    from responses_api_agents.nooa_agent.tests.test_app import _seed_request
    from responses_api_agents.nooa_agent.tests.test_budget_stop import QUIET_TRACING, _serve

    path = "responses_api_agents/nooa_agent/configs/nooa_atom_agent.yaml"
    paths = next(paths for paths in CONFIGS if paths[-1] == path)
    (block,) = [block for block in _agent_blocks(paths).values() if block["agent"] == "nooa_atom.gym:AtomHarness"]
    for key, value in QUIET_TRACING.items():
        monkeypatch.setenv(key, value)
    agent = NOOAAgent.model_construct(
        config=NOOAAgentConfig(**{"name": "agent", "host": "localhost", "port": 8001, **block})
    )
    log: list[dict] = []
    server, task, port = await _serve(_scripted_model(log))
    body = NeMoGymResponseCreateParamsNonStreaming(input="task")
    try:
        state = NOOASession(request=_seed_request(), workdir=str(tmp_path))
        payload = agent._payload(state, "Do the task.", f"http://127.0.0.1:{port}/ng-rollout/r1/v1", body)
        episode = await _run_worker(payload, tmp_path)
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "text_only_limit_exceeded", (episode.stop_reason, episode.error)
    # The worker applied the model call settings this agent sent.
    assert episode.runtime["model_call"].endswith("retries=3")
    response = agent._response(episode, body, "r1")
    assert response.status == "incomplete" and response.error is None
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == {"failure_kind": "agent_limit"}
    assert agent_outcome_policy(response) is OutcomeAction.VERIFY
