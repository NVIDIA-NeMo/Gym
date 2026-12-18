# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from benchmarks.indic.arena_proxy_v1.generation_preflight import validate_preflight
from nemo_gym.config.config_types import ConfigMissingValuesError
from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.config.secret_utils import MASKED_VALUE, hide_secrets_in_container
from nemo_gym.server_runtime.supervisor.server_supervisor import _configured_servers


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks/indic/arena_proxy_v1"


def _parse(paths: list[Path], *, overrides: dict | None = None, dotenv_path: Path | None = None) -> DictConfig:
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                {
                    "config_paths": [str(path) for path in paths],
                    "policy_base_url": "http://127.0.0.1:8000/v1",
                    "policy_api_key": "EMPTY",
                    "policy_model_name": "candidate",
                },
                overrides or {},
            ),
            dotenv_path=dotenv_path,
            skip_load_from_cli=True,
            skip_load_from_dotenv=dotenv_path is None,
            offline=True,
        )
    )


@pytest.fixture
def model_profile(tmp_path: Path) -> Path:
    path = tmp_path / "model-profile.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "policy_model": {
                    "responses_api_models": {"vllm_model": {"context_length": 131072, "extra_body": {"top_k": 64}}}
                }
            }
        ),
        path,
    )
    return path


@pytest.mark.parametrize("profile_last,expected_top_k", [(False, -1), (True, 64)])
def test_model_profile_composition_preserves_context_and_respects_order(
    model_profile: Path, profile_last: bool, expected_top_k: int
) -> None:
    paths = [BENCHMARK / "generation.yaml", model_profile]
    if not profile_last:
        paths.reverse()
    config = _parse(paths)
    model = config.policy_model.responses_api_models.vllm_model
    assert model.context_length == 131072
    assert model.extra_body.top_k == expected_top_k
    assert model.extra_body.seed == 42
    assert model.entrypoint == "../../benchmarks/indic/arena_proxy_v1/generation_model.py"
    assert config.responses_create_params == {"temperature": 1.0, "top_p": 0.95, "max_output_tokens": 120000}


def test_generation_requires_context_even_when_legacy_context_environment_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONTEXT", "163840")
    with pytest.raises(ConfigMissingValuesError, match="policy_model.responses_api_models.vllm_model.context_length"):
        _parse([BENCHMARK / "generation.yaml"])


def test_legacy_environment_does_not_override_composed_configuration(
    monkeypatch: pytest.MonkeyPatch, model_profile: Path, tmp_path: Path
) -> None:
    for name, value in {
        "TEMPERATURE": "0.123",
        "TOP_P": "0.234",
        "TOP_K": "3",
        "CONTEXT": "999999",
        "ARENA_JUDGE_API_KEY": "unused-environment-canary",  # pragma: allowlist secret
        "ARENA_JUDGE_BASE_URL": "https://unused.example.invalid/v1",
        "ARENA_JUDGE_MODEL": "unused-model",
        "INPUT_JSONL": "unused-input.jsonl",
    }.items():
        monkeypatch.setenv(name, value)
    input_path = str(tmp_path / "prepared/indic_arena_proxy_v1_benchmark.jsonl")
    config = _parse(
        [BENCHMARK / "config.yaml", BENCHMARK / "generation.yaml", model_profile],
        overrides={"input_jsonl": input_path},
    )
    model = config.policy_model.responses_api_models.vllm_model
    judge = config.indic_arena_proxy_v1_judge_model.responses_api_models.openai_model
    assert model.context_length == 131072
    assert model.extra_body == {"top_k": 64, "seed": 42}
    assert config.responses_create_params == {"temperature": 1.0, "top_p": 0.95, "max_output_tokens": 120000}
    assert judge.openai_api_key == "MISSING"
    assert judge.openai_base_url == "https://inference-api.nvidia.com/v1"
    assert judge.openai_model == "gcp/google/gemini-3.8-flash"
    agent = config.indic_arena_proxy_v1_agent.responses_api_agents.simple_agent
    resources = config.indic_arena_proxy_v1_resources_server.resources_servers.arena_judge
    assert agent.datasets[0].jsonl_fpath == resources.indic_metrics_input_fpath == input_path
    assert resources.judge_chat_completions_create_params == {
        "messages": [],
        "max_tokens": 32768,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }


@pytest.mark.parametrize("custom_input", [False, True])
def test_collection_and_judge_use_the_same_prepared_population(tmp_path: Path, custom_input: bool) -> None:
    overrides = {"input_jsonl": str(tmp_path / "hi/indic_arena_proxy_v1_benchmark.jsonl")} if custom_input else {}
    config = _parse(
        [BENCHMARK / "config.yaml"],
        overrides=OmegaConf.to_container(
            OmegaConf.merge(GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT, overrides), resolve=False
        ),
    )
    judge_only = _parse([BENCHMARK / "judge.yaml"], overrides=overrides)
    expected = overrides.get(
        "input_jsonl", "benchmarks/indic/arena_proxy_v1/data/indic_arena_proxy_v1_benchmark.jsonl"
    )
    assert config.indic_arena_proxy_v1_agent.responses_api_agents.simple_agent.datasets[0].jsonl_fpath == expected
    for resolved in (config, judge_only):
        resources = resolved.indic_arena_proxy_v1_resources_server.resources_servers.arena_judge
        assert resources.indic_metrics_input_fpath == expected


def test_private_dotenv_configures_and_masks_judge_credentials(tmp_path: Path) -> None:
    private_config = tmp_path / "env.yaml"
    canary = "judge-config-canary"  # pragma: allowlist secret
    OmegaConf.save(
        OmegaConf.create(
            {
                "judge_api_key": canary,
                "judge_base_url": "https://configured.example.invalid/v1",
                "judge_model_name": "configured-judge",
            }
        ),
        private_config,
    )
    private_config.chmod(0o600)
    config = _parse([BENCHMARK / "judge.yaml"], dotenv_path=private_config)
    judge = config.indic_arena_proxy_v1_judge_model.responses_api_models.openai_model
    assert judge.openai_api_key == canary
    assert judge.openai_base_url == "https://configured.example.invalid/v1"
    assert judge.openai_model == "configured-judge"
    masked = hide_secrets_in_container(OmegaConf.to_container(config, resolve=True))
    assert masked["judge_api_key"] == MASKED_VALUE
    assert (
        masked["indic_arena_proxy_v1_judge_model"]["responses_api_models"]["openai_model"]["openai_api_key"]
        == MASKED_VALUE
    )
    assert canary not in json.dumps(masked)


def test_gym_resolves_benchmark_entrypoint_inside_vllm_component() -> None:
    config = _parse(
        [BENCHMARK / "generation.yaml"],
        overrides={"policy_model": {"responses_api_models": {"vllm_model": {"context_length": 131072}}}},
    )
    server = next(_configured_servers(config))
    assert server.dir_path == ROOT / "responses_api_models/vllm_model"
    assert (server.dir_path / server.entrypoint_fpath).resolve() == BENCHMARK / "generation_model.py"
    assert server.config.request_timeout_seconds is None


@pytest.mark.parametrize(
    "content,reasoning",
    [("", "Thinking"), ("Answer", ""), ("<think>Leaked</think>Answer", "Thinking"), ("Answer</think>", "Thinking")],
)
def test_preflight_rejects_parser_misconfiguration(content: str, reasoning: str) -> None:
    with pytest.raises(ValueError, match="Thinking preflight failed"):
        validate_preflight(content=content, reasoning=reasoning)


def test_preflight_accepts_separated_reasoning() -> None:
    validate_preflight(content="नई दिल्ली।", reasoning="Thinking separately.")
