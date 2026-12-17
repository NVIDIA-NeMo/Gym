# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Judge configuration: the shipped overlays load, and removed keys do not vanish silently."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf

from nemo_gym.client import ServerClient
from resources_servers.gdpval.app import GDPValResourcesServer, GDPValResourcesServerConfig, JudgePanelMember
from resources_servers.gdpval.multistage_orchestrator import parse_multistage_config
from resources_servers.gdpval.tests.test_app import _verify_request
from responses_api_models.openai_model.app import SimpleModelServerConfig


REPO = Path(__file__).resolve().parents[3]
BENCHMARK = REPO / "benchmarks/gdpval/config.yaml"
KIMI_OVERLAY = REPO / "resources_servers/gdpval/configs/gdpval_kimi_local_judge.yaml"
KIMI_SERVING = REPO / "responses_api_models/local_vllm_model/configs/moonshotai/Kimi-K2.6.yaml"
MINIMAX_OVERLAY = REPO / "resources_servers/gdpval/configs/gdpval_minimax_selfhosted_judge.yaml"
MULTISTAGE_OVERLAY = REPO / "resources_servers/gdpval/configs/gdpval_minimax_multistage_judge.yaml"
STANDALONE = REPO / "resources_servers/gdpval/configs/gdpval.yaml"
AA_V2_1 = REPO / "benchmarks/gdpval/aa_v2_1/config.yaml"


def _resolved(*paths: Path) -> dict:
    return OmegaConf.to_container(OmegaConf.merge(*(OmegaConf.load(path) for path in paths)), resolve=True)


def _gdpval_config(config: dict) -> GDPValResourcesServerConfig:
    return GDPValResourcesServerConfig(
        host="127.0.0.1",
        port=13000,
        name="gdpval_resources_server",
        **config["gdpval_resources_server"]["resources_servers"]["gdpval"],
    )


@pytest.fixture
def judge_env(monkeypatch):
    for variable in (
        "JUDGE_API_KEY",
        "JUDGE_BASE_URL",
        "JUDGE_GEMINI_API_KEY",
        "KIMI_CHECKPOINT_PATH",
        "MINIMAX_API_KEY",
        "MINIMAX_BASE_URL",
        "MINIMAX_MODEL",
    ):
        monkeypatch.delenv(variable, raising=False)


def test_kimi_overlay_points_the_single_judge_at_the_spawned_engine(judge_env):
    config = _resolved(BENCHMARK, KIMI_OVERLAY)
    gdpval = _gdpval_config(config)

    assert gdpval.judge_panel is None
    assert gdpval.judge_media_mode == "images_and_text"
    engine = config[gdpval.judge_model_server.name]["responses_api_models"]["local_vllm_model"]
    assert engine["model"] == "moonshotai/Kimi-K2.6"
    assert engine["vllm_serve_kwargs"]["served_model_name"] == [
        gdpval.judge_responses_create_params_overrides["model"]
    ]


def test_kimi_overlay_serves_the_standalone_kimi_settings(judge_env):
    """The overlay copies the standalone serving config; keep the two from drifting."""
    overlay = _resolved(KIMI_OVERLAY)["gdpval_judge_model_local"]["responses_api_models"]["local_vllm_model"]
    standalone = _resolved(KIMI_SERVING)["policy_model"]["responses_api_models"]["local_vllm_model"]

    for key in ("model", "uses_reasoning_parser", "vllm_serve_env_vars", "vllm_serve_kwargs"):
        assert overlay[key] == standalone[key], key


def test_minimax_overlay_repoints_the_default_judge_proxy(judge_env, monkeypatch):
    monkeypatch.setenv("MINIMAX_BASE_URL", "http://judge.invalid:5000/v1")
    monkeypatch.setenv("MINIMAX_MODEL", "minimax-m3")
    config = _resolved(BENCHMARK, MINIMAX_OVERLAY)
    gdpval = _gdpval_config(config)

    assert gdpval.judge_panel is None
    assert gdpval.judge_media_mode == "images_and_text"
    assert (gdpval.judge_handles_audio, gdpval.judge_handles_video) == (False, True)
    proxy = SimpleModelServerConfig(
        host="127.0.0.1",
        port=12000,
        name=gdpval.judge_model_server.name,
        **config[gdpval.judge_model_server.name]["responses_api_models"]["openai_model"],
    )
    assert proxy.openai_base_url == "http://judge.invalid:5000/v1"
    assert proxy.openai_model == gdpval.judge_responses_create_params_overrides["model"] == "minimax-m3"


@pytest.mark.parametrize("config_path", [STANDALONE, BENCHMARK], ids=["standalone", "benchmark"])
@pytest.mark.parametrize("variable", ["PERSIST_DELIVERABLES_DIR", "TAVILY_API_KEY"])
def test_the_configs_do_not_resolve_without_their_required_environment(judge_env, monkeypatch, config_path, variable):
    monkeypatch.delenv(variable)

    with pytest.raises(Exception, match=variable):
        _resolved(config_path)


def test_standalone_config_resolves_to_a_rubric_server_with_the_default_judge(judge_env, monkeypatch):
    config = _resolved(STANDALONE)
    gdpval = _gdpval_config(config)

    assert (gdpval.reward_mode, gdpval.judge_panel) == ("rubric", None)
    assert gdpval.tavily_api_key == "tvly-test"
    assert gdpval.judge_model_server.name == "gdpval_judge_model"
    assert gdpval.persist_deliverables_dir == "/tmp/gdpval-test-deliverables"


def test_multistage_overlay_switches_to_comparison_against_the_anchored_references(judge_env, monkeypatch):
    monkeypatch.setenv("MINIMAX_BASE_URL", "http://judge.invalid:5000/v1")
    monkeypatch.setenv("MINIMAX_MODEL", "minimax-m3")
    monkeypatch.setenv("GDPVAL_REFS_ROOT", "/refs")
    config = _resolved(BENCHMARK, MULTISTAGE_OVERLAY)
    gdpval = _gdpval_config(config)

    assert gdpval.reward_mode == "comparison"
    assert gdpval.judge_panel is None
    assert gdpval.judge_responses_create_params_overrides["model"] == "minimax-m3"
    assert (gdpval.judge_handles_audio, gdpval.judge_handles_video) == (False, True)
    assert gdpval.reference_models, "comparison mode without anchors cannot fit an ELO"
    for name, reference in gdpval.reference_models.items():
        assert reference.deliverables_dir == f"/refs/{name}"
        assert reference.elo > 0
    proxy = config[gdpval.judge_model_server.name]["responses_api_models"]["openai_model"]
    assert proxy["openai_base_url"] == "http://judge.invalid:5000/v1"


def test_aa_v2_1_changes_only_the_scoring_of_the_gdpval_config(judge_env, monkeypatch):
    monkeypatch.setenv("GDPVAL_REFS_ROOT", "/refs")
    base = _resolved(BENCHMARK)
    config = _resolved(BENCHMARK, AA_V2_1)
    gdpval = _gdpval_config(config)

    assert gdpval.reward_mode == "comparison"
    assert gdpval.num_comparison_trials == 4
    assert gdpval.strict_comparison_trials is True
    assert gdpval.judge_sampling_seed == 42
    assert len(gdpval.reference_models) == 17
    for name, reference in gdpval.reference_models.items():
        assert reference.deliverables_dir == f"/refs/{name}"
    stages = parse_multistage_config(config["multistage"])
    assert stages.retry_inprocess is True
    assert [(stage.num_tasks, stage.num_models) for stage in stages.stages] == [(45, None), (220, 4)]
    # Coverage stays a matter of rows: a stage still accepts a run that left some rows out.
    assert [stage.partial_completion.min_success_fraction for stage in stages.stages] == [0.9, 0.95]
    assert all(stage.partial_completion.tolerate_unresolved for stage in stages.stages)

    # The panel is config.yaml's, except that Claude thinks with `thinking: {type: enabled}`.
    own = config["gdpval_resources_server"]["resources_servers"]["gdpval"]
    canonical = base["gdpval_resources_server"]["resources_servers"]["gdpval"]
    claude_overrides = {"extra_body": {"thinking": {"type": "enabled"}}}
    expected_panel = [
        {**member, "create_params_overrides": claude_overrides} if member["name"] == "claude-opus-4.8" else member
        for member in canonical["judge_panel"]
    ]
    assert own["judge_panel"] == expected_panel
    # Only the scoring differs from config.yaml: tasks, prompt, agent, sandbox, limits and endpoints carry over.
    assert {key for key in own.keys() | canonical.keys() if own.get(key) != canonical.get(key)} == {
        "reward_mode",
        "strict_comparison_trials",
        "judge_sampling_seed",
        "judge_panel",
        "reference_models",
    }
    shared = (base.keys() | config.keys()) - {"config_paths", "multistage", "gdpval_resources_server"}
    assert {key for key in shared if config.get(key) != base.get(key)} == {"gdpval_stirrup_agent"}
    agent = config["gdpval_stirrup_agent"]["responses_api_agents"]["stirrup_agent"]
    canonical_agent = base["gdpval_stirrup_agent"]["responses_api_agents"]["stirrup_agent"]
    (dataset,) = agent.pop("datasets")
    (canonical_dataset,) = canonical_agent.pop("datasets")
    assert agent == canonical_agent
    # Its runs record this entry's taskset, never `gdpval`.
    assert dataset == {**canonical_dataset, "taskset": "gdpval/aa_v2_1"}


@pytest.mark.asyncio
async def test_aa_v2_1_fails_a_comparison_with_fewer_valid_votes_than_its_trials(judge_env, monkeypatch, tmp_path):
    references = tmp_path / "refs"
    monkeypatch.setenv("GDPVAL_REFS_ROOT", str(references))
    gdpval = _gdpval_config(_resolved(BENCHMARK, AA_V2_1))
    submission = tmp_path / "eval" / "task_task-1" / "repeat_0"
    for directory in (submission, references / "gpt55_high" / "task_task-1" / "repeat_0"):
        directory.mkdir(parents=True)
        (directory / "finish_params.json").write_text("{}")
    # The four trials of the one matchup a multi-stage row asks for: one valid vote, for the eval model, and three
    # verdicts the judges did not return in a usable form.
    one_valid_vote = {
        "winner": "[[B]]",
        "win_count_a": 0,
        "win_count_b": 1,
        "tie_count": 0,
        "task_count": 1,
        "invalid_count": 3,
    }

    async def verify(config: GDPValResourcesServerConfig):
        with (
            # The host has LibreOffice, as the entry's Office rendering requires; these deliverables hold no Office file.
            patch("resources_servers.gdpval.setup_libreoffice.ensure_libreoffice", return_value=True),
            patch("resources_servers.gdpval.comparison.run_trials", return_value=one_valid_vote),
            patch("resources_servers.gdpval.app.get_server_url", return_value="http://localhost:9999"),
            patch("resources_servers.gdpval.comparison.build_file_section", return_value=[]),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            server = GDPValResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
            return await server.verify(
                SimpleNamespace(session={}),
                _verify_request(deliverables_dir=str(submission), reference_ids=["gpt55_high"]),
            )

    with pytest.raises(RuntimeError, match="strict comparison trial contract failed .* judged=1/4 invalid=3"):
        await verify(gdpval)
    # Without strict_comparison_trials, the same row is reported as a won comparison and enters the Elo fit on one
    # vote of the four.
    lenient = await verify(gdpval.model_copy(update={"strict_comparison_trials": False}))
    assert (lenient.reward, lenient.judge_response["total_judged"]) == (1.0, 1)


@pytest.mark.parametrize("legacy", [True, False])
def test_removed_handles_audio_video_flag_is_migrated(legacy, caplog):
    with caplog.at_level(logging.WARNING, logger="resources_servers.gdpval.app"):
        member = JudgePanelMember(name="gemini", handles_audio_video=legacy)

    assert (member.handles_audio, member.handles_video) == (legacy, legacy)
    assert "handles_audio_video is deprecated" in caplog.text


def test_removed_handles_audio_video_flag_is_migrated_inside_the_server_config():
    config = GDPValResourcesServerConfig(
        host="127.0.0.1",
        port=13000,
        name="gdpval_resources_server",
        entrypoint="app.py",
        judge_model_server={"type": "responses_api_models", "name": "gdpval_judge_model"},
        judge_panel=[{"name": "gemini", "handles_audio_video": True}, {"name": "gpt"}],
        tavily_api_key="test-key",
        sandbox_provider="test",
        sandbox_config={},
        persist_deliverables_dir="unused",
    )

    assert [(m.handles_audio, m.handles_video) for m in config.judge_panel] == [(True, True), (False, False)]


@pytest.mark.parametrize("new_key", ["handles_audio", "handles_video"])
def test_mixing_removed_and_new_av_flags_fails(new_key):
    with pytest.raises(ValueError, match="handles_audio_video"):
        JudgePanelMember(name="gemini", handles_audio_video=True, **{new_key: False})
