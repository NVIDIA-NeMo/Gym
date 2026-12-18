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
"""Tests for Litmus-Bench release preparation and verifier compatibility."""

from __future__ import annotations

import hashlib
import importlib
import json
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from nemo_gym.client import ServerClient
from nemo_gym.config import DatasetConfig, GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.core import NeMoGymResponse
from nemo_gym.environment import BenchmarkConfig, EnvironmentManifest
from resources_servers.litmus_agent.app import LitmusAgentConfig, LitmusAgentResourcesServer, LitmusAgentVerifyRequest


prepare_module = importlib.import_module("benchmarks.litmus-bench.prepare")
BENCHMARK_DIR = Path(__file__).resolve().parents[1]
DIRECT_CONFIG = BENCHMARK_DIR / "config_direct.yaml"


def _source_row(*, uuid: str = "litmus-1", answer: float | str = 1.9231974) -> dict:
    return {
        "question_family": "tier5_admet_direct",
        "question_license": "OpenMDW-1.1",
        "messages": [{"role": "user", "content": "Predict the property. Answer: number"}],
        "expected_answer": answer,
        "answer_type": "float",
        "task_config": {
            "output_regex": r"Answer:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
            "match": {"rule": "abs_window", "abs_tol": 0.3},
        },
        "property": "LOG HLM_CLint (mL/min/kg)",
        "method": "direct",
        "uuid": uuid,
        "metadata": {"sources": [{"dataset": "biogen", "row_id": "Mol2465"}]},
    }


def _patch_release(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rows: list[dict]) -> list[dict]:
    source = tmp_path / "source.jsonl"
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    source.write_bytes(payload)
    monkeypatch.setattr(
        prepare_module,
        "RELEASE_FILE",
        ("validation.jsonl", len(rows), hashlib.sha256(payload).hexdigest()),
    )
    monkeypatch.setattr(prepare_module, "SUBSET_FAMILIES", {"direct": {"tier5_admet_direct": len(rows)}})
    monkeypatch.setattr(prepare_module, "DATA_DIR", tmp_path / "prepared")
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(source)

    monkeypatch.setattr(prepare_module, "hf_hub_download", fake_download)
    return calls


def test_prepare_downloads_release_and_preserves_scoring_and_provenance(monkeypatch, tmp_path) -> None:
    rows = [
        _source_row(uuid="float"),
        _source_row(uuid="bool", answer=1),
        _source_row(uuid="string", answer=" Paris "),
    ]
    rows[1]["answer_type"] = "bool"
    rows[1]["task_config"].pop("match")
    rows[2]["answer_type"] = "string"
    rows[2]["task_config"].update(output_regex=r"Answer:\s*(.+)", match={"rule": "string_eq"})
    calls = _patch_release(monkeypatch, tmp_path, rows)

    output_path = prepare_module.prepare()
    first_content = output_path.read_bytes()
    assert prepare_module.prepare() == output_path
    assert output_path.read_bytes() == first_content
    assert (
        calls
        == [
            {
                "repo_id": prepare_module.HF_DATASET,
                "filename": "validation.jsonl",
                "repo_type": "dataset",
            }
        ]
        * 2
    )
    prepared = [json.loads(line) for line in first_content.splitlines()]
    for source, result in zip(rows, prepared):
        expected = source | source["task_config"] | {"task_id": source["uuid"], "dataset": "litmus_bench_v0.3"}
        expected["responses_create_params"] = {"input": expected.pop("messages"), "max_output_tokens": 131072}
        assert result == expected
    assert prepared[0]["expected_answer"] == 1.9231974
    assert "match" not in prepared[1]
    assert prepare_module.is_prepared_data_current(output_path)


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda row: row.pop("task_config"), "missing required fields"),
        (lambda row: row.update(task_config=None), "task_config must be an object"),
        (lambda row: row["task_config"].pop("output_regex"), "task_config.output_regex"),
        (lambda row: row.update(method="mcp-python"), "method must be 'direct'"),
        (lambda row: row.update(messages=[]), "non-empty list"),
        (lambda row: row["messages"][0].update(type="message"), "only role and content"),
        (lambda row: row.update(expected_answer=float("nan")), "finite and numeric"),
        (lambda row: row.update(expected_answer=True), "finite and numeric"),
        (lambda row: row.update(answer_type="unsupported"), "unsupported answer_type"),
        (lambda row: row.update(answer_type="string"), "expected_answer must be a string"),
        (lambda row: row.update(expected_answer="1.5"), "finite and numeric"),
        (lambda row: row.update(answer_type="bool", expected_answer=2), "must be 0 or 1"),
        (lambda row: row["task_config"].update(output_regex="("), "invalid output_regex"),
        (lambda row: row["task_config"].update(output_regex="(one)(two)"), "exactly one capture group"),
        (lambda row: row.pop("uuid"), "uuid"),
    ],
)
def test_prepare_rejects_schema_drift(monkeypatch, tmp_path, mutate, error) -> None:
    row = _source_row()
    mutate(row)
    _patch_release(monkeypatch, tmp_path, [row])
    with pytest.raises(ValueError, match=error):
        prepare_module.prepare()
    assert not (tmp_path / "prepared/litmus-bench_benchmark.jsonl").exists()


def test_prepare_rejects_duplicate_uuids(monkeypatch, tmp_path) -> None:
    _patch_release(monkeypatch, tmp_path, [_source_row(), _source_row()])
    with pytest.raises(ValueError, match="duplicate uuid"):
        prepare_module.prepare()


@pytest.mark.parametrize("failure", ["checksum", "count"])
def test_invalid_release_does_not_replace_existing_output(monkeypatch, tmp_path, failure) -> None:
    _patch_release(monkeypatch, tmp_path, [_source_row()])
    output_path = prepare_module.prepare()
    original = output_path.read_bytes()
    if failure == "checksum":
        (tmp_path / "source.jsonl").write_text("corrupt data\n")
        error = "checksum mismatch"
    else:
        path, count, sha256 = prepare_module.RELEASE_FILE
        monkeypatch.setattr(prepare_module, "RELEASE_FILE", (path, count + 1, sha256))
        error = "has 1 rows; expected 2"
    with pytest.raises(ValueError, match=error):
        prepare_module.prepare()
    assert output_path.read_bytes() == original


def test_cache_rejects_old_modified_and_changed_release_data(monkeypatch, tmp_path) -> None:
    _patch_release(monkeypatch, tmp_path, [_source_row()])
    output_path = tmp_path / "prepared/litmus-bench_benchmark.jsonl"
    output_path.parent.mkdir()
    output_path.write_text("old benchmark\n")
    assert not prepare_module.is_prepared_data_current(output_path)
    prepare_module.prepare()
    assert prepare_module.is_prepared_data_current(output_path)
    metrics = output_path.with_name(f"{output_path.stem}_metrics.json")
    metrics.write_text("{}")
    prepare_module.prepare()
    assert metrics.exists()
    with monkeypatch.context() as patch:
        patch.setitem(prepare_module.EVAL_MAX_OUTPUT_TOKENS, None, 1024)
        assert not prepare_module.is_prepared_data_current(output_path)
        prepare_module.prepare()
        assert not metrics.exists()
    output_path.write_text("modified benchmark\n")
    assert not prepare_module.is_prepared_data_current(output_path)
    prepare_module.prepare()
    monkeypatch.setattr(prepare_module, "HF_DATASET", "nvidia/another-release")
    assert not prepare_module.is_prepared_data_current(output_path)


def test_single_subset_and_local_export_use_same_validation(monkeypatch, tmp_path) -> None:
    calls = _patch_release(monkeypatch, tmp_path, [_source_row()])
    source_path = tmp_path / "validation.jsonl"
    source_path.write_bytes((tmp_path / "source.jsonl").read_bytes())
    output_path = prepare_module.prepare(subset="direct", source_dir=str(tmp_path))
    assert output_path.name == "adme-tier5-direct_benchmark.jsonl"
    assert not calls
    assert prepare_module.is_prepared_data_current(output_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer_type", "expected", "match", "correct", "incorrect"),
    [
        ("float", 11, {"rule": "exact"}, "11", "12"),
        ("float", 1.9231974, {"rule": "abs_window", "abs_tol": 0.3}, "2.1", "3"),
        ("float", 100, {"rule": "rel_window", "rel_tol": 0.1}, "105", "120"),
        ("bool", 1, None, "1", "0"),
        ("string", "Paris", None, "  pArIs  ", "Berlin"),
    ],
)
async def test_prepared_rows_keep_verifier_semantics(answer_type, expected, match, correct, incorrect) -> None:
    row = _source_row(answer=expected)
    row["answer_type"] = answer_type
    if answer_type == "string":
        row["task_config"]["output_regex"] = r"Answer:\s*(.+)"
    if match is None:
        row["task_config"].pop("match")
    else:
        row["task_config"]["match"] = match
    prepared = json.loads(prepare_module._render_rows([row], expected_rows=1))
    server = LitmusAgentResourcesServer(
        config=LitmusAgentConfig(host="127.0.0.1", port=8080, entrypoint=""),
        server_client=MagicMock(spec=ServerClient),
    )
    for answer, expected_reward in [(correct, 1.0), (incorrect, 0.0)]:
        response = NeMoGymResponse(
            id="test-response",
            created_at=0,
            model="test",
            object="response",
            output=[
                {
                    "id": "test-message",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": f"Answer: {answer}", "annotations": []}],
                }
            ],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        )
        request = LitmusAgentVerifyRequest(response=response, **prepared)
        assert (await server.verify(request)).reward == expected_reward


def test_default_config_combines_direct_and_tier7():
    initial = OmegaConf.merge(
        OmegaConf.load(BENCHMARK_DIR / "config.yaml"), GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT
    )
    resolved = GlobalConfigDictParser().parse_no_environment(initial_global_config_dict=initial)
    assert "max_output_tokens" not in resolved.get("responses_create_params", {})
    direct = resolved.litmus_bench_benchmark_agent.responses_api_agents.simple_agent
    tier7 = resolved.litmus_tier7_agent.responses_api_agents.synclaw_agent
    assert [(d.name, d.num_repeats) for d in direct.datasets] == [("litmus-bench", 5)]
    assert [(d.name, d.num_repeats) for d in tier7.datasets] == [("litmus-tier7", 1)]
    assert direct.resources_server.name == "litmus_bench_benchmark_resources_server"
    assert tier7.resources_server.name == "litmus_tier7_resources_server"


def test_direct_config_is_discoverable_and_isolated() -> None:
    benchmark = BenchmarkConfig.from_config_path(DIRECT_CONFIG, strict=False)
    assert benchmark is not None
    assert benchmark.name == "litmus-bench"
    assert benchmark.agent_name == "litmus_bench_benchmark_agent"
    assert benchmark.num_repeats == 5
    assert benchmark.dataset.prompt_config is None
    assert benchmark.dataset.jsonl_fpath == Path("benchmarks/litmus-bench/data/litmus-bench_benchmark.jsonl")
    assert benchmark.dataset.prepare_script == Path("benchmarks/litmus-bench/prepare_direct.py")

    initial_config = OmegaConf.merge(
        OmegaConf.load(DIRECT_CONFIG), GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT
    )
    resolved = GlobalConfigDictParser().parse_no_environment(initial_global_config_dict=initial_config)
    assert "litmus_tier7_agent" not in resolved
    assert "litmus_agent" not in resolved
    assert "litmus_agent_agent" not in resolved
    resource = resolved.litmus_bench_benchmark_resources_server.resources_servers.litmus_agent
    agent = resolved.litmus_bench_benchmark_agent.responses_api_agents.simple_agent
    assert resource.verified is False
    assert agent.resources_server.name == "litmus_bench_benchmark_resources_server"
    assert len(agent.datasets) == 1
    assert agent.datasets[0].license == "CC-BY-SA-4.0 AND LicenseRef-OpenMDW-1.1"
    manifest = EnvironmentManifest.model_validate(
        OmegaConf.to_container(OmegaConf.load(BENCHMARK_DIR / "direct/manifest.yaml"))
    )
    assert manifest.licensing == agent.datasets[0].license


@pytest.mark.parametrize("config_name", ["litmus_agent", "litmus_agent_apptainer"])
def test_standalone_verifier_registers_only_examples(config_name: str) -> None:
    config = OmegaConf.load(BENCHMARK_DIR.parents[1] / f"resources_servers/litmus_agent/configs/{config_name}.yaml")
    [data] = config.litmus_agent_agent.responses_api_agents.simple_agent.datasets
    dataset = DatasetConfig.model_validate(OmegaConf.to_container(data))
    assert dataset.type == "example"
    assert dataset.jsonl_fpath == "resources_servers/litmus_agent/data/example.jsonl"


SUBSET_PREPARERS = {
    None: "prepare_direct",
    "tier12": "prepare_tier12",
    "direct": "prepare_adme_direct",
    "analogue": "prepare_adme_analogue",
    "comparison": "prepare_adme_comparison",
    "tier7": "prepare_tier7",
}


@pytest.mark.parametrize("subset", ["tier12", "direct", "analogue", "comparison"])
def test_subset_config_uses_its_own_preparation(subset: str) -> None:
    name = "config_tier12" if subset == "tier12" else f"config_adme_{subset}"
    config = OmegaConf.load(BENCHMARK_DIR / f"{name}.yaml")
    benchmark = BenchmarkConfig.from_config_path(BENCHMARK_DIR / f"{name}.yaml", strict=False)
    assert "prepare_script_args" not in config
    assert benchmark is not None
    assert benchmark.dataset.prepare_script == Path(f"benchmarks/litmus-bench/{SUBSET_PREPARERS[subset]}.py")
    assert benchmark.dataset.jsonl_fpath.name == prepare_module._output_filename(subset)
    assert benchmark.num_repeats == 5
    manifest = EnvironmentManifest.model_validate(
        # The catalog entry leaves out the config file's `config_` prefix.
        OmegaConf.to_container(OmegaConf.load(BENCHMARK_DIR / name.removeprefix("config_") / "manifest.yaml"))
    )
    assert manifest.licensing == config[benchmark.agent_name].responses_api_agents.simple_agent.datasets[0].license


def test_subset_filters_by_family_and_preserves_rows_without_match(monkeypatch, tmp_path) -> None:
    direct = _source_row(uuid="direct")
    direct["task_config"].pop("match")
    comparison = _source_row(uuid="comparison", answer=1)
    comparison.update(question_family="tier5_admet_comparison", answer_type="bool")
    comparison["task_config"].pop("match")
    _patch_release(monkeypatch, tmp_path, [direct, comparison])
    monkeypatch.setattr(
        prepare_module,
        "SUBSET_FAMILIES",
        {
            "direct": {"tier5_admet_direct": 1},
            "comparison": {"tier5_admet_comparison": 1},
        },
    )
    for subset, source in [("direct", direct), ("comparison", comparison)]:
        output = prepare_module.prepare(subset=subset)
        expected = source | source["task_config"] | {"task_id": source["uuid"], "dataset": "litmus_bench_v0.3"}
        expected["responses_create_params"] = {"input": expected.pop("messages"), "max_output_tokens": 8192}
        assert json.loads(output.read_text()) == expected
        assert prepare_module.is_prepared_data_current(output)


def test_unexpected_question_family_cannot_silently_disappear(monkeypatch, tmp_path) -> None:
    row = _source_row()
    row["question_family"] = "unknown"
    _patch_release(monkeypatch, tmp_path, [row])
    with pytest.raises(ValueError, match="question family counts"):
        prepare_module.prepare(subset="direct")


@pytest.mark.parametrize("subset", ["tier12", "direct", "analogue", "comparison"])
def test_examples_follow_release_schema_and_subset(subset: str) -> None:
    name = "litmus-tier12" if subset == "tier12" else f"adme-tier5-{subset}"
    path = BENCHMARK_DIR / "data/examples" / f"{name}_example.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        assert row["dataset"] == "litmus_bench_v0.3"
        assert row["task_id"] == row["uuid"]
        assert "uuid" not in row["metadata"]
    source = []
    for row in rows:
        item = {key: row[key] for key in (prepare_module.REQUIRED_FIELDS - {"messages"}) | {"uuid"}}
        item["messages"] = row["responses_create_params"]["input"]
        source.append(item)
    rendered = prepare_module._render_rows(source, expected_rows=10)
    assert [json.loads(line) for line in rendered.splitlines()] == rows
    assert all(row["question_family"] in prepare_module.SUBSET_FAMILIES[subset] for row in rows)
    assert all("agent_ref" not in row for row in rows)
    if subset == "tier12":
        assert sum(row["question_family"] == "tier1_rdkit" for row in rows) == 5


def test_unknown_subset_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown Litmus-Bench subset"):
        prepare_module.prepare(subset="unknown")


def test_tier7_cache_is_stale_without_synclaw(monkeypatch, tmp_path):
    path = tmp_path / prepare_module._output_filename("tier7")
    path.write_text("{}")
    path.with_suffix(".source.json").write_text("{}")
    monkeypatch.setattr(prepare_module, "_synclaw_version", MagicMock(side_effect=PackageNotFoundError("synclaw")))
    assert not prepare_module.is_prepared_data_current(path)


def test_tier7_uses_synclaw_project_and_agent():
    benchmark = BenchmarkConfig.from_config_path(BENCHMARK_DIR / "config_tier7.yaml", strict=False)
    assert benchmark.agent_name == "litmus_tier7_agent"
    assert benchmark.dataset.prepare_project == Path("resources_servers/synclaw")
    assert benchmark.dataset.jsonl_fpath.name == prepare_module._output_filename("tier7")
    assert benchmark.num_repeats == 1
    manifest = EnvironmentManifest.model_validate(
        OmegaConf.to_container(OmegaConf.load(BENCHMARK_DIR / "tier7/manifest.yaml"))
    )
    assert manifest.agent_server == "synclaw_agent"
    assert manifest.resources_server == "synclaw"


@pytest.mark.parametrize("subset", list(SUBSET_PREPARERS))
def test_subset_preparer_ignores_subset_of_another_benchmark(monkeypatch, subset: str | None) -> None:
    # Gym passes a run's top-level prepare_script_args to every benchmark it prepares, whoever set them.
    module = importlib.import_module(f"benchmarks.litmus-bench.{SUBSET_PREPARERS[subset]}")
    calls = []
    monkeypatch.setattr(module, "prepare_subset", lambda **kwargs: calls.append(kwargs) or Path("out.jsonl"))

    assert module.prepare(subset="other", source_dir="/src") == Path("out.jsonl")
    assert calls == [{"subset": subset, "source_dir": "/src"}]
    assert module.is_prepared_data_current is prepare_module.is_prepared_data_current


def test_benchmark_configs_use_dedicated_preparers() -> None:
    configs = sorted(BENCHMARK_DIR.glob("config*.yaml"))
    shared = [path.name for path in configs if "litmus-bench/prepare.py" in path.read_text()]
    assert not shared
    assert not [path.name for path in configs if "prepare_script_args" in path.read_text()]


def test_direct_preparation_checks_but_never_dispatches_tier7(monkeypatch, tmp_path):
    direct = _source_row()
    tier7 = _source_row(uuid="route", answer="CCO")
    tier7.update(question_family="tier7_synclaw", method="agentic", answer_type="string")
    tier7["metadata"]["synclaw"] = {"synclaw_version": "v0.1.1"}
    tier7["task_config"] = dict(
        target_smiles="CCO",
        excluded_tools=[],
        max_turns=2,
        max_tool_calls=3,
        max_model_len=8192,
        max_tokens=100,
    )
    tier7["messages"].insert(0, {"role": "system", "content": "Plan"})
    _patch_release(monkeypatch, tmp_path, [direct, tier7])
    monkeypatch.setattr(
        prepare_module, "SUBSET_FAMILIES", {"direct": {"tier5_admet_direct": 1}, "tier7": {"tier7_synclaw": 1}}
    )
    assert json.loads(prepare_module.prepare().read_text())["task_id"] == direct["uuid"]
    monkeypatch.setattr(prepare_module, "TRAIN_FILE", prepare_module.RELEASE_FILE)
    monkeypatch.setattr(prepare_module, "TRAIN_COUNTS", {"tier5_admet_direct": 1, "tier7_synclaw": 1})
    prepare_module.prepare_train(direct_only=True)
    output = prepare_module.DATA_DIR / "litmus-direct_train.jsonl"
    assert json.loads(output.read_text())["task_id"] == direct["uuid"]
    assert not (prepare_module.DATA_DIR / "litmus-tier7_train.jsonl").exists()

    del tier7["task_config"]["target_smiles"]
    with pytest.raises(ValueError, match="target_smiles"):
        prepare_module._render_rows([tier7], expected_rows=1)


def test_direct_training_omits_direct_output_limit(monkeypatch, tmp_path):
    _patch_release(monkeypatch, tmp_path, [_source_row()])
    monkeypatch.setattr(prepare_module, "TRAIN_FILE", prepare_module.RELEASE_FILE)
    monkeypatch.setattr(prepare_module, "TRAIN_COUNTS", {"tier5_admet_direct": 1})
    prepare_module.prepare_train()
    row = json.loads((prepare_module.DATA_DIR / "litmus-direct_train.jsonl").read_text())
    assert "max_output_tokens" not in row["responses_create_params"]


def test_training_invalidates_metrics_only_for_changed_rows(monkeypatch, tmp_path):
    _patch_release(monkeypatch, tmp_path, [_source_row()])
    monkeypatch.setattr(prepare_module, "TRAIN_FILE", prepare_module.RELEASE_FILE)
    monkeypatch.setattr(prepare_module, "TRAIN_COUNTS", {"tier5_admet_direct": 1})
    prepare_module.prepare_train(direct_only=True)
    metrics = prepare_module.DATA_DIR / "litmus-direct_train_metrics.json"
    metrics.write_text("{}")
    prepare_module.prepare_train(direct_only=True)
    assert metrics.exists()
    _patch_release(monkeypatch, tmp_path, [_source_row(answer=2.9231974)])
    monkeypatch.setattr(prepare_module, "TRAIN_FILE", prepare_module.RELEASE_FILE)
    prepare_module.prepare_train(direct_only=True)
    assert not metrics.exists()


def test_training_config_binds_each_dataset_to_its_own_agent():
    config = OmegaConf.merge(
        OmegaConf.load(BENCHMARK_DIR / "config_train.yaml"), GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT
    )
    resolved = GlobalConfigDictParser().parse_no_environment(initial_global_config_dict=config)
    for agent, kind, name in [
        ("litmus_agent_agent", "simple_agent", "litmus-direct"),
        ("synclaw_agent", "synclaw_agent", "litmus-tier7"),
    ]:
        [data] = resolved[agent].responses_api_agents[kind].datasets
        dataset = DatasetConfig.model_validate(OmegaConf.to_container(data))
        assert dataset.type == "train"
        if name == "litmus-direct":
            assert dataset.license == "CC-BY-SA-4.0 AND LicenseRef-OpenMDW-1.1"
        assert dataset.jsonl_fpath == f"benchmarks/litmus-bench/data/{name}_train.jsonl"
