# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import copy
import json
import math
import os
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ConfigDict, Field, ValidationError

from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.evaluation_score import EvaluationScore
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.environment.evaluation_contract import resolve_evaluation_contract, validate_score_mode
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
from nemo_gym.rollouts.rollout_collection import (
    RolloutAggregationConfig,
    RolloutAggregationHelper,
    RolloutCollectionConfig,
    RolloutCollectionHelper,
    _CompletedRollout,
    _normalize_rollout_outcome,
    _shard_record,
)
from nemo_gym.rollouts.rollout_outcomes import RolloutFailureRecord
from nemo_gym.rollouts.rollout_records import coverage_path_for
from nemo_gym.rollouts.rollout_recovery import RunManifest, manifest_path_for
from nemo_gym.rollouts.rollout_store import RolloutStore
from nemo_gym.server_runtime.base_resources_server import BaseVerifyResponse
from nemo_gym.server_runtime.evaluation_contract import install_score_contract
from tests.unit_tests.environment.test_environment_validation import _asset
from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, failing_row, install_fake_server_client


@pytest.fixture
def selected(tmp_path):
    path = _asset(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["reward"] = {"mode": "evaluation_only"}
    path.write_text(yaml.safe_dump(raw))
    config = OmegaConf.load(path.parent / "config.yaml")
    config.policy_model = {
        "responses_api_models": {
            "vllm_model": {
                "model": "synthetic",
                "base_url": "https://synthetic.invalid/v1",
                "api_key": "synthetic-not-a-credential",
            }
        }
    }
    config.evaluation_manifest_path = str(path)
    return path, config


def _app(config, worker="demo_resources", *, raw=False):
    app = FastAPI()

    @app.get("/verify", response_model=None if raw else BaseVerifyResponse)
    def verify():
        payload = dict(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="synthetic"),
            response=NeMoGymResponse.model_construct(id="synthetic", output=[]),
            reward=EvaluationScore.from_number(float("nan")),
        )
        if raw:
            return {"reward": payload["reward"].model_dump()}
        return BaseVerifyResponse(**payload)

    install_score_contract(app, config, worker)
    return app


def test_default_worker_does_not_buffer_json_and_collector_rejects_raw_tag():
    app = FastAPI()

    @app.get("/health")
    def health():
        return Response(content=b"{not-json", media_type="application/json")

    tagged = EvaluationScore.from_number(1).model_dump()
    for route in ("/verify", "/run", "/ng-rollout/0/v1/responses"):
        app.add_api_route(route, lambda: {"reward": tagged}, methods=["GET"])
    install_score_contract(app, {}, "bounded_worker")
    assert not app.user_middleware
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/health").content == b"{not-json"
        for route in ("/verify", "/run", "/ng-rollout/0/v1/responses"):
            response = client.get(route)
            assert response.status_code == 200
            with pytest.raises(ValueError, match="trusted manifest binding"):
                _normalize_rollout_outcome(
                    {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "bounded_worker"}},
                    response.json(),
                )


@pytest.mark.asyncio
async def test_unselected_raw_http_tag_is_terminal_unscored_in_collector_store(tmp_path, monkeypatch):
    app = FastAPI()
    tagged = EvaluationScore.from_number(float("nan")).model_dump()

    @app.post("/run")
    def run():
        return {"reward": tagged, "response": {}}

    install_score_contract(app, {}, "my_agent")
    with TestClient(app) as http:
        reply = http.post("/run")
    assert reply.status_code == 200
    server = install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, reply.json())))
    server.global_config_dict = OmegaConf.create(
        {
            "my_agent": {"responses_api_agents": {"impl": {}}},
            "my_environment_server": {
                "environment_servers": {"single_agent_turn_legacy": {"agent_server": {"name": "my_agent"}}}
            },
        }
    )
    row = failing_row(0)
    source = tmp_path / "synthetic.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "results.jsonl"

    def prepare():
        return [row], RunManifest.create(source, [row], {}, server.global_config_dict)

    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        allocated = store.pending(3)[0]
        store.record_dispatch(allocated)
        _, outcome = await next(RolloutCollectionHelper().run_outcomes([allocated]))
        assert isinstance(outcome, RolloutFailureRecord)
        assert outcome.exception_type == "InvalidRolloutResult"
        assert outcome.failure.failure_kind == "environment_protocol_violation"
        assert outcome.failure.terminal is True
        record = _shard_record(
            _CompletedRollout(allocated, outcome, None),
            run_id=store.manifest.run_id,
            global_config=server.global_config_dict,
            agent_name="my_agent",
        )
        assert "reward" not in record and "evaluation_score" not in json.dumps(record)
        store.record_outcome(record)
        assert output.read_bytes() == b""
        assert store.coverage()["measured"] == 0
        assert store.coverage()["failed"] == 1
    assert RolloutStore.read(output).selected("success") == []


@pytest.mark.parametrize("source_name", ["manifest", "config"])
def test_cached_source_validation_rejects_same_size_restored_mtime_edit(selected, source_name):
    path, config = selected
    contract = resolve_evaluation_contract(config)
    contract.validate_sources()
    contract.validate_sources()
    source = path if source_name == "manifest" else path.parent / "config.yaml"
    before = source.stat()
    original = source.read_bytes()
    if source_name == "manifest":
        changed = original.replace(b"evaluation_only", b"evaluation_onlx", 1)
    else:
        changed = original.replace(b"grading_mode: exact", b"grading_mode: exaxt", 1)
    assert changed != original and len(changed) == len(original)
    source.write_bytes(changed)
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert source.stat().st_mtime_ns == before.st_mtime_ns
    assert source.stat().st_ctime_ns != before.st_ctime_ns
    with pytest.raises(ConfigError, match="content changed"):
        contract.validate_sources()


def test_unchanged_selected_source_is_parsed_once_across_scored_rows(selected, monkeypatch):
    import nemo_gym.core.evaluation_contract as boundary

    _, config = selected
    contract = resolve_evaluation_contract(config)
    original = boundary.load_evaluation_contract
    calls = []

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(boundary, "load_evaluation_contract", counted)
    for value in (1, 2, 3):
        validate_score_mode({"reward": EvaluationScore.from_number(value).model_dump()}, contract)
    assert len(calls) == 1


def test_selected_contract_ignores_non_server_config_lists(selected):
    path, config = selected
    config.config_paths = [str(path.parent / "config.yaml")]
    contract = resolve_evaluation_contract(config)
    assert contract.agent_name == "demo_agent"
    assert contract.resources_name == "demo_resources"


def test_cached_static_contract_rechecks_source_after_comparison(selected, monkeypatch):
    import nemo_gym.core.evaluation_contract as boundary

    path, config = selected
    contract = resolve_evaluation_contract(config)
    contract.validate_sources()
    original = boundary._validated_source_contract

    def edit_between_hashes(*args):
        actual = original(*args)
        path.write_bytes(path.read_bytes() + b"\n# synthetic drift\n")
        return actual

    monkeypatch.setattr(boundary, "_validated_source_contract", edit_between_hashes)
    with pytest.raises(ConfigError, match="changed during validation"):
        contract.validate_sources()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["count_failure_classes_as_zero", "count_missing_rollouts_as_zero"])
async def test_selected_zero_fill_is_rejected_before_collection_or_aggregate(selected, tmp_path, monkeypatch, flag):
    import nemo_gym.rollouts.rollout_collection as collection

    _, config = selected
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "demo_agent"}}
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "results.jsonl"
    options = {flag: ["judge_failed"] if flag == "count_failure_classes_as_zero" else True}
    client = SimpleNamespace(global_config_dict=config)
    monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda *_: client)
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: config)
    with pytest.raises(ConfigError, match="cannot count failures or missing outcomes as zero"):
        await RolloutCollectionHelper()._run_locked_from_config(
            RolloutCollectionConfig(input_jsonl_fpath=str(source), output_jsonl_fpath=str(output), **options)
        )
    assert not output.exists()

    def prepare():
        return [row], RunManifest.create(source, [row], {}, config)

    with RolloutStore.start_or_resume(output, prepare, resume=False):
        pass
    with pytest.raises(ConfigError, match="cannot count failures or missing outcomes as zero"):
        await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(
                input_glob=str(output),
                output_jsonl_fpath=str(output),
                merge_shards=False,
                disable_health_check=True,
                **options,
            )
        )
    assert output.read_bytes() == b""


def test_cli_benchmark_selection_binds_only_selected_evaluation_manifest(selected, monkeypatch):
    import nemo_gym.core.evaluation_contract as boundary
    from nemo_gym.cli import main

    path, _ = selected
    monkeypatch.setattr(boundary, "component_search_roots", lambda: [path.parents[2]])
    monkeypatch.setattr(main, "asset_config_path", lambda _flag, _name: str(path.parent / "config.yaml"))
    tokens = main.BENCHMARK.translate_to_hydra(argparse.Namespace(benchmark=["synthetic"]))
    assert tokens == [
        f"+config_paths=[{path.parent / 'config.yaml'}]",
        f"+evaluation_manifest_path={main._hydra_quote('environments/demo/manifest.yaml')}",
    ]
    with pytest.raises(ValueError, match="selected on its own"):
        main.BENCHMARK.translate_to_hydra(argparse.Namespace(benchmark=["synthetic", "other"]))
    raw = yaml.safe_load(path.read_text())
    raw["reward"] = {"range": [0, 1], "higher_is_better": True}
    path.write_text(yaml.safe_dump(raw))
    assert main.BENCHMARK.translate_to_hydra(argparse.Namespace(benchmark=["synthetic"])) == [
        f"+config_paths=[{path.parent / 'config.yaml'}]"
    ]


def test_manifest_contract_survives_byte_identical_worker_checkout_relocation(selected, tmp_path, monkeypatch):
    import nemo_gym.core.evaluation_contract as boundary

    path, config = selected
    controller_root = path.parents[2]
    monkeypatch.setattr(boundary, "component_search_roots", lambda: [controller_root])
    contract = resolve_evaluation_contract(config)
    assert contract.manifest_path == "environments/demo/manifest.yaml"
    worker_root = tmp_path / "worker"
    shutil.copytree(controller_root / "environments", worker_root / "environments")
    monkeypatch.setattr(boundary, "component_search_roots", lambda: [worker_root])
    contract.validate_sources()
    worker_config = copy.deepcopy(config)
    worker_config.evaluation_manifest_path = contract.manifest_path
    assert resolve_evaluation_contract(worker_config) == contract
    (worker_root / contract.manifest_path).write_text(path.read_text() + "\n# synthetic drift\n")
    with pytest.raises(ConfigError, match="content changed"):
        contract.validate_sources()


def test_actual_validated_selection_worker_collector_store_and_recovery(selected, tmp_path):
    path, config = selected
    contract = resolve_evaluation_contract(config)
    assert contract.agent_name == "demo_agent" and contract.resources_name == "demo_resources"
    with TestClient(_app(config)) as client:
        response = client.get("/verify")
    assert response.status_code == 200
    reward = response.json()["reward"]
    assert math.isnan(EvaluationScore.model_validate(reward).to_number())
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "demo_agent"}}
    source = tmp_path / "synthetic.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "results.jsonl"

    def prepare():
        return [row], RunManifest.create(source, [row], {}, config)

    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        allocated = store.pending(3)[0]
        store.record_dispatch(allocated)
        reply = {"reward": reward, "response": {}}
        normalized = _normalize_rollout_outcome(allocated, copy.deepcopy(reply), score_contract=contract)
        record = _shard_record(
            _CompletedRollout(allocated, normalized, None),
            run_id=store.manifest.run_id,
            global_config=config,
            agent_name="demo_agent",
        )
        store.record_outcome(record)
        assert store.settled(allocated)
        assert store.coverage()["measured"] == 1
        assert store.coverage()["unscored"] == 0
    recovered = RolloutStore.read(output)
    assert recovered.selected("success")[0]["reward"] == reward
    assert recovered.manifest.evaluation_contracts["0-0"] == contract
    from nemo_gym.rollouts.health.types import _WorkerInput
    from nemo_gym.rollouts.rollout_health import _index_jsonl, _worker

    line = _index_jsonl([output])[0]
    assert _worker(_WorkerInput(line, frozenset())).scored is True

    before = output.read_bytes()
    path.write_text(path.read_text() + "\n# synthetic source drift\n")
    with pytest.raises(ConfigError, match="content changed"):
        RolloutStore.read(output)
    with pytest.raises(ConfigError):
        RolloutStore.start_or_resume(output, prepare, resume=True, allow_unsafe=True)
    assert output.read_bytes() == before


@pytest.mark.parametrize("raw", [False, True])
def test_missing_selection_and_wrong_worker_fail_before_outbound_score(selected, raw):
    _, config = selected
    for wrong in ("unrelated_worker", None):
        live = copy.deepcopy(config)
        if wrong is None:
            del live.evaluation_manifest_path
        with TestClient(
            _app(live, worker=wrong or "demo_resources", raw=raw), raise_server_exceptions=False
        ) as client:
            response = client.get("/verify")
        if raw:
            assert response.status_code == 200
            with pytest.raises(ValueError, match="trusted manifest binding"):
                _normalize_rollout_outcome(
                    {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "demo_agent"}},
                    response.json(),
                )
        else:
            assert response.status_code == 500
            assert "evaluation_score" not in response.text


def test_actual_validation_rejects_component_mismatch_and_bounded_selection(selected):
    path, config = selected
    config.demo_resources.resources_servers = {"other_impl": {}}
    with pytest.raises(ConfigError, match="component mapping"):
        resolve_evaluation_contract(config)
    config.demo_resources.resources_servers = {"demo": {}}
    raw = yaml.safe_load(path.read_text())
    raw["reward"] = {"range": [0, 1], "higher_is_better": True}
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="not evaluation_only"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_rejects_manifest_missing_static_required_field(selected):
    from nemo_gym.environment.evaluation_contract import load_evaluation_contract
    from nemo_gym.environment.manifest import ManifestError

    path, config = selected
    raw = yaml.safe_load(path.read_text())
    del raw["name"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ManifestError, match="name"):
        load_evaluation_contract(path)
    with pytest.raises(ConfigError, match="Invalid selected evaluation manifest"):
        resolve_evaluation_contract(config)
    with pytest.raises(ConfigError, match="Invalid selected evaluation manifest"):
        install_score_contract(FastAPI(), config, "demo_resources")


def test_direct_config_worker_rejects_wrong_catalog_identity(selected):
    path, config = selected
    raw = yaml.safe_load(path.read_text())
    raw["name"] = "unrelated"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="catalog path"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_rejects_stale_grading_mode(selected):
    path, config = selected
    raw = yaml.safe_load(path.read_text())
    raw["grading_mode"] = "manual"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="grading_mode"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_rejects_runtime_grading_override(selected):
    _, config = selected
    config.demo_resources.resources_servers.demo.grading_mode = "manual"
    with pytest.raises(ConfigError, match="grading_mode"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_rejects_stale_model_route(selected):
    path, config = selected
    raw = yaml.safe_load(path.read_text())
    raw["model_server"] = "unrelated_model"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="model_server"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_rejects_dataset_and_driver_drift(selected):
    path, config = selected
    raw = yaml.safe_load(path.read_text())
    raw["datasets"][0]["jsonl_fpath"] = "environments/demo/data/unrelated.jsonl"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="datasets"):
        resolve_evaluation_contract(config)

    raw["datasets"][0]["jsonl_fpath"] = "environments/demo/data/example.jsonl"
    path.write_text(yaml.safe_dump(raw))
    config.demo_agent.responses_api_agents.simple_agent.datasets[
        0
    ].jsonl_fpath = "environments/demo/data/unrelated.jsonl"
    with pytest.raises(ConfigError, match="datasets"):
        resolve_evaluation_contract(config)
    config.demo_agent.responses_api_agents.simple_agent.datasets[
        0
    ].jsonl_fpath = "environments/demo/data/example.jsonl"

    config.rollout_collection_driver = "environments.demo.rollout_driver:run_rollout_collection"
    with pytest.raises(ConfigError, match="rollout_driver"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_rejects_stale_source_driver(selected):
    path, config = selected
    with (path.parent / "config.yaml").open("a") as source:
        source.write("rollout_collection_driver: environments.demo.rollout_driver:run_rollout_collection\n")
    with pytest.raises(ConfigError, match="rollout_driver"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_accepts_resolved_dataset_interpolation(selected):
    path, config = selected
    config_path = path.parent / "config.yaml"
    original = config_path.read_text()
    config_path.write_text(
        "fixture_data_path: environments/demo/data/example.jsonl\n"
        + original.replace(
            "jsonl_fpath: environments/demo/data/example.jsonl",
            "jsonl_fpath: ${fixture_data_path}",
        )
    )
    config.fixture_data_path = "environments/demo/data/example.jsonl"
    config.demo_agent.responses_api_agents.simple_agent.datasets[0].jsonl_fpath = "${fixture_data_path}"
    assert resolve_evaluation_contract(config).mode == "evaluation_only"


def test_direct_config_worker_accepts_resolved_grading_interpolation(selected):
    path, config = selected
    config_path = path.parent / "config.yaml"
    config_path.write_text(
        "fixture_grading_mode: exact\n"
        + config_path.read_text().replace("grading_mode: exact", "grading_mode: ${fixture_grading_mode}")
    )
    config.fixture_grading_mode = "exact"
    config.demo_resources.resources_servers.demo.grading_mode = "${fixture_grading_mode}"
    assert resolve_evaluation_contract(config).mode == "evaluation_only"


def test_direct_config_worker_rejects_ambiguous_dataset_agent(selected):
    path, config = selected
    config_path = path.parent / "config.yaml"
    config_path.write_text(
        config_path.read_text()
        + "\nother_agent:\n  responses_api_agents:\n    other_impl:\n"
        + "      datasets:\n        - name: other\n          type: example\n"
        + "          jsonl_fpath: environments/demo/data/other.jsonl\n"
    )
    with pytest.raises(ConfigError, match="dataset-bearing agent"):
        resolve_evaluation_contract(config)


def test_direct_config_worker_rejects_runtime_ambiguous_dataset_agent(selected):
    _, config = selected
    config.other_agent = {
        "responses_api_agents": {
            "other_impl": {
                "datasets": [{"name": "other", "type": "example", "jsonl_fpath": "environments/demo/data/other.jsonl"}]
            }
        }
    }
    with pytest.raises(ConfigError, match="dataset-bearing agent"):
        resolve_evaluation_contract(config)


def test_selected_resources_datasets_bind_one_routed_agent(selected):
    path, config = selected
    config_path = path.parent / "config.yaml"
    raw = yaml.safe_load(config_path.read_text())
    datasets = raw["demo_agent"]["responses_api_agents"]["simple_agent"].pop("datasets")
    raw["demo_resources"]["resources_servers"]["demo"]["datasets"] = datasets
    config_path.write_text(yaml.safe_dump(raw))
    del config.demo_agent.responses_api_agents.simple_agent.datasets
    config.demo_resources.resources_servers.demo.datasets = datasets
    contract = resolve_evaluation_contract(config)
    assert contract.datasets_owner_name == "demo_resources"
    config.other_agent = {
        "responses_api_agents": {
            "other_impl": {"resources_server": {"type": "resources_servers", "name": "demo_resources"}}
        }
    }
    with pytest.raises(ConfigError, match="one routed agent"):
        resolve_evaluation_contract(config)


def test_selected_auxiliary_model_route_cannot_drift(selected):
    path, config = selected
    config_path = path.parent / "config.yaml"
    raw = yaml.safe_load(config_path.read_text())
    raw["demo_agent"]["responses_api_agents"]["simple_agent"]["mark_model_server"] = {
        "type": "responses_api_models",
        "name": "synthetic_mark",
    }
    config_path.write_text(yaml.safe_dump(raw))
    config.demo_agent.responses_api_agents.simple_agent.mark_model_server = raw["demo_agent"]["responses_api_agents"][
        "simple_agent"
    ]["mark_model_server"]
    contract = resolve_evaluation_contract(config)
    assert ("demo_agent", "mark_model_server", "responses_api_models", "synthetic_mark") in contract.model_routes
    config.demo_agent.responses_api_agents.simple_agent.mark_model_server.name = "other_mark"
    with pytest.raises(ConfigError, match="model routes"):
        resolve_evaluation_contract(config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("agent", "other_agent", "different agent"), ("taskset", "bogus", "taskset-routed")],
)
def test_direct_config_worker_rejects_unsupported_dataset_routes(selected, field, value, message):
    path, config = selected
    config_path = path.parent / "config.yaml"
    raw = yaml.safe_load(config_path.read_text())
    raw["demo_agent"]["responses_api_agents"]["simple_agent"]["datasets"][0][field] = value
    config_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=message):
        resolve_evaluation_contract(config)

    del raw["demo_agent"]["responses_api_agents"]["simple_agent"]["datasets"][0][field]
    config_path.write_text(yaml.safe_dump(raw))
    config.demo_agent.responses_api_agents.simple_agent.datasets[0][field] = value
    with pytest.raises(ConfigError, match=message):
        resolve_evaluation_contract(config)


def test_unbound_run_and_forged_mode_rejected_before_append(selected, tmp_path):
    _, config = selected
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "demo_agent"}}
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    del config.evaluation_manifest_path
    output = tmp_path / "unbound.jsonl"

    def prepare():
        return [row], RunManifest.create(source, [row], {}, config)

    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        allocated = store.pending(3)[0]
        store.record_dispatch(allocated)
        forged = allocated | {"reward": EvaluationScore.from_number(0).model_dump(), "reward_mode": "evaluation_only"}
        with pytest.raises(ConfigError, match="trusted manifest binding"):
            store.record_outcome(forged)
        with pytest.raises(ValueError, match="trusted manifest binding"):
            _normalize_rollout_outcome(allocated, forged)
        assert output.read_bytes() == b"" and not store.settled(allocated)
    assert "evaluation_contracts" not in json.loads(manifest_path_for(output).read_bytes())


def test_failure_label_cannot_launder_a_tagged_score(selected):
    _, config = selected
    tagged = EvaluationScore.from_number(float("nan")).model_dump()
    for contract in (None, resolve_evaluation_contract(config)):
        with pytest.raises(ConfigError, match="failed rollout"):
            validate_score_mode({"reward": tagged, "_ng_failure_class": "synthetic_failure"}, contract)


def test_forged_contract_cannot_authorize_bounded_manifest(selected):
    from nemo_gym.core.evaluation_contract import EvaluationContract

    path, config = selected
    contract = resolve_evaluation_contract(config)
    raw = yaml.safe_load(path.read_text())
    raw["reward"] = {"range": [0, 1], "higher_is_better": True}
    path.write_text(yaml.safe_dump(raw))
    import hashlib

    forged = EvaluationContract.model_validate(
        contract.model_dump() | {"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    )
    with pytest.raises(ConfigError, match="not evaluation_only"):
        validate_score_mode({"reward": EvaluationScore.from_number(0).model_dump()}, forged)
    with pytest.raises(ConfigError, match="not evaluation_only"):
        install_score_contract(FastAPI(), config, "demo_resources")


def test_deserialized_contract_cannot_change_component_authority(selected):
    from nemo_gym.core.evaluation_contract import EvaluationContract

    _, config = selected
    contract = resolve_evaluation_contract(config)
    forged = EvaluationContract.model_validate(contract.model_dump() | {"agent_name": "unrelated_agent"})
    with pytest.raises(ConfigError, match="does not match source"):
        validate_score_mode({"reward": EvaluationScore.from_number(0).model_dump()}, forged)
    widened = EvaluationContract.model_validate(
        contract.model_dump() | {"environment_names": ["unrelated_environment"]}
    )
    assert not contract.owns({"_ng_environment_server": "unrelated_environment"})
    assert widened.owns({"_ng_environment_server": "unrelated_environment"})
    with pytest.raises(ConfigError, match="does not match source"):
        widened.validate_sources()


def test_unscored_failure_rejects_selected_source_drift_before_store_append(selected, tmp_path):
    path, config = selected
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "demo_agent"}}
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "results.jsonl"

    def prepare():
        return [row], RunManifest.create(source, [row], {}, config)

    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        allocated = store.pending(3)[0]
        store.record_dispatch(allocated)
        path.write_text(path.read_text() + "\n# changed after dispatch\n")
        with pytest.raises(ConfigError, match="content changed"):
            store.record_outcome(allocated | {"reward": None, "_ng_failure_class": "judge_failed"})
        assert not store.settled(allocated)
        assert output.read_bytes() == b""


def test_bound_failure_response_retains_unscored_outcome(selected):
    from nemo_gym.server_runtime.evaluation_contract import worker_score_contract

    class FailedVerifyResponse(BaseVerifyResponse):
        model_config = ConfigDict(extra="allow")
        reward: float | EvaluationScore | None = Field(default=None, exclude=True)
        failure_class: str = Field(alias="_ng_failure_class")

    _, config = selected
    token = worker_score_contract.set(resolve_evaluation_contract(config))
    payload = {
        "responses_create_params": NeMoGymResponseCreateParamsNonStreaming(input="synthetic"),
        "response": NeMoGymResponse.model_construct(id="synthetic", output=[]),
        "_ng_failure_class": "synthetic_failure",
    }
    try:
        failure = FailedVerifyResponse(**payload)
        assert failure.reward is None
        assert failure.model_dump(mode="json", by_alias=True)["_ng_failure_class"] == "synthetic_failure"
        with pytest.raises(ValidationError, match="failed rollout"):
            FailedVerifyResponse(**payload, reward=EvaluationScore.from_number(0))
    finally:
        worker_score_contract.reset(token)


@pytest.mark.asyncio
async def test_bound_completion_manual_aggregation_and_native_finite_wire(selected, tmp_path, monkeypatch):
    _, config = selected
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "agent_ref": {"name": "demo_agent"}}
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "results.jsonl"
    calls = []

    async def post(**kwargs):
        import orjson

        calls.append(kwargs)
        metrics = compute_aggregate_metrics(
            kwargs["json"].verify_responses,
            compute_metrics_fn=lambda tasks: {"native/mean": 1.0, "native/count": len(tasks)},
            get_key_metrics_fn=dict,
        )

        class Reply:
            ok = True

            async def read(self):
                return orjson.dumps(metrics.model_dump())

        return Reply()

    import nemo_gym.rollouts.rollout_collection as collection

    monkeypatch.setattr(
        collection,
        "setup_server_client_utils",
        lambda *args, **kwargs: SimpleNamespace(global_config_dict=config, post=post),
    )
    monkeypatch.setattr(collection, "get_exporters", lambda: [])
    monkeypatch.setattr(collection, "is_metrics_exporter_active", lambda: False)

    def prepare():
        return [row], RunManifest.create(source, [row], {}, config)

    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        allocated = store.pending(3)[0]
        store.record_dispatch(allocated)
        reply = {"reward": EvaluationScore.from_number(1.0).model_dump(), "response": {}}
        record = _shard_record(
            _CompletedRollout(allocated, reply, None),
            run_id=store.manifest.run_id,
            global_config=config,
            agent_name="demo_agent",
        )
        for bad in (record | {"reward": 1.0}, record | {"agent_ref": {"name": "forged"}}):
            with pytest.raises(ConfigError):
                store.record_outcome(bad)
            assert output.read_bytes() == b""
        store.record_outcome(record)
        complete = await RolloutCollectionHelper()._write_agent_complete(
            group_name="demo_environment_server",
            keys={(0, 0)},
            output_fpath=output,
            samples={"demo_environment_server": {"agent_ref": {"name": "demo_agent"}}},
            store=store,
            config=RolloutCollectionConfig(input_jsonl_fpath=str(source), output_jsonl_fpath=str(output)),
        )
        assert complete is not None and complete.is_file()
    await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(output),
            output_jsonl_fpath=str(output),
            merge_shards=False,
            disable_health_check=True,
        )
    )
    coverage = json.loads(coverage_path_for(output.with_stem(output.stem + "_aggregate")).read_text())
    assert (coverage["measured"], coverage["unscored"], coverage["scored"], coverage["complete"]) == (1, 0, 1, True)
    from nemo_gym.utils.path_utils import aggregate_metrics_path_for

    aggregate = json.loads(aggregate_metrics_path_for(output).read_text())
    assert aggregate[0]["key_metrics"]["native/mean"] == 1.0
    assert type(aggregate[0]["key_metrics"]["native/count"]) is int
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_selected_aggregation_keeps_binding_with_incomplete_controls(selected, tmp_path, monkeypatch):
    import nemo_gym.rollouts.rollout_collection as collection

    _, config = selected
    contract = resolve_evaluation_contract(config)
    bindings = {("run", "0-0"): contract}
    result = {"reward": EvaluationScore.from_number(float("inf")).model_dump()}
    captured = []

    async def aggregate_entries(results, rows, *, evaluation_bindings, timeout_s):
        captured.append((results, rows, evaluation_bindings, timeout_s))
        return [], None

    def unexpected_export(_metrics):
        pytest.fail("incomplete aggregation exported an accepted score")

    helper = RolloutCollectionHelper()
    monkeypatch.setattr(helper, "_aggregate_entries", aggregate_entries)
    monkeypatch.setattr(collection, "export_metrics", unexpected_export)
    output = tmp_path / "output.jsonl"
    metrics = await helper._call_aggregate_metrics(
        [result],
        [result],
        output,
        evaluation_bindings=bindings,
        export=False,
        timeout_s=0.01,
    )

    assert metrics is not None and metrics.is_file()
    assert captured == [([result], [result], bindings, 0.01)]


@pytest.mark.asyncio
async def test_incomplete_selected_run_reaggregates_without_export(selected, tmp_path, monkeypatch):
    import orjson

    import nemo_gym.rollouts.rollout_collection as collection

    _, config = selected
    rows = [
        {"_ng_task_index": index, "_ng_rollout_index": 0, "agent_ref": {"name": "demo_agent"}} for index in range(2)
    ]
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "results.jsonl"
    config.require_complete = True
    from nemo_gym.utils.path_utils import resolved_config_path_for

    OmegaConf.save(config, resolved_config_path_for(output))
    seen_timeouts = []
    original_entries = RolloutCollectionHelper._aggregate_entries

    async def capture_entries(self, results, materialized_rows, **kwargs):
        seen_timeouts.append(kwargs["timeout_s"])
        assert kwargs["evaluation_bindings"]
        return await original_entries(self, results, materialized_rows, **kwargs)

    async def post(**kwargs):
        from nemo_gym.core.evaluation_score import evaluation_metric_values

        metrics = compute_aggregate_metrics(
            kwargs["json"].verify_responses,
            compute_metrics_fn=lambda tasks: {"native/mean": float("inf"), "native/count": len(tasks)},
            get_key_metrics_fn=dict,
        )

        class Reply:
            ok = True

            async def read(self):
                return orjson.dumps(evaluation_metric_values(metrics.model_dump()))

        return Reply()

    def unexpected_export(_metrics):
        pytest.fail("incomplete selected run exported a headline score")

    monkeypatch.setattr(
        collection,
        "setup_server_client_utils",
        lambda *args, **kwargs: SimpleNamespace(global_config_dict=config, post=post),
    )
    monkeypatch.setattr(collection, "export_metrics", unexpected_export)
    monkeypatch.setattr(RolloutCollectionHelper, "_aggregate_entries", capture_entries)

    def prepare():
        return rows, RunManifest.create(source, rows, {}, config)

    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        allocated = store.pending(3)[0]
        store.record_dispatch(allocated)
        record = _shard_record(
            _CompletedRollout(
                allocated,
                {"reward": EvaluationScore.from_number(float("inf")).model_dump(), "response": {}},
                None,
            ),
            run_id=store.manifest.run_id,
            global_config=config,
            agent_name="demo_agent",
        )
        store.record_outcome(record)

    monkeypatch.setattr(collection, "get_exporters", lambda: [])
    monkeypatch.setattr(collection, "is_metrics_exporter_active", lambda: False)
    await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(output),
            output_jsonl_fpath=str(output),
            merge_shards=False,
            disable_health_check=True,
        )
    )

    from nemo_gym.utils.path_utils import aggregate_metrics_path_for

    metrics = json.loads(aggregate_metrics_path_for(output).read_text())
    assert math.isinf(EvaluationScore.model_validate(metrics[0]["key_metrics"]["native/mean"]).to_number())
    assert seen_timeouts == [collection.AGENT_COMPLETE_AGGREGATION_TIMEOUT_S]
    coverage = json.loads(coverage_path_for(output.with_stem(output.stem + "_aggregate")).read_text())
    assert coverage["complete"] is False
