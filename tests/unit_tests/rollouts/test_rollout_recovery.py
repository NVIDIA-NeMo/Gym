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

"""Behavioral checks for structured outcomes and resuming an interrupted collector."""

import asyncio
import json
import multiprocessing
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from omegaconf import OmegaConf

import nemo_gym.rollouts.rollout_collection as collection
from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.core.failure_records import EpisodeFailure
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, RolloutCollectionHelper, _CompletedRollout
from nemo_gym.rollouts.rollout_outcomes import RolloutFailureRecord
from nemo_gym.rollouts.rollout_records import (
    RolloutRecords,
    coverage_path_for,
    journal_path_for,
    logical_rollout_id,
    read_records,
)
from nemo_gym.rollouts.rollout_recovery import (
    RunManifest,
    manifest_path_for,
    saved_failure_classification,
    validate_resume,
)
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.unit_tests.rollouts.test_rollout_collection import (
    FakeResponse,
    failing_row,
    http_error,
    install_fake_server_client,
)


@pytest.mark.parametrize("setting", [False, True, None, {}])
def test_saved_failure_classification_accepts_default_resumable_policy(tmp_path, setting):
    job = tmp_path / "job"
    output = job / "vs_bench_gameplay" / "artifacts" / "rollouts.jsonl"
    output.parent.mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create({"driver": {"benchmarks": {"vs_bench_gameplay": {"resumable": setting}}}}),
        job / "resolved-config.yaml",
    )
    assert saved_failure_classification(output) == saved_failure_classification(tmp_path / "standalone.jsonl")


def test_saved_failure_classification_rejects_malformed_resumable(tmp_path):
    job = tmp_path / "job"
    output = job / "vs_bench_gameplay" / "artifacts" / "rollouts.jsonl"
    output.parent.mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create({"driver": {"benchmarks": {"vs_bench_gameplay": {"resumable": "invalid"}}}}),
        job / "resolved-config.yaml",
    )
    with pytest.raises(ConfigError, match="resumable must be a mapping"):
        saved_failure_classification(output)


def echo_failure(connection, failure):
    """Exercise the spawn/pickle boundary used by process-based callers."""
    connection.send(failure)
    connection.close()


def test_failure_survives_spawned_process():
    failure = RolloutFailureRecord(
        episode_id=EpisodeId(rollout_id="task-42", attempt=0),
        run_id="test-run",
        source="environment",
        delivery="delivered",
        failure=EpisodeFailure(
            failure_reason="Timed out", terminal=False, failure_kind="transport_timeout", stage=None
        ),
    )
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=echo_failure, args=(child, failure))
    process.start()
    child.close()
    try:
        assert parent.poll(30), "Child did not return its failure record"
        assert parent.recv() == failure
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        parent.close()


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"reward": 0},
        {"reward": float("nan"), "response": {}},
        {"reward": True, "response": {}},
        {"_ng_failure_class": []},
        {"type": "failure", "reward": 0},
    ],
)
async def test_malformed_results_become_associated_failures(payload, monkeypatch):
    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, payload)))
    row = failing_row()
    original, outcome = await next(RolloutCollectionHelper().run_outcomes([row]))
    assert original == row | {"_ng_run_id": outcome.run_id}
    assert isinstance(outcome, RolloutFailureRecord)
    assert outcome.failure.stage is None
    assert outcome.exception_type == "InvalidRolloutResult"
    assert outcome.episode_id.rollout_id
    assert "reward" not in outcome.model_dump()


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("failure_kind", [None, "verifier_error"])
async def test_valid_zero_and_masked_completed_results_remain_results(monkeypatch, masked, failure_kind):
    result = {
        "reward": 0.0,
        "response": {},
        "mask_sample": masked,
        "failure_kind": failure_kind,
        "failure_reason": "Verifier degraded" if failure_kind else None,
    }
    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, result)))
    _, outcome = await next(RolloutCollectionHelper().run_outcomes([failing_row()]))
    assert outcome is result


@pytest.mark.parametrize("wrong_identity", [None, "rollout_id", "attempt_index", "run_id"])
async def test_agent_cannot_supply_collector_owned_failure_records(monkeypatch, wrong_identity):
    row = failing_row() | {"_ng_rollout_id": "stable-task", "_ng_attempt_index": 2, "_ng_run_id": "test-run"}
    failure = RolloutFailureRecord(
        episode_id=EpisodeId(rollout_id="stable-task", attempt=2),
        run_id="test-run",
        source="environment",
        delivery="delivered",
        failure=EpisodeFailure(
            failure_reason="Judge unavailable", terminal=False, failure_kind="judge_failed", stage="verification"
        ),
    )
    payload = failure.model_dump()
    if wrong_identity == "rollout_id":
        payload["episode_id"]["rollout_id"] = "another-task"
    elif wrong_identity == "attempt_index":
        payload["episode_id"]["attempt"] = 1
    elif wrong_identity == "run_id":
        payload["run_id"] = "another-run"
    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, payload)))
    original, outcome = await next(RolloutCollectionHelper().run_outcomes([row]))
    assert original == row | {"_ng_run_id": outcome.run_id}
    assert outcome.episode_id == failure.episode_id
    assert outcome.source == "collector" and outcome.delivery == "delivered"
    assert outcome.failure.failure_kind == "environment_protocol_violation" and outcome.failure.terminal
    assert outcome.exception_type == "InvalidRolloutResult"


@pytest.mark.parametrize("failure_class", ["judge_failed", "judge_invalid"])
async def test_legacy_judge_placeholder_is_converted_only_for_typed_callers(monkeypatch, failure_class):
    legacy = {
        "reward": 0.0,
        "response": {"output": []},
        "_ng_failure_class": failure_class,
        "failure_reason": "Judge unavailable",
    }
    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, legacy)))
    _, raw = await next(RolloutCollectionHelper().run_examples([failing_row()]))
    assert raw is legacy
    _, outcome = await next(RolloutCollectionHelper().run_outcomes([failing_row()]))
    assert isinstance(outcome, RolloutFailureRecord)
    assert outcome.failure.failure_kind == failure_class
    assert "response" not in outcome.model_dump()


async def test_expected_failure_does_not_stop_independent_work(monkeypatch):
    rows = [failing_row(), failing_row() | {"_ng_task_index": 99}]

    async def post(**kwargs):
        if kwargs["json"]["_ng_task_index"] == rows[0]["_ng_task_index"]:
            raise http_error(503)
        return FakeResponse(200, {"reward": 0.0, "response": {}})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    outcomes = [await future for future in RolloutCollectionHelper().run_outcomes(rows)]
    assert sum(isinstance(result, RolloutFailureRecord) for _, result in outcomes) == 1
    assert [result["reward"] for _, result in outcomes if isinstance(result, dict)] == [0.0]


@pytest.mark.parametrize("error", [RuntimeError("programming error"), asyncio.CancelledError()])
async def test_typed_api_preserves_programming_errors_and_cancellation(error, monkeypatch):
    install_fake_server_client(monkeypatch, AsyncMock(side_effect=error))
    with pytest.raises(type(error)):
        await next(RolloutCollectionHelper().run_outcomes([failing_row()]))


def test_typed_api_requires_identity():
    with pytest.raises(ValueError, match="preprocess_examples"):
        RolloutCollectionHelper().run_outcomes([{"agent_ref": {"name": "agent"}}])


@pytest.fixture
def saved_manifest(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text('{"question":"A"}\n')
    rows = [{"_ng_task_index": 0, "_ng_rollout_index": 0, "question": "A"}]
    materialized = tmp_path / "materialized.jsonl"
    materialized.write_text(json.dumps(rows[0]) + "\n")
    configuration = {"limit": 1, "responses_create_params": {"temperature": 0.3}}
    servers = {
        "policy": {
            "responses_api_models": {
                "vllm_model": {
                    "model": "model-A",
                    "host": "host-A",
                    "port": 100,
                    "api_key": "credential",
                }
            }
        }
    }
    manifest = RunManifest.create(source, rows, configuration, servers)
    path = tmp_path / "manifest.json"
    manifest.write(path)
    return source, rows, materialized, configuration, servers, manifest, path


def test_resume_allows_new_server_addresses_and_operational_options(saved_manifest):
    source, rows, materialized, config, servers, saved, path = saved_manifest
    config = config | {
        "resume_from_cache": True,
        "num_samples_in_parallel": 10,
        "count_missing_rollouts_as_zero": True,
        "dispatch_reservation_interval_s": 0.0,
        "allow_incomplete_aggregate": True,
    }
    servers["policy"]["responses_api_models"]["vllm_model"].update(host="host-B", port=200, api_key="new")
    current = RunManifest.create(source, rows, config, servers)
    assert current.config_digest == saved.config_digest
    assert validate_resume(path, current, materialized).run_id == saved.run_id
    assert "credential" not in path.read_text()
    assert "model-A" not in path.read_text()


@pytest.mark.parametrize("changed", ["source", "materialized", "sampling", "model", "tool_schema"])
def test_resume_rejects_changed_identity(saved_manifest, changed):
    source, rows, materialized, config, servers, saved, path = saved_manifest
    if changed == "source":
        source.write_text('{"question":"B"}\n')
    elif changed == "materialized":
        materialized.write_text('{"question":"corrupted"}\n')
    elif changed == "sampling":
        config["responses_create_params"]["temperature"] = 0.8
    elif changed == "model":
        servers["policy"]["responses_api_models"]["vllm_model"]["model"] = "model-B"
    else:
        servers["policy"]["responses_api_models"]["vllm_model"]["tools"] = {"properties": {"port": {"type": "string"}}}
    current = RunManifest.create(source, rows, config, servers)
    with pytest.raises(ConfigError, match="incompatible"):
        validate_resume(path, current, materialized)
    assert RunManifest.model_validate_json(path.read_bytes()) == saved


def test_legacy_resume_requires_explicit_override(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(ConfigError, match="no run manifest"):
        validate_resume(path, None, tmp_path / "input.jsonl")
    with pytest.warns(UserWarning, match="allow_unsafe_resume"):
        assert validate_resume(path, None, tmp_path / "input.jsonl", allow_unsafe=True) is None


def test_unknown_manifest_version_is_rejected_even_with_override(saved_manifest):
    _, _, materialized, _, _, saved, path = saved_manifest
    path.write_text(json.dumps(saved.model_dump() | {"schema_version": 99}))
    with pytest.raises(ConfigError, match="Cannot read"):
        validate_resume(path, None, materialized, allow_unsafe=True)


def test_older_manifest_defaults_to_existing_attempt_selection_policy(saved_manifest):
    _, _, _, _, _, saved, _ = saved_manifest
    payload = saved.model_dump()
    del payload["selection_policy"]
    assert RunManifest.model_validate(payload).selection_policy == "latest_allocated"


def test_unknown_selection_policy_is_rejected_even_with_override(saved_manifest):
    _, _, materialized, _, _, saved, path = saved_manifest
    path.write_text(json.dumps(saved.model_dump() | {"selection_policy": "any_success"}))
    with pytest.raises(ConfigError, match="Cannot read"):
        validate_resume(path, None, materialized, allow_unsafe=True)


@pytest.mark.parametrize("interruption", [asyncio.CancelledError, RuntimeError])
async def test_interrupted_runner_closes_files_and_reuses_saved_zero(tmp_path, monkeypatch, interruption):
    client = install_fake_server_client(monkeypatch, AsyncMock())
    client.global_config_dict = OmegaConf.create({"agent": {"responses_api_agents": {"impl": {}}}})
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    source = tmp_path / "input.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "responses_create_params": {"input": []},
                    "agent_ref": {"name": "agent"},
                    "task": task,
                }
            )
            + "\n"
            for task in range(3)
        )
    )
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        disable_aggregation=True,
        disable_health_check=True,
    )
    opened = []
    original_open = Path.open

    def track_open(path, *args, **kwargs):
        file = original_open(path, *args, **kwargs)
        if args and args[0] == "ab":
            opened.append(file)
        return file

    monkeypatch.setattr(Path, "open", track_open)
    dispatched = []
    interrupt = True

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, **kwargs):
            # Yield lazily to interrupt deterministically after the first flushed result.
            for row in examples:

                async def complete(row=row):
                    kwargs["on_dispatch_batch"]([row])
                    dispatched.append(row["task"])
                    if interrupt and row["task"] == 1:
                        raise interruption()
                    return _CompletedRollout(row=row, result={"reward": 0.0, "response": {}}, rollout_latency_ms=None)

                yield complete()

    helper = Helper()
    with pytest.raises(interruption):
        await helper.run_from_config(config)
    assert opened and all(file.closed for file in opened)
    before = Path(config.output_jsonl_fpath).read_bytes()
    assert len(before.splitlines()) == 1
    run_id = RunManifest.model_validate_json(manifest_path_for(Path(config.output_jsonl_fpath)).read_bytes()).run_id
    interrupt = False
    dispatched.clear()
    config.resume_from_cache = True
    await helper.run_from_config(config)
    assert dispatched == [1, 2]
    assert all(file.closed for file in opened)
    after = Path(config.output_jsonl_fpath).read_bytes()
    assert after.startswith(before)
    assert len(after.splitlines()) == 3
    resumed = [json.loads(line) for line in after.splitlines()]
    assert resumed[1]["_ng_attempt_index"] == 1
    assert resumed[2].get("_ng_attempt_index", 0) == 0
    assert (
        RunManifest.model_validate_json(manifest_path_for(Path(config.output_jsonl_fpath)).read_bytes()).run_id
        == run_id
    )
    dispatched.clear()
    await helper.run_from_config(config)
    assert dispatched == []


async def test_runner_rejects_changed_inputs_before_dispatch_or_output_mutation(tmp_path, monkeypatch):
    client = install_fake_server_client(monkeypatch, AsyncMock())
    client.global_config_dict = OmegaConf.create({"agent": {"responses_api_agents": {"impl": {}}}})
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"responses_create_params": {"input": []}, "agent_ref": {"name": "agent"}}) + "\n")
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        disable_aggregation=True,
        disable_health_check=True,
    )
    calls = []

    class Helper(RolloutCollectionHelper):
        def _run_examples_with_metadata(self, examples, **kwargs):
            for row in examples:

                async def complete(row=row):
                    calls.append(row)
                    return _CompletedRollout(row=row, result={"reward": 0.0, "response": {}}, rollout_latency_ms=None)

                yield complete()

    helper = Helper()
    await helper.run_from_config(config)
    output = Path(config.output_jsonl_fpath)
    original = output.read_bytes()
    source.write_text(source.read_text().replace('"input": []', '"input": "changed"'))
    config.resume_from_cache = True
    with pytest.raises(ConfigError, match="incompatible"):
        await helper.run_from_config(config)
    assert len(calls) == 1
    assert output.read_bytes() == original


def test_identity_override_remains_visible_on_future_resumes(saved_manifest):
    source, rows, materialized, config, servers, saved, path = saved_manifest
    changed = RunManifest.create(source, rows, config | {"limit": 2}, servers)
    with pytest.warns(UserWarning, match="allow_unsafe_resume"):
        overridden = validate_resume(path, changed, materialized, allow_unsafe=True)
    assert overridden.identity_overridden and overridden.run_id == saved.run_id
    overridden.write(path)
    with pytest.raises(ConfigError, match="previously overridden"):
        validate_resume(path, saved, materialized)


@pytest.fixture
def runner_config(tmp_path, monkeypatch):
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(failing_row(task) | {"task": task}) + "\n" for task in range(3)))
    return RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        route_failures_to_sidecar=True,
        disable_aggregation=True,
        disable_health_check=True,
        num_samples_in_parallel=1,
        # Rows dispatch one at a time; at 0 each reservation is written at once instead of an interval apart.
        dispatch_reservation_interval_s=0.0,
    )


@pytest.mark.parametrize("retain_results", [False, True])
@pytest.mark.parametrize("masked_unscored", [False, True])
async def test_native_recovery_preserves_terminal_failures_and_unscored_completion(
    tmp_path, monkeypatch, retain_results, masked_unscored
):
    from nemo_gym.rollouts.rollout_store import RolloutStore

    source = tmp_path / "tasks.jsonl"
    tasks = [{"task_id": {"taskset": "native", "task_id": str(i)}, "task_input": {"scenario": i}} for i in range(3)]
    source.write_text("".join(json.dumps(row) + "\n" for row in tasks))
    calls = []

    async def post(**kwargs):
        assert kwargs["url_path"] == "/run" and kwargs["server_name"] == "environment"
        request = kwargs["json"]
        task = request["task"]["task_id"]["task_id"]
        attempt = request["episode_id"]["attempt"]
        calls.append((task, attempt))
        identity = {"episode_id": request["episode_id"], "task_id": request["task"]["task_id"]}
        if task == "0":
            # A custom protocol can complete without a score or an LLM response.
            return FakeResponse(200, identity | {"result": {"artifact": "done", "mask_sample": masked_unscored}})
        if task == "1" and attempt == 1:
            return FakeResponse(200, identity | {"result": {"reward": 0.0}})
        return FakeResponse(200, identity | {"failure": {"failure_reason": "setup failed", "terminal": task == "2"}})

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {"scenario": 1}}}})
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        environment_server_routes={"native": "environment"},
        route_failures_to_sidecar=True,
        retain_results_in_memory=retain_results,
        max_resident_rollout_tasks=1,
        disable_aggregation=True,
        disable_health_check=True,
        dispatch_reservation_interval_s=0.0,
    )
    await RolloutCollectionHelper().run_from_config(config)
    store = RolloutStore.read(Path(config.output_jsonl_fpath))
    assert store.coverage()["successful"] == 1
    assert store.coverage()["unscored"] == 1 and store.coverage()["measured"] == 0
    assert store.selected("success")[0]["artifact"] == "done"
    assert all("reward" not in failure for failure in store.failures())
    assert all(
        failure["_ng_failure_record"]["failure"]["failure_reason"] == "setup failed" for failure in store.failures()
    )
    assert all(failure["_ng_failure_record"]["failure"].get("stage") is None for failure in store.failures())
    config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(config)
    store = RolloutStore.read(Path(config.output_jsonl_fpath))
    assert calls == [("0", 0), ("1", 0), ("2", 0), ("1", 1)]
    assert store.coverage()["successful"] == 2
    assert store.coverage()["measured"] == 1 and store.coverage()["unscored"] == 1
    assert store.coverage()["failed"] == 1
    assert store.selected("success")[1]["reward"] == 0.0
    config.require_complete = True
    with pytest.raises(RuntimeError, match="2/3 samples completed"):
        await RolloutCollectionHelper().run_from_config(config)
    assert len(calls) == 4  # The unscored completion and terminal failure are not retried.
    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    merged = Path(config.output_jsonl_fpath).with_name("merged.jsonl")
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=config.output_jsonl_fpath,
            output_jsonl_fpath=str(merged),
            disable_health_check=True,
        )
    )
    offline = json.loads(coverage_path_for(merged).read_text())
    assert (offline["successful"], offline["measured"], offline["masked"], offline["unscored"], offline["scored"]) == (
        2,
        1,
        0,
        1,
        1,
    )


@pytest.mark.parametrize("mismatch", ["attempt", "task", "reserved_result"])
async def test_native_typed_outcomes_reject_foreign_identity_without_stopping_other_work(monkeypatch, mismatch):
    rows = [
        {
            "task_id": {"taskset": "native", "task_id": str(i)},
            "task_input": {},
            "_ng_task_index": i,
            "_ng_rollout_index": 0,
            "_ng_environment_server": "environment",
        }
        for i in range(2)
    ]

    async def post(**kwargs):
        request = kwargs["json"]
        result = {
            "episode_id": dict(request["episode_id"]),
            "task_id": dict(request["task"]["task_id"]),
            "result": {"artifact": "completed"},
        }
        if result["task_id"]["task_id"] == "0":
            if mismatch == "attempt":
                result["episode_id"]["attempt"] = 5
            elif mismatch == "task":
                result["task_id"]["task_id"] = "foreign"
            else:
                result["result"]["_ng_run_id"] = "foreign"
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    outcomes = {
        row["_ng_task_index"]: result
        for row, result in await asyncio.gather(*RolloutCollectionHelper().run_outcomes(rows))
    }
    assert isinstance(outcomes[0], RolloutFailureRecord) and outcomes[0].failure.stage is None
    assert outcomes[0].episode_id.rollout_id == "0-0" and outcomes[0].episode_id.attempt == 0
    assert outcomes[0].delivery == "delivered"
    assert outcomes[0].failure.terminal is (mismatch != "attempt")
    assert (outcomes[0].failure.failure_kind == "environment_protocol_violation") is (mismatch != "attempt")
    assert outcomes[1]["artifact"] == "completed"


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("reference", ["literal", "name", "mapping"])
@pytest.mark.parametrize("reference_field", ["agent_server", "assistant_agent"])
def test_resume_identity_includes_environment_protocol_but_ignores_its_runtime_address(
    saved_manifest, native, reference, reference_field
):
    source, rows, _, config, _, _, _ = saved_manifest
    servers = {
        "agent_name": "agent",
        "agent_reference": {"name": "${agent_name}"},
        "agent": {"responses_api_agents": {"impl": {}}},
        "environment": {
            "environment_servers": {
                "single_agent_turn": {
                    "agent_server": {"name": "agent"},
                    "resources_server": {"name": "judge"},
                    "scenario": 1,
                    "port": 8000,
                }
            }
        },
        "judge": {"resources_servers": {"impl": {"scoring_rule": 1}}},
        "unused": {"environment_servers": {"custom": {"scenario": "${oc.env:GYM_UNUSED_TEST_ENVIRONMENT}"}}},
    }
    settings = servers["environment"]["environment_servers"]["single_agent_turn"]
    if reference == "name":
        settings["agent_server"] = {"name": "${agent_name}"}
    elif reference == "mapping":
        settings["agent_server"] = "${agent_reference}"
    if reference_field != "agent_server":
        # Multi-agent environments use typed fields rather than agent_server.
        servers["agent_reference"]["type"] = "responses_api_agents"
        ref = settings.pop("agent_server")
        if isinstance(ref, dict):
            ref["type"] = "responses_api_agents"
        settings[reference_field] = ref
        settings["user_agent"] = {"type": "responses_api_agents", "name": "partner"}
        servers["partner"] = {"responses_api_agents": {"impl": {"policy": "first"}}}
    rows = [dict(rows[0], agent_ref={"name": "agent"})]
    if native:
        rows[0]["_ng_environment_server"] = "environment"
        rows[0].pop("agent_ref")
    before = RunManifest.create(source, rows, config, servers).config_digest
    settings["port"] = 9000
    assert (
        RunManifest.create(
            source, rows, config | {"retain_results_in_memory": False, "max_resident_rollout_tasks": 1}, servers
        ).config_digest
        == before
    )
    settings["scenario"] = 2
    assert RunManifest.create(source, rows, config, servers).config_digest != before
    settings["scenario"] = 1
    servers["judge"]["resources_servers"]["impl"]["scoring_rule"] = 2
    assert RunManifest.create(source, rows, config, servers).config_digest != before
    if reference_field != "agent_server":
        servers["judge"]["resources_servers"]["impl"]["scoring_rule"] = 1
        servers["partner"]["responses_api_agents"]["impl"]["policy"] = "second"
        assert RunManifest.create(source, rows, config, servers).config_digest != before


@pytest.mark.parametrize("route_failures", [False, True])
@pytest.mark.parametrize("reason_key", ["error_message", "agent_error", "grading_notes"])
async def test_failure_sidecar_preserves_producer_diagnostics(runner_config, monkeypatch, route_failures, reason_key):
    runner_config.route_failures_to_sidecar = route_failures
    reason = "The sandbox disconnected before producing a deliverable"
    diagnostics = {
        reason_key: reason,
        "raw_rollout": {"archived_to": "saved-trace.json"},
        "hermes_result_path": "saved-hermes-trace.json",
        "verifier_reward": 0.25,
        "hermes_return_code": 1,
    }

    async def post(**kwargs):
        if kwargs["json"]["_ng_task_index"] == 1:
            return FakeResponse(
                200,
                diagnostics | {"_ng_failure_class": "agent_run_error", "reward": 0.0, "response": {"output": []}},
            )
        return FakeResponse(200, {"reward": 0.0, "response": {}})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    returned = await RolloutCollectionHelper().run_from_config(runner_config)
    [saved] = read_records(collection.failures_path_for(Path(runner_config.output_jsonl_fpath)))
    for key, value in diagnostics.items():
        assert saved[key] == value
    assert saved["_ng_failure_record"]["failure"]["failure_reason"] == (
        reason if reason_key == "failure_reason" else "Agent reported a no-result failure"
    )
    assert "reward" not in saved and "response" not in saved
    assert next(row for row in returned if row["_ng_task_index"] == 1) == saved


async def test_repeated_interruption_reserves_new_identities_and_charges_only_the_later_ends(tmp_path, monkeypatch):
    from nemo_gym.rollouts.rollout_store import RolloutStore

    rows = [failing_row(index) for index in range(4)]
    source = tmp_path / "inputs.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "rollouts.jsonl"

    def prepare():
        return rows, RunManifest.create(source, rows, {}, {"my_agent": {"responses_api_agents": {"impl": {}}}})

    for restart in range(3):
        queued = []
        sent = []
        all_queued = asyncio.Event()
        blocked = asyncio.Event()
        pool = asyncio.Semaphore(1)

        async def post(**kwargs):
            queued.append(kwargs["json"]["_ng_task_index"])
            if len(queued) == len(rows):
                all_queued.set()
            # Simulate requests waiting in the HTTP client after Gym's dispatch.
            async with pool:
                sent.append(kwargs["json"]["_ng_task_index"])
                await blocked.wait()

        install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        with RolloutStore.start_or_resume(output, prepare, resume=restart > 0) as store:
            pending = store.pending(3)
            assert len(pending) == len(rows)
            dispatches = RolloutCollectionHelper()._run_examples_with_metadata(
                pending, on_dispatch=store.record_dispatch
            )
            waiter = asyncio.create_task(next(dispatches))
            try:
                await asyncio.wait_for(all_queued.wait(), 5)
                assert len(sent) == 1
            finally:
                waiter.cancel()
                await dispatches.aclose()
                await asyncio.gather(waiter, return_exceptions=True)

    reader = RolloutStore.read(output)
    assert reader.coverage()["missing"] == len(rows)
    # Three allocations ended with every row in flight. The first end was free; the resume after the second charged
    # attempt 1 of each, and the end of the third is charged by the next writer.
    assert reader.coverage()["counted_failures"] == len(rows)
    retry = reader.pending(3)
    assert len(retry) == len(rows)
    assert all(row["_ng_attempt_index"] == 3 for row in retry)
    assert reader.selected("success") == []
    # The charge is a saved outcome of the earlier attempt; the newest attempt is the reservation with no outcome.
    from nemo_gym.rollouts.rollout_records import read_records
    from nemo_gym.utils.path_utils import failures_path_for

    assert {
        (row["_ng_task_index"], row["_ng_attempt_index"], row["failure_kind"])
        for row in read_records(failures_path_for(output))
    } == {(index, 1, "rollout_allocation_ended") for index in range(len(rows))}


async def test_runner_accepts_nested_hydra_overrides_and_unused_unresolved_server(runner_config, monkeypatch):
    global_config = {
        "unused": {"responses_api_models": {"openai_model": {"model": "${oc.env:NG_MISSING_REVIEW_TEST}"}}}
    }
    monkeypatch.delenv("NG_MISSING_REVIEW_TEST", raising=False)
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: global_config)
    runner_config.responses_create_params = {"metadata": OmegaConf.create({"nested": {"values": [1, 2]}})}
    client = install_fake_server_client(
        monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 0, "response": {}}))
    )
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert client.post.await_count == 3
    for call in client.post.await_args_list:
        assert call.kwargs["json"]["responses_create_params"]["metadata"] == {"nested": {"values": [1, 2]}}
    runner_config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert client.post.await_count == 3


def test_identity_resolves_reachable_servers_but_ignores_operational_fields(saved_manifest, monkeypatch):
    source, rows, _, config, _, _, _ = saved_manifest
    rows = [rows[0] | {"agent_ref": {"name": "agent"}}]
    servers = {
        "policy_api_key": "old-secret",
        "policy_base_url": "http://old",
        "policy_name": "model-A",
        "agent": {
            "responses_api_agents": {
                "simple_agent": {
                    "model_server": {"name": "policy"},
                    "resources_server": {"name": "resources"},
                }
            }
        },
        "policy": {
            "responses_api_models": {
                "openai_model": {
                    "model": "${policy_name}",
                    "openai_api_key": "${policy_api_key}",
                    "openai_base_url": "${policy_base_url}",
                    "model_call_capture_dir": "/old/captures",
                }
            }
        },
        "resources": {
            "resources_servers": {"example": {"dataset_path": "/tasks/a", "prompt": "${oc.env:NG_REVIEW_PROMPT}"}}
        },
        "unused": {"responses_api_models": {"openai_model": {"model": "${oc.env:NG_MISSING_REVIEW_TEST}"}}},
    }
    monkeypatch.setenv("NG_REVIEW_PROMPT", "prompt-A")
    monkeypatch.delenv("NG_MISSING_REVIEW_TEST", raising=False)
    before = RunManifest.create(source, rows, config, servers).config_digest
    servers.update(policy_api_key="new-secret", policy_base_url="http://new", model_call_capture_dir="/new/captures")
    servers["policy"]["responses_api_models"]["openai_model"]["model_call_capture_dir"] = "/another/capture"
    assert RunManifest.create(source, rows, config, servers).config_digest == before
    monkeypatch.setenv("NG_REVIEW_PROMPT", "prompt-B")
    assert RunManifest.create(source, rows, config, servers).config_digest != before
    monkeypatch.setenv("NG_REVIEW_PROMPT", "prompt-A")
    servers["resources"]["resources_servers"]["example"]["dataset_path"] = "/tasks/b"
    assert RunManifest.create(source, rows, config, servers).config_digest != before


def test_capture_directory_changes_preserve_identity_but_behavior_changes_do_not(saved_manifest):
    source, rows, _, config, servers, _, _ = saved_manifest
    servers["token_id_capture"] = {"dir": "/old", "rebuild_response": True}
    model = servers["policy"]["responses_api_models"]["vllm_model"]
    model["token_id_capture"] = {"dir": "/old", "rebuild_response": True}
    before = RunManifest.create(source, rows, config, servers).config_digest
    for settings in (servers["token_id_capture"], model["token_id_capture"]):
        settings["dir"] = "/new"
    assert RunManifest.create(source, rows, config, servers).config_digest == before
    servers["token_id_capture"]["rebuild_response"] = False
    assert RunManifest.create(source, rows, config, servers).config_digest != before


@pytest.mark.parametrize(
    "repeats,fan_out,expected",
    [(1, None, 1), (3, None, 3), (1, {"my_agent": ["a", "b"]}, 2), (2, {"my_agent": ["a", "b"]}, 4)],
)
def test_explicit_ids_expand_deterministically(runner_config, repeats, fan_out, expected):
    runner_config.num_repeats = repeats
    runner_config.fan_out = fan_out
    example = failing_row() | {"_ng_rollout_id": "explicit-task"}
    helper = RolloutCollectionHelper()
    rows = helper.preprocess_examples([example], num_repeats=repeats, fan_out=fan_out)
    assert len(rows) == expected
    assert len({logical_rollout_id(row) for row in rows}) == expected
    assert helper.preprocess_examples([example], num_repeats=repeats, fan_out=fan_out) == rows
    Path(runner_config.input_jsonl_fpath).write_text(json.dumps(example) + "\n")
    assert helper._preprocess_rows_from_config(runner_config) == rows
    assert example["_ng_rollout_id"] == "explicit-task"
    if expected == 1:
        assert rows[0]["_ng_rollout_id"] == "explicit-task"


@pytest.mark.parametrize("identity", [[], "../bad", ""])
def test_invalid_explicit_identity_is_a_configuration_error(identity):
    with pytest.raises(ConfigError, match="Invalid rollout identity"):
        logical_rollout_id(failing_row() | {"_ng_rollout_id": identity})


@pytest.mark.parametrize("route_failures", [False, True])
async def test_failure_sidecar_retains_observations_and_captured_model_calls(
    runner_config, monkeypatch, route_failures
):
    from nemo_gym.models.model_call_capture import CaptureStore

    runner_config.route_failures_to_sidecar = route_failures
    capture_dir = Path(runner_config.output_jsonl_fpath).parent / "captures"
    captures = CaptureStore(capture_dir)
    monkeypatch.setattr(
        collection,
        "get_global_config_dict",
        lambda: {
            "observability_enabled": True,
            "model_call_capture_dir": str(capture_dir),
        },
    )
    observations = {"source": "test", "records": [{"kind": "agent_invocation", "invocation_id": "root"}]}

    async def post(**kwargs):
        row = kwargs["json"]
        captures.record(
            logical_rollout_id(row),
            {
                "model_call_id": "call-1",
                "dialect": "responses",
                "request": {"input": []},
                "response": {"id": "resp-1"},
            },
        )
        return FakeResponse(
            200,
            {
                "_ng_failure_class": "agent_run_error",
                "reward": 0,
                "response": {},
                "ng_agent_observations": observations,
                "_ng_failure_judge_error": "diagnostic detail",
            },
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    with pytest.raises(RuntimeError, match="None of the 3 dispatched"):
        await RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    assert list(read_records(output)) == []
    failures = list(read_records(collection.failures_path_for(output)))
    assert len(failures) == 3
    for row in failures:
        assert row["ng_agent_observations"]["source"] == observations["source"]
        assert row["ng_agent_observations"]["records"][0]["invocation_id"] == "root"
        assert row["_ng_failure_judge_error"] == "diagnostic detail"
        assert row["ng_trajectory"]["invocations"][0]["invocation_id"] == "root"
        assert row["ng_trajectory"]["model_calls"][0]["response"] == {"id": "resp-1"}
        assert "reward" not in row and "response" not in row
        assert "ng_trajectory" not in row["_ng_failure_record"]


async def test_terminal_skips_can_be_explicitly_scored_as_zero(runner_config, monkeypatch):
    runner_config.disable_aggregation = False
    runner_config.count_failure_classes_as_zero = ["skipped"]
    aggregate = AsyncMock(return_value=None)
    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)

    async def post(**kwargs):
        result = (
            {"reward": 0, "response": {}}
            if kwargs["json"]["task"] == 0
            else {
                "_ng_failure_class": "skipped",
                "_ng_failure_terminal": True,
            }
        )
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert len(aggregate.await_args.args[0]) == 3
    assert all(row["reward"] == 0 for row in aggregate.await_args.args[0])
    output = Path(runner_config.output_jsonl_fpath)
    assert len(list(read_records(output))) == 1
    report = json.loads(coverage_path_for(output).read_text())
    assert (report["intentionally_omitted"], report["scored"], report["failures_counted_as_zero"]) == (2, 3, 2)
    runner_config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert client.post.await_count == 3
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output),
            output_jsonl_fpath=str(output.with_name("merged.jsonl")),
            count_failure_classes_as_zero=["skipped"],
            disable_health_check=True,
        )
    )
    assert len(aggregate.await_args.args[0]) == 3


async def test_reported_kill_shaped_failures_stop_without_spending_budget(runner_config, monkeypatch, capsys):
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "2")

    async def post(**kwargs):
        result = (
            {"reward": 0, "response": {}}
            if kwargs["json"]["task"] == 0
            else {
                "_ng_failure_class": "kill_shaped",
                "_ng_no_persist": True,
                "reward": 0,
                "response": {},
            }
        )
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await RolloutCollectionHelper().run_from_config(runner_config)
    runner_config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(runner_config)
    await RolloutCollectionHelper().run_from_config(runner_config)
    # An interruption with no recorded eligible cause is not dispatched again by resume.
    assert client.post.await_count == 3
    output = Path(runner_config.output_jsonl_fpath)
    failures = list(read_records(collection.failures_path_for(output)))
    assert len(failures) == 2
    assert all("reward" not in row and "_ng_no_persist" not in row for row in failures)
    coverage = json.loads(coverage_path_for(output).read_text())
    assert coverage["attempts"] == 3
    assert coverage["failure_budget_exhausted"] == 0
    assert coverage["counted_failures"] == 0
    assert coverage["progress_outcomes_recorded"] == 0
    assert coverage["max_rollout_attempts"] == 2
    printed = capsys.readouterr().out
    assert "execution 0" in printed and "execution 1" not in printed
    assert "Retry budget exhausted" not in printed
    assert str(collection.failures_path_for(output)) in printed


def known_pre_answer_provider_failure():
    """The environment reports a provider allocation failure before any answer exists."""
    return {
        "_ng_failure_class": "agent_request_failed",
        "failure_kind": "agent_request_failed",
        "_ng_failure_id": "allocation-failure",
        "_ng_failure_events": {
            "allocation-failure": {
                "event_id": "allocation-failure",
                "boundary": "provider",
                "failure_kind": "provider_unavailable",
                "operation": "provider.create",
                "failure_reason": "Controlled provider allocation unavailable",
            }
        },
    }


@pytest.mark.parametrize("count_failures_as_zero", [False, True])
async def test_runner_reserves_before_request_and_resumes_only_failed_work(
    runner_config, monkeypatch, count_failures_as_zero
):
    output = Path(runner_config.output_jsonl_fpath)
    calls = []
    exported = []
    runner_config.disable_aggregation = False
    runner_config.upload_rollouts = False
    runner_config.count_failure_classes_as_zero = ["agent_request_failed"] if count_failures_as_zero else []
    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    monkeypatch.setattr(collection, "get_exporters", lambda: True)
    monkeypatch.setattr(collection, "export_metrics", lambda metrics, **kwargs: exported.append(metrics))
    recorded = []
    monkeypatch.setattr(collection, "record_run_summary", lambda summary, run_id: recorded.append((summary, run_id)))

    async def post(**kwargs):
        row = kwargs["json"]
        calls.append(row)
        history = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
        identity = logical_rollout_id(row)
        assert history.manifest.next_attempt[identity] == row.get("_ng_attempt_index", 0) + 1
        if row["task"] == 1 and row.get("_ng_attempt_index", 0) == 0:
            # A bare gateway 503 cannot prove execution never began.
            return FakeResponse(200, known_pre_answer_provider_failure())
        if row["task"] == 2:
            return FakeResponse(
                200,
                {"_ng_failure_class": "skipped", "_ng_failure_terminal": True, "reward": 0, "response": {}},
            )
        return FakeResponse(
            200,
            {"reward": 0.0, "response": {}, "mask_sample": row["task"] == 0, "failure_kind": "verifier_error"},
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    helper = RolloutCollectionHelper()
    await helper.run_from_config(runner_config)
    report = json.loads(coverage_path_for(output).read_text())
    assert [report[key] for key in ("successful", "failed", "intentionally_omitted", "missing")] == [1, 1, 1, 0]
    assert (report["measured"], report["masked"]) == (0, 1)
    assert report["scored"] == 1 + int(count_failures_as_zero)
    assert report["failures_counted_as_zero"] == int(count_failures_as_zero)
    assert exported[-1] == {
        "coverage/expected": 3,
        "coverage/scored": report["scored"],
        "coverage/missing": 0,
        "coverage/not_scored": 3 - report["scored"],
        "coverage/failed/agent_request_failed": 1,
        "coverage/failed/skipped": 0,
        "retries/attempts": 1,
        "retries/rollouts_retried": 0,
        "retries/at_cap": 0,
        "retries/max_attempts": 3,
        "coverage/measured": 0,
        "coverage/masked": 1,
        "coverage/unscored": 0,
        "coverage/failed": 1,
        "coverage/failed_masked": 0,
        "coverage/omitted": 1,
        "coverage/not_started": 0,
        "coverage/missing_outcomes": 0,
        "coverage/open": 2,
        "coverage/failure_budget_exhausted": 0,
    }
    assert recorded == [(exported[-1], report["run_id"])]  # The same run summary goes to OTel.
    progress = [metrics for metrics in exported if "progress/total/rollouts_per_min" in metrics][-1]
    assert progress["progress/my_agent/masked_pct"] == 100.0
    assert progress["progress/my_agent/failed"] == 1
    assert progress["progress/my_agent/omitted"] == 1
    assert "progress/my_agent/reward_unmasked" not in progress
    assert not report["complete"] and report["reconciled"]
    failures = list(read_records(collection.failures_path_for(output)))
    assert len(failures) == 2
    assert all("reward" not in row and "response" not in row for row in failures)
    assert all(row["_ng_failure_record"]["run_id"] == report["run_id"] for row in failures)
    original_failures = collection.failures_path_for(output).read_bytes()
    assert not journal_path_for(output).exists()
    runner_config.resume_from_cache = True
    calls.clear()
    await helper.run_from_config(runner_config)
    # The failed rollout runs again, and so does the result its verifier_error masked: infrastructure left it unmeasured.
    assert sorted((row["task"], row["_ng_attempt_index"]) for row in calls) == [(0, 1), (1, 1)]
    assert collection.failures_path_for(output).read_bytes() == original_failures
    assert not journal_path_for(output).exists()
    report = json.loads(coverage_path_for(output).read_text())
    assert [report[key] for key in ("successful", "failed", "intentionally_omitted", "missing")] == [2, 0, 1, 0]
    assert (report["measured"], report["masked"], report["scored"], report["failures_counted_as_zero"]) == (1, 1, 2, 0)
    assert (
        sum(
            report[key]
            for key in ("measured", "masked", "unscored", "failed", "intentionally_omitted", "not_started", "missing")
        )
        == 3
    )
    assert exported[-1]["coverage/measured"] == 1 and exported[-1]["coverage/masked"] == 1
    assert exported[-1]["coverage/failed"] == 0
    assert len(list(read_records(collection.failures_path_for(output)))) == 2


async def test_run_summary_reaches_otel_without_an_experiment_tracker(runner_config, monkeypatch):
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    from nemo_gym.telemetry import gym_metrics
    from nemo_gym.telemetry import setup as telemetry_setup

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])

    class _Handle:
        is_exporting = True
        meter = provider.get_meter("run-summary-collection-test")

    monkeypatch.setattr(telemetry_setup, "_TELEMETRY_HANDLE", _Handle())
    monkeypatch.setattr(telemetry_setup, "_METRICS_EXPORTING", True)
    gym_metrics._reset_for_testing()
    runner_config.disable_aggregation = False
    runner_config.upload_rollouts = False
    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    monkeypatch.setattr(collection, "get_exporters", lambda: [])
    export_metrics = MagicMock()
    monkeypatch.setattr(collection, "export_metrics", export_metrics)
    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 1.0, "response": {}})))
    try:
        await RolloutCollectionHelper().run_from_config(runner_config)
        data = reader.get_metrics_data()
        metrics = {
            metric.name: {frozenset(point.attributes.items()): point.value for point in metric.data.data_points}
            for resource_metric in data.resource_metrics
            for scope_metric in resource_metric.scope_metrics
            for metric in scope_metric.metrics
            if metric.name.startswith("gym.run.")
        }
    finally:
        provider.shutdown()
        gym_metrics._reset_for_testing()

    report = json.loads(coverage_path_for(Path(runner_config.output_jsonl_fpath)).read_text())
    run = frozenset({(gym_metrics.RUN_ID_ATTRIBUTE, report["run_id"])})
    export_metrics.assert_not_called()
    assert metrics["gym.run.info"] == {run: 1}
    assert metrics["gym.run.coverage.scored"] == {run: report["scored"]}
    assert metrics["gym.run.coverage.failed"] == {run: 0}
    assert report["scored"] > 0


@pytest.mark.parametrize("failure_type", ["typed", "legacy", "kill_shaped", "skipped", "suppressed"])
async def test_progress_masking_matches_persisted_outcomes(runner_config, monkeypatch, failure_type):
    source = Path(runner_config.input_jsonl_fpath)
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    rows[2]["agent_ref"]["name"] = "dropped_agent"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    runner_config.upload_rollouts = False
    # The typed reply is an invalid reply from the one-task dropped agent; this test is about masking, not the stop.
    runner_config.environment_protocol_violation_stop_after = 0
    exported = []
    monkeypatch.setattr(collection, "get_exporters", lambda: True)
    monkeypatch.setattr(collection, "export_metrics", lambda metrics, **kwargs: exported.append(metrics))

    async def post(**kwargs):
        row = kwargs["json"]
        if row["task"] < 2:
            return FakeResponse(200, {"reward": 0.5, "response": {}, "mask_sample": row["task"] == 1})
        if failure_type == "typed":
            result = RolloutFailureRecord(
                episode_id=EpisodeId(rollout_id=logical_rollout_id(row), attempt=0),
                run_id=row["_ng_run_id"],
                source="environment",
                delivery="delivered",
                failure=EpisodeFailure(
                    failure_reason="Agent unavailable",
                    terminal=False,
                    failure_kind="agent_request_failed",
                    stage="agent",
                ),
            ).model_dump()
        else:
            result = {"reward": 0.0, "response": {}}
            if failure_type == "legacy":
                result["_ng_failure_class"] = "agent_request_failed"
            elif failure_type == "suppressed":
                result["_ng_no_persist"] = True
            elif failure_type == "skipped":
                result.update(_ng_failure_class="skipped", _ng_failure_terminal=True)
            else:
                result.update(_ng_failure_class="kill_shaped", _ng_no_persist=True)
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict["dropped_agent"] = {"responses_api_agents": {"impl": {}}}
    client.global_config_dict["dropped_environment"] = {
        "environment_servers": {
            "legacy_agent": {"agent_server": {"type": "responses_api_agents", "name": "dropped_agent"}}
        }
    }
    await RolloutCollectionHelper().run_from_config(runner_config)
    progress = [metrics for metrics in exported if "progress/total/rollouts_per_min" in metrics][-1]
    assert progress["progress/my_agent/masked_pct"] == 50.0
    assert progress["progress/my_agent/reward_unmasked"] == 50.0
    omitted = failure_type in {"skipped", "suppressed"}
    assert progress[f"progress/dropped_agent/{'omitted' if omitted else 'failed'}"] == 1
    assert not any(key.startswith("progress/dropped_agent/reward") for key in progress)
    assert exported[-1]["coverage/failed"] == int(not omitted)
    assert exported[-1]["coverage/omitted"] == int(omitted)
    assert (exported[-1]["coverage/measured"], exported[-1]["coverage/masked"]) == (1, 1)


async def test_runner_cancellation_closes_requests_before_return(runner_config, monkeypatch):
    started = asyncio.Event()
    stopped = asyncio.Event()
    requests = []

    async def post(**kwargs):
        requests.append(kwargs["json"])
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    task = asyncio.create_task(RolloutCollectionHelper().run_from_config(runner_config))
    await asyncio.wait_for(started.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set() and len(requests) == 1
    output = Path(runner_config.output_jsonl_fpath)
    report = json.loads(coverage_path_for(output).read_text())
    assert (report["attempts"], report["missing"], report["not_started"]) == (1, 1, 2)
    assert output.read_bytes() == collection.failures_path_for(output).read_bytes() == b""


@pytest.mark.parametrize("route_failures", [False, True])
async def test_runner_accepts_explicit_failures_independently_of_exception_policy(
    runner_config, monkeypatch, route_failures
):
    runner_config.route_failures_to_sidecar = route_failures

    async def post(**kwargs):
        row = kwargs["json"]
        if row["task"] == 0:
            return FakeResponse(200, {"reward": 0, "response": {}})
        return FakeResponse(200, {"_ng_failure_class": "judge_failed", "failure_reason": "Judge unavailable"})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    assert len(list(read_records(output))) == 1
    failures = list(read_records(collection.failures_path_for(output)))
    assert len(failures) == 2 and all("reward" not in row for row in failures)
    for row in failures:
        assert row["error"] == "Judge unavailable"
        assert row["_ng_failure_message"] == row["_ng_failure_record"]["failure"]["failure_reason"] == row["error"]


@pytest.mark.parametrize(
    "field",
    [
        "judge_api_key",
        "judge_base_url",
        "tavily_api_key",
        "anthropic_api_key",
        "sandbox_model_base_url",
        "num_workers",
        "uvicorn_reuse_port",
        "switchyard_api_key",
        "switchyard_base_url",
    ],
)
def test_known_operational_settings_do_not_change_resume_identity(saved_manifest, field):
    source, rows, _, config, servers, _, _ = saved_manifest
    settings = servers["policy"]["responses_api_models"]["vllm_model"]
    settings[field] = "before"
    before = RunManifest.create(source, rows, config, servers).config_digest
    settings[field] = "after"
    assert RunManifest.create(source, rows, config, servers).config_digest == before
    # The same spelling inside task data must not be silently erased, unless it names a credential: a credential is
    # never part of the persisted identity, at any depth.
    settings["task_parameters"] = {field: "before"}
    before = RunManifest.create(source, rows, config, servers).config_digest
    settings["task_parameters"][field] = "after"
    changed = RunManifest.create(source, rows, config, servers).config_digest != before
    assert changed is not field.endswith("api_key")


@pytest.mark.parametrize(
    "headers", ["headers", "default_headers", "openai_default_headers", "artifact_request_headers"]
)
def test_auth_headers_need_not_resolve_but_task_headers_still_affect_identity(saved_manifest, monkeypatch, headers):
    source, rows, _, config, servers, _, _ = saved_manifest
    monkeypatch.delenv("GYM_TEST_MISSING_CREDENTIAL", raising=False)
    settings = servers["policy"]["responses_api_models"]["vllm_model"]
    settings[headers] = {"Authorization": "Bearer ${oc.env:GYM_TEST_MISSING_CREDENTIAL}", "X-Dataset-Version": "v1"}
    before = RunManifest.create(source, rows, config, servers).config_digest
    settings[headers]["Authorization"] = "Bearer changed"
    assert RunManifest.create(source, rows, config, servers).config_digest == before
    settings[headers]["X-Dataset-Version"] = "v2"
    assert RunManifest.create(source, rows, config, servers).config_digest != before


@pytest.mark.parametrize("native_tokens", [False, True])
async def test_judge_failure_saves_token_evidence_without_retiring_capture(
    runner_config, monkeypatch, tmp_path, native_tokens
):
    from nemo_gym.models.token_capture.store import TokenCaptureStore
    from tests.unit_tests.rollouts.test_rollout_collection import TestFinalizeRolloutTokenCapture

    captures = TokenCaptureStore(tmp_path / "tokens")
    settings = {"token_id_capture": {"enabled": True, "all_agents": True, "dir": str(tmp_path / "tokens")}}
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: settings)
    monkeypatch.setattr(collection, "installed_token_source", lambda: captures)
    response = {"model": "m", "output": []}
    if native_tokens:
        response["output"] = [{"type": "message", "role": "assistant", "content": [], "generation_token_ids": [77]}]

    async def post(**kwargs):
        if kwargs["json"]["task"] == 0:
            TestFinalizeRolloutTokenCapture._capture(captures)
            return FakeResponse(200, {"_ng_failure_class": "judge_failed", "reward": 0.0, "response": response})
        return FakeResponse(200, {"_ng_failure_class": "agent_run_error"})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    with pytest.raises(RuntimeError, match="None of the 3 dispatched"):
        await RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    failures = list(read_records(collection.failures_path_for(output)))
    judge = next(row for row in failures if row["_ng_task_index"] == 0)
    assert judge["response"]["output"][0]["generation_token_ids"] == ([77] if native_tokens else [4, 5])
    assert "reward" not in judge
    assert "response" not in judge["_ng_failure_record"]
    assert captures.read_entries("0-0")
    assert list(read_records(output)) == []
    assert all("response" not in row for row in failures if row["_ng_task_index"] != 0)


async def test_budget_drained_work_resumes_without_consuming_attempts(runner_config, monkeypatch):
    from nemo_gym.rollouts.rollout_store import RolloutStore

    post = AsyncMock(return_value=FakeResponse(200, {"reward": 0.0, "response": {}}))
    install_fake_server_client(monkeypatch, post)
    runner_config.dispatch_budget_s = 0
    with pytest.raises(RuntimeError, match="no score"):
        await RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    before = RolloutStore.read(output).coverage()
    assert (before["attempts"], before["not_started"]) == (0, 3)
    assert not post.called
    runner_config.resume_from_cache = True
    runner_config.dispatch_budget_s = None
    await RolloutCollectionHelper().run_from_config(runner_config)
    after = RolloutStore.read(output).coverage()
    assert (after["attempts"], after["successful"]) == (3, 3)


@pytest.mark.parametrize("failure_kind", [None, "agent_timeout"])
async def test_journal_resume_preserves_terminal_timeout_opt_in(runner_config, monkeypatch, failure_kind):
    from nemo_gym.rollouts.rollout_store import RolloutStore

    async def post(**kwargs):
        if kwargs["json"]["task"] == 0:
            return FakeResponse(200, {"reward": 0.0, "response": {}})
        result = {"_ng_failure_class": "timeout_exceeded", "_ng_failure_terminal": True}
        if failure_kind:
            result["failure_kind"] = failure_kind
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await RolloutCollectionHelper().run_from_config(runner_config)
    runner_config.resume_from_cache = True
    client.post.reset_mock()
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert not client.post.called
    runner_config.retry_terminal_timeouts = True
    client.post.side_effect = None
    client.post.return_value = FakeResponse(200, {"reward": 1.0, "response": {}})
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert client.post.call_count == 2
    state = RolloutStore.read(Path(runner_config.output_jsonl_fpath))
    assert (state.coverage()["successful"], state.coverage()["attempts"]) == (3, 5)


async def test_structured_failure_preserves_native_metadata_and_transport_uncertainty(monkeypatch):
    row = failing_row()
    install_fake_server_client(monkeypatch, AsyncMock(side_effect=TimeoutError("no reply")))
    owned_row, failure = await next(RolloutCollectionHelper().run_outcomes([row], run_id="owner"))
    assert failure.run_id == "owner"
    assert (failure.source, failure.delivery, failure.failure.stage) == ("collector", "possibly_delivered", None)
    record = collection._episode_record(
        {
            "task_id": {},
            "failure": {
                "failure_reason": "judge unavailable",
                "terminal": False,
                "failure_kind": "judge_failed",
                "stage": "verification",
                "partial_response": {"output": []},
            },
        }
    )
    native = collection._failure_outcome(owned_row, record, "agent")
    assert (native.source, native.delivery, native.failure.failure_kind, native.failure.stage) == (
        "environment",
        "delivered",
        "judge_failed",
        "verification",
    )
    assert native.failure.failure_reason == "judge unavailable"
    assert "partial_response" not in native.model_dump()["failure"]
    assert record["_ng_failure_partial_response"] == {"output": []}


@pytest.mark.parametrize("field", ["policy_base_url", "policy_api_key"])
def test_shipped_agent_runtime_references_do_not_change_identity(tmp_path, field):
    servers = OmegaConf.to_container(
        OmegaConf.load(
            Path(__file__).parents[3] / "responses_api_agents/anyterminal_agent/configs/anyterminal_claude_code.yaml"
        ),
        resolve=False,
    )
    servers.update(policy_model_name="model", policy_api_key="key-a", policy_base_url="http://a/v1")
    rows = [failing_row() | {"agent_ref": {"name": "anyterminal_claude_code"}}]
    source = tmp_path / "tasks.jsonl"
    source.write_text(json.dumps(rows[0]) + "\n")
    before = RunManifest.create(source, rows, {}, servers)
    assert (
        RunManifest.create(source, rows, {}, servers | {field: "new-location-or-credential"}).config_digest
        == before.config_digest
    )
    assert (
        RunManifest.create(source, rows, {}, servers | {"policy_model_name": "another-model"}).config_digest
        != before.config_digest
    )
    settings = servers["anyterminal_claude_code"]["responses_api_agents"]["anyterminal_agent"]["agent_kwargs"]
    settings["max_turns"] = 10
    assert RunManifest.create(source, rows, {}, servers).config_digest != before.config_digest


@pytest.mark.parametrize("alias", [False, True])
async def test_unclassified_structured_failure_is_persisted_and_retried(runner_config, monkeypatch, alias):
    from nemo_gym.rollouts.rollout_store import RolloutStore

    async def post(**kwargs):
        row = kwargs["json"]
        if row["task"] == 0:
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        return FakeResponse(
            200,
            {
                "_ng_failure_class": "environment_server_failed",
                "_ng_failure_kind": None,
                "failure_reason": "Service unavailable",
            },
        )

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    saved = RolloutStore.read(output)
    assert (saved.coverage()["successful"], saved.coverage()["failed"]) == (1, 2)
    assert all(row["_ng_failure_record"]["failure"].get("failure_kind") is None for row in saved.failures())
    assert all("reward" not in row for row in saved.failures())
    if alias:
        shortcut = output.with_name("shortcut.jsonl")
        shortcut.symlink_to(output)
        runner_config.output_jsonl_fpath = str(shortcut)
    client.post.reset_mock()
    client.post.side_effect = None
    client.post.return_value = FakeResponse(200, {"reward": 0.0, "response": {}})
    runner_config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert client.post.call_count == 2
    assert RolloutStore.read(output).coverage()["successful"] == 3
    if alias:
        assert shortcut.is_symlink()
        assert not collection.failures_path_for(shortcut).exists()


@pytest.mark.parametrize("explicit", [False, True])
async def test_direct_invocations_own_run_identity_without_mutating_inputs(monkeypatch, explicit):
    install_fake_server_client(
        monkeypatch, AsyncMock(return_value=FakeResponse(200, {"_ng_failure_class": "judge_failed"}))
    )
    row = failing_row()
    original = dict(row)
    helper = RolloutCollectionHelper()
    first_row, first = await next(helper.run_outcomes([row], run_id="one" if explicit else None))
    second_row, second = await next(helper.run_outcomes([row], run_id="two" if explicit else None))
    assert first.run_id != second.run_id
    assert row == original
    assert first_row["_ng_run_id"] == first.run_id
    assert second_row["_ng_run_id"] == second.run_id
    stamped = row | {"_ng_run_id": "saved"}
    _, preserved = await next(helper.run_outcomes([stamped]))
    _, overridden = await next(helper.run_outcomes([stamped], run_id="new"))
    assert preserved.run_id == "saved" and overridden.run_id == "new"
    assert stamped["_ng_run_id"] == "saved"


@pytest.mark.parametrize("failure_class", ["transient", "permanent", "incomplete"])
async def test_nonjudge_failure_retains_response_only_as_diagnostics(runner_config, monkeypatch, failure_class):
    from nemo_gym.rollouts.rollout_store import RolloutStore

    response = {
        "id": "actual-answer",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "42"}]}],
    }

    async def post(**kwargs):
        if kwargs["json"]["task"] == 0:
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        return FakeResponse(200, {"reward": 0.0, "response": response, "_ng_failure_class": failure_class})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await RolloutCollectionHelper().run_from_config(runner_config)
    failures = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert len(failures) == 2
    for saved in failures:
        assert saved["_ng_failure_response"] == response
        assert "response" not in saved and "reward" not in saved
        assert "response" not in saved["_ng_failure_record"]


@pytest.mark.parametrize("change", ["model", "verifier", "address"])
async def test_no_serve_resume_uses_running_server_identity(runner_config, monkeypatch, change):
    phase = "A"

    async def post(**kwargs):
        row = kwargs["json"]
        if phase == "A" and row["task"] == 1:
            return FakeResponse(200, known_pre_answer_provider_failure())
        return FakeResponse(200, {"reward": 1.0, "response": {}, "model_used": phase})

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict.my_agent.responses_api_agents.impl.update(
        {"model_server": {"name": "policy"}, "resources_server": {"name": "verifier"}}
    )
    client.global_config_dict.policy = {"responses_api_models": {"openai_model": {"model": "A", "host": "old"}}}
    client.global_config_dict.verifier = {"resources_servers": {"example": {"prompt": "original"}}}
    helper = RolloutCollectionHelper()
    await helper.run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    saved = {path: path.read_bytes() for path in output.parent.iterdir() if path.is_file()}
    phase = "B"
    if change == "model":
        client.global_config_dict.policy.responses_api_models.openai_model.model = "B"
    elif change == "verifier":
        client.global_config_dict.verifier.resources_servers.example.prompt = "changed"
    else:
        client.global_config_dict.policy.responses_api_models.openai_model.host = "new"
    runner_config.resume_from_cache = True
    if change == "address":
        await helper.run_from_config(runner_config)
        assert client.post.await_count == 4
        assert RolloutStore.read(output).coverage()["complete"]
    else:
        with pytest.raises(ConfigError, match="incompatible resolved configuration"):
            await helper.run_from_config(runner_config)
        assert client.post.await_count == 3
        assert all(path.read_bytes() == data for path, data in saved.items())


@pytest.mark.parametrize("missing", ["agent", "environment", "model", "verifier"])
def test_manifest_rejects_missing_required_server_configuration(saved_manifest, missing):
    source, rows, _, config, _, _, _ = saved_manifest
    rows[0]["agent_ref"] = {"name": "agent"}
    servers = {
        "agent": {
            "responses_api_agents": {
                "impl": {
                    "model_server": {"name": "model"},
                    "resources_server": {"type": "resources_servers", "name": "verifier"},
                }
            }
        },
        "model": {"responses_api_models": {"impl": {"model": "model-A"}}},
        "verifier": {"resources_servers": {"impl": {}}},
        "environment": {"environment_servers": {"impl": {"agent_server": {"name": "agent"}}}},
    }
    rows[0]["_ng_environment_server"] = "environment"
    del servers[missing]
    with pytest.raises(ConfigError, match="configuration.*" + missing):
        RunManifest.create(source, rows, config, servers)


@pytest.mark.parametrize("route_failures", [False, True])
@pytest.mark.parametrize("all_unscored", [False, True])
async def test_execute_only_completions_are_saved_and_reused(runner_config, monkeypatch, route_failures, all_unscored):
    runner_config.route_failures_to_sidecar = route_failures

    async def post(**kwargs):
        row = kwargs["json"]
        # Stirrup's execute_only /run contract retains the real generated
        # response and cached deliverables, but deliberately omits reward.
        result = {"response": {"output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]}}
        if all_unscored or row["task"]:
            result.update(execute_only=True, deliverables_dir="/cached/completed", elapsed_seconds=3.0)
        else:
            result["reward"] = 1.0
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    helper = RolloutCollectionHelper()
    await helper.run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    store = RolloutStore.read(output)
    coverage = store.coverage()
    assert coverage["successful"] == 3 and coverage["failed"] == 0 and coverage["complete"]
    assert coverage["unscored"] == (3 if all_unscored else 2)
    assert all("reward" not in row for row in store.selected("success") if row.get("execute_only"))
    saved = output.read_bytes()
    runner_config.resume_from_cache = True
    await helper.run_from_config(runner_config)
    assert client.post.await_count == 3 and output.read_bytes() == saved


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"execute_only": True},
        {"response": {}},
        {"execute_only": "true", "response": {}},
        {"execute_only": True, "response": {}, "reward": None},
        {"execute_only": True, "response": {}, "reward": False},
    ],
)
def test_unscored_support_does_not_accept_malformed_results(result):
    with pytest.raises(collection.InvalidRolloutResult):
        collection._normalize_rollout_outcome(failing_row() | {"_ng_run_id": "test"}, result)


@pytest.mark.parametrize("direct", [False, True])
async def test_reserved_explicit_id_is_rejected_before_dispatch(runner_config, monkeypatch, direct):
    row = failing_row() | {"_ng_rollout_id": "case-a1"}
    client = install_fake_server_client(
        monkeypatch, AsyncMock(return_value=FakeResponse(200, {"_ng_failure_class": "judge_failed"}))
    )
    helper = RolloutCollectionHelper()
    with pytest.raises(ConfigError, match="reserved (?:attempt )?suffix"):
        if direct:
            await next(helper.run_outcomes([row], run_id="test"))
        else:
            Path(runner_config.input_jsonl_fpath).write_text(json.dumps(row) + "\n")
            await helper.run_from_config(runner_config)
    client.post.assert_not_called()


async def test_resumed_collector_dispatches_longest_previous_failure_first(runner_config, monkeypatch):
    dispatched = []
    phase = "fail"

    async def post(**kwargs):
        task = kwargs["json"]["task"]
        dispatched.append(task)
        if phase == "fail":
            return FakeResponse(200, {"_ng_failure_class": "agent_run_error", "elapsed_seconds": [5, 20, 10][task]})
        return FakeResponse(200, {"response": {}, "reward": 1.0})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    helper = RolloutCollectionHelper()
    with pytest.raises(RuntimeError, match="None of the 3 dispatched"):
        await helper.run_from_config(runner_config)
    assert dispatched == [0, 1, 2]
    dispatched.clear()
    phase = "success"
    runner_config.resume_from_cache = runner_config.dispatch_longest_first = True
    await helper.run_from_config(runner_config)
    assert dispatched == [1, 2, 0]
    assert RolloutStore.read(Path(runner_config.output_jsonl_fpath)).coverage()["complete"]


@pytest.mark.parametrize("mask_setting", [None, True, False], ids=["default", "strict", "attributed-opt-out"])
@pytest.mark.parametrize("judge_failed", [False, True], ids=["completed", "judge-failure"])
async def test_incomplete_capture_policy_preserves_recovery_accounting(
    runner_config, monkeypatch, tmp_path, mask_setting, judge_failed
):
    from nemo_gym.models.token_capture.records import ParentResolutionStatus, TokenEntry, stamp_lineage
    from nemo_gym.models.token_capture.store import TokenCaptureStore

    runner_config.limit = 1
    captures = TokenCaptureStore(tmp_path / "tokens")
    settings = {"enabled": True, "all_agents": True, "dir": str(tmp_path / "tokens")}
    if mask_setting is not None:
        settings["mask_incomplete_when_attributed"] = mask_setting
    if judge_failed:
        # Even a masked saved answer from a judge failure must not enter the
        # completed-capture denominator or trip the training quality guard.
        settings.update(max_mask_fraction=0.0, mask_fraction_min_samples=1)
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {"token_id_capture": settings})
    monkeypatch.setattr(collection, "installed_token_source", lambda: captures)
    output_items = [
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "final answer", "annotations": []}],
        }
    ]

    async def post(**kwargs):
        entry = TokenEntry(
            capture_key="0-0",
            model_call_id="kept-answer",
            model="m",
            prompt_token_ids=[1, 2, 3],
            generation_token_ids=[4, 5],
            generation_log_probs=[-0.1, -0.2],
            output_items=output_items,
            token_item_index=0,
        )
        stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
        captures.append(entry)
        await captures.mark_incomplete("0-0", "uncommitted-call")
        result = {"response": {"model": "m", "output": output_items}}
        result.update({"_ng_failure_class": "judge_failed"} if judge_failed else {"reward": 1.0})
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    if judge_failed:
        with pytest.raises(RuntimeError, match="None of the 1 dispatched rollouts produced a result"):
            await RolloutCollectionHelper().run_from_config(runner_config)
    else:
        await RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    saved_path = collection.failures_path_for(output) if judge_failed else output
    [saved] = read_records(saved_path)
    assert saved.get("mask_sample", False) is (mask_setting is not False)
    assert saved["_ng_token_capture"]["capture_incomplete"] is True
    assert saved["_ng_token_capture"]["terminal_attribution"]["chain"] == "delivered"
    assert saved["response"]["output"][0]["generation_token_ids"] == [4, 5]
    history = RolloutStore.read(output)
    coverage = history.coverage()
    assert coverage["successful"] == int(not judge_failed)
    assert coverage["failed"] == int(judge_failed)
    assert coverage["masked"] == int(not judge_failed and mask_setting is not False)
    assert bool(captures.read_entries("0-0")) is (judge_failed or mask_setting is not False)
    if judge_failed:
        assert "reward" not in saved
        assert list(read_records(output)) == []
        assert history.pending(3) == []
        runner_config.resume_from_cache = True
        client.post.reset_mock()
        try:
            await RolloutCollectionHelper().run_from_config(runner_config)
        except RuntimeError:
            pass
        assert client.post.await_count == 0
    else:
        assert saved["reward"] == 1.0
        runner_config.resume_from_cache = True
        client.post.reset_mock()
        await RolloutCollectionHelper().run_from_config(runner_config)
        assert not client.post.called


@pytest.mark.parametrize("latest_outcome", ["failure", "interrupted", "omitted", "suppressed_retry"])
@pytest.mark.parametrize("retain_results", [False, True])
async def test_batch_status_uses_current_journal_attempts(tmp_path, monkeypatch, latest_outcome, retain_results):
    """Collection and offline status cannot revive an older success or failure."""
    from nemo_gym.rollouts.batch_status import observe_materialized_rows
    from nemo_gym.rollouts.rollout_collection import RolloutAggregationConfig, RolloutAggregationHelper

    monkeypatch.setattr(collection, "get_global_config_dict", lambda: {})
    source = tmp_path / "inputs.jsonl"
    source.write_text(json.dumps(failing_row() | {"task_source": "my_agent_source"}) + "\n")
    output = tmp_path / "rollouts.jsonl"
    batch_manifest = tmp_path / "batch_manifest.json"
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        batch_manifest_fpath=str(batch_manifest),
        retain_results_in_memory=retain_results,
        disable_aggregation=True,
        disable_health_check=True,
        upload_rollouts=False,
    )
    rows = RolloutCollectionHelper._preprocess_rows_from_config(None, config)
    observed = observe_materialized_rows(rows)["my_agent"]
    batch_manifest.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "members": {
                    "benchmark": {
                        "agent_name": "my_agent",
                        "task_sources": observed.task_sources,
                        "dataset_sha256": observed.dataset_sha256,
                        "expected_task_count": observed.task_count,
                        "expected_rollout_count": observed.rollout_count,
                        "repeat_policy": observed.repeat_policy.model_dump(),
                        "resolved_recipe_sha256": "a" * 64,
                        "metric_keys": [],
                    }
                },
            }
        )
    )
    post = AsyncMock(return_value=FakeResponse(200, {"reward": 1.0, "response": {}}))
    install_fake_server_client(monkeypatch, post)
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "4" if latest_outcome == "suppressed_retry" else "1")
    await RolloutCollectionHelper().run_from_config(config)
    success = list(read_records(output))[0]
    original_output = output.read_bytes()
    store = RolloutStore.read(output)
    with RolloutStore.start_or_resume(output, lambda: (rows, store.manifest), resume=True) as writer:
        older_failure = rows[0] | {"_ng_run_id": store.manifest.run_id, "_ng_attempt_index": 1}
        writer.record_dispatch(older_failure)
        writer.record_outcome(older_failure | {"_ng_failure_class": "agent_run_error"})
        latest = older_failure | {"_ng_attempt_index": 2}
        writer.record_dispatch(latest)
        if latest_outcome in {"failure", "suppressed_retry"}:
            writer.record_outcome(latest | {"_ng_failure_class": "provider_unavailable"})
        elif latest_outcome == "omitted":
            writer.record_omission(latest, "No reusable answer")
    assert success["reward"] == 1.0
    post.reset_mock()
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    resumed = config.model_copy(update={"resume_from_cache": True})
    if latest_outcome == "suppressed_retry":
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "4")
        post.return_value = FakeResponse(200, {"_ng_no_persist": True})
        # The only selected outcome is now an omission. The run has no
        # completed tasks, and status must not revive the older score.
        from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

        with pytest.raises(IncompleteEvaluationError) as error:
            await RolloutCollectionHelper().run_from_config(resumed)
        assert error.value.exit_code == 76
        post.assert_awaited_once()
        post.reset_mock()
    else:
        await RolloutCollectionHelper().run_from_config(resumed)
    expected_failures = {"provider_unavailable": 1} if latest_outcome == "failure" else {}
    status = json.loads((tmp_path / "batch_status.json").read_text())["members"]["my_agent"]
    assert status["completed_rollout_count"] == 0
    assert status["remaining_rollout_count"] == 1
    assert status["failures_by_class"] == expected_failures
    await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(output),
            output_jsonl_fpath=str(output),
            merge_shards=False,
            batch_manifest_fpath=str(batch_manifest),
            disable_health_check=True,
        )
    )
    offline = json.loads((tmp_path / "batch_status.json").read_text())["members"]["my_agent"]
    assert offline["completed_rollout_count"] == 0
    assert offline["remaining_rollout_count"] == 1
    assert offline["failures_by_class"] == expected_failures
    post.assert_not_awaited()
    assert output.read_bytes() == original_output


@pytest.mark.parametrize("kind", ["admission", "kill_shaped", "kill_shaped_with_kind", "judge_failed"])
@pytest.mark.parametrize("mixed_success", [False, True])
async def test_interruption_failures_do_not_spend_budget_or_create_retry_progress(
    runner_config, monkeypatch, kind, mixed_success
):
    from nemo_gym.cli.eval import _check_saved_completion
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
    runner_config.require_complete = True
    if kind == "admission":
        Path(runner_config.input_jsonl_fpath).write_text(
            "".join(
                json.dumps({"task_id": {"taskset": "native", "task_id": str(i)}, "task_input": {}}) + "\n"
                for i in range(3)
            )
        )
        runner_config.environment_server_routes = {"native": "environment"}

    async def post(**kwargs):
        row = kwargs["json"]
        if kind == "admission":
            result = {"episode_id": row["episode_id"], "task_id": row["task"]["task_id"]}
            if mixed_success and row["task"]["task_id"]["task_id"] == "0":
                result["result"] = {"reward": 1.0}
            else:
                result["failure"] = {"failure_reason": "Queue deadline", "terminal": False, "stage": "admission"}
            return FakeResponse(200, result)
        if mixed_success and row["task"] == 0:
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        result = {"_ng_failure_class": kind, "_ng_failure_message": "Interrupted or unavailable"}
        if kind == "kill_shaped_with_kind":
            result.update(_ng_failure_class="kill_shaped", failure_kind="agent_request_failed")
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    if kind == "admission":
        client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    output = Path(runner_config.output_jsonl_fpath)
    for invocation in range(3):
        unknown_kill = kind in ("kill_shaped", "kill_shaped_with_kind")
        # An interruption with no recorded eligible cause stops automatic recovery: nothing stays retryable.
        expected_exit = (
            76 if kind == "judge_failed" else 76 if unknown_kill else (75 if mixed_success and invocation == 0 else 1)
        )
        with pytest.raises(IncompleteEvaluationError) as error:
            await RolloutCollectionHelper().run_from_config(runner_config)
        assert error.value.exit_code == expected_exit
        with pytest.raises(IncompleteEvaluationError) as saved_error:
            _check_saved_completion(output)
        assert saved_error.value.exit_code == expected_exit
        reader = RolloutStore.read(output)
        counted = (3 - int(mixed_success)) if kind == "judge_failed" else 0
        assert reader.coverage()["counted_failures"] == counted
        assert len(reader.pending(3)) == (0 if unknown_kill or kind == "judge_failed" else 3 - int(mixed_success))
        assert all("reward" not in row for row in reader.failures())
        runner_config.resume_from_cache = True


async def test_non_json_http_200_is_persisted_as_terminal_protocol_failure(runner_config, monkeypatch):
    from nemo_gym.client.http_client import get_response_json
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

    response = FakeResponse(200)
    response.read = AsyncMock(return_value=b"<html>not JSON</html>")
    install_fake_server_client(monkeypatch, AsyncMock(return_value=response))
    monkeypatch.setattr(collection, "get_response_json", get_response_json)
    with pytest.raises(IncompleteEvaluationError) as error:
        await RolloutCollectionHelper().run_from_config(runner_config)
    assert error.value.exit_code == 76
    reader = RolloutStore.read(Path(runner_config.output_jsonl_fpath))
    assert len(reader.failures()) == 3
    assert reader.pending(3) == []
    for row in reader.failures():
        record = row["_ng_failure_record"]
        assert record["delivery"] == "delivered"
        assert record["failure"]["terminal"] is True
        assert record["failure"]["failure_kind"] == "environment_protocol_violation"


async def test_collector_passes_saved_reward_and_mask_to_outcome_metrics(runner_config, monkeypatch):
    from unittest.mock import Mock

    install_fake_server_client(
        monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 0.5, "mask_sample": True, "response": {}}))
    )
    snapshots = []
    observed = Mock(
        side_effect=lambda result, outcome, name: snapshots.append((json.loads(json.dumps(result)), outcome))
    )
    monkeypatch.setattr(collection, "_record_rollout_outcome", observed)
    await RolloutCollectionHelper().run_from_config(runner_config)
    saved = list(read_records(Path(runner_config.output_jsonl_fpath)))
    assert len(saved) == observed.call_count == 3
    assert [result for result, outcome in snapshots] == saved
    assert all(outcome == "scored" for result, outcome in snapshots)
    runner_config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert observed.call_count == 3


@pytest.mark.parametrize("code", ["ENOSYS", "EOPNOTSUPP", "ENOLCK"])
def test_run_lock_reports_unsupported_filesystem(tmp_path, monkeypatch, code):
    import errno

    import nemo_gym.rollouts.rollout_recovery as recovery

    def unsupported(*args):
        raise OSError(getattr(errno, code), "locking unavailable")

    monkeypatch.setattr(recovery.fcntl, "flock", unsupported)
    with pytest.raises(ConfigError, match="filesystem must support flock across all writer nodes"):
        with recovery.run_lock(tmp_path / "out.jsonl"):
            pytest.fail("Unsupported locking must refuse collection")


def test_run_lock_refusal_names_owner_and_releases_after_exit(tmp_path, monkeypatch):
    import os
    import socket

    from nemo_gym.rollouts.rollout_recovery import run_lock, run_lock_path_for

    output = tmp_path / "out.jsonl"
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    with run_lock(output):
        holder = json.loads(run_lock_path_for(output).read_text())
        assert holder == {"pid": os.getpid(), "host": socket.gethostname(), "SLURM_JOB_ID": "12345"}
        with pytest.raises(ConfigError) as error:
            with run_lock(output):
                pytest.fail("A second writer must be refused")
        assert str(os.getpid()) in str(error.value)
        assert socket.gethostname() in str(error.value)
        assert "12345" in str(error.value)
    with run_lock(output):
        pass  # Persisted owner metadata is not itself a lock.


@pytest.mark.parametrize(
    ("field", "before", "after"),
    [
        ("resubmit", False, True),
        ("health_check_max_final_failure_fraction", None, 0.02),
        ("health_check_max_not_final_failure_fraction", 0.01, 0.2),
        ("dispatch_start_report_within_s", 60, 30),
        ("dispatch_start_report_min_fraction", 0.99, 0.9),
        ("dispatch_all_started_within_s", 60, 90),
        ("server_queue_metrics_urls", ["http://node-a:8000"], ["http://node-b:8000"]),
        ("server_queue_max_waiting_ratio", 0.1, 0.2),
        ("server_queue_sample_interval_s", 30, 60),
        ("long_rollout_s", 60, 90),
        ("long_rollout_max_fraction", 0.05, 0.1),
        ("timing_summary_interval_s", 60, 30),
        ("timed_out_max_fraction", 0.01, 0.02),
        ("environment_protocol_violation_stop_after", 3, 0),
    ],
)
def test_resume_accepts_changed_monitoring_but_checks_task_settings(saved_manifest, field, before, after):
    source, rows, materialized, config, servers, _, path = saved_manifest
    config[field] = before
    saved = RunManifest.create(source, rows, config, servers)
    saved.write(path)
    config[field] = after
    current = RunManifest.create(source, rows, config, servers)
    resumed = validate_resume(path, current, materialized)
    assert resumed.run_id == saved.run_id
    assert resumed.identity_overridden is False

    # These spellings inside task data are still part of the experiment.
    config["task_parameters"] = {field: before}
    RunManifest.create(source, rows, config, servers).write(path)
    config["task_parameters"][field] = after
    with pytest.raises(ConfigError, match="incompatible resolved configuration"):
        validate_resume(path, RunManifest.create(source, rows, config, servers), materialized)


@pytest.mark.parametrize("drain", [False, True])
async def test_run_outcomes_early_close_cancels_requests_and_can_drain_typed_results(monkeypatch, drain):
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def post(**kwargs):
        task = kwargs["json"]["_ng_task_index"]
        if task == 2:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        payload = (
            {"reward": 1.0, "response": {}}
            if task == 0
            else {"_ng_failure_class": "judge_failed", "failure_reason": "Judge unavailable"}
        )
        return FakeResponse(200, payload)

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    outcomes = RolloutCollectionHelper().run_outcomes([failing_row(i) for i in range(3)])
    try:
        async with asyncio.timeout(5):
            first = await next(outcomes)
            await entered.wait()
            if drain:
                remaining = [await future for future in await outcomes.aclose_and_drain()]
                by_task = {row["_ng_task_index"]: result for row, result in [first, *remaining]}
                assert set(by_task) == {0, 1}
                assert by_task[0] == {"reward": 1.0, "response": {}}
                assert isinstance(by_task[1], RolloutFailureRecord)
                assert by_task[1].failure.failure_kind == "judge_failed"
                assert await outcomes.aclose_and_drain() == []
            else:
                await outcomes.aclose()
            assert cancelled.is_set()
            with pytest.raises(StopIteration):
                next(outcomes)
    finally:
        await outcomes.aclose()


@pytest.mark.parametrize("require_complete", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize(("retryable", "progress", "exit_code"), [(1, 1, 75), (1, 0, 1), (0, 1, 76)])
def test_e2e_completion_policy_respects_opt_in_and_interrupts(
    tmp_path, require_complete, interrupted, retryable, progress, exit_code
):
    from nemo_gym.cli.eval import _check_collection_completion
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

    output = tmp_path / "rollouts.jsonl"
    coverage_path_for(output).write_text(
        json.dumps(
            {
                "complete": False,
                "expected": 2,
                "successful": 1,
                "retryable": retryable,
                "progress_outcomes_recorded": progress,
            }
        )
    )
    options = {"require_complete": require_complete, "completed": not interrupted, "interrupted": interrupted}
    if not require_complete:
        _check_collection_completion(output, **options)
    elif interrupted:
        with pytest.raises(RuntimeError, match="collection interrupted"):
            _check_collection_completion(output, **options)
    else:
        with pytest.raises(IncompleteEvaluationError) as error:
            _check_collection_completion(output, **options)
        assert error.value.exit_code == exit_code
    # An unrelated collection error must not be replaced by the completion check.
    _check_collection_completion(output, require_complete=require_complete, completed=False)


async def test_health_reports_are_cleared_after_validation_and_written_under_run_lock(runner_config, monkeypatch):
    import nemo_gym.rollouts.rollout_health as rollout_health
    from nemo_gym.rollouts.rollout_recovery import run_lock

    output = Path(runner_config.output_jsonl_fpath)
    reports = [output.parent / name for name in ("quality_summary.json", "rollout_verdicts.jsonl")]
    for report in reports:
        report.write_text("old report")
    checked = []

    async def post(**kwargs):
        assert not any(report.exists() for report in reports)
        return FakeResponse(200, {"reward": 1.0, "response": {}})

    def health(path, config, landed, **kwargs):
        with pytest.raises(ConfigError, match="Another collector owns"):
            with run_lock(path):
                pytest.fail("Reporting must retain the collector's ownership")
        assert landed == {(0, 0), (1, 0), (2, 0)}
        assert kwargs["coverage"]["successful"] == 3
        checked.append(path)
        for report in reports:
            report.write_text("validated report")

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    monkeypatch.setattr(rollout_health, "_health_check_collected_rollouts", health)
    runner_config.disable_aggregation = runner_config.disable_health_check = False
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert checked == [output]
    runner_config.resume_from_cache = True
    Path(runner_config.input_jsonl_fpath).write_text('{"different": true}\n')
    with pytest.raises((ConfigError, ValueError)):
        await RolloutCollectionHelper().run_from_config(runner_config)
    with run_lock(output):
        with pytest.raises(ConfigError):
            await RolloutCollectionHelper().run_from_config(runner_config)
    assert checked == [output]
    assert all(report.read_text() == "validated report" for report in reports)


@pytest.mark.parametrize("specific_kind", ["judge_timeout", "judge_failed", "judge_invalid"])
@pytest.mark.parametrize("has_answer", [False, True])
async def test_judge_class_with_shared_kind_keeps_a_recoverable_saved_answer(
    runner_config, monkeypatch, specific_kind, has_answer
):
    from nemo_gym.eval.rollout_reverification import _is_judge_failure, _rollout_response

    answer = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "saved answer"}]}]}
    post = AsyncMock(
        return_value=FakeResponse(
            200,
            {
                "_ng_failure_class": "judge_failed",
                "failure_kind": specific_kind,
                **({"response": answer} if has_answer else {}),
            },
        )
    )
    install_fake_server_client(monkeypatch, post)
    with pytest.raises(RuntimeError, match="None of the 3 dispatched"):
        await RolloutCollectionHelper().run_from_config(runner_config)
    failures = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert len(failures) == 3
    for failure in failures:
        assert failure["_ng_failure_class"] == specific_kind
        if specific_kind != "judge_failed":
            assert failure["_ng_failure_legacy_class"] == "judge_failed"
        assert _is_judge_failure(failure)
        if has_answer:
            assert _rollout_response(failure) == answer
        else:
            with pytest.raises(ConfigError, match="has no `response`"):
                _rollout_response(failure)
        assert "reward" not in failure
    assert RolloutStore.read(Path(runner_config.output_jsonl_fpath)).pending() == []
    post.reset_mock()
    try:
        await RolloutCollectionHelper().run_from_config(runner_config.model_copy(update={"resume_from_cache": True}))
    except RuntimeError:
        pass
    post.assert_not_called()


async def test_timeout_retry_policy_survives_resume_until_explicitly_changed(runner_config, monkeypatch):
    from nemo_gym.rollouts.rollout_store import RolloutStore

    async def post(**kwargs):
        if kwargs["json"]["task"] == 0:
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        return FakeResponse(200, {"_ng_failure_class": "timeout_exceeded", "_ng_failure_terminal": True})

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    runner_config.retry_terminal_timeouts = True
    await RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    assert RolloutStore.read(output).manifest.retry_terminal_timeouts is True

    # A new CLI invocation omits the switch instead of implicitly resetting it.
    resume = RolloutCollectionConfig.model_validate(
        runner_config.model_dump(exclude={"retry_terminal_timeouts"}) | {"resume_from_cache": True}
    )
    client.post.reset_mock()
    await RolloutCollectionHelper().run_from_config(resume)
    assert client.post.call_count == 2
    assert RolloutStore.read(output).coverage()["failed_not_final"] == 2

    # An explicit false is a deliberate policy change, saved for future readers.
    resume.retry_terminal_timeouts = False
    client.post.reset_mock()
    await RolloutCollectionHelper().run_from_config(resume)
    assert not client.post.called
    offline = RolloutStore.read(output).coverage()
    assert offline["retry_terminal_timeouts"] is False
    assert offline["failed_final"] == 2


async def test_typed_episode_outcomes_settle_stop_or_retry_through_collection_and_resume(runner_config, monkeypatch):
    """Native HTTP serialization, collection, durable selection and aggregation use the same settled outcomes."""
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from pydantic import BaseModel

    from nemo_gym.core.episode_types import BaseEpisodeRequest, BaseEpisodeResponse
    from nemo_gym.core.responses_api_types import NeMoGymResponse
    from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
    from nemo_gym.server_runtime.base_resources_server import AggregateMetricsRequest
    from nemo_gym.server_runtime.single_agent_turn_types import SingleAgentTurnResponse
    from nemo_gym.utils.path_utils import aggregate_metrics_path_for

    class TaskInput(BaseModel):
        pass

    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
    Path(runner_config.input_jsonl_fpath).write_text(
        "".join(
            json.dumps({"task_id": {"taskset": "native", "task_id": str(i)}, "task_input": {}}) + "\n"
            for i in range(7)
        )
    )
    runner_config.environment_server_routes = {"native": "environment"}
    runner_config.disable_aggregation = False
    answer = NeMoGymResponse.model_validate(
        {
            "id": "kept",
            "object": "response",
            "created_at": 0,
            "model": "fixture",
            "status": "completed",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {"id": "message", "type": "message", "role": "assistant", "status": "completed", "content": []}
            ],
        }
    ).model_dump(mode="json")
    calls: list[tuple[str, int]] = []
    aggregated: list[list[dict]] = []
    app = FastAPI()

    @app.post("/run")
    async def run_episode(payload: dict):
        request = BaseEpisodeRequest[TaskInput].model_validate(payload)
        task = request.task.task_id.task_id
        calls.append((task, request.episode_id.attempt))
        reply = {"episode_id": request.episode_id, "task_id": request.task.task_id}
        if task == "0":
            reply["result"] = {"reward": 1.0}
        elif task == "1":  # Explicit policy final zero, without a fabricated verifier result.
            reply["result"] = {
                "_ng_failure_class": "model_policy_response_timeout",
                "_ng_failure_terminal": True,
                "_ng_failure_counts_as_zero": True,
            }
        elif task == "2":  # No answer was produced; an admission refusal preserves previously spent attempts.
            reply["failure"] = {
                "failure_reason": "Infrastructure unavailable before answer",
                "terminal": False,
                "failure_kind": "transport_timeout",
                "stage": "admission" if request.episode_id.attempt == 1 else "agent",
            }
        elif task == "3":
            reply["result"] = {
                "_ng_failure_class": "judge_failed",
                "failure_kind": "judge_failed",
                "reward": 0.0,
                "response": answer,
            }
        elif task == "4":  # An unknown interruption grants no automatic retry and invents no model zero.
            reply["failure"] = {
                "failure_reason": "Interrupted, cause unknown",
                "terminal": False,
                "failure_kind": "kill_shaped",
            }
        elif task == "5":  # Ordinary wrong answer remains a measured zero.
            reply["result"] = {"reward": 0.0, "response": answer}
        else:  # Cleanup failed after the completed answer; repeating the episode would regenerate it.
            reply["failure"] = {
                "failure_reason": "Cleanup not confirmed",
                "terminal": False,
                "failure_kind": "harness_termination_unconfirmed",
                "stage": "cleanup",
                "partial_response": answer,
            }
            return SingleAgentTurnResponse.model_validate(reply)
        return BaseEpisodeResponse[dict].model_validate(reply)

    @app.post("/aggregate_metrics")
    async def aggregate(payload: AggregateMetricsRequest):
        rows = [dict(row) for row in payload.verify_responses]
        aggregated.append(rows)
        return compute_aggregate_metrics(rows)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://native-test") as http:

        async def post(*, server_name, url_path, json, **kwargs):
            assert server_name == "environment"
            payload = json.model_dump(mode="json") if isinstance(json, BaseModel) else json
            response = await http.post(url_path, json=payload)
            return FakeResponse(response.status_code, response.json())

        client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
        output = Path(runner_config.output_jsonl_fpath)
        await RolloutCollectionHelper().run_from_config(runner_config)
        first = RolloutStore.read(output)
        assert sorted(calls) == [(str(i), 0) for i in range(7)]
        assert first.coverage()["final_zeros"] == 1
        assert [row["_ng_task_index"] for row in first.pending()] == [2]
        assert sorted((row["_ng_task_index"], row["reward"]) for row in aggregated[-1]) == [
            (0, 1.0),
            (1, 0.0),
            (5, 0.0),
        ]
        metrics = json.loads(aggregate_metrics_path_for(output).read_text())
        assert metrics[0]["agent_metrics"]["mean/reward"] == pytest.approx(1 / 3)
        failures = {row["_ng_task_index"]: row for row in first.failures()}
        assert "reward" not in failures[1] and "response" not in failures[1]
        assert not failures[1].get("ng_verifier_invocations")
        assert failures[1]["_ng_failure_counts_as_zero"] is True
        assert failures[4]["_ng_failure_class"] == "kill_shaped"
        assert failures[6]["_ng_failure_class"] == "harness_termination_unconfirmed"
        assert not failures[4].get("_ng_failure_counts_as_zero")
        assert first.coverage()["failed"] == 5  # Policy zero remains a health failure.
        failure_bytes = output.with_name(output.stem + "_failures.jsonl").read_bytes()

        runner_config.resume_from_cache = True
        calls.clear()
        # Admission is free, but does not erase the first charged failure. Two more charged failures exhaust 3.
        for _ in range(4):
            await RolloutCollectionHelper().run_from_config(runner_config)
        assert calls == [("2", 1), ("2", 2), ("2", 3)]
        reloaded = RolloutStore.read(output)
        assert reloaded.pending() == []
        kept = {row["_ng_task_index"]: row for row in reloaded.failures()}
        assert kept[3]["response"] == kept[6]["_ng_failure_partial_response"] == answer
        assert reloaded.coverage()["final_zeros"] == 1 and reloaded.coverage()["successful"] == 2
        assert kept[2]["_ng_attempt_index"] == 3 and kept[2]["_ng_failure_max_attempts"] == 3
        assert reloaded.coverage()["failure_budget_exhausted"] == 1
        assert output.with_name(output.stem + "_failures.jsonl").read_bytes().startswith(failure_bytes)
        assert all(
            sorted((row["_ng_task_index"], row["reward"]) for row in rows) == [(0, 1.0), (1, 0.0), (5, 0.0)]
            for rows in aggregated
        )


def _identity_case(tmp_path: Path, settings: dict) -> tuple:
    from nemo_gym.rollouts.rollout_recovery import RunManifest

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n")
    materialized = tmp_path / "materialized.jsonl"
    materialized.write_text("")
    global_config = {"policy_model": {"responses_api_models": {"vllm_model": {"model": "demo-model", **settings}}}}
    return RunManifest.create(source, [], {}, global_config), materialized


def _saved_by_an_earlier_gym(tmp_path: Path, settings: dict) -> Path:
    """A manifest whose configuration digest was taken from the identity as resolved, as earlier Gym recorded it."""
    from nemo_gym.rollouts.rollout_recovery import _configuration_identity, _digest

    manifest, _ = _identity_case(tmp_path, settings)
    global_config = {"policy_model": {"responses_api_models": {"vllm_model": {"model": "demo-model", **settings}}}}
    path = tmp_path / "rollouts_manifest.json"
    manifest.model_copy(update={"config_digest": _digest(_configuration_identity({}, global_config, []))}).write(path)
    return path


NULL_DEFAULTS = {"chat_template_kwargs": None, "sampling_overrides": None, "extra_body": None}


@pytest.mark.parametrize("kept", [{}, {"sampling_overrides": {"temperature": 1.0}}])
def test_a_run_saved_with_since_removed_null_defaults_resumes_without_them(tmp_path: Path, kept: dict) -> None:
    from nemo_gym.rollouts.rollout_recovery import validate_resume

    saved = _saved_by_an_earlier_gym(tmp_path, NULL_DEFAULTS | kept)
    current, materialized = _identity_case(tmp_path, kept)

    assert validate_resume(saved, current, materialized) is not None


def test_a_run_saved_by_an_earlier_gym_with_the_same_settings_resumes(tmp_path: Path) -> None:
    from nemo_gym.rollouts.rollout_recovery import validate_resume

    saved = _saved_by_an_earlier_gym(tmp_path, {"extra_body": {"seed": 1}})
    current, materialized = _identity_case(tmp_path, {"extra_body": {"seed": 1}})

    assert validate_resume(saved, current, materialized) is not None


@pytest.mark.parametrize(
    "drift",
    [{"model": "other-model"}, {"extra_body": {"seed": 2}}, {"chat_template_kwargs": {"thinking": True}}],
)
def test_any_other_configuration_drift_is_still_refused(tmp_path: Path, drift: dict) -> None:
    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.rollouts.rollout_recovery import validate_resume

    saved = _saved_by_an_earlier_gym(tmp_path, NULL_DEFAULTS)
    current, materialized = _identity_case(tmp_path, drift)

    with pytest.raises(ConfigError, match="incompatible resolved configuration"):
        validate_resume(saved, current, materialized)


def test_a_new_manifest_treats_a_null_setting_as_absent(tmp_path: Path) -> None:
    from nemo_gym.rollouts.rollout_recovery import validate_resume

    with_null, materialized = _identity_case(tmp_path, {"extra_body": None})
    path = tmp_path / "rollouts_manifest.json"
    with_null.write(path)
    without, _ = _identity_case(tmp_path, {})

    assert with_null.config_digest == without.config_digest
    assert validate_resume(path, without, materialized) is not None


@pytest.mark.parametrize("succeeded", [0, 1], ids=["all-rejected", "one-succeeded"])
async def test_rejected_sandbox_credentials_end_the_run_without_a_retry(runner_config, monkeypatch, succeeded):
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

    # An orchestrated run requires every rollout, so the run ends even after a rollout succeeded.
    runner_config.require_complete = True
    calls = []

    async def post(**kwargs):
        calls.append(kwargs["json"])
        if len(calls) <= succeeded:
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        return FakeResponse(
            200,
            {
                "_ng_failure_class": "infrastructure_error",
                "failure_kind": "provider_credentials_rejected",
                "reward": 0,
                "response": {},
            },
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    with pytest.raises(IncompleteEvaluationError, match="refused the credentials") as raised:
        await RolloutCollectionHelper().run_from_config(runner_config)

    assert raised.value.exit_code == 76
    assert raised.value.failure_kind == "provider_credentials_rejected"
    assert "gym eval resubmit --recover" in str(raised.value)


@pytest.mark.parametrize(
    ("kind", "stop_text"),
    [
        ("provider_quota_exhausted", "the grading provider's quota is exhausted"),
        ("provider_credentials_rejected", "refused the credentials"),
    ],
)
@pytest.mark.parametrize("succeeded", [0, 1], ids=["all-stopped", "one-scored"])
async def test_a_grading_provider_stop_ends_the_run_without_a_retry(
    runner_config, monkeypatch, kind, stop_text, succeeded
):
    """Modelled on the rejected sandbox credentials test above, for a grading provider's judge-class failure rows."""
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

    runner_config.require_complete = True
    calls = []

    async def post(**kwargs):
        calls.append(kwargs["json"])
        if len(calls) <= succeeded:
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        return FakeResponse(
            200,
            {
                "_ng_failure_class": "judge_failed",
                "failure_kind": kind,
                "failure_reason": "AA quota exhausted, resets at 2026-11-07 21:33 UTC; grade with replay or resubmit",
                "mask_sample": True,
                "reward": 0,
                "response": {},
            },
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    with pytest.raises(IncompleteEvaluationError, match=stop_text) as raised:
        await RolloutCollectionHelper().run_from_config(runner_config)

    assert raised.value.exit_code == 76 and raised.value.failure_kind == kind
    assert "gym eval resubmit --recover" in str(raised.value)
    if kind == "provider_quota_exhausted":
        assert "resets at 2026-11-07 21:33 UTC" in str(raised.value)


@pytest.mark.parametrize(
    ("failure_class", "kind"),
    [
        ("infrastructure_error", "provider_credentials_rejected"),
        ("judge_failed", "provider_credentials_rejected"),
        ("judge_failed", "provider_quota_exhausted"),
    ],
)
async def test_a_credentials_or_quota_stop_writes_no_aggregate(runner_config, monkeypatch, failure_class, kind):
    """The stop is a rejection like an incomplete run: one rollout scored, yet no score is computed or left behind.

    Allowing an incomplete aggregate does not change that: a provider stop is not unrecoverable rollouts.
    """
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
    from nemo_gym.utils.path_utils import aggregate_metrics_path_for

    runner_config.require_complete = True
    runner_config.allow_incomplete_aggregate = True
    runner_config.disable_aggregation = False
    aggregate = aggregate_metrics_path_for(Path(runner_config.output_jsonl_fpath))
    aggregate.write_text("[]")  # an earlier segment's aggregate describes other rows
    urls = []
    calls = []

    async def post(**kwargs):
        urls.append(kwargs["url_path"])
        calls.append(kwargs["json"])
        if len(calls) == 1:
            return FakeResponse(200, {"reward": 1.0, "response": {}})
        return FakeResponse(
            200,
            {
                "_ng_failure_class": failure_class,
                "failure_kind": kind,
                "failure_reason": "provider stop",
                "mask_sample": True,
                "reward": 0,
                "response": {},
            },
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    with pytest.raises(IncompleteEvaluationError) as raised:
        await RolloutCollectionHelper().run_from_config(runner_config)

    assert raised.value.failure_kind == kind
    assert "/aggregate_metrics" not in urls
    assert not aggregate.exists()


async def test_a_resume_after_the_credentials_are_fixed_retries_the_rejected_rollouts(runner_config, monkeypatch):
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

    runner_config.require_complete = True
    rejected = {
        "_ng_failure_class": "infrastructure_error",
        "failure_kind": "provider_credentials_rejected",
        "reward": 0,
        "response": {},
    }
    reply = [rejected]

    async def post(**kwargs):
        return FakeResponse(200, dict(reply[0]))

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    with pytest.raises(IncompleteEvaluationError, match="refused the credentials"):
        await RolloutCollectionHelper().run_from_config(runner_config)

    # The credentials are fixed: the resumed run dispatches the rejected rollouts again and completes.
    reply[0] = {"reward": 1.0, "response": {}}
    runner_config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(runner_config)
    assert RolloutStore.read(Path(runner_config.output_jsonl_fpath)).coverage()["complete"]


@pytest.mark.parametrize(
    ("returncode", "failure_kind", "exit_code"),
    [
        pytest.param(77, "provider_credentials_rejected", 76, id="a-refused-account-is-not-retried"),
        pytest.param(1, None, 75, id="any-other-exit-is-retried"),
    ],
)
@pytest.mark.parametrize("bounded", [True, False], ids=["bounded-dispatch", "eager-dispatch"])
async def test_a_server_that_exits_during_the_run_stops_it(
    tmp_path, monkeypatch, returncode, failure_kind, exit_code, bounded
):
    """The first rollout finishes, then a server process exits while two rollouts wait for it."""
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
    from nemo_gym.rollouts.rollout_store import RolloutStore
    from nemo_gym.server_runtime.supervisor.server_supervisor import ServerSupervisor

    monkeypatch.setattr(collection, "_SERVER_CHECK_INTERVAL_S", 0.01)
    source = tmp_path / "tasks.jsonl"
    source.write_text(
        "".join(
            json.dumps({"responses_create_params": {"input": "q"}, "x": i, "agent_ref": {"name": "my_agent"}}) + "\n"
            for i in range(6)
        )
    )
    server = subprocess.Popen(
        ["bash", "-c", f"read; exit {returncode}"], stdin=subprocess.PIPE, stderr=subprocess.PIPE
    )
    supervisor = ServerSupervisor()
    supervisor._processes = {"search": server}
    supervisor._head_server_thread, supervisor._h2_ping_sidecar = MagicMock(), None
    calls = []

    async def post(**kwargs):
        calls.append(kwargs["json"]["x"])
        if len(calls) > 1 and server.poll() is None:
            if len(calls) == 3:
                server.stdin.close()
            await asyncio.sleep(5)  # only a run that does not stop waits this long
        return FakeResponse(200, {"reward": 1.0, "response": {}})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        route_failures_to_sidecar=True,
        require_complete=True,
        num_samples_in_parallel=2,
        max_resident_rollout_tasks=2 if bounded else None,
        disable_aggregation=True,
        disable_health_check=True,
        dispatch_reservation_interval_s=0.0,
    )
    helper = RolloutCollectionHelper()
    helper._check_servers = supervisor.poll
    with pytest.raises(IncompleteEvaluationError, match="Process `search` finished unexpectedly") as raised:
        await helper.run_from_config(config)

    assert (raised.value.failure_kind, raised.value.exit_code) == (failure_kind, exit_code)
    # No rollout starts after the exit, the finished one is kept, and the two in flight have no outcome.
    assert len(calls) == 3
    store = RolloutStore.read(Path(config.output_jsonl_fpath))
    assert len(list(store.iter_selected("success"))) == 1
    assert store.failures() == []
    # The interruption spends none of their attempts.
    assert store._state.allocation_end_charges() == []

    # Once the server works again, a resume runs the other five and completes.
    calls.clear()
    config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(config)
    assert len(calls) == 5
    assert RolloutStore.read(Path(config.output_jsonl_fpath)).coverage()["complete"]


@pytest.mark.parametrize("bounded", [True, False], ids=["bounded-dispatch", "eager-dispatch"])
async def test_a_rollout_that_finishes_as_a_server_exits_counts_as_progress(tmp_path, monkeypatch, bounded):
    """The run's only finished rollout is recorded after the exit was seen, and the job chain still continues."""
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
    from nemo_gym.rollouts.rollout_store import RolloutStore

    monkeypatch.setattr(collection, "_SERVER_CHECK_INTERVAL_S", 0.01)
    source = tmp_path / "tasks.jsonl"
    source.write_text(
        "".join(
            json.dumps({"responses_create_params": {"input": "q"}, "x": i, "agent_ref": {"name": "my_agent"}}) + "\n"
            for i in range(2)
        )
    )
    exited = False

    async def post(**kwargs):
        nonlocal exited
        if kwargs["json"]["x"] == 1:
            await asyncio.sleep(5)  # only a run that does not stop waits this long
        exited = True
        return FakeResponse(200, {"reward": 1.0, "response": {}})

    def check_servers():
        if exited:
            raise RuntimeError("`search` exited")

    wait = asyncio.wait

    async def wait_for_both(tasks, **kwargs):
        """The collector looks only once both the rollout and the server check are done."""
        if any(
            task.get_coro().__name__ == "_wait_for_server_exit" for task in tasks if isinstance(task, asyncio.Task)
        ):
            kwargs["return_when"] = asyncio.ALL_COMPLETED
        return await wait(tasks, **kwargs)

    monkeypatch.setattr(asyncio, "wait", wait_for_both)
    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        route_failures_to_sidecar=True,
        require_complete=True,
        num_samples_in_parallel=2,
        max_resident_rollout_tasks=2 if bounded else None,
        disable_aggregation=True,
        disable_health_check=True,
        dispatch_reservation_interval_s=0.0,
    )
    helper = RolloutCollectionHelper()
    helper._check_servers = check_servers
    with pytest.raises(IncompleteEvaluationError, match="`search` exited") as raised:
        await helper.run_from_config(config)

    assert len(list(RolloutStore.read(Path(config.output_jsonl_fpath)).iter_selected("success"))) == 1
    assert raised.value.exit_code == 75


def test_the_run_command_leaves_the_refused_account_to_the_job_chain(tmp_path, monkeypatch):
    """`gym eval run` watches its own servers, exits 76 and leaves the kind that stops the next job of a chain."""
    from nemo_gym.cli import eval as eval_cli
    from nemo_gym.eval.recovery.markers import DRIVER_FAILURE_ENV
    from nemo_gym.server_runtime.supervisor.server_supervisor import ServerExitedError
    from nemo_gym.telemetry import setup as telemetry

    output, marker = tmp_path / "out.jsonl", tmp_path / ".gym_driver_failure.100"
    prepared = tmp_path / "out" / "preprocessed_datasets" / "train.jsonl"
    prepared.parent.mkdir(parents=True)
    prepared.write_text(
        json.dumps({"responses_create_params": {"input": "q"}, "agent_ref": {"name": "my_agent"}}) + "\n"
    )
    config = OmegaConf.create(
        {
            "output_jsonl_fpath": str(output),
            "split": "train",
            "reuse_existing_data_preparation": True,
            "require_complete": True,
            "disable_aggregation": True,
            "disable_health_check": True,
        }
    )
    supervisor = MagicMock()

    async def post(**kwargs):
        supervisor.poll.side_effect = ServerExitedError("`search` exited", server_name="search", returncode=77)
        await asyncio.sleep(5)  # only a run that does not stop waits this long
        return FakeResponse(200, {"reward": 1.0, "response": {}})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    monkeypatch.setenv(DRIVER_FAILURE_ENV, str(marker))
    monkeypatch.setattr(collection, "_SERVER_CHECK_INTERVAL_S", 0.01)
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: config)
    monkeypatch.setattr(eval_cli, "get_global_config_dict", lambda: config)
    monkeypatch.setattr(eval_cli, "ServerSupervisor", lambda: supervisor)
    monkeypatch.setattr(eval_cli, "_interrupt_on_sigterm", lambda: None)
    monkeypatch.setattr(eval_cli, "_validate_split_datasets_declared", lambda *args: None)
    monkeypatch.setattr(eval_cli.GlobalConfigDictParser, "filter_for_server_instance_configs", lambda *args: [])
    for name in ("configure_telemetry_env", "init_telemetry", "shutdown_telemetry"):
        monkeypatch.setattr(telemetry, name, lambda *args, **kwargs: None)

    with pytest.raises(SystemExit) as stopped:
        eval_cli.e2e_rollout_collection()
    assert stopped.value.code == 76
    assert marker.read_text() == "provider_credentials_rejected\n"
    supervisor.shutdown.assert_called_once()


def _seed_failure(sandbox_kind: str | None) -> NgFailureEvent:
    """An environment server's retryable seed failure, as Harbor raises it: the sandbox failure that caused it sits
    below the foreign HTTP error Harbor reports. ``provider_create_unrecorded`` wraps the create's own timeout, as the
    OpenSandbox provider raises it."""
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.sandbox.failures import sandbox_failure

    seed = NgFailureEvent(
        boundary=FailureBoundary.ENVIRONMENT,
        failure_kind="environment_episode_failed",
        failure_reason="Sandbox setup failed",
        operation="sandbox.setup",
        stage="seed",
    )
    if sandbox_kind is not None:
        failure = sandbox_failure(operation="create", failure_kind="provider_create_timeout", reason="timed out")
        if sandbox_kind != "provider_create_timeout":
            failure = sandbox_failure(operation="create", failure_kind=sandbox_kind, cause=failure, reason="stopped")
        foreign = RuntimeError("503: Could not set up sandbox")
        foreign.__cause__ = failure
        seed.__cause__ = foreign
    return seed


@pytest.mark.parametrize(
    ("replies", "dispatched", "stopped"),
    [
        pytest.param("uoooo", 1, True, id="the-first-unrecorded-create-stops-the-run"),
        pytest.param("tpou", 4, True, id="after-other-create-failures"),
        pytest.param("ttppttpp", 8, False, id="create-timeouts-and-pending-sandboxes-never-stop-it"),
    ],
)
async def test_a_deployment_that_records_no_creates_stops_the_run(tmp_path, monkeypatch, replies, dispatched, stopped):
    """The provider reports provider_create_unrecorded once its deployment takes no create requests up, so every
    later seed would fail the same way: collection stops the run. A create that timed out or waited Pending (a full
    cluster can keep sandboxes Pending past a seed deadline) stays a task failure."""
    from nemo_gym.core.typed_exceptions import failure_report_for
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
    from nemo_gym.rollouts.rollout_store import RolloutStore

    source = tmp_path / "tasks.jsonl"
    tasks = [{"task_id": {"taskset": "tasks", "task_id": str(i)}, "task_input": {}} for i in range(len(replies))]
    source.write_text("".join(json.dumps(row) + "\n" for row in tasks))
    calls = []
    kinds = {"u": "provider_create_unrecorded", "t": "provider_create_timeout", "p": "provider_create_pending"}

    async def post(**kwargs):
        request = kwargs["json"]
        calls.append(request)
        identity = {"episode_id": request["episode_id"], "task_id": request["task"]["task_id"]}
        reply = replies[len(calls) - 1] if len(calls) <= len(replies) else "o"
        if reply == "o":
            return FakeResponse(200, identity | {"result": {"reward": 1.0}})
        failure = {"failure_reason": "Could not set up sandbox", "terminal": False, "stage": "seed"}
        report = failure_report_for(_seed_failure(kinds[reply])).model_dump(mode="json")
        return FakeResponse(200, identity | {"failure": failure, "failure_report": report})

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"harbor": {}}}})
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        environment_server_routes={"tasks": "environment"},
        route_failures_to_sidecar=True,
        max_resident_rollout_tasks=1,
        disable_aggregation=True,
        disable_health_check=True,
        dispatch_reservation_interval_s=0.0,
    )
    try:
        await RolloutCollectionHelper().run_from_config(config)
        error = None
    except IncompleteEvaluationError as raised:
        error = raised

    assert len(calls) == dispatched
    if not stopped:
        assert error is None or "provider_create_unrecorded" not in str(error)
        return
    assert error is not None and error.failure_kind == "provider_create_unrecorded" and error.exit_code == 76
    assert "recorded no sandbox for its recent create requests" in str(error)
    assert "gym eval resubmit --recover" in str(error)
    # The stopped tasks stay retryable: once the deployment is fixed, a resume runs them again and completes.
    saved = list(read_records(collection.failures_path_for(Path(config.output_jsonl_fpath))))
    assert saved and not any(row.get("_ng_failure_terminal") for row in saved)
    replies = "o" * len(replies)
    config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(config)
    assert RolloutStore.read(Path(config.output_jsonl_fpath)).coverage()["complete"]


def test_an_unrecorded_create_counts_only_on_the_failures_explicit_causes():
    """A create a later attempt recovered from is an observation in the saved report, not why the row failed."""
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.core.failure_transport import FailureReportRow
    from nemo_gym.core.typed_exceptions import failure_report_for

    unrecorded = FailureReportRow.fields(failure_report_for(_seed_failure("provider_create_unrecorded")))
    assert collection._sandbox_creates_unrecorded(unrecorded)
    for kind in ("provider_create_timeout", "provider_create_pending", None):
        assert not collection._sandbox_creates_unrecorded(
            FailureReportRow.fields(failure_report_for(_seed_failure(kind)))
        )
    assert not collection._sandbox_creates_unrecorded({"reward": 1.0})

    agent = NgFailureEvent(
        boundary=FailureBoundary.AGENT, failure_kind="agent_run_error", failure_reason="the harness exited"
    )
    row = FailureReportRow.merged_into(
        FailureReportRow.fields(failure_report_for(agent)), FailureReportRow.report(unrecorded)
    )
    assert FailureReportRow.report(unrecorded).events.keys() < FailureReportRow.report(row).events.keys()
    assert not collection._sandbox_creates_unrecorded(row)


async def test_a_failed_run_caused_by_unrecorded_creates_stops_the_run_with_routing_off(runner_config, monkeypatch):
    """With route_failures_to_sidecar off a failed /run ends the run. When the failure its reply selected was caused by
    a deployment that takes no create requests up, the run ends with that typed stop (exit 76), not the bare error."""
    from types import SimpleNamespace

    from aiohttp import ClientResponseError

    from nemo_gym.core.failure_transport import FailureHeader
    from nemo_gym.core.typed_exceptions import failure_report_for
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError

    runner_config.route_failures_to_sidecar = False
    error = ClientResponseError(
        SimpleNamespace(method="POST", url="http://agent/run", real_url="http://agent/run"),
        (),
        status=500,
        message="Internal Server Error",
        headers=FailureHeader.encode(failure_report_for(_seed_failure("provider_create_unrecorded"))),
    )
    install_fake_server_client(monkeypatch, AsyncMock(side_effect=error))

    with pytest.raises(IncompleteEvaluationError) as raised:
        await RolloutCollectionHelper().run_from_config(runner_config)

    assert raised.value.failure_kind == "provider_create_unrecorded" and raised.value.exit_code == 76
    assert raised.value.__cause__ is error
    # The failed /run is still recorded first, as for any failed /run with routing off.
    [saved] = list(read_records(collection.failures_path_for(Path(runner_config.output_jsonl_fpath))))
    assert saved["_ng_unrouted_run_error"] is True


@pytest.mark.parametrize("task_1", ["replies", "raises"])
async def test_the_unrecorded_create_stop_keeps_the_outcomes_already_completed(tmp_path, monkeypatch, task_1):
    """Rollouts that finished while the stop's result was collected are saved, not dropped with it; only unfinished
    ones are cancelled. One that finished by raising leaves the typed stop in place. A resume then runs the stopped,
    raised and cancelled tasks."""
    from nemo_gym.core.typed_exceptions import failure_report_for
    from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
    from nemo_gym.rollouts.rollout_store import RolloutStore

    source = tmp_path / "tasks.jsonl"
    tasks = [{"task_id": {"taskset": "tasks", "task_id": str(i)}, "task_input": {}} for i in range(4)]
    source.write_text("".join(json.dumps(row) + "\n" for row in tasks))
    released = asyncio.Event()
    stopped = {"stop": True}

    async def post(**kwargs):
        request = kwargs["json"]
        task = request["task"]["task_id"]["task_id"]
        identity = {"episode_id": request["episode_id"], "task_id": request["task"]["task_id"]}
        if stopped["stop"] and task == "2":
            released.set()  # tasks 0 and 1 finish right after this reply, before collection reads it
            failure = {"failure_reason": "Could not set up sandbox", "terminal": False, "stage": "seed"}
            report = failure_report_for(_seed_failure("provider_create_unrecorded")).model_dump(mode="json")
            return FakeResponse(200, identity | {"failure": failure, "failure_report": report})
        if stopped["stop"] and task == "3":
            await asyncio.Event().wait()  # still running at the stop
        if stopped["stop"]:
            await released.wait()
            if task_1 == "raises" and task == "1":
                raise RuntimeError("the client failed while the stop was collected")
        return FakeResponse(200, identity | {"result": {"reward": 1.0}})

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"harbor": {}}}})
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        environment_server_routes={"tasks": "environment"},
        route_failures_to_sidecar=True,
        disable_aggregation=True,
        disable_health_check=True,
        dispatch_reservation_interval_s=0.0,
    )
    with pytest.raises(IncompleteEvaluationError) as raised:
        await RolloutCollectionHelper().run_from_config(config)

    assert raised.value.failure_kind == "provider_create_unrecorded"
    store = RolloutStore.read(Path(config.output_jsonl_fpath))
    assert sorted(row["_ng_task_index"] for row in store.selected("success")) == (
        [0, 1] if task_1 == "replies" else [0]
    )

    stopped["stop"] = False
    config.resume_from_cache = True
    await RolloutCollectionHelper().run_from_config(config)
    assert RolloutStore.read(Path(config.output_jsonl_fpath)).coverage()["complete"]


def test_run_outcomes_forwards_the_connection_bounds_and_is_unbounded_without_them(monkeypatch):
    seen = []

    def fake(self, examples, **kwargs):
        seen.append(kwargs)
        return iter(())

    monkeypatch.setattr(RolloutCollectionHelper, "_run_examples_with_metadata", fake)
    row = failing_row()

    RolloutCollectionHelper().run_outcomes([row])
    RolloutCollectionHelper().run_outcomes([row], max_num_tries=2, connect_grace_s=60.0)

    assert (seen[0]["_max_num_tries"], seen[0]["_connect_grace_s"]) == (None, None)
    assert (seen[1]["_max_num_tries"], seen[1]["_connect_grace_s"]) == (2, 60.0)


def _refused_connection():
    from aiohttp import ClientConnectorError
    from aiohttp.client_reqrep import ConnectionKey

    return ClientConnectorError(ConnectionKey("127.0.0.1", 1, False, True, None, None, None), OSError(111, "refused"))


async def test_a_refused_connection_is_resent_within_the_grace_and_then_reported_as_not_sent(monkeypatch):
    calls = []

    async def post(*, _on_transport_failure=None, **kwargs):
        calls.append(kwargs)
        error = _refused_connection()
        _on_transport_failure(error, False)
        raise error

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

    _, outcome = await next(
        RolloutCollectionHelper().run_outcomes([failing_row()], max_num_tries=2, connect_grace_s=0.3)
    )

    assert len(calls) > 1
    assert (outcome.source, outcome.delivery) == ("collector", "not_sent")
    assert outcome.exception_type == "ClientConnectorError"


async def test_a_connection_that_dropped_is_reported_as_possibly_delivered_and_not_resent_by_the_grace(monkeypatch):
    from aiohttp import ServerDisconnectedError

    calls = []

    async def post(*, _on_transport_failure=None, **kwargs):
        calls.append(kwargs)
        error = ServerDisconnectedError()
        _on_transport_failure(error, False)
        raise error

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))

    _, outcome = await next(
        RolloutCollectionHelper().run_outcomes([failing_row()], max_num_tries=2, connect_grace_s=0.3)
    )

    assert len(calls) == 1
    assert (outcome.source, outcome.delivery) == ("collector", "possibly_delivered")
    assert outcome.exception_type == "ServerDisconnectedError"
