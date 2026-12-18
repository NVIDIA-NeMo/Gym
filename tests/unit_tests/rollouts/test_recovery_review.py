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

"""Regression coverage for the failure/recovery and checkpoint-controller boundary."""

import asyncio
import copy
import multiprocessing
import os
import signal
import time
from pathlib import Path
from unittest.mock import AsyncMock

import orjson
import pytest
from omegaconf import OmegaConf

import nemo_gym.cli.eval as cli_eval
import nemo_gym.rollouts.rollout_collection as collection
from nemo_gym.cli.eval import _check_saved_completion
from nemo_gym.cli.utils import exit_cleanly_on_config_error
from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.core.failure_records import EpisodeFailure
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.rollouts.rollout_outcomes import RolloutFailureRecord
from nemo_gym.rollouts.rollout_records import (
    coverage_path_for,
    journal_path_for,
    materialized_path_for,
    read_records,
    resolve_rollout_path,
)
from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError, RunManifest, manifest_path_for, run_lock
from nemo_gym.rollouts.rollout_store import RolloutStore
from nemo_gym.utils.path_utils import failures_path_for
from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, install_fake_server_client
from tests.unit_tests.rollouts.test_rollout_recovery import runner_config  # noqa: F401
from tests.unit_tests.rollouts.test_rollout_store import prepared_run, snapshot  # noqa: F401


@pytest.mark.parametrize("kind", [None, "judge_failed"])
def test_native_unclassified_failure_preserves_producer_metadata(kind):
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "_ng_run_id": "run"}
    result = collection._episode_record(
        {
            "task_id": {},
            "failure": {
                "failure_kind": kind,
                "failure_reason": "Unavailable",
                "terminal": False,
            },
        }
    )
    failure = collection._failure_outcome(row, result, "agent")
    assert failure.failure.failure_kind == kind
    assert failure.sidecar_failure_class == (kind or "environment_server_failed")


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("native", [False, True])
async def test_invalid_http_success_never_completes_evaluation(runner_config, monkeypatch, routing, native):
    runner_config.route_failures_to_sidecar = routing
    if native:
        Path(runner_config.input_jsonl_fpath).write_text(
            orjson.dumps(
                {
                    "task_id": {"taskset": "native", "task_id": "0"},
                    "task_input": {},
                }
            ).decode()
            + "\n"
        )
        runner_config.environment_server_routes = {"native": "environment"}
    client = install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, {"error": "bad"})))
    if native:
        from omegaconf import OmegaConf

        client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    with pytest.raises((collection.InvalidRolloutResult, IncompleteEvaluationError, RuntimeError)):
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    store = RolloutStore.read(Path(runner_config.output_jsonl_fpath))
    assert store.coverage()["successful"] == 0
    if routing:
        assert all(
            row["_ng_failure_record"]["failure"]["failure_kind"] == "environment_protocol_violation"
            for row in store.failures()
        )
        assert store.pending(3) == []


@pytest.mark.parametrize("malformed", [None, [], {}, {"reward": float("nan")}])
async def test_bad_reply_is_terminal_and_received_delivery_is_known(monkeypatch, malformed):
    from tests.unit_tests.rollouts.test_rollout_collection import failing_row

    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, malformed)))
    _, outcome = await next(collection.RolloutCollectionHelper().run_outcomes([failing_row()]))
    assert outcome.source == "collector" and outcome.delivery == "delivered"
    assert outcome.failure.failure_kind == "environment_protocol_violation" and outcome.failure.terminal


@pytest.mark.parametrize("routing", [False, True])
async def test_builtin_native_judge_failure_preserves_answer(runner_config, monkeypatch, routing):
    from omegaconf import OmegaConf

    Path(runner_config.input_jsonl_fpath).write_text(
        orjson.dumps(
            {
                "task_id": {"taskset": "native", "task_id": "0"},
                "task_input": {},
            }
        ).decode()
        + "\n"
    )
    runner_config.environment_server_routes = {"native": "environment"}
    runner_config.route_failures_to_sidecar = routing
    answer = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "42"}]}]}

    async def post(**kwargs):
        body = kwargs["json"]
        return FakeResponse(
            200,
            {
                "episode_id": body["episode_id"],
                "task_id": body["task"]["task_id"],
                "result": {
                    "reward": 0.0,
                    "response": answer,
                    "mask_sample": True,
                    "failure_kind": "judge_failed",
                    "failure_reason": "Judge unavailable",
                    "_ng_failure_class": "judge_failed",
                    "_ng_failure_judge_error": "Judge unavailable",
                },
            },
        )

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    with pytest.raises(RuntimeError, match="None of the"):
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    [saved] = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert saved["response"] == answer and "reward" not in saved
    assert saved["_ng_failure_record"]["failure"]["failure_kind"] == "judge_failed"


@pytest.mark.parametrize("field", ["error", "error_message", "agent_error", "grading_notes"])
def test_producer_specific_diagnostics_are_not_failure_reasons(field):
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "_ng_run_id": "run"}
    result = {"_ng_failure_class": "judge_failed", field: "A grader comment"}
    outcome = collection._failure_outcome(row, result, "agent")
    assert outcome.failure.failure_reason == "Agent reported a no-result failure"
    assert collection._failure_diagnostics(result)[field] == "A grader comment"


@pytest.mark.parametrize("delivery", ["not_sent", "possibly_delivered", "delivered"])
@pytest.mark.parametrize("terminal", [False, True])
def test_only_delivered_nonterminal_failures_spend_budget(prepared_run, monkeypatch, delivery, terminal):
    output, prepare = prepared_run
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending()[0]
        store.allocate_attempt(row)
        failure = RolloutFailureRecord(
            episode_id=EpisodeId(rollout_id="0-0"),
            run_id=store.manifest.run_id,
            source="collector",
            delivery=delivery,
            failure=EpisodeFailure(failure_reason="Failure", terminal=terminal, failure_kind="transport_timeout"),
        )
        store.record_outcome(row | collection._failure_compatibility_row(failure))
    read = RolloutStore.read(output)
    assert read.manifest.max_rollout_attempts == 1
    assert read.coverage()["counted_failures"] == int(delivery != "not_sent" and not terminal)
    assert any(row["_ng_task_index"] == 0 for row in read.pending(1)) == (not terminal and delivery == "not_sent")


def test_interrupted_outcome_indexing_keeps_complete_payload(prepared_run, monkeypatch):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        result = row | {"reward": 0.0, "response": {}}

        def fail(*args, **kwargs):
            raise OSError("interrupted after payload flush")

        monkeypatch.setattr(store._state, "outcome", fail)
        with pytest.raises(OSError, match="interrupted"):
            store.record_outcome(result)
    assert RolloutStore.read(output).selected("success") == [result]
    assert not journal_path_for(output).exists()


@pytest.mark.parametrize("original_error", [False, True])
def test_coverage_write_does_not_mask_collection_error(prepared_run, monkeypatch, caplog, original_error):
    output, prepare = prepared_run
    store = RolloutStore.start_or_resume(output, prepare, resume=False)

    def fail(**kwargs):
        raise OSError("coverage disk full")

    with pytest.raises(ValueError if original_error else OSError, match="primary" if original_error else "coverage"):
        with store:
            monkeypatch.setattr(store, "write_coverage", fail)
            if original_error:
                raise ValueError("primary failure")
    if original_error:
        assert "Could not write coverage" in caplog.text


@pytest.mark.parametrize("content", [b"{", b'{"schema_version":999}'])
def test_bad_manifest_reports_path(prepared_run, content):
    output, prepare = prepared_run
    RolloutStore.start_or_resume(output, prepare, resume=False)
    manifest_path_for(output).write_bytes(content)
    with pytest.raises(ConfigError, match=str(manifest_path_for(output))):
        RolloutStore.read(output)


@pytest.mark.parametrize(
    "companion",
    [
        lambda path: path,
        manifest_path_for,
        journal_path_for,
        materialized_path_for,
        failures_path_for,
        coverage_path_for,
    ],
)
@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink"])
async def test_merge_never_overwrites_source_artifacts(prepared_run, monkeypatch, companion, alias):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 0.0, "response": {}})
    target = companion(output)
    if not target.exists():
        target.write_bytes(b"preserve")
    destination = target
    if alias != "direct":
        destination = output.with_name("alias.jsonl")
        if alias == "symlink":
            destination.symlink_to(target)
        else:
            destination.hardlink_to(target)
    before = snapshot(output)
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock())
    with pytest.raises(ConfigError, match="source rollout artifact"):
        await collection.RolloutAggregationHelper().run_from_config(
            collection.RolloutAggregationConfig(
                input_glob=str(output),
                output_jsonl_fpath=str(destination),
                disable_health_check=True,
            )
        )
    assert snapshot(output) == before


def reserve_then_die(output, pipe):
    with run_lock(output):
        manifest = RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
        from nemo_gym.rollouts.rollout_records import RolloutRecords

        with RolloutStore(output, RolloutRecords.load(output, manifest)) as store:
            row = store.pending()[0]
            store.allocate_attempt(row)
            pipe.send(row["_ng_attempt_index"])
            os.kill(os.getpid(), signal.SIGKILL)


def test_process_death_releases_lock_and_preserves_allocator(prepared_run, monkeypatch):
    output, prepare = prepared_run
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    RolloutStore.start_or_resume(output, prepare, resume=False)
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe()
    process = context.Process(target=reserve_then_die, args=(output, send))
    process.start()
    send.close()
    try:
        assert receive.poll(30)
        assert receive.recv() == 0
        process.join(30)
        assert process.exitcode == -signal.SIGKILL
        with run_lock(output):
            with RolloutStore.start_or_resume(output, prepare, resume=True) as store:
                row = store.pending(1)[0]
                assert store.allocate_attempt(row) == 1
                assert store.coverage()["counted_failures"] == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        receive.close()


@pytest.mark.parametrize("shared_checkpoint", [False, True])
def test_two_controllers_cannot_own_the_same_run(tmp_path, shared_checkpoint):
    output = tmp_path / "out.jsonl"
    checkpoint = tmp_path / "checkpoints" if shared_checkpoint else None
    second = tmp_path / "other.jsonl" if shared_checkpoint else output
    with run_lock(output, checkpoint_dir=checkpoint):
        with pytest.raises(ConfigError, match="Another collector owns"):
            with run_lock(second, checkpoint_dir=checkpoint):
                pytest.fail("Concurrent writer admitted")
    with run_lock(second, checkpoint_dir=checkpoint):
        pass


def test_incomplete_evaluation_has_distinct_cli_exit_code():
    @exit_cleanly_on_config_error
    def interrupted():
        raise IncompleteEvaluationError("Work remains; partial results are saved")

    with pytest.raises(SystemExit) as error:
        interrupted()
    assert error.value.code == 75


def test_output_alias_uses_the_same_lock(tmp_path):
    output = tmp_path / "out.jsonl"
    output.touch()
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(output)
    with run_lock(output):
        with pytest.raises(ConfigError, match="Another collector owns"):
            with run_lock(alias):
                pytest.fail("Alias bypassed run ownership")


@pytest.mark.parametrize("field", ["_ng_run_id", "_ng_attempt_index", "_ng_task_index"])
def test_indexed_read_detects_in_place_identity_rewrite(prepared_run, field):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 0.0, "response": {}})
    reader = RolloutStore.read(output)
    before_inode = output.stat().st_ino
    [payload] = read_records(output)
    payload[field] = "x" * len(payload[field]) if field == "_ng_run_id" else 9
    output.write_bytes(orjson.dumps(payload) + b"\n")
    assert output.stat().st_ino == before_inode
    with pytest.raises(ConfigError, match="identity changed"):
        reader.selected("success")


def test_cli_incomplete_status_after_saved_budget_drain(tmp_path):
    from nemo_gym.cli.eval import _check_saved_completion

    output = tmp_path / "out.jsonl"
    coverage_path_for(output).write_bytes(orjson.dumps({"complete": False, "successful": 2, "expected": 3}))
    with pytest.raises(IncompleteEvaluationError, match="2/3"):
        _check_saved_completion(output)
    coverage_path_for(output).write_bytes(orjson.dumps({"complete": True, "successful": 3, "expected": 3}))
    _check_saved_completion(output)


@pytest.fixture
def serialized_legacy_failure():
    """Use the actual legacy response model's default JSON serialization."""
    from pydantic import ConfigDict

    from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
    from nemo_gym.server_runtime.base_resources_server import BaseVerifyResponse

    class LegacyFailureResponse(BaseVerifyResponse):
        model_config = ConfigDict(extra="allow")

    def serialize(kind, *, terminal=False):
        result = LegacyFailureResponse(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hi"),
            response=NeMoGymResponse.model_construct(id="resp-1", output=[]),
            reward=0.0,
            **{"_ng_failure_class": kind, "_ng_failure_terminal": terminal},
        ).model_dump(mode="json")
        assert result["failure_kind"] is None
        return result

    return serialize


@pytest.mark.parametrize(
    "kind", ["timeout_exceeded", "kill_shaped", "reference_missing", "eval_missing", "transport_ineligible"]
)
def test_serialized_legacy_failure_keeps_routing_and_explicit_zero_policy(serialized_legacy_failure, kind):
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "_ng_run_id": "run"}
    outcome = collection._normalize_rollout_outcome(row, serialized_legacy_failure(kind))
    assert outcome.failure.failure_kind == kind
    persisted = collection._failure_compatibility_row(outcome)
    assert persisted["_ng_failure_class"] == kind
    assert "reward" not in persisted
    [counted] = collection._counted_failure_rows([persisted], [kind])
    assert counted["reward"] == 0.0
    assert collection._counted_failure_rows([persisted], ["environment_server_failed"]) == []
    assert "reward" not in persisted


async def test_serialized_terminal_timeout_retries_only_with_opt_in(
    runner_config, monkeypatch, serialized_legacy_failure
):
    payload = serialized_legacy_failure("timeout_exceeded", terminal=True)

    async def post(**kwargs):
        result = payload if kwargs["json"]["task"] == 1 else {"response": {}, "reward": 1.0}
        return FakeResponse(200, result)

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    helper = collection.RolloutCollectionHelper()
    await helper.run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    [saved] = RolloutStore.read(output).failures()
    assert saved["_ng_failure_class"] == "timeout_exceeded"
    assert "reward" not in saved
    runner_config.resume_from_cache = True
    client.post.reset_mock()
    await helper.run_from_config(runner_config)
    assert client.post.await_count == 0
    runner_config.retry_terminal_timeouts = True
    client.post = AsyncMock(return_value=FakeResponse(200, {"response": {}, "reward": 1.0}))
    await helper.run_from_config(runner_config)
    assert client.post.await_count == 1
    store = RolloutStore.read(output)
    assert store.coverage()["successful"] == 3
    assert list(read_records(failures_path_for(output))) == [saved]


@pytest.mark.parametrize("second_path", ["alias", "target"])
async def test_fresh_symlink_collector_keeps_exclusive_ownership(runner_config, monkeypatch, second_path):
    output = Path(runner_config.output_jsonl_fpath)
    output.touch()
    alias = output.with_name("latest.jsonl")
    alias.symlink_to(output)
    runner_config.output_jsonl_fpath = str(alias)
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def post(**kwargs):
        calls.append(kwargs["json"]["_ng_run_id"])
        if len(calls) == 1:
            started.set()
            await release.wait()
        return FakeResponse(200, {"response": {}, "reward": 1.0})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    first = asyncio.create_task(collection.RolloutCollectionHelper().run_from_config(runner_config))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        before = snapshot(output)
        second_config = runner_config.model_copy(
            update={"output_jsonl_fpath": str(alias if second_path == "alias" else output)}
        )
        with pytest.raises(ConfigError, match="Another collector owns this run"):
            await collection.RolloutCollectionHelper().run_from_config(second_config)
        assert snapshot(output) == before
        release.set()
        results = await asyncio.wait_for(first, timeout=10)
        assert len(calls) == len(results) == 3
        assert len(set(calls)) == 1
        assert alias.is_symlink()
        assert RolloutStore.read(alias).selected("success") == results
        assert manifest_path_for(output).exists() and not manifest_path_for(alias).exists()
    finally:
        release.set()
        if not first.done():
            first.cancel()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.parametrize(
    "payload",
    [
        {"response": "answer", "reward": 1.0},
        {"response": {"metadata": "custom-metadata"}, "reward": 1.0},
        {"response": ["answer"], "elapsed_seconds": 5},
    ],
)
async def test_native_result_schema_survives_collection_read_and_resume(runner_config, monkeypatch, payload):
    from omegaconf import OmegaConf

    Path(runner_config.input_jsonl_fpath).write_bytes(
        orjson.dumps({"task_id": {"taskset": "native", "task_id": "0"}, "task_input": {}}) + b"\n"
    )
    runner_config.environment_server_routes = {"native": "environment"}

    async def post(**kwargs):
        body = kwargs["json"]
        return FakeResponse(
            200,
            {
                "episode_id": body["episode_id"],
                "task_id": body["task"]["task_id"],
                "result": payload,
            },
        )

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    results = await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert results[0]["response"] == payload["response"]
    output = Path(runner_config.output_jsonl_fpath)
    assert RolloutStore.read(output).selected("success") == results
    saved = output.read_bytes()
    runner_config.resume_from_cache = True
    assert await collection.RolloutCollectionHelper().run_from_config(runner_config) == results
    assert client.post.await_count == 1
    assert output.read_bytes() == saved


@pytest.mark.parametrize(
    "record, expected",
    [
        ({"response": "answer", "elapsed_seconds": 2}, 2.0),
        ({"response": {"metadata": ["custom"]}}, None),
        ({"response": {"metadata": {"elapsed_seconds": "3.5"}}}, 3.5),
        ({"elapsed_seconds": 1, "response": {"metadata": {"elapsed_seconds": 8}}}, 1.0),
        ({"elapsed_seconds": "invalid", "response": {"metadata": {"elapsed_seconds": 8}}}, 8.0),
    ],
)
def test_optional_elapsed_hints_allow_environment_owned_response_shapes(record, expected):
    from nemo_gym.rollouts.rollout_recovery import observed_elapsed

    assert observed_elapsed(record) == expected


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("allow_unsafe", [False, True])
def test_missing_companions_never_erase_run_tagged_outcomes(prepared_run, failed, allow_unsafe):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.allocate_attempt(row)
        payload = {"_ng_failure_class": "judge_failed"} if failed else {"reward": 1.0, "response": {}}
        store.record_outcome(row | payload)
    manifest_path_for(output).unlink()
    materialized_path_for(output).unlink()
    before = snapshot(output)
    prepare.reset_mock()
    with pytest.raises(ConfigError, match="lost their manifest"):
        RolloutStore.start_or_resume(output, prepare, resume=True, allow_unsafe=allow_unsafe)
    assert snapshot(output) == before
    prepare.assert_not_called()


def test_interrupted_fresh_replacement_requires_repeating_fresh_command(prepared_run, monkeypatch):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.allocate_attempt(row)
        store.record_outcome(row | {"reward": 1.0, "response": {}})
    old_run_id = store.manifest.run_id
    rows, _ = prepare()
    changed = [row | {"task": "new"} for row in rows]
    source = output.with_name("source.jsonl")
    source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in changed))

    def prepare_new():
        return changed, RunManifest.create(source, changed, {}, {"agent": {"responses_api_agents": {"impl": {}}}})

    def interrupted_write(*args):
        raise OSError("interrupted before publishing new manifest")

    with monkeypatch.context() as patch:
        patch.setattr(RunManifest, "write", interrupted_write)
        with pytest.raises(OSError, match="interrupted"):
            RolloutStore.start_or_resume(output, prepare_new, resume=False)
    before = snapshot(output)
    for unsafe in (False, True):
        with pytest.raises(ConfigError, match="materialized inputs"):
            RolloutStore.start_or_resume(output, prepare_new, resume=True, allow_unsafe=unsafe)
        assert snapshot(output) == before
    fresh = RolloutStore.start_or_resume(output, prepare_new, resume=False)
    assert fresh.manifest.run_id != old_run_id
    assert fresh.coverage()["attempts"] == 0
    assert [row["task"] for row in fresh.pending(3)] == ["new", "new"]


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_gateway_failure_does_not_prove_environment_delivery(status):
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, "_ng_run_id": "run"}
    failure = collection._failure_outcome(
        row, {"_ng_failure_class": "agent_run_error", "_ng_failure_http_status": status}, "request"
    )
    assert failure.source == "collector"
    assert failure.delivery == "possibly_delivered"


async def test_producer_error_is_preserved_in_persisted_sidecar(runner_config, monkeypatch, capsys):
    async def post(**kwargs):
        if kwargs["json"]["task"] == 1:
            return FakeResponse(
                200, {"_ng_failure_class": "agent_run_error", "error": "Sandbox unavailable: original evidence"}
            )
        return FakeResponse(200, {"response": {}, "reward": 1.0})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    [failure] = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert "error=Sandbox unavailable: original evidence" in capsys.readouterr().out
    assert failure["error"] == "Sandbox unavailable: original evidence"
    assert failure["_ng_failure_record"]["failure"]["failure_reason"] == "Agent reported a no-result failure"
    assert "reward" not in failure


@pytest.mark.parametrize("unsafe", [False, True])
def test_legacy_alias_companions_never_erase_saved_results(prepared_run, unsafe):
    output, prepare = prepared_run
    output.write_text('{"_ng_task_index":0,"_ng_rollout_index":0,"reward":1}\n')
    alias = output.with_name("latest.jsonl")
    alias.symlink_to(output)
    materialized_path_for(alias).write_bytes(prepare()[1].model_dump_json().encode())
    before = snapshot(output)
    with pytest.raises(ConfigError, match="beside the rollout alias"):
        RolloutStore.start_or_resume(alias, prepare, resume=True, allow_unsafe=unsafe)
    assert collection._expand_input_glob(str(alias)) == [str(alias)]
    assert snapshot(output) == before


@pytest.mark.parametrize("kind", ["terminal", "omitted", "exhausted", "retryable", "unknown"])
def test_cli_retryability_matches_store_pending_work(prepared_run, kind):
    from nemo_gym.cli.eval import _check_saved_completion

    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row, unfinished = store.pending(3)
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 1.0, "response": {}})
        if kind != "unknown":
            for _ in range(3 if kind == "exhausted" else 1):
                store.allocate_attempt(unfinished)
                store.record_outcome(
                    unfinished
                    | {
                        "_ng_failure_class": "skipped" if kind == "omitted" else "agent_run_error",
                        "_ng_failure_terminal": kind in {"terminal", "omitted"},
                    }
                )
        assert bool(store.pending(3)) is (kind in {"retryable", "unknown"})
    if kind == "omitted":
        _check_saved_completion(output)
    else:
        with pytest.raises(IncompleteEvaluationError) as error:
            _check_saved_completion(output)
        assert error.value.exit_code == (75 if kind in {"retryable", "unknown"} else 76)


async def test_aggregate_without_merge_preserves_source_coverage(prepared_run, monkeypatch):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False):
        pass
    before = coverage_path_for(output).read_bytes()
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output),
            output_jsonl_fpath=str(output),
            merge_shards=False,
            disable_health_check=True,
        )
    )
    assert coverage_path_for(output).read_bytes() == before
    assert output.with_name("rollouts_aggregate_coverage.json").exists()


def test_batch_reservations_are_durable_before_dispatch(prepared_run, monkeypatch):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        rows = store.pending(3)
        original_write = RunManifest.write
        writes = []

        def write(manifest, path, **kwargs):
            writes.append(dict(manifest.next_attempt))
            original_write(manifest, path, **kwargs)

        monkeypatch.setattr(RunManifest, "write", write)
        store.record_dispatches(rows)
        assert len(writes) == 1
        assert writes[0] == {"0-0": 1, "1-0": 1}
        assert len(RolloutStore.read(output).pending(3)) == 2
        store.record_dispatches(rows)
        assert len(writes) == 1
        assert all(row["_ng_attempt_index"] == 0 for row in rows)


def test_failed_batch_reservation_changes_neither_memory_nor_disk(prepared_run, monkeypatch):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        rows = store.pending(3)
        original_rows = [dict(row) for row in rows]
        before = snapshot(output)

        def fail(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(RunManifest, "write", fail)
        with pytest.raises(OSError, match="disk full"):
            store.record_dispatches(rows)
        assert store.manifest.next_attempt == {}
        assert rows == original_rows
        assert snapshot(output) == before


@pytest.mark.parametrize("newer", ["none", "interrupted", "failed", "succeeded"])
def test_health_only_accepts_already_selected_rows(prepared_run, newer):
    from scripts.harness_conformance.runner import inspect_episode
    from scripts.harness_conformance.scenarios import SCENARIOS

    from nemo_gym.rollouts.rollout_health import run_health_checks

    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row, failed = store.pending(3)
        store.record_dispatches([row, failed])
        store.record_outcome(row | {"reward": 1.0, "response": {}})
        store.record_outcome(failed | {"_ng_failure_class": "judge_failed"})
        if newer != "none":
            store.allocate_attempt(row)
            if newer != "interrupted":
                store.record_outcome(
                    row
                    | (
                        {"_ng_failure_class": "agent_run_error"}
                        if newer == "failed"
                        else {"reward": 0.0, "response": {}}
                    )
                )
    before = output.read_bytes(), failures_path_for(output).read_bytes()
    if newer == "none":
        run_health_checks([output, failures_path_for(output)], workers=1)
        assert (output.parent / "quality_summary.json").exists()
        # The production conformance reader must reach reporting, even when a
        # minimal synthetic result fails its unrelated capability checks.
        report = inspect_episode(SCENARIOS[0], output.parent, {})
        assert report is not None
    else:
        result = run_health_checks(output, workers=1)
        assert len(result.rollouts) == int(newer == "succeeded")
    assert before == (output.read_bytes(), failures_path_for(output).read_bytes())


async def test_ordinary_reverification_reads_fresh_manifest_without_changing_source(prepared_run, monkeypatch):
    import nemo_gym.eval.rollout_reverification as reverify

    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        for row in store.pending(3):
            store.record_dispatch(row)
            store.record_outcome(row | {"reward": 0.0, "response": {"answer": "saved"}})
    before = snapshot(output)
    monkeypatch.setattr(reverify, "_guard_reverify_mode", AsyncMock(return_value=None))
    seen = []

    async def verify(row):
        seen.append(row)
        return row, {"reward": 1.0, "response": row["response"]}

    monkeypatch.setattr(
        reverify, "_run_verification_payloads", lambda payloads, **kwargs: [verify(row) for row in payloads]
    )
    await reverify.RolloutReverificationHelper().run_from_config(
        reverify.RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(materialized_path_for(output)),
            rollouts_jsonl_fpath=str(output),
            output_jsonl_fpath=str(output.with_name("rescored.jsonl")),
            disable_aggregation=True,
            upload_rollouts=False,
        )
    )
    assert len(seen) == 2 and all(row["response"] == {"answer": "saved"} for row in seen)
    assert all((output.parent / name).read_bytes() == content for name, content in before.items())
    assert all(row["reward"] == 1.0 for row in read_records(output.with_name("rescored.jsonl")))


async def test_production_dispatch_batches_reservations_before_http(runner_config, monkeypatch):
    output = Path(runner_config.output_jsonl_fpath)
    runner_config.num_samples_in_parallel = 3
    writes = []
    original = RunManifest.write

    def write(manifest, path, **kwargs):
        writes.append(dict(manifest.next_attempt))
        original(manifest, path, **kwargs)

    monkeypatch.setattr(RunManifest, "write", write)

    async def post(**kwargs):
        row = kwargs["json"]
        saved = RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
        assert saved.next_attempt[collection.logical_rollout_id(row)] > row["_ng_attempt_index"]
        return FakeResponse(200, {"response": {}, "reward": 1.0})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert writes == [{}, {"0-0": 1, "1-0": 1, "2-0": 1}]


async def test_production_dispatch_reserves_before_http_when_the_write_is_delayed(runner_config, monkeypatch):
    # More rows than slots: a row admitted within the interval waits for a later write, still before its request.
    from tests.unit_tests.rollouts.test_rollout_collection import failing_row

    output = Path(runner_config.output_jsonl_fpath)
    Path(runner_config.input_jsonl_fpath).write_bytes(
        b"".join(orjson.dumps(failing_row(task) | {"task": task}) + b"\n" for task in range(5))
    )
    runner_config.num_samples_in_parallel = 2
    runner_config.dispatch_reservation_interval_s = 0.1
    writes = []
    original = RunManifest.write

    def write(manifest, path, **kwargs):
        writes.append((time.monotonic(), dict(manifest.next_attempt)))
        original(manifest, path, **kwargs)

    monkeypatch.setattr(RunManifest, "write", write)
    posted = []

    async def post(**kwargs):
        row = kwargs["json"]
        saved = RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
        assert saved.next_attempt[collection.logical_rollout_id(row)] > row["_ng_attempt_index"]
        posted.append(row["task"])
        return FakeResponse(200, {"response": {}, "reward": 1.0})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await collection.RolloutCollectionHelper().run_from_config(runner_config)

    assert sorted(posted) == list(range(5))
    reservations = [(at, attempts) for at, attempts in writes if attempts]
    assert len(reservations) > 1 and reservations[-1][1] == {f"{task}-0": 1 for task in range(5)}
    gaps = [later - earlier for (earlier, _), (later, _) in zip(reservations, reservations[1:])]
    assert min(gaps) >= 0.08, "reservation writes must keep the configured interval apart"


async def test_invalid_reply_without_routing_explains_how_to_continue(runner_config, monkeypatch):
    runner_config.route_failures_to_sidecar = False
    install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 1.0})))
    with pytest.raises(collection.InvalidRolloutResult) as error:
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert any("+route_failures_to_sidecar=true" in note for note in error.value.__notes__)


async def test_reservation_write_failure_prevents_http_dispatch(runner_config, monkeypatch):
    original = RunManifest.write

    def write(manifest, path, **kwargs):
        if manifest.next_attempt:
            raise OSError("reservation disk unavailable")
        original(manifest, path, **kwargs)

    monkeypatch.setattr(RunManifest, "write", write)
    client = install_fake_server_client(monkeypatch, AsyncMock())
    with pytest.raises(OSError, match="reservation disk unavailable"):
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    client.post.assert_not_awaited()
    output = Path(runner_config.output_jsonl_fpath)
    assert RunManifest.model_validate_json(manifest_path_for(output).read_bytes()).next_attempt == {}
    assert output.read_bytes() == b""


def test_duplicate_batch_identity_is_rejected_before_persistence(prepared_run):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        before = snapshot(output)
        with pytest.raises(ConfigError, match="Duplicate rollout"):
            store.record_dispatches([row, dict(row)])
        assert snapshot(output) == before
        assert store.manifest.next_attempt == {}


async def test_aggregate_output_alias_remains_readable_with_health_enabled(tmp_path, monkeypatch, caplog):
    from nemo_gym.rollouts.rollout_health import run_health_checks

    source = tmp_path / "source.jsonl"
    source.write_bytes(
        orjson.dumps({"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0, "response": {}}) + b"\n"
    )
    target = tmp_path / "merged.jsonl"
    target.touch()
    alias = tmp_path / "latest.jsonl"
    alias.symlink_to(target)
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    config = collection.RolloutAggregationConfig(
        input_glob=str(source), output_jsonl_fpath=str(alias), health_check_workers=1
    )
    for _ in range(2):
        await collection.RolloutAggregationHelper().run_from_config(config)
        assert run_health_checks(alias, workers=1).summary["run"]["artifacts"]["records"] == 1
        assert collection._expand_input_glob(str(alias)) == [str(target)]
    assert "Rollout health checks failed" not in caplog.text


@pytest.fixture
def fake_reverification(monkeypatch):
    import nemo_gym.eval.rollout_reverification as reverify

    monkeypatch.setattr(reverify, "get_exporters", list)
    monkeypatch.setattr(reverify, "_guard_reverify_mode", AsyncMock(return_value=None))

    async def verify(row):
        return row, {"reward": 1.0, "response": row["response"]}

    monkeypatch.setattr(
        reverify, "_run_verification_payloads", lambda payloads, **kwargs: [verify(row) for row in payloads]
    )
    return reverify


async def test_legacy_alias_readers_keep_the_alias_companions(prepared_run, fake_reverification, monkeypatch):
    from nemo_gym.rollouts.rollout_health import run_health_checks

    output, prepare = prepared_run
    rows, _ = prepare()
    output.write_bytes(orjson.dumps(rows[0] | {"reward": 0.0, "response": {"answer": "saved"}}) + b"\n")
    alias = output.with_name("latest.jsonl")
    alias.symlink_to(output)
    materialized_path_for(alias).write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
    failures_path_for(alias).write_bytes(orjson.dumps(rows[1] | {"_ng_failure_class": "agent_run_error"}) + b"\n")
    before = snapshot(output)
    assert run_health_checks(alias, workers=1).summary["run"]["artifacts"]["records"] == 1
    assert collection._expand_input_glob(f"{output},{alias}") == [str(alias)]
    aggregate = AsyncMock(return_value=None)
    install_fake_server_client(monkeypatch, AsyncMock())
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(alias),
            output_jsonl_fpath=str(output.with_name("merged.jsonl")),
            count_failure_classes_as_zero=["agent_run_error"],
            disable_health_check=True,
        )
    )
    assert [row["reward"] for row in aggregate.call_args.args[0]] == [0.0, 0.0]
    reverify = fake_reverification
    results = await reverify.RolloutReverificationHelper().run_from_config(
        reverify.RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(materialized_path_for(alias)),
            rollouts_jsonl_fpath=str(alias),
            output_jsonl_fpath=str(output.with_name("rescored.jsonl")),
            disable_aggregation=True,
            upload_rollouts=False,
        )
    )
    assert [row["reward"] for row in results] == [1.0]
    assert all((output.parent / name).read_bytes() == raw for name, raw in before.items())


@pytest.mark.parametrize("competing", ["legacy", "manifest", "journal"])
def test_alias_readers_refuse_ambiguous_or_established_history(prepared_run, competing):
    from nemo_gym.rollouts.rollout_store import raw_outcomes_are_selected

    output, _ = prepared_run
    output.touch()
    alias = output.with_name("latest.jsonl")
    alias.symlink_to(output)
    failures_path_for(alias).touch()
    {"legacy": failures_path_for, "manifest": manifest_path_for, "journal": journal_path_for}[competing](
        output
    ).touch()
    before = snapshot(output)
    with pytest.raises(ConfigError, match="beside the rollout alias"):
        raw_outcomes_are_selected(alias)
    with pytest.raises(ConfigError, match="beside the rollout alias"):
        collection._expand_input_glob(str(alias))
    from nemo_gym.eval.rollout_reverification import _prepare_output_fpaths

    for resume, append in ((True, False), (False, True)):
        with pytest.raises(ConfigError, match="beside the rollout alias|Manifest-backed"):
            _prepare_output_fpaths("", str(alias), resume, False, append)
    assert snapshot(output) == before


@pytest.mark.parametrize("artifact", ["failures", "materialized"])
@pytest.mark.parametrize("mode", ["resume", "overwrite"])
@pytest.mark.parametrize("alias_kind", ["direct", "symlink", "hardlink"])
@pytest.mark.parametrize("force", [False, True])
async def test_reverify_protects_source_companions(
    prepared_run, fake_reverification, monkeypatch, artifact, mode, alias_kind, force
):
    reverify = fake_reverification
    output, prepare = prepared_run
    if force:
        output = output.with_name("unsafe_" + output.name)
        monkeypatch.setattr(reverify, "_guard_reverify_mode", AsyncMock(return_value="forced verification"))
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        first, second = store.pending(3)
        store.record_dispatches([first, second])
        store.record_outcome(first | {"reward": 0.0, "response": {"answer": "saved"}})
        store.record_outcome(second | {"_ng_failure_class": "agent_run_error"})
    target = {"failures": failures_path_for, "materialized": materialized_path_for}[artifact](output)
    destination = target
    if alias_kind != "direct":
        destination = output.with_name(("unsafe_" if force else "") + "destination.jsonl")
        if alias_kind == "symlink":
            destination.symlink_to(target)
        else:
            destination.hardlink_to(target)
    requested = destination.with_name(destination.name.removeprefix("unsafe_")) if force else destination
    copied_inputs = output.with_name("copied_inputs.jsonl")
    copied_inputs.write_bytes(materialized_path_for(output).read_bytes())
    before = snapshot(output)
    with pytest.raises(
        ConfigError, match="Manifest-backed|Cannot overwrite a manifest-backed|source rollout artifacts"
    ):
        await reverify.RolloutReverificationHelper().run_from_config(
            reverify.RolloutReverificationConfig(
                materialized_inputs_jsonl_fpath=str(copied_inputs),
                rollouts_jsonl_fpath=str(output),
                output_jsonl_fpath=str(requested),
                resume_from_cache=mode == "resume",
                overwrite=mode == "overwrite",
                disable_aggregation=True,
                upload_rollouts=False,
            )
        )
    assert snapshot(output) == before
    assert RolloutStore.read(output).coverage()["failed"] == 1


@pytest.mark.parametrize("companion", ["failure", "metrics"])
async def test_reverify_checks_its_companion_destinations(prepared_run, fake_reverification, companion):
    from nemo_gym.utils.path_utils import aggregate_metrics_path_for

    reverify = fake_reverification
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 0.0, "response": {}})
    destination = output.with_name("reverified.jsonl")
    path_for = failures_path_for if companion == "failure" else aggregate_metrics_path_for
    path_for(destination).symlink_to(materialized_path_for(output))
    before = snapshot(output)
    with pytest.raises(ConfigError, match="source rollout artifacts"):
        await reverify.RolloutReverificationHelper().run_from_config(
            reverify.RolloutReverificationConfig(
                materialized_inputs_jsonl_fpath=str(materialized_path_for(output)),
                rollouts_jsonl_fpath=str(output),
                output_jsonl_fpath=str(destination),
                overwrite=True,
                disable_aggregation=True,
                upload_rollouts=False,
            )
        )
    assert snapshot(output) == before


async def test_reverify_alias_output_remains_readable(prepared_run, fake_reverification):
    from nemo_gym.rollouts.rollout_health import run_health_checks

    reverify = fake_reverification
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 0.0, "response": {}})
    target = output.with_name("reverified.jsonl")
    target.touch()
    alias = output.with_name("latest.jsonl")
    alias.symlink_to(target)
    await reverify.RolloutReverificationHelper().run_from_config(
        reverify.RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(materialized_path_for(output)),
            rollouts_jsonl_fpath=str(output),
            output_jsonl_fpath=str(alias),
            resume_from_cache=True,
            disable_aggregation=True,
            upload_rollouts=False,
        )
    )
    assert failures_path_for(target).exists()
    assert not failures_path_for(alias).exists()
    assert run_health_checks(alias, workers=1).summary["run"]["artifacts"]["records"] == 1
    assert collection._expand_input_glob(str(alias)) == [str(target)]


@pytest.mark.parametrize("artifact", ["output", "failure"])
@pytest.mark.parametrize("contents", [b'{"reward":1}\n', b"broken json"])
@pytest.mark.parametrize("unsafe", [False, True])
def test_incomplete_legacy_cache_never_erases_nonempty_outcomes(prepared_run, artifact, contents, unsafe):
    output, prepare = prepared_run
    destination = output if artifact == "output" else failures_path_for(output)
    destination.write_bytes(contents)
    before = snapshot(output)
    with pytest.raises(ConfigError):
        RolloutStore.start_or_resume(output, prepare, resume=True, allow_unsafe=unsafe)
    assert snapshot(output) == before
    prepare.assert_not_called()


def test_output_named_failures_checks_its_own_history(prepared_run):
    from nemo_gym.rollouts.rollout_health import run_health_checks
    from nemo_gym.rollouts.rollout_store import raw_outcomes_are_selected

    original, prepare = prepared_run
    output = original.with_name("eval_failures.jsonl")
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 1.0, "response": {}})
        store.allocate_attempt(row)
        store.record_outcome(row | {"reward": 0.0, "response": {}})
    assert collection._expand_input_glob(str(output)) == [str(output)]
    assert not raw_outcomes_are_selected(output)
    result = run_health_checks(output, workers=1)
    assert len(result.rollouts) == 1
    assert result.summary["run"]["issues"]["rollout_duplicate_identity"] == 0


async def test_no_progress_resume_uses_bounded_infrastructure_retries(runner_config, monkeypatch, tmp_path):
    from nemo_gym.cli.eval import _check_saved_completion
    from nemo_gym.orchestration.api import ResumeConfig
    from tests.unit_tests.orchestration.test_resume_script import _run_prologue

    client = install_fake_server_client(monkeypatch, AsyncMock())
    (tmp_path / "artifacts").mkdir()
    runner_config.output_jsonl_fpath = str(tmp_path / "artifacts" / "rollouts.jsonl")
    runner_config.dispatch_budget_s = 0
    runner_config.num_samples_in_parallel = 1
    for attempt in range(3):
        with pytest.raises(IncompleteEvaluationError) as error:
            await collection.RolloutCollectionHelper().run_from_config(runner_config)
        assert error.value.exit_code == 1
        with pytest.raises(IncompleteEvaluationError) as saved_error:
            _check_saved_completion(Path(runner_config.output_jsonl_fpath))
        assert saved_error.value.exit_code == 1
        result = _run_prologue(tmp_path, ResumeConfig(max_retries=2), "FAILED", exit_code=f"{error.value.exit_code}:0")
        assert ("REACHED_WORK" in result.stdout) is (attempt < 2)
        runner_config.resume_from_cache = True
    client.post.assert_not_awaited()
    assert RolloutStore.read(Path(runner_config.output_jsonl_fpath)).coverage()["attempts"] == 0


@pytest.mark.parametrize(
    "report",
    [
        {"complete": False, "expected": 2, "successful": 1},
        {"complete": False, "expected": 2, "successful": 1, "retryable": 1},
    ],
)
def test_cli_keeps_legacy_coverage_retryable(tmp_path, monkeypatch, report):
    import nemo_gym.cli.eval as cli

    output = tmp_path / "out.jsonl"
    coverage_path_for(output).write_bytes(orjson.dumps(report))
    monkeypatch.setattr(
        cli,
        "get_global_config_dict",
        lambda: {"input_jsonl_fpath": "unused", "output_jsonl_fpath": str(output), "require_complete": True},
    )
    monkeypatch.setattr(collection.RolloutCollectionHelper, "run_from_config", AsyncMock())
    with pytest.raises(SystemExit) as error:
        cli.collect_rollouts()
    assert error.value.code == 75


@pytest.mark.parametrize("retryable,made_progress,expected", [(False, False, 76), (True, False, 1), (True, True, 75)])
def test_required_completion_distinguishes_progress(runner_config, retryable, made_progress, expected):
    runner_config.require_complete = True
    with pytest.raises(IncompleteEvaluationError) as error:
        runner_config.check_completion(expected=3, results=[], retryable=retryable, made_progress=made_progress)
    assert error.value.exit_code == expected


async def test_resuming_without_new_outcomes_resets_progress(runner_config, monkeypatch):
    async def post(**kwargs):
        if kwargs["json"]["task"] == 1:
            return FakeResponse(200, {"_ng_failure_class": "agent_run_error", "error": "retry me"})
        return FakeResponse(200, {"response": {}, "reward": 1.0})

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    assert orjson.loads(coverage_path_for(output).read_bytes())["outcomes_recorded"] == 3
    client.post.reset_mock()
    runner_config.resume_from_cache = True
    runner_config.dispatch_budget_s = 0
    runner_config.num_samples_in_parallel = 1
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    client.post.assert_not_awaited()
    assert orjson.loads(coverage_path_for(output).read_bytes())["outcomes_recorded"] == 0
    from nemo_gym.cli.eval import _check_saved_completion

    with pytest.raises(IncompleteEvaluationError) as error:
        _check_saved_completion(output)
    assert error.value.exit_code == 1


async def test_empty_producer_error_keeps_canonical_reason(runner_config, monkeypatch, capsys):
    async def post(**kwargs):
        if kwargs["json"]["task"] == 1:
            return FakeResponse(
                200,
                {
                    "_ng_failure_class": "agent_run_error",
                    "error": None,
                    "failure_reason": "Explicit failure reason",
                },
            )
        return FakeResponse(200, {"response": {}, "reward": 1.0})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    [failure] = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert failure["error"] == "Explicit failure reason"
    assert "error=Explicit failure reason" in capsys.readouterr().out


async def test_cancelled_reservation_waiter_never_reaches_http(prepared_run, monkeypatch):
    output, prepare = prepared_run
    client = install_fake_server_client(
        monkeypatch, AsyncMock(return_value=FakeResponse(200, {"response": {}, "reward": 1.0})), agent_names=("agent",)
    )
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        rows = store.pending(3)
        admitted = []

        class Admission:
            async def __aenter__(self):
                admitted.append(asyncio.current_task())

            async def __aexit__(self, *args):
                pass

        dispatches = collection.RolloutCollectionHelper()._run_examples_with_metadata(
            rows,
            semaphore=Admission(),
            on_dispatch_batch=store.record_dispatches,
        )
        futures = list(dispatches)
        # Cancel an admitted task before its queued reservation is flushed.
        # Observe admission rather than depending on the iterator's private task container.
        await asyncio.sleep(0)
        admitted[0].cancel()
        results = await asyncio.gather(*futures, return_exceptions=True)
        assert sum(isinstance(result, asyncio.CancelledError) for result in results) == 1
        assert sum(not isinstance(result, BaseException) for result in results) == 1
        await dispatches.aclose()
        assert store.manifest.next_attempt == {"1-0": 1}
        assert client.post.await_count == 1
        assert client.post.call_args.kwargs["json"]["_ng_task_index"] == 1


def test_aggregation_rejects_two_legacy_companion_layouts(tmp_path):
    target = tmp_path / "out.jsonl"
    target.touch()
    aliases = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for alias in aliases:
        alias.symlink_to(target)
        failures_path_for(alias).touch()
    with pytest.raises(ConfigError, match="Multiple legacy companion layouts"):
        collection._expand_input_glob(",".join(map(str, aliases)))


async def test_stale_reply_without_routing_explains_retry(runner_config, monkeypatch):
    from omegaconf import OmegaConf

    runner_config.route_failures_to_sidecar = False
    Path(runner_config.input_jsonl_fpath).write_bytes(
        orjson.dumps(
            {
                "task_id": {"taskset": "native", "task_id": "0"},
                "task_input": {},
            }
        )
        + b"\n"
    )
    runner_config.environment_server_routes = {"native": "environment"}

    async def post(**kwargs):
        body = kwargs["json"]
        return FakeResponse(
            200,
            {
                "task_id": body["task"]["task_id"],
                "episode_id": body["episode_id"] | {"attempt": 100},
                "result": {"reward": 1.0},
            },
        )

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    with pytest.raises(collection.StaleRolloutResult) as error:
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert any("resume to retry" in note for note in error.value.__notes__)
    assert all("fix the producer" not in note for note in error.value.__notes__)


@pytest.mark.parametrize("mode", ["resume", "append"])
async def test_reverify_writes_unambiguous_legacy_alias_layout(prepared_run, fake_reverification, mode):
    reverify = fake_reverification
    source, prepare = prepared_run
    rows, _ = prepare()
    source.write_bytes(b"".join(orjson.dumps(row | {"reward": 0.0, "response": {}}) + b"\n" for row in rows))
    materialized_path_for(source).write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
    if mode == "append":
        source.write_bytes(orjson.dumps(rows[0] | {"reward": 0.0, "response": {}}) + b"\n")
        failures_path_for(source).write_bytes(
            orjson.dumps(rows[1] | {"_ng_failure_class": "judge_failed", "response": {}}) + b"\n"
        )
    target = source.with_name("rescored.jsonl")
    target.write_bytes(orjson.dumps(rows[0] | {"reward": 0.5, "response": {}}) + b"\n")
    alias = source.with_name("latest.jsonl")
    alias.symlink_to(target)
    failures = failures_path_for(alias)
    failures.write_bytes(orjson.dumps(rows[1] | {"_ng_failure_class": "judge_failed"}) + b"\n")
    before = failures.read_bytes()
    await reverify.RolloutReverificationHelper().run_from_config(
        reverify.RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(materialized_path_for(source)),
            rollouts_jsonl_fpath=str(source),
            output_jsonl_fpath=str(alias),
            resume_from_cache=mode == "resume",
            append=mode == "append",
            judge_failed_only=mode == "append",
            disable_aggregation=True,
            upload_rollouts=False,
        )
    )
    assert alias.is_symlink()
    saved = list(read_records(target))
    assert [row["reward"] for row in saved] == [0.5, 1.0]
    assert failures.read_bytes().startswith(before)
    assert not failures_path_for(target).exists()
    assert collection._expand_input_glob(str(alias)) == [str(alias)]


@pytest.mark.parametrize(
    "artifact", ["output", "failures", "inputs", "manifest", "journal", "coverage", "metrics", "lock", "resubmit"]
)
@pytest.mark.parametrize("mode", ["resume", "append", "overwrite"])
@pytest.mark.parametrize("source_alias", [False, True])
async def test_reverify_failure_source_protects_entire_parent_run(
    prepared_run, fake_reverification, artifact, mode, source_alias
):
    from nemo_gym.utils.path_utils import aggregate_metrics_path_for

    reverify = fake_reverification
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        first, second = store.pending(3)
        store.record_dispatches([first, second])
        store.record_outcome(first | {"reward": 1.0, "response": {}})
        store.record_outcome(second | {"_ng_failure_class": "judge_failed", "response": {}})
    source = failures_path_for(output)
    if source_alias:
        source = output.with_name("failure_alias.jsonl")
        source.symlink_to(failures_path_for(output))
    destination = {
        "output": output,
        "failures": failures_path_for(output),
        "inputs": materialized_path_for(output),
        "manifest": manifest_path_for(output),
        "journal": journal_path_for(output),
        "coverage": coverage_path_for(output),
        "metrics": aggregate_metrics_path_for(output),
        "lock": output.with_name(output.stem + "_run.lock"),
        "resubmit": output.with_name(output.stem + "_resubmit_offset"),
    }[artifact]
    copied_inputs = output.with_name("copied_inputs.jsonl")
    copied_inputs.write_bytes(materialized_path_for(output).read_bytes())
    before = snapshot(output)
    with pytest.raises(ConfigError, match="Manifest-backed|source rollout artifacts"):
        await reverify.RolloutReverificationHelper().run_from_config(
            reverify.RolloutReverificationConfig(
                materialized_inputs_jsonl_fpath=str(copied_inputs),
                rollouts_jsonl_fpath=str(source),
                output_jsonl_fpath=str(destination),
                resume_from_cache=mode == "resume",
                append=mode == "append",
                judge_failed_only=mode == "append",
                overwrite=mode == "overwrite",
                disable_aggregation=True,
                upload_rollouts=False,
            )
        )
    assert snapshot(output) == before
    assert RolloutStore.read(output).coverage()["failed"] == 1


@pytest.mark.parametrize("num_omitted", [1, 2])
@pytest.mark.parametrize("require_complete", [False, True])
async def test_collector_accepts_only_intentional_gaps_without_scoring_them(
    runner_config, monkeypatch, caplog, num_omitted, require_complete
):
    from nemo_gym.cli.eval import _check_saved_completion

    runner_config.require_complete = require_complete
    runner_config.route_failures_to_sidecar = True

    async def post(**kwargs):
        if kwargs["json"]["_ng_task_index"] < num_omitted:
            return FakeResponse(200, {"_ng_failure_class": "skipped", "_ng_failure_terminal": True})
        return FakeResponse(200, {"reward": 1.0, "response": {}})

    post_mock = AsyncMock(side_effect=post)
    install_fake_server_client(monkeypatch, post_mock)
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    output = Path(runner_config.output_jsonl_fpath)
    _check_saved_completion(output)
    assert f"{3 - num_omitted}/3 samples completed, {num_omitted} intentionally omitted" in caplog.text
    assert caplog.text.count("Evaluation accepted with intentional omissions") == 1
    store = RolloutStore.read(output)
    assert store.coverage()["complete"] is False
    assert store.coverage()["intentionally_omitted"] == num_omitted
    assert store.coverage()["successful"] == 3 - num_omitted
    assert all("reward" not in row for row in store.selected("omitted"))
    assert len(list(read_records(output))) == 3 - num_omitted
    runner_config.resume_from_cache = True
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    _check_saved_completion(output)
    assert post_mock.await_count == 3


@pytest.mark.parametrize("remaining", ["terminal", "exhausted", "retryable", "unknown"])
def test_omissions_do_not_hide_other_unfinished_work(prepared_run, remaining):
    from nemo_gym.cli.eval import _check_saved_completion

    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        omitted, unfinished = store.pending(3)
        store.record_dispatch(omitted)
        store.record_outcome(omitted | {"_ng_failure_class": "skipped", "_ng_failure_terminal": True})
        if remaining != "unknown":
            for _ in range(3 if remaining == "exhausted" else 1):
                store.allocate_attempt(unfinished)
                store.record_outcome(
                    unfinished
                    | {"_ng_failure_class": "agent_run_error", "_ng_failure_terminal": remaining == "terminal"}
                )
        with pytest.raises(IncompleteEvaluationError) as error:
            collection.SharedRolloutCollectionConfig(
                output_jsonl_fpath=str(output), require_complete=True
            ).check_completion(
                expected=2,
                results=[],
                intentionally_omitted=1,
                retryable=bool(store.pending(3)),
                made_progress=store.outcomes_recorded > 0,
            )
        assert error.value.exit_code == (75 if remaining in {"retryable", "unknown"} else 76)
    with pytest.raises(IncompleteEvaluationError) as error:
        _check_saved_completion(output)
    assert error.value.exit_code == (75 if remaining in {"retryable", "unknown"} else 76)


@pytest.mark.parametrize("require_complete", [False, True])
@pytest.mark.parametrize("producer", ["skipped", "bare_no_persist"])
async def test_all_omitted_run_and_resume_have_no_score_and_exit_76(
    runner_config, monkeypatch, caplog, require_complete, producer
):
    from nemo_gym.cli.eval import _check_saved_completion
    from nemo_gym.utils.path_utils import aggregate_metrics_path_for

    runner_config.require_complete = require_complete
    runner_config.route_failures_to_sidecar = True
    runner_config.disable_aggregation = False
    reply = (
        {"_ng_failure_class": "skipped", "_ng_failure_terminal": True}
        if producer == "skipped"
        else {"_ng_no_persist": True}
    )
    client = install_fake_server_client(monkeypatch, AsyncMock(return_value=FakeResponse(200, reply)))
    output = Path(runner_config.output_jsonl_fpath)
    for resume in (False, True):
        runner_config.resume_from_cache = resume
        # The library permits a partial cached return when require_complete is
        # false; the CLI must still reject a run with no completed tasks.
        if resume and not require_complete:
            assert await collection.RolloutCollectionHelper().run_from_config(runner_config) == []
        else:
            with pytest.raises(IncompleteEvaluationError) as error:
                await collection.RolloutCollectionHelper().run_from_config(runner_config)
            assert error.value.exit_code == 76
        assert "Evaluation accepted with intentional omissions" not in caplog.text
        with pytest.raises(IncompleteEvaluationError) as saved_error:
            _check_saved_completion(output)
        assert saved_error.value.exit_code == 76
        report = RolloutStore.read(output).coverage()
        assert (report["successful"], report["intentionally_omitted"], report["retryable"]) == (0, 3, 0)
        assert report["complete"] is False
        assert list(read_records(output)) == []
        assert not aggregate_metrics_path_for(output).exists()
        assert all("reward" not in row for row in RolloutStore.read(output).selected("omitted"))
    assert client.post.await_count == 3


@pytest.mark.parametrize("signals", [{}, {"retryable": False}, {"made_progress": False}])
def test_completion_requires_explicit_retry_and_progress_signals(runner_config, signals):
    runner_config.require_complete = True
    with pytest.raises(TypeError, match="required keyword-only argument"):
        runner_config.check_completion(expected=3, results=[], **signals)


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("failure_class", [None, "agent_run_error", "skipped"])
async def test_legacy_reply_cannot_assign_omission_disposition(runner_config, monkeypatch, routing, failure_class):
    runner_config.route_failures_to_sidecar = routing

    async def post(**kwargs):
        result = {"reward": 1.0, "response": {}}
        if kwargs["json"]["_ng_task_index"] == 0:
            result["_ng_omitted"] = True
            if failure_class is not None:
                result["_ng_failure_class"] = failure_class
                result["_ng_failure_terminal"] = failure_class == "skipped"
        return FakeResponse(200, result)

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    store = RolloutStore.read(Path(runner_config.output_jsonl_fpath))
    coverage = store.coverage()
    assert coverage["successful"] == (3 if failure_class is None else 2)
    assert coverage["failed"] == int(failure_class == "agent_run_error")
    assert coverage["intentionally_omitted"] == int(failure_class == "skipped")
    assert len(store.pending(3)) == int(failure_class == "agent_run_error")
    saved = store.selected("success") + store.selected("failure") + store.selected("omitted")
    assert all("_ng_omitted" not in result for result in saved)


@pytest.mark.parametrize("artifact", ["failures", "materialized"])
@pytest.mark.parametrize("mode", ["overwrite", "resume", "append"])
@pytest.mark.parametrize("symlink", [False, True])
async def test_reverify_cannot_write_another_runs_companion(
    prepared_run, fake_reverification, artifact, mode, symlink
):
    output, prepare = prepared_run
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        first, second = store.pending(3)
        store.record_dispatches([first, second])
        store.record_outcome(first | {"reward": 1.0, "response": {}})
        store.record_outcome(second | {"_ng_failure_class": "judge_failed", "response": {}})
    # Neither the provided inputs nor source rollouts belong to the protected run.
    inputs = output.with_name("unrelated_inputs.jsonl")
    inputs.write_bytes(materialized_path_for(output).read_bytes())
    source = output.with_name("unrelated_results.jsonl")
    source.write_bytes(output.read_bytes())
    target = {"failures": failures_path_for, "materialized": materialized_path_for}[artifact](output)
    if symlink:
        alias = output.with_name("destination_alias.jsonl")
        alias.symlink_to(target)
        target = alias
    before = snapshot(output)
    reverify = fake_reverification
    with pytest.raises(ConfigError, match="Manifest-backed|Cannot overwrite a manifest-backed"):
        await reverify.RolloutReverificationHelper().run_from_config(
            reverify.RolloutReverificationConfig(
                materialized_inputs_jsonl_fpath=str(inputs),
                rollouts_jsonl_fpath=str(source),
                output_jsonl_fpath=str(target),
                overwrite=mode == "overwrite",
                resume_from_cache=mode == "resume",
                append=mode == "append",
                judge_failed_only=mode == "append",
                disable_aggregation=True,
                upload_rollouts=False,
            )
        )
    assert snapshot(output) == before
    assert RolloutStore.read(output).coverage()["failed"] == 1


def test_legacy_alias_through_directory_alias_is_one_input(tmp_path):
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    target = original_dir / "run.jsonl"
    target.write_text("{}\n")
    alias = original_dir / "latest.jsonl"
    alias.symlink_to(target)
    failures_path_for(alias).write_text("{}\n")
    directory_alias = tmp_path / "shortcut"
    directory_alias.symlink_to(original_dir, target_is_directory=True)
    assert collection._expand_input_glob(f"{alias},{directory_alias / alias.name}") == [str(alias)]


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("_ng_failure_record", {"stale": True}),
        ("_ng_failure_record", {"schema_version": 999}),
        ("_ng_omitted", True),
        ("_ng_dispatch_drained", True),
        ("_ng_unknown_collector_key", "stale bookkeeping"),
        ("_ng_task_id", {"taskset": "foreign", "task_id": "42"}),
        ("_ng_migrated_invalid_judge_response", True),
    ],
)
async def test_legacy_reply_cannot_echo_collector_bookkeeping(runner_config, monkeypatch, routing, key, value):
    runner_config.route_failures_to_sidecar = routing
    payload = {"reward": 1.0, "response": {"answer": "saved", "echoed": {key: value}}, key: value}
    install_fake_server_client(
        monkeypatch, AsyncMock(side_effect=lambda **_: FakeResponse(200, copy.deepcopy(payload)))
    )
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    store = RolloutStore.read(Path(runner_config.output_jsonl_fpath))
    assert store.coverage()["successful"] == 3
    assert store.pending(3) == []
    assert store.failures() == []
    for saved in store.selected("success"):
        assert key not in saved
        # The model's actual answer is data, even when it mentions reserved keys.
        assert saved["response"] == payload["response"]


async def test_legacy_reply_cleanup_preserves_declared_failure_diagnostics(runner_config, monkeypatch):
    response = {"answer": "real answer"}
    evidence = {
        "_ng_failure_class": "judge_failed",
        "_ng_failure_message": "Judge unavailable",
        "_ng_failure_judge_error": "Judge unavailable",
        "_ng_failure_type": "TimeoutError",
        "_ng_timeout_inflight": 64,
        "_ng_timeout_concurrency_limit": 128,
        "_ng_terminal_model_call_id": "kept-call",
        "_ng_group_id": "cohort",
        "_ng_group_attempt": 2,
        "_ng_agent_observations": {"trace": "producer evidence"},
    }

    async def post(**kwargs):
        if kwargs["json"]["_ng_task_index"] == 0:
            return FakeResponse(
                200,
                evidence
                | {"response": response, "_ng_failure_record": {"stale": True}, "_ng_unknown_collector_key": "drop"},
            )
        return FakeResponse(200, {"reward": 1.0, "response": {}})

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    [saved] = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert saved["response"] == response
    assert "reward" not in saved
    assert "_ng_unknown_collector_key" not in saved
    assert saved["_ng_failure_record"]["schema_version"] == 1
    for key, value in evidence.items():
        assert saved[key] == value


@pytest.mark.parametrize("destination_kind", ["alias", "alias_failures", "alias_materialized_inputs"])
def test_reverify_fresh_overwrite_refuses_competing_legacy_alias_companions(tmp_path, destination_kind):
    from nemo_gym.eval.rollout_reverification import _prepare_output_fpaths

    target = tmp_path / "target.jsonl"
    alias = tmp_path / "alias.jsonl"
    target.write_text('{"reward": 1}\n')
    alias.symlink_to(target.name)
    failures_path_for(target).write_text('{"_ng_failure_class": "judge_failed"}\n')
    failures_path_for(alias).write_text('{"_ng_failure_class": "agent_run_error"}\n')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    destination = {
        "alias": alias,
        "alias_failures": failures_path_for(alias),
        "alias_materialized_inputs": materialized_path_for(alias),
    }[destination_kind]

    with pytest.raises(ConfigError, match="Recovery artifacts exist beside the rollout alias"):
        _prepare_output_fpaths("", str(destination), False, True, False)

    assert alias.is_symlink()
    assert alias.readlink() == Path(target.name)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_saved_coverage_without_progress_or_retries_exits_76(tmp_path):
    output = tmp_path / "out.jsonl"
    coverage_path_for(output).write_bytes(
        orjson.dumps(
            {
                "complete": False,
                "expected": 2,
                "successful": 1,
                "intentionally_omitted": 0,
                "retryable": 0,
                "outcomes_recorded": 0,
            }
        )
    )
    with pytest.raises(IncompleteEvaluationError) as error:
        _check_saved_completion(output)
    assert error.value.exit_code == 76
    assert "No tasks are eligible for retry" in str(error.value)
    assert "No retry progress was made" not in str(error.value)


def test_exit_1_message_names_the_infrastructure_retry_limit(tmp_path):
    output = tmp_path / "out.jsonl"
    coverage_path_for(output).write_bytes(
        orjson.dumps({"complete": False, "expected": 2, "successful": 1, "retryable": 1, "outcomes_recorded": 0})
    )
    with pytest.raises(IncompleteEvaluationError) as error:
        _check_saved_completion(output)
    assert error.value.exit_code == 1
    assert str(error.value).endswith(
        "No retry progress was made; automatic restarts use the infrastructure retry limit."
    )


@pytest.mark.parametrize("alias_companions", [False, True])
def test_read_only_resolver_with_dangling_alias(tmp_path, alias_companions):
    alias = tmp_path / "latest.jsonl"
    target = tmp_path / "runs" / "missing.jsonl"
    alias.symlink_to(target)
    if alias_companions:
        failures_path_for(alias).write_bytes(b"")
        materialized_path_for(alias).write_bytes(b"")
    resolved = resolve_rollout_path(alias, read_only=True)
    assert resolved == (alias.absolute() if alias_companions else target.resolve())


async def test_none_dispatched_produced_result_exits_76_when_nothing_is_retryable(runner_config, monkeypatch):
    install_fake_server_client(
        monkeypatch,
        AsyncMock(
            return_value=FakeResponse(200, {"_ng_failure_class": "agent_run_error", "_ng_failure_terminal": True})
        ),
    )
    with pytest.raises(IncompleteEvaluationError, match="None of the 3 dispatched") as error:
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert error.value.exit_code == 76
    assert RolloutStore.read(Path(runner_config.output_jsonl_fpath)).coverage()["retryable"] == 0


@pytest.mark.parametrize("complete", [False, True])
def test_h_collect_rollouts_cli_reads_real_coverage_writer(prepared_run, monkeypatch, complete):
    output, prepare = prepared_run

    async def run_from_config(self, config):
        # Stand-in for collection: the real store writes the coverage file the CLI reads.
        with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
            for row in store.pending(3)[: 2 if complete else 1]:
                store.record_dispatch(row)
                store.record_outcome(row | {"reward": 1.0, "response": {}})
        return []

    monkeypatch.setattr(
        cli_eval,
        "get_global_config_dict",
        lambda: {
            "input_jsonl_fpath": str(output.with_name("in.jsonl")),
            "output_jsonl_fpath": str(output),
            "require_complete": True,
        },
    )
    monkeypatch.setattr(collection.RolloutCollectionHelper, "run_from_config", run_from_config)
    if complete:
        cli_eval.collect_rollouts()
    else:
        with pytest.raises(SystemExit) as error:
            cli_eval.collect_rollouts()
        assert error.value.code == 75


def _flat_reply_row() -> dict:
    return {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "task_id": {"taskset": "native", "task_id": "0"},
        "task_input": {},
    }


@pytest.mark.parametrize("reply", [{"reward": 1.0, "agent_ref": {"name": "a"}}, [], None])
def test_reply_without_episode_result_or_failure_carries_a_typed_cause(reply):
    with pytest.raises(collection.InvalidRolloutResult) as error:
        collection._native_episode_record(_flat_reply_row(), reply)
    cause = error.value.__cause__
    assert isinstance(cause, NgFailureEvent)
    assert cause.failure_kind == "environment_protocol_violation"
    assert cause.boundary == "collection"
    if isinstance(reply, dict):
        assert "['agent_ref', 'reward']" in cause.failure_reason
        assert "1.0" not in cause.failure_reason
    else:
        assert type(reply).__name__ in cause.failure_reason


async def test_flat_reply_to_an_episode_request_becomes_a_typed_failure_row(runner_config, monkeypatch):
    runner_config.route_failures_to_sidecar = True
    Path(runner_config.input_jsonl_fpath).write_text(
        orjson.dumps({"task_id": {"taskset": "native", "task_id": "0"}, "task_input": {}}).decode() + "\n"
    )
    runner_config.environment_server_routes = {"native": "environment"}
    client = install_fake_server_client(
        monkeypatch, AsyncMock(return_value=FakeResponse(200, {"reward": 1.0, "agent_ref": {"name": "a"}}))
    )
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    with pytest.raises((IncompleteEvaluationError, RuntimeError)):
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    rows = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert rows
    for row in rows:
        assert row["_ng_failure_record"]["failure"]["failure_kind"] == "environment_protocol_violation"
        events = row["_ng_failure_events"].values()
        assert any(
            event["boundary"] == "collection" and "['agent_ref', 'reward']" in event["failure_reason"]
            for event in events
        )


def _native_run(runner_config, monkeypatch, tasks, reply_for):
    runner_config.route_failures_to_sidecar = True
    Path(runner_config.input_jsonl_fpath).write_text(
        "".join(
            orjson.dumps({"task_id": {"taskset": "native", "task_id": str(i)}, "task_input": {}}).decode() + chr(10)
            for i in range(tasks)
        )
    )
    runner_config.environment_server_routes = {"native": "environment"}
    runner_config.num_samples_in_parallel = 1

    async def post(**kwargs):
        return FakeResponse(200, reply_for(kwargs["json"]))

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    client.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
    return client


def _flat(request):
    return {"reward": 1.0}


def _episode_reply(request):
    return {"episode_id": request["episode_id"], "task_id": request["task"]["task_id"], "result": {"reward": 1.0}}


async def test_every_reply_unusable_stops_the_run_after_the_configured_count(runner_config, monkeypatch):
    client = _native_run(runner_config, monkeypatch, 6, _flat)
    with pytest.raises(IncompleteEvaluationError) as error:
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    stop = error.value
    assert stop.failure_kind == "environment_protocol_violation" and stop.exit_code == 76
    assert "EVAL STOPPED: the environment server environment answered 3 of 3 requests" in str(stop)
    assert "producer bug, retrying cannot help" in str(stop) and "gym eval submit" in str(stop)
    assert client.post.await_count == 3
    rows = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert len(rows) == 3
    assert all(
        row["_ng_failure_record"]["failure"]["failure_kind"] == "environment_protocol_violation" for row in rows
    )


async def test_fewer_tasks_than_the_count_stop_once_all_answered_unusably(runner_config, monkeypatch):
    _native_run(runner_config, monkeypatch, 2, _flat)
    with pytest.raises(IncompleteEvaluationError) as error:
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert "answered 2 of 2 requests" in str(error.value)


async def test_one_unusable_reply_among_good_rows_is_a_typed_row_and_no_stop(runner_config, monkeypatch):
    def reply(request):
        return _flat(request) if request["task"]["task_id"]["task_id"] == "1" else _episode_reply(request)

    client = _native_run(runner_config, monkeypatch, 5, reply)
    await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert client.post.await_count == 5
    rows = RolloutStore.read(Path(runner_config.output_jsonl_fpath)).failures()
    assert [row["_ng_failure_record"]["failure"]["failure_kind"] for row in rows] == ["environment_protocol_violation"]


async def test_the_stop_can_be_turned_off(runner_config, monkeypatch):
    runner_config.environment_protocol_violation_stop_after = 0
    client = _native_run(runner_config, monkeypatch, 5, _flat)
    with pytest.raises(IncompleteEvaluationError) as error:
        await collection.RolloutCollectionHelper().run_from_config(runner_config)
    assert "EVAL STOPPED" not in str(error.value) and client.post.await_count == 5
