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

import hashlib
from collections import Counter
from contextlib import contextmanager
from itertools import permutations, product
from pathlib import Path

import orjson
import pytest

from nemo_gym.config.config_types import ConfigError
from nemo_gym.rollouts.rollout_records import (
    RUN_ID_KEY,
    RolloutRecord,
    RolloutRecords,
    coverage_path_for,
    journal_path_for,
    materialized_path_for,
    prepare_append,
    read_records,
)
from nemo_gym.rollouts.rollout_recovery import RunManifest, manifest_path_for
from nemo_gym.rollouts.rollout_store import RolloutStore
from nemo_gym.utils.path_utils import failures_path_for


@pytest.fixture
def run(tmp_path):
    rows = [{"_ng_task_index": i, "_ng_rollout_index": 0, "agent_ref": {"name": "agent"}} for i in range(5)]
    output = tmp_path / "rollouts.jsonl"
    materialized_path_for(output).write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
    manifest = RunManifest.create(
        materialized_path_for(output), rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}}
    )
    manifest.write(manifest_path_for(output))
    output.touch()
    failures_path_for(output).touch()
    return output, manifest, rows


@contextmanager
def writer(run, *, resume=False):
    output, manifest, rows = run
    if resume:
        manifest = RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
        state = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    else:
        state = RolloutRecords(manifest, rows)
    with RolloutStore(output, state) as store:
        yield store


def save(run, history, row, *, failure=None, reward=0.0, record_outcome=True):
    output, manifest, _ = run
    result = dict(row, **{RUN_ID_KEY: manifest.run_id})
    if failure is not None:
        result["_ng_failure_class"] = failure
        target = failures_path_for(output)
    else:
        result.update(reward=reward, response={})
        target = output
    with target.open("ab") as file:
        raw = orjson.dumps(result) + b"\n"
        record = RolloutRecord(target, file.tell(), len(raw))
        file.write(raw)
        file.flush()
    if record_outcome:
        history._state.outcome(result, record=record)
    return result


def test_every_expected_rollout_has_one_disposition(run):
    output, manifest, rows = run
    with writer(run) as history:
        for row in rows[:4]:
            history.record_dispatch(row)
        save(run, history, rows[0], reward=0.0)
        save(run, history, rows[1], failure="agent_request_failed")
        history.record_omission(rows[2], "No cached deliverable; producer intentionally skipped this task")
        # Row 3 was dispatched and disappeared. Row 4 was never dispatched.
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    coverage = recovered.coverage()
    assert (coverage["expected"], coverage["successful"], coverage["failed"]) == (5, 1, 1)
    assert (coverage["intentionally_omitted"], coverage["missing"], coverage["not_started"]) == (1, 1, 1)
    assert not coverage["complete"] and not coverage["reconciled"]
    assert [row["_ng_task_index"] for row in recovered.pending(3)] == [1, 3, 4]
    assert recovered.selected("success")[0]["reward"] == 0.0


@pytest.mark.parametrize(
    "dispositions",
    product(("measured", "masked", "unscored", "failed", "omitted", "unknown", "not_started"), repeat=2),
)
def test_measurement_split_reconciles_without_changing_recovery(run, dispositions):
    output, manifest, rows = run
    with writer(run) as history:
        for row, disposition in zip(rows, dispositions):
            if disposition == "not_started":
                continue
            history.record_dispatch(row)
            if disposition == "omitted":
                history.record_omission(row, "Intentionally skipped")
            elif disposition == "failed":
                save(run, history, row, failure="agent_run_error")
            elif disposition == "unscored":
                history.record_outcome(row | {"execute_only": True, "response": {}})
            elif disposition != "unknown":
                save(run, history, row | {"mask_sample": disposition == "masked"}, reward=0.0)
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    report = recovered.coverage()
    expected = Counter(dispositions)
    assert report["measured"] == expected["measured"]
    assert report["masked"] == expected["masked"]
    assert report["unscored"] == expected["unscored"]
    assert report["successful"] == report["measured"] + report["masked"] + report["unscored"]
    assert report["failed"] == expected["failed"]
    assert report["intentionally_omitted"] == expected["omitted"]
    assert report["missing"] == expected["unknown"]
    assert report["not_started"] == expected["not_started"] + 3
    assert report["reconciled"] is (expected["unknown"] == 0)
    assert (
        sum(
            report[key]
            for key in ("measured", "masked", "unscored", "failed", "intentionally_omitted", "not_started", "missing")
        )
        == 5
    )
    assert [row["_ng_task_index"] for row in recovered.pending(3)] == [
        i
        for i, disposition in enumerate((*dispositions, "unknown", "unknown", "unknown"))
        if disposition in {"failed", "unknown", "not_started"}
    ]


def test_fully_masked_run_is_complete_without_unmasked_measurements(run):
    output, manifest, rows = run
    with writer(run) as history:
        for row in rows:
            history.record_dispatch(row)
            save(run, history, row | {"mask_sample": True})
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    report = recovered.coverage()
    assert (report["expected"], report["successful"], report["measured"], report["masked"]) == (5, 5, 0, 5)
    assert report["complete"] and report["reconciled"]
    assert recovered.pending(3) == []
    assert len(recovered.selected("success")) == 5


def test_a_scored_count_as_zero_row_is_reported_apart_from_final_zeros(run):
    output, manifest, rows = run
    with writer(run) as history:
        for row in rows:
            history.record_dispatch(row)
        save(run, history, rows[0], reward=1.0)
        save(
            run,
            history,
            rows[1] | {"failure_outcome_action": "count_as_zero", "failure_kind": "provider_oom_killed"},
            reward=0.0,
        )
        for row in rows[2:]:
            save(run, history, row, reward=1.0)
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    report = recovered.coverage()
    assert (report["successful"], report["failed"], report["failed_final"]) == (5, 0, 0)
    assert (report["final_zeros"], report["counted_zeros_in_successful"]) == (0, 1)
    assert report["counted_zero_kinds"] == {"provider_oom_killed": 1}
    assert report["complete"] and report["completion_fraction"] == 1.0


def test_a_counted_zero_that_carries_its_failure_facts_is_still_a_scored_zero_in_the_average(run):
    """A row that names its failure kind, attribution and reason (DeepSWE's confirmed test deadline) is counted
    exactly as one that carries only the decision: a reward 0 in the successful set, never masked or retried."""
    output, manifest, rows = run
    deadline_row = {
        "failure_kind": "deepswe:test_deadline",
        "failure_reason": "Tests did not finish within 600s on the model's patch",
        "failure_outcome_action": "count_as_zero",
        "failure_outcome_attribution": "model",
        "evaluation_completed": True,
        "mask_sample": False,
        "verifier_timeout_s": 600.0,
    }
    with writer(run) as history:
        for row in rows:
            history.record_dispatch(row)
        save(run, history, rows[0], reward=1.0)
        save(run, history, rows[1] | deadline_row, reward=0.0)
        for row in rows[2:]:
            save(run, history, row, reward=1.0)
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    report = recovered.coverage()
    assert (report["successful"], report["failed"], report["masked"], report["failed_final"]) == (5, 0, 0, 0)
    assert (report["final_zeros"], report["counted_zeros_in_successful"]) == (0, 1)
    assert report["counted_zero_kinds"] == {"deepswe:test_deadline": 1}
    assert recovered.pending(3) == [] and len(recovered.selected("success")) == 5
    assert report["complete"] and report["completion_fraction"] == 1.0


def test_duplicate_inventory_cannot_conflate_distinct_tasks(run):
    _, manifest, rows = run
    with pytest.raises(ConfigError, match="Duplicate logical rollout"):
        RolloutRecords(manifest, [rows[0], rows[0] | {"question": "Different question"}])


@pytest.mark.parametrize("arrival_order", list(permutations(range(3))))
def test_latest_attempt_wins_independently_of_arrival_order(run, arrival_order):
    output, manifest, rows = run
    attempts = [dict(rows[0], _ng_attempt_index=index) for index in range(3)]
    with writer(run) as history:
        for row in attempts:
            history.record_dispatch(row)
        for index in arrival_order:
            save(run, history, attempts[index], reward=index / 2)
    assert len(list(read_records(output))) == 3  # Older payloads remain append-only.
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    assert [row["reward"] for row in recovered.selected("success")] == [1.0]
    assert recovered.coverage()["successful"] == 1
    assert all(row["_ng_task_index"] != 0 for row in recovered.pending(3))


def test_latest_failure_is_not_hidden_by_a_late_older_success(run):
    output, manifest, rows = run
    retry = dict(rows[0], _ng_attempt_index=1)
    with writer(run) as history:
        history.record_dispatch(rows[0])
        history.record_dispatch(retry)
        save(run, history, retry, failure="judge_failed")
        save(run, history, rows[0], reward=1.0)
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    assert recovered.selected("success") == []
    assert recovered.selected("failure")[0]["_ng_attempt_index"] == 1


def test_crash_between_payload_flush_and_outcome_event_keeps_result(run):
    output, manifest, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        save(run, history, rows[0], record_outcome=False)
    assert not journal_path_for(output).exists()
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    assert recovered.selected("success")[0]["reward"] == 0.0
    assert all(row["_ng_task_index"] != 0 for row in recovered.pending(3))


@pytest.mark.parametrize("artifact", ["payload"])
def test_incomplete_tail_is_repaired_without_rewriting_prior_records(run, artifact):
    output, manifest, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        save(run, history, rows[0])
    path = journal_path_for(output) if artifact == "history" else output
    prefix = path.read_bytes()
    with path.open("ab") as file:
        file.write(b'{"interrupted":')
    with pytest.warns(UserWarning, match="incomplete final"):
        recovered = RolloutRecords.load(
            output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
        )
    assert recovered.coverage()["successful"] == 1
    with pytest.warns(UserWarning, match="incomplete final"):
        prepare_append(path)
    assert path.read_bytes() == prefix
    with writer(run, resume=True) as history:
        history.record_dispatch(rows[1])
        save(run, history, rows[1])
    assert (
        RolloutRecords.load(
            output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
        ).coverage()["successful"]
        == 2
    )


def test_complete_unterminated_tail_gets_a_newline(tmp_path):
    path = tmp_path / "records.jsonl"
    original = b'{"a": 1}\n{"a": 2}'
    path.write_bytes(original)
    prepare_append(path)
    assert path.read_bytes() == original + b"\n"
    assert list(read_records(path)) == [{"a": 1}, {"a": 2}]


@pytest.mark.parametrize("complete", [False, True])
def test_large_tail_repair_scans_a_linear_amount_of_data(tmp_path, monkeypatch, complete):
    path = tmp_path / "large-tail.jsonl"
    prefix = b'{"saved": true}\n'
    tail = b'{"capture": "' + b"x" * (256 << 10) + (b'"}' if complete else b"")
    path.write_bytes(prefix + tail)
    scanned = 0
    original_open = Path.open
    original_loads = orjson.loads

    class CountedBytes(bytes):
        def __add__(self, other):
            return CountedBytes(super().__add__(other))

        def rfind(self, *args):
            nonlocal scanned
            scanned += len(self)
            return super().rfind(*args)

    class Reader:
        def __init__(self, file):
            self.file = file

        def read(self, *args):
            return CountedBytes(self.file.read(*args))

        def __getattr__(self, name):
            return getattr(self.file, name)

    @contextmanager
    def tracked_open(self, *args, **kwargs):
        with original_open(self, *args, **kwargs) as file:
            yield Reader(file) if self == path else file

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", tracked_open)
        # orjson requires an exact built-in bytes object, not our scan counter.
        patch.setattr(orjson, "loads", lambda raw: original_loads(bytes(raw)))
        if complete:
            prepare_append(path)
        else:
            with pytest.warns(UserWarning, match="incomplete final"):
                prepare_append(path)
    assert path.read_bytes() == (prefix + tail + b"\n" if complete else prefix)
    assert scanned <= 2 * len(prefix + tail)


def test_interior_corruption_is_rejected(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_bytes(b'{"a": 1}\n{bad}\n{"a": 2}\n')
    with pytest.raises(ConfigError, match="line 2"):
        list(read_records(path))


@pytest.mark.parametrize("artifact", ["payload", "materialized"])
def test_foreign_run_or_changed_inventory_is_rejected(run, artifact):
    output, manifest, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        save(run, history, rows[0])
    if artifact == "materialized":
        path = materialized_path_for(output)
        path.write_bytes(path.read_bytes().replace(b'"agent"', b'"other-agent"'))
    else:
        path = journal_path_for(output) if artifact == "history" else output
        path.write_bytes(path.read_bytes().replace(manifest.run_id.encode(), b"another-run"))
    with pytest.raises(ConfigError, match="different run|do not match"):
        RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))


def test_duplicate_delivery_is_idempotent_but_conflicting_payloads_are_rejected(run):
    output, manifest, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        save(run, history, rows[0])
        save(run, history, rows[0])
    assert (
        RolloutRecords.load(
            output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
        ).coverage()["successful"]
        == 1
    )
    with writer(run, resume=True) as history:
        with pytest.raises(ConfigError, match="Conflicting outcomes"):
            save(run, history, rows[0], reward=1.0)
    with pytest.raises(ConfigError, match="Conflicting outcomes"):
        RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))


def test_terminal_skip_is_a_durable_omission(run):
    output, manifest, rows = run
    row = dict(rows[0], _ng_failure_terminal=True)
    with writer(run) as history:
        history.record_dispatch(row)
        save(run, history, row, failure="skipped")
    recovered = RolloutRecords.load(output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes()))
    assert recovered.coverage()["intentionally_omitted"] == 1
    assert recovered.coverage()["failed"] == 0
    assert all(row["_ng_task_index"] != 0 for row in recovered.pending(3))


@pytest.mark.parametrize("companion", ["manifest", "journal", "materialized", "failures", "all"])
@pytest.mark.parametrize("alias", [False, True])
async def test_aggregation_preserves_existing_target_recovery_artifacts(run, monkeypatch, companion, alias):
    from unittest.mock import AsyncMock

    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.rollouts.rollout_store import RolloutStore

    source, _, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        save(run, history, rows[0], reward=1.0)
    target = source.with_name("combined.jsonl")
    target_rows = [dict(rows[0], _ng_task_index=99)]
    manifest = RunManifest.create(source, target_rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}})
    with RolloutStore.start_or_resume(target, lambda: (target_rows, manifest), resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 0.5, "response": {"id": "keep-me"}})
    companions = {
        "manifest": manifest_path_for(target),
        "journal": journal_path_for(target),
        "materialized": materialized_path_for(target),
        "failures": failures_path_for(target),
    }
    if companion == "journal":
        journal_path_for(target).touch()
    if companion != "all":
        for name, path in companions.items():
            if name != companion:
                path.unlink(missing_ok=True)
    destination = target
    if alias:
        destination = target.with_name("alias.jsonl")
        destination.symlink_to(target)
    before = {path.name: path.read_bytes() for path in source.parent.iterdir() if path.is_file()}
    aggregate = AsyncMock()
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    with pytest.raises(ConfigError, match="recovery artifacts"):
        await collection.RolloutAggregationHelper().run_from_config(
            collection.RolloutAggregationConfig(
                input_glob=str(source), output_jsonl_fpath=str(destination), disable_health_check=True
            )
        )
    assert {path.name: path.read_bytes() for path in source.parent.iterdir() if path.is_file()} == before
    aggregate.assert_not_called()
    if companion == "all":
        assert RolloutStore.read(target).selected("success")[0]["response"] == {"id": "keep-me"}


@pytest.mark.parametrize("alias", [False, True])
async def test_aggregation_can_replace_a_plain_projection_without_recovery_history(run, monkeypatch, alias):
    from unittest.mock import AsyncMock

    import nemo_gym.rollouts.rollout_collection as collection
    import nemo_gym.rollouts.rollout_health as health

    source, _, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        result = save(run, history, rows[0], reward=1.0)
    target = source.with_name("combined.jsonl")
    target.write_bytes(orjson.dumps(result | {"reward": 0.0}) + b"\n")
    target.chmod(0o640)
    destination = target
    if alias:
        destination = target.with_name("alias.jsonl")
        destination.symlink_to(target)
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    config = collection.RolloutAggregationConfig(
        input_glob=str(source), output_jsonl_fpath=str(destination), disable_health_check=True
    )
    for _ in range(2):
        [indexed] = health._index_jsonl([destination])
        await collection.RolloutAggregationHelper().run_from_config(config)
        assert list(read_records(target)) == [result]
        assert target.stat().st_mode & 0o777 == 0o640
        assert destination.is_symlink() == alias
        assert health._read_record(indexed) == ({}, "rollout file was replaced after indexing")
        assert coverage_path_for(destination.resolve()).exists()  # A reporting snapshot is not recovery history.


@pytest.mark.parametrize("failure", ["serialization", "publication"])
async def test_failed_merge_keeps_the_original_projection(run, monkeypatch, failure):
    from pathlib import Path
    from unittest.mock import AsyncMock

    import nemo_gym.rollouts.rollout_collection as collection

    source, _, rows = run
    with writer(run) as history:
        for row in rows[:2]:
            history.record_dispatch(row)
            save(run, history, row, reward=1.0)
    target = source.with_name("combined.jsonl")
    target.write_bytes(b'{"old": true}\n')
    before = {path.name: path.read_bytes() for path in source.parent.iterdir()}
    dumps = orjson.dumps
    replace = Path.replace

    def serialize(row, *args, **kwargs):
        assert target.read_bytes() == before[target.name]
        if row["_ng_task_index"] == 1 and failure == "serialization":
            raise TypeError("interrupted serialization")
        return dumps(row, *args, **kwargs)

    def publish(path, destination):
        if destination == target:
            assert target.read_bytes() == before[target.name]
            raise OSError("interrupted publication")
        return replace(path, destination)

    monkeypatch.setattr(collection.orjson, "dumps", serialize)
    if failure == "publication":
        monkeypatch.setattr(Path, "replace", publish)
    aggregate = AsyncMock()
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    with pytest.raises((TypeError, OSError), match="interrupted"):
        await collection.RolloutAggregationHelper().run_from_config(
            collection.RolloutAggregationConfig(
                input_glob=str(source), output_jsonl_fpath=str(target), disable_health_check=True
            )
        )
    after = {path.name: path.read_bytes() for path in source.parent.iterdir()}
    if failure == "publication":
        # The shard list is written before the merged rows take their place. They never did, so it names
        # contents that are not there, and a recheck refuses rather than lend the shards to the old rows.
        sources = orjson.loads(after.pop("combined_sources.json"))
        assert sources["merged_sha256"] != hashlib.sha256(target.read_bytes()).hexdigest()
    assert after == before
    aggregate.assert_not_called()


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("count_failures_as_zero", [False, True])
@pytest.mark.parametrize("merge_shards", [False, True])
@pytest.mark.parametrize("failure_class", ["agent_run_error", "judge_failed"])
async def test_offline_aggregation_uses_newest_attempt_and_full_inventory(
    run, monkeypatch, masked, count_failures_as_zero, merge_shards, failure_class
):
    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.rollouts.rollout_collection import (
        RolloutAggregationConfig,
        RolloutAggregationHelper,
        RolloutCollectionHelper,
    )
    from nemo_gym.rollouts.rollout_records import coverage_path_for

    output, _, rows = run
    retry = dict(rows[0], _ng_attempt_index=1)
    with writer(run) as history:
        history.record_dispatch(rows[0])
        history.record_dispatch(retry)
        save(run, history, retry | {"mask_sample": masked}, reward=0.0)
        save(run, history, rows[0] | {"mask_sample": not masked}, reward=1.0)
        history.record_dispatch(rows[1])
        save(run, history, rows[1] | {"mask_sample": True, "failure_kind": failure_class}, failure=failure_class)
        history.record_omission(rows[2], "No cached deliverable")
        history.record_dispatch(rows[3])
        save(run, history, rows[3] | {"mask_sample": True}, failure=failure_class)
        # The newer unknown attempt must fence the old, explicitly countable failure.
        history.record_dispatch(rows[3] | {"_ng_attempt_index": 1})  # Row 4 was never dispatched.
    original_failures = failures_path_for(output).read_bytes()

    scored = []

    async def aggregate(self, results, rows, path, *, raise_on_error=True, export=True, timeout_s=None):
        scored.extend(results)
        return None

    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    exported = []
    monkeypatch.setattr(collection, "get_exporters", lambda: True)
    monkeypatch.setattr(collection, "export_metrics", exported.append)
    recorded = []
    monkeypatch.setattr(collection, "record_run_summary", lambda summary, run_id: recorded.append((summary, run_id)))
    merged = output.with_name("merged.jsonl")
    await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(output.with_name("rollouts*.jsonl")),
            output_jsonl_fpath=str(merged),
            merge_shards=merge_shards,
            health_check_workers=1,
            count_failure_classes_as_zero=[failure_class] if count_failures_as_zero else [],
        )
    )
    assert [row["_ng_task_index"] for row in scored] == ([0, 1] if count_failures_as_zero else [0])
    assert all(row["reward"] == 0.0 for row in scored)
    if count_failures_as_zero:
        assert scored[1]["mask_sample"] is False and "failure_kind" not in scored[1]
    assert failures_path_for(output).read_bytes() == original_failures
    if merge_shards:
        assert [row["reward"] for row in read_records(merged)] == [0.0]
    report = orjson.loads(
        coverage_path_for(merged if merge_shards else merged.with_stem("merged_aggregate")).read_bytes()
    )
    assert (report["expected"], report["successful"], report["missing"], report["not_started"]) == (5, 1, 1, 1)
    assert (report["measured"], report["masked"], report["failed"], report["intentionally_omitted"]) == (
        int(not masked),
        int(masked),
        1,
        1,
    )
    assert report["scored"] == 1 + int(count_failures_as_zero)
    assert report["failures_counted_as_zero"] == int(count_failures_as_zero)
    assert (
        sum(
            report[key]
            for key in ("measured", "masked", "unscored", "failed", "intentionally_omitted", "not_started", "missing")
        )
        == 5
    )
    assert exported[-1] == {
        "coverage/expected": 5,
        "coverage/scored": report["scored"],
        "coverage/missing": 1,
        "coverage/not_scored": 5 - report["scored"],
        f"coverage/failed/{failure_class}": 1,
        "coverage/failed/skipped": 0,
        "retries/attempts": 2,
        "retries/rollouts_retried": 0,
        "retries/at_cap": 0,
        "retries/max_attempts": 3,
        "coverage/known": 1,
        "coverage/measured": int(not masked),
        "coverage/masked": int(masked),
        "coverage/unscored": 0,
        "coverage/failed": 1,
        "coverage/failed_masked": 1,
        "coverage/omitted": 1,
        "coverage/not_started": 1,
        "coverage/missing_outcomes": 1,
        # Not started, missing, and the retryable agent failure; a judge failure is left to recovery, so not open.
        "coverage/open": 2 + int(failure_class == "agent_run_error"),
        "coverage/failure_budget_exhausted": 0,
    }
    # One shard with attempt history: its summary goes to OTel under that shard's run id.
    run_id = RunManifest.model_validate_json(manifest_path_for(output).read_bytes()).run_id
    assert recorded == [(exported[-1], run_id)]
    assert report["coverage_known"] and not report["complete"]
    assert len(list(read_records(output))) == 2  # Aggregating does not rewrite history.
    health = orjson.loads((merged.parent / "quality_summary.json").read_bytes())["run"]
    assert health["issues"]["rollout_duplicate_identity"] == 0
    assert health["artifacts"]["records"] == 1  # Same selected success as the score; not both attempts.


@pytest.mark.parametrize("newer_failure", [False, True])
@pytest.mark.parametrize("merge_shards", [False, True])
async def test_health_excludes_late_success_from_superseded_attempt(run, monkeypatch, newer_failure, merge_shards):
    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.rollouts.rollout_health import run_health_checks

    output, _, rows = run
    retry = rows[0] | {"_ng_attempt_index": 1}
    with writer(run) as history:
        history.record_dispatch(rows[0])
        history.record_dispatch(retry)
        if newer_failure:
            save(run, history, retry, failure="judge_failed")
        save(run, history, rows[0], reward=1.0)  # Late result, accepted but not selected by the store.
    scored = []

    async def aggregate(self, results, rows, path, *, raise_on_error=True, export=True, timeout_s=None):
        scored.extend(results)

    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", list)
    target = output.parent / "aggregate" / "rollouts.jsonl"
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output), output_jsonl_fpath=str(target), merge_shards=merge_shards, health_check_workers=1
        )
    )
    assert scored == []
    automatic = orjson.loads((target.parent / "quality_summary.json").read_bytes())["run"]
    standalone = run_health_checks(output, workers=1, output_dir=output.parent / "standalone").summary["run"]
    assert (automatic["artifacts"]["records"], standalone["artifacts"]["records"]) == (0, 0)


@pytest.mark.parametrize("masked", [False, True])
async def test_legacy_aggregation_cannot_claim_complete_without_inventory(tmp_path, monkeypatch, capsys, masked):
    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.rollouts.rollout_records import coverage_path_for

    output = tmp_path / "legacy.jsonl"
    output.write_bytes(
        orjson.dumps({"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0, "mask_sample": masked}) + b"\n"
    )

    async def aggregate(*args, raise_on_error=True, export=True, timeout_s=None):
        return None

    exported = []
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", lambda: True)
    monkeypatch.setattr(collection, "export_metrics", exported.append)
    merged = tmp_path / "merged.jsonl"
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output), output_jsonl_fpath=str(merged), disable_health_check=True
        )
    )
    report = orjson.loads(coverage_path_for(merged).read_bytes())
    assert report["expected"] is None and report["missing"] is None and report["not_started"] is None
    assert (report["measured"], report["masked"]) == (int(not masked), int(masked))
    assert not report["coverage_known"] and not report["complete"]
    assert exported == [
        {
            "coverage/scored": 1,
            "coverage/known": 0,
            "retries/attempts": 0,
            "retries/rollouts_retried": 0,
            "retries/at_cap": 0,
            "retries/max_attempts": 3,
            "coverage/measured": int(not masked),
            "coverage/masked": int(masked),
            "coverage/unscored": 0,
        }
    ]
    assert "scores may be partial" in capsys.readouterr().out


@pytest.mark.parametrize("tracker", [False, True])
async def test_aggregation_records_the_run_summary_for_otel_with_or_without_a_tracker(tmp_path, monkeypatch, tracker):
    import nemo_gym.rollouts.rollout_collection as collection

    output = tmp_path / "legacy.jsonl"
    output.write_bytes(orjson.dumps({"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0}) + b"\n")

    async def aggregate(*args, raise_on_error=True, export=True, timeout_s=None):
        return None

    exported, recorded = [], []
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", lambda: tracker)
    monkeypatch.setattr(collection, "is_metrics_exporter_active", lambda: True)
    monkeypatch.setattr(collection, "export_metrics", exported.append)
    monkeypatch.setattr(collection, "record_run_summary", lambda summary, run_id: recorded.append((summary, run_id)))
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output), output_jsonl_fpath=str(tmp_path / "merged.jsonl"), disable_health_check=True
        )
    )
    assert len(recorded) == 1
    summary, run_id = recorded[0]
    assert run_id is None  # No shard history to take a run id from; the job's resource attribute identifies it.
    assert (summary["coverage/scored"], summary["coverage/known"], summary["retries/attempts"]) == (1, 0, 0)
    assert exported == ([summary] if tracker else [])


async def test_aggregating_shards_without_attempt_history_adds_up_their_transport_resends(tmp_path, monkeypatch):
    import nemo_gym.rollouts.rollout_collection as collection

    output = tmp_path / "merged-earlier.jsonl"
    output.write_bytes(
        orjson.dumps({"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0, "_ng_transport_resends": 2})
        + b"\n"
        # A row from a Gym version that did not record resends adds nothing.
        + orjson.dumps({"_ng_task_index": 1, "_ng_rollout_index": 0, "reward": 1.0})
        + b"\n"
    )
    collection.failures_path_for(output).write_bytes(
        orjson.dumps(
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 0,
                "_ng_failure_class": "agent_run_error",
                "_ng_transport_resends": 4,
            }
        )
        + b"\n"
    )

    async def aggregate(*args, raise_on_error=True, export=True, timeout_s=None):
        return None

    recorded = []
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", lambda: False)
    monkeypatch.setattr(collection, "is_metrics_exporter_active", lambda: True)
    monkeypatch.setattr(collection, "record_run_summary", lambda summary, run_id: recorded.append(summary))
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output), output_jsonl_fpath=str(tmp_path / "merged.jsonl"), disable_health_check=True
        )
    )
    [summary] = recorded
    assert (summary["transport/resends"], summary["transport/attempts_counted"]) == (6, 2)


@pytest.mark.parametrize("second_count", [5, None])
@pytest.mark.parametrize("layout", ["one merged file", "two shards without run ids"])
async def test_aggregation_keeps_the_transport_resends_of_runs_with_the_same_indices_apart(
    tmp_path, monkeypatch, layout, second_count
):
    import nemo_gym.rollouts.rollout_collection as collection

    # Two runs on one environment server, each numbering its tasks from 0.
    first = {"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0, "_ng_transport_resends": 3}
    second = {"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 0.0}
    if second_count is not None:
        second["_ng_transport_resends"] = second_count
    if layout == "one merged file":
        inputs = tmp_path / "merged-earlier.jsonl"
        inputs.write_bytes(
            orjson.dumps(first | {"_ng_run_id": "run-a"})
            + b"\n"
            + orjson.dumps(second | {"_ng_run_id": "run-b"})
            + b"\n"
        )
        input_glob = str(inputs)
    else:
        (tmp_path / "shard-a.jsonl").write_bytes(orjson.dumps(first) + b"\n")
        (tmp_path / "shard-b.jsonl").write_bytes(orjson.dumps(second) + b"\n")
        input_glob = str(tmp_path / "shard-*.jsonl")

    async def aggregate(*args, raise_on_error=True, export=True, timeout_s=None):
        return None

    recorded = []
    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", lambda: False)
    monkeypatch.setattr(collection, "is_metrics_exporter_active", lambda: True)
    monkeypatch.setattr(collection, "record_run_summary", lambda summary, run_id: recorded.append(summary))
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=input_glob, output_jsonl_fpath=str(tmp_path / "out" / "merged.jsonl"), disable_health_check=True
        )
    )
    [summary] = recorded
    expected = (8, 2) if second_count is not None else (3, 1)
    assert (summary["transport/resends"], summary["transport/attempts_counted"]) == expected


@pytest.mark.parametrize("merge_shards", [False, True])
async def test_legacy_repeated_explicit_ids_remain_aggregatable(tmp_path, monkeypatch, merge_shards):
    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.rollouts.rollout_health import run_health_checks

    output = tmp_path / "legacy.jsonl"
    rows = [
        {
            "_ng_task_index": 0,
            "_ng_rollout_index": index,
            "_ng_rollout_id": "old-explicit-id",
            "agent_ref": {"name": "agent"},
        }
        for index in range(2)
    ]
    records = [row | {"reward": float(index), "response": {}} for index, row in enumerate(rows)]
    output.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in records))
    inventory = materialized_path_for(output)
    inventory.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
    original = output.read_bytes(), inventory.read_bytes()
    scored = []

    async def aggregate(self, results, rows, path, *, raise_on_error=True, export=True, timeout_s=None):
        scored.extend(results)

    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", list)
    target = tmp_path / "aggregate" / "rollouts.jsonl"
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output), output_jsonl_fpath=str(target), merge_shards=merge_shards, health_check_workers=1
        )
    )
    assert scored == records
    coverage = orjson.loads(
        coverage_path_for(target if merge_shards else target.with_stem(target.stem + "_aggregate")).read_bytes()
    )
    assert coverage["successful"] == 2 and not coverage["coverage_known"]
    assert coverage["expected"] is None
    automatic = orjson.loads((target.parent / "quality_summary.json").read_bytes())["run"]
    standalone = run_health_checks(output, workers=1, output_dir=tmp_path / "health").summary["run"]
    assert automatic == standalone
    assert automatic["artifacts"]["records"] == 2
    assert (output.read_bytes(), inventory.read_bytes()) == original
    assert not manifest_path_for(output).exists() and not journal_path_for(output).exists()


@pytest.mark.parametrize("mixed_legacy", [False, True])
async def test_aggregation_reports_journal_failure_classes(run, monkeypatch, capsys, mixed_legacy):
    import nemo_gym.rollouts.rollout_collection as collection

    output, _, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        save(run, history, rows[0], reward=1.0)
        history.record_dispatch(rows[1])
        save(run, history, rows[1], failure="judge_failed")
    if mixed_legacy:
        output.with_name("rollouts_legacy.jsonl").write_bytes(
            orjson.dumps(rows[0] | {"reward": 0, "response": {}}) + b"\n"
        )

    async def aggregate(*args, raise_on_error=True, export=True, timeout_s=None):
        return None

    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", list)
    await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(output.with_name("rollouts*.jsonl")),
            output_jsonl_fpath=str(output.with_name("merged.jsonl")),
            disable_health_check=True,
        )
    )
    assert "1 judge_failed" in capsys.readouterr().out


@pytest.mark.parametrize("versioned", [False, True])
def test_saved_failure_contract_round_trip(run, versioned):
    from nemo_gym.rollouts.rollout_records import logical_rollout_id

    output, manifest, rows = run
    failure = {
        "episode_id": {"rollout_id": logical_rollout_id(rows[0]), "attempt": 0},
        "run_id": manifest.run_id,
        "source": "environment",
        "delivery": "delivered",
        "failure": {"failure_reason": "Judge unavailable", "terminal": False, "failure_kind": "judge_failed"},
    }
    if versioned:
        failure["schema_version"] = 1
    row = rows[0] | {"_ng_failure_record": failure}
    with writer(run) as history:
        history.record_dispatch(row)
        saved = save(run, history, row, failure="judge_failed")
    assert RolloutRecords.load(
        output, RunManifest.model_validate_json(manifest_path_for(output).read_bytes())
    ).selected("failure") == [saved]


@pytest.mark.parametrize("import_legacy", [False, True])
@pytest.mark.parametrize(
    "invalid",
    [
        {"schema_version": 99},
        {"future_field": "unsupported"},
        {"failure": {"message": "Judge unavailable", "terminal": False, "failure_kind": "judge_failed"}},
    ],
)
def test_resume_rejects_incompatible_saved_failure_contract(run, invalid, import_legacy):
    from nemo_gym.rollouts.rollout_records import logical_rollout_id

    output, manifest, rows = run
    with writer(run) as history:
        history.record_dispatch(rows[0])
        saved = save(run, history, rows[0], failure="judge_failed")
    saved["_ng_failure_record"] = {
        "schema_version": 1,
        "episode_id": {"rollout_id": logical_rollout_id(rows[0]), "attempt": 0},
        "run_id": manifest.run_id,
        "source": "environment",
        "delivery": "delivered",
        "failure": {"failure_reason": "Judge unavailable", "terminal": False, "failure_kind": "judge_failed"},
    } | invalid
    sidecar = failures_path_for(output)
    sidecar.write_bytes(orjson.dumps(saved) + b"\n")
    before = sidecar.read_bytes()
    with pytest.raises(ConfigError, match="Invalid saved failure record"):
        RolloutRecords.load(output, manifest, import_legacy=import_legacy)
    assert sidecar.read_bytes() == before
