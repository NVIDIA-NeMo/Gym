# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""score.py on whole runs: the attempts it reads from a run's store, sidecar and merged files."""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import orjson
import pytest
from aiohttp import ClientResponseError

from benchmarks.rsi_bench import score as score_module
from benchmarks.rsi_bench.score import classify, read_anchors, read_rows, score
from nemo_gym.rollouts import rollout_collection as collection
from nemo_gym.rollouts.rollout_collection import (
    RolloutAggregationConfig,
    RolloutAggregationHelper,
    RolloutCollectionHelper,
    _agent_request_failure_row,
    _collected_outcome,
    _CompletedRollout,
    _episode_record,
    _failure_diagnostics,
)
from nemo_gym.rollouts.rollout_recovery import RunManifest
from nemo_gym.rollouts.rollout_store import RolloutStore
from nemo_gym.utils.path_utils import failures_path_for
from tests.unit_tests.benchmarks.test_rsi_bench_score import TASK_ID, row, write_task


def test_a_collector_side_run_failure_makes_its_own_task_na(tmp_path, monkeypatch):
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    # Harbor materialized rows: the task identity is `task_id`, the record's `_ng_task_id` comes from the reply.
    rows = [
        {
            "task_id": TASK_ID,
            "task_input": {},
            "_ng_task_index": 0,
            "_ng_rollout_index": i,
            "agent_ref": {"name": "agent"},
        }
        for i in range(3)
    ]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    prepare = Mock(
        side_effect=lambda: (
            rows,
            RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}}),
        )
    )
    output = tmp_path / "run" / "rollouts.jsonl"
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        pending = store.pending()
        store.record_dispatches(pending)
        for row in pending[:2]:
            result = _episode_record(
                {"task_id": TASK_ID, "result": {"reward": 0.5, "verifier_rewards": {"reward": 0.5, "invalid": 0.0}}}
            )
            store.record_outcome(row | result)
        # The third /run came back as a gateway 502: the collector builds the sidecar row itself.
        error = ClientResponseError(Mock(real_url="http://env/run"), (), status=502, message="Bad Gateway")
        failure = _agent_request_failure_row(error, 502)
        completed = _CompletedRollout(
            row=pending[2], result=failure, rollout_latency_ms=None, diagnostics=_failure_diagnostics(failure)
        )
        record = _collected_outcome(completed, failure).record
        record["_ng_run_id"] = store.manifest.run_id
        store.record_outcome(record)
    assert len(failures_path_for(output).read_text().splitlines()) == 1

    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score", str(output), "--entry-dir", str(entry), "--json", str(out)])
    score_module.main()
    result = json.loads(out.read_text())
    assert set(result["tasks"]) == {"t"}, result["tasks"]
    task = result["tasks"]["t"]
    assert task["n_attempts"] == 3, task
    assert task["normalized_mean"] is None and task["na_reason"], task


def test_a_masked_attempt_with_an_unfinished_rerun_keeps_the_task_na(tmp_path, monkeypatch):
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    rows = [
        {"_ng_task_index": 0, "_ng_rollout_index": i, "_ng_task_id": TASK_ID, "agent_ref": {"name": "agent"}}
        for i in range(2)
    ]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    prepare = Mock(
        side_effect=lambda: (
            rows,
            RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}}),
        )
    )
    output = tmp_path / "run" / "rollouts.jsonl"
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        first, second = store.pending()
        store.record_dispatches([first, second])
        store.record_outcome(first | {"reward": 0.5, "verifier_rewards": {"reward": 0.5, "invalid": 0.0}})
        # The verifier sandbox was lost: the harbor server masks the sample (an infrastructure kind).
        store.record_outcome(second | {"reward": 0.0, "mask_sample": True, "failure_kind": "provider_unavailable"})
        assert store.masked_retryable(second)
        (rerun,) = store.pending()
        # A resume reserves the rerun, then the job ends (time limit) before it has an outcome.
        store.record_dispatch(rerun)
    assert RolloutStore.read(output).disposition(rerun) == "unknown"

    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score", str(output), "--entry-dir", str(entry), "--json", str(out)])
    score_module.main()
    task = json.loads(out.read_text())["tasks"]["t"]
    # The masked attempt is the latest outcome this rollout has: an infra attempt, so the task stays N/A.
    assert task["normalized_mean"] is None and task["na_reason"], task


@pytest.mark.parametrize(
    "payload",
    [
        {"reward": None, "invalid": False, "infrastructure_failure": True},
        {"reward": None, "invalid": False},
    ],
    ids=["infra-flag-true", "invalid-false-null-reward"],
)
def test_a_null_reward_file_with_json_booleans_is_infra(tmp_path, payload):
    logs = tmp_path / "verifier"
    logs.mkdir()
    (logs / "reward.json").write_text(json.dumps(payload))
    # Harbor's parser drops such a file (its own tests check that), so score.py reads it itself.
    stored = {"_ng_task_id": TASK_ID, "reward": 0.0, "verifier_logs_dir": str(logs.resolve())}
    # infrastructure_failure true is infra (rule 1), and invalid false with no reward is infra (rule 3).
    assert classify(stored) == ("infra", None)


async def merged_run(tmp_path, monkeypatch, *, third_fails: bool) -> tuple[Path, Path]:
    """One shard run merged by `gym eval aggregate`, as (shard, merged): 3 rollouts of task t, two scored 0.5 and the
    third scored 0.5 too, or failed (an episode timeout, in the shard's failures sidecar)."""
    rows = [
        {"_ng_task_index": 0, "_ng_rollout_index": i, "_ng_task_id": TASK_ID, "agent_ref": {"name": "agent"}}
        for i in range(3)
    ]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    prepare = Mock(
        side_effect=lambda: (
            rows,
            RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}}),
        )
    )
    shard = tmp_path / "shard0" / "rollouts.jsonl"
    with RolloutStore.start_or_resume(shard, prepare, resume=False) as store:
        pending = store.pending()
        store.record_dispatches(pending)
        for row in pending[: 2 if third_fails else 3]:
            store.record_outcome(row | {"reward": 0.5, "verifier_rewards": {"reward": 0.5, "invalid": 0.0}})
        if third_fails:
            failure = _episode_record(
                {
                    "task_id": TASK_ID,
                    "failure": {
                        "failure_kind": "environment_episode_failed",
                        "failure_reason": "Episode timed out",
                        "terminal": True,
                        "stage": "agent",
                    },
                }
            )
            store.record_outcome(pending[2] | failure)
    assert len(failures_path_for(shard).read_text().splitlines()) == int(third_fails)

    # `gym eval aggregate +input_glob=<shards> +output_jsonl_fpath=<merged>` (merge_shards defaults to true).
    monkeypatch.setattr(RolloutCollectionHelper, "_call_aggregate_metrics", AsyncMock(return_value=None))
    monkeypatch.setattr(collection, "_environment_servers_by_agent", lambda _config: {})
    monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda self: Mock(global_config_dict={}))
    merged = tmp_path / "merged" / "rollouts.jsonl"
    await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(input_glob=str(shard), output_jsonl_fpath=str(merged), disable_health_check=True)
    )
    assert merged.exists() and not failures_path_for(merged).exists()
    return shard, merged


async def test_a_merged_aggregate_file_keeps_a_failed_rollouts_task_na(tmp_path, monkeypatch):
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    _, merged = await merged_run(tmp_path, monkeypatch, third_fails=True)

    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score", str(merged), "--entry-dir", str(entry), "--json", str(out)])
    score_module.main()
    task = json.loads(Path(out).read_text())["tasks"]["t"]
    assert task["normalized_mean"] is None and task["na_reason"], task


async def test_a_shard_changed_since_its_merge_stops_the_score(tmp_path, monkeypatch):
    """A merged file is scored from its shards, so a shard rewritten after the merge (each 0.5 made 0.9, the same
    length) would score 90 where the merged rows say 50. The sizes and hashes the merge recorded refuse it."""
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    shard, merged = await merged_run(tmp_path, monkeypatch, third_fails=False)
    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score", str(merged), "--entry-dir", str(entry), "--json", str(out)])
    score_module.main()
    assert json.loads(out.read_text())["tasks"]["t"]["normalized_mean"] == 50.0

    shard.write_bytes(shard.read_bytes().replace(b"0.5", b"0.9"))
    with pytest.raises(ValueError, match="changed since"):
        score_module.main()


@pytest.mark.parametrize("separator", [" ", " ", "\u0085"], ids=["U+2028", "U+2029", "U+0085"])
def test_a_manifest_less_file_with_a_unicode_line_separator_inside_a_row_reads_every_row(tmp_path, separator):
    rows = [
        row("t", 0.5, response={"output_text": f"first line{separator}second line"}),
        row("t", 0.25),
    ]
    path = tmp_path / "rollouts.jsonl"  # e.g. a `gym eval aggregate` merged file: no run manifest beside it
    path.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    assert read_rows(path) == rows


def _start(tmp_path, n):
    rows = [
        {"_ng_task_index": 0, "_ng_rollout_index": i, "_ng_task_id": TASK_ID, "agent_ref": {"name": "agent"}}
        for i in range(n)
    ]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    prepare = Mock(
        side_effect=lambda: (
            rows,
            RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}}),
        )
    )
    output = tmp_path / "run" / "rollouts.jsonl"
    return output, RolloutStore.start_or_resume(output, prepare, resume=False)


GOOD = {"reward": 0.5, "verifier_rewards": {"reward": 0.5, "invalid": 0.0}}


def test_a_symlinked_run_keeps_a_failed_rollouts_task_na(tmp_path):
    """score.py given a file symlink to a managed run's rollouts.jsonl."""
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    output, store = _start(tmp_path, 2)
    with store:
        first, second = store.pending()
        store.record_dispatches([first, second])
        store.record_outcome(first | GOOD)
        failure = _episode_record(
            {
                "task_id": TASK_ID,
                "failure": {
                    "failure_kind": "environment_episode_failed",
                    "failure_reason": "Episode timed out",
                    "terminal": True,
                    "stage": "agent",
                },
            }
        )
        store.record_outcome(second | failure)
    link = tmp_path / "latest.jsonl"
    link.symlink_to(output)
    anchors = read_anchors(entry)

    # Control: the real path counts both rollouts, the failed one as infra.
    direct = score(read_rows(output), anchors)["tasks"]["t"]
    assert direct["n_attempts"] == 2 and direct["normalized_mean"] is None, direct

    # The same run through the symlink must score the same.
    via_link = score(read_rows(link), anchors)["tasks"]["t"]
    assert via_link == direct, via_link


def test_a_symlinked_run_counts_a_masked_attempt_once_as_its_rerun(tmp_path):
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    output, store = _start(tmp_path, 2)
    with store:
        first, second = store.pending()
        store.record_dispatches([first, second])
        store.record_outcome(first | GOOD)
        store.record_outcome(second | {"reward": 0.0, "mask_sample": True, "failure_kind": "provider_unavailable"})
        assert store.masked_retryable(second)
        (rerun,) = store.pending()
        store.record_dispatch(rerun)
        store.record_outcome(rerun | GOOD)
    link = tmp_path / "latest.jsonl"
    link.symlink_to(output)
    anchors = read_anchors(entry)

    # Control: the real path scores 2 attempts, the masked one replaced by its rerun.
    direct = score(read_rows(output), anchors)["tasks"]["t"]
    assert direct["n_attempts"] == 2 and direct["normalized_mean"] == 50.0, direct

    via_link = score(read_rows(link), anchors)["tasks"]["t"]
    assert via_link == direct, via_link
