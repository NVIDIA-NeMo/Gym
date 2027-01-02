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
"""Exports of a resumed or repaired run take the rows its Store selected. Every run here is saved by a real Store."""

import json
from pathlib import Path
from typing import Any

import orjson
import pytest

from nemo_gym.artifacts.rollout_rows import read_exported_rollouts
from nemo_gym.config.config_types import ConfigError
from nemo_gym.rollouts.rollout_records import logical_rollout_id, rejudge_predecessor_id
from nemo_gym.rollouts.rollout_recovery import RunManifest, manifest_path_for
from nemo_gym.rollouts.rollout_store import RolloutStore
from nemo_gym.trajectory.atif_export import ExportAtifConfig, export_rollouts_to_atif
from nemo_gym.utils.path_utils import failures_path_for, materialized_path_for
from tests.unit_tests.trajectory.test_atif_export import _assistant_message, _canonical_rollout


JUDGE_CALL = {"model_call_id": "judge-call", "response_metadata": {"status_code": 503}}
# What happened to the first of the run's two rollouts, and the rewards of the rows an export takes. Its first row has
# reward 0.0 and its new row 1.0; the other rollout has 0.5.
HISTORIES = {
    "ran once": [0.0, 0.5],
    "ran again": [0.5, 1.0],
    "judged again": [0.5, 1.0],
    "ran again and failed": [0.5],
    "ran again and was interrupted": [0.5],
}


def result(reward: float, answer: str, **fields: Any) -> dict[str, Any]:
    """What a rollout's row holds beside its identity: a trajectory that ends with ``answer``, and its reward."""
    trajectory = _canonical_rollout()["ng_trajectory"]
    for messages in (trajectory["invocations"][0]["conversation"], trajectory["turns"][-1]["answer"]):
        messages[-1] = _assistant_message("message-1", answer)
    return {"reward": reward, "ng_trajectory": trajectory, **fields}


def save_run(directory: Path, history: str, *, rollout_ids: tuple[str, str] | None = None) -> Path:
    """Save a run of two rollouts; ``history`` names what happened to the first one. Returns its rollouts file."""
    rows = [{"_ng_task_index": task, "_ng_rollout_index": 0, "agent_ref": {"name": "agent"}} for task in range(2)]
    for row, rollout_id in zip(rows, rollout_ids or ()):
        row["_ng_rollout_id"] = rollout_id
    source = directory / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))

    def prepare() -> tuple[list[dict], RunManifest]:
        return rows, RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}})

    if history == "judged again":
        response = {"id": "r", "object": "response", "status": "completed", "output": [_assistant_message("m", "42")]}
        first = result(0.0, "first", mask_sample=True, failure_kind="judge_failed", response=response)
        first["ng_trajectory"]["model_calls"].append(JUDGE_CALL)
        first["ng_trajectory"]["verifier_invocations"] = [
            {"invocation_id": "verify-1", "status": "failed", "model_calls": [{"model_call_id": "judge-call"}]}
        ]
    else:
        first = result(0.0, "first", mask_sample=True, failure_kind="session_lost")
    output = directory / "rollouts.jsonl"
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        pending = store.pending(3)
        store.record_dispatches(pending)
        saved = pending[0] | first
        store.record_outcome(saved)
        store.record_outcome(pending[1] | result(0.5, "other"))
    if history == "judged again":
        judge_again(output, saved)
    elif history != "ran once":
        with RolloutStore.start_or_resume(output, prepare, resume=True) as store:
            [again] = store.pending(3)
            store.record_dispatch(again)
            if history == "ran again":
                store.record_outcome(again | result(1.0, "second"))
            elif history == "ran again and failed":
                store.record_outcome(again | {"_ng_failure_class": "agent_run_error"})
    return output


def judge_again(output: Path, saved: dict[str, Any]) -> None:
    with RolloutStore.open_for_rejudgment(output) as store:
        admitted = store.admit_rejudgment(saved)
        graded = {name: value for name, value in saved.items() if name not in ("mask_sample", "failure_kind")} | {
            "reward": 1.0,
            "ng_verifier_invocations": [{"invocation_id": "verify-2", "status": "completed"}],
            "_ng_rejudged_failure_id": rejudge_predecessor_id(saved),
            "_ng_rejudge_operation_id": admitted.operation_id,
            "_ng_rejudge_admitted_at": admitted.admitted_at,
        }
        assert store.record_rejudgment(saved, graded)
        store.close_rejudgment(logical_rollout_id(saved), admitted.operation_id)


def saved_rows(output: Path) -> list[dict[str, Any]]:
    return [orjson.loads(line) for line in output.read_bytes().splitlines()]


def by_rollout(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {logical_rollout_id(row): row for row in rows}


@pytest.mark.parametrize("rollout_ids", [None, ("run.a", "run.b")], ids=["indices", "explicit-ids"])
@pytest.mark.parametrize(("history", "rewards"), HISTORIES.items())
def test_tracking_exports_take_the_rows_the_store_selected(tmp_path, history, rewards, rollout_ids):
    output = save_run(tmp_path, history, rollout_ids=rollout_ids)

    exported = read_exported_rollouts(output, lambda row: row)

    assert [row["reward"] for row in exported] == rewards
    assert by_rollout(exported) == by_rollout(RolloutStore.read(output).selected("success"))
    # The rows keep the order of the file, so a run without superseded rows is exported as it is.
    assert exported == [row for row in saved_rows(output) if row in exported]


@pytest.mark.parametrize("profile", ["strict", "diagnostic"])
@pytest.mark.parametrize(("history", "rewards"), HISTORIES.items())
def test_atif_exports_one_trajectory_for_each_selected_row(tmp_path, history, rewards, profile):
    output = save_run(tmp_path, history)
    answers = {0.0: "first", 0.5: "other", 1.0: "first" if history == "judged again" else "second"}

    exported = export_rollouts_to_atif(
        ExportAtifConfig(
            rollouts_jsonl_fpath=output,
            output_dirpath=tmp_path / "atif",
            session_id="s",
            agent_version="1",
            profile=profile,
        )
    )

    entries = [json.loads(line) for line in exported.manifest_fpath.read_text().splitlines()]
    texts = [(exported.output_dirpath / entry["trajectory_path"]).read_text() for entry in entries]
    assert [json.loads(text)["steps"][-1]["message"] for text in texts] == [
        [{"type": "text", "text": answers[reward]}] if profile == "strict" else answers[reward] for reward in rewards
    ]
    assert exported.trajectory_count == len(rewards)
    assert len(list(exported.output_dirpath.glob("*-0.json"))) == len(rewards)
    # The row that a new judgment superseded names the failed judge call; the row that took its place does not.
    assert not any("judge-call" in text for text in texts)


def test_a_run_from_before_manifests_keeps_its_imported_row_and_drops_a_superseded_new_one(tmp_path):
    rows = [{"_ng_task_index": task, "_ng_rollout_index": 0} for task in range(2)]
    output = tmp_path / "rollouts.jsonl"
    # Such a run numbered no attempts. To the Store, the failed tries make the result of task 0 its attempt 1.
    imported = rows[0] | {"reward": 0.5}
    for path, saved in (
        (materialized_path_for(output), rows),
        (failures_path_for(output), [row | {"_ng_failure_class": "agent_run_error"} for row in rows]),
        (output, [imported]),
    ):
        path.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in saved))
    # Task 1 runs again after the import: its attempt 1 is masked, and its attempt 2 fails.
    for outcome in (
        {"reward": 0.0, "mask_sample": True, "failure_kind": "session_lost"},
        {"_ng_failure_class": "agent_run_error"},
    ):
        with RolloutStore.start_or_resume(output, lambda: (rows, None), resume=True, allow_unsafe=True) as store:
            [again] = store.pending(3)
            store.record_dispatch(again)
            store.record_outcome(again | outcome)
    assert [row["reward"] for row in saved_rows(output)] == [0.5, 0.0]

    assert read_exported_rollouts(output, lambda row: row) == [imported]


def test_a_link_to_the_rollouts_file_has_the_selection_of_its_run(tmp_path):
    output = save_run(tmp_path, "ran again")
    link = tmp_path / "latest.jsonl"
    link.symlink_to(output)

    assert [row["reward"] for row in read_exported_rollouts(link, lambda row: row)] == HISTORIES["ran again"]


def test_a_file_without_a_manifest_keeps_every_row(tmp_path):
    output = save_run(tmp_path, "ran again")
    manifest_path_for(output).unlink()

    assert read_exported_rollouts(output, lambda row: row) == saved_rows(output)


def test_a_manifest_older_than_the_selection_policy_is_read(tmp_path):
    output = save_run(tmp_path, "ran again")
    manifest = orjson.loads(manifest_path_for(output).read_bytes())
    del manifest["selection_policy"]
    manifest_path_for(output).write_bytes(orjson.dumps(manifest))

    assert [row["reward"] for row in read_exported_rollouts(output, lambda row: row)] == HISTORIES["ran again"]


@pytest.mark.parametrize(
    "change", [{"selection_policy": "first_allocated"}, {"schema_version": 3}, {"next_attempt": None}]
)
def test_a_manifest_that_may_select_other_rows_is_refused(tmp_path, change):
    output = save_run(tmp_path, "ran again")
    manifest = manifest_path_for(output)
    manifest.write_bytes(orjson.dumps(orjson.loads(manifest.read_bytes()) | change))

    with pytest.raises(ConfigError, match=f"{manifest.name} is not a supported run manifest"):
        read_exported_rollouts(output, lambda row: row)
