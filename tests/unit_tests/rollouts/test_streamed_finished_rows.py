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
"""Collection without retained results holds finished rows one at a time and writes the same artifacts."""

import shutil
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import orjson
import pytest
from omegaconf import OmegaConf

import nemo_gym.rollouts.rollout_collection as rollout_collection
import nemo_gym.rollouts.rollout_recovery as rollout_recovery
from nemo_gym.artifacts.rollout_rows import NG_FAILURE_CLASS_KEY, NG_NO_PERSIST_KEY, NG_TERMINAL_KEY
from nemo_gym.config.global_config import AGENT_REF_KEY_NAME, TASK_INDEX_KEY_NAME
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
from nemo_gym.rollouts.rollout_collection import (
    RolloutCollectionConfig,
    RolloutCollectionHelper,
    RolloutStore,
    _CompletedRollout,
    _metric_input_row,
)
from nemo_gym.rollouts.rollout_records import RolloutRecord


class _Reply:
    status = 200
    ok = True
    headers: dict = {}

    def __init__(self, body: bytes) -> None:
        self._body = body

    async def read(self) -> bytes:
        return self._body

    def release(self) -> None:
        pass


def _install_aggregating_server(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Answer /aggregate_metrics as an environment server would: from the body the collector sends.

    Returns the request bodies, as the collector serialized them.
    """
    bodies: list[bytes] = []

    async def post(*, server_name: str, url_path: str, json, **kwargs):
        assert (server_name, url_path) == ("my_environment_server", "/aggregate_metrics")
        body = orjson.dumps(json.model_dump(exclude_unset=True))
        bodies.append(body)
        metrics = compute_aggregate_metrics(orjson.loads(body)["verify_responses"])
        return _Reply(orjson.dumps(metrics.model_dump()))

    client = SimpleNamespace(
        post=post,
        global_config_dict=OmegaConf.create(
            {
                "my_agent": {"responses_api_agents": {"impl": {}}},
                "my_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "my_agent"}}}
                },
            }
        ),
    )
    monkeypatch.setattr(rollout_collection, "setup_server_client_utils", lambda *args, **kwargs: client)
    monkeypatch.setattr(rollout_collection, "get_global_config_dict", lambda: {})
    return bodies


def _result_for(row: dict) -> dict:
    """A /run result with `size` characters of generated content, built when the rollout completes."""
    task, size = row["task"], row["size"]
    response = {
        "id": f"resp_{task}",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": f"{task:04d}" * (size // 4)}],
            }
        ],
        "usage": {"input_tokens": 100 + task, "output_tokens": 7 * task, "total_tokens": 100 + 8 * task},
        "incomplete_details": {"reason": "max_output_tokens"} if task % 4 == 1 else None,
        "metrics": {"ttft_s": 0.25 * task},
    }
    result = {"response": response, "reward": float(task % 3 == 0), "judge_score": task / 10}
    if row["case"] == "counted failure":
        result[NG_FAILURE_CLASS_KEY] = "verify_failed"
        result["reward"] = 0.0
    elif row["case"] == "no persist":
        result = {NG_NO_PERSIST_KEY: True, "reward": 0.0}
    return result


class _ScriptedHelper(RolloutCollectionHelper):
    """Dispatch replaced by results built as each rollout is awaited, so no result exists before it completes."""

    def _run_examples_with_metadata(self, examples, *args, **kwargs):
        async def complete(row: dict) -> _CompletedRollout:
            return _CompletedRollout(row=row, result=_result_for(row), rollout_latency_ms=None)

        return (complete(row) for row in examples)


def _write_inputs(path: Path, cases: list[str], size: int) -> None:
    path.write_bytes(
        b"".join(
            orjson.dumps(
                {
                    "responses_create_params": {"input": [{"role": "user", "content": f"task {task}"}]},
                    AGENT_REF_KEY_NAME: {"name": "my_agent"},
                    "task": task,
                    "case": case,
                    "size": size,
                }
            )
            + b"\n"
            for task, case in enumerate(cases)
        )
    )


def _config(tmp_path: Path, output: Path, *, retain: bool) -> RolloutCollectionConfig:
    return RolloutCollectionConfig(
        input_jsonl_fpath=str(tmp_path / "input.jsonl"),
        output_jsonl_fpath=str(output),
        retain_results_in_memory=retain,
        route_failures_to_sidecar=True,
        count_failure_classes_as_zero=["verify_failed"],
        health_check_workers=1,
    )


_CASES = ["success"] * 6 + ["counted failure", "no persist", "success", "counted failure"]


async def test_non_retaining_collection_writes_what_retaining_collection_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every artifact, and the body sent to /aggregate_metrics, is byte-identical whether results are retained."""
    # One run id for both runs, so the rows they save can be compared byte for byte.
    monkeypatch.setattr(rollout_recovery, "uuid4", lambda: SimpleNamespace(hex="0" * 32))
    bodies = _install_aggregating_server(monkeypatch)
    _write_inputs(tmp_path / "input.jsonl", _CASES, size=4096)
    output = tmp_path / "run" / "rollouts.jsonl"

    artifacts = {}
    for retain in (True, False):
        shutil.rmtree(output.parent, ignore_errors=True)
        returned = await _ScriptedHelper().run_from_config(_config(tmp_path, output, retain=retain))
        assert len(returned) == (len(_CASES) if retain else 0)
        artifacts[retain] = {
            path.name: path.read_bytes()
            for path in sorted(output.parent.iterdir())
            if path.is_file() and path.name != "rollouts_run.lock"
        }

    # The status file stamps when it was written; nothing else in any artifact may differ.
    for saved in artifacts.values():
        status = orjson.loads(saved["rollouts_batch_status.json"])
        assert status.pop("updated_at")
        saved["rollouts_batch_status.json"] = orjson.dumps(status)
    assert artifacts[False] == artifacts[True]
    names = set(artifacts[False])
    for name in (
        "rollouts.jsonl",
        "rollouts_failures.jsonl",
        "rollouts_aggregate_metrics.json",
        "rollouts_coverage.json",
        "quality_summary.json",
        "rollout_verdicts.jsonl",
    ):
        assert name in names
    assert len(artifacts[False]["rollouts.jsonl"].splitlines()) == _CASES.count("success")
    # The scored rows and the counted failures reach the aggregation, without their generated content.
    retaining_body, non_retaining_body = bodies
    assert non_retaining_body == retaining_body
    sent = orjson.loads(non_retaining_body)["verify_responses"]
    assert len(sent) == _CASES.count("success") + _CASES.count("counted failure")
    assert all(set(entry.get("response", {})) <= {"usage", "incomplete_details", "metrics"} for entry in sent)
    assert [entry[TASK_INDEX_KEY_NAME] for entry in sent] == sorted(entry[TASK_INDEX_KEY_NAME] for entry in sent)


@pytest.mark.parametrize("retain", [False, True], ids=["finished rows dropped", "finished rows retained"])
async def test_collection_memory_follows_the_largest_row_without_retained_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retain: bool
) -> None:
    """Without retained results the collector holds a few rows at a time, whatever the run's size.

    Live traced memory is sampled as each outcome is saved, as each saved row is read back after collection, and as
    the aggregation starts. (Not the traced peak: orjson reserves several times a row's size while it serializes
    one, address space the process never touches.) The retaining run is the control: the same samples see it hold
    every row it saved.
    """
    _install_aggregating_server(monkeypatch)
    row_bytes, rows = 1 << 20, 40
    cases = ["success"] * (rows - 2) + ["counted failure"] * 2
    # The same run on small rows first, outside the traced window: the first run in a process also imports what
    # the end-of-run checks load lazily, which would count against the rows.
    (tmp_path / "warm").mkdir()
    _write_inputs(tmp_path / "warm" / "input.jsonl", cases, size=64)
    await _ScriptedHelper().run_from_config(
        _config(tmp_path / "warm", tmp_path / "warm" / "run" / "r.jsonl", retain=retain)
    )
    _write_inputs(tmp_path / "input.jsonl", cases, size=row_bytes)
    config = _config(tmp_path, tmp_path / "run" / "rollouts.jsonl", retain=retain)

    samples: dict[str, int] = {}

    def sample(point: str) -> None:
        samples[point] = max(samples.get(point, 0), tracemalloc.get_traced_memory()[0] - before)

    record_outcome = RolloutStore.record_outcome

    def recording(store, result, **kwargs):
        sample("outcome saved")
        return record_outcome(store, result, **kwargs)

    read = RolloutRecord._read

    def reading(record, file, **kwargs):
        row = read(record, file, **kwargs)
        sample("row read back")
        return row

    class Helper(_ScriptedHelper):
        async def _call_aggregate_metrics(self, results, rows, output_fpath, **kwargs):
            sample("aggregation")
            return await super()._call_aggregate_metrics(results, rows, output_fpath, **kwargs)

    monkeypatch.setattr(RolloutStore, "record_outcome", recording)
    monkeypatch.setattr(RolloutRecord, "_read", reading)
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        returned = await Helper().run_from_config(config)
    finally:
        tracemalloc.stop()

    saved = (tmp_path / "run" / "rollouts.jsonl").stat().st_size
    assert saved > (rows - 2) * row_bytes
    if retain:
        assert len(returned) == rows
        assert samples["outcome saved"] > (rows - 3) * row_bytes
        assert samples["aggregation"] > saved
    else:
        assert returned == []
        assert set(samples) == {"outcome saved", "row read back", "aggregation"}
        assert max(samples.values()) < 4 * row_bytes, {k: round(v / row_bytes, 1) for k, v in samples.items()}


async def test_load_from_cache_reads_no_saved_rows_for_a_config_that_retains_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver counting what a resume would run (`len(_load_from_cache(config)[0])`) reads no saved row back when
    its config retains no results. A retaining config, or an explicit argument, still loads them."""
    _install_aggregating_server(monkeypatch)
    _write_inputs(tmp_path / "input.jsonl", _CASES, size=1024)
    output = tmp_path / "run" / "rollouts.jsonl"
    await _ScriptedHelper().run_from_config(_config(tmp_path, output, retain=False))
    resume = _config(tmp_path, output, retain=False).model_copy(update={"resume_from_cache": True})

    loaded = []
    selected = RolloutStore.selected

    def record_selected(store, disposition):
        loaded.append(disposition)
        return selected(store, disposition)

    monkeypatch.setattr(RolloutStore, "selected", record_selected)
    pending, rows, results, lines = RolloutCollectionHelper()._load_from_cache(resume)
    assert (rows, results, lines) == ([], [], [])
    assert "success" not in loaded

    retaining = resume.model_copy(update={"retain_results_in_memory": True})
    for config, kwargs in ((retaining, {}), (resume, {"retain_results_in_memory": True})):
        again, rows, results, lines = RolloutCollectionHelper()._load_from_cache(config, **kwargs)
        assert again == pending
        assert len(results) == len(rows) == len(lines) == _CASES.count("success")
        assert [orjson.loads(line) for [line] in lines] == results


async def test_store_streams_the_rows_it_selects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_aggregating_server(monkeypatch)
    _write_inputs(tmp_path / "input.jsonl", _CASES, size=1024)
    output = tmp_path / "run" / "rollouts.jsonl"
    await _ScriptedHelper().run_from_config(_config(tmp_path, output, retain=False))

    store = RolloutStore.read(output)
    assert list(store.iter_selected("success")) == store.selected("success")
    assert len(store.selected("success")) == _CASES.count("success")
    expected_failures = [
        row for row in store.selected("failure") + store.selected("omitted") if not row.get("_ng_omitted")
    ]
    assert list(store.iter_failures()) == store.failures() == expected_failures
    assert len(expected_failures) == _CASES.count("counted failure")


def test_metric_input_row_is_stable_when_applied_again() -> None:
    """Collection may hand `_call_aggregate_metrics` entries already reduced; reducing them again changes nothing."""
    row = {
        "responses_create_params": {"input": []},
        "response": {"output": [{"type": "message"}], "usage": {"total_tokens": 3}, "metrics": {"ttft_s": 1.0}},
        "ng_trajectory": {"calls": []},
        "ng_agent_observations": [],
        "ng_model_call_capture": {"calls": []},
        "reward": 1.0,
        "_ng_task_index": 0,
    }
    entry = _metric_input_row(row)
    assert entry == {
        "reward": 1.0,
        "_ng_task_index": 0,
        "response": {"usage": {"total_tokens": 3}, "metrics": {"ttft_s": 1.0}},
    }
    again = _metric_input_row(entry)
    assert again == entry and list(again) == list(entry)
    assert _metric_input_row({"reward": 0.0, "response": {"output": []}}) == {"reward": 0.0}


_ROW = 1 << 20


class _TerminalHelper(_ScriptedHelper):
    """Counted failures are terminal, so the run settles without retrying them."""

    def _run_examples_with_metadata(self, examples, *args, **kwargs):
        async def complete(row: dict) -> _CompletedRollout:
            result = _result_for(row)
            if row["case"] == "counted failure":
                result[NG_TERMINAL_KEY] = True
            return _CompletedRollout(row=row, result=result, rollout_latency_ms=None)

        return (complete(row) for row in examples)


def _install_agents(monkeypatch: pytest.MonkeyPatch, agents: tuple[str, ...]) -> None:
    """Each agent behind its own environment server, which aggregates what the collector sends."""

    async def post(*, server_name: str, url_path: str, json, **kwargs):
        assert url_path == "/aggregate_metrics"
        body = orjson.dumps(json.model_dump(exclude_unset=True))
        return _Reply(orjson.dumps(compute_aggregate_metrics(orjson.loads(body)["verify_responses"]).model_dump()))

    config = {}
    for agent in agents:
        config[agent] = {"responses_api_agents": {"impl": {}}}
        config[f"{agent}_environment_server"] = {
            "environment_servers": {"legacy_agent": {"agent_server": {"name": agent}}}
        }
    client = SimpleNamespace(post=post, global_config_dict=OmegaConf.create(config))
    monkeypatch.setattr(rollout_collection, "setup_server_client_utils", lambda *args, **kwargs: client)
    monkeypatch.setattr(rollout_collection, "get_global_config_dict", lambda: {})


def _write_agent_inputs(root: Path, rows: list[tuple[str, str]], size: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "input.jsonl").write_bytes(
        b"".join(
            orjson.dumps(
                {
                    "responses_create_params": {"input": [{"role": "user", "content": f"task {task}"}]},
                    AGENT_REF_KEY_NAME: {"name": agent},
                    "task": task,
                    "case": case,
                    "size": size,
                }
            )
            + b"\n"
            for task, (agent, case) in enumerate(rows)
        )
    )


def _agents_config(root: Path) -> RolloutCollectionConfig:
    return _config(root, root / "run" / "rollouts.jsonl", retain=False).model_copy(
        update={"disable_health_check": True}
    )


async def _rows_live_while_collecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[tuple[str, str]]
) -> dict[str, float]:
    """The most rows of live traced memory, in rows of ``_ROW``, as outcomes are saved and saved rows read back."""
    _write_agent_inputs(tmp_path / "warm", rows, size=64)
    await _TerminalHelper().run_from_config(_agents_config(tmp_path / "warm"))
    _write_agent_inputs(tmp_path, rows, size=_ROW)

    samples: dict[str, int] = {}
    before = 0

    def sample(point: str) -> None:
        samples[point] = max(samples.get(point, 0), tracemalloc.get_traced_memory()[0] - before)

    record_outcome, read = RolloutStore.record_outcome, RolloutRecord._read

    def recording(store, result, **kwargs):
        sample("outcome saved")
        return record_outcome(store, result, **kwargs)

    def reading(record, file, **kwargs):
        row = read(record, file, **kwargs)
        sample("row read back")
        return row

    monkeypatch.setattr(RolloutStore, "record_outcome", recording)
    monkeypatch.setattr(RolloutRecord, "_read", reading)
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        assert await _TerminalHelper().run_from_config(_agents_config(tmp_path)) == []
    finally:
        tracemalloc.stop()
    return {point: round(value / _ROW, 2) for point, value in samples.items()}


async def test_counted_failures_are_read_back_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """More counted failures than the bound, so the end-of-run failure reads are held to it as well."""
    _install_agents(monkeypatch, ("my_agent",))

    live = await _rows_live_while_collecting(
        tmp_path, monkeypatch, [("my_agent", "success")] * 20 + [("my_agent", "counted failure")] * 10
    )

    assert max(live.values()) < 4, live


@pytest.mark.parametrize(
    "alpha", [["success"] * 30, ["success"] * 2 + ["counted failure"] * 28], ids=["scored", "mostly failed"]
)
async def test_an_agents_completion_file_reads_its_rows_one_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alpha: list[str]
) -> None:
    """A run of two agents writes a completion file per agent; the large agent's rows, scored or failed with their
    whole response kept, are read one at a time."""
    _install_agents(monkeypatch, ("alpha", "beta"))

    live = await _rows_live_while_collecting(
        tmp_path, monkeypatch, [("alpha", case) for case in alpha] + [("beta", "success")] * 2
    )

    complete = tmp_path / "run" / "rollouts_agent_complete"
    assert sorted(path.name for path in complete.iterdir()) == ["alpha.json", "beta.json"]
    assert orjson.loads((complete / "alpha.json").read_bytes())["completed_rollouts"] == alpha.count("success")
    # Completion files are written as each agent completes, while collection still holds in-flight rows.
    assert max(live.values()) < 6, live


async def test_the_post_run_rejudge_check_and_binding_read_saved_rows_one_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`gym eval run` looks for judge failures to settle after every collection, in the collecting process."""
    from nemo_gym.eval.rollout_reverification import bind_judge_failures, due_judge_failures

    _install_aggregating_server(monkeypatch)
    for root, size in ((tmp_path / "warm", 64), (tmp_path, _ROW)):
        root.mkdir(exist_ok=True)
        _write_inputs(root / "input.jsonl", ["success"] * 20 + ["counted failure"] * 4, size=size)
        await _ScriptedHelper().run_from_config(_config(root, root / "run" / "rollouts.jsonl", retain=False))
    assert due_judge_failures(tmp_path / "warm" / "run" / "rollouts.jsonl") == []

    peak_live = 0
    before = 0
    read = RolloutRecord._read

    def reading(record, file, **kwargs):
        nonlocal peak_live
        row = read(record, file, **kwargs)
        peak_live = max(peak_live, tracemalloc.get_traced_memory()[0] - before)
        return row

    monkeypatch.setattr(RolloutRecord, "_read", reading)
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        output = tmp_path / "run" / "rollouts.jsonl"
        assert due_judge_failures(output) == []
        assert bind_judge_failures(output)["failures"] == {}
    finally:
        tracemalloc.stop()

    assert 0 < peak_live < 3 * _ROW, round(peak_live / _ROW, 2)
