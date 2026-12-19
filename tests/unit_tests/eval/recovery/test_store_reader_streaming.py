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
"""The read-only Store selection reads large rows in chunks, without the trajectory values it never uses."""

import base64
import json
import random
import re
import sys
import tracemalloc

import pytest

import nemo_gym.rollouts.rollout_records as records
from nemo_gym.eval.recovery.evidence import STORE_SKIP_KEYS
from nemo_gym.rollouts.rollout_recovery import RunManifest
from nemo_gym.rollouts.rollout_store import RolloutStore


_SKIP = frozenset({"ng_trajectory", "ng_model_call_capture"})


def _value(rng: random.Random, depth: int = 0):
    kind = rng.choice(["str", "num", "lit", "list", "obj"] if depth < 3 else ["str", "num", "lit"])
    if kind == "str":
        return rng.choice(['a "quoted" {brace} [bracket], colon: x', "back\\slash\\", "ünï ✓", "", '\\"', ",:}]"])
    if kind == "num":
        return rng.choice([0, -1.5e10, 3, 7.25])
    if kind == "lit":
        return rng.choice([None, True, False])
    if kind == "list":
        return [_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {
        rng.choice(["ng_trajectory", "k", '"x"', "a,b"]) + str(i): _value(rng, depth + 1)
        for i in range(rng.randrange(4))
    }


def _row(rng: random.Random) -> dict:
    row = {f"k{i}": _value(rng) for i in range(rng.randrange(1, 5))}
    for key in rng.sample(sorted(_SKIP) + ["response"], rng.randrange(4)):
        row[key] = _value(rng)
    keys = list(row)
    rng.shuffle(keys)
    return {key: row[key] for key in keys}


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 64])
def test_the_projection_equals_the_row_without_its_skipped_top_level_values(seed, chunk):
    rng = random.Random(seed)
    row = _row(rng)
    text = json.dumps(row, ensure_ascii=rng.random() < 0.5, separators=rng.choice([(",", ":"), (", ", ": ")]))
    raw = (" " if rng.random() < 0.3 else "") + text
    data = raw.encode()
    projector = records._TopLevelProjector(_SKIP)
    for start in range(0, len(data), chunk):
        projector.feed(data[start : start + chunk])
    projected = json.loads(projector.result())
    assert {k: v for k, v in projected.items() if k not in _SKIP} == {k: v for k, v in row.items() if k not in _SKIP}
    assert all(projected[key] is None for key in _SKIP & row.keys())


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 8, 13])
def test_the_projection_finds_string_ends_across_chunks_and_backslash_runs(chunk):
    # A value string is skipped by finding each quote and counting the backslashes before it; a quote or an escape
    # split across chunks must not end or extend a string.
    rng = random.Random(chunk)
    texts = ["\\" * n + '"' + "\\" * m for n in range(5) for m in range(4)] + ["", "a\\", '\\"}]', "x" * 40]
    row = {
        "keep": rng.sample(texts, 6),
        "ng_trajectory": {"model_calls": [{"request": {"messages": rng.sample(texts, 8)}} for _ in range(4)]},
        'k"ey\\': {"nested": rng.sample(texts, 4)},
        "after": "tail",
    }
    data = json.dumps(row).encode()
    projector = records._TopLevelProjector(_SKIP)
    for start in range(0, len(data), chunk):
        projector.feed(data[start : start + chunk])
    assert json.loads(projector.result()) == row | {"ng_trajectory": None}


def _project(data: bytes, cuts: list[int], skip: frozenset[str] = _SKIP) -> bytes:
    projector = records._TopLevelProjector(skip)
    for start, end in zip([0, *cuts], [*cuts, len(data)]):
        projector.feed(data[start:end])
    return projector.result()


def test_the_projection_keeps_the_bytes_outside_a_skipped_value_of_a_malformed_row_at_every_cut():
    # A skipped value is never parsed, so invalid contents are dropped; the kept bytes, including spacing and escapes,
    # are copied as they are.
    data = rb'{"ng_trajectory":["\q\"}]", bogus, ' + b'"s",' * 40 + rb'[]],  "ok":"a"}' + b"\n"
    expected = rb'{"ng_trajectory":null,  "ok":"a"}' + b"\n"
    assert all(_project(data, [cut]) == expected for cut in range(len(data) + 1))


def test_a_top_level_key_with_escapes_is_matched_at_every_cut():
    data = rb'{"k\"ey\\":{"x":"\\\""},"tail":1}'
    expected = rb'{"k\"ey\\":null,"tail":1}'
    assert all(_project(data, [cut], frozenset({'k"ey\\'})) == expected for cut in range(len(data) + 1))


class _CountingPattern:
    """Counts calls to a compiled pattern and the bytes each call examines.

    It exposes only ``match`` and ``search``, so a projector that calls any other method fails instead of going
    uncounted.
    """

    def __init__(self, pattern: re.Pattern[bytes]):
        self.pattern, self.calls, self.scanned = pattern, 0, 0

    def _count(self, found, data: bytes, pos: int, endpos: int):
        self.calls += 1
        self.scanned += (found.end() if found else min(endpos, len(data))) - pos
        return found

    def match(self, data: bytes, pos: int = 0, endpos: int = sys.maxsize):
        return self._count(self.pattern.match(data, pos, endpos), data, pos, endpos)

    def search(self, data: bytes, pos: int = 0, endpos: int = sys.maxsize):
        return self._count(self.pattern.search(data, pos, endpos), data, pos, endpos)


_IMAGE = "data:image/png;base64," + base64.b64encode(bytes(range(256)) * 4096).decode()


@pytest.mark.parametrize(
    "value, long_strings",
    [
        ({"messages": [{"role": "user", "content": [{"image_url": _IMAGE}]}] * 2}, True),
        ({"text": ('say "hi"\n' + "x" * 200) * 5000}, True),
        ([f"s{i}" for i in range(20000)], False),
    ],
    ids=["base64 images", "escaped text", "short strings"],
)
def test_a_skipped_value_is_crossed_in_a_few_regex_calls(monkeypatch, value, long_strings):
    # The projector is fast when it skips a long string with ``bytes.find`` and many short strings with a single regex
    # match. A regex call per short string or per escape, or a regex that steps through a long string, makes it 4x to
    # 250x slower. The test counts regex calls and scanned bytes, so it does not depend on the machine's speed.
    # Brackets are not covered because the projector takes one step per bracket to track depth.
    patterns = {
        name: _CountingPattern(value) for name, value in vars(records).items() if isinstance(value, re.Pattern)
    }
    for name, counting in patterns.items():
        monkeypatch.setattr(records, name, counting)
    data = json.dumps({"ng_trajectory": value, "keep": 1}).encode()
    assert len(data) > 1 << 17
    assert json.loads(_project(data, [])) == {"ng_trajectory": None, "keep": 1}
    assert sum(counting.calls for counting in patterns.values()) < 100
    if long_strings:
        assert sum(counting.scanned for counting in patterns.values()) < len(data) // 100


def _store(tmp_path, rows: int, trajectory_bytes: int):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    inputs = [{"_ng_task_index": i, "_ng_rollout_index": 0} for i in range(rows)]
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in inputs))

    def prepare():
        return inputs, RunManifest.create(source, inputs, {}, {}).model_copy(update={"max_rollout_attempts": 2})

    output = artifacts / "rollouts.jsonl"
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        for i, original in enumerate(inputs):
            row = dict(original)
            store.allocate_attempt(row)
            trajectory = {"model_calls": [{"text": "t" * 1000, "n": n} for n in range(trajectory_bytes // 1000)]}
            if i % 2:
                store.record_outcome(row | {"reward": 1.0, "response": {"id": f"r{i}"}, "ng_trajectory": trajectory})
            else:
                failure = {
                    "_ng_failure_class": "infrastructure_error",
                    "failure_kind": None,
                    "evaluation_completed": False,
                    "ng_trajectory": trajectory,
                }
                store.record_outcome(row | failure)
    return output


def _peak(read):
    tracemalloc.start()
    try:
        return read(), tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_the_coverage_a_continuation_checks_is_the_same_without_the_skipped_values(tmp_path, monkeypatch):
    # The in-job admission compares this coverage with rollouts_coverage.json before it continues a segment.
    output = _store(tmp_path, rows=4, trajectory_bytes=2 << 20)
    monkeypatch.setattr(records, "PROJECTED_ROW_BYTES", 1 << 20)
    full = RolloutStore.read(output, import_legacy=False)
    projected = RolloutStore.read(output, import_legacy=False, skip_keys=STORE_SKIP_KEYS)
    assert projected.coverage() == full.coverage()
    assert full.coverage()["expected"] == 4


def test_a_large_store_selects_the_same_outcomes_with_bounded_memory(tmp_path, monkeypatch):
    output = _store(tmp_path, rows=4, trajectory_bytes=12 << 20)
    full, full_peak = _peak(lambda: RolloutStore.read(output, import_legacy=False))
    monkeypatch.setattr(records, "PROJECTED_ROW_BYTES", 1 << 20)
    projected, peak = _peak(lambda: RolloutStore.read(output, import_legacy=False, skip_keys=STORE_SKIP_KEYS))
    # Each row carries 12 MiB of trajectory: the full read holds a whole parsed row, the projected one a few chunks.
    assert full_peak > 12 << 20 and peak < 6 << 20, (full_peak, peak)
    assert [row["_ng_attempt_index"] for row in projected.pending()] == [
        row["_ng_attempt_index"] for row in full.pending()
    ]
    for disposition in ("success", "failure", "omitted"):
        assert projected.selected_records(disposition).keys() == full.selected_records(disposition).keys()
    [record] = list(projected.selected_records("success").values())[:1]
    assert "ng_trajectory" not in record.read() and record.read()["reward"] == 1.0


def test_an_incomplete_final_large_row_is_ignored_like_a_small_one(tmp_path, monkeypatch):
    output = _store(tmp_path, rows=2, trajectory_bytes=2 << 20)
    with output.open("ab") as handle:
        handle.write(b'{"_ng_task_index": 9, "ng_trajectory": "' + b"x" * (3 << 20))
    monkeypatch.setattr(records, "PROJECTED_ROW_BYTES", 1 << 20)
    rows = list(records._indexed_records(output, skip_keys=STORE_SKIP_KEYS))
    assert len(rows) == 1 and "ng_trajectory" not in rows[0][1]
