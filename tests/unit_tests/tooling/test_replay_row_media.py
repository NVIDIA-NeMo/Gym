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
"""`scripts/replay_row_media.py` references one row's images, restores the row and verifies it byte for byte."""

import base64
import importlib.util
import sys
from pathlib import Path

import orjson
import pytest

from nemo_gym.models.model_call_capture import CaptureStore
from tests.unit_tests.rollouts.harness_capabilities.synthetic import evidence_record


# The tool reads its memory from /proc and drops read pages with posix_fadvise, both Linux-only.
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="scripts/replay_row_media.py runs on Linux")

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "replay_row_media.py"
_spec = importlib.util.spec_from_file_location("replay_row_media", SCRIPT)
replay_row_media = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay_row_media)

IMAGE = "data:image/png;base64," + base64.b64encode(b"\x89PNG" * 2000).decode()


def _rows(path: Path) -> list[bytes]:
    record = evidence_record()
    record["_ng_rollout_id"] = "0-0"
    image_output = [{"type": "input_image", "image_url": IMAGE, "detail": "auto"}]
    record["ng_agent_observations"]["records"][0]["conversation"][2]["output"] = image_output
    record["ng_trajectory"]["invocations"][0]["conversation"][2]["output"] = image_output
    record["ng_trajectory"]["tool_calls"][0]["output"] = image_output
    lines = [orjson.dumps({"_ng_rollout_id": "9-0", "reward": 0.0}), orjson.dumps(record)]
    path.write_bytes(b"".join(line + b"\n" for line in lines))
    return lines


def test_convert_verifies_a_row_and_reports_what_it_stored(tmp_path: Path) -> None:
    source = tmp_path / "rollouts.jsonl"
    lines = _rows(source)
    capture_dir = tmp_path / "model-calls"
    request = {"model": "m", "input": [{"type": "input_image", "image_url": IMAGE}]}
    CaptureStore(capture_dir, capture_format="delta").record(
        "0-0", {"model_call_id": "c1", "dialect": "responses", "request": request, "response": {}}
    )

    report = replay_row_media.convert(source, tmp_path / "out", line=1, capture_dir=capture_dir)

    assert report["restored_identical"] and report["orjson_round_trip_identical"]
    assert report["original_row_bytes"] == len(lines[1])
    assert (report["image_references"], report["unique_images"], report["blobs_written"]) == (3, 1, 1)
    assert report["referenced_row_bytes"] < report["original_row_bytes"] - 2 * len(IMAGE)
    assert report["blob_dir_bytes"] == len(IMAGE)
    assert report["capture_blobs_already_held"]["held_by_capture"] == 1
    assert report["capture_blobs_already_held"]["bytes_a_capture_root_row_would_add"] == 0
    assert set(report["phases"]) == {"read_and_parse", "reference", "serialize_referenced", "restore", "verify"}
    [written] = (tmp_path / "out" / "rollouts.jsonl").read_bytes().splitlines()
    assert len(written) == report["referenced_row_bytes"]


def test_convert_reads_a_row_by_offset(tmp_path: Path) -> None:
    source = tmp_path / "rollouts.jsonl"
    lines = _rows(source)

    report = replay_row_media.convert(source, tmp_path / "out", offset=len(lines[0]) + 1, length=len(lines[1]) + 1)

    assert report["restored_identical"] and report["image_references"] == 3


def test_main_exits_zero_on_a_verified_row(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rollouts.jsonl"
    _rows(source)

    assert replay_row_media.main(["convert", str(source), "--line", "0", "--out-dir", str(tmp_path / "out")]) == 0
    assert orjson.loads(capsys.readouterr().out)["image_references"] == 0


@pytest.mark.parametrize("alias", ["same directory", "symlinked directory", "symlink", "hard link"])
def test_convert_refuses_an_output_that_is_the_source(tmp_path: Path, alias: str, capsys) -> None:
    run = tmp_path / "run"
    run.mkdir()
    source = run / "rollouts.jsonl"
    _rows(source)
    original = source.read_bytes()
    out_dir = tmp_path / "out"
    if alias == "same directory":
        out_dir = run
    elif alias == "symlinked directory":
        out_dir.symlink_to(run, target_is_directory=True)
    else:
        out_dir.mkdir()
        if alias == "symlink":
            (out_dir / "rollouts.jsonl").symlink_to(source)
        else:
            (out_dir / "rollouts.jsonl").hardlink_to(source)

    with pytest.raises(ValueError, match="is the source file"):
        replay_row_media.convert(source, out_dir, line=1)
    assert replay_row_media.main(["convert", str(source), "--line", "1", "--out-dir", str(out_dir)]) == 2

    assert "is the source file" in capsys.readouterr().err
    assert source.read_bytes() == original
    assert not (run / "rollouts_blobs").exists() and not (tmp_path / "out" / "rollouts_blobs").exists()


def test_convert_appends_to_a_distinct_output_beside_the_source(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    _rows(source)
    original = source.read_bytes()

    first = replay_row_media.convert(source, tmp_path, line=1)
    second = replay_row_media.convert(source, tmp_path, line=1)

    assert first["restored_identical"] and second["restored_identical"]
    assert len((tmp_path / "rollouts.jsonl").read_bytes().splitlines()) == 2
    assert source.read_bytes() == original
