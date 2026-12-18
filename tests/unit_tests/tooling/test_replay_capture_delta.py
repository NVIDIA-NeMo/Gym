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
"""`scripts/replay_capture_delta.py` converts a capture to the delta format, verifies it, and times merges."""

import base64
import importlib.util
from pathlib import Path

import orjson
import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "replay_capture_delta.py"
_spec = importlib.util.spec_from_file_location("replay_capture_delta", SCRIPT)
replay_capture_delta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay_capture_delta)


def _full_capture(path: Path, calls: int) -> list[bytes]:
    image = "data:image/png;base64," + base64.b64encode(b"\x89PNG" * 2000).decode()
    history: list = [{"role": "user", "content": "task"}]
    lines = []
    for index in range(calls):
        history = history + [
            {
                "type": "function_call_output",
                "call_id": f"t{index}",
                "output": [{"type": "input_image", "image_url": image}],
            }
        ]
        exchange = {
            "model_call_id": f"c{index}",
            "dialect": "responses",
            "request": {"model": "m", "instructions": "x" * 500, "input": history},
            "response": {"id": f"r{index}", "output": []},
        }
        lines.append(orjson.dumps(exchange))
    path.write_bytes(b"\n".join(lines[:3]) + b"\n{damaged\n" + b"\n".join(lines[3:]) + b"\n")
    return lines


def test_convert_verifies_every_exchange_and_leaves_the_source_alone(tmp_path: Path, capsys) -> None:
    source = tmp_path / "source" / "4-0.capture.jsonl"
    source.parent.mkdir()
    _full_capture(source, 12)
    before = source.read_bytes()

    assert replay_capture_delta.main(["convert", str(source), "--out-dir", str(tmp_path / "delta")]) == 0

    report = orjson.loads(capsys.readouterr().out)
    assert source.read_bytes() == before
    assert report["lines"] == 13 and report["unreadable_source_lines"] == 1
    assert report["verified_equal"] == report["verified_byte_identical"] == 12
    assert report["mismatch_count"] == 0
    assert report["delta_blob_files"] == 1
    assert report["delta_total_bytes"] * 5 < report["full_bytes"]


def test_convert_refuses_a_non_capture_file_and_a_used_output(tmp_path: Path) -> None:
    source = tmp_path / "source" / "4-0.capture.jsonl"
    source.parent.mkdir()
    _full_capture(source, 2)
    other = tmp_path / "source" / "notes.jsonl"
    other.write_bytes(b"{}\n")

    with pytest.raises(ValueError, match="is not a"):
        replay_capture_delta.convert(other, tmp_path / "delta")
    replay_capture_delta.convert(source, tmp_path / "delta")
    with pytest.raises(FileExistsError, match="empty directory"):
        replay_capture_delta.convert(source, tmp_path / "delta")


def test_convert_refuses_a_capture_already_in_the_delta_format(tmp_path: Path) -> None:
    source = tmp_path / "source" / "4-0.capture.jsonl"
    source.parent.mkdir()
    _full_capture(source, 3)
    replay_capture_delta.convert(source, tmp_path / "delta")

    with pytest.raises(ValueError, match="already in the delta format"):
        replay_capture_delta.convert(tmp_path / "delta" / "4-0.capture.jsonl", tmp_path / "again")


def test_the_command_reports_a_wrong_input_without_a_traceback(tmp_path: Path, capsys) -> None:
    missing = tmp_path / "9-0.capture.jsonl"

    assert replay_capture_delta.main(["convert", str(missing), "--out-dir", str(tmp_path / "delta")]) == 2
    assert capsys.readouterr().err.startswith("error: ")


def test_merge_reports_the_merged_calls(tmp_path: Path, capsys) -> None:
    source = tmp_path / "source" / "4-0.capture.jsonl"
    source.parent.mkdir()
    _full_capture(source, 5)

    assert replay_capture_delta.main(["merge", str(source.parent), "4-0", "--payloads", "reference"]) == 0

    report = orjson.loads(capsys.readouterr().out)
    assert report["calls"] == 5 and report["gaps"] == [
        {"code": "model_call_capture_records_unreadable", "detail": "count=1"}
    ]


def test_a_reconstruction_that_changes_a_value_type_fails_verification(tmp_path: Path, monkeypatch, capsys) -> None:
    """``1.0 == True`` in Python: the check must compare serialized JSON, or a type change would pass."""
    source = tmp_path / "source" / "4-0.capture.jsonl"
    source.parent.mkdir()
    exchange = {"model_call_id": "c0", "request": {"model": "m", "input": [], "temperature": 1.0}}
    source.write_bytes(orjson.dumps(exchange) + b"\n")
    real_iter_available = replay_capture_delta.CaptureStore.iter_available

    def number_becomes_boolean(self, rollout_id, **kwargs):
        for index, rebuilt in real_iter_available(self, rollout_id, **kwargs):
            rebuilt["request"]["temperature"] = True
            yield index, rebuilt

    monkeypatch.setattr(replay_capture_delta.CaptureStore, "iter_available", number_becomes_boolean)

    assert replay_capture_delta.main(["convert", str(source), "--out-dir", str(tmp_path / "delta")]) == 1
    report = orjson.loads(capsys.readouterr().out)
    assert report["verified_equal"] == 0 and report["mismatch_count"] == 1


def test_whitespace_in_the_source_line_is_not_a_mismatch(tmp_path: Path, capsys) -> None:
    source = tmp_path / "source" / "4-0.capture.jsonl"
    source.parent.mkdir()
    source.write_bytes(b'{"model_call_id": "c0", "request": {"model": "m", "input": []}}\n')

    assert replay_capture_delta.main(["convert", str(source), "--out-dir", str(tmp_path / "delta")]) == 0
    report = orjson.loads(capsys.readouterr().out)
    assert report["verified_equal"] == 1 and report["verified_byte_identical"] == 0
