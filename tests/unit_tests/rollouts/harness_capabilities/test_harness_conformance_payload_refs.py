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
"""Harness conformance on rows that keep their model-call requests by reference (``model_call_payloads``)."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from nemo_gym.models.model_call_capture import CaptureStore
from nemo_gym.rollouts.harness_capabilities.checker import PayloadsUnresolved, inspect_record
from nemo_gym.rollouts.harness_capabilities.cli import inspect_bundle, main
from tests.unit_tests.rollouts.harness_capabilities.synthetic import evidence_record


def _write_rows(path: Path, *rows: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _referenced(capture_dir: Path, *, keep_request_fields: bool = False) -> dict:
    """The synthetic row as ``model_call_payloads: reference`` writes it: requests and turn questions in the capture."""
    row = deepcopy(evidence_record())
    trajectory = row["ng_trajectory"]
    store = CaptureStore(capture_dir)
    for index, call in enumerate(trajectory["model_calls"]):
        store.record("0-0", {"model_call_id": call["model_call_id"], "request": call["request"]})
        call["payload_ref"] = {
            "capture_file": "0-0.capture.jsonl",
            "call_index": index,
            "model_call_id": call["model_call_id"],
        }
        call["request"] = None
    for turn, call in zip(trajectory["turns"], trajectory["model_calls"], strict=True):
        turn["payload_ref"] = dict(call["payload_ref"])
        turn["question"] = None
    return row


def _results(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "evidence_results.jsonl").read_text().splitlines()]


def test_a_referenced_row_inspected_with_its_capture_dir_gets_the_inline_result(tmp_path: Path) -> None:
    capture_dir = tmp_path / "model-calls"
    inline_bundle = _write_rows(tmp_path / "inline" / "rollouts.jsonl", evidence_record())
    referenced_bundle = _write_rows(tmp_path / "referenced" / "rollouts.jsonl", _referenced(capture_dir))

    inline_report, inline_summary = inspect_bundle(inline_bundle, output=tmp_path / "out-inline")
    referenced_report, referenced_summary = inspect_bundle(
        referenced_bundle, output=tmp_path / "out-referenced", capture_dir=capture_dir
    )

    assert _results(referenced_report) == _results(inline_report)
    assert referenced_summary["verdict"] == inline_summary["verdict"]
    assert referenced_summary["evidence"] == inline_summary["evidence"]


@pytest.mark.parametrize("capture_dir_argument", [None, "empty"], ids=["no capture dir", "another capture dir"])
def test_a_referenced_row_that_cannot_be_resolved_is_refused_with_a_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture, capture_dir_argument: str | None
) -> None:
    """Not the misleading request, media and previous-response failures an unresolved reference would produce."""
    bundle = _write_rows(tmp_path / "run" / "rollouts.jsonl", _referenced(tmp_path / "model-calls"))
    arguments = ["inspect", "--bundle", str(bundle), "--output", str(tmp_path / "out")]
    if capture_dir_argument is not None:
        (tmp_path / capture_dir_argument).mkdir()
        arguments += ["--capture-dir", str(tmp_path / capture_dir_argument)]

    assert main(arguments) == 2

    printed = capsys.readouterr().out
    assert "PayloadsUnresolved" in printed and "no report published" in printed
    assert "0-0.capture.jsonl:0" in printed and "0-0.capture.jsonl:1" in printed
    assert "--capture-dir" in printed and "resolve_model_call_payloads" in printed
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_inspecting_a_record_with_unresolved_references_refuses_it(tmp_path: Path) -> None:
    with pytest.raises(PayloadsUnresolved, match=r"0-0\.capture\.jsonl:0"):
        inspect_record(_referenced(tmp_path / "model-calls"))
