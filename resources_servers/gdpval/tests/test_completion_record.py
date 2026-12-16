# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from nemo_gym.sandbox import AsyncSandbox, SandboxExecResult
from resources_servers.gdpval import task_sandbox
from resources_servers.gdpval.completion_record import (
    COMPLETION_RECORD_PATH,
    MAX_COMPLETION_RECORD_BYTES,
    parse_completion_record,
    write_completion_record,
)
from resources_servers.gdpval.tool_api import AbandonTaskFinishRequest, FinishRequest


def _result(return_code=0, stdout="", stderr="", error_type=None):
    return SandboxExecResult(return_code=return_code, stdout=stdout, stderr=stderr, error_type=error_type)


def test_local_finish_checks_files_before_replacing_the_record(tmp_path):
    record = tmp_path / "completion.json"
    record.write_text("null")
    body = FinishRequest(reason="done", paths='["report.txt"]')
    with pytest.raises(ValueError, match="Files do not exist"):
        write_completion_record(body, workdir=str(tmp_path), record_path=str(record))
    assert json.loads(record.read_text()) is None
    (tmp_path / "report.txt").write_text("report")
    assert write_completion_record(body, workdir=str(tmp_path), record_path=str(record)) == "done"
    assert json.loads(record.read_text()) == {"tool": "finish", "reason": "done", "paths": ["report.txt"]}
    with pytest.raises(ValueError, match="Files do not exist"):
        write_completion_record(
            FinishRequest(reason="bad", paths=["missing"]), workdir=str(tmp_path), record_path=str(record)
        )
    assert json.loads(record.read_text())["reason"] == "done"


def test_abandon_records_reason_without_submitting_files(tmp_path):
    record = tmp_path / "completion.json"
    body = AbandonTaskFinishRequest(reason="missing input")
    assert write_completion_record(body, workdir=str(tmp_path), record_path=str(record)) == "missing input"
    assert json.loads(record.read_text()) == {"tool": "abandon_task_finish", "reason": "missing input"}


def _reason_for_record_size(size: int, char: str) -> str:
    """A reason that makes an abandon_task_finish record exactly ``size`` bytes, mostly made of ``char``."""
    empty = len(json.dumps({"tool": "abandon_task_finish", "reason": ""}).encode())
    char_bytes = len(json.dumps(char).encode()) - 2
    count, rest = divmod(size - empty, char_bytes)
    return char * count + "x" * rest


@pytest.mark.parametrize("char", ["x", "é"], ids=["ascii", "escaped-unicode"])
def test_a_record_at_the_limit_is_read_back_and_a_larger_call_is_refused(tmp_path, char):
    record = tmp_path / "completion.json"
    reason = _reason_for_record_size(MAX_COMPLETION_RECORD_BYTES, char)

    write_completion_record(AbandonTaskFinishRequest(reason=reason), workdir=str(tmp_path), record_path=str(record))

    text = record.read_text()
    assert len(text.encode()) == MAX_COMPLETION_RECORD_BYTES
    sandbox = SimpleNamespace(exec=AsyncMock(return_value=_result(stdout=text)))
    assert asyncio.run(task_sandbox.read_completion_record(sandbox)) == {
        "tool": "abandon_task_finish",
        "reason": reason,
    }
    with pytest.raises(ValueError, match="too large to record"):
        write_completion_record(
            AbandonTaskFinishRequest(reason=reason + "x"), workdir=str(tmp_path), record_path=str(record)
        )
    assert record.read_text() == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("null", None),
        (
            '{"tool": "abandon_task_finish", "reason": "no input"}',
            {"tool": "abandon_task_finish", "reason": "no input"},
        ),
        (
            '{"tool": "finish", "reason": "ok", "paths": "a.txt"}',
            {"tool": "finish", "reason": "ok", "paths": ["a.txt"]},
        ),
    ],
)
def test_a_completion_record_parses_to_the_recorded_call(text, expected):
    assert parse_completion_record(text) == expected


@pytest.mark.parametrize(
    "text", ["", "{", "[]", '{"tool": "unknown"}', '{"tool": []}', '{"tool": {}}', '{"tool": "finish", "reason": "x"}']
)
def test_a_malformed_completion_record_is_rejected(text):
    with pytest.raises(ValueError, match="completion record"):
        parse_completion_record(text)


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            _result(stdout='{"tool": "finish", "reason": "ok", "paths": []}'),
            {"tool": "finish", "reason": "ok", "paths": []},
        ),
        (_result(stdout="null"), None),
        # The model's shell can remove, corrupt or bloat the record: that counts as not finishing, not an infra error.
        (_result(return_code=3), None),
        (_result(stdout="not json"), None),
        (_result(stdout="x" * (MAX_COMPLETION_RECORD_BYTES + 1)), None),
    ],
)
def test_reading_the_completion_record_scores_what_the_model_left(result, expected):
    sandbox = SimpleNamespace(exec=AsyncMock(return_value=result))
    assert asyncio.run(task_sandbox.read_completion_record(sandbox)) == expected


@pytest.mark.parametrize("result", [_result(return_code=-1, error_type="timeout"), _result(return_code=1)])
def test_a_failed_completion_record_read_is_an_infrastructure_error(result):
    sandbox = SimpleNamespace(exec=AsyncMock(return_value=result))
    with pytest.raises(HTTPException) as error:
        asyncio.run(task_sandbox.read_completion_record(sandbox))
    assert error.value.status_code == 503


@pytest.mark.parametrize("enabled", [False, True])
async def test_the_task_sandbox_starts_with_an_empty_record_only_when_configured(monkeypatch, enabled):
    specs = []
    monkeypatch.setattr(task_sandbox, "get_global_config_dict", lambda: {"sandbox": {"local": {}}})
    monkeypatch.setattr(AsyncSandbox, "start", AsyncMock(side_effect=specs.append))
    config = task_sandbox.GDPValSandboxConfig(image="test/gdpval", completion_record=enabled)

    await task_sandbox.start_task_sandbox("sandbox", config, task_id="task-1")

    (spec,) = specs
    assert spec.files == ({COMPLETION_RECORD_PATH: "null"} if enabled else {})
