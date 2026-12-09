# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Spark worker receives predictions only and cannot publish the trusted grade."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def runner(monkeypatch):
    server = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(server))
    spec = importlib.util.spec_from_file_location("bird_runner_boundary", server / "sandbox/sandbox_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_worker_has_separate_uid_and_no_gold_or_result_path(runner, tmp_path, monkeypatch):
    source = tmp_path / "trusted/sandbox_runner.py"
    source.parent.mkdir()
    source.write_text("")
    monkeypatch.setattr(runner, "__file__", str(source))
    monkeypatch.setattr(runner.os, "geteuid", lambda: 0)
    monkeypatch.setattr(runner.os, "chown", lambda *args: None)
    monkeypatch.setattr(runner.os, "chmod", lambda *args: None)
    process = AsyncMock()
    process.returncode = 0
    process.communicate.return_value = (b'BIRD_SPARK_RESULT={"rows":"{\\"rows\\":[[1]]}","error":null}\n', b"")
    create = AsyncMock(return_value=process)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", create)
    request = {
        "db_id": "TestDB",
        "spark_warehouse_dir": "/data/warehouse",
        "pred_sql": "SELECT 1",
        "timeout_s": 1,
        "gold_sql": "SELECT secret",
        "gold_result_path": "/data/gold/TestDB/answer.json",
    }
    assert await runner._spark_prediction(request) == ([(1,)], None)
    sent = json.loads(process.communicate.call_args.args[0])
    assert set(sent) == {"db_id", "spark_warehouse_dir", "pred_sql", "timeout_s"}
    kwargs = create.call_args.kwargs
    assert (kwargs["user"], kwargs["group"], kwargs["extra_groups"]) == (65532, 65532, ())
    assert kwargs["start_new_session"]
    assert "gold" not in repr(sent)
    assert "result.json" not in repr(create.call_args)


@pytest.mark.asyncio
async def test_worker_failure_cannot_publish_a_grade(runner, monkeypatch):
    monkeypatch.setattr(runner.os, "geteuid", lambda: 65532)
    with pytest.raises(RuntimeError, match="root grader"):
        await runner._spark_prediction({})


def test_final_image_does_not_inherit_dataset_input_layers():
    dockerfile = (Path(__file__).parents[1] / "sandbox/Dockerfile").read_text()
    final = dockerfile.split("FROM runtime AS final\n", 1)[1]
    assert "COPY --from=dataset /data/bird_sql/ /data/bird_sql/" in final
    assert "gold_queries.jsonl" not in final
    assert "dumps/" not in final
    assert "chmod -R go-rwx /data/bird_sql/gold_results" in final
