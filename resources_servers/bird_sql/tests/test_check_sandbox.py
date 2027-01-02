# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for check_sandbox, through the unisolated ``local`` provider."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

from nemo_gym.verification import SandboxVerificationConfig
from resources_servers.bird_sql import sandbox_execution
from resources_servers.bird_sql.check_sandbox import _load_rows, main, run_check


@pytest.fixture
def databases_dir(tmp_path) -> Path:
    root = tmp_path / "databases"
    (root / "TestDB").mkdir(parents=True)
    conn = sqlite3.connect(str(root / "TestDB" / "TestDB.sqlite"))
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    conn.commit()
    conn.close()
    return root


def _write_rows(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


_ROWS = [
    {"id": 0, "db_id": "TestDB", "gt_sql": "SELECT x FROM t"},
    {"id": 1, "db_id": "TestDB", "gt_sql": "SELECT count(*) FROM t"},
    {"id": 2, "db_id": "TestDB", "gt_sql": "SELECT sum(x) FROM t"},
    {"id": 3, "db_id": "TestDB", "gt_sql": "SELECT min(x) FROM t"},
]


def _run(tmp_path, databases_dir, capsys, rows, *extra: str, python: str = sys.executable) -> tuple[int, dict]:
    code = main(
        [
            "--rows",
            str(_write_rows(tmp_path, rows)),
            "--provider",
            "local",
            "--python",
            python,
            "--sandbox-databases-dir",
            str(databases_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--concurrency",
            "2",
            *extra,
        ]
    )
    return code, json.loads(capsys.readouterr().out)


def test_mixed_predictions_agree_with_the_host(tmp_path, databases_dir, capsys) -> None:
    code, summary = _run(tmp_path, databases_dir, capsys, _ROWS, "--host-databases-dir", str(databases_dir))
    assert code == 0 and summary["ok"] is True
    assert summary["rows"] == summary["graded_in_sandbox"] == summary["compared_with_host"] == 4
    # Even rows are graded against their own gold, odd rows against the next row's gold on the same database.
    assert summary["outcomes"] == {"match": 2, "mismatch": 2}
    assert summary["differs_from_host"] == [] and summary["sandbox_failures"] == 0
    assert summary["seconds_per_verification"]["max"] > 0


def test_a_sandbox_failure_fails_the_check(tmp_path, databases_dir, capsys) -> None:
    code, summary = _run(tmp_path, databases_dir, capsys, _ROWS, python=str(tmp_path / "missing-python"))
    assert code == 1 and summary["ok"] is False
    assert summary["sandbox_failures"] == 4 and summary["graded_in_sandbox"] == 0
    assert summary["first_sandbox_failures"][0]["failure"].startswith("verifier_error")


def test_a_gold_query_that_does_not_match_itself_fails_the_check(tmp_path, databases_dir, capsys) -> None:
    rows = [*_ROWS, {"id": 4, "db_id": "TestDB", "gt_sql": "SELECT nope FROM t"}]
    code, summary = _run(tmp_path, databases_dir, capsys, rows, "--predictions", "gold")
    assert code == 1
    assert summary["outcomes"] == {"match": 4, "gold_sql_error": 1}
    assert summary["gold_rows_that_did_not_match"] == [{"id": 4, "db_id": "TestDB", "error": "gold_sql_error"}]


def test_stored_predictions_are_compared_with_the_stored_reward(tmp_path, databases_dir, capsys) -> None:
    rows = [
        {**_ROWS[0], "extracted_sql": "SELECT x FROM t ORDER BY x", "reward": 1.0},
        {**_ROWS[1], "extracted_sql": "SELECT 7", "reward": 1.0},  # stored as right, but it is wrong
        {**_ROWS[2], "extracted_sql": None, "reward": 0.0},  # no SQL in the answer: skipped
    ]
    code, summary = _run(tmp_path, databases_dir, capsys, rows, "--predictions", "stored")
    assert code == 0  # a difference from a stored reward is reported, not a failure of the sandbox
    assert summary["rows"] == summary["compared_with_stored_reward"] == 2
    assert summary["differs_from_stored_reward"] == [
        {"id": 1, "db_id": "TestDB", "sandbox_match": False, "stored_reward": 1.0}
    ]


def test_limit_spreads_over_the_file(tmp_path) -> None:
    rows = [{"id": i, "db_id": f"db{i // 10}", "gt_sql": "SELECT 1"} for i in range(100)]
    picked = _load_rows(_write_rows(tmp_path, rows), "gold", 10)
    assert [row["id"] for row in picked] == list(range(0, 100, 10))
    assert len({row["db_id"] for row in picked}) == 10


def test_a_stored_gold_result_is_used_and_a_host_gold_timeout_is_listed_apart(tmp_path, databases_dir, capsys) -> None:
    from resources_servers.bird_sql.gold_results import encode_rows, gold_result_path

    runaway = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
    gold_dir = tmp_path / "gold"
    for gold_sql, rows in ((runaway, [(7,)]), ("SELECT count(*) FROM t", [(3,)])):
        stored = Path(gold_result_path(str(gold_dir), "TestDB", gold_sql))
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_text(encode_rows(rows))
    rows = [
        {"id": 0, "db_id": "TestDB", "gt_sql": "SELECT count(*) FROM t", "extracted_sql": "SELECT 3", "reward": 1.0},
        # Too slow to run on the host within the limit, but its result is stored.
        {"id": 1, "db_id": "TestDB", "gt_sql": runaway, "extracted_sql": "SELECT 7", "reward": 0.0},
    ]
    code, summary = _run(
        tmp_path,
        databases_dir,
        capsys,
        rows,
        "--predictions",
        "stored",
        "--host-databases-dir",
        str(databases_dir),
        "--sandbox-gold-results-dir",
        str(gold_dir),
        "--timeout-s",
        "0.5",
    )
    assert code == 0 and summary["ok"] is True
    assert summary["outcomes"] == {"match": 2}
    assert summary["differs_from_host"] == []
    assert summary["graded_from_a_stored_gold_result_where_the_host_gold_timed_out"] == [
        {"id": 1, "db_id": "TestDB", "sandbox": [True, None], "host": [False, "gold_sql_timeout"]}
    ]


def test_non_root_local_spark_is_rejected_before_loading_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 65532)
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--rows",
                str(tmp_path / "not-loaded.jsonl"),
                "--provider",
                "local",
                "--dialect",
                "spark",
                "--predictions",
                "stored",
            ]
        )
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "local provider needs a root grader" in captured.err
    assert captured.out == ""


@pytest.mark.asyncio
async def test_run_check_rejects_non_root_local_spark_before_evaluation(monkeypatch):
    monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 65532)
    with pytest.raises(ValueError, match="local provider needs a root grader"):
        await run_check(
            [{"must_not_be_evaluated": True}],
            provider={"local": {}},
            metadata={},
            config=SandboxVerificationConfig(),
            sandbox_databases_dir="/data/db",
            host_databases_dir=None,
            timeout_s=30,
            concurrency=1,
            dialect="spark",
        )
