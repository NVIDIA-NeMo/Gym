# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the BIRD verifier sandbox: the runner that grades inside it, and the sandbox lifecycle around it."""

import asyncio
import dataclasses
import fcntl
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from nemo_gym.core import PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox import AsyncSandbox, SandboxExecResult, SandboxHandle, SandboxSpec, cpu_cap_env
from nemo_gym.sandbox.testing import FakeSandboxProvider
from nemo_gym.verification import SandboxVerificationError
from resources_servers.bird_sql.verifier_sandbox import GRADER_RUNTIME as PINNED_RUNTIME
from resources_servers.bird_sql.verifier_sandbox import (
    BirdSqlSandboxConfig,
    GraderRuntimeError,
    LentDelivery,
    SqliteGrade,
    grade_in_fresh_sandbox,
    grade_in_lent_sandbox,
    probe_sandbox,
    runner_timeout_s,
)


SERVER_DIR = Path(__file__).resolve().parents[1]
# Runs until the per-query timeout stops it.
RUNAWAY_SQL = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"


@pytest.fixture
def database(tmp_path) -> Path:
    path = tmp_path / "TestDB.sqlite"
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def wal_database(tmp_path) -> Path:
    """A WAL-mode database with every change in its main file, as BIRD ships card_games.sqlite."""
    path = tmp_path / "wal" / "WalDB.sqlite"
    path.parent.mkdir()
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    conn.commit()
    conn.close()  # the last connection checkpoints and removes the -wal and -shm files
    assert path.read_bytes()[18:20] == b"\x02\x02" and sorted(p.name for p in path.parent.iterdir()) == [path.name]
    return path


def run_runner(tmp_path: Path, database: Path | str, *, pred_sql: str, gold_sql: str = "SELECT x FROM t", **request):
    """Run sandbox_runner.py as the sandbox does: in a directory holding it, eval_utils.py and request.json.

    ``-S -E`` keeps site-packages and the environment out, so an import outside the standard library fails here as it
    would in a bare image.
    """
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    for name in ("sandbox_runner.py", "eval_utils.py"):
        shutil.copy(SERVER_DIR / name, work / name)
    request = {
        "database": str(database),
        "gold_sql": gold_sql,
        "pred_sql": pred_sql,
        "timeout_s": 10.0,
        "memory_limit_mib": None,
        "delete_database": False,
        **request,
    }
    (work / "request.json").write_text(json.dumps(request))
    process = subprocess.run(
        [sys.executable, "-S", "-E", "sandbox_runner.py", "request.json", "result.json"],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=120,
    )
    result = json.loads((work / "result.json").read_text()) if (work / "result.json").exists() else None
    if result is not None:
        assert result.pop("sqlite_version") == sqlite3.sqlite_version
    return process, result


class TestRunner:
    """The runner grades with eval_utils.execute_and_compare, so its verdicts are the Resources Server's old ones."""

    @pytest.mark.parametrize(
        ("pred_sql", "expected"),
        [
            ("SELECT x FROM t ORDER BY x DESC", {"match": True, "error": None}),
            ("SELECT x FROM t WHERE x > 1", {"match": False, "error": None}),
            ("SELECT nope FROM t", {"match": False, "error": "pred_sql_error"}),
            ("DROP TABLE t; SELECT 1", {"match": False, "error": "pred_sql_error"}),
        ],
    )
    def test_grades_the_model_query_against_the_gold_query(self, tmp_path, database, pred_sql, expected):
        process, result = run_runner(tmp_path, database, pred_sql=pred_sql)
        assert process.returncode == 0, process.stderr
        assert result == expected

    def test_a_query_that_writes_fails_and_leaves_the_database_unchanged(self, tmp_path, database):
        _, result = run_runner(tmp_path, database, pred_sql="DROP TABLE t")
        assert result == {"match": False, "error": "pred_sql_error"}
        assert sqlite3.connect(str(database)).execute("SELECT count(*) FROM t").fetchone() == (3,)

    def test_a_relative_database_path_is_read_from_the_runner_directory(self, tmp_path, database):
        (tmp_path / "work").mkdir()
        shutil.copy(database, tmp_path / "work" / "copy.sqlite")
        _, result = run_runner(tmp_path, "copy.sqlite", pred_sql="SELECT x FROM t", delete_database=True)
        assert result == {"match": True, "error": None}
        assert not (tmp_path / "work" / "copy.sqlite").exists()

    def test_running_out_of_memory_comparing_results_is_the_model_query_failing(self, monkeypatch, database):
        monkeypatch.syspath_prepend(str(SERVER_DIR))
        import sandbox_runner

        async def too_large(**_kwargs):
            raise MemoryError

        monkeypatch.setattr(sandbox_runner, "execute_and_compare", too_large)
        request = {"database": str(database), "gold_sql": "SELECT 1", "pred_sql": "SELECT 1", "timeout_s": 1.0}
        result = asyncio.run(sandbox_runner._grade(request))
        assert (result["match"], result["error"]) == (False, "pred_sql_error")

    def test_gold_query_failure_is_reported_as_such(self, tmp_path, database):
        _, result = run_runner(tmp_path, database, pred_sql="SELECT x FROM t", gold_sql="SELECT missing FROM t")
        assert result == {"match": False, "error": "gold_sql_error"}

    def test_runaway_gold_query_is_reported_as_a_gold_timeout(self, tmp_path, database):
        _, result = run_runner(tmp_path, database, pred_sql="SELECT 1", gold_sql=RUNAWAY_SQL, timeout_s=0.5)
        assert result == {"match": False, "error": "gold_sql_timeout"}

    def test_a_truncated_upload_fails_the_runner_and_is_removed(self, tmp_path, database):
        size = database.stat().st_size
        process, result = run_runner(
            tmp_path, database, pred_sql="SELECT x FROM t", delete_database=True, database_bytes=size + 1
        )
        assert process.returncode != 0 and f"expected {size + 1}" in process.stderr
        assert result is None
        assert not database.exists()

    def test_runaway_model_query_is_stopped_at_its_timeout(self, tmp_path, database):
        process, result = run_runner(tmp_path, database, pred_sql=RUNAWAY_SQL, timeout_s=0.5)
        assert process.returncode == 0, process.stderr
        assert result == {"match": False, "error": "pred_sql_timeout"}

    def test_uploaded_copy_is_deleted_only_when_asked(self, tmp_path, database):
        _, result = run_runner(tmp_path, database, pred_sql="SELECT x FROM t", delete_database=True)
        assert result == {"match": True, "error": None}
        assert not database.exists()

    def test_missing_database_fails_the_runner_instead_of_grading(self, tmp_path):
        process, result = run_runner(tmp_path, tmp_path / "absent.sqlite", pred_sql="SELECT 1")
        assert process.returncode != 0
        assert "is missing in the sandbox" in process.stderr
        assert result is None
        assert not (tmp_path / "absent.sqlite").exists()

    def test_a_mounted_wal_database_opens_immutable_and_writes_nothing_beside_it(self, tmp_path, wal_database):
        """A read-only mount allows no -shm file, which a plain read-only open of a WAL database creates."""
        process, result = run_runner(tmp_path, wal_database, pred_sql="SELECT x FROM t ORDER BY x", immutable=True)

        assert process.returncode == 0, process.stderr
        assert result == {"match": True, "error": None}
        assert sorted(p.name for p in wal_database.parent.iterdir()) == [wal_database.name]

    def test_a_mounted_database_with_changes_in_its_wal_file_is_refused(self, tmp_path, wal_database):
        writer = sqlite3.connect(str(wal_database))
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("INSERT INTO t VALUES (4)")
        writer.commit()
        try:
            assert wal_database.with_name(f"{wal_database.name}-wal").stat().st_size > 0
            process, result = run_runner(tmp_path, wal_database, pred_sql="SELECT x FROM t", immutable=True)
        finally:
            writer.close()

        assert process.returncode != 0 and "WalDB.sqlite-wal" in process.stderr
        assert result is None

    def test_every_database_to_check_must_open(self, tmp_path, database, wal_database):
        (tmp_path / "corrupt.sqlite").write_bytes(b"not a sqlite database")
        pending = tmp_path / "pending" / "PendingDB.sqlite"
        pending.parent.mkdir()
        writer = sqlite3.connect(str(pending))
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE t (x INTEGER)")
        writer.commit()
        checked = [str(wal_database), str(tmp_path / "absent.sqlite"), str(tmp_path / "corrupt.sqlite"), str(pending)]
        # databases_dir is usually a read-only mount, where only an immutable open reads a WAL-mode database.
        wal_database.parent.chmod(0o555)
        try:
            assert pending.with_name(f"{pending.name}-wal").stat().st_size > 0
            process, result = run_runner(
                tmp_path, database, pred_sql="SELECT x FROM t", immutable=True, check_databases=checked
            )
        finally:
            wal_database.parent.chmod(0o755)
            writer.close()

        assert process.returncode != 0 and result is None
        assert "absent.sqlite is missing" in process.stderr and "corrupt.sqlite cannot be opened" in process.stderr
        assert "PendingDB.sqlite-wal" in process.stderr
        assert "WalDB" not in process.stderr

    def test_a_second_runner_in_the_group_reads_its_database_only_after_the_first_exits(self, tmp_path, database):
        """Two real runners in one group: the second must not open, grade or remove its copy while the first grades."""
        lock_path = tmp_path / ".grade.lock"

        def held() -> bool:
            descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            finally:
                os.close(descriptor)
            return False

        def start(name: str, pred_sql: str, timeout_s: float) -> tuple[Path, Path, subprocess.Popen]:
            work = tmp_path / name
            work.mkdir()
            for source in ("sandbox_runner.py", "eval_utils.py"):
                shutil.copy(SERVER_DIR / source, work / source)
            copy = work / "copy.sqlite"
            shutil.copy(database, copy)
            request = {
                "database": "copy.sqlite",
                "gold_sql": "SELECT x FROM t",
                "pred_sql": pred_sql,
                "timeout_s": timeout_s,
                "memory_limit_mib": None,
                "delete_database": True,
                "lock_path": str(lock_path),
            }
            (work / "request.json").write_text(json.dumps(request))
            process = subprocess.Popen(
                [sys.executable, "-S", "-E", "sandbox_runner.py", "request.json", "result.json"],
                cwd=work,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return work, copy, process

        first_work, _first_copy, first = start("first", RUNAWAY_SQL, 3.0)  # holds the lock through its 3 s query
        second = None
        try:
            deadline = time.monotonic() + 15
            while not held():
                assert first.poll() is None, "the first runner exited without ever holding the lock"
                assert time.monotonic() < deadline, "the first runner never held the lock"
                time.sleep(0.02)
            second_work, second_copy, second = start("second", "SELECT x FROM t", 10.0)
            time.sleep(1.0)
            assert first.poll() is None, "the first runner should still be grading"
            # The second runner waits at the lock: it has not read, graded or removed its copy.
            assert second_copy.exists() and not (second_work / "result.json").exists()
            assert first.wait(timeout=60) == 0
            assert second.wait(timeout=60) == 0
        finally:
            for process in (first, second):
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait()
        assert json.loads((first_work / "result.json").read_text())["error"] == "pred_sql_timeout"
        assert json.loads((second_work / "result.json").read_text())["match"] is True
        assert (second_work / "result.json").stat().st_mtime >= (first_work / "result.json").stat().st_mtime

    @pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is enforced only on Linux, as in the sandbox")
    def test_memory_cap_turns_a_huge_allocation_into_a_failed_model_query(self, tmp_path, database):
        huge = "SELECT hex(zeroblob(100000000))"  # a 200 MB string
        _, uncapped = run_runner(tmp_path / "uncapped", database, pred_sql=huge)
        _, capped = run_runner(tmp_path / "capped", database, pred_sql=huge, memory_limit_mib=256)
        assert uncapped == {"match": False, "error": None}
        assert capped == {"match": False, "error": "pred_sql_error"}


class ScriptedProvider(FakeSandboxProvider):
    """A fake provider that records what the grader sends and answers the runner with ``result_text``."""

    def __init__(
        self,
        *,
        execution: SandboxExecResult | None = None,
        result_text: str = '{"match": true, "error": null}',
        create_error: Exception | None = None,
        upload_error: Exception | None = None,
        hang: asyncio.Event | None = None,
    ) -> None:
        super().__init__()
        self.execution = execution or SandboxExecResult(stdout="", stderr=None, return_code=0)
        self.result_text = result_text
        self.create_error = create_error
        self.upload_error = upload_error
        self.hang = hang
        self.specs: list[SandboxSpec] = []
        self.uploads: list[tuple[Path, str]] = []
        # The text of each uploaded file but the database, read at upload: a lent sandbox gets them by upload.
        self.texts: dict[str, str] = {}
        # The size of each uploaded database, which `stat -c %s` reports.
        self.sizes: dict[str, int] = {}
        self.commands: list[tuple[str, dict]] = []

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        if self.create_error is not None:
            raise self.create_error
        self.specs.append(spec)
        return await super().create(spec)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        if self.upload_error is not None and target_path.endswith(".sqlite"):
            raise self.upload_error
        self.uploads.append((source_path, target_path))
        if target_path.endswith(".sqlite"):
            self.sizes[target_path] = Path(source_path).stat().st_size
        else:
            self.texts[target_path] = Path(source_path).read_text()

    async def exec(self, handle: SandboxHandle, command: str, **kwargs) -> SandboxExecResult:
        self.commands.append((command, kwargs))
        if command.startswith("stat -c %s "):
            size = self.sizes.get(shlex.split(command)[-1])
            return SandboxExecResult(f"{size}\n", None, 0) if size is not None else SandboxExecResult("", "", 1)
        if self.hang is not None and "sandbox_runner.py" in command:
            await self.hang.wait()
        return self.execution if "sandbox_runner.py" in command else SandboxExecResult("", None, 0)

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        target_path.write_text(self.result_text)


class FakeRuntime:
    """Stands in for GRADER_RUNTIME: records installs instead of uploading a CPython build."""

    python = "/tmp/nemo-gym-bird-sql-grader-runtime-test/python/bin/python3"

    def __init__(self, *, installed: bool = False, error: Exception | None = None) -> None:
        self.installed = installed
        self.error = error
        self.installs: list[AsyncSandbox] = []

    async def is_installed(self, sandbox: AsyncSandbox) -> bool:
        return self.installed

    async def install(self, sandbox: AsyncSandbox, *, timeout_s: float) -> None:
        self.installs.append(sandbox)
        if self.error is not None:
            raise self.error
        self.installed = True


@pytest.fixture(autouse=True)
def runtime(monkeypatch) -> FakeRuntime:
    """No test here downloads or uploads the CPython build: grades on the default config get this instead."""
    fake = FakeRuntime()
    monkeypatch.setattr("resources_servers.bird_sql.verifier_sandbox.GRADER_RUNTIME", fake)
    return fake


async def grade(provider: ScriptedProvider, database: Path, **config) -> SqliteGrade:
    return await grade_in_fresh_sandbox(
        provider=provider,
        config=BirdSqlSandboxConfig(**config),
        database=database,
        db_id="TestDB",
        gold_sql="SELECT x FROM t",
        pred_sql="SELECT 1",
        sql_execution_timeout_s=30.0,
        metadata={"sandbox-api": "scripted", "db_id": "TestDB"},
    )


def database_uploads(provider: ScriptedProvider) -> list[tuple[Path, str]]:
    """Uploads after start: the ``SandboxSpec.files`` uploads go through the provider too and are left out."""
    return [(source, target) for source, target in provider.uploads if target.endswith(".sqlite")]


def uploaded_request(provider: ScriptedProvider) -> tuple[str, dict]:
    [spec] = provider.specs
    [request_path] = [path for path in spec.files if path.endswith("/request.json")]
    return request_path.removesuffix("/request.json"), json.loads(spec.files[request_path])


class TestFreshSandbox:
    @pytest.mark.asyncio
    async def test_delivers_the_runner_request_and_database_then_stops(self, database, runtime):
        provider = ScriptedProvider()

        result = await grade(provider, database, image="grader:test")

        assert result == SqliteGrade(match=True, error=None)
        work_dir, request = uploaded_request(provider)
        assert work_dir.startswith("/tmp/bird_sql/")
        [spec] = provider.specs
        assert spec.files[f"{work_dir}/sandbox_runner.py"] == (SERVER_DIR / "sandbox_runner.py").read_text()
        assert spec.files[f"{work_dir}/eval_utils.py"] == (SERVER_DIR / "eval_utils.py").read_text()
        assert request == {
            "database": "TestDB.sqlite",
            "gold_sql": "SELECT x FROM t",
            "pred_sql": "SELECT 1",
            "timeout_s": 30.0,
            "memory_limit_mib": 3072,
            "delete_database": True,
            "database_bytes": database.stat().st_size,
            "immutable": False,
        }
        assert database_uploads(provider) == [(database, f"{work_dir}/TestDB.sqlite")]
        assert spec.image == "grader:test"
        assert spec.metadata == {"sandbox-api": "scripted", "db_id": "TestDB"}
        assert spec.ttl_s == 600 + runner_timeout_s(30.0) + 300
        # The pinned runtime goes into the new sandbox, and the runner runs on it.
        assert len(runtime.installs) == 1
        [(command, kwargs)] = provider.commands
        assert command.startswith(f"cd {work_dir} && {runtime.python} sandbox_runner.py request.json result.json")
        assert kwargs["timeout_s"] == runner_timeout_s(30.0) == 110.0
        assert provider.closed == ["fake-1"]

    @pytest.mark.asyncio
    async def test_a_configured_interpreter_runs_the_runner_without_the_runtime(self, database, runtime):
        provider = ScriptedProvider()

        await grade(provider, database, python="/usr/bin/python3")

        assert runtime.installs == []
        [(command, _kwargs)] = provider.commands
        assert " && /usr/bin/python3 sandbox_runner.py request.json result.json" in command

    @pytest.mark.asyncio
    async def test_a_runtime_that_cannot_be_installed_is_provider_unavailable(self, database, monkeypatch):
        failing = FakeRuntime(error=RuntimeError("Downloading the Python build failed with HTTP 503"))
        monkeypatch.setattr("resources_servers.bird_sql.verifier_sandbox.GRADER_RUNTIME", failing)
        provider = ScriptedProvider()

        with pytest.raises(SandboxVerificationError) as raised:
            await grade(provider, database)

        assert raised.value.failure_kind == PROVIDER_UNAVAILABLE and "HTTP 503" in str(raised.value)
        # The startup probe tells this apart from a sandbox that failed.
        assert isinstance(raised.value.__cause__, GraderRuntimeError)
        assert provider.commands == [] and provider.closed == ["fake-1"]

    @pytest.mark.parametrize(
        "execution",
        [
            SandboxExecResult(stdout=None, stderr=None, return_code=-1, error_type="timeout"),
            SandboxExecResult(stdout=None, stderr="Killed", return_code=137),
        ],
        ids=["error_type", "nonzero_exit"],
    )
    @pytest.mark.asyncio
    async def test_a_runner_that_does_not_finish_is_inconclusive(self, database, execution):
        provider = ScriptedProvider(execution=execution)

        with pytest.raises(SandboxVerificationError) as raised:
            await grade(provider, database)

        assert raised.value.failure_kind == VERIFIER_ERROR
        assert provider.closed == ["fake-1"]

    @pytest.mark.parametrize(
        "result_text",
        ["not json", '{"match": "yes", "error": null}', '{"match": false, "error": "made_up"}', "[]"],
    )
    @pytest.mark.asyncio
    async def test_an_invalid_result_is_inconclusive(self, database, result_text):
        provider = ScriptedProvider(result_text=result_text)

        with pytest.raises(SandboxVerificationError) as raised:
            await grade(provider, database)

        assert raised.value.failure_kind == VERIFIER_ERROR
        assert provider.closed == ["fake-1"]

    @pytest.mark.asyncio
    async def test_a_sandbox_that_cannot_start_is_provider_unavailable(self, database):
        provider = ScriptedProvider(create_error=RuntimeError("quota exceeded"))

        with pytest.raises(SandboxVerificationError) as raised:
            await grade(provider, database)

        assert raised.value.failure_kind == PROVIDER_UNAVAILABLE
        assert provider.commands == []

    @pytest.mark.asyncio
    async def test_a_failed_database_upload_stops_the_sandbox_before_any_query(self, database):
        provider = ScriptedProvider(upload_error=OSError("disk full"))

        with pytest.raises(SandboxVerificationError) as raised:
            await grade(provider, database)

        assert raised.value.failure_kind == PROVIDER_UNAVAILABLE
        assert provider.commands == []
        assert provider.closed == ["fake-1"]

    @pytest.mark.asyncio
    async def test_a_cancelled_grade_still_stops_its_sandbox(self, database):
        provider = ScriptedProvider(hang=asyncio.Event())
        task = asyncio.create_task(grade(provider, database))
        async with asyncio.timeout(10):
            while not provider.commands and not task.done():
                await asyncio.sleep(0.01)
        assert provider.commands, "the grade ended before its runner started"

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            async with asyncio.timeout(10):  # a grade that ignores the cancel fails here instead of hanging the suite
                await task

        assert provider.closed == ["fake-1"]


async def lent_sandbox(provider: ScriptedProvider) -> AsyncSandbox:
    """A sandbox someone else started and holds, as the Environment Server does with the verifier group it lends."""
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="python:3.13.14-slim-trixie", workdir="/tmp/bird_sql"))
    provider.specs.clear()
    return sandbox


async def grade_lent(
    sandbox: AsyncSandbox, database: Path, delivered: LentDelivery | None = None, **config
) -> SqliteGrade:
    return await grade_in_lent_sandbox(
        sandbox,
        config=BirdSqlSandboxConfig(**config),
        database=database,
        db_id="TestDB",
        gold_sql="SELECT x FROM t",
        pred_sql="SELECT 1",
        sql_execution_timeout_s=30.0,
        delivered=delivered,
    )


def requests_in_order(provider: ScriptedProvider) -> list[tuple[str, dict]]:
    """Each grade's directory and request, in the order they were uploaded."""
    paths = [target for _source, target in provider.uploads if target.endswith("/request.json")]
    return [(path.removesuffix("/request.json"), json.loads(provider.texts[path])) for path in paths]


class FirstUploadFails(ScriptedProvider):
    """The first database upload breaks off; later ones go through."""

    def __init__(self) -> None:
        super().__init__()
        self.failed_once = False

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        if target_path.endswith(".sqlite") and not self.failed_once:
            self.failed_once = True
            raise OSError("connection reset during the upload")
        await super().upload_file(handle, source_path, target_path)


@pytest.mark.parametrize("placement", ["fresh", "lent"])
@pytest.mark.asyncio
async def test_databases_dir_grades_the_image_copy_without_uploading(database, placement):
    provider = ScriptedProvider()

    if placement == "fresh":
        await grade(provider, database, databases_dir="/data/bird")
        _, request = uploaded_request(provider)
    else:
        await grade_lent(await lent_sandbox(provider), database, databases_dir="/data/bird")
        [(_, request)] = requests_in_order(provider)

    assert request["database"] == "/data/bird/TestDB/TestDB.sqlite"
    assert request["delete_database"] is False and request["database_bytes"] is None
    # The image's copy may be on a read-only mount.
    assert request["immutable"] is True
    assert database_uploads(provider) == []


class TestLentSandbox:
    """The verifier group lent to /verify gets the same runner, request and database, in a directory of its own."""

    @pytest.mark.asyncio
    async def test_delivers_the_runner_request_and_database_into_a_new_directory_and_leaves_the_group(
        self, database, runtime
    ):
        provider = ScriptedProvider()
        sandbox = await lent_sandbox(provider)

        result = await grade_lent(sandbox, database, resources={"cpu": 1, "memory_mib": 4096})

        assert result == SqliteGrade(match=True, error=None)
        [request_path] = [path for path in provider.texts if path.endswith("/request.json")]
        work_dir = request_path.removesuffix("/request.json")
        assert work_dir.startswith("/tmp/bird_sql/") and "/" not in work_dir.removeprefix("/tmp/bird_sql/")
        assert provider.texts[f"{work_dir}/sandbox_runner.py"] == (SERVER_DIR / "sandbox_runner.py").read_text()
        assert provider.texts[f"{work_dir}/eval_utils.py"] == (SERVER_DIR / "eval_utils.py").read_text()
        assert json.loads(provider.texts[request_path]) == {
            "database": "TestDB.sqlite",
            "gold_sql": "SELECT x FROM t",
            "pred_sql": "SELECT 1",
            "timeout_s": 30.0,
            "memory_limit_mib": 3072,
            # Kept for a retry of the same /verify; the Environment Server stops the group once /verify replies.
            "delete_database": False,
            "database_bytes": database.stat().st_size,
            "immutable": False,
            # Every runner in the group locks it, so grades in one group never overlap.
            "lock_path": "/tmp/bird_sql/.grade.lock",
        }
        # The database goes into the grade's own directory after the files, before the runner.
        assert database_uploads(provider) == [(database, f"{work_dir}/TestDB.sqlite")]
        mkdir, runner = provider.commands
        assert mkdir[0] == f"mkdir -p {work_dir}"
        # The group gets the pinned runtime, and the runner runs on it.
        assert runtime.installs == [sandbox]
        assert runner[0].startswith(f"cd {work_dir} && {runtime.python} sandbox_runner.py request.json result.json")
        # Room for one runner an earlier /verify left running in the group, then this one.
        assert runner[1]["timeout_s"] == 2 * runner_timeout_s(30.0)
        # The thread caps a fresh sandbox of the same resources starts with.
        assert runner[1]["env"] == cpu_cap_env(1)
        # Nothing was started for the grade, and the group is left for its owner to stop.
        assert provider.specs == [] and provider.closed == []

    @pytest.mark.asyncio
    async def test_a_retry_grades_on_the_copy_the_first_attempt_uploaded(self, database):
        provider = ScriptedProvider(execution=SandboxExecResult(stdout=None, stderr="Killed", return_code=137))
        sandbox = await lent_sandbox(provider)
        delivered = LentDelivery()

        for _ in range(2):
            with pytest.raises(SandboxVerificationError):
                await grade_lent(sandbox, database, delivered=delivered)

        (first_dir, first), (_second_dir, second) = requests_in_order(provider)
        assert database_uploads(provider) == [(database, f"{first_dir}/TestDB.sqlite")]
        assert (first["database"], second["database"]) == ("TestDB.sqlite", f"{first_dir}/TestDB.sqlite")
        assert first["delete_database"] is second["delete_database"] is False

    @pytest.mark.asyncio
    async def test_an_upload_that_failed_is_tried_again_by_the_retry(self, database):
        provider = FirstUploadFails()
        sandbox = await lent_sandbox(provider)
        delivered = LentDelivery()

        with pytest.raises(SandboxVerificationError):
            await grade_lent(sandbox, database, delivered=delivered)
        assert delivered.database is None
        assert await grade_lent(sandbox, database, delivered=delivered) == SqliteGrade(match=True, error=None)

        [(_first_dir, _first), (second_dir, second)] = requests_in_order(provider)
        assert database_uploads(provider) == [(database, f"{second_dir}/TestDB.sqlite")]
        assert second["database"] == "TestDB.sqlite" and delivered.database == f"{second_dir}/TestDB.sqlite"

    @pytest.mark.asyncio
    async def test_a_copy_cut_short_is_uploaded_again_by_the_retry(self, tmp_path, database):
        """An upload that reports success but writes half the file fails the real runner; the retry uploads again."""

        class CutsFirstUploadShort(AsyncSandbox):
            def __init__(self, provider: dict) -> None:
                super().__init__(provider)
                self.database_uploads: list[str] = []

            async def upload(self, local_path: Path, remote_path: str) -> None:
                if remote_path.endswith(".sqlite"):
                    self.database_uploads.append(remote_path)
                    if len(self.database_uploads) == 1:
                        Path(remote_path).write_bytes(local_path.read_bytes()[: local_path.stat().st_size // 2])
                        return
                await super().upload(local_path, remote_path)

        sandbox = CutsFirstUploadShort({"local": {}})
        await sandbox.start(SandboxSpec())
        config = BirdSqlSandboxConfig(python=sys.executable, work_dir=str(tmp_path / "work"), memory_limit_mib=None)
        delivered = LentDelivery()

        async def attempt() -> SqliteGrade:
            return await grade_in_lent_sandbox(
                sandbox,
                config=config,
                database=database,
                db_id="TestDB",
                gold_sql="SELECT x FROM t",
                pred_sql="SELECT x FROM t ORDER BY x DESC",
                sql_execution_timeout_s=10.0,
                delivered=delivered,
            )

        try:
            with pytest.raises(SandboxVerificationError) as raised:
                await attempt()
            assert raised.value.failure_kind == VERIFIER_ERROR
            grade = await attempt()
        finally:
            await sandbox.stop()

        assert (grade.match, grade.error) == (True, None)
        # The retry found the copy short and uploaded the database again, over the copy it then graded.
        assert sandbox.database_uploads == [delivered.database, delivered.database]
        assert Path(delivered.database).stat().st_size == database.stat().st_size

    @pytest.mark.asyncio
    async def test_a_group_that_has_the_runtime_is_not_given_it_again(self, database, runtime):
        runtime.installed = True

        await grade_lent(await lent_sandbox(ScriptedProvider()), database)

        assert runtime.installs == []

    @pytest.mark.asyncio
    async def test_a_runtime_that_cannot_be_installed_is_provider_unavailable(self, database, runtime):
        runtime.error = RuntimeError("Installing the bird-sql-grader Python runtime failed with 2")
        provider = ScriptedProvider()

        with pytest.raises(SandboxVerificationError) as raised:
            await grade_lent(await lent_sandbox(provider), database)

        assert raised.value.failure_kind == PROVIDER_UNAVAILABLE and "failed with 2" in str(raised.value)
        assert isinstance(raised.value.__cause__, GraderRuntimeError)
        assert not any("sandbox_runner.py" in command for command, _ in provider.commands)

    @pytest.mark.asyncio
    async def test_a_failed_database_upload_is_provider_unavailable_and_runs_no_query(self, database):
        provider = ScriptedProvider(upload_error=OSError("disk full"))

        with pytest.raises(SandboxVerificationError) as raised:
            await grade_lent(await lent_sandbox(provider), database)

        assert raised.value.failure_kind == PROVIDER_UNAVAILABLE and "disk full" in str(raised.value)
        assert not any("sandbox_runner.py" in command for command, _ in provider.commands)
        assert provider.closed == []

    @pytest.mark.parametrize(
        ("pred_sql", "expected"),
        [
            ("SELECT x FROM t ORDER BY x DESC", SqliteGrade(match=True, error=None)),
            ("SELECT x FROM t WHERE x > 1", SqliteGrade(match=False, error=None)),
            ("DROP TABLE t", SqliteGrade(match=False, error="pred_sql_error")),
        ],
    )
    @pytest.mark.asyncio
    async def test_the_real_runner_grades_in_a_held_local_sandbox(self, tmp_path, database, pred_sql, expected):
        """The real runner grades a database copy in a sandbox that stays up (the local provider, in tests)."""
        sandbox = AsyncSandbox({"local": {}})
        await sandbox.start(SandboxSpec())
        try:
            grade = await grade_in_lent_sandbox(
                sandbox,
                config=BirdSqlSandboxConfig(
                    python=sys.executable, work_dir=str(tmp_path / "work"), memory_limit_mib=None
                ),
                database=database,
                db_id="TestDB",
                gold_sql="SELECT x FROM t",
                pred_sql=pred_sql,
                sql_execution_timeout_s=10.0,
            )
        finally:
            await sandbox.stop()
        assert (grade.match, grade.error) == (expected.match, expected.error)
        assert grade.sqlite_version == sqlite3.sqlite_version
        # The uploaded copy stays for a retry, and the writing query never reached it or the original.
        [copy] = (tmp_path / "work").glob("*/TestDB.sqlite")
        assert sqlite3.connect(str(copy)).execute("SELECT count(*) FROM t").fetchone() == (3,)
        assert sqlite3.connect(str(database)).execute("SELECT count(*) FROM t").fetchone() == (3,)


def test_a_runtime_baked_into_the_image_stays_found_when_dependencies_change(monkeypatch):
    """The grader's runtime has no packages, so its directory depends on the CPython build alone."""
    directories = set()
    for pins in ((), ("aiohttp==3.0.0",), ("aiohttp==3.14.5", "pydantic==2.0.0")):
        monkeypatch.setattr("nemo_gym.agents.utils.sandbox_python._agent_environment_pins", lambda pins=pins: pins)
        directories.add(dataclasses.replace(PINNED_RUNTIME).directory)
    assert directories == {PINNED_RUNTIME.directory}


def test_the_memory_cap_must_stay_below_the_sandbox_memory():
    with pytest.raises(ValueError, match="memory_limit_mib"):
        BirdSqlSandboxConfig(resources={"memory_mib": 2048}, memory_limit_mib=2048)
    assert BirdSqlSandboxConfig(resources={"memory_mib": 4096}, memory_limit_mib=3072).memory_limit_mib == 3072


class TestProbe:
    """The startup probe grades a known answer through the real runner on the local provider (tests only)."""

    @staticmethod
    async def probe(tmp_path: Path, database: Path, **config) -> str:
        config = BirdSqlSandboxConfig(
            python=sys.executable, work_dir=str(tmp_path / "work"), memory_limit_mib=None, **config
        )
        return await probe_sandbox(
            provider={"local": {}},
            config=config,
            database=database,
            db_id="TestDB",
            sql_execution_timeout_s=10.0,
            metadata={},
        )

    @pytest.mark.asyncio
    async def test_returns_the_sqlite_version_the_image_grades_with(self, tmp_path, database):
        assert await self.probe(tmp_path, database) == sqlite3.sqlite_version
        assert database.exists(), "only the uploaded copy is deleted"

    @pytest.mark.asyncio
    async def test_a_databases_dir_without_the_database_fails(self, tmp_path, database):
        with pytest.raises(SandboxVerificationError) as raised:
            await self.probe(tmp_path, database, databases_dir=str(tmp_path / "absent"))
        assert raised.value.failure_kind == VERIFIER_ERROR
        assert "is missing in the sandbox" in str(raised.value)
