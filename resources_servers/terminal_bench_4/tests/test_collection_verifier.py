# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import re
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nemo_gym.sandbox import SandboxExecResult
from resources_servers.terminal_bench_4.collection import collect
from resources_servers.terminal_bench_4.task import TaskSettings
from resources_servers.terminal_bench_4.verifier import (
    RewardFileEmptyError,
    RewardFileNotFoundError,
    VerifierOutputParseError,
    VerifierStatusUnknownError,
    parse_reward,
    parse_test_counts,
    parse_test_results,
    read_test_output,
    restore,
    run_verifier,
)


class FilesystemSandbox:
    """Exercise real tar and shell transfers against isolated temporary trees."""

    def __init__(self, root):
        self.root = root
        self.commands = []
        for name in ["app", "logs/artifacts", "logs/agent", "logs/verifier", "tests", "tmp", "evidence"]:
            (root / name).mkdir(parents=True, exist_ok=True)

    def path(self, path):
        return self.root / path.lstrip("/")

    async def exec(self, command, **kwargs):
        self.commands.append((command, kwargs))
        # Only replace the controlled virtual container roots used by fixtures.
        translated = re.sub(
            r"/(app|logs|tests|tmp|evidence)(?=/|\s|[\x27\x22;]|$)", lambda m: str(self.root / m[1]), command
        )
        process = await asyncio.create_subprocess_shell(
            translated, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        return SimpleNamespace(
            return_code=process.returncode,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
        )

    async def upload(self, source, target):
        self.path(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, self.path(target))

    async def download(self, source, target):
        shutil.copy2(self.path(source), target)


def environment(tmp_path, cfg):
    main = FilesystemSandbox(tmp_path / "main")
    sidecar = FilesystemSandbox(tmp_path / "sidecar")
    env = SimpleNamespace(
        main=main,
        config=SimpleNamespace(default_exec_timeout_s=64800),
        task=SimpleNamespace(config=cfg),
        stopped=False,
        stop_main=None,
    )

    def sandbox(service=None):
        return main if service in (None, "main") else sidecar

    async def execute(command, service=None, timeout_sec=None, user=None, env=None):
        if service not in (None, "main"):
            assert instance.stopped, "sidecar evidence was collected before main stopped"
        return await sandbox(service).exec(command, timeout_s=timeout_sec, user=user, env=env)

    async def stop_main():
        instance.stopped = True

    instance = env
    env.sandbox = sandbox
    env.exec = execute
    env.stop_main = stop_main
    return env, main, sidecar


async def test_known_positive_main_sidecar_and_conventional_artifacts_restore(tmp_path):
    cfg = TaskSettings.model_validate(
        {
            "environment": {"docker_image": "agent"},
            "verifier": {
                "environment": {"docker_image": "verifier"},
                "collect": [
                    {"command": "echo main-hook > /app/output/hook.txt"},
                    {"service": "db", "command": "echo sidecar-hook > /evidence/hook.txt"},
                    {"service": "db", "command": "exit 9"},
                ],
            },
            "artifacts": [
                {"source": "/app/output", "destination": "saved", "exclude": ["*.tmp"]},
                {"source": "/evidence", "service": "db"},
                "/app/optional.dat",
            ],
        }
    )
    env, main, sidecar = environment(tmp_path / "agent", cfg)
    main.path("/app/output").mkdir()
    main.path("/app/output/answer.txt").write_text("42")
    main.path("/app/output/ignored.tmp").write_text("exclude me")
    main.path("/logs/artifacts/report.txt").write_text("conventional")
    sidecar.path("/evidence/state.txt").write_text("trusted-sidecar")
    diagnostics = []
    manifest = await collect(env, tmp_path / "artifacts", diagnostics)
    assert (tmp_path / "artifacts/saved/answer.txt").read_text() == "42"
    assert not (tmp_path / "artifacts/saved/ignored.tmp").exists()
    assert (tmp_path / "artifacts/evidence/state.txt").read_text() == "trusted-sidecar"
    assert any(x["status"] == "failed" and x["source"] == "/app/optional.dat" for x in manifest)
    assert any(x.get("return_code") == 9 for x in diagnostics)
    verifier, target, _ = environment(tmp_path / "verifier", cfg)
    target.path("/app/output").mkdir()
    target.path("/app/output/stale.txt").write_text("must be removed")
    await restore(verifier, tmp_path / "artifacts")
    assert target.path("/app/output/answer.txt").read_text() == "42"
    assert target.path("/app/output/hook.txt").read_text().strip() == "main-hook"
    assert target.path("/evidence/hook.txt").read_text().strip() == "sidecar-hook"
    assert target.path("/logs/artifacts/report.txt").read_text() == "conventional"
    assert not target.path("/app/output/stale.txt").exists()
    assert not target.path("/saved").exists()
    # Baked-in tests validate bytes from every transfer channel. The test file
    # is immutable input; native verification must never upload task-side tests.
    script = target.path("/tests/test.sh")
    script.write_text(
        "#!/bin/sh\n"
        + "\n".join(
            [
                f'test "$(cat {target.path("/app/output/answer.txt")})" = 42 &&',
                f'test "$(cat {target.path("/evidence/state.txt")})" = trusted-sidecar &&',
                f'test "$(cat {target.path("/logs/artifacts/report.txt")})" = conventional &&',
                f"echo 1 > {target.path('/logs/verifier/reward.txt')}",
            ]
        )
        + "\n"
    )
    result = await run_verifier(verifier, tmp_path / "result", diagnostics)
    assert result == {"rewards": {"reward": 1.0}}
    assert not list(main.root.glob("tmp/.nemo-gym-*"))
    assert not list(target.root.glob("tmp/.nemo-gym-*"))


async def test_failed_convention_probe_preserves_directory_for_restore(tmp_path):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "agent"}, "verifier": {"environment": {"docker_image": "verifier"}}}
    )
    env, main, _ = environment(tmp_path / "agent", cfg)
    artifacts = tmp_path / "artifacts"
    # This is the host layout created by prepare_session, matching the reference.
    (artifacts / "logs/artifacts").mkdir(parents=True)
    execute = env.exec

    async def failed_probe(command, **kwargs):
        if command == "test -d /logs/artifacts":
            return SimpleNamespace(return_code=1, stderr="operation not permitted")
        return await execute(command, **kwargs)

    async def sdk_file_download(source, target):
        # The provider's file API returns empty bytes when asked for a directory.
        target.write_bytes(b"")

    env.exec = failed_probe
    main.download = sdk_file_download
    manifest = await collect(env, artifacts, [])
    assert manifest[0]["status"] == "failed"
    assert (artifacts / "logs/artifacts").is_dir()
    verifier, target, _ = environment(tmp_path / "verifier", cfg)
    await restore(verifier, artifacts)
    assert target.path("/logs/artifacts").is_dir()


async def test_colliding_host_destinations_keep_first(tmp_path):
    cfg = TaskSettings.model_validate(
        {
            "environment": {"docker_image": "agent"},
            "verifier": {"environment": {"docker_image": "verifier"}},
            "artifacts": [
                {"source": "/app/one.txt", "destination": "same.txt"},
                {"source": "/app/two.txt", "destination": "same.txt"},
            ],
        }
    )
    env, main, _ = environment(tmp_path / "agent", cfg)
    main.path("/app/one.txt").write_text("first")
    main.path("/app/two.txt").write_text("second")
    records = await collect(env, tmp_path / "artifacts", [])
    assert (tmp_path / "artifacts/same.txt").read_text() == "first"
    assert records[-1]["status"] == "skipped"


@pytest.mark.parametrize("text,expected", [("0", 0), ("1", 1), ("0.5", 0.5), ("-1", -1)])
def test_text_reward(tmp_path, text, expected):
    (tmp_path / "reward.txt").write_text(text)
    assert parse_reward(tmp_path) == {"reward": expected}


@pytest.mark.parametrize("text", ["NaN", "Infinity", "not a number"])
def test_malformed_text_reward(tmp_path, text):
    (tmp_path / "reward.txt").write_text(text)
    with pytest.raises(VerifierOutputParseError):
        parse_reward(tmp_path)


@pytest.mark.parametrize("text", ['{"reward":NaN}', '{"reward":1e309}', '{"reward":"1"}', "[1]", "1", "{broken"])
def test_malformed_json_has_precedence_over_valid_text(tmp_path, text):
    (tmp_path / "reward.txt").write_text("1")
    (tmp_path / "reward.json").write_text(text)
    with pytest.raises(VerifierOutputParseError):
        parse_reward(tmp_path)


def test_zero_json_precedence_empty_and_missing(tmp_path):
    with pytest.raises(RewardFileNotFoundError):
        parse_reward(tmp_path)
    (tmp_path / "reward.txt").write_text("1")
    (tmp_path / "reward.json").write_text("")
    with pytest.raises(RewardFileEmptyError):
        parse_reward(tmp_path)
    (tmp_path / "reward.json").write_text(json.dumps({"reward": 0}))
    assert parse_reward(tmp_path) == {"reward": 0}


async def test_verifier_nonzero_exit_with_official_zero_is_completed(tmp_path):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"environment": {"docker_image": "v"}}}
    )
    env, main, _ = environment(tmp_path / "verifier", cfg)
    main.path("/tests/test.sh").write_text(f"#!/bin/sh\necho 0 > {main.path('/logs/verifier/reward.txt')}\nexit 4\n")
    diagnostics = []
    assert await run_verifier(env, tmp_path / "result", diagnostics) == {"rewards": {"reward": 0}}
    assert diagnostics[0]["return_code"] == 4


async def test_verifier_without_reward_still_keeps_its_logs(tmp_path):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"environment": {"docker_image": "v"}}}
    )
    env, main, _ = environment(tmp_path / "verifier", cfg)
    logs = main.path("/logs/verifier")
    main.path("/tests/test.sh").write_text(f"#!/bin/sh\necho 'worker setup failed' > {logs}/why.txt\nexit 70\n")
    diagnostics = []
    with pytest.raises(RewardFileNotFoundError):
        await run_verifier(env, tmp_path / "result", diagnostics)
    assert (tmp_path / "result/verifier/why.txt").read_text() == "worker setup failed\n"
    assert diagnostics[0]["return_code"] == 70


async def test_missing_reward_log_recovery_stops_at_the_verifier_deadline(tmp_path):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"environment": {"docker_image": "v"}}}
    )
    env, main, _ = environment(tmp_path / "verifier", cfg)
    main.path("/tests/test.sh").write_text("#!/bin/sh\nexit 70\n")

    async def stalled(source, target):
        await asyncio.Event().wait()

    main.download = stalled
    diagnostics = []
    started = asyncio.get_running_loop().time()
    with pytest.raises(RewardFileNotFoundError):
        # The outer bound only keeps a regression from hanging the suite.
        await asyncio.wait_for(run_verifier(env, tmp_path / "result", diagnostics, timeout_sec=0.5), 10)
    assert asyncio.get_running_loop().time() - started < 5
    transfer = [entry for entry in diagnostics if entry.get("operation") == "verifier_artifact_transfer"]
    assert transfer and transfer[0]["exception_type"] == "TimeoutError"


@pytest.mark.parametrize(
    "report,expected",
    [
        ({"results": {"summary": {"tests": 96, "passed": 95, "failed": 1}}}, (95, 96, 1, 0)),
        ({"results": {"summary": {"tests": 96, "passed": 3, "failed": 93}}}, (3, 96, 93, 0)),
        ({"results": {"summary": {"tests": 0, "passed": 0, "failed": 0}}}, (0, 0, 0, 0)),
        (
            {"results": {"summary": {"tests": 6, "passed": 1, "failed": 1, "skipped": 2, "pending": 1, "other": 1}}},
            (1, 6, 1, 2),
        ),
    ],
)
def test_ctrf_counts_use_canonical_summary_without_adding_repeated_runs(tmp_path, report, expected):
    (tmp_path / "ctrf.json").write_text(json.dumps(report))
    (tmp_path / "ctrf_1.json").write_text(json.dumps(report))
    (tmp_path / "trace_results.json").write_text(json.dumps({"total_cases": 20, "passed_cases": 0}))
    counts = parse_test_counts(tmp_path, []).model_dump()
    assert counts == dict(
        zip(("num_tests_passed", "num_tests_total", "num_tests_failed", "num_tests_skipped"), expected)
    )


@pytest.mark.parametrize("total,passed", [(96, 95), (96, 3), (0, 0)])
def test_trace_case_counts(tmp_path, total, passed):
    (tmp_path / "trace_results.json").write_text(json.dumps({"total_cases": total, "passed_cases": passed}))
    counts = parse_test_counts(tmp_path, [])
    assert counts.num_tests_total == total
    assert counts.num_tests_passed == passed
    assert counts.num_tests_failed == total - passed
    assert counts.num_tests_skipped == 0


@pytest.mark.parametrize(
    "filename,report",
    [
        ("ctrf.json", "{broken"),
        ("ctrf.json", "[]"),
        ("ctrf.json", '{"results":{"summary":null}}'),
        ("ctrf.json", '{"results":{"summary":{"tests":96,"passed":95,"failed":2}}}'),
        ("ctrf.json", '{"results":{"summary":{"tests":1,"passed":true,"failed":0}}}'),
        ("ctrf.json", '{"results":{"summary":{"tests":1,"passed":1.0,"failed":0}}}'),
        ("ctrf.json", '{"results":{"summary":{"tests":1,"passed":1,"failed":-1}}}'),
        ("trace_results.json", '{"total_cases":1,"passed_cases":2}'),
        ("trace_results.json", '{"total_cases":"96","passed_cases":95}'),
        ("trace_results.json", "{}"),
    ],
)
async def test_invalid_test_report_preserves_official_reward(tmp_path, filename, report):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"environment": {"docker_image": "v"}}}
    )
    env, main, _ = environment(tmp_path / "verifier", cfg)
    main.path(f"/logs/verifier/{filename}").write_text(report)
    main.path("/tests/test.sh").write_text(f"#!/bin/sh\necho 1 > {main.path('/logs/verifier/reward.txt')}\n")
    diagnostics = []
    result = await run_verifier(env, tmp_path / "result", diagnostics)
    assert result == {"rewards": {"reward": 1.0}}
    assert any(item.get("source") == filename and "error" in item for item in diagnostics)


async def test_verifier_downloads_counts_even_when_official_reward_is_zero(tmp_path):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"environment": {"docker_image": "v"}}}
    )
    env, main, _ = environment(tmp_path / "verifier", cfg)
    report = {"results": {"summary": {"tests": 96, "passed": 95, "failed": 1, "skipped": 0}}}
    main.path("/logs/verifier/ctrf.json").write_text(json.dumps(report))
    main.path("/tests/test.sh").write_text(f"#!/bin/sh\necho 0 > {main.path('/logs/verifier/reward.txt')}\nexit 1\n")
    result = await run_verifier(env, tmp_path / "result", [])
    assert result == {
        "rewards": {"reward": 0.0},
        "num_tests_passed": 95,
        "num_tests_total": 96,
        "num_tests_failed": 1,
        "num_tests_skipped": 0,
    }
    assert json.loads((tmp_path / "result/verifier/ctrf.json").read_text()) == report


async def test_verifier_timeout_does_not_promote_partial_reward(tmp_path, monkeypatch):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"timeout_sec": 0.01, "environment": {"docker_image": "v"}}}
    )

    async def execute(*args, **kwargs):
        await asyncio.Event().wait()

    env = SimpleNamespace(
        config=SimpleNamespace(default_exec_timeout_s=64800), task=SimpleNamespace(config=cfg), exec=execute, main=None
    )
    from resources_servers.terminal_bench_4 import verifier

    download = AsyncMock()
    monkeypatch.setattr(verifier, "download_dir", download)
    # The verifier ran past its own deadline: Terminal-Bench scores that 0.
    with pytest.raises(verifier.VerifierTimeoutError, match="preparation"):
        await run_verifier(env, tmp_path, [])
    download.assert_not_awaited()


async def test_verifier_timeout_override_replaces_the_package_timeout(tmp_path, monkeypatch):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"timeout_sec": 3600, "environment": {"docker_image": "v"}}}
    )

    async def execute(*args, **kwargs):
        await asyncio.Event().wait()

    env = SimpleNamespace(
        config=SimpleNamespace(default_exec_timeout_s=64800), task=SimpleNamespace(config=cfg), exec=execute, main=None
    )
    from resources_servers.terminal_bench_4 import verifier

    monkeypatch.setattr(verifier, "download_dir", AsyncMock())
    with pytest.raises(verifier.VerifierTimeoutError, match="preparation"):
        await run_verifier(env, tmp_path, [], timeout_sec=0.01)


async def test_a_provider_timeout_within_the_budget_is_not_a_verifier_timeout(tmp_path, monkeypatch):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"timeout_sec": 3600, "environment": {"docker_image": "v"}}}
    )

    async def execute(*args, **kwargs):
        raise TimeoutError("provider RPC timed out")

    env = SimpleNamespace(
        config=SimpleNamespace(default_exec_timeout_s=64800), task=SimpleNamespace(config=cfg), exec=execute, main=None
    )
    from resources_servers.terminal_bench_4 import verifier

    download = AsyncMock()
    monkeypatch.setattr(verifier, "download_dir", download)
    with pytest.raises(VerifierStatusUnknownError) as raised:
        await run_verifier(env, tmp_path, [])
    assert isinstance(raised.value.__cause__, TimeoutError)
    assert str(raised.value.__cause__) == "provider RPC timed out"
    download.assert_not_awaited()


@pytest.mark.parametrize("failing", ["chmod", "/tests/test.sh"])
async def test_a_sandbox_without_a_command_outcome_is_not_a_missing_reward(tmp_path, monkeypatch, failing):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"environment": {"docker_image": "v"}}}
    )

    async def execute(command, **kwargs):
        if command.startswith(failing):
            return SandboxExecResult(stdout=None, stderr="no command outcome", return_code=125, error_type="sandbox")
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    env = SimpleNamespace(
        config=SimpleNamespace(default_exec_timeout_s=64800), task=SimpleNamespace(config=cfg), exec=execute, main=None
    )
    from resources_servers.terminal_bench_4 import verifier

    download = AsyncMock()
    monkeypatch.setattr(verifier, "download_dir", download)
    with pytest.raises(RuntimeError, match="no confirmed command outcome.*sandbox.*no command outcome"):
        await run_verifier(env, tmp_path, [])
    download.assert_not_awaited()


async def test_transfer_fallbacks_preserve_file_bytes_and_empty_directories(tmp_path):
    from resources_servers.terminal_bench_4.transfers import download_dir, upload_dir

    box = FilesystemSandbox(tmp_path / "sandbox")
    local = tmp_path / "source"
    (local / "empty").mkdir(parents=True)
    (local / "file.txt").write_bytes(b"\x00payload\xff")
    execute = box.exec

    async def without_tar(command, **kwargs):
        if "tar -xzf" in command or command.startswith("tar -czf"):
            return SimpleNamespace(return_code=1, stdout="", stderr="tar unavailable")
        result = await execute(command, **kwargs)
        if command.startswith("find "):
            result.stdout = result.stdout.replace(str(box.root), "")
        return result

    box.exec = without_tar
    await upload_dir(box, local, "/app/output")
    assert box.path("/app/output/file.txt").read_bytes() == b"\x00payload\xff"
    assert box.path("/app/output/empty").is_dir()
    await download_dir(box, "/app/output", tmp_path / "copied")
    assert (tmp_path / "copied/file.txt").read_bytes() == b"\x00payload\xff"
    with pytest.raises(RuntimeError, match="archive"):
        await download_dir(box, "/app/output", tmp_path / "excluded", exclude=["*.tmp"])
    with pytest.raises(RuntimeError, match="list"):
        await download_dir(box, "/app/missing", tmp_path / "missing")


async def test_collection_skips_only_unsafe_entries_and_keeps_the_rest(tmp_path):
    cfg = TaskSettings.model_validate(
        {
            "environment": {"docker_image": "a"},
            "verifier": {"environment": {"docker_image": "v"}},
            "artifacts": ["/app/output"],
        }
    )
    env, main, _ = environment(tmp_path / "agent", cfg)
    output = main.path("/app/output")
    (output / "sub").mkdir(parents=True)
    (output / "sub/result.txt").write_text("answer")
    (output / "inside").symlink_to("sub/result.txt")
    (output / "solution").symlink_to("/etc/passwd")
    (output / "escape").symlink_to("../../tests")
    # A hard link to a refused symlink must not bring the outside link back.
    os.link(output / "solution", output / "solution-hardlink", follow_symlinks=False)
    os.mkfifo(output / "pipe")
    (output / "tool").write_text("#!/bin/sh\n")
    (output / "tool").chmod(0o6755)

    records = await collect(env, tmp_path / "artifacts", [])

    copied = tmp_path / "artifacts/app/output"
    assert (copied / "sub/result.txt").read_text() == "answer"
    assert (copied / "inside").is_symlink() and (copied / "inside").read_text() == "answer"
    for name in ("solution", "solution-hardlink", "escape", "pipe"):
        assert not (copied / name).exists() and not (copied / name).is_symlink()
    assert (copied / "tool").stat().st_mode & 0o7777 == 0o755
    record = next(record for record in records if record["source"] == "/app/output")
    assert record["status"] == "ok"
    assert len(record["refused"]) >= 3


async def test_restore_file_and_best_effort_collection_errors(tmp_path):
    cfg = TaskSettings.model_validate(
        {
            "environment": {"docker_image": "a"},
            "verifier": {"environment": {"docker_image": "v"}, "collect": [{"command": "failing-hook"}]},
            "artifacts": ["/app/output.txt", {"source": "/evidence/state.txt", "service": "db"}],
        }
    )
    env, main, sidecar = environment(tmp_path / "agent", cfg)
    main.path("/app/output.txt").write_text("file-data")
    sidecar.path("/evidence/state.txt").write_text("sidecar-data")
    original = env.exec

    async def execute(command, **kwargs):
        if command == "failing-hook" or command.startswith("test -d /app"):
            raise RuntimeError("optional hook/probe failed")
        return await original(command, **kwargs)

    async def stop():
        env.stopped = True
        raise RuntimeError("main stop failed")

    env.exec = execute
    env.stop_main = stop
    diagnostics = []
    records = await collect(env, tmp_path / "artifacts", diagnostics)
    assert records[1]["type"] == "file" and records[1]["status"] == "ok"
    assert {d["operation"] for d in diagnostics} == {"collect_hook", "stop_main"}
    verifier, box, _ = environment(tmp_path / "verifier", cfg)
    await restore(verifier, tmp_path / "artifacts")
    assert box.path("/app/output.txt").read_text() == "file-data"
    assert box.path("/evidence/state.txt").read_text() == "sidecar-data"


async def test_run_verifier_inlines_bounded_test_output_and_ctrf_test_results(tmp_path):
    cfg = TaskSettings.model_validate(
        {"environment": {"docker_image": "a"}, "verifier": {"environment": {"docker_image": "v"}}}
    )
    env, main, _ = environment(tmp_path / "verifier", cfg)
    report = {
        "results": {
            "summary": {"tests": 2, "passed": 1, "failed": 1, "skipped": 0},
            "tests": [
                {"name": "test_ok", "status": "passed", "message": "ignored on pass"},
                {
                    "name": "test_fail",
                    "status": "failed",
                    "message": "AssertionError: expected 42",
                    "trace": "Traceback: line 12",
                },
            ],
        }
    }
    main.path("/logs/verifier/ctrf.json").write_text(json.dumps(report))
    main.path("/tests/test.sh").write_text(
        f"#!/bin/sh\necho 'FAILED test_fail: expected 42'\necho 0 > {main.path('/logs/verifier/reward.txt')}\nexit 1\n"
    )
    result = await run_verifier(env, tmp_path / "result", [])
    assert result["rewards"] == {"reward": 0.0}
    assert result["num_tests_passed"] == 1
    assert result["num_tests_failed"] == 1
    assert "FAILED test_fail: expected 42" in result["test_output"]
    assert result["test_results"] == [
        {
            "name": "test_fail",
            "status": "failed",
            "message": "AssertionError: expected 42",
            "trace": "Traceback: line 12",
        },
        {"name": "test_ok", "status": "passed"},
    ]


def test_read_test_output_truncates_middle_and_skips_blank(tmp_path):
    assert read_test_output(tmp_path, []) is None
    (tmp_path / "test-stdout.txt").write_text("   \n\t  ")
    assert read_test_output(tmp_path, []) is None
    (tmp_path / "test-stdout.txt").write_text("HEAD" * 100 + "MID" * 100 + "TAIL" * 100)
    out = read_test_output(tmp_path, [], max_chars=200)
    assert out is not None
    assert out.startswith("HEAD")
    assert out.endswith("TAIL")
    assert "truncated" in out


def test_parse_test_results_prioritizes_failures_under_byte_cap(tmp_path):
    tests = [{"name": f"test_pass_{i}", "status": "passed"} for i in range(50)]
    tests.append({"name": "test_critical_failure", "status": "failed", "message": "boom"})
    (tmp_path / "ctrf.json").write_text(json.dumps({"results": {"tests": tests}}))
    kept = parse_test_results(tmp_path, [], max_bytes=200)
    assert kept is not None
    assert kept[0] == {"name": "test_critical_failure", "status": "failed", "message": "boom"}
    assert len(kept) < len(tests)
