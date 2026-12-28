# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf
from pytest import MonkeyPatch, raises

from nemo_gym.config.global_config import scoped_global_config_dict
from nemo_gym.core.failure_kinds import PROVIDER_REQUEST_FAILED, PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxExecResult, SandboxSpec
from nemo_gym.sandbox.python_runtime import SandboxPythonRuntime, SandboxRuntimeInstallError
from nemo_gym.verification import python_verifier
from nemo_gym.verification.python_verifier import (
    PythonVerifier,
    PythonVerifierError,
    VerifierRuntimeBuildError,
    VerifierSetupError,
)
from nemo_gym.verification.sandbox_verification import SandboxVerificationError


async def test_standalone_grader_returns_results_and_child_timeout_in_one_held_sandbox(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    grader = tmp_path / "string_match.py"
    grader.write_text(
        "import time\n"
        "def grade(request):\n"
        "    time.sleep(request.get('delay', 0))\n"
        "    return {'reward': float(request['answer'] == request['expected'])}\n"
    )
    runtime = AsyncMock(spec=SandboxPythonRuntime)
    runtime.is_installed.return_value = True
    runtime.python, runtime.directory = sys.executable, str(tmp_path)
    verifier = PythonVerifier(grader, runtime)
    access = SandboxAccess.model_validate(
        {"connection": {"provider_config_ref": "test", "descriptor": {"id": "held"}}, "workdir": str(tmp_path)}
    )
    async with AsyncSandbox({"local": {}}) as sandbox:
        await sandbox.start(SandboxSpec())
        loan = AsyncMock(wraps=sandbox)
        loan.disconnect = AsyncMock()
        monkeypatch.setattr(python_verifier, "borrow", AsyncMock(return_value=loan))

        async def grade(answer: str, delay: int = 0) -> dict:
            return await verifier.run(
                {"answer": answer, "expected": "x", "delay": delay}, access=access, timeout_s=0.2
            )

        assert await grade("x") == {"reward": 1.0}
        with raises(PythonVerifierError) as expired:
            await grade("x", delay=2)
        assert expired.value.outcome == "timeout"
        assert await grade("y") == {"reward": 0.0}
        assert list((tmp_path / "checks").iterdir()) == []

        async def lose_connection_during_cleanup(command: str, **kwargs: Any) -> SandboxExecResult:
            if command.startswith("rm "):
                raise ConnectionError("provider unavailable during cleanup")
            return await sandbox.exec(command, **kwargs)

        loan.exec = lose_connection_during_cleanup
        with raises(SandboxVerificationError, match="cleanup") as failed:
            await grade("x")
        assert failed.value.failure_kind == PROVIDER_REQUEST_FAILED
        assert loan.disconnect.await_count == 4


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ({"outcome": "timeout"}, "timeout"),
        ({"outcome": "crashed"}, "crashed"),
        ({"outcome": "error", "error": "x"}, "error"),
    ],
)
def test_a_child_outcome_other_than_a_grade_is_a_grader_error(outcome: dict, expected: str) -> None:
    with raises(PythonVerifierError) as failed:
        python_verifier._grade_value(outcome)
    assert failed.value.outcome == expected


@pytest.mark.parametrize("outcome", [{"outcome": "checked", "value": 1.0}, {"outcome": "error"}, ["checked"]])
def test_a_malformed_child_outcome_is_not_a_grade(outcome: object) -> None:
    with raises(ValueError, match="invalid Python verifier outcome"):
        python_verifier._grade_value(outcome)


def test_only_a_provider_this_server_cannot_load_makes_a_borrow_failure_permanent() -> None:
    config = OmegaConf.create({"sandbox": {"local": {}}, "unknown": {"no_such_provider": {}}})
    with scoped_global_config_dict(config):
        assert python_verifier._borrow_config_error("sandbox", ImportError("the provider SDK is not installed"))
        assert not python_verifier._borrow_config_error("sandbox", RuntimeError("connection reset"))
        assert not python_verifier._borrow_config_error("sandbox", ValueError("the sandbox is gone"))
        assert python_verifier._borrow_config_error("missing", ValueError("no such provider block"))
        assert python_verifier._borrow_config_error("unknown", TypeError("unknown provider"))


async def test_a_failed_disconnect_is_logged_and_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    sandbox = AsyncMock()
    sandbox.disconnect.side_effect = ConnectionError("gone")
    with caplog.at_level(logging.WARNING, logger=python_verifier.LOG.name):
        await python_verifier._disconnect(sandbox)
    assert "Could not disconnect" in caplog.text


class _Runtime:
    def __init__(self, *, archives_error: Exception | None = None, install_error: Exception | None = None) -> None:
        self.archives_error, self.install_error, self.installed = archives_error, install_error, False

    async def is_installed(self, sandbox: Any) -> bool:
        return self.installed

    async def archives(self, platform: Any) -> tuple[Path, Path]:
        if self.archives_error is not None:
            raise self.archives_error
        return Path("python.tar.gz"), Path("packages.tar.gz")

    async def install(self, sandbox: Any, *, timeout_s: float, platform: Any) -> None:
        if self.install_error is not None:
            raise self.install_error
        self.installed = True


@pytest.mark.parametrize(
    ("probe_error", "archives_error", "install_error", "raised"),
    [
        (None, OSError("disk full"), None, VerifierRuntimeBuildError),
        (None, SandboxRuntimeInstallError("no runtime for this platform"), None, VerifierSetupError),
        (None, None, SandboxRuntimeInstallError("tar: not found", return_code=127), VerifierSetupError),
        (None, None, SandboxRuntimeInstallError("exec timed out", error_type="timeout"), SandboxVerificationError),
        (None, None, SandboxRuntimeInstallError("killed", return_code=137), SandboxVerificationError),
        (RuntimeError("connection reset"), None, None, SandboxVerificationError),
    ],
    ids=["host_build", "no_platform_runtime", "image_cannot_run", "transport", "killed", "probe"],
)
async def test_runtime_preparation_tells_an_unusable_image_from_a_retryable_failure(
    monkeypatch: MonkeyPatch,
    probe_error: Exception | None,
    archives_error: Exception | None,
    install_error: Exception | None,
    raised: type[Exception],
) -> None:
    async def probe(sandbox: Any) -> str:
        if probe_error is not None:
            raise probe_error
        return "linux-x86_64"

    monkeypatch.setattr(python_verifier, "probe_sandbox_platform", probe)
    runtime = _Runtime(archives_error=archives_error, install_error=install_error)
    verifier = PythonVerifier(Path("grading.py"), runtime)  # type: ignore[arg-type]
    with raises(raised) as failed:
        await verifier._prepare_runtime(AsyncMock(), timeout_s=5)
    if raised is SandboxVerificationError:
        assert failed.value.failure_kind == PROVIDER_REQUEST_FAILED
    assert not runtime.installed


async def test_a_missing_runtime_is_installed_and_then_reused(monkeypatch: MonkeyPatch) -> None:
    probe = AsyncMock(return_value="linux-x86_64")
    monkeypatch.setattr(python_verifier, "probe_sandbox_platform", probe)
    runtime = _Runtime()
    verifier = PythonVerifier(Path("grading.py"), runtime)  # type: ignore[arg-type]
    await verifier._prepare_runtime(AsyncMock(), timeout_s=5)
    await verifier._prepare_runtime(AsyncMock(), timeout_s=5)
    assert runtime.installed and probe.await_count == 1


def _lent() -> SandboxAccess:
    return SandboxAccess.model_validate(
        {"connection": {"provider_config_ref": "sandbox", "descriptor": {"id": "verifier"}}, "workdir": "/workspace"}
    )


def _installed_verifier(tmp_path: Path) -> PythonVerifier:
    grader = tmp_path / "grading.py"
    grader.write_text("def grade(request):\n    return {}\n")
    runtime = AsyncMock(spec=SandboxPythonRuntime)
    runtime.is_installed.return_value = True
    runtime.python, runtime.directory = "python3", str(tmp_path)
    return PythonVerifier(grader, runtime)


async def test_a_borrow_failure_is_permanent_only_when_the_provider_cannot_load(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    verifier = _installed_verifier(tmp_path)
    with scoped_global_config_dict(OmegaConf.create({"sandbox": {"local": {}}})):
        monkeypatch.setattr(python_verifier, "borrow", AsyncMock(side_effect=ImportError("no provider SDK")))
        with raises(VerifierSetupError):
            await verifier.run({}, access=_lent())
        monkeypatch.setattr(python_verifier, "borrow", AsyncMock(side_effect=RuntimeError("the container is gone")))
        with raises(SandboxVerificationError) as unavailable:
            await verifier.run({}, access=_lent())
    assert unavailable.value.failure_kind == PROVIDER_UNAVAILABLE


@pytest.mark.parametrize(
    ("runner_error", "raised", "failure_kind"),
    [
        (
            SandboxVerificationError(VERIFIER_ERROR, "exec timed out", error_type="timeout"),
            SandboxVerificationError,
            PROVIDER_REQUEST_FAILED,
        ),
        (
            SandboxVerificationError(PROVIDER_UNAVAILABLE, "connection reset"),
            SandboxVerificationError,
            PROVIDER_REQUEST_FAILED,
        ),
        (SandboxVerificationError(VERIFIER_ERROR, "python3: not found", return_code=127), VerifierSetupError, None),
        (
            SandboxVerificationError(VERIFIER_ERROR, "runner failed", return_code=1),
            SandboxVerificationError,
            VERIFIER_ERROR,
        ),
    ],
    ids=["transport", "provider_unavailable", "image_cannot_start_python", "runner_failed"],
)
async def test_runner_failures_are_retryable_permanent_or_verifier_errors(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    runner_error: SandboxVerificationError,
    raised: type[Exception],
    failure_kind: str | None,
) -> None:
    monkeypatch.setattr(python_verifier, "borrow", AsyncMock(return_value=AsyncMock()))
    monkeypatch.setattr(python_verifier, "run_verification_in_sandbox", AsyncMock(side_effect=runner_error))
    with raises(raised) as failed:
        await _installed_verifier(tmp_path).run({}, access=_lent())
    if failure_kind is not None:
        assert failed.value.failure_kind == failure_kind


async def test_a_grade_the_caller_rejects_is_a_verifier_error(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    def reject(result: dict[str, Any]) -> None:
        raise ValueError(f"reward must be a number, got {result['reward']!r}")

    monkeypatch.setattr(python_verifier, "borrow", AsyncMock(return_value=AsyncMock()))
    outcome = {"outcome": "checked", "value": {"reward": "high"}}
    monkeypatch.setattr(python_verifier, "run_verification_in_sandbox", AsyncMock(return_value=outcome))
    with raises(SandboxVerificationError, match="reward must be a number") as failed:
        await _installed_verifier(tmp_path).run({}, access=_lent(), validate_result=reject)
    assert failed.value.failure_kind == VERIFIER_ERROR


async def test_failures_that_persist_past_the_burst_refuse_the_request(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(python_verifier, "monotonic", lambda: clock[0])
    monkeypatch.setattr(python_verifier, "borrow", AsyncMock(side_effect=RuntimeError("the container is gone")))
    verifier = _installed_verifier(tmp_path)
    with scoped_global_config_dict(OmegaConf.create({"sandbox": {"local": {}}})):
        for _ in range(2):
            with raises(SandboxVerificationError):
                await verifier.run({}, access=_lent(), failure_burst_limit=2)
        clock[0] += python_verifier._PERSISTENT_FAILURE_SECONDS
        with raises(VerifierSetupError, match="3 checks in a row"):
            await verifier.run({}, access=_lent(), failure_burst_limit=2)
