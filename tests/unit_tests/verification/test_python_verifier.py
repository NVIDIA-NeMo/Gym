# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from pytest import MonkeyPatch, raises

from nemo_gym.agents import SandboxPythonRuntime
from nemo_gym.core.failure_kinds import PROVIDER_REQUEST_FAILED
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, SandboxExecResult, SandboxSpec
from nemo_gym.verification import PythonGraderError, PythonVerifier, SandboxVerificationError, python_verifier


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
        with raises(PythonGraderError) as expired:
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
