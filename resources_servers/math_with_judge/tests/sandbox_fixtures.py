# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit-test transport for trusted math fixtures. Real provider contracts use their own sandbox tests."""

from collections.abc import Iterator
from importlib import import_module
from typing import Any

from pytest import MonkeyPatch, fixture

from nemo_gym.sandbox import SandboxAccess


TEST_VERIFIER_ACCESS = SandboxAccess.model_validate(
    {
        "connection": {"provider_config_ref": "unit_test_verifier", "descriptor": {"id": "math"}},
        "workdir": "/workspace",
    }
)


@fixture
def math_verifier_session(monkeypatch: MonkeyPatch) -> Iterator[None]:
    """Run the worker entrypoint on trusted test inputs in a forked child, without a provider."""
    from nemo_gym.verification import PythonVerifier
    from nemo_gym.verification._python_verifier_worker import run_bounded_grade
    from nemo_gym.verification.python_verifier import _grade_value
    from resources_servers.math_with_judge.app import checks_in_lent_sandbox
    from resources_servers.math_with_judge.grading import grade

    actual = PythonVerifier.run

    async def check_fixture(
        verifier: PythonVerifier, request: dict[str, Any], *, access: SandboxAccess | None, **options: Any
    ) -> dict[str, Any]:
        if access != TEST_VERIFIER_ACCESS:
            return await actual(verifier, request, access=access, **options)
        import_module("math_verify.metric")
        outcome = run_bounded_grade(
            grade, request, timeout_s=options["timeout_s"], memory_limit_mb=options["memory_limit_mb"]
        )
        return _grade_value(outcome)

    monkeypatch.setattr(PythonVerifier, "run", check_fixture)
    with checks_in_lent_sandbox(TEST_VERIFIER_ACCESS):
        yield
