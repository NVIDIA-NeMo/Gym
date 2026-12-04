# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit-test transport for trusted math fixtures. Real provider contracts use their own sandbox tests."""

from collections.abc import Iterator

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
    from resources_servers.math_with_judge.app import (
        LibraryJudgeMathResourcesServer,
        _library_check_result,
        checks_in_lent_sandbox,
    )
    from resources_servers.math_with_judge.library_check import check

    actual = LibraryJudgeMathResourcesServer._check_in_lent_sandbox

    async def check_fixture(
        server: LibraryJudgeMathResourcesServer, access: SandboxAccess, expected: str, generated: str
    ) -> tuple[float, str | None, str]:
        if access != TEST_VERIFIER_ACCESS:
            return await actual(server, access, expected, generated)
        result = check(
            expected,
            generated,
            timeout_s=server.config.library_verifier_timeout_seconds,
            memory_limit_mb=server.config.library_verifier_memory_limit_mb,
        )
        return _library_check_result(result)

    monkeypatch.setattr(LibraryJudgeMathResourcesServer, "_check_in_lent_sandbox", check_fixture)
    with checks_in_lent_sandbox(TEST_VERIFIER_ACCESS):
        yield
