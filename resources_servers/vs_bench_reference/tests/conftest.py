# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the real parser before Gym runs this component's verifier fixtures."""

import pytest

from resources_servers.vs_bench_reference.fixture_runtime import prepare_verifier_runtime


def pytest_configure(config: pytest.Config) -> None:
    prepare_verifier_runtime()
