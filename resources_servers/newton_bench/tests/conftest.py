# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from resources_servers.newton_bench.setup_newton_bench import ensure_newton_bench


def pytest_configure(config):
    ensure_newton_bench()
