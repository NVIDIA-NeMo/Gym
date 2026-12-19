# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from resources_servers.ether0.setup_ether0 import ensure_ether0


def pytest_configure(config):
    ensure_ether0()
