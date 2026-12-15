# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Service-free verifier fixture for zerobench (``gym env test zerobench`` / ``zerobench_subquestions``)."""

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

from nemo_gym.client import ServerClient


if TYPE_CHECKING:
    from resources_servers.zerobench.app import ZerobenchResourcesServer, ZerobenchVerifyRequest


def create_fixture_server() -> "ZerobenchResourcesServer":
    from resources_servers.zerobench.app import (
        ZerobenchResourcesServer,
        ZerobenchResourcesServerConfig,
    )

    config = ZerobenchResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        name="zerobench",
    )
    return ZerobenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def reseed_fixture_server(
    _server: "ZerobenchResourcesServer",
    _request: "ZerobenchVerifyRequest",
) -> None:
    """Stateless exact-match verifier requires no RNG state reset between calls."""
