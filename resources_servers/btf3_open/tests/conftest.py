# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from .made_up_release import build_release


@pytest.fixture(scope="session")
def release(tmp_path_factory) -> Path:
    return build_release(tmp_path_factory.mktemp("release"))
