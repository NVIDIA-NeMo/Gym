# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fragment-root header follows Gym's header naming and is exported from the public API."""

from nemo_gym.models.token_capture.sink import FRAGMENT_ROOT_HEADER


def test_fragment_root_header_uses_the_gym_prefix() -> None:
    assert FRAGMENT_ROOT_HEADER == "x-ng-capture-fragment-root"
    assert FRAGMENT_ROOT_HEADER == FRAGMENT_ROOT_HEADER.lower()
