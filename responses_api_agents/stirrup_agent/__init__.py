# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .app import StirrupAgentWrapper, StirrupAgentWrapperConfig

_APP_EXPORTS = {"StirrupAgentWrapper", "StirrupAgentWrapperConfig"}


def __getattr__(name: str) -> object:
    # Load the agent (and Ray) only when its classes are used, so importing a helper module does not need Ray.
    if name in _APP_EXPORTS:
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["StirrupAgentWrapper", "StirrupAgentWrapperConfig"]
