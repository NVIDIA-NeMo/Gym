# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What Inspect imports to register this distribution's tasks."""

from .arithmetic.tasks import registered_under_another_name, sums  # noqa: F401
from .plain.plain import plain  # noqa: F401
from .standalone.tasks import alone  # noqa: F401
