# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Another metric named ``precision``, which computes something else than the one in ``first_eval``."""

from inspect_ai.scorer import Metric, SampleScore, metric


@metric
def precision() -> Metric:
    """A fixed number no share of samples can be, so a mix-up of the two metrics shows."""

    def compute(scores: list[SampleScore]) -> float:
        return 42.0

    return compute
