# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A metric named ``precision``, as one eval of a package defines it. Another eval defines one of the same name."""

from inspect_ai.scorer import Metric, SampleScore, metric, value_to_float


@metric
def precision() -> Metric:
    """The share of samples scored as right."""
    to_float = value_to_float()

    def compute(scores: list[SampleScore]) -> float:
        return sum(to_float(item.score.value) for item in scores) / len(scores)

    return compute
