# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless, non-optimizable evaluation scores on JSON boundaries."""

import struct
from collections.abc import Mapping
from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator


class EvaluationScore(BaseModel):
    """An explicitly non-scalar score; integers and IEEE-754 bits survive JSON unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["evaluation_score"] = "evaluation_score"
    encoding: Literal["integer", "float64"]
    value: str

    @model_validator(mode="after")
    def validate_encoding(self) -> "EvaluationScore":
        if self.encoding == "integer":
            if str(int(self.value)) != self.value:
                raise ValueError("evaluation integer must be a canonical decimal integer")
        elif len(self.value) != 16 or bytes.fromhex(self.value).hex() != self.value:
            raise ValueError("evaluation float must contain exactly eight hexadecimal bytes")
        return self

    @classmethod
    def from_number(cls, value: int | float) -> "EvaluationScore":
        """Encode a number without float coercion, nonfinite replacement, or a direction."""
        if type(value) is int:
            return cls(encoding="integer", value=str(value))
        if type(value) is float:
            return cls(encoding="float64", value=struct.pack("!d", value).hex())
        raise TypeError("evaluation score must be an int or float, not a boolean")

    def to_number(self) -> int | float:
        """Recover the exact number for the benchmark's own scoring and reduction only."""
        if self.encoding == "integer":
            return int(self.value)
        return struct.unpack("!d", bytes.fromhex(self.value))[0]


def is_evaluation_score(value: object) -> bool:
    if isinstance(value, EvaluationScore):
        return True
    if not isinstance(value, Mapping) or value.get("kind") != "evaluation_score":
        return False
    try:
        EvaluationScore.model_validate(value)
    except ValidationError:
        return False
    return True


def evaluation_metric_values(value: object) -> object:
    """Preserve nested evaluation metrics, including nonfinite floats, in standard JSON."""
    if (type(value) is float and not isfinite(value)) or (type(value) is int and not -(2**63) <= value < 2**64):
        return EvaluationScore.from_number(value).model_dump(mode="json")
    if isinstance(value, dict):
        return {key: evaluation_metric_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [evaluation_metric_values(item) for item in value]
    return value
