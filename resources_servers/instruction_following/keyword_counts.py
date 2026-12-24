# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from typing import Any

from verifiable_instructions import instructions


def _count_keyword(value: str, keyword: str) -> int:
    """Count literal, case-insensitive keyword occurrences with word boundaries."""
    return len(re.findall(rf"(?<!\w){re.escape(keyword)}(?!\w)", value, flags=re.IGNORECASE))


def _check_frequency(value: str, args: dict[str, Any]) -> bool:
    count = _count_keyword(value, args["keyword"])
    if args["relation"] == "less than":
        return count < args["frequency"]
    return count >= args["frequency"]


class KeywordFrequencyChecker(instructions.KeywordFrequencyChecker):
    def check_following(self, value: str) -> bool:
        return _check_frequency(value, self.get_instruction_args())


class KeywordFrequencyCheckerDifferent(instructions.KeywordFrequencyCheckerDifferent):
    def check_following(self, value: str) -> bool:
        return _check_frequency(value, self.get_instruction_args())


class CountIncrementWordChecker(instructions.CountIncrementWordChecker):
    def check_following(self, value: str) -> bool:
        args = self.get_instruction_args()
        return _count_keyword(value, args["keyword1"]) == 1 and _count_keyword(value, args["keyword2"]) == 2
