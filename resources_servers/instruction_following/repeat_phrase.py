# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

from verifiable_instructions import instructions


class RepeatPhraseChecker(instructions.RepeatPhraseChecker):
    """Require a one-word replacement in every occurrence of the phrase."""

    def check_following(self, value: str) -> bool:
        args = self.get_instruction_args()
        reference = args["phrase"].split()
        # Preserve the dependency's matching behavior. The first and last words
        # anchor each match, and the match is confined to one line.
        pattern = " ".join((reference[0], ".*?", reference[-1]))
        occurrences = re.findall(pattern, value)
        if len(occurrences) != args["small_n"]:
            return False

        for occurrence in occurrences:
            words = occurrence.split()
            if len(words) != len(reference):
                return False
            if sum(word != original for word, original in zip(words, reference)) != 1:
                return False
        return True
