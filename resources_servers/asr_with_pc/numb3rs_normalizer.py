# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Conservative Numb3rs spelling normalization; no number-value conversion.

Whisper's English normalizer rewrites number words as digits in both the reference and the hypothesis, which hides
exactly the errors Numb3rs measures. This normalizer is a local evaluation protocol, not an official Numb3rs one:
the same category-dependent rules apply independently to the reference and the hypothesis.
"""

import re
import unicodedata


# Expand only conventional initialisms in categories where they are unambiguous.
# In particular, never join arbitrary single letters: repeated "o" denotes zeros.
_INITIALISMS = {
    "ADDRESS": "sr us cr",
    "TIME": "am pm utc gmt bst est edt cst cdt mst mdt pst pdt cet cest ist et ct ast eet",
    "TELEPHONE": "isbn oclc",
}
_ZERO_CATEGORIES = {
    "ADDRESS",
    "CARDINAL",
    "DATE",
    "DECIMAL",
    "DIGIT",
    "FRACTION",
    "MEASURE",
    "MONEY",
    "ORDINAL",
    "TELEPHONE",
    "TIME",
}


def normalize_numb3rs_text(text: str, category: str) -> str:
    """Ignore case/prose punctuation, zero spelling and conventional initialisms.

    Preserve currency, percentages, signs and separators inside numbers so that
    "$1.5", "15", "1/5" and "-15" cannot become equal. Keep number words,
    repeated zeros, optional "and", and chemical names unchanged. A dash between two words becomes a space
    ("twenty-five" and "twenty five" are equal); other punctuation is deleted.
    """
    text = text.lower().replace("−", "-")
    chars = []
    for i, char in enumerate(text):
        between_digits = i > 0 and i + 1 < len(text) and text[i - 1].isdigit() and text[i + 1].isdigit()
        sign = char in "+-" and i + 1 < len(text) and text[i + 1].isdigit() and (i == 0 or not text[i - 1].isalnum())
        if char.isalnum() or char.isspace() or char == "_" or char in "$€£¥%+=" or sign:
            chars.append(char)
        elif char in ".,:/-" and between_digits:
            chars.append(char)
        elif (
            unicodedata.category(char) == "Pd"
            and 0 < i < len(text) - 1
            and text[i - 1].isalnum()
            and text[i + 1].isalnum()
        ):
            # A dash that joins two words ("twenty-five") separates them; deleting it would fuse "twentyfive".
            chars.append(" ")
    text = " ".join("".join(chars).split())
    for initialism in _INITIALISMS.get(category, "").split():
        text = re.sub(rf"\b{initialism}\b", " ".join(initialism), text)
    if category in _ZERO_CATEGORIES:
        text = re.sub(r"\boh\b", "o", text)
    return " ".join(text.split())
