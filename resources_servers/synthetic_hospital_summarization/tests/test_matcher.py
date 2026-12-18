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

"""The adapted matcher against outputs of the original.

``VECTORS`` holds what ``phrase_in_text`` of eval/semantic_match.py returns at revision
911f34c4ac65a508543c4b3b90c373a0cd16534d of https://github.com/sparkcpark/synthetic_hospital for each pair.
"""

import pytest

from resources_servers.synthetic_hospital_summarization.matcher import count_present, phrase_in_text


VECTORS = [
    ("Type 2 diabetes mellitus", "Longstanding T2DM on metformin.", True),
    ("Hypertension", "HTN is well controlled.", True),
    ("Atrial fibrillation", "New afib with rapid ventricular response.", True),
    ("Shortness of breath", "Reports SOB on exertion.", True),
    ("Nausea and vomiting", "Two days of n/v.", True),
    ("Elevated liver enzymes", "Liver enzymes were elevated on admission.", True),
    ("Elevated liver enzymes", "Enzymes of the liver were normal.", False),
    ("Chronic kidney disease", "CKD stage 3.", True),
    # The matcher does not read negation: a denied finding counts as mentioned.
    ("Blurred vision", "She denies blurred vision.", True),
    ("Blurred vision", "Vision is clear.", False),
    ("Gestational age 34 weeks", "At 34 weeks gestation she developed headache.", False),
    ("Gestational age 34 weeks", "She is pregnant.", False),
    ("Chest pain", "Presented with CP radiating to the arm.", True),
    ("Left ventricular hypertrophy", "Echo showed ventricular hypertrophy.", True),
    ("History of smoking", "Smoking: 20 pack-years.", True),
    ("Hemoglobin A1c", "HbA1c 8.4%.", True),
    ("Fever", "Afebrile throughout.", False),
    ("Fever", "Fever to 39 C.", True),
    ("Status post appendectomy", "Appendectomy in 2010.", True),
    # A name of stopwords only is matched as a substring.
    ("Disease", "No acute disease.", True),
    ("Disease", "Nothing relevant.", False),
    ("", "Any text.", False),
    ("Fever", "", False),
    ("Deep vein thrombosis", "Ultrasound confirmed a DVT of the left leg.", True),
    ("Systolic murmur", "A murmur was heard in systole.", False),
    ("Proteinuria", "Urinalysis showed 2+ protein.", False),
]


@pytest.mark.parametrize("phrase, text, expected", VECTORS)
def test_phrase_in_text_gives_the_original_answer(phrase, text, expected):
    assert phrase_in_text(phrase, text) is expected


def test_count_present_counts_the_names_the_text_mentions():
    names = ["Hypertension", "Type 2 diabetes mellitus", "Blurred vision", "Proteinuria"]
    assert count_present(names, "A woman with HTN and T2DM reports blurred vision.") == 3
    assert count_present(names, "") == 0
    assert count_present([], "Any text.") == 0


def test_coverage_is_the_share_of_content_tokens_and_ignores_stopwords():
    # "left" is a stopword, so the two remaining tokens are both found even at full coverage.
    assert phrase_in_text("Left ventricular hypertrophy", "ventricular hypertrophy", 1.0)
    # Two of three content tokens is below the default 70% and above 60%.
    assert not phrase_in_text("Elevated serum creatinine", "Creatinine was elevated.")
    assert phrase_in_text("Elevated serum creatinine", "Creatinine was elevated.", 0.6)
