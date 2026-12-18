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
"""Edge cases of the shared word edit-distance helpers."""

from resources_servers.audio_eval._scoring.edit_distance import edit_distance, word_error_counts


def test_word_error_counts_split_insertions_deletions_and_substitutions():
    assert word_error_counts(["a", "b", "c"], ["a", "c"]) == {
        "errors": 1,
        "substitutions": 0,
        "insertions": 0,
        "deletions": 1,
        "ref_words": 3,
    }
    assert word_error_counts([], ["x", "y"]) == {
        "errors": 2,
        "substitutions": 0,
        "insertions": 2,
        "deletions": 0,
        "ref_words": 0,
    }
    assert word_error_counts(["a", "b"], [])["deletions"] == 2
    assert word_error_counts(["a"], ["a"])["errors"] == 0


def test_edit_distance_is_symmetric_regardless_of_which_side_is_longer():
    assert edit_distance(["a"], ["a", "b", "c"]) == 2  # shorter reference swaps the operands internally
    assert edit_distance(["a", "b", "c"], ["a"]) == 2
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert edit_distance([], []) == 0 and edit_distance([], ["x"]) == 1
