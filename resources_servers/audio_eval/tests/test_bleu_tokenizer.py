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
"""BLEU tokenizer selection must resolve every target-language spelling the benchmarks emit."""

import pytest

from resources_servers.audio_eval._scoring.evaluation.evaluator.audio import resolve_bleu_tokenize


@pytest.mark.parametrize(
    ("tgt_lang", "expected"),
    [
        ("zh-CN", "zh"),  # CoVoST2
        ("cmn_hans_cn", "zh"),  # FLEURS
        ("ja_jp", "ja-mecab"),
        ("ko", "ko-mecab"),
        ("de_de", "13a"),
        (None, "13a"),
    ],
)
def test_resolve_bleu_tokenize(tgt_lang: str | None, expected: str) -> None:
    assert resolve_bleu_tokenize(tgt_lang) == expected
