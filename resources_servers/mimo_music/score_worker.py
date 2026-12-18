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
"""One isolated invocation of the original music scoring pipeline."""

import json
import sys

from resources_servers.mimo_music.scorer.pipeline import do


def score_abc(abc: str) -> dict:
    """Preserve native rewards; distinguish infrastructure exceptions from rejects."""
    details = do({"key": "rollout", "id": 0, "rep": 0, "abc": abc})
    skip = str(details.get("skip", ""))
    scorer_skip = str(details.get("scorer_skip", ""))
    if skip.startswith("abc2midi:") or scorer_skip.startswith("analyze:"):
        raise RuntimeError(skip or scorer_skip)
    reward = 0.0 if details.get("skip") or details.get("reject") else float(details.get("total", 0)) / 100
    return {"reward": max(0.0, min(1.0, reward)), "scorer_details": details}


if __name__ == "__main__":
    print(json.dumps(score_abc(json.load(sys.stdin)["abc"])))
