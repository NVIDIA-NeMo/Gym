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

"""Create routing rows without including any private orders."""

import json
from pathlib import Path

from resources_servers.agent_money_bench.assets import hosted_protocol, write_atomic


OUTPUT = Path(__file__).parent / "data" / "hosted.jsonl"


def prepare() -> Path:
    params = hosted_protocol()
    rows = []
    for slot in range(1, 71):
        row = dict(responses_create_params=params, verifier_metadata={"case_id": f"heldout-v1-{slot:03d}"})
        rows.append(json.dumps(row, ensure_ascii=False) + "\n")
    return write_atomic(OUTPUT, "".join(rows).encode())


if __name__ == "__main__":
    prepare()
