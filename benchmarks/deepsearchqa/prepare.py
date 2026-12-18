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
import csv
import io
import json
import urllib.request
from pathlib import Path


URL = "https://huggingface.co/datasets/google/deepsearchqa/resolve/main/DSQA-full.csv"
OUTPUT = Path(__file__).parent / "data" / "deepsearchqa_benchmark.jsonl"


def prepare() -> Path:
    data = urllib.request.urlopen(URL).read().decode()
    rows = list(csv.DictReader(io.StringIO(data)))
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w") as output:
        for example_id, row in enumerate(rows):
            row["example_id"] = str(example_id)
            row["responses_create_params"] = {"input": [{"role": "user", "content": row["problem"]}]}
            output.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} tasks to {OUTPUT}")
    return OUTPUT


if __name__ == "__main__":
    prepare()
