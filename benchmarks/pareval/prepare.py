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
#
# SYSTEM_PROMPT, USER_PROMPT and FUNCTION_NAME retain the chat template and CPU function-name pattern of
# generate/generate-openai.py from https://github.com/parallelcodefoundry/ParEval, revision
# 9e2a9afafa2c9686fdd3310defde0f9a8c3731c1, MIT license. See benchmarks/pareval/third-party-notices.md.

"""Prepare the ParEval CPU benchmark: 300 prompts in the serial, OpenMP, MPI, MPI+OpenMP and Kokkos models.

The source is ParEval (https://github.com/parallelcodefoundry/ParEval, MIT) at the pinned revision below. Its prompt
list (``prompts/generation-prompts.json``) and problem sizes (``drivers/problem-sizes.json``) are downloaded and
checked against their SHA-256 digests. Each CPU prompt becomes one row whose input is ParEval's own chat template
(the system and user messages of ``generate/generate-openai.py``), so the rows need no prompt config. The GPU models
(CUDA and HIP) are left out. The grading drivers are not downloaded here: the sandbox image builds them in from the
same revision (``resources_servers/pareval/sandbox/Dockerfile``).
"""

import hashlib
import json
import re
import urllib.request
from pathlib import Path


PAREVAL_REVISION = "9e2a9afafa2c9686fdd3310defde0f9a8c3731c1"
SOURCE_URL = f"https://raw.githubusercontent.com/parallelcodefoundry/ParEval/{PAREVAL_REVISION}"
PROMPTS_PATH = "prompts/generation-prompts.json"
PROMPTS_SHA256 = "3b6f350da7f7748e198ae3d44c721ead7eec3a53c4a439d066333b18f953c197"
SIZES_PATH = "drivers/problem-sizes.json"
SIZES_SHA256 = "8bbdccc733cab5030975c1c46d45e3aa6ae5efb59cffb10c2bab33a7abda37db"
CPU_MODELS = ("serial", "omp", "mpi", "mpi+omp", "kokkos")
EXPECTED_ROWS = 300

BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "pareval_benchmark.jsonl"

# ParEval's chat template, generate/generate-openai.py at PAREVAL_REVISION.
SYSTEM_PROMPT = (
    "You are a helpful coding assistant.\n"
    "You are helping a programmer write a C++ function. Write the body of the function and put it in a markdown code "
    "block.\n"
    "Do not write any other code or explanations.\n"
)
USER_PROMPT = (
    "Complete the C++ function {function_name}. Only write the body of the function {function_name}.\n"
    "\n"
    "```cpp\n"
    "{prompt}\n"
    "```\n"
)
# ParEval's CPU_FUNCTION_NAME_PATTERN, matched against the prompt's last line.
FUNCTION_NAME = re.compile(r"\s*[a-zA-Z_]+ ([a-zA-Z0-9_]+)\(")


def _download_json(path: str, sha256: str) -> object:
    url = f"{SOURCE_URL}/{path}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{url} has SHA-256 {digest}, expected {sha256}")
    return json.loads(data)


def build_rows(prompts: list[dict], sizes: dict[str, dict[str, str]]) -> list[dict]:
    """One row per CPU prompt, in ParEval's order, with the problem size its drivers use."""
    rows = []
    for prompt in prompts:
        model = prompt["parallelism_model"]
        if model not in CPU_MODELS:
            continue
        match = FUNCTION_NAME.match(prompt["prompt"].splitlines()[-1])
        if match is None:
            raise ValueError(f"no function name in the last line of ParEval prompt {prompt['name']} ({model})")
        function_name = match.group(1)
        task_id = f"pareval-{model}-{prompt['name']}"
        rows.append(
            {
                "task_id": task_id,
                "responses_create_params": {
                    "input": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": USER_PROMPT.format(function_name=function_name, prompt=prompt["prompt"]),
                        },
                    ]
                },
                "verifier_metadata": {
                    "task_id": task_id,
                    "name": prompt["name"],
                    "problem_type": prompt["problem_type"],
                    "parallelism_model": model,
                    "function_name": function_name,
                    "prompt": prompt["prompt"],
                    "problem_size": sizes[prompt["name"]][model],
                },
            }
        )
    return rows


def prepare(output_path: Path = OUTPUT_FPATH) -> Path:
    """Download the pinned ParEval prompts and write the benchmark JSONL. Returns its path."""
    rows = build_rows(_download_json(PROMPTS_PATH, PROMPTS_SHA256), _download_json(SIZES_PATH, SIZES_SHA256))
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} ParEval CPU prompts, got {len(rows)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"Wrote {len(rows)} ParEval CPU prompts to {output_path}")
    return output_path


if __name__ == "__main__":
    prepare()
