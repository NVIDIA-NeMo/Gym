#!/usr/bin/env python3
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

"""Prepare DAPO-Math-17k for the LangGraph parallel-thinking environment."""

import argparse
import json
from pathlib import Path


AGENT_NAME = "langgraph_parallel_thinking_math_agent"
DATASET_NAME = "YouJiacheng/DAPO-Math-17k-dedup"


def format_entry_to_nemo_gym(example: dict) -> dict:
    return {
        "responses_create_params": {"input": example["prompt"]},
        "question": example["prompt"][0]["content"],
        "expected_answer": example["reward_model"]["ground_truth"],
        "agent_ref": {"type": "responses_api_agents", "name": AGENT_NAME},
    }


def prepare(output: Path, limit: int | None) -> None:
    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME, split="train")
    count = min(limit, len(dataset)) if limit is not None else len(dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for index in range(count):
            stream.write(json.dumps(format_entry_to_nemo_gym(dataset[index])) + "\n")
    print(f"Wrote {count} DAPO17K rows to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "data" / "dapo17k_train.jsonl",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    prepare(args.output, args.limit)


if __name__ == "__main__":
    main()
