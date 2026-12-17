# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
from pathlib import Path


def format_grid(grid):
    return "\n".join([" ".join(map(str, row)) for row in grid])


def create_arc_prompt(task_data, task_id, version=1):
    prompt = f"You are solving ARC-AGI{'-' + str(version) if version != 1 else ''} task {task_id}.\n\n"
    prompt += "Here are the training examples that demonstrate the pattern:\n\n"

    for i, example in enumerate(task_data["train"]):
        prompt += f"Example {i + 1}:\n"
        prompt += "Input:\n"
        prompt += format_grid(example["input"])
        prompt += "\n\nOutput:\n"
        prompt += format_grid(example["output"])
        prompt += "\n\n"

    test_input = task_data["test"][0]["input"]
    prompt += "Now solve this test case following the same pattern:\n"
    prompt += "Test Input:\n"
    prompt += format_grid(test_input)
    prompt += (
        "\n\nProvide your solution as a 2D array inside \\boxed{} in this exact format: \\boxed{[[row1],[row2],...]}"
    )
    prompt += "\nFor example: \\boxed{[[1,2,3],[4,5,6],[7,8,9]]}"

    return prompt


def create_dataset(version=1):
    data_base = f"../../ARC-AGI{'-' + str(version) if version != 1 else ''}"
    training_dir = Path(f"{data_base}/data/training")
    evaluation_dir = Path(f"{data_base}/data/evaluation")
    repo_url = "https://github.com/fchollet/ARC-AGI" if version == 1 else "https://github.com/arcprize/ARC-AGI-2"
    for split_dir in (training_dir, evaluation_dir):
        if not any(split_dir.glob("*.json")):
            raise FileNotFoundError(
                f"No ARC-AGI-{version} tasks in {split_dir.resolve()}. Clone {repo_url} into the Gym root "
                "and run this script from its own directory."
            )

    Path("data").mkdir(exist_ok=True)

    training_dataset = []
    print(f"Processing {len(list(training_dir.glob('*.json')))} training tasks...")  # 400 tasks

    for task_file in sorted(training_dir.glob("*.json")):
        task_id = task_file.stem

        with open(task_file) as f:
            task_data = json.load(f)

        prompt = create_arc_prompt(task_data, task_id, version)
        expected_output = task_data["test"][0]["output"]
        test_input = task_data["test"][0]["input"]

        entry = {
            "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
            "train": task_data["train"],
            "test_input": test_input,
            "expected_output": expected_output,
            "task_id": task_id,
        }

        training_dataset.append(entry)

    training_output_file = Path(f"data/arc_agi_{version}_training.jsonl")
    with open(training_output_file, "w") as f:
        for entry in training_dataset:
            f.write(json.dumps(entry) + "\n")

    print(f"Created training dataset with {len(training_dataset)} tasks at {training_output_file}")

    evaluation_dataset = []
    print(f"Processing {len(list(evaluation_dir.glob('*.json')))} evaluation tasks...")  # 400 tasks

    for task_file in sorted(evaluation_dir.glob("*.json")):
        task_id = task_file.stem

        with open(task_file) as f:
            task_data = json.load(f)

        prompt = create_arc_prompt(task_data, task_id, version)
        expected_output = task_data["test"][0]["output"]
        test_input = task_data["test"][0]["input"]

        entry = {
            "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
            "train": task_data["train"],
            "test_input": test_input,
            "expected_output": expected_output,
            "task_id": task_id,
        }

        evaluation_dataset.append(entry)

    evaluation_output_file = Path(f"data/arc_agi_{version}_evaluation.jsonl")
    with open(evaluation_output_file, "w") as f:
        for entry in evaluation_dataset:
            f.write(json.dumps(entry) + "\n")

    print(f"Created evaluation dataset with {len(evaluation_dataset)} tasks at {evaluation_output_file}")

    example_output_file = Path(f"data/example_{version}.jsonl")
    example_dataset = evaluation_dataset[:5]
    with open(example_output_file, "w") as f:
        for entry in example_dataset:
            f.write(json.dumps(entry) + "\n")

    print(f"Created example dataset with {len(example_dataset)} tasks at {example_output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create ARC-AGI dataset")
    parser.add_argument("--version", type=int, default=1, choices=[1, 2], help="ARC-AGI version (1 or 2)")
    args = parser.parse_args()

    create_dataset(version=args.version)
