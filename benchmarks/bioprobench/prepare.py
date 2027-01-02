# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export reviewed BioProBench test tasks in Gym's Harbor format."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.request import urlopen


TaskType = Literal["ORD", "ERR", "PQA"]
REVISION = "dec67450c8040250ea7751c7a3e77b3ac1e2e853"  # pragma: allowlist secret
SOURCE = f"https://huggingface.co/datasets/BioProBench/BioProBench/resolve/{REVISION}"
HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "data" / "test"
TASK_TYPES = ["ORD", "ERR", "PQA"]


def render_task(task_type: TaskType, row: dict) -> tuple[str, dict, str]:
    """Return the public instruction, private verifier fields, and oracle answer."""
    fields = {"task_type": task_type}
    if task_type == "ORD":
        displayed = row["wrong_steps"]
        reference = row["correct_steps"]
        if len(reference) < 2 or Counter(displayed) != Counter(reference):
            raise ValueError(f"{row['id']} must contain the same steps in both orders")
        remaining = list(enumerate(displayed))
        indices = []
        for step in reference:
            position = next(i for i, (_, text) in enumerate(remaining) if text == step)
            index, _ = remaining.pop(position)
            indices.append(index)
        prompt = (
            f"{row['question']}\n\nThe steps are:\n{displayed!r}\n\n"
            "Return all zero-based positions in the order the steps should be performed. "
            "Use only [ANSWER_START][indices][ANSWER_END]."
        )
        fields.update(displayed=displayed, reference=reference)
        answer = str(indices)
    elif task_type == "ERR":
        correct = row["is_correct"]
        if type(correct) is not bool:
            raise ValueError(f"{row['id']} must have a boolean is_correct label")
        step = row["corrected_text"] if correct else row["corrupted_text"]
        if not step:
            raise ValueError(f"{row['id']} has no candidate step for its label")
        prompt = (
            f"Is the following step correct in its context?\n\n{step}\n\nContext:\n{row['context']!r}\n\n"
            "Return only [ANSWER_START]True[ANSWER_END] or [ANSWER_START]False[ANSWER_END]."
        )
        fields["reference"] = correct
        answer = str(correct)
    else:
        answer = row["answer"]
        if answer not in row["choices"]:
            raise ValueError(f"{row['id']} gold answer must appear in choices")
        prompt = (
            f"Choose the best completion for the blank.\n\n{row['question']}\n\n"
            f"Choices:\n{row['choices']!r}\n\n"
            "Give the exact choice text and your integer confidence from 0 to 100. "
            "Use [ANSWER_START]choice & confidence[ANSWER_END]."
        )
        fields["reference"] = answer
        answer = f"{answer} & 100"
    return prompt, fields, f"[ANSWER_START]{answer}[ANSWER_END]"


def _write_dataset(destination: Path, task_type: TaskType, rows: list[dict]) -> None:
    destination.mkdir()
    (destination / "dataset.toml").write_text(
        f"# Source: {SOURCE}/{task_type}_test.json\n"
        f'[dataset]\nname = "nemo-gym/bioprobench-{task_type.lower()}"\nversion = "0.1.0"\n\n'
        '# Source task data is licensed under CC BY-NC 4.0.\n[gym]\ntype = "benchmark"\nverified = false\n'
        'allowed_agents = ["direct_text_agent"]\n',
        encoding="utf-8",
    )
    shutil.copyfile(HERE / "verifier.py", destination / "verifier.py")
    for row in rows:
        prompt, fields, answer = render_task(task_type, row)
        task = destination / row["id"]
        solution = task / "solution"
        solution.mkdir(parents=True)
        (task / "task.toml").write_text(
            'schema_version = "1.4"\n\n'
            f'[task]\nname = "nemo-gym/{row["id"].lower()}"\nversion = "1.0.0"\n\n'
            "[agent]\ntimeout_sec = 600.0\n\n[verifier]\ntimeout_sec = 60.0\n\n"
            '[environment]\ndocker_image = "python:3.13.14-slim-bookworm"\nworkdir = "/task"\n',
            encoding="utf-8",
        )
        (task / "instruction.md").write_text(prompt + "\n", encoding="utf-8")
        (task / "task_data.json").write_text(json.dumps(fields, ensure_ascii=False) + "\n", encoding="utf-8")
        (solution / "answer.md").write_text(answer + "\n", encoding="utf-8")


def prepare(output: Path = DEFAULT_OUTPUT, *, limit: int | None = None) -> Path:
    """Materialize up to `limit` reviewed questions per taskset at a new destination."""
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive number of questions per taskset")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        generated = Path(scratch) / output.name
        generated.mkdir()
        for task_type in TASK_TYPES:
            with urlopen(f"{SOURCE}/{task_type}_test.json", timeout=30) as response:
                rows = [row for row in json.load(response)]
            if limit is not None and len(rows) > limit:
                rows = rows[:limit]
            _write_dataset(generated / f"bioprobench_{task_type.lower()}", task_type, rows[:limit])
        generated.rename(output)
    return output


if __name__ == "__main__":
    available = ", ".join(f"{task_type}" for task_type in TASK_TYPES)
    parser = argparse.ArgumentParser(
        description=f"{__doc__} Reviewed questions by taskset: {available}.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Prepare all reviewed questions\n"
            "  python -m benchmarks.bioprobench.prepare\n\n"
            "Prepare one reviewed question per taskset in a fresh directory\n"
            "  python -m benchmarks.bioprobench.prepare --limit 1 --output-dir benchmarks/bioprobench/data/test_smoke\n\n"
            "Evaluate the prepared ORD taskset using env.yaml and five repeats per question\n"
            "  gym eval run benchmarks/bioprobench/data/test/bioprobench_ord \\\n"
            "      --agent direct_text_agent --model-type openai_model --sandbox docker \\\n"
            "      --num-repeats 5 --output results/bioprobench/ord/rollouts.jsonl\n\n"
            "See benchmarks/bioprobench/README.md for the three-taskset workflow."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Fresh output directory.")
    parser.add_argument("--limit", type=int, help="Maximum questions per taskset. Defaults to all reviewed questions.")
    args = parser.parse_args()
    try:
        print(prepare(args.output_dir, limit=args.limit))
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
