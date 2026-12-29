# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the date demo with independent random streams and disjoint decades."""

import calendar
import json
import random
from datetime import date
from pathlib import Path

from nemo_gym.data import apply_prompt_to_row, load_prompt_config


SPLITS = {"train": (11, 2000), "validation": (23, 2010), "test": (37, 2020)}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def generate_split(split: str) -> list[dict[str, str | int | bool]]:
    """Generate 48 stable tasks: 36 ambiguous slash dates and 12 controls."""
    seed, start_year = SPLITS[split]
    rng = random.Random(seed)
    dates = [
        date(year, month, day)
        for year in range(start_year, start_year + 10)
        for month in range(1, 13)
        for day in range(1, calendar.monthrange(year, month)[1] + 1)
    ]
    ambiguous = [value for value in dates if value.day <= 12 and value.day != value.month]
    controls = [value for value in dates if value.day > 12 or value.day == value.month]
    selected = rng.sample(ambiguous, 36) + rng.sample(controls, 12)
    rng.shuffle(selected)
    rows = []
    for index, value in enumerate(selected):
        is_ambiguous = value.day <= 12 and value.day != value.month
        if is_ambiguous:
            text = f"{value.day:02}/{value.month:02}/{value.year % 100:02}"
        elif rng.choice(("iso", "ordinal")) == "iso":
            text = value.isoformat()
        else:
            day = value.day
            suffix = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
            text = f"{day}{suffix} {MONTHS[value.month - 1]} {value.year}"
        task_id = f"{split}-{seed}-{index:04}"
        rows.append(
            {
                "id": task_id,
                "task_id": task_id,
                "date_text": text,
                "expected_answer": value.isoformat(),
                "ambiguous": is_ambiguous,
                "split": split,
                "seed": seed,
                "extraction_mode": "full_response",
                "case_sensitive": True,
            }
        )
    return rows


def prepare(*, split: str = "test", output_dir: Path | None = None) -> Path:
    """Write all splits and the train/validation search input; return the selected file."""
    if split not in (*SPLITS, "search"):
        raise ValueError(f"Unknown date split: {split!r}")
    output_dir = output_dir if output_dir is not None else Path(__file__).resolve().parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt_config(str(Path(__file__).resolve().parent / "prompt.yaml"))
    rows = {}
    for name in SPLITS:
        rows[name] = []
        for row in generate_split(name):
            task_input = {key: row[key] for key in ("expected_answer", "extraction_mode", "case_sensitive")}
            task_input["metadata"] = {
                key: row[key] for key in ("id", "task_id", "date_text", "ambiguous", "split", "seed")
            }
            rows[name].append(
                {
                    "task_id": {"taskset": "house_style_dates", "task_id": row["task_id"]},
                    "task_input": apply_prompt_to_row(task_input, prompt),
                }
            )
    rows["search"] = rows["train"] + rows["validation"]
    rows["example"] = rows["train"][:5]
    for name, values in rows.items():
        (output_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values), encoding="utf-8"
        )
    return output_dir / f"{split}.jsonl"


if __name__ == "__main__":
    print(prepare())
