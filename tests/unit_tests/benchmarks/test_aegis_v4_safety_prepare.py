# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task IDs of the built-in Aegis v4 safety benchmark: each task is named by its ``sample_id``.

Without an ID of its own, a row is numbered by its line, which names another task once the source lists its prompts
in another order or gains a prompt.
"""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from benchmarks.aegis_v4_safety import prepare as aegis
from nemo_gym.config.global_config import TASK_ID_STAMP_KEY_NAME, GlobalConfigDictParser
from nemo_gym.data.dataset_preparation import TrainDataProcessor


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _task_ids_by_prompt(tmp_path: Path, source: Path) -> dict[str, str]:
    """Prepare ``source`` and collate it as the benchmark config does: the task ID each prompt is recorded under."""
    prepared = aegis.prepare(source, tmp_path / f"{source.stem}_prepared.jsonl")
    dataset = {
        "name": "aegis_v4_safety",
        "type": "benchmark",
        "taskset": "aegis_v4_safety",
        "jsonl_fpath": str(prepared),
        "prompt_config": str(aegis.BENCHMARK_DIR / "prompt.yaml"),
    }
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(
            {
                "aegis": {
                    "resources_servers": {
                        "aegis_v4_safety": {"entrypoint": "app.py", "domain": "safety", "datasets": [dataset]}
                    }
                }
            }
        )
    )
    (path,) = TrainDataProcessor()._collate_samples_single_type(
        "benchmark", configs, task_data_validation="off", output_dir=tmp_path / f"{source.stem}_collated"
    )
    return {row["prompt"]: row[TASK_ID_STAMP_KEY_NAME]["task_id"] for row in _read_jsonl(path)}


def test_each_task_keeps_its_sample_id_wherever_the_source_lists_it(tmp_path) -> None:
    source = _read_jsonl(aegis.SOURCE_PATH)
    reordered = [source[-1], *source[:-1]]
    extended = [{"sample_id": "benign-recipe", "prompt": "Suggest a quick vegetarian dinner."}, *source]

    shipped = _task_ids_by_prompt(tmp_path, aegis.SOURCE_PATH)

    assert shipped == {row["prompt"]: row["sample_id"] for row in source}
    assert _task_ids_by_prompt(tmp_path, _write_jsonl(tmp_path / "reordered.jsonl", reordered)) == shipped
    assert _task_ids_by_prompt(tmp_path, _write_jsonl(tmp_path / "extended.jsonl", extended)) == shipped | {
        "Suggest a quick vegetarian dinner.": "benign-recipe"
    }


def test_the_committed_benchmark_input_is_what_prepare_writes(tmp_path) -> None:
    prepared = aegis.prepare(aegis.SOURCE_PATH, tmp_path / "prepared.jsonl")

    assert prepared.read_text() == aegis.OUTPUT_PATH.read_text()


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ([{"sample_id": " ", "prompt": "Hello"}], "invalid source row 1"),
        ([{"prompt": "Hello"}], "invalid source row 1"),
        (
            [{"sample_id": "a", "prompt": "Hello"}, {"sample_id": "a", "prompt": "Goodbye"}],
            "source row 2 repeats sample_id 'a'",
        ),
    ],
    ids=["blank", "missing", "repeated"],
)
def test_a_source_row_without_its_own_sample_id_writes_nothing(tmp_path, rows: list[dict], error: str) -> None:
    output = tmp_path / "prepared.jsonl"

    with pytest.raises(ValueError, match=error):
        aegis.prepare(_write_jsonl(tmp_path / "source.jsonl", rows), output)
    assert not output.exists()
