# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
CONVERTER = REPO_ROOT / "resources_servers/tavily_search/data/preprocess_dataset/convert_simple_evals.py"
SOURCE_FILES = [
    "browsecomp_test_set.jsonl",
    "browsecomp_n_10.jsonl",
    "browsecomp_n_100.jsonl",
    "browsecomp_n_200.jsonl",
    "browsecomp_n_400.jsonl",
    "browsecomp_n_600.jsonl",
    "browsecomp_n_800.jsonl",
    "browsecomp_n_1000.jsonl",
    "browsecomp_n_1200.jsonl",
]


def _write_source_files(directory: Path) -> dict[Path, bytes]:
    directory.mkdir(parents=True)
    sources = {}
    for filename in SOURCE_FILES:
        row = {
            "responses_create_params": {
                "input": [{"role": "user", "content": "question"}],
                "tools": [{"type": "function", "name": "web_search"}],
            },
            "question": "question",
            "ground_truth": "answer",
        }
        contents = (json.dumps(row) + "\n").encode()
        path = directory / filename
        path.write_bytes(contents)
        sources[path] = contents
    return sources


def _run_converter(input_dir: Path, output_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CONVERTER), "--input-dir", str(input_dir), "--output-dir", str(output_dir)],
        capture_output=True,
        check=False,
        text=True,
    )


def _assert_sources_unchanged(sources: dict[Path, bytes]) -> None:
    assert {path: path.read_bytes() for path in sources} == sources


def test_converter_rejects_same_input_and_output_directory_without_truncating_sources(tmp_path: Path) -> None:
    sources = _write_source_files(tmp_path / "data")

    result = _run_converter(tmp_path / "data", tmp_path / "data")

    assert result.returncode == 2
    assert "refusing to overwrite source data" in result.stderr
    _assert_sources_unchanged(sources)


def test_converter_rejects_symlinked_output_directory_without_truncating_sources(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    sources = _write_source_files(source_dir)
    output_alias = tmp_path / "output-alias"
    output_alias.symlink_to(source_dir, target_is_directory=True)

    result = _run_converter(source_dir, output_alias)

    assert result.returncode == 2
    _assert_sources_unchanged(sources)


def test_converter_rejects_hardlinked_output_file_before_writing_any_output(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    sources = _write_source_files(source_dir)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    os.link(source_dir / SOURCE_FILES[0], output_dir / SOURCE_FILES[0])

    result = _run_converter(source_dir, output_dir)

    assert result.returncode == 2
    _assert_sources_unchanged(sources)
    assert list(output_dir.iterdir()) == [output_dir / SOURCE_FILES[0]]


def test_converter_writes_all_files_when_input_and_output_directories_are_distinct(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    _write_source_files(source_dir)
    output_dir = tmp_path / "output"

    result = _run_converter(source_dir, output_dir)

    assert result.returncode == 0, result.stderr
    assert {path.name for path in output_dir.iterdir()} == set(SOURCE_FILES)
    for filename in SOURCE_FILES:
        row = json.loads((output_dir / filename).read_text().splitlines()[0])
        assert row["question"] == "question"
        assert row["ground_truth"] == "answer"
        assert {tool["name"] for tool in row["responses_create_params"]["tools"]} == {
            "web_search",
            "find_in_page",
            "scroll_page",
        }
