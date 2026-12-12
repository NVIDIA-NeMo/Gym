# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from benchmarks.vs_bench.author_transport import model_request
from benchmarks.vs_bench.prepare import DATASET_REVISION, validate_source, write_prepared_rows
from benchmarks.vs_bench.reference_perception_score import canonical_board


def test_board_accepts_one_exact_numeric_grid():
    board = [[0] * 5 for _ in range(5)]
    assert json.loads(canonical_board(json.dumps({"board": board}), 5)) == {"board": board}
    assert canonical_board(json.dumps([board, board]), 5) is None
    assert canonical_board(json.dumps({"board": [["unknown"] * 5 for _ in range(5)]}), 5) is None
    assert canonical_board(json.dumps({"board": [[0] * 4 for _ in range(5)]}), 5) is None
    assert canonical_board('{"board":' + json.dumps(board) + ',"board":' + json.dumps(board) + "}", 5) is None
    assert canonical_board(None, 5) is None


def test_explicit_sampling_limits_apply_to_every_author_attempt():
    for budget in (24192, 48384):
        request = model_request(
            {"temperature": 0, "max_output_tokens": 128},
            {"temperature": 1, "max_completion_tokens": budget, "messages": []},
        )
        assert request["temperature"] == 0 and request["max_output_tokens"] == 128


def test_revision_directory_does_not_attest_dataset(tmp_path):
    claimed = tmp_path / DATASET_REVISION / "reasoning"
    claimed.mkdir(parents=True)
    (claimed / "kuhn_poker.parquet").write_bytes(b"other dataset")
    with pytest.raises(ValueError, match="differs from the pinned release"):
        validate_source(claimed.parent, ("reasoning",), ("kuhn_poker",))


def test_preparation_keeps_previous_file_on_failure_and_replaces_after_success(tmp_path):
    output = tmp_path / "prepared.jsonl"
    write_prepared_rows(output, iter([{"row": 1}]))

    def interrupted():
        yield {"row": 2}
        raise ValueError("invalid source")

    with pytest.raises(ValueError, match="invalid source"):
        write_prepared_rows(output, interrupted())
    assert json.loads(output.read_text()) == {"row": 1}
    assert list(tmp_path.iterdir()) == [output]
    write_prepared_rows(output, iter([{"row": 3}]))
    assert json.loads(output.read_text()) == {"row": 3}
