# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from environment_servers.webarena_verified.protocol import CATALOG_SHA256, GRADER_VERSION, episode_stop, grade


@pytest.mark.parametrize("status,reward", [("success", 1.0), ("failure", 0.0)])
def test_official_grade(tmp_path, status, reward):
    result = {
        "task_id": 27,
        "sites": ["reddit"],
        "status": status,
        "score": reward,
        "webarena_verified_version": GRADER_VERSION,
        "webarena_verified_data_checksum": CATALOG_SHA256,
    }
    (tmp_path / "eval_result.json").write_text(json.dumps(result))
    assert grade(tmp_path, 27, "reddit") == reward
    for bad in [
        {"task_id": 26},
        {"sites": ["gitlab"]},
        {"status": "error"},
        {"score": True},
        {"webarena_verified_data_checksum": "wrong"},
        {"score": 1 - reward},
    ]:
        (tmp_path / "eval_result.json").write_text(json.dumps(result | bad))
        with pytest.raises(ValueError):
            grade(tmp_path, 27, "reddit")


def test_capture_failures_are_inconclusive(tmp_path):
    (tmp_path / "episode.json").write_text('{"stop_reason":"invalid_action"}')
    with pytest.raises(FileNotFoundError):
        episode_stop(tmp_path)
    (tmp_path / "network.har").write_text('{"log":{"entries":[]}}')
    with pytest.raises(ValueError):
        episode_stop(tmp_path)
    (tmp_path / "network.har").write_text('{"log":{"entries":[{}]}}')
    assert episode_stop(tmp_path) == "invalid_action"
    (tmp_path / "episode.json").write_text('{"stop_reason":"exception","error_type":"InferenceError"}')
    with pytest.raises(ValueError, match="unexpectedly"):
        episode_stop(tmp_path)
    (tmp_path / "episode.json").write_text('{"stop_reason":"terminated"}')
    with pytest.raises(FileNotFoundError):
        episode_stop(tmp_path)
