# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task-data schema, the dataset builder and /seed_session share one task-ID rule."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nemo_gym.data.task_data import load_task_data_schema, normalize_task_fields
from resources_servers.kaggle_nooa_rl import app
from resources_servers.kaggle_nooa_rl.make_dataset import make_rows
from resources_servers.kaggle_nooa_rl.task_data import TASK_ID_PATTERN, TaskData


SERVER_DIR = Path(__file__).resolve().parents[1]
BAD_IDS = ["../wrong-task", ".hidden", "a/b", "", "-x", "a b"]


def test_generated_rows_validate_against_the_loaded_schema() -> None:
    schema = load_task_data_schema(SERVER_DIR)
    rows = make_rows(["spaceship-titanic", "task_1.v2"])
    for row in rows:
        fields, conflicts = normalize_task_fields(row)
        assert not conflicts
        schema.validate_python(fields)


@pytest.mark.parametrize("task_id", BAD_IDS)
def test_builder_and_schema_reject_bad_ids(task_id: str) -> None:
    with pytest.raises(ValidationError):
        make_rows([task_id])
    with pytest.raises(ValidationError):
        TaskData.model_validate({"task_id": task_id})


def test_missing_task_id_is_rejected_and_routing_fields_are_kept() -> None:
    with pytest.raises(ValidationError):
        TaskData.model_validate({})
    row = TaskData.model_validate({"task_id": "t1", "episode_id": "e1", "after": 2, "task_group": "g"})
    assert row.model_extra == {"episode_id": "e1", "after": 2, "task_group": "g"}


def test_seed_session_uses_the_schema_rule() -> None:
    """Drift gate: the runtime check is compiled from the schema's pattern, and the request names the same field."""
    assert app.TASK_ID.pattern == TASK_ID_PATTERN
    assert "task_id" in app.KaggleSeedSessionRequest.model_fields
    for task_id in BAD_IDS:
        assert not app.TASK_ID.fullmatch(task_id)
    assert app.TASK_ID.fullmatch("spaceship-titanic")
