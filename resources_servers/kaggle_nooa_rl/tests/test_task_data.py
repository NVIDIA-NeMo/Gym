# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task-data schema, the dataset builder and /seed_session share one task-ID rule."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nemo_gym.data import load_task_data_schema, normalize_task_fields
from resources_servers.kaggle_nooa_rl import app
from resources_servers.kaggle_nooa_rl.make_dataset import make_rows
from resources_servers.kaggle_nooa_rl.task_data import TaskData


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


def test_missing_task_id_is_rejected_and_extra_fields_are_kept() -> None:
    with pytest.raises(ValidationError):
        TaskData.model_validate({})
    row = TaskData.model_validate({"task_id": "t1", "task_group": "g"})
    assert row.model_extra == {"task_group": "g"}


def test_seed_session_validates_task_data_with_the_schema() -> None:
    """Drift gate: the episode seed validates task_data with the same model the dataset schema exports."""
    assert app.KaggleNOOARLResourcesServer.seed_request_model is TaskData
    assert issubclass(app.KaggleVerifyRequest, TaskData)
