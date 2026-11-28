# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rows of a task file name the file by its content, so they run from a copy of the file in another folder."""

import shutil
from pathlib import Path

from environment_servers.inspect.tests.conftest import (
    TOY_TASKS,
    expected_reward,
    live_server,
    prepare,
    requires_worker,
)


@requires_worker
def test_rows_prepared_from_one_folder_run_from_a_copy_of_the_task_file_in_another(tmp_path: Path):
    first, second = tmp_path / "first" / "quiz_tasks.py", tmp_path / "second" / "quiz_tasks.py"
    for path in (first, second):
        path.parent.mkdir()
        shutil.copy(TOY_TASKS, path)
    rows = prepare(tmp_path, f"inspect:{first}@toy", task_args={"count": 2})["rows"]
    # The rows hold no path, and the folder they were prepared from is gone when they run.
    assert all(str(tmp_path) not in row["task_input"]["task"] for row in rows)
    shutil.rmtree(first.parent)

    with live_server(tmp_path, max_workers=1, source_file_path=[str(second)]) as live:
        status, reply = live.run(rows[0], "r0")
        second.write_text(second.read_text() + "\n# edited\n")
        # The file is no longer the one the rows were prepared from: the next sample is not run from it.
        edited_status, edited = live.run(rows[1], "r1")

    assert status == 200
    assert reply["result"]["reward"] == expected_reward("Say the word output. (0)")
    assert reply["result"]["task"] == rows[0]["task_input"]["task"]
    assert edited.get("result") is None
    assert "not the file the rows were prepared from" in str(edited)
