# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The completion record: the finish or abandon_task_finish call, kept in the task sandbox beside the files.

A harness whose sandbox cannot call the resources server writes it in the sandbox, and GDPVal reads it at verification
(``sandbox_config.completion_record``). This module needs only pydantic and the standard library, because the harness
stages it into the sandbox.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from resources_servers.gdpval.tool_api import AbandonTaskFinishRequest, FinishRequest


COMPLETION_RECORD_PATH = "/tmp/nemo-gym-gdpval-completion.json"
# A record holds a reason and a list of paths. The finish tools refuse a call whose record is larger, so a larger
# record was not written by them.
MAX_COMPLETION_RECORD_BYTES = 256 * 1024


def write_completion_record(body: FinishRequest | AbandonTaskFinishRequest, *, workdir: str, record_path: str) -> str:
    """Validate submitted files and atomically replace the completion record.

    Missing files, or a call whose record would exceed ``MAX_COMPLETION_RECORD_BYTES``, leave the previous record
    untouched, allowing the model to fix its call and retry.
    This records the model's submission; it does not judge correctness or certify task success.
    """
    if isinstance(body, FinishRequest):
        missing = [path for path in body.paths if not (Path(workdir) / path).is_file()]
        if missing:
            raise ValueError(f"ERROR: Files do not exist: {missing}. Verify paths and ensure files were saved.")
        tool = "finish"
    else:
        tool = "abandon_task_finish"
    record = json.dumps({"tool": tool, **body.model_dump()})
    size = len(record.encode())
    if size > MAX_COMPLETION_RECORD_BYTES:
        raise ValueError(
            f"ERROR: The call is too large to record ({size} bytes, limit {MAX_COMPLETION_RECORD_BYTES}). "
            "Shorten the reason or the list of paths and call it again."
        )
    target = Path(record_path)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(record)
    temporary.replace(target)
    return body.reason


def parse_completion_record(text: str) -> dict[str, Any] | None:
    """Return the recorded call, or None when the agent never finished; raise ValueError on any other content."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The completion record is not JSON: {error}") from error
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("The completion record is not an object")
    tool = data.get("tool")
    # The model's shell can write the record, so a tag that is not a string is an unknown tool, not a lookup error.
    models = {"finish": FinishRequest, "abandon_task_finish": AbandonTaskFinishRequest}
    model = models.get(tool) if isinstance(tool, str) else None
    if model is None:
        raise ValueError(f"The completion record names an unknown tool: {tool!r}")
    try:
        body = model.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"The completion record has invalid arguments: {error}") from error
    return {"tool": data["tool"], **body.model_dump()}
