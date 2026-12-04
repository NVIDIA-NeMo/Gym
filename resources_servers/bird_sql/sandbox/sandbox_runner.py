# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry point that runs inside the verification sandbox.

Usage: ``python sandbox_runner.py REQUEST_JSON RESULT_JSON``

Runs the gold query and the model's query on one database and compares their result sets with
``eval_utils.execute_and_compare``, the same code the server runs when it grades on its own host. The server uploads
``eval_utils.py`` next to this file with every verification, so the image only has to hold Python and the databases.

A query that fails or times out is a normal result (``error`` names which one). The runner exits nonzero only when
grading itself could not run, which the server treats as an infrastructure failure and masks.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from eval_utils import execute_and_compare


async def _grade(request: dict) -> dict:
    dialect = request["dialect"]
    if dialect != "sqlite":
        raise ValueError(f"Unsupported dialect in the sandbox runner: {dialect!r}")
    db_path = Path(request["db_path"])
    if not db_path.is_file():
        # Checked before connecting: sqlite3.connect would create an empty database here and then report the gold
        # query as broken, hiding that the image has no such database.
        return {"match": False, "error": "database_missing"}
    match, _gold, _pred, error = await execute_and_compare(
        db_path=db_path,
        gold_sql=request["gold_sql"],
        pred_sql=request["pred_sql"],
        # One verification per sandbox, so the two queries never wait on each other.
        semaphore=asyncio.Semaphore(1),
        timeout_s=request["timeout_s"],
    )
    return {"match": bool(match), "error": error}


def main(request_path: Path, result_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    # The request holds the gold query. Remove it before any model-written SQL runs in this sandbox.
    request_path.unlink()
    payload = asyncio.run(_grade(request))
    # Publish atomically so the server never reads a partially written result.
    pending = result_path.with_name(result_path.name + ".pending")
    pending.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(pending, result_path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
