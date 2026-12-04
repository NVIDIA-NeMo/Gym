# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build, and optionally push, the image bird_sql's sandboxes start from (see ``sandbox/Dockerfile``).

    python -m resources_servers.bird_sql.build_sandbox_image \\
        --split dev --image <registry>/bird-sql-verifier:<tag> --push

The image holds Python and the databases, so a sandbox has them on its disk when it starts and nothing is downloaded
per verification. Prompts and task rows are not part of it: the server sends each verification its two queries.

Databases come from ``--split`` (BIRD ``dev`` or ``train``, downloaded once to ``--bird-sql-dir`` if missing) and
from ``--databases-dir`` (any folder laid out as ``<db_id>/<db_id>.sqlite``); both can be given more than once. Only
the ``.sqlite`` files are taken. They are hard-linked into a temporary build context, so staging costs no disk
space, next to a ``MANIFEST.json`` that lists every ``db_id`` with its size and SHA-256. The image holds them at
``/data/bird_sql/databases``.

``--dry-run`` stages the databases and prints the manifest summary and the docker commands without running them.

TODO: the other dialects. Spark needs a JDK, pyspark and the Parquet copy ``setup_bird_spark`` writes; PostgreSQL
needs a server and a data directory loaded by ``setup_bird_postgres``. Both are built from these same SQLite files,
so they belong in this step.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from resources_servers.bird_sql.setup_bird_sql import ensure_bird_sql, ensure_bird_train


_BIRD_SQL_DIR = Path(__file__).parent
_DOCKERFILE_DIR = _BIRD_SQL_DIR / "sandbox"
MANIFEST_NAME = "MANIFEST.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def stage_databases(sources: list[Path], staging: Path) -> dict[str, dict[str, object]]:
    """Link every ``<db_id>/<db_id>.sqlite`` under ``sources`` into ``staging`` and write its manifest.

    Returns ``{db_id: {"bytes": ..., "sha256": ...}}``. Folders without their ``.sqlite`` file are skipped (BIRD's
    train folder holds one). Raises ``ValueError`` when two sources hold the same ``db_id`` or none holds a database.
    """
    manifest: dict[str, dict[str, object]] = {}
    for source in sources:
        for db_dir in sorted(p for p in source.iterdir() if p.is_dir()):
            db_id = db_dir.name
            sqlite_path = db_dir / f"{db_id}.sqlite"
            if not sqlite_path.is_file():
                continue
            if db_id in manifest:
                raise ValueError(f"db_id {db_id!r} is in more than one source; the image holds one database per db_id")
            target = staging / db_id / sqlite_path.name
            target.parent.mkdir(parents=True)
            try:
                os.link(sqlite_path.resolve(), target)
            except OSError:
                # Another filesystem (or one without hard links): copy instead.
                shutil.copyfile(sqlite_path, target)
            manifest[db_id] = {"bytes": target.stat().st_size, "sha256": _sha256(target)}
    if not manifest:
        raise ValueError(f"No <db_id>/<db_id>.sqlite found under: {', '.join(map(str, sources))}")
    (staging / MANIFEST_NAME).write_text(json.dumps({"databases": manifest}, indent=1, sort_keys=True) + "\n")
    return manifest


def docker_commands(image: str, staging: Path, *, platform: str, push: bool) -> list[list[str]]:
    commands = [
        [
            "docker",
            "build",
            "--platform",
            platform,
            "--build-context",
            f"databases={staging}",
            "-t",
            image,
            str(_DOCKERFILE_DIR),
        ]
    ]
    if push:
        commands.append(["docker", "push", image])
        # The digest is what a config should name: a tag can be pushed again with other content.
        commands.append(["docker", "inspect", "--format", "{{index .RepoDigests 0}}", image])
    return commands


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", required=True, help="the image reference to build, <registry>/<name>:<tag>")
    parser.add_argument("--split", action="append", choices=("dev", "train"), default=[], help="a BIRD split")
    parser.add_argument("--databases-dir", action="append", type=Path, default=[], help="<db_id>/<db_id>.sqlite")
    parser.add_argument("--bird-sql-dir", type=Path, default=_BIRD_SQL_DIR / ".bird_sql", help="BIRD download folder")
    parser.add_argument("--platform", default="linux/amd64")
    parser.add_argument("--push", action="store_true", help="push the image and print its digest reference")
    parser.add_argument("--dry-run", action="store_true", help="print the docker commands without running them")
    args = parser.parse_args(argv)

    sources = list(args.databases_dir)
    for split in args.split:
        if split == "dev":
            sources.append(ensure_bird_sql(args.bird_sql_dir))
        else:
            sources.append(ensure_bird_train(args.bird_sql_dir) / "train_databases")
    if not sources:
        parser.error("give at least one --split or --databases-dir")
    for source in sources:
        if not source.is_dir():
            parser.error(f"not a folder: {source}")

    # Next to the first source, so the hard links stay on one filesystem.
    staging = Path(tempfile.mkdtemp(prefix=".sandbox_image_context_", dir=sources[0].resolve().parent))
    try:
        manifest = stage_databases(sources, staging)
        total_gb = sum(int(entry["bytes"]) for entry in manifest.values()) / 1e9
        print(f"Staged {len(manifest)} databases, {total_gb:.2f} GB, from {len(sources)} source(s)")
        for command in docker_commands(args.image, staging, platform=args.platform, push=args.push):
            print("+ " + shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)
    finally:
        shutil.rmtree(staging)
    return 0


if __name__ == "__main__":
    sys.exit(main())
