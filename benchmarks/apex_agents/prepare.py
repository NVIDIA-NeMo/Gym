# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the gated Apex Agents evaluation split for ``gym eval prepare``."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from nemo_gym.config import HF_TOKEN_KEY_NAME, get_hf_token, maybe_get_global_config_dict


OUTPUT_FPATH = Path("benchmarks/apex_agents/data/apex_agents_benchmark.jsonl")
WORLD_CACHE_DIR = Path("benchmarks/apex_agents/data/world_cache")
TASK_FILES_CACHE_DIR = Path("benchmarks/apex_agents/data/task_files_cache")
DATASET_REPO = "mercor/apex-agents"
# Every download (tasks, worlds and task attachments) reads this one dataset commit, and each prepared row records it,
# so two prepares grade the same data and the runtime reads the same snapshot back from the offline cache.
DATASET_REVISION = "92c86856cf1b11f9833a8a076b3a45a63afa3929"
DATASET_REVISION_KEY = "dataset_revision"
# The agent session's per-task data; the Environment Server sends it to the agent, never to the verifier.
AGENT_CONTEXT_KEY = "agent_context"
AGENT_CONTEXT_FIELDS = ("task_id", "world_id", "task_input_files", "domain", "foundry_services")
EXCLUDED_WORLD_IDS = frozenset(
    {
        # Investment Banking Worlds 244 and 246 require external EDGAR/FMP data
        # that is not included in the public offline world artifacts.
        "world_43a921f91f0f4d2c85d8bd2774f9e681",
        "world_5970ed13783a463181bdf38337f0cad1",
    }
)
SERVICE_MAP = {
    "FMP": "fmp",
    "Edgar SEC": "edgar",
}

GRADING_TARGETS = {
    "message_in_console": {
        "scope": "console",
        "expected_file_type": "Final Answer Only (No Files)",
        "extensions": [],
    },
    "make_new_doc": {
        "scope": "files",
        "expected_file_type": "Word Documents (.docx, .doc, .odt)",
        "extensions": [".doc", ".docx", ".odt"],
    },
    "edit_existing_doc": {
        "scope": "files",
        "expected_file_type": "Word Documents (.docx, .doc, .odt)",
        "extensions": [".doc", ".docx", ".odt"],
    },
    "make_new_sheet": {
        "scope": "files",
        "expected_file_type": "Spreadsheets (.xlsx, .xls, .xlsm, .ods)",
        "extensions": [".xls", ".xlsm", ".xlsx", ".ods"],
    },
    "edit_existing_sheet": {
        "scope": "files",
        "expected_file_type": "Spreadsheets (.xlsx, .xls, .xlsm, .ods)",
        "extensions": [".xls", ".xlsm", ".xlsx", ".ods"],
    },
    "make_new_slide_deck": {
        "scope": "files",
        "expected_file_type": "Presentations (.pptx, .ppt, .odp)",
        "extensions": [".odp", ".ppt", ".pptx"],
    },
    "edit_existing_slide_deck": {
        "scope": "files",
        "expected_file_type": "Presentations (.pptx, .ppt, .odp)",
        "extensions": [".odp", ".ppt", ".pptx"],
    },
}


def rubric_with_grading_targets(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach held-out evaluation scope to every independently graded criterion."""
    target = GRADING_TARGETS.get(
        str(task.get("expected_output") or ""),
        {
            "scope": "both",
            "expected_file_type": "All output (modified files and final message in console)",
            "extensions": [],
        },
    )
    return [dict(criterion, grading_target=dict(target)) for criterion in task.get("rubric") or []]


def convert_task(task: dict[str, Any], world: dict[str, Any], *, revision: str = DATASET_REVISION) -> dict[str, Any]:
    """Keep task-visible fields separate from held-out verifier metadata."""
    foundry_services = sorted(
        {SERVICE_MAP[app["service_name"]] for app in world.get("apps") or [] if app.get("service_name") in SERVICE_MAP}
    )
    row = {
        "responses_create_params": {
            "input": [{"role": "user", "content": task["prompt"]}],
        },
        "task_id": task["task_id"],
        "world_id": task["world_id"],
        "task_input_files": task.get("task_input_files"),
        "domain": task.get("domain"),
        "foundry_services": foundry_services,
        DATASET_REVISION_KEY: revision,
        "verifier_metadata": {
            "task_name": task.get("task_name"),
            "expected_output": task.get("expected_output"),
            "rubric": rubric_with_grading_targets(task),
            "gold_response": task.get("gold_response"),
            "gold_response_type": task.get("gold_response_type"),
        },
    }
    # The task-visible fields again, for the agent session that runs the world (the row's top-level copy is the
    # Resources session's); the held-out verifier metadata stays out of it.
    row[AGENT_CONTEXT_KEY] = {
        "agent": {"values": {field: row[field] for field in AGENT_CONTEXT_FIELDS if row[field] is not None}}
    }
    return row


def prepare_rows(
    tasks_path: Path,
    worlds_path: Path,
    output: Path,
    *,
    limit: int | None = None,
    revision: str = DATASET_REVISION,
) -> int:
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    worlds = {world["world_id"]: world for world in json.loads(worlds_path.read_text(encoding="utf-8"))}
    rows = [
        convert_task(task, worlds.get(task["world_id"], {}), revision=revision)
        for task in tasks
        if task["world_id"] not in EXCLUDED_WORLD_IDS
    ]
    if limit is not None:
        rows = rows[:limit]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def prefetch_worlds(
    worlds_path: Path,
    *,
    cache_dir: Path,
    hf_token: str | None = None,
    revision: str = DATASET_REVISION,
) -> int:
    """Download every unique world ZIP into the offline cache used at runtime."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    worlds = json.loads(worlds_path.read_text(encoding="utf-8"))
    world_ids = sorted({world["world_id"] for world in worlds} - EXCLUDED_WORLD_IDS)
    for world_id in world_ids:
        kwargs: dict[str, Any] = {
            "repo_id": DATASET_REPO,
            "filename": f"world_files_zipped/{world_id}.zip",
            "repo_type": "dataset",
            "revision": revision,
            "cache_dir": str(cache_dir),
        }
        if hf_token:
            kwargs["token"] = hf_token
        hf_hub_download(**kwargs)
    return len(world_ids)


def prefetch_task_files(
    tasks_path: Path,
    *,
    cache_dir: Path,
    hf_token: str | None = None,
    revision: str = DATASET_REVISION,
) -> int:
    """Download all task-specific attachments into the runtime's offline cache."""
    from huggingface_hub import snapshot_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    task_ids = sorted(
        {
            task["task_id"]
            for task in tasks
            if task["world_id"] not in EXCLUDED_WORLD_IDS and task.get("task_input_files")
        }
    )
    if not task_ids:
        return 0

    kwargs: dict[str, Any] = {
        "repo_id": DATASET_REPO,
        "repo_type": "dataset",
        "revision": revision,
        "cache_dir": str(cache_dir),
        "allow_patterns": [f"task_files/{task_id}/**" for task_id in task_ids],
    }
    if hf_token:
        kwargs["token"] = hf_token
    snapshot_root = Path(snapshot_download(**kwargs))

    missing = [task_id for task_id in task_ids if not (snapshot_root / "task_files" / task_id).is_dir()]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise FileNotFoundError(f"Apex task attachments are missing for {preview}{suffix}")
    return len(task_ids)


def _resolve_hf_token() -> str | None:
    """Read ``hf_token`` from Gym's config without letting Hydra parse unrelated CLI flags."""
    global_config = maybe_get_global_config_dict()
    if global_config is not None:
        return global_config.get(HF_TOKEN_KEY_NAME)
    try:
        return get_hf_token()
    except (Exception, SystemExit):
        return None


def prepare(
    tasks_path: Path | None = None,
    worlds_path: Path | None = None,
    output: Path | None = None,
    *,
    limit: int | None = None,
    world_cache_dir: Path = WORLD_CACHE_DIR,
    task_files_cache_dir: Path = TASK_FILES_CACHE_DIR,
    hf_token: str | None = None,
    revision: str = DATASET_REVISION,
) -> Path:
    """Prepare Gym rows and the offline world cache required for rollouts, all from one dataset revision."""
    canonical_output = OUTPUT_FPATH
    if output is None:
        output = (
            canonical_output.with_stem(f"{canonical_output.stem}_limit{limit}")
            if limit is not None
            else canonical_output
        )
    else:
        output = Path(output)
        if limit is not None and output.resolve() == canonical_output.resolve():
            raise ValueError(
                f"Refusing to write a limited subset (limit={limit}) to the canonical benchmark path "
                f"{canonical_output}; pass a separate output path or omit output to write a subset file"
            )

    if hf_token is None:
        hf_token = _resolve_hf_token()

    if tasks_path is None or worlds_path is None:
        from huggingface_hub import hf_hub_download

        download_kwargs: dict[str, Any] = {
            "repo_id": DATASET_REPO,
            "repo_type": "dataset",
            "revision": revision,
        }
        if hf_token:
            download_kwargs["token"] = hf_token
        tasks_path = Path(hf_hub_download(filename="tasks_and_rubrics.json", **download_kwargs))
        worlds_path = Path(hf_hub_download(filename="world_descriptions.json", **download_kwargs))

    world_count = prefetch_worlds(worlds_path, cache_dir=world_cache_dir, hf_token=hf_token, revision=revision)
    print(f"cached {world_count} Apex Agents world ZIPs")
    task_file_count = prefetch_task_files(
        tasks_path, cache_dir=task_files_cache_dir, hf_token=hf_token, revision=revision
    )
    print(f"cached attachments for {task_file_count} Apex Agents tasks")
    # Publish prepared rows only after both offline caches are populated, and swap atomically so an
    # interrupted download or write cannot leave a file that is_prepared_data_current() mistakes for ready.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        count = prepare_rows(tasks_path, worlds_path, tmp_path, limit=limit, revision=revision)
        tmp_path.replace(output)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    print(f"wrote {count} Apex Agents rows from {DATASET_REPO}@{revision} to {output}")
    return output


def is_prepared_data_current(jsonl_fpath: str | Path) -> bool:
    """Whether every prepared row records the pinned revision and carries its agent context; ``gym eval prepare``
    prepares again otherwise."""
    path = Path(jsonl_fpath)
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return bool(rows) and all(
        row.get(DATASET_REVISION_KEY) == DATASET_REVISION and AGENT_CONTEXT_KEY in row for row in rows
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--worlds", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--world-cache-dir", type=Path, default=WORLD_CACHE_DIR)
    parser.add_argument("--task-files-cache-dir", type=Path, default=TASK_FILES_CACHE_DIR)
    parser.add_argument(
        "--revision",
        default=DATASET_REVISION,
        help="Dataset commit for every download; --tasks and --worlds must come from the same commit",
    )
    args = parser.parse_args()
    if (args.tasks is None) != (args.worlds is None):
        parser.error("--tasks and --worlds must be supplied together")
    prepare(
        tasks_path=args.tasks,
        worlds_path=args.worlds,
        output=args.output,
        limit=args.limit,
        world_cache_dir=args.world_cache_dir,
        task_files_cache_dir=args.task_files_cache_dir,
        hf_token=_resolve_hf_token(),
        revision=args.revision,
    )


if __name__ == "__main__":
    main()
