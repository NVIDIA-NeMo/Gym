# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare case IDs for the BenchCAD 2.1 runners; model-visible files are staged by the publisher."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmarks.benchcad_v2_1.release import DATA_REVISIONS, case_directory, cases_in, check_checkout


DIRECTORY = Path(__file__).resolve().parent


def data_root(checkout: Path, *, split: str, data: Path | None) -> Path:
    if split == "examples":
        if data:
            raise ValueError("The examples come from the pinned release checkout")
        return checkout / "examples"
    if split not in DATA_REVISIONS:
        raise ValueError(f"Unknown BenchCAD split: {split}")
    if data:
        return data.resolve()
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(f"BenchCAD/benchcad-2.0-{split}", repo_type="dataset", revision=DATA_REVISIONS[split])
    )


def verify_inputs(root: Path, ids: list[str]) -> None:
    """Check release manifest entries for each selected case and its task instructions."""
    expected = {}
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        expected[filename] = digest
    for case in ids:
        folder = case_directory(root, case)
        prefix = folder.relative_to(root).as_posix() + "/"
        names = {name for name in expected if name.startswith(prefix)}
        if not names or names != {p.relative_to(root).as_posix() for p in folder.rglob("*") if p.is_file()}:
            raise ValueError(f"Unexpected or missing files in {case}")
        task = case.split("/")[0]
        for name in names | {f"{task}/TASK.md", f"{task}/eval.toml", "dataset.json"}:
            with (root / name).open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected[name]:
                    raise ValueError(f"BenchCAD checksum mismatch: {name}")


def prepare(
    checkout: str | None = None,
    split: str = "core",
    data: str | None = None,
    cases: list[str] | None = None,
    output: str | None = None,
) -> Path:
    """Prepare the selected release split and return its Gym input JSONL."""
    source = check_checkout(Path(checkout or os.environ["BENCHCAD_CHECKOUT"]))
    data = data or (os.environ.get("BENCHCAD_DATA") if split != "examples" else None)
    root = data_root(source, split=split, data=Path(data) if data else None)
    ids = cases_in(root, split=split)
    selected = ids if cases is None else cases
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(ids):
        raise ValueError(f"Invalid or duplicate case selection for {split}: {selected}")
    if split != "examples":
        verify_inputs(root, selected)
    path = Path(output) if output else DIRECTORY / "data" / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        for case in selected:
            row = {
                "task_id": case,
                "responses_create_params": {"input": []},
                "verifier_metadata": {"case": case, "split": split},
            }
            print(json.dumps(row), file=stream)
    tmp.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout")
    parser.add_argument("--split", choices=["core", "public", "examples"], default="core")
    parser.add_argument("--data")
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--output")
    print(prepare(**vars(parser.parse_args())))
