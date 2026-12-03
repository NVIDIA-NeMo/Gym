# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the pinned SaaS v1.1 release in the same flat JSONL shape as PR5969."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from responses_api_agents.saas_bench_agent.v11_runtime import PUBLIC_HARNESS, PUBLIC_VERSION, prepare_bundle


def prepare(
    *,
    data_dir,
    image_dir=None,
    raw_images_dir=None,
    bundle_root,
    output_fpath,
    task_selector="all",
    training_tasks=None,
    purpose="evaluation",
    opensandbox_images=None,
    **kwargs,
):
    """Materialize assets, then inventory in a clean child to isolate release imports."""
    if purpose not in {"evaluation", "grpo"}:
        raise ValueError("Unknown SaaS episode purpose")
    if purpose == "grpo" and not training_tasks:
        raise ValueError("GRPO requires a separate training task folder")
    if opensandbox_images:
        image_dir = image_dir or str(Path(opensandbox_images).resolve(strict=True).parent)
        raw_images_dir = raw_images_dir or image_dir
    if not image_dir or not raw_images_dir:
        raise ValueError("Provide local image directories, or --opensandbox-images for remote app execution")
    output = Path(output_fpath)
    if output.exists():
        raise ValueError("Prepared dataset requires a new output file")
    root = prepare_bundle(
        data_dir=Path(data_dir),
        image_dir=Path(image_dir),
        raw_images_dir=Path(raw_images_dir),
        destination=Path(bundle_root),
        training_tasks=Path(training_tasks) if training_tasks else None,
        opensandbox_images=Path(opensandbox_images) if opensandbox_images else None,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    script = """import json,sys
from pathlib import Path
from saas_bench.opencode.core import inventory,dataset_rows
root=Path(sys.argv[1]);purpose=sys.argv[2]
admission=json.loads((root/"environment-manifest.json").read_text())
tasks=inventory(root,"tasks" if purpose=="evaluation" else admission["training_tasks_dir"],sys.argv[3],require_verifier=purpose=="evaluation")
if purpose=="evaluation" and sys.argv[3]=="all" and len(tasks)!=106:raise ValueError("Expected pinned 106-task v1.1 evaluation set")
with Path(sys.argv[4]).open("x") as stream:
 for row in dataset_rows(tasks):
  row["verifier_metadata"].update(harness=sys.argv[5],harness_version=sys.argv[6],benchmark_version="v1.1",purpose=purpose)
  stream.write(json.dumps(row,ensure_ascii=False)+"\\n")
"""
    env = {**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            str(root),
            purpose,
            task_selector,
            str(output),
            PUBLIC_HARNESS,
            PUBLIC_VERSION,
        ],
        env=env,
        check=True,
    )
    return output


def main():
    """Prepare either official evaluation rows or a separate custom training task set."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data-dir", "bundle-root", "output-fpath"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--image-dir")
    parser.add_argument("--raw-images-dir")
    parser.add_argument("--training-tasks")
    parser.add_argument(
        "--opensandbox-images", help="Pinned OCI image/launch metadata manifest; no local SQSH required"
    )
    parser.add_argument("--purpose", choices=["evaluation", "grpo"], default="evaluation")
    parser.add_argument("--task-selector", default="all")
    print(prepare(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
