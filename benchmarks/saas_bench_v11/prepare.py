# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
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
    image_dir,
    raw_images_dir,
    bundle_root,
    output_fpath,
    task_selector="all",
    training_tasks=None,
    purpose="evaluation",
    **kwargs,
):
    """Materialize assets, then inventory in a clean child to isolate release imports."""
    if purpose not in {"evaluation", "grpo"}:
        raise ValueError("Unknown SaaS episode purpose")
    if purpose == "grpo" and not training_tasks:
        raise ValueError("GRPO requires a separate training task folder")
    output = Path(output_fpath)
    if output.exists():
        raise ValueError("Prepared dataset requires a new output file")
    root = prepare_bundle(
        data_dir=Path(data_dir),
        image_dir=Path(image_dir),
        raw_images_dir=Path(raw_images_dir),
        destination=Path(bundle_root),
        training_tasks=Path(training_tasks) if training_tasks else None,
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
  row["task_id"]=row["verifier_metadata"]["task_id"]
  row.update(task_source="saas_bench_agent",agent_ref={"type":"responses_api_agents","name":"saas_bench_agent"})
  row["agent_context"]={"agent":{"values":{"row":{k:row[k] for k in ("responses_create_params","verifier_metadata")}}}}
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
    for name in ["data-dir", "image-dir", "raw-images-dir", "bundle-root", "output-fpath"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--training-tasks")
    parser.add_argument("--purpose", choices=["evaluation", "grpo"], default="evaluation")
    parser.add_argument("--task-selector", default="all")
    print(prepare(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
