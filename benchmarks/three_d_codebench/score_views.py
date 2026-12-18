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
"""Run the pinned publisher's image-similarity scorer on a completed single-repeat Gym track."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from benchmarks.three_d_codebench.prepare import CODE_REV, DATA_REV, DATASET, VIEWS


SCORER_SHA256 = "e531e0aec54f390b7e47b38724bfe88f0d2c8797e712660e96c6816adebe37b4"


def collect_views(dataset: Path, rollouts: Path, *, results: Path, references: Path) -> None:
    """Stage every available view and keep empty folders for graded cases with no renders."""
    expected = {p.parent.name for p in dataset.glob("*/task.toml")}
    latest = {}
    with rollouts.open() as stream:
        for line in stream:
            row = json.loads(line)
            case = row["_ng_task_id"]["task_id"]
            attempt = row.get("_ng_attempt_index", 0)
            if case not in expected:
                raise ValueError(f"Unexpected category {case}")
            if case in latest and attempt == latest[case][0]:
                raise ValueError(f"Duplicate attempt for {case}; score one repeat at a time")
            if case not in latest or attempt > latest[case][0]:
                latest[case] = (attempt, row)
    if not expected or latest.keys() != expected:
        raise ValueError("The rollout file must cover every category in the selected dataset")
    for case, (_, row) in latest.items():
        if row.get("mask_sample") or row.get("reward") not in (0, 1):
            raise ValueError(f"Missing executability grade for {case}")
        dest = results / case / "renders"
        dest.mkdir(parents=True)
        logs = Path(row["turns"][-1]["verifier_logs_dir"])
        if not logs.is_absolute():
            logs = rollouts.parent / logs
        evidence = json.loads((logs / "execution.json").read_text())
        if evidence["case"] != case or (evidence["status"] == "OK") != bool(row["reward"]):
            raise ValueError(f"Verifier evidence does not match {case}")
        for name in VIEWS:
            view = logs / "renders" / name
            if row["reward"] or view.is_file():
                shutil.copyfile(view, dest / name)
        ref_dir = references / case / "images"
        ref_dir.mkdir(parents=True)
        for name in VIEWS:
            staged = dataset / case / "steps/model/workdir/views" / name
            if staged.is_file():
                shutil.copyfile(staged, ref_dir / name)
            else:
                path = f"3DCodeBench_ModelLogs/inputs/{case}/images/{name}"
                with urlopen(
                    f"https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REV}/{path}", timeout=90
                ) as src:
                    (ref_dir / name).write_bytes(src.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True, help=f"3DCodeBench source at {CODE_REV}")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", choices=("siglip2", "dinov3"), required=True)
    parser.add_argument(
        "--model", choices=("opencode", "single_turn"), default="opencode", help="Run label in the publisher's report"
    )
    parser.add_argument("--encoder-id", help="Optional local weights directory for the chosen encoder")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    scorer = args.checkout / "metrics/image_similarity.py"
    if hashlib.sha256(scorer.read_bytes()).hexdigest() != SCORER_SHA256:
        raise ValueError(f"Expected the official image_similarity.py from {CODE_REV}")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        root = Path(temporary)
        results = root / "results" / args.model
        references = root / "references"
        collect_views(args.dataset, args.rollouts, results=results, references=references)
        cmd = [
            sys.executable,
            str(scorer.resolve()),
            "--model",
            args.model,
            "--results-root",
            str(results.parent),
            "--data-root",
            str(references),
            "--encoder",
            args.encoder,
            "--device",
            args.device,
        ]
        if args.encoder_id:
            cmd.extend(["--encoder-id", args.encoder_id])
        subprocess.run(cmd, check=True)
        (results / "_metrics" / f"image_similarity_{args.encoder}.json").rename(args.output)


if __name__ == "__main__":
    main()
