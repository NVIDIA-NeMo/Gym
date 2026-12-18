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
"""Prepare one published 3DCodeBench coding-agent track as Harbor task folders."""

import argparse
import hashlib
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from benchmarks.three_d_codebench.publisher_inputs import IMAGE_TASK_USER_TEXT


DATASET = "YipengGao/3DCode"
DATA_REV = "b9ebb354234efcec00573e31917a07fe11603742"
CODE_REV = "ed9b49432de0b9c0ef3cadcb242f121edfc5acb4"
RENDER_URL = f"https://raw.githubusercontent.com/gaoypeng/3dcodebench/{CODE_REV}/core/render.py"
RENDER_SHA256 = "0b026a835e385338b396604ccb48d2555ff3ef74786cb4ba80ff83f78fbc1934"
TEMPLATES = Path(__file__).resolve().parent / "harbor"
VIEWS = tuple(f"Image_{frame:03d}.png" for frame in (5, 15, 25, 35))
TRACKS = ("text_to_3d", "image_to_3d")


def prepare(
    output: Path, *, track: str, image: str, cases: list[str] | None = None, single_turn: bool = False
) -> Path:
    """Materialize the selected track from immutable data, including the reference solution for oracle validation."""
    if track not in TRACKS or not image.strip():
        raise ValueError("Choose a supported track and supply the Blender/OpenCode image")
    if output.exists():
        raise FileExistsError(output)
    with urlopen(
        f"https://huggingface.co/api/datasets/{DATASET}/tree/{DATA_REV}/3DCodeBench?limit=1000", timeout=60
    ) as response:
        roster = sorted(Path(entry["path"]).name for entry in json.load(response) if entry["type"] == "directory")
    if len(roster) != 212 or any(not re.fullmatch(r"[A-Za-z0-9_]+_seed0", case) for case in roster):
        raise ValueError("Unexpected 3DCodeBench release inventory")
    selected = roster if cases is None else cases
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(roster):
        raise ValueError("Choose distinct category IDs from the published benchmark")

    def fetch(name: str) -> bytes:
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REV}/{name}"
        for delay in (1, 4, None):
            try:
                with urlopen(url, timeout=90) as response:
                    return response.read()
            except (URLError, TimeoutError) as exc:
                if delay is None or (isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}):
                    raise
                time.sleep(delay)
        raise AssertionError("unreachable")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        with urlopen(RENDER_URL, timeout=60) as response:
            renderer = response.read()
        if hashlib.sha256(renderer).hexdigest() != RENDER_SHA256:
            raise ValueError("The upstream renderer digest differs from the pinned revision")
        with urlopen(
            f"https://raw.githubusercontent.com/gaoypeng/3dcodebench/{CODE_REV}/LICENSE", timeout=60
        ) as response:
            license_text = response.read()
        release_track = track.replace("3d", "3D") + "_agent"

        if single_turn:
            url = (
                f"https://raw.githubusercontent.com/gaoypeng/3dcodebench/{CODE_REV}/prompts/{track}_system_prompt.txt"
            )
            with urlopen(url, timeout=60) as response:
                system_prompt = response.read()

        def write_task(case: str) -> None:
            task = staging / case
            step = task / "steps/model"
            step.mkdir(parents=True)
            prompt_file = f"3DCodeBench_ModelLogs/agent_logs/{release_track}/gpt-5.5/{case}/agent_prompt.txt"
            prompt = fetch(prompt_file).decode()
            prompt = prompt.replace(f"/lab/yipeng/infinigen/eval/results/{release_track}/gpt-5.5/{case}", "/workspace")
            prompt = prompt.replace("/lab/yipeng/software/blender-5.0.0-linux-x64/blender", "blender")
            if "/lab/" in prompt:
                raise ValueError(f"Unrecognized publisher path in {prompt_file}")
            budget = re.search(r"Hard time budget: (\d+)s", prompt)
            if budget is None:
                raise ValueError(f"Missing agent time budget in {prompt_file}")
            if track == "image_to_3d":
                views = step / "workdir/views"
                views.mkdir(parents=True)
                for name in VIEWS:
                    ref = fetch(f"3DCodeBench_ModelLogs/inputs/{case}/images/{name}")
                    (views / name).write_bytes(ref)
                view_paths = "\n".join(f"/workspace/views/{name}" for name in VIEWS)
                prompt = (
                    f"{prompt.rstrip()}\n\n"
                    f"Use the Read tool on these four published reference images before writing code:\n{view_paths}\n"
                )
            if single_turn:
                (task / "system_prompt.txt").write_bytes(system_prompt)
                (task / "single_turn_track.txt").write_text(track)
                prompt = (
                    IMAGE_TASK_USER_TEXT
                    if track == "image_to_3d"
                    else fetch(f"3DCodeBench_ModelLogs/inputs/{case}/prompt_description.txt").decode().strip()
                )
            (step / "instruction.md").write_text(prompt)
            tests = task / "tests"
            tests.mkdir()
            (tests / "render.py").write_bytes(renderer)
            (tests / "render.LICENSE").write_bytes(license_text)
            for name in ("verify.py", "build_scene.py", "load_scene.py"):
                shutil.copyfile(TEMPLATES / name, tests / name)
            (tests / "test.sh").write_text(f"#!/bin/sh\nexec python3 -I /tests/verify.py {case}\n")
            solution = task / "solution"
            solution.mkdir()
            (solution / "reference.py").write_bytes(fetch(f"3DCodeBench/{case}/{case}.py"))
            (solution / "solve.sh").write_text(f"#!/bin/sh\nset -eu\ncp /solution/reference.py /workspace/{case}.py\n")
            (task / "task.toml").write_text(
                (TEMPLATES / "task.toml")
                .read_text()
                .format(image=json.dumps(image), script=json.dumps(f"/workspace/{case}.py"), budget=int(budget[1]))
            )

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(write_task, selected))
        manifest = (TEMPLATES / "dataset.toml").read_text().format(track=track)
        if single_turn:
            manifest = manifest.replace(f"3dcodebench/{track}", f"3dcodebench/{track}_single_turn")
            manifest = manifest.replace('"opencode_agent"', '"simple_agent"')
        (staging / "dataset.toml").write_text(manifest)
        staging.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--single-turn", action="store_true", help="Use the published single-shot prompts")
    parser.add_argument("--case", action="append", dest="cases")
    print(prepare(**vars(parser.parse_args())))
