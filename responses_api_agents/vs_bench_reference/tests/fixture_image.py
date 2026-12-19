# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the small Docker runtime used by the pinned bridge fixture."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

from benchmarks.vs_bench.reference_identity import validate_author_checkout
from resources_servers.vs_bench_reference.fixture_runtime import LOCK, download_author_source


REPO = Path(__file__).resolve().parents[3]
EVALUATOR_LOCK = REPO / "benchmarks/vs_bench/runtime/requirements-evaluator-linux-arm64.lock"
MODEL_PACKAGES = {
    "anyio",
    "certifi",
    "distro",
    "exceptiongroup",
    "h11",
    "httpcore",
    "httpx",
    "idna",
    "jiter",
    "openai",
    "sniffio",
    "tqdm",
}


def build_task_image(context: Path) -> str:
    # Reuse the verifier lock and the evaluator's hashed OpenAI dependency pins.
    packages = {
        block.split("==", 1)[0]: block for block in re.split(r"(?m)(?=^[a-z0-9_-]+==)", EVALUATOR_LOCK.read_text())
    }
    extra = "".join(packages[name] for name in sorted(MODEL_PACKAGES))
    (context / "requirements.lock").write_text(LOCK.read_text().rstrip() + "\n" + extra)
    source = download_author_source(context)
    validate_author_checkout(str(source), sys.executable)
    source.rename(context / "author")
    (context / "source.tar.gz").unlink()
    shutil.copyfile(Path(__file__).with_name("Dockerfile"), context / "Dockerfile")
    image_id = context / "image-id"
    subprocess.run(
        ["docker", "build", "--platform", "linux/amd64", "--iidfile", str(image_id), str(context)],
        check=True,
        timeout=600,
    )
    return image_id.read_text().strip()
