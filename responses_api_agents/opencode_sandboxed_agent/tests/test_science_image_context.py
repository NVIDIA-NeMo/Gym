# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shlex
from pathlib import Path


def test_every_local_copy_input_is_in_the_build_context() -> None:
    image = Path(__file__).parents[1] / "offline_science_image"
    patterns = [
        line.strip()
        for line in (image / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    # Both image directories use an explicit allowlist, including parent directories.
    assert patterns[0] == "*" and all(pattern.startswith("!") for pattern in patterns[1:])
    included = {pattern[1:] for pattern in patterns[1:]}
    for line in (image / "Dockerfile").read_text().splitlines():
        if not line.startswith("COPY ") or "--from=" in line:
            continue
        for source in shlex.split(line)[1:-1]:
            assert (image / source).is_file(), f"{source} does not exist"
            assert source in included, f"{source} is excluded from the build context"
            for parent in Path(source).parents:
                if parent != Path("."):
                    assert f"{parent}/" in included, f"{parent} is excluded from the build context"
