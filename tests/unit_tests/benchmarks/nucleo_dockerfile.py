# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read a Dockerfile as a list of instructions, for the static checks of the Nucleo agent and verifier images."""

import re
from pathlib import Path


def parse_dockerfile(path: Path) -> list[tuple[str, str]]:
    """(KEYWORD, argument text) per instruction, continuation lines joined and comments dropped."""
    logical, buffer = [], ""
    for line in path.read_text().splitlines():
        if not buffer and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if line.lstrip().startswith("#"):  # a comment inside a continued instruction
            continue
        buffer += line.rstrip("\\ ").rstrip() + " " if line.rstrip().endswith("\\") else line + "\n"
        if not line.rstrip().endswith("\\"):
            logical.append(buffer.strip())
            buffer = ""
    return [(text.split(None, 1)[0].upper(), text.split(None, 1)[1] if " " in text else "") for text in logical]


def runs(instructions) -> list[str]:
    return [argument for keyword, argument in instructions if keyword == "RUN"]


def run_containing(instructions, needle: str) -> str:
    matches = [run for run in runs(instructions) if needle in run]
    assert len(matches) == 1, f"expected one RUN with {needle!r}, found {len(matches)}"
    return matches[0]


def env_values(instructions) -> dict[str, str]:
    values = {}
    for keyword, argument in instructions:
        if keyword == "ENV":
            for name, value in re.findall(r"(\w+)=(\S+)", argument):
                values[name] = value
    return values
