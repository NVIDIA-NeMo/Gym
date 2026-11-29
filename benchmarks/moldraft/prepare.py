# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MolDraft rows from a local copy of MolDraft-data. Evaluation only.

MolDraft-data has no licence file, and some of its drawings carry licences of their own, so Gym neither downloads
nor redistributes it. Set MOLDRAFT_DATA_DIR to a copy you may use at commit SOURCE_COMMIT: preparation refuses files
that differ from that commit, and writes one row per registered case with the released prompts and paths into the
copy. Rows never hold a drawing or a reference structure, and the agent sees the drawing only under an anonymous file
name.
"""

import json
import os
from pathlib import Path

from resources_servers.moldraft.cases import PINNED_SHA256, SOURCE_COMMIT, registered_cases


OUTPUT_PATH = Path(__file__).parent / "data" / "moldraft_benchmark.jsonl"


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "name": name, "description": description, "strict": False, "parameters": parameters}


STRING, NUMBER, INTEGER = {"type": "string"}, {"type": "number"}, {"type": "integer"}
CONSTRAINTS = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["atoms", "value"],
        "properties": {"atoms": {"type": "array", "items": INTEGER}, "value": NUMBER},
    },
}
# Tool names, arguments and types as in MolDraft's released session records.
TOOLS = [
    _tool(
        "view_png_file",
        "Returns an image file to the model.",
        {"png_file_relative_path": STRING},
        ["png_file_relative_path"],
    ),
    _tool("bash_kernel", "Runs a shell command in the working directory.", {"command": STRING}, ["command"]),
    _tool(
        "view_molecule",
        "Renders a coordinate file with atom indices and element labels and lets the agent rotate the view.",
        {
            "xyz_file_relative_path": STRING,
            "left_right_deg": NUMBER,
            "up_down_deg": NUMBER,
            "reset_view": {"type": "boolean"},
        },
        ["xyz_file_relative_path", "left_right_deg", "up_down_deg"],
    ),
    _tool(
        "constraint_xtb",
        "Runs a GFN2-xTB geometry optimisation on a coordinate file, optionally under distance, angle, or dihedral "
        "constraints.",
        {
            "input_xyz": STRING,
            "output_xyz": STRING,
            "gfn_method": {"type": "string", "enum": ["gfn0", "gfn1", "gfn2", "gfnff"]},
            "ncores": INTEGER,
            "charge": INTEGER,
            "uhf": INTEGER,
            "force_constant": NUMBER,
            "distance_constraints": CONSTRAINTS,
            "angle_constraints": CONSTRAINTS,
            "dihedral_constraints": CONSTRAINTS,
        },
        ["input_xyz", "output_xyz"],
    ),
]


def prepare(data_dir: str | None = None, output: Path = OUTPUT_PATH) -> Path:
    """Write the benchmark rows for the MolDraft-data copy at ``data_dir`` (default: MOLDRAFT_DATA_DIR)."""
    data_dir = data_dir or os.environ.get("MOLDRAFT_DATA_DIR")
    if not data_dir or not Path(data_dir).is_absolute():
        raise ValueError(
            f"Set MOLDRAFT_DATA_DIR to the absolute path of a local MolDraft-data copy at commit {SOURCE_COMMIT}. "
            "Gym does not download it (see benchmarks/moldraft/README.md)"
        )
    root = Path(data_dir)
    cases = registered_cases(root, PINNED_SHA256)
    system = (root / "configuration/system_prompt.txt").read_text(encoding="utf-8")
    user = (root / "configuration/user_prompt.txt").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for task in cases.values():
            row = {
                "responses_create_params": {
                    "input": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user.replace("{anonymous_png}", task.png_name)},
                    ],
                    "tools": TOOLS,
                    "parallel_tool_calls": False,
                },
                "verifier_metadata": task.model_dump(),
            }
            stream.write(json.dumps(row) + "\n")
    print(f"Wrote {len(cases)} MolDraft rows to {output}")
    return output


if __name__ == "__main__":
    prepare()
