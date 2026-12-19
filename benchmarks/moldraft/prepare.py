# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MolDraft: fetch MolDraft-data at a pinned commit and write one benchmark row per molecule.

MolDraft-data carries no licence file, so it is downloaded here and never committed. The system prompt is taken
byte for byte from their Kimi K3 session records (their prompt plus the no-parallel-tools line the paper's Appendix C
gives for qwen3.8-max and kimi-k3), the user prompt from configuration/user_prompt.txt.
"""

import csv
import hashlib
import io
import json
import random
import tarfile
import urllib.request
from pathlib import Path


COMMIT = "b4954fba9c42f83d1f413f16fedbd9ef022dad00"
VERIFIER_SHA256 = "78f798fceb8373e6acbab677e7534e20dfd873ec5867afbe35a0ccdcfec3a00c"
URL = f"https://codeload.github.com/the-matter-lab/MolDraft-data/tar.gz/{COMMIT}"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "resources_servers/moldraft/data/MolDraft-data"
OUT = Path(__file__).parent / "data/moldraft_benchmark.jsonl"
KEEP = ("data/", "benchmark/", "configuration/", "results/final_results/kimi-k3/sessions/np_cholesterol/")


def _fn(name, description, properties, required):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": False,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }


STRING, NUMBER, INTEGER = {"type": "string"}, {"type": "number"}, {"type": "integer"}
CONSTRAINTS = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["atoms", "value"],
        "properties": {"atoms": {"type": "array", "items": INTEGER}, "value": NUMBER},
    },
}
# Names, arguments and types as in the released session records, descriptions from the paper (Appendix B.1).
TOOLS = [
    _fn(
        "view_png_file",
        "Returns an image file to the model.",
        {"png_file_relative_path": STRING},
        ["png_file_relative_path"],
    ),
    _fn("bash_kernel", "Runs a shell command in the working directory.", {"command": STRING}, ["command"]),
    _fn(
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
    _fn(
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


def fetch() -> None:
    if (DATA / ".commit").is_file() and (DATA / ".commit").read_text().strip() == COMMIT:
        return
    raw = urllib.request.urlopen(URL, timeout=300).read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member in tar.getmembers():
            rel = member.name.split("/", 1)[-1]
            if member.isfile() and rel.startswith(KEEP) and ".." not in rel.split("/"):
                target = DATA / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
    (DATA / ".commit").write_text(COMMIT + "\n")


def prepare() -> Path:
    fetch()
    verifier = (DATA / "benchmark/structure_verifier.py").read_bytes()
    if hashlib.sha256(verifier).hexdigest() != VERIFIER_SHA256:
        raise RuntimeError("structure_verifier.py does not match the released v18 verifier")
    session = json.loads((DATA / "results/final_results/kimi-k3/sessions/np_cholesterol/transcript.json").read_text())
    system = session[0]["content"]
    user = (DATA / "configuration/user_prompt.txt").read_text()
    index = list(csv.DictReader(open(DATA / "data/index.csv")))
    desc = {r["name"]: r for r in csv.DictReader(open(DATA / "data/descriptors.tsv"), delimiter="\t")}
    order = list(range(len(index)))
    random.Random(42).shuffle(order)  # anonymous file names, as theirs, never the molecule's name
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for anon, i in enumerate(order, 1):
            row, d = index[i], desc[index[i]["id"]]
            png_name = f"mol_{anon:04d}.png"
            f.write(
                json.dumps(
                    {
                        "responses_create_params": {
                            "input": [
                                {"role": "system", "content": system},
                                {"role": "user", "content": user.format(anonymous_png=png_name)},
                            ],
                            "tools": TOOLS,
                            "parallel_tool_calls": False,
                        },
                        "verifier_metadata": {
                            "case_id": f"mol_{anon:04d}",
                            "name": row["id"],
                            "category": row["category"],
                            "png": f"data/{row['image']}",
                            "png_name": png_name,
                            "reference": f"data/{row['reference']}",
                            "charge": int(d["charge"]),
                            "uhf": int(d["multiplicity"]) - 1,
                        },
                    }
                )
                + "\n"
            )
    print(f"Wrote {len(index)} rows to {OUT}")
    return OUT


if __name__ == "__main__":
    prepare()
