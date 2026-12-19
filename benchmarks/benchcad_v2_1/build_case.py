# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Materialize the publisher's customized-harness task in its locked interpreter."""

import argparse
import json
import sys
from pathlib import Path


def build(checkout: Path, root: Path, case: str, split: str, revision: str, output: Path) -> None:
    sys.path.insert(0, str(checkout))
    from own_agent import build as publisher

    task, case_id = case.split("/")
    commit, tag = publisher.harness_rev()
    meta = {
        "harness_commit": commit,
        "harness_tag": tag,
        "scorer_child": publisher.run_py_constants()["SCORER_CHILD"],
        "verifier_memory_mb": json.loads((checkout / "own_agent/verifier_memory.json").read_text()),
    }
    record = publisher.build_case(root, task, case_id, output, meta)
    # The upstream standalone task builder stamps every task as Core. Our diagnostic splits must identify their source.
    pins = output / record["name"] / "tests/pins.json"
    provenance = json.loads(pins.read_text())
    if split != "core":
        provenance.update(
            data_repo="BenchCAD-org/benchcad-2-main" if split == "examples" else "BenchCAD/benchcad-2.0-public",
            data_revision=revision,
            data_commit=revision,
        )
    pins.write_text(json.dumps(provenance) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("case")
    parser.add_argument("split")
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    build(**vars(parser.parse_args()))
