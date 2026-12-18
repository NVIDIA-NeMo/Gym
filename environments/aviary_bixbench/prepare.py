# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate task_idx JSONL for the BIXBENCH Aviary environment.

The Aviary app loads the underlying dataset internally. The Gym JSONL just
lists ``task_idx`` values to index into it.

Usage:
    python environments/aviary_bixbench/prepare.py --size 1000 --output environments/aviary_bixbench/data/train.jsonl
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for i in range(args.start, args.start + args.size):
            f.write(json.dumps({"task_idx": i, "responses_create_params": {"input": []}}) + "\n")
    print(f"Wrote {args.size} rows to {output_path}")


if __name__ == "__main__":
    main()
