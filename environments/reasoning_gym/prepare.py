# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download reasoning_gym training data from HuggingFace.

Usage:
    python environments/reasoning_gym/prepare.py
    python environments/reasoning_gym/prepare.py --split train
"""

import argparse
import shutil
from pathlib import Path


REPO_ID = "nvidia/Nemotron-RL-ReasoningGym-v1"
ARTIFACTS = {
    "train": "data/train.jsonl",
}


def prepare(split: str) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("pip install huggingface_hub")

    output_path = Path(__file__).parent / "data" / f"{split}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy the published JSONL as is. datasets.load_dataset would parse it with Arrow's JSON reader, which
    # cannot infer one schema when a `metadata` value changes JSON type between rows.
    downloaded = hf_hub_download(repo_id=REPO_ID, filename=ARTIFACTS[split], repo_type="dataset")
    shutil.copyfile(downloaded, output_path)

    with output_path.open() as f:
        num_rows = sum(1 for _ in f)
    print(f"Wrote {num_rows} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=list(ARTIFACTS))
    args = parser.parse_args()
    prepare(args.split)


if __name__ == "__main__":
    main()
