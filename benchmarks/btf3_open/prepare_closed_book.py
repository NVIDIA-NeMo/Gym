# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare BTF-3 open closed-book: the reference agent's no-research prompt, with `submit_forecast` as the only tool.
Only the questions are downloaded; the corpus is not needed."""

from pathlib import Path

from benchmarks.btf3_open.prepare import DATA_DIR, RELEASE_DIR, prepare_entry


OUTPUT_FPATH = DATA_DIR / "btf3_open_closed_book.jsonl"


def prepare(release_dir: str = RELEASE_DIR) -> Path:
    return prepare_entry(closed_book=True, output_fpath=OUTPUT_FPATH, release_dir=release_dir)


if __name__ == "__main__":
    prepare()
