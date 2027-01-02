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
"""MRCR variant: Nemotron-3-Super tokenizer with a 1M token cap.

Same data + grading as ``prepare.py``, but counts ``n_tokens`` with
the ``nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`` HuggingFace
tokenizer and drops samples whose tokenized conversation exceeds
1048576 tokens (Nemotron-3-Super's native 1M context window).

Paired with ``config_n3_1m.yaml``. Requires HF auth for the gated
NVIDIA repo (``HF_TOKEN`` env or ``huggingface-cli login``).
"""

import argparse
from pathlib import Path

from benchmarks.mrcr.prepare import MAX_DEFAULT_NUM_WORKERS, default_num_workers
from benchmarks.mrcr.prepare import prepare as _prepare


TOKENIZER_NAME = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"  # pragma: allowlist secret
MAX_CONTEXT_TOKENS = 1048576
OUTPUT_FPATH = Path(__file__).parent / "data" / "mrcr_n3_1m_benchmark.jsonl"


def prepare(*, num_workers: int | None = None) -> Path:
    resolved_workers = default_num_workers() if num_workers is None else num_workers
    return _prepare(
        tokenizer_name=TOKENIZER_NAME,
        max_context_tokens=MAX_CONTEXT_TOKENS,
        output_fpath=OUTPUT_FPATH,
        num_workers=resolved_workers,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num_workers",
        "--num-workers",
        dest="num_workers",
        type=int,
        default=None,
        help=(
            "Tokenizer worker processes; output retains source order. "
            f"Default: min(available CPUs, {MAX_DEFAULT_NUM_WORKERS})"
        ),
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    prepare(num_workers=args.num_workers)
