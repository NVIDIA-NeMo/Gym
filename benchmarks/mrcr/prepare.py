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
"""Prepare the MRCR benchmark data.

Source: https://huggingface.co/datasets/openai/mrcr

Ported from:
    https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/dataset/mrcr/prepare.py

Each row in the upstream dataset has a `prompt` field that is a JSON-stringified
list of OpenAI chat messages. We parse it into `responses_create_params.input`
and count tokens by summing the per-message tokenized lengths.

Defaults: tokenizer ``o200k_base`` (tiktoken) for the ``n_tokens``
field, with no length filter. For a 128k-context variant using the
Nemotron-3-Super HF tokenizer, see ``prepare_n3_128k.py`` and
``config_n3_128k.yaml``.

Invocation
----------

``gym eval prepare`` calls ``prepare()`` with no arguments, using
the defaults below. To build a custom variant, run this script
directly::

    python benchmarks/mrcr/prepare.py \\
        --tokenizer_name nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 \\
        --max_context_tokens 131072
"""

import argparse
import json
import logging
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from multiprocessing import current_process, get_context
from pathlib import Path
from typing import Any

import tiktoken
from datasets import load_dataset
from tqdm import tqdm


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
DEFAULT_OUTPUT_FPATH = DATA_DIR / "mrcr_benchmark.jsonl"

DEFAULT_TOKENIZER_NAME = "o200k_base"
DEFAULT_MAX_CONTEXT_TOKENS: int | None = None  # no filter by default
# Each spawned worker loads its own tokenizer, so bound the default to stay within
# modest memory budgets (e.g. login nodes) on high-core hosts.
MAX_DEFAULT_NUM_WORKERS = 8
_worker_token_counter: Callable[[str], int] | None = None
_worker_tokenizer_name: str | None = None
_worker_max_context_tokens: int | None = None


def default_num_workers() -> int:
    """Return a bounded default worker count respecting CPU affinity and host memory."""
    available: int | None = None
    if hasattr(os, "process_cpu_count"):
        available = os.process_cpu_count()
    if available is None and hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    if available is None:
        available = os.cpu_count()
    return max(1, min(available or 1, MAX_DEFAULT_NUM_WORKERS))


def _build_token_counter(tokenizer_name: str) -> Callable[[str], int]:
    """Return a ``text -> token_count`` function.

    Tries ``tiktoken.get_encoding`` first; if the name isn't a tiktoken
    encoding, falls back to ``transformers.AutoTokenizer``.
    """
    try:
        enc = tiktoken.get_encoding(tokenizer_name)
        return lambda text: len(enc.encode(text, disallowed_special=()))
    except ValueError:
        from transformers import AutoTokenizer

        hf_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        return lambda text: len(hf_tokenizer.encode(text, add_special_tokens=False))


def _count_message_tokens(
    messages: list[dict],
    count_one: Callable[[str], int],
    *,
    max_tokens: int | None = None,
) -> int:
    """Sum tokens across every message's ``content`` field.

    Matches the per-message summing used by ``nemo_skills/dataset/mrcr/prepare.py``
    and the official openai/mrcr grading setup. When ``max_tokens`` is set, stops
    once the running sum exceeds the limit so over-cap rows skip remaining turns.
    """
    total = 0
    for message in messages:
        total += count_one(message["content"])
        if max_tokens is not None and total > max_tokens:
            break
    return total


def _initialize_worker(tokenizer_name: str, max_context_tokens: int | None = None) -> None:
    global _worker_token_counter, _worker_tokenizer_name, _worker_max_context_tokens
    # Avoid Rust tokenizer thread pools oversubscribing CPUs across worker processes.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _worker_token_counter = None
    _worker_tokenizer_name = tokenizer_name
    _worker_max_context_tokens = max_context_tokens


def _prepare_entry(entry: dict) -> dict | None:
    global _worker_token_counter
    if _worker_token_counter is None:
        if _worker_tokenizer_name is None:
            raise RuntimeError("MRCR preparation worker has no tokenizer name")
        # Load in the task so failures propagate to the parent instead of
        # repeatedly killing and respawning pool initializers.
        _worker_token_counter = _build_token_counter(_worker_tokenizer_name)
    messages = json.loads(entry["prompt"])
    n_tokens = _count_message_tokens(messages, _worker_token_counter, max_tokens=_worker_max_context_tokens)
    if _worker_max_context_tokens is not None and n_tokens > _worker_max_context_tokens:
        return None
    return {
        "responses_create_params": {"input": messages},
        "expected_answer": entry["answer"],
        "random_string_to_prepend": entry["random_string_to_prepend"],
        "n_needles": entry["n_needles"],
        "n_tokens": n_tokens,
    }


def _iter_prepared_entries(pool: Any, dataset: Iterable[dict], max_in_flight: int) -> Iterator[dict | None]:
    """Submit at most ``max_in_flight`` rows at a time while preserving source order."""
    pending: deque[Any] = deque()
    entries = iter(dataset)
    for _ in range(max_in_flight):
        try:
            entry = next(entries)
        except StopIteration:
            break
        pending.append(pool.apply_async(_prepare_entry, (entry,)))
    while pending:
        result = pending.popleft().get()
        try:
            entry = next(entries)
        except StopIteration:
            pass
        else:
            pending.append(pool.apply_async(_prepare_entry, (entry,)))
        yield result


def prepare(
    tokenizer_name: str = DEFAULT_TOKENIZER_NAME,
    max_context_tokens: int | None = DEFAULT_MAX_CONTEXT_TOKENS,
    output_fpath: Path = DEFAULT_OUTPUT_FPATH,
    *,
    num_workers: int | None = None,
) -> Path:
    """Prepare rows in source order with one tokenizer per worker process."""
    if num_workers is None:
        num_workers = default_num_workers()
    if type(num_workers) is not int or num_workers < 1:
        raise ValueError("num_workers must be a positive integer")
    if num_workers > 1 and current_process().daemon:
        logging.getLogger(__name__).warning(
            "Running preparation sequentially inside a daemon worker; "
            "set num_prepare_benchmark_processes=1 to enable inner num_workers parallelism."
        )
        num_workers = 1
    output_fpath = Path(output_fpath)
    output_fpath.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("openai/mrcr", split="train")
    total_rows = len(dataset)
    effective_workers = min(num_workers, total_rows) if total_rows > 0 else 1
    if effective_workers == 1:
        _initialize_worker(tokenizer_name, max_context_tokens)
    # Spawn avoids inheriting initialized tokenizer thread pools from a caller.
    workers = (
        get_context("spawn").Pool(
            effective_workers,
            initializer=_initialize_worker,
            initargs=(tokenizer_name, max_context_tokens),
        )
        if effective_workers > 1
        else nullcontext()
    )

    kept = 0
    skipped_tokens = 0
    with workers as pool, output_fpath.open("w", encoding="utf-8") as fout:
        samples = (
            _iter_prepared_entries(pool, dataset, max_in_flight=effective_workers * 2)
            if pool
            else map(_prepare_entry, dataset)
        )
        for sample in tqdm(samples, total=total_rows, desc="Preparing MRCR"):
            if sample is None:
                skipped_tokens += 1
                continue

            fout.write(json.dumps(sample) + "\n")
            kept += 1

    cap_str = "none" if max_context_tokens is None else str(max_context_tokens)
    print(
        f"Wrote {kept} samples to {output_fpath} "
        f"(tokenizer={tokenizer_name}, cap={cap_str}; dropped {skipped_tokens} over cap)"
    )
    return output_fpath


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer_name",
        default=DEFAULT_TOKENIZER_NAME,
        help=(
            "Tokenizer used for token counting. Accepts a tiktoken encoding name "
            "(e.g. 'cl100k_base', 'o200k_base') or a HuggingFace model id "
            "(e.g. 'meta-llama/Llama-3.1-8B-Instruct'). "
            f"Default: {DEFAULT_TOKENIZER_NAME}"
        ),
    )
    parser.add_argument(
        "--max_context_tokens",
        type=int,
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        help=(
            "Drop samples whose tokenized conversation exceeds this many tokens. "
            "Omit (or pass a negative number) for no filter. "
            f"Default: {DEFAULT_MAX_CONTEXT_TOKENS}"
        ),
    )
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
    parser.add_argument(
        "--output_fpath",
        type=Path,
        default=DEFAULT_OUTPUT_FPATH,
        help=f"Output JSONL path. Default: {DEFAULT_OUTPUT_FPATH}",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    cap = args.max_context_tokens if (args.max_context_tokens is None or args.max_context_tokens >= 0) else None
    prepare(
        tokenizer_name=args.tokenizer_name,
        max_context_tokens=cap,
        output_fpath=args.output_fpath,
        num_workers=args.num_workers,
    )
