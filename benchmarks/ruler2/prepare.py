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
"""Prepare RULER v2 benchmark data.

Runs the 12 sub-task generators ported from
https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/dataset/ruler2/
and concatenates their outputs into a single Gym benchmark JSONL with a
per-row `task`, `eval_type`, and `match_type` so the `ruler2` resources
server can route verification correctly per row.

The three generator scripts are vendored under
``benchmarks/ruler2/sources/`` (see that directory's README for upstream
provenance). They install third-party deps (``wonderwords``, ``nltk``,
``inflect``, ``transformers``, ``editdistance``) into a private venv on
first run.

Configurable knobs
------------------
- ``RULER2_MODEL`` / ``--model``: tokenizer to use for length estimation
  (default: ``nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16``).
- ``RULER2_MAX_SEQ_LENGTH`` / ``--max-seq-length``: total input-token
  budget per sample (default: 16384).
- ``RULER2_DATASET_SIZE`` / ``--dataset-size``: per-task sample count
  (default: 100).
- ``RULER2_TASKS`` / ``--tasks``: comma-separated subset of the 12 task
  names (or ``none`` when preparing extension tasks only). Defaults to all 12.

Opt-in extension, recipe, and atomic-concatenation knobs (all default OFF so
canonical 12-task preparation remains unchanged):
- ``RULER2_EXTENSION_TASKS`` / ``--extension-tasks``: opt-in stress-extension
  tasks (``perturbation_niah_v1``, ``temporal_retraction_v1``,
  ``abstention_qa_v1``, ``multihop_chain_v1``) assembled via chunked prompt
  assembly, routed to ``eval_type="ruler2_exact"``, and excluded from
  canonical 12-task ``ruler2_suite_avg``.
- ``RULER2_RECIPE_ONLY`` / ``--recipe-only``: emit compact offline recipe
  manifests for opt-in extension tasks to
  ``benchmarks/ruler2/data/ruler2_ext_recipes.jsonl`` (rejects unsupported
  canonical tasks loudly; Gym evaluation consumes materialized JSONL).
- ``--materialize-recipes``: materialize an offline extension recipe manifest
  JSONL into audited Gym benchmark JSONL rows via ``materialize_recipes_file``.
- ``RULER2_ATOMIC_CONCAT`` / ``--atomic-concat``: worker-bounded concurrency
  and atomic temporary-file writes for canonical task concatenation.
- ``RULER2_MAX_WORKERS`` / ``--max-workers``: worker concurrency cap for
  canonical subprocesses (defaults to 4; auto-bounds to 2 at >= 512K and 1 at
  >= 2M when ``--atomic-concat`` is enabled).
- ``RULER2_MAX_BUFFER_MIB`` / ``--max-buffer-mib``: fail-loud per-sample
  prompt byte guard in MiB for extension assembly (default: 256).
- ``RULER2_RESERVED_OUTPUT_TOKENS`` / ``--reserved-output-tokens``: output
  token reserve enforced during extension prompt assembly (default: 64).
- ``RULER2_PROMPT_CONFIG`` / ``--prompt-config``: prompt template YAML
  accounted for during extension budget enforcement (default:
  ``benchmarks/ruler2/prompts/default.yaml``).
- ``RULER2_SEED`` / ``--seed``: deterministic generation seed (default: 42).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from sources.extension_prep import (  # noqa: E402
    DEFAULT_PROMPT_CONFIG,
    DEFAULT_RESERVED_OUTPUT_TOKENS,
    EXTENSION_TASKS,
    build_recipe_manifest,
    generate_extension_rows,
    materialize_recipes_file,
    write_jsonl_atomic,
)
from sources.tokenizer import select_tokenizer  # noqa: E402


SOURCES_DIR = BENCHMARK_DIR / "sources"
DATA_DIR = BENCHMARK_DIR / "data"
VENV_DIR = BENCHMARK_DIR / ".venv"
TMP_DIR = BENCHMARK_DIR / "_ruler2_tmp"
OUTPUT_FPATH = DATA_DIR / "ruler2_benchmark.jsonl"
RECIPE_OUTPUT_FPATH = DATA_DIR / "ruler2_ext_recipes.jsonl"

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
DEFAULT_MAX_SEQ_LENGTH = 16384
DEFAULT_DATASET_SIZE = 100
DEFAULT_SEED = 42
DEFAULT_MAX_BUFFER_MIB = 256

# Per-task evaluator routing — mirrors prepare_task_for_ns in Skills.
TASK_TO_ROUTING = {
    "mk_niah_basic": ("ruler2", "all"),
    "mk_niah_easy": ("ruler2", "all"),
    "mk_niah_medium": ("multichoice", "all"),  # match_type unused for multichoice
    "mk_niah_hard": ("multichoice", "all"),
    "mv_niah_basic": ("ruler2", "all"),
    "mv_niah_easy": ("ruler2", "all"),
    "mv_niah_medium": ("ruler2", "2steps"),
    "mv_niah_hard": ("ruler2", "all"),
    "qa_basic": ("ruler2", "part"),
    "qa_easy": ("ruler2", "part"),
    "qa_medium": ("ruler2", "part"),
    "qa_hard": ("ruler2", "part"),
}

# Per-task generator-script + CLI arguments (ported verbatim from
# nemo_skills.dataset.ruler2.prepare).
TASK_TO_ARGS: dict[str, tuple[str, list[str]]] = {
    "mk_niah_basic": (
        "prepare_niah",
        [
            "--num_needle_k",
            "1",
            "--num_needle_v",
            "1",
            "--num_needle_q",
            "1",
            "--type_haystack",
            "needle",
            "--type_needle_k",
            "words",
            "--type_needle_v",
            "numbers",
            "--num_digits_v",
            "10",
        ],
    ),
    "mk_niah_easy": (
        "prepare_mmlu",
        [
            "--dataset",
            "mmlu",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--num_order",
            "0",
            "--task_type",
            "retrieve",
            "--algo_type",
            "single",
        ],
    ),
    "mk_niah_medium": (
        "prepare_mmlu",
        [
            "--dataset",
            "mmlu",
            "--fewshot",
            "5",
            "--prompt_type",
            "instruct",
            "--num_order",
            "0",
            "--task_type",
            "solve",
            "--algo_type",
            "2steps",
        ],
    ),
    "mk_niah_hard": (
        "prepare_mmlu",
        [
            "--dataset",
            "mmlu",
            "--fewshot",
            "5",
            "--prompt_type",
            "instruct",
            "--num_order",
            "0",
            "--task_type",
            "solve",
            "--algo_type",
            "single",
        ],
    ),
    "mv_niah_basic": (
        "prepare_niah",
        [
            "--num_needle_k",
            "1",
            "--num_needle_v",
            "4",
            "--num_needle_q",
            "1",
            "--type_haystack",
            "needle",
            "--type_needle_k",
            "words",
            "--type_needle_v",
            "numbers",
            "--num_digits_v",
            "10",
        ],
    ),
    "mv_niah_easy": (
        "prepare_mmlu",
        [
            "--dataset",
            "mmlu",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--num_order",
            "4",
            "--task_type",
            "niah",
            "--algo_type",
            "single",
        ],
    ),
    "mv_niah_medium": (
        "prepare_mmlu",
        [
            "--dataset",
            "mmlu",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--num_order",
            "4",
            "--task_type",
            "retrieve",
            "--algo_type",
            "2steps",
        ],
    ),
    "mv_niah_hard": (
        "prepare_mmlu",
        [
            "--dataset",
            "mmlu",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--num_order",
            "4",
            "--task_type",
            "retrieve",
            "--algo_type",
            "single",
        ],
    ),
    "qa_basic": (
        "prepare_qa",
        [
            "--dataset",
            "hotpotqa",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--task_type",
            "retrieve",
            "--query_type",
            "doc",
        ],
    ),
    "qa_easy": (
        "prepare_qa",
        [
            "--dataset",
            "hotpotqa",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--task_type",
            "retrieve",
            "--query_type",
            "question",
        ],
    ),
    "qa_medium": (
        "prepare_qa",
        [
            "--dataset",
            "hotpotqa",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--task_type",
            "solve",
            "--algo_type",
            "2steps",
        ],
    ),
    "qa_hard": (
        "prepare_qa",
        [
            "--dataset",
            "hotpotqa",
            "--fewshot",
            "0",
            "--prompt_type",
            "instruct",
            "--task_type",
            "solve",
            "--algo_type",
            "single",
        ],
    ),
}

ALL_TASKS = tuple(TASK_TO_ARGS.keys())


def _ensure_venv() -> Path:
    """Create a private venv with prepare-script dependencies if absent."""
    venv_python = VENV_DIR / "bin" / "python"
    if venv_python.exists():
        return venv_python

    print(f"Creating venv at {VENV_DIR} for ruler2 prepare scripts...")
    subprocess.run(
        ["uv", "venv", "--python", "3.12", "--allow-existing", "--seed", str(VENV_DIR)],
        check=True,
        cwd=BENCHMARK_DIR,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(venv_python),
            "wonderwords",
            "nltk",
            "inflect",
            "numpy",
            "transformers",
            "tiktoken",
            "tenacity",
            "datasets",
            "tqdm",
            "editdistance",
        ],
        check=True,
        cwd=BENCHMARK_DIR,
    )
    return venv_python


def _run_one_task(
    task: str,
    venv_python: Path,
    tokenizer_path: str,
    max_seq_length: int,
    dataset_size: int,
    seed: int = DEFAULT_SEED,
) -> Path:
    script, extra = TASK_TO_ARGS[task]
    out_dir = TMP_DIR / task
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(venv_python),
        "-m",
        f"sources.{script}",
        "--output_folder",
        str(out_dir),
        "--tokenizer_type",
        "hf",
        "--tokenizer_path",
        tokenizer_path,
        "--max_seq_length",
        str(max_seq_length),
        "--num_samples",
        str(dataset_size),
        "--random_seed",
        str(seed),
        *extra,
    ]
    print(f"[{task}] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=BENCHMARK_DIR)
    return out_dir / "test.jsonl"


def _convert_row_to_gym(row: dict, task: str) -> dict:
    eval_type, match_type = TASK_TO_ROUTING[task]
    expected = row["expected_answer"]
    # For ruler2 routes the expected_answer is always a list (the upstream
    # generators wrap single-answer tasks in a 1-element list). For
    # multichoice we want a single uppercase letter.
    if eval_type == "multichoice":
        if isinstance(expected, list):
            expected = expected[0] if expected else ""
        expected = str(expected).strip().upper()
    elif not isinstance(expected, list):
        expected = [str(expected)]

    return {
        # No `responses_create_params.input` here on purpose: the benchmark dataset
        # declares `prompt_config: benchmarks/ruler2/prompts/default.yaml`, and the two
        # are mutually exclusive (see `nemo_gym.data.prompt.validate_prompt_compatibility`).
        # The template is `user: "{question}"`, so the input messages are baked from the
        # plain `question` field at collation time.
        "question": row["question"],
        "expected_answer": expected,
        "eval_type": eval_type,
        "match_type": match_type,
        "task": task,
        "length": row.get("length"),
        "index": row.get("index"),
    }


def _parse_tasks_arg(value: str | None) -> tuple[str, ...]:
    if value is None or value == "":
        return ALL_TASKS
    if value.strip().lower() == "none":
        return ()
    items = tuple(s.strip() for s in value.split(",") if s.strip())
    for item in items:
        if item not in TASK_TO_ARGS:
            raise ValueError(f"Unknown task {item!r}. Valid options: {list(ALL_TASKS)}")
    return items


def _parse_extension_tasks_arg(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    if value.strip().lower() == "all":
        return EXTENSION_TASKS
    items = tuple(s.strip() for s in value.split(",") if s.strip())
    for item in items:
        if item not in EXTENSION_TASKS:
            raise ValueError(f"Unknown extension task {item!r}. Valid options: {list(EXTENSION_TASKS)}")
    return items


def _iter_canonical_rows(tasks: tuple[str, ...]) -> Iterator[dict]:
    for task in tasks:
        test_jsonl = TMP_DIR / task / "test.jsonl"
        if not test_jsonl.exists():
            raise FileNotFoundError(f"Generator for {task} did not produce {test_jsonl}")
        with test_jsonl.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                yield _convert_row_to_gym(json.loads(line), task)


def _iter_extension_rows(
    extension_tasks: tuple[str, ...],
    *,
    model: str,
    max_seq_length: int,
    dataset_size: int,
    seed: int,
    max_buffer_mib: int,
    reserved_output_tokens: int,
    prompt_config_path: Path | None,
    tokenizer_type: str = "hf",
) -> Iterator[dict]:
    if not extension_tasks:
        return
    tokenizer = select_tokenizer(tokenizer_type, model)
    for task in extension_tasks:
        for sample_id in range(dataset_size):
            yield from generate_extension_rows(
                task=task,
                sample_id=sample_id,
                max_seq_length=max_seq_length,
                tokenizer=tokenizer,
                seed=seed,
                max_buffer_mib=max_buffer_mib,
                reserved_output_tokens=reserved_output_tokens,
                prompt_config_path=prompt_config_path,
            )


def prepare(
    tasks: Iterable[str] | None = None,
    model: str | None = None,
    max_seq_length: int | None = None,
    dataset_size: int | None = None,
    *,
    extension_tasks: Iterable[str] | None = None,
    atomic_concat: bool | None = None,
    recipe_only: bool | None = None,
    materialize_recipes: Path | None = None,
    max_workers: int | None = None,
    max_buffer_mib: int | None = None,
    reserved_output_tokens: int | None = None,
    prompt_config_path: Path | None = None,
    seed: int | None = None,
    output_fpath: Path | None = None,
    tokenizer_type: str = "hf",
) -> Path:
    """Run the 12 sub-task generators (and optional opt-in extensions) and concatenate outputs.

    Parameters default to the ``RULER2_*`` environment variables (or the
    module-level defaults if those aren't set), so the function can be
    invoked from ``gym eval prepare`` (which calls ``prepare()`` with
    no arguments) and still respect the per-cluster overrides documented
    in the README. With all opt-in flags unset/false, canonical 12-task
    preparation behavior is unchanged.
    """
    if tasks is None:
        tasks_tuple = _parse_tasks_arg(os.environ.get("RULER2_TASKS"))
    else:
        tasks_tuple = tuple(tasks)
        for t in tasks_tuple:
            if t not in TASK_TO_ARGS:
                raise ValueError(f"Unknown task {t!r}. Valid options: {list(ALL_TASKS)}")

    if extension_tasks is None:
        ext_tuple = _parse_extension_tasks_arg(os.environ.get("RULER2_EXTENSION_TASKS"))
    else:
        ext_tuple = tuple(extension_tasks)
        for t in ext_tuple:
            if t not in EXTENSION_TASKS:
                raise ValueError(f"Unknown extension task {t!r}. Valid options: {list(EXTENSION_TASKS)}")

    if model is None:
        model = os.environ.get("RULER2_MODEL", DEFAULT_MODEL)
    if max_seq_length is None:
        max_seq_length = int(os.environ.get("RULER2_MAX_SEQ_LENGTH", DEFAULT_MAX_SEQ_LENGTH))
    if dataset_size is None:
        dataset_size = int(os.environ.get("RULER2_DATASET_SIZE", DEFAULT_DATASET_SIZE))
    if atomic_concat is None:
        atomic_concat = os.environ.get("RULER2_ATOMIC_CONCAT", "0") == "1"
    if recipe_only is None:
        recipe_only = os.environ.get("RULER2_RECIPE_ONLY", "0") == "1"
    if max_buffer_mib is None:
        max_buffer_mib = int(os.environ.get("RULER2_MAX_BUFFER_MIB", DEFAULT_MAX_BUFFER_MIB))
    if reserved_output_tokens is None:
        reserved_output_tokens = int(os.environ.get("RULER2_RESERVED_OUTPUT_TOKENS", DEFAULT_RESERVED_OUTPUT_TOKENS))
    if prompt_config_path is None:
        env_prompt_cfg = os.environ.get("RULER2_PROMPT_CONFIG")
        prompt_config_path = Path(env_prompt_cfg) if env_prompt_cfg else DEFAULT_PROMPT_CONFIG
    if seed is None:
        seed = int(os.environ.get("RULER2_SEED", DEFAULT_SEED))

    if materialize_recipes is not None:
        if recipe_only:
            raise ValueError("--materialize-recipes cannot be combined with --recipe-only.")
        out_path = Path(output_fpath) if output_fpath is not None else OUTPUT_FPATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tok = select_tokenizer(tokenizer_type, model)
        n_mat = materialize_recipes_file(
            Path(materialize_recipes),
            out_path,
            tok,
            max_buffer_mib=max_buffer_mib,
            prompt_config_path=prompt_config_path,
        )
        print(f"Materialized {n_mat} extension rows from {materialize_recipes} to {out_path}")
        return out_path

    # Offline compact recipe manifest mode: strictly extension tasks only, written to a
    # dedicated recipe manifest path by default (never overwriting ruler2_benchmark.jsonl).
    if recipe_only:
        if tasks_tuple:
            raise ValueError(
                f"--recipe-only supports only opt-in extension tasks {list(EXTENSION_TASKS)}; "
                f"unsupported canonical tasks requested: {list(tasks_tuple)}. "
                "Pass --tasks none with --extension-tasks."
            )
        if not ext_tuple:
            raise ValueError(
                f"--recipe-only requires at least one extension task via --extension-tasks "
                f"(valid: {list(EXTENSION_TASKS)})."
            )
        recipe_out = Path(output_fpath) if output_fpath is not None else RECIPE_OUTPUT_FPATH
        recipe_out.parent.mkdir(parents=True, exist_ok=True)
        tok = select_tokenizer(tokenizer_type, model)
        tok_fp = tok.fingerprint() if hasattr(tok, "fingerprint") else {"tokenizer_path": model}
        recipes = build_recipe_manifest(
            tasks=ext_tuple,
            max_seq_length=max_seq_length,
            dataset_size=dataset_size,
            seed=seed,
            tokenizer_fingerprint=tok_fp,
            reserved_output_tokens=reserved_output_tokens,
            prompt_config_path=prompt_config_path,
        )
        n_written = write_jsonl_atomic(recipe_out, recipes)
        print(f"Wrote {n_written} offline extension recipe rows across {len(ext_tuple)} tasks to {recipe_out}")
        return recipe_out

    if not tasks_tuple and not ext_tuple:
        raise ValueError("No canonical or extension tasks selected.")

    out_path = Path(output_fpath) if output_fpath is not None else OUTPUT_FPATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if max_workers is None:
        env_workers = os.environ.get("RULER2_MAX_WORKERS")
        if env_workers:
            max_workers = max(1, int(env_workers))
        elif atomic_concat and max_seq_length >= 2_097_152:
            # Bound concurrent canonical generator subprocesses at 2M-16M+ budgets.
            max_workers = 1
        elif atomic_concat and max_seq_length >= 524_288:
            max_workers = 2
        else:
            max_workers = 4

    if tasks_tuple:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        venv_python = _ensure_venv()

        # Run the canonical generators in parallel (they are independent).
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(
                    _run_one_task,
                    task,
                    venv_python,
                    model,
                    max_seq_length,
                    dataset_size,
                    seed,
                ): task
                for task in tasks_tuple
            }
            for future in as_completed(future_to_task):
                future.result()  # propagate exceptions

    def _row_stream() -> Iterator[dict]:
        if tasks_tuple:
            yield from _iter_canonical_rows(tasks_tuple)
        if ext_tuple:
            yield from _iter_extension_rows(
                ext_tuple,
                model=model,
                max_seq_length=max_seq_length,
                dataset_size=dataset_size,
                seed=seed,
                max_buffer_mib=max_buffer_mib,
                reserved_output_tokens=reserved_output_tokens,
                prompt_config_path=prompt_config_path,
                tokenizer_type=tokenizer_type,
            )

    # Concatenate per-task JSONLs into the single benchmark JSONL.
    if atomic_concat or ext_tuple:
        n_total = write_jsonl_atomic(out_path, _row_stream())
    else:
        n_total = 0
        with out_path.open("w", encoding="utf-8") as fout:
            for gym_row in _row_stream():
                fout.write(json.dumps(gym_row) + "\n")
                n_total += 1

    print(f"Wrote {n_total} samples across {len(tasks_tuple) + len(ext_tuple)} tasks to {out_path}")

    # Best-effort cleanup of the TMP dir to avoid bloating the workspace.
    if tasks_tuple and os.environ.get("RULER2_KEEP_TMP", "0") != "1":
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get("RULER2_MODEL", DEFAULT_MODEL),
        help="Tokenizer path / HF model id (default: %(default)s).",
    )
    parser.add_argument(
        "--tokenizer-type",
        default=os.environ.get("RULER2_TOKENIZER_TYPE", "hf"),
        choices=("hf", "openai", "gemini"),
        help="Tokenizer adapter for extension preparation and offline recipes (default: %(default)s).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=int(os.environ.get("RULER2_MAX_SEQ_LENGTH", DEFAULT_MAX_SEQ_LENGTH)),
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=int(os.environ.get("RULER2_DATASET_SIZE", DEFAULT_DATASET_SIZE)),
    )
    parser.add_argument(
        "--tasks",
        default=os.environ.get("RULER2_TASKS"),
        help="Comma-separated canonical tasks (or 'none' when running extensions only). Defaults to all 12.",
    )
    parser.add_argument(
        "--extension-tasks",
        default=os.environ.get("RULER2_EXTENSION_TASKS"),
        help="Opt-in harder extension tasks (comma-separated or 'all'). Excluded from canonical ruler2_suite_avg.",
    )
    parser.add_argument(
        "--atomic-concat",
        action="store_true",
        default=os.environ.get("RULER2_ATOMIC_CONCAT", "0") == "1",
        help="Enable worker-bounded concurrency and atomic temporary-file concatenation.",
    )
    parser.add_argument(
        "--recipe-only",
        action="store_true",
        default=os.environ.get("RULER2_RECIPE_ONLY", "0") == "1",
        help="Emit compact offline extension recipe manifest JSONL (rejects canonical tasks).",
    )
    parser.add_argument(
        "--materialize-recipes",
        type=Path,
        default=None,
        help="Materialize an offline extension recipe manifest JSONL into audited Gym benchmark JSONL rows.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=int(os.environ["RULER2_MAX_WORKERS"]) if os.environ.get("RULER2_MAX_WORKERS") else None,
        help="Maximum concurrent canonical task workers.",
    )
    parser.add_argument(
        "--max-buffer-mib",
        type=int,
        default=int(os.environ.get("RULER2_MAX_BUFFER_MIB", DEFAULT_MAX_BUFFER_MIB)),
        help="Fail-loud per-sample prompt byte guard in MiB for extension assembly.",
    )
    parser.add_argument(
        "--reserved-output-tokens",
        type=int,
        default=int(os.environ.get("RULER2_RESERVED_OUTPUT_TOKENS", DEFAULT_RESERVED_OUTPUT_TOKENS)),
        help="Reserved output token budget deducted from max_seq_length during extension assembly.",
    )
    parser.add_argument(
        "--prompt-config",
        type=Path,
        default=Path(os.environ["RULER2_PROMPT_CONFIG"]) if os.environ.get("RULER2_PROMPT_CONFIG") else None,
        help="Prompt template YAML accounted for during extension budget enforcement.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("RULER2_SEED", DEFAULT_SEED)),
        help="Deterministic generation seed.",
    )
    parser.add_argument(
        "--output-fpath",
        type=Path,
        default=None,
        help=(
            "Optional output JSONL path (defaults to benchmarks/ruler2/data/ruler2_benchmark.jsonl, "
            "or benchmarks/ruler2/data/ruler2_ext_recipes.jsonl with --recipe-only)."
        ),
    )
    args = parser.parse_args()

    prepare(
        tasks=_parse_tasks_arg(args.tasks),
        extension_tasks=_parse_extension_tasks_arg(args.extension_tasks),
        model=args.model,
        max_seq_length=args.max_seq_length,
        dataset_size=args.dataset_size,
        atomic_concat=args.atomic_concat,
        recipe_only=args.recipe_only,
        materialize_recipes=args.materialize_recipes,
        max_workers=args.max_workers,
        max_buffer_mib=args.max_buffer_mib,
        reserved_output_tokens=args.reserved_output_tokens,
        prompt_config_path=args.prompt_config,
        seed=args.seed,
        output_fpath=args.output_fpath,
        tokenizer_type=args.tokenizer_type,
    )


if __name__ == "__main__":
    main()
