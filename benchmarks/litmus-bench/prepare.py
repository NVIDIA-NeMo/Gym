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
"""Prepare the content-pinned Litmus-Bench data for NeMo Gym."""

from __future__ import annotations

import filecmp
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


BENCHMARK_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCHMARK_DIR / "data"
HF_DATASET = "nvidia/Nemotron-RL-litmus-bench-v0.3"

# Pin the public source content and select subsets by the published question families.
RELEASE_FILE = (
    "validation.jsonl",
    3056,
    "7d151c289fdfc9e13c8192d75b893607d0a722747fe9c4815194e214854adf51",  # pragma: allowlist secret
)
TRAIN_FILE = (
    "train.jsonl",
    94335,
    "ee186c87bd072afd83ded55876df577e963d587cce30bb45fa8e466da8cd39fb",  # pragma: allowlist secret
)
TIER7 = "tier7_synclaw"
TRAIN_COUNTS = {
    "tier1_rdkit": 10520,
    "tier2_rdkit": 11282,
    "tier5_admet_direct": 19740,
    "tier5_admet_analog": 2429,
    "tier5_admet_comparison": 3147,
    TIER7: 47217,
}
SUBSET_FAMILIES = {
    "tier7": {TIER7: 1000},
    "tier12": {"tier1_rdkit": 419, "tier2_rdkit": 581},
    "direct": {"tier5_admet_direct": 598},
    "analogue": {"tier5_admet_analog": 358},
    "comparison": {"tier5_admet_comparison": 100},
}
# Set limits per evaluation subset so a combined run leaves Tier 7 budgets alone.
EVAL_MAX_OUTPUT_TOKENS = {None: 131072, "tier12": 131072, "direct": 8192, "analogue": 8192, "comparison": 8192}
REQUIRED_FIELDS = frozenset(
    {
        "question_license",
        "messages",
        "expected_answer",
        "answer_type",
        "task_config",
        "property",
        "method",
        "metadata",
        "question_family",
    }
)


def _row_error(row_number: int, message: str) -> ValueError:
    return ValueError(f"Litmus-Bench row {row_number}: {message}")


def _validate_row(row: Mapping[str, Any], row_number: int) -> None:
    missing = sorted(REQUIRED_FIELDS - row.keys())
    if missing:
        raise _row_error(row_number, f"missing required fields: {missing}")
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        raise _row_error(row_number, "messages must be a non-empty list")
    for message in messages:
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise _row_error(row_number, "messages must contain only role and content")
        if not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
            raise _row_error(row_number, "input messages must have string role and content")
    config = row["task_config"]
    if not isinstance(config, Mapping):
        raise _row_error(row_number, "task_config must be an object")
    metadata = row["metadata"]
    if not isinstance(metadata, Mapping):
        raise _row_error(row_number, "metadata must be an object")
    if not isinstance(row.get("uuid"), str) or not row["uuid"]:
        raise _row_error(row_number, "uuid must be a non-empty string")
    if not isinstance(metadata.get("sources"), list) or not metadata["sources"]:
        raise _row_error(row_number, "metadata.sources must be a non-empty list")

    if row["question_family"] == TIER7:
        if not isinstance(row["expected_answer"], str) or not row["expected_answer"]:
            raise _row_error(row_number, "expected a canonical target SMILES")
        if (row["method"], row["answer_type"]) != ("agentic", "string"):
            raise _row_error(row_number, "expected a Tier 7 pathway task without regex extraction")
        if [msg["role"] for msg in messages] != ["system", "user"]:
            raise _row_error(row_number, "expected system and user messages")
        settings = metadata.get("synclaw")
        if not isinstance(settings, Mapping):
            raise _row_error(row_number, "metadata.synclaw must be an object")
        if not isinstance(settings.get("synclaw_version"), str) or not settings["synclaw_version"]:
            raise _row_error(row_number, "missing metadata.synclaw.synclaw_version")
        for key in (
            "target_smiles",
            "excluded_tools",
            "max_turns",
            "max_tool_calls",
            "max_model_len",
            "max_tokens",
        ):
            if config.get(key) is None:
                raise _row_error(row_number, f"missing task_config.{key}")
        return

    if row["method"] != "direct":
        raise _row_error(row_number, f"method must be 'direct', got {row['method']!r}")
    if row["answer_type"] not in {"float", "bool", "string"}:
        raise _row_error(row_number, f"unsupported answer_type {row['answer_type']!r}")
    expected_answer = row["expected_answer"]
    if row["answer_type"] == "string":
        if not isinstance(expected_answer, str):
            raise _row_error(row_number, f"expected_answer must be a string, got {expected_answer!r}")
    elif (
        isinstance(expected_answer, bool)
        or not isinstance(expected_answer, (int, float))
        or not math.isfinite(expected_answer)
    ):
        raise _row_error(row_number, f"expected_answer must be finite and numeric, got {expected_answer!r}")
    if row["answer_type"] == "bool" and expected_answer not in {0, 1}:
        raise _row_error(row_number, "bool expected_answer must be 0 or 1")

    for field in ("question_license", "property", "question_family"):
        if not isinstance(row[field], str) or not row[field]:
            raise _row_error(row_number, f"{field} must be a non-empty string")
    if not isinstance(config.get("output_regex"), str) or not config["output_regex"]:
        raise _row_error(row_number, "task_config.output_regex must be a non-empty string")
    try:
        pattern = re.compile(config["output_regex"])
    except re.error as exc:
        raise _row_error(row_number, f"invalid output_regex: {exc}") from exc
    if pattern.groups != 1:
        raise _row_error(row_number, "output_regex must have exactly one capture group")


@cache
def _synclaw_version() -> str:
    """Read the installed release once in the locked Tier 7 preparation environment."""
    return version("synclaw")


def _synclaw_task(row: dict[str, Any]) -> dict[str, Any]:
    # Keep direct-answer preparation independent of the SynClaw installation.
    from synclaw.rollout.prompts import DEFAULT_PROMPT_TEMPLATE, DEFAULT_SYSTEM_PROMPT, PROMPT_FINGERPRINT

    from resources_servers.synclaw.dataset import dataset_row
    from resources_servers.synclaw.task_data import TASK_BUDGET_FIELDS

    config = row["task_config"]
    required = row["metadata"]["synclaw"]["synclaw_version"]
    installed = _synclaw_version()
    if required.removeprefix("v") != installed:
        raise ValueError(f"Task {row['uuid']} requires BioNeMo-SynClaw {required}, but Gym has {installed} installed")
    task = {
        "task_id": row["uuid"],
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "question": DEFAULT_PROMPT_TEMPLATE.format(target_smiles=config["target_smiles"]),
        "canonical_target_smiles": row["expected_answer"],
        "prompt_fingerprint": PROMPT_FINGERPRINT,
        **{key: config[key] for key in ("target_smiles", "excluded_tools", *TASK_BUDGET_FIELDS)},
    }
    prepared = dataset_row(task, agent_name="synclaw_agent")
    if prepared["responses_create_params"]["input"] != row["responses_create_params"]["input"]:
        raise ValueError(f"SynClaw prompt does not match target and budgets for {row['uuid']}")
    # Gym aggregates each top-level scalar as a single type. A budget may be an
    # integer or "inf". Keep it in agent_context and task_config, where it is consumed.
    for field in TASK_BUDGET_FIELDS:
        del prepared[field]
    # dataset_row adds a standalone agent binding. The benchmark config selects the agent.
    prepared.pop("agent_ref")
    return row | prepared


def _validated_rows(
    dataset: Iterable[Mapping[str, Any]],
    *,
    expected_rows: int,
    families: dict[str, int] | None = None,
) -> Iterable[dict[str, Any]]:
    counts = Counter()
    seen_uuids: set[str] = set()
    for row_number, source_row in enumerate(dataset, start=1):
        if not isinstance(source_row, Mapping):
            raise _row_error(row_number, "row must be an object")
        row = dict(source_row)
        _validate_row(row, row_number)
        uuid = row["uuid"]
        if uuid in seen_uuids:
            raise _row_error(row_number, f"duplicate uuid {uuid!r}")
        seen_uuids.add(uuid)
        family = row["question_family"]
        counts[family] += 1
        row["dataset"] = "litmus_bench_v0.3"
        row["task_id"] = uuid
        messages = row.pop("messages")
        if family == TIER7:
            messages = [{"type": "message", **message} for message in messages]
        row["responses_create_params"] = {"input": messages}
        yield row
    if counts.total() != expected_rows:
        raise ValueError(f"Litmus-Bench data has {counts.total()} rows; expected {expected_rows}")
    if families is not None and counts != families:
        raise ValueError(f"Litmus-Bench question family counts are {dict(counts)}; expected {families}")


def _render_row(row: dict[str, Any], *, max_output_tokens: int | None = None) -> str:
    if row["question_family"] == TIER7:
        row = _synclaw_task(row)
    else:
        if max_output_tokens is not None:
            row["responses_create_params"]["max_output_tokens"] = max_output_tokens
        config = row["task_config"]
        row["output_regex"] = config["output_regex"]
        if "match" in config:
            row["match"] = config["match"]
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def _render_rows(
    dataset: Iterable[Mapping[str, Any]],
    *,
    expected_rows: int,
    families: dict[str, int] | None = None,
    selected: dict[str, int] | None = None,
    max_output_tokens: int | None = None,
) -> str:
    rows = _validated_rows(dataset, expected_rows=expected_rows, families=families)
    return "".join(
        _render_row(row, max_output_tokens=max_output_tokens)
        for row in rows
        if selected is None or row["question_family"] in selected
    )


def _atomic_write(output_path: Path, content: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(dir=output_path.parent, prefix=f".{output_path.name}.")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        # Gym checks cached metrics during collation. Compare on disk to avoid loading training files twice.
        metrics = output_path.with_name(f"{output_path.stem}_metrics.json")
        if output_path.suffix == ".jsonl" and metrics.exists():
            if not output_path.exists() or not filecmp.cmp(temp_path, output_path, shallow=False):
                metrics.unlink(missing_ok=True)
        os.replace(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _selected_families(subset: str | None) -> dict[str, int]:
    if subset is None:
        return {family: count for families in SUBSET_FAMILIES.values() for family, count in families.items()}
    if subset not in SUBSET_FAMILIES:
        raise ValueError(f"Unknown Litmus-Bench subset {subset!r}; expected one of {sorted(SUBSET_FAMILIES)}")
    return SUBSET_FAMILIES[subset]


def _source_fingerprint(subset: str | None) -> str:
    source = [HF_DATASET, RELEASE_FILE, _selected_families(subset), "task_id=uuid"]
    if subset == "tier7":
        source.append(_synclaw_version())
    else:
        source.append(EVAL_MAX_OUTPUT_TOKENS[subset])
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def _output_filename(subset: str | None) -> str:
    if subset is None:
        return "litmus-bench_benchmark.jsonl"
    if subset == "tier7":
        return "litmus-tier7_benchmark.jsonl"
    if subset == "tier12":
        return "litmus-tier12_benchmark.jsonl"
    return f"adme-tier5-{subset}_benchmark.jsonl"


def is_prepared_data_current(output_path: str | Path) -> bool:
    """Reject cached artifacts from a different release or modified prepared data."""
    path = Path(output_path)
    subset = next((key for key in SUBSET_FAMILIES if path.name == _output_filename(key)), None)
    try:
        provenance = json.loads(path.with_suffix(".source.json").read_text(encoding="utf-8"))
        return provenance == {
            "source": _source_fingerprint(subset),
            "prepared_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    except (OSError, ValueError, PackageNotFoundError):
        return False


def _read_release(release: tuple[str, int, str], source_dir: str | None) -> Iterable[dict]:
    filename, _, sha256 = release
    source = (
        Path(source_dir) / filename
        if source_dir is not None
        else Path(hf_hub_download(repo_id=HF_DATASET, filename=filename, repo_type="dataset"))
    )
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(
                f"Litmus-Bench source checksum mismatch: {filename}; review the release before updating pins"
            )
        stream.seek(0)
        for line in stream:
            if line.strip():
                yield json.loads(line)


def prepare(*, subset: str | None = None, source_dir: str | None = None) -> Path:
    """Prepare direct answers by default. Tier 7 uses a separate agent and verifier."""
    families = _selected_families(None)
    selected = _selected_families(subset) if subset is not None else {k: v for k, v in families.items() if k != TIER7}
    content = _render_rows(
        _read_release(RELEASE_FILE, source_dir),
        expected_rows=RELEASE_FILE[1],
        families=families,
        selected=selected,
        max_output_tokens=EVAL_MAX_OUTPUT_TOKENS.get(subset),
    )
    output_path = DATA_DIR / _output_filename(subset)
    _atomic_write(output_path, content)
    _atomic_write(
        output_path.with_suffix(".source.json"),
        json.dumps(
            {"source": _source_fingerprint(subset), "prepared_sha256": hashlib.sha256(content.encode()).hexdigest()},
            sort_keys=True,
        )
        + "\n",
    )
    print(f"Wrote {sum(selected.values())} Litmus-Bench rows to {output_path}")
    return output_path


def prepare_train(source_dir: str | None = None, *, direct_only: bool = False) -> None:
    """Validate the entire training split and render only the requested datasets."""
    outputs: dict[str, list[str]] = {"litmus-direct": []}
    if not direct_only:
        outputs["litmus-tier7"] = []
    rows = _validated_rows(_read_release(TRAIN_FILE, source_dir), expected_rows=TRAIN_FILE[1], families=TRAIN_COUNTS)
    for row in rows:
        name = "litmus-tier7" if row["question_family"] == TIER7 else "litmus-direct"
        if name in outputs:
            outputs[name].append(_render_row(row))
    for name, lines in outputs.items():
        _atomic_write(DATA_DIR / f"{name}_train.jsonl", "".join(lines))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--direct-only", action="store_true", help="With --train, prepare only Tiers 1, 2 and 5.")
    parser.add_argument("--source-dir")
    args = parser.parse_args()
    if args.direct_only and not args.train:
        parser.error("--direct-only requires --train")
    if args.train:
        prepare_train(args.source_dir, direct_only=args.direct_only)
    else:
        prepare(source_dir=args.source_dir)
