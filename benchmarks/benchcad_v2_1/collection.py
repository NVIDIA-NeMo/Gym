# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect publisher-graded BenchCAD trials using Gym's configured policy model."""

import asyncio
import fcntl
import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, mkdtemp

from omegaconf import DictConfig, OmegaConf

from benchmarks.benchcad_v2_1 import opencode
from benchmarks.benchcad_v2_1.release import REVISION, case_directory, check_checkout
from nemo_gym.client import get_server_url, rollout_path_prefix
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME
from nemo_gym.core import maybe_rollout_id_from_run_body
from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper


LOGGER = logging.getLogger(__name__)


def _write(path: Path, contents: str) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(contents)
        tmp = Path(stream.name)
    tmp.replace(path)


def _settings(config: DictConfig, keys: tuple[str, ...]) -> dict:
    # Resolve interpolations while each option still has access to the root model configuration.
    values = {}
    for name in keys:
        if name in config:
            value = config[name]
            values[name] = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
    return values


def aggregate(records: list[dict], *, expected: dict[str, int]) -> dict:
    """Average repeats per case first. Publish the Core headline only for complete coverage."""
    groups = defaultdict(list)
    for row in records:
        if not row["mask_sample"]:
            groups[row["task_id"]].append(row["reward"])
    # The publisher excludes a case from the provisional mean until all of its requested repeats resolve.
    values = [mean(groups[case]) for case, count in expected.items() if count and len(groups[case]) == count]
    completed = sum(map(len, groups.values()))
    metrics = {"trials/expected": sum(expected.values()), "trials/settled": completed, "cases/settled": len(values)}
    if values:
        metrics["benchcad/provisional_mean"] = mean(values)
    if values and len(values) == len(expected) and completed == len(records) == sum(expected.values()):
        metrics["mean/reward"] = mean(values)
        if len(values) == 100 and all(row["verifier_metadata"]["split"] == "core" for row in records):
            metrics["benchcad/core_mean"] = mean(values)
    return metrics


async def collect(rollout_collection_config: RolloutCollectionConfig, global_config_dict: dict) -> None:
    """Run one independent OpenCode trial per selected case and repeat."""
    config = rollout_collection_config
    global_config_dict = OmegaConf.create(global_config_dict)
    settings = global_config_dict["benchcad"]
    if config.fan_out or config.responses_create_params:
        raise ValueError("Use the configured OpenCode prompt and generation settings for BenchCAD")
    if settings.get("track", "opencode") != "opencode" or settings.get("inconclusive_verification_retries"):
        raise ValueError("BenchCAD 2.1 supports only OpenCode with automatic trial retries disabled")
    if not isinstance(settings.use_api_meter, bool):
        raise ValueError("benchcad.use_api_meter must be true or false")
    checkout = check_checkout(Path(settings["checkout"]))
    model = global_config_dict["policy_model_name"]
    gateway = get_server_url("policy_model").rstrip("/")
    source = [json.loads(line) for line in Path(config.input_jsonl_fpath).read_text().splitlines() if line.strip()]
    if config.limit is not None:
        source = source[: config.limit]
    rows = RolloutCollectionHelper().preprocess_examples(
        source,
        agent_map={"_default": "opencode_agent"},
        global_config_dict=global_config_dict,
        num_repeats=config.num_repeats,
        task_ids=config.task_ids,
    )
    keys = [(row["task_id"], row[ROLLOUT_INDEX_KEY_NAME]) for row in rows]
    if len(set(keys)) != len(keys) or not rows or len({row["verifier_metadata"]["split"] for row in rows}) != 1:
        raise ValueError("Expected a nonempty, single-split BenchCAD case set with unique case/repeat pairs")
    expected = Counter(row["task_id"] for row in rows)
    sandbox_config = Path(settings["sandbox_config"])
    run_settings = OmegaConf.to_container(settings, resolve=True)
    # A resumed run must use the same sampling and reasoning policy. Endpoint addresses and credentials may rotate.
    models = global_config_dict.policy_model.responses_api_models
    generation_keys = (
        "is_responses_native",
        "sampling_overrides",
        "chat_template_kwargs",
        "uses_reasoning_parser",
        "uses_interleaved_reasoning",
        "separate_reasoning_in_chat_replies",
        "inline_tool_output_images",
    )
    run_settings["models"] = {name: _settings(cfg, generation_keys) for name, cfg in models.items()}
    agent = global_config_dict.opencode_agent.responses_api_agents.opencode_agent
    fields = (
        "opencode_version",
        "context_window",
        "max_output_tokens",
        "output_token_policy",
        "timeout",
        "thinking",
        "image_input",
        "opencode_config",
    )
    run_settings["opencode"] = _settings(agent, fields)
    signature = hashlib.sha256(
        json.dumps(
            [
                REVISION,
                rows[0]["verifier_metadata"]["split"],
                model,
                run_settings,
                hashlib.sha256(sandbox_config.read_bytes()).hexdigest(),
                keys,
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    out = Path(config.output_jsonl_fpath).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    directory = out.with_suffix(".benchcad")
    directory.mkdir(mode=0o700, exist_ok=True)

    async def trial(row: dict) -> dict:
        case, split = row["task_id"], row["verifier_metadata"]["split"]
        if case != row["verifier_metadata"]["case"]:
            raise ValueError("Case ID differs from its prepared metadata")
        case_directory(checkout, case)
        rep = row[ROLLOUT_INDEX_KEY_NAME]
        folder = Path(mkdtemp(prefix=f"{case.replace('/', '-')}-r{rep}-", dir=directory))
        rollout_id = maybe_rollout_id_from_run_body(row)
        result = await opencode.run(
            checkout=checkout,
            case=case,
            split=split,
            model=model,
            effort=settings.get("effort"),
            data=Path(settings["data"]) if settings.get("data") else None,
            sandbox_config=sandbox_config,
            model_url=gateway + rollout_path_prefix(rollout_id),
            image=settings["image"],
            verifier_image=settings["verifier_image"],
            use_api_meter=settings.use_api_meter,
            meter_image=settings.meter_image,
            agent_url=get_server_url("opencode_agent"),
            rollout_id=rollout_id,
            output=folder / "opencode",
        )
        return {
            **row,
            "reward": result["score"],
            "mask_sample": False,
            "evaluation_completed": True,
            "benchcad_status": result["status"],
            "failure_kind": None,
            "benchcad_detail": "",
            "artifacts": str(folder),
            "benchcad_track": "opencode",
            **({"benchcad_meter": result["meter"]} if "meter" in result else {}),
        }

    def write_results(results: dict) -> None:
        records = [results[k] for k in keys if k in results]
        metrics = aggregate(records, expected=expected)
        _write(out, "".join(json.dumps(r) + "\n" for r in records))
        _write(
            out.with_name(out.stem + "_aggregate_metrics.json"),
            json.dumps(
                [
                    {
                        "agent_ref": {"name": "opencode_agent"},
                        "group_level_metrics": [],
                        "agent_metrics": metrics,
                        "key_metrics": {
                            k: v for k, v in metrics.items() if k in {"mean/reward", "benchcad/core_mean"}
                        },
                    }
                ]
            ),
        )

    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = directory / "identity"
        if identity.exists() or out.exists():
            if not (config.resume_from_cache and identity.is_file() and identity.read_text() == signature):
                raise ValueError("Existing BenchCAD output requires a matching resume or a fresh output path")
        else:
            _write(identity, signature)
        results = {}
        if out.exists():
            for line in out.read_text().splitlines():
                old = json.loads(line)
                results[(old["task_id"], old[ROLLOUT_INDEX_KEY_NAME])] = old
        slots = asyncio.Semaphore(config.num_samples_in_parallel or 1)

        async def settle(row: dict, key: tuple[str, int]) -> None:
            if key in results and not results[key]["mask_sample"]:
                return
            async with slots:
                try:
                    result = await trial(row)
                except Exception as error:
                    LOGGER.exception("BenchCAD infrastructure failure for %s", key)
                    result = {
                        **row,
                        "reward": 0.0,
                        "mask_sample": True,
                        "evaluation_completed": False,
                        "benchcad_track": "opencode",
                        "benchcad_status": "pending",
                        "failure_kind": "verification_inconclusive",
                        "benchcad_detail": str(error),
                    }
                results[key] = result
                write_results(results)

        await asyncio.gather(*(settle(row, key) for row, key in zip(rows, keys, strict=True)))
        write_results(results)
        if any(r["mask_sample"] for r in results.values()):
            raise RuntimeError(f"BenchCAD has unsettled trials; resume {out} after resolving the reported errors")
