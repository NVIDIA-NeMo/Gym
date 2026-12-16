# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RSI Bench's leaderboard score from the rollouts of a `gym eval run rsi_bench` run.

Each task's raw reward (its own metric: a loss, a pass rate, a speedup) is put on one scale with the anchors its
`task.toml` declares under `[metadata.reward]`: 0 is `baseline_test.mean`, 100 is `theoretical_best`. The rules are RSI
Bench's (`tools/metric/metric.py` upstream), applied to Gym's rollout fields:

1. infra: the sample is masked (a Gym-side failure), the rollout failed (the run's `_failures.jsonl` sidecar), the
   verifier left no reward dict, or it set `infrastructure_error` / `infrastructure_failure`. Any infra attempt makes
   the task N/A. The verifier's stdout is not read: some verifiers print the submission's own logs there.
2. invalid: the verifier's `invalid` is non-zero, whatever the reward. The attempt scores the baseline, 0.
3. infra: no numeric `reward` (with `invalid` zero or missing).
4. invalid: `invalid` is missing.
5. valid: `100 * max(-1, (reward - baseline) / (best - baseline))`, which is right for either direction.

A task is also N/A on a deployment that lacks what it declares, whatever its attempts show (passes included):
the Modal VM runtime (`[metadata.runtime] required_backend = "modal-vm"`, or `[environment.kwargs]
modal_vm_runtime = true`) unless `--vm-runtime` says the sandboxes have it, or a verifier GPU type
(`[verifier.environment].gpu_types`, else `[environment].gpu_types`) other than `--gpu-type`. Some of these
verifiers report the missing runtime or GPU as `invalid`, which would otherwise score 0.

A task's score is the mean over its attempts (and the best of them), the overall score the mean over scored tasks,
each task weighted equally. A run's attempts are the ones Gym selects: the latest outcome of each rollout, so a masked
attempt that a resume ran again counts once, as its rerun.

A `reward.json` that Harbor's parser drops is read from the row's `verifier_logs_dir`, an absolute path. When a run's
verifier folders have moved, `--artifacts-dir` names the folder their `session-*` folders are in now; a row whose
folder is gone stops the score rather than count its attempt as infra.

    python -m benchmarks.rsi_bench.score results/.../rollouts.jsonl [--gpu-type H100] [--vm-runtime] [--json out.json]
"""

import argparse
import json
import math
import statistics
import tomllib
from pathlib import Path

from nemo_gym.rollouts import RolloutStore, logical_rollout_id, materialized_path_for
from nemo_gym.rollouts.rollout_health import _aggregated_shards
from nemo_gym.utils import failures_path_for


ENTRY_DIR = Path(__file__).resolve().parents[2] / "environments" / "harbor" / "rsi_bench"
INFRA_FLAGS = ("infrastructure_error", "infrastructure_failure")


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def read_anchors(entry_dir: Path) -> dict[str, tuple[float, float]]:
    """``{task: (baseline_test.mean, theoretical_best)}`` from every task folder's ``[metadata.reward]``."""
    anchors = {}
    for task_toml in sorted(entry_dir.glob("*/task.toml")):
        reward = tomllib.loads(task_toml.read_text()).get("metadata", {}).get("reward", {})
        baseline, best = _number(reward.get("baseline_test", {}).get("mean")), _number(reward.get("theoretical_best"))
        if baseline is not None and best is not None and best != baseline:
            anchors[task_toml.parent.name] = (baseline, best)
    return anchors


def read_requirements(entry_dir: Path) -> dict[str, dict]:
    """``{task: {"vm_runtime": bool, "verifier_gpu_types": [..]}}``: what each task folder's ``task.toml`` declares."""
    requirements = {}
    for task_toml in sorted(entry_dir.glob("*/task.toml")):
        config = tomllib.loads(task_toml.read_text())
        environment = config.get("environment", {})
        verifier = config.get("verifier", {}).get("environment") or environment
        vm = config.get("metadata", {}).get("runtime", {}).get("required_backend") == "modal-vm"
        vm = vm or environment.get("kwargs", {}).get("modal_vm_runtime") is True
        types = [str(t).rstrip("!") for t in verifier.get("gpu_types") or []] if verifier.get("gpus") else []
        requirements[task_toml.parent.name] = {"vm_runtime": vm, "verifier_gpu_types": types}
    return requirements


def unmet(requirement: dict | None, *, gpu_type: str | None, vm_runtime: bool) -> str | None:
    """Why a deployment cannot score the task, or ``None``."""
    if not requirement:
        return None
    if requirement["vm_runtime"] and not vm_runtime:
        return "needs the Modal VM runtime"
    if gpu_type and requirement["verifier_gpu_types"] and gpu_type not in requirement["verifier_gpu_types"]:
        return f"verifier needs {'/'.join(requirement['verifier_gpu_types'])}, not {gpu_type}"
    return None


def verifier_record(row: dict) -> dict | None:
    """The verifier's reward dict. Harbor's parser drops a `reward.json` with a null reward or a non-numeric field
    (`verifier_rewards` None), so that file is read as the grader wrote it, as upstream reads it."""
    rewards = row.get("verifier_rewards")
    if isinstance(rewards, dict):
        return rewards
    logs = row.get("verifier_logs_dir")
    if not isinstance(logs, str):
        return None
    if not Path(logs).is_dir():
        raise FileNotFoundError(
            f"verifier_logs_dir {logs} is gone, so its reward.json cannot be read; if the run's verifier folders moved, "
            "pass --artifacts-dir with the folder their session-* folders are in now"
        )
    path = Path(logs) / "reward.json"
    try:
        record = json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    # JSON booleans as the numbers Harbor's parser would have read: a true infra flag counts, a false `invalid` is 0.
    return {key: float(value) if isinstance(value, bool) else value for key, value in record.items()}


def classify(row: dict) -> tuple[str, float | None]:
    """One rollout as ``("infra" | "invalid" | "valid", raw reward or None)``."""
    if row.get("mask_sample"):
        return "infra", None
    rewards = verifier_record(row)
    if not isinstance(rewards, dict):
        return "infra", None
    if any(_number(rewards.get(flag)) for flag in INFRA_FLAGS):
        return "infra", None
    reward = _number(rewards.get("reward"))
    invalid = rewards.get("invalid")
    if invalid is not None and _number(invalid) != 0:
        return "invalid", reward  # upstream's order: a non-zero `invalid` decides before a missing reward
    if reward is None:
        return "infra", None
    return ("invalid" if invalid is None else "valid"), reward


def normalized(reward: float, baseline: float, best: float) -> float:
    return 100.0 * max(-1.0, (reward - baseline) / (best - baseline))


def _read_jsonl(path: Path) -> list[dict]:
    """Rows split on newlines only (orjson leaves U+2028 and U+0085 raw in strings), a truncated last line (a run still
    writing) left out."""
    lines = path.read_text().split("\n")
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index < len(lines) - 1:
                raise
    return rows


def _infra_attempt(row: dict) -> dict:
    """An attempt with no verifier result, for the task ``row`` names: infra, as upstream counts such a trial."""
    return {"_ng_task_id": row.get("_ng_task_id") or row.get("task_id"), "mask_sample": True}


def read_rows(path: Path) -> list[dict]:
    """A run's attempts, one per rollout it expected: the rollout's latest success (a masked attempt that a resume ran
    again counts once, as its rerun), else an infra attempt for its task (the rollout failed, was omitted, or has no
    outcome yet). A `gym eval aggregate` merged file is scored from the shard runs its `_sources.json` names, once the
    merged file and every shard are checked to be byte for byte the ones merged. Any other file without a run manifest
    is read as written, with the rows of a `_failures.jsonl` sidecar beside it as infra attempts."""
    store = RolloutStore.read(path)
    # The companions sit beside the file a symlink names, as the store reads it.
    path = store.output if store is not None else path.resolve()
    expected = materialized_path_for(path)
    shards = _aggregated_shards(path.parent, rollout_name=path.name) if store is None else None
    if shards is not None:
        return [row for shard in shards for row in read_rows(shard)]
    if store is None or not expected.is_file():
        sidecar = failures_path_for(path)
        failed = _read_jsonl(sidecar) if sidecar.is_file() else []
        return _read_jsonl(path) + [_infra_attempt(row) for row in failed]
    succeeded = {logical_rollout_id(row): row for row in store.selected("success")}
    return [succeeded.get(logical_rollout_id(row)) or _infra_attempt(row) for row in _read_jsonl(expected)]


def task_id(row: dict) -> str:
    task = row.get("_ng_task_id") or row.get("task_id")
    return task["task_id"] if isinstance(task, dict) else str(task)


def score(
    rows: list[dict],
    anchors: dict[str, tuple[float, float]],
    requirements: dict[str, dict] | None = None,
    *,
    gpu_type: str | None = None,
    vm_runtime: bool = False,
) -> dict:
    requirements = requirements or {}
    by_task: dict[str, list[tuple[str, float | None]]] = {}
    for row in rows:
        by_task.setdefault(task_id(row), []).append(classify(row))
    tasks = {}
    for name, attempts in sorted(by_task.items()):
        counts = {kind: sum(1 for k, _ in attempts if k == kind) for kind in ("valid", "invalid", "infra")}
        entry: dict = {"n_attempts": len(attempts), **{f"n_{k}": v for k, v in counts.items()}}
        entry["na_reason"] = unmet(requirements.get(name), gpu_type=gpu_type, vm_runtime=vm_runtime)
        if entry["na_reason"] is None and counts["infra"]:
            entry["na_reason"] = f"{counts['infra']} infra attempt(s)"
        if entry["na_reason"] is None and name not in anchors:
            entry["na_reason"] = "no reward anchors"
        if entry["na_reason"]:
            entry |= {"normalized_mean": None, "normalized_best": None, "normalized_std": None}
        else:
            baseline, best = anchors[name]
            scores = [normalized(r, baseline, best) if k == "valid" else 0.0 for k, r in attempts]
            entry |= {
                "normalized_mean": statistics.fmean(scores),
                "normalized_best": max(scores),
                "normalized_std": statistics.stdev(scores) if len(scores) > 1 else None,
                "rewards": [r for _, r in attempts],
            }
        tasks[name] = entry
    scored = [t for t in tasks.values() if t["normalized_mean"] is not None]
    return {
        "n_tasks": len(tasks),
        "n_tasks_scored": len(scored),
        "overall_normalized_mean": statistics.fmean(t["normalized_mean"] for t in scored) if scored else None,
        "overall_normalized_best": statistics.fmean(t["normalized_best"] for t in scored) if scored else None,
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rollouts", nargs="+", type=Path, help="rollouts.jsonl files of one model's run")
    parser.add_argument("--entry-dir", type=Path, default=ENTRY_DIR, help="The rsi_bench entry with its task folders.")
    parser.add_argument(
        "--gpu-type", help="The GPU type of the sandboxes (H100): a task whose verifier needs another is N/A."
    )
    parser.add_argument("--vm-runtime", action="store_true", help="The sandboxes have the Modal VM runtime.")
    parser.add_argument(
        "--artifacts-dir", type=Path, help="Where the run's verifier session-* folders are now, if they moved."
    )
    parser.add_argument("--json", type=Path, help="Also write the scores here.")
    args = parser.parse_args()
    rows = [row for path in args.rollouts for row in read_rows(path)]
    if args.artifacts_dir is not None:
        for row in rows:
            if isinstance(row.get("verifier_logs_dir"), str):
                row["verifier_logs_dir"] = str(args.artifacts_dir / Path(row["verifier_logs_dir"]).name)
    requirements = read_requirements(args.entry_dir)
    result = score(
        rows, read_anchors(args.entry_dir), requirements, gpu_type=args.gpu_type, vm_runtime=args.vm_runtime
    )
    for name, entry in result["tasks"].items():
        mean, best = entry["normalized_mean"], entry["normalized_best"]
        shown = f"N/A ({entry['na_reason']})" if mean is None else f"{mean:7.1f} / {best:7.1f}"
        print(f"{name:52s} {shown}  valid {entry['n_valid']} invalid {entry['n_invalid']} infra {entry['n_infra']}")
    overall = result["overall_normalized_mean"]
    print(
        f"overall (mean of {result['n_tasks_scored']} scored tasks): "
        + ("N/A" if overall is None else f"{overall:.2f}")
    )
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
