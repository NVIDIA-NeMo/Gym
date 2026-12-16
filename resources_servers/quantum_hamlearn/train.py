# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""REINFORCE on full Qsim. Learn probe duration, keeping the numerical estimator fixed."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from resources_servers.quantum_hamlearn.lab import deployment_key, public_sha256
from resources_servers.quantum_hamlearn.reference.estimator import TIME_US
from resources_servers.quantum_hamlearn.reference.full import TIMES, FullLab


def rollout(task: tuple[str, int, float]) -> dict:
    """Simulate a fresh laboratory. The estimator sees only the device contract and counts."""
    split, index, duration = task
    instance_id = f"full-{split}-{index:06d}"
    start = time.monotonic()
    lab = FullLab(split=split, instance_id=instance_id, key=deployment_key())
    info = lab.public()
    lab.run_design(time_us=duration)
    return {
        "instance_id": instance_id,
        "split": split,
        "public_sha256": public_sha256(info),
        "time_us": duration,
        "elapsed_ms": round(1000 * (time.monotonic() - start)),
        **lab.verify(),
    }


def probabilities(logits: np.ndarray) -> np.ndarray:
    weights = np.exp(logits - max(logits))
    return weights / weights.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--eval", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17439)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.workers, args.steps, args.eval) < 1:
        parser.error("Use positive counts")
    deployment_key()
    args.output.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(args.seed)
    logits = np.zeros(len(TIMES))
    start = time.monotonic()
    history = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / "episodes.jsonl").open("w") as log:
        for step in range(args.steps):
            # Four independent actions, same device. Use other draws as an unbiased return baseline.
            actions = rng.choice(len(TIMES), size=4, p=probabilities(logits))
            records = list(pool.map(rollout, [("train", step, TIMES[i]) for i in actions]))
            for record in records:
                print(json.dumps({"policy": "training", **record}), file=log, flush=True)
            rewards = np.array([r["reward"] for r in records])
            advantage = (rewards - rewards.mean()) * len(actions) / (len(actions) - 1)
            grad = np.eye(len(TIMES))[actions] - probabilities(logits)
            logits += 3.0 * np.mean(advantage[:, None] * grad, axis=0)
            update = {
                "step": step + 1,
                "reward": float(rewards.mean()),
                "std": float(rewards.std()),
                "probabilities": probabilities(logits).tolist(),
            }
            history.append(update)
            print(json.dumps(update), flush=True)
        duration = TIMES[int(logits.argmax())]
        checkpoint = {
            "durations_us": TIMES,
            "logits": logits.tolist(),
            "greedy_time_us": duration,
            "seed": args.seed,
            "updates": history,
        }
        (args.output / "policy.json").write_text(json.dumps(checkpoint, indent=2))
        # Freeze before touching eval. Same devices, paired shot streams. Identical decisions share one result.
        policies = {
            "uniform": rng.choice(TIMES, size=args.eval).tolist(),
            "learned_greedy": [duration] * args.eval,
            "expert_fixed": [TIME_US] * args.eval,
        }
        tasks = sorted({("eval", i, t) for times in policies.values() for i, t in enumerate(times)})
        results = dict(zip(tasks, pool.map(rollout, tasks), strict=True))
        metrics = {}
        for name, times in policies.items():
            trials = [results["eval", i, t] for i, t in enumerate(times)]
            for record in trials:
                print(json.dumps({"policy": name, **record}), file=log)
            metrics[name] = {
                "n": len(trials),
                "passed": sum(r["passed"] for r in trials),
                "mean_reward": float(np.mean([r["reward"] for r in trials])),
                "median_elapsed_ms": float(np.median([r["elapsed_ms"] for r in trials])),
            }
        summary = {
            "train_episodes": 4 * args.steps,
            "nonconstant_groups": sum(u["std"] > 1e-9 for u in history),
            "unique_eval_episodes": len(tasks),
            "workers": args.workers,
            "greedy_time_us": duration,
            "elapsed_s": round(time.monotonic() - start, 2),
            "held_out": metrics,
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
