# Source: https://github.com/UniPat-AI/SaaS-Bench/blob/48c22deb18b98c0ed78f81e7f3be82bc162de2c8/saas_bench/run.py; license Apache-2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/UniPat-AI/SaaS-Bench/blob/48c22deb18b98c0ed78f81e7f3be82bc162de2c8/saas_bench/run.py; Apache-2.0.
# Upstream revision: 48c22deb18b98c0ed78f81e7f3be82bc162de2c8; license: Apache-2.0.
# Restored wrapper implementation; changes are module isolation and provenance.
"""SaaS-Bench eval harness — main entry point.

Concurrency model: one serialized task queue per logical slot, with each queue
running in its own process.  A slot is never shared by concurrent tasks, even
when tasks have very different runtimes.  Each process has its own memory
space, fully isolating bubus/browser-use module-level state.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import yaml

from saas_bench.slot import SlotManager
from saas_bench.verify_runner import run_verify
from saas_bench.wrapper.native_loader import build_prompt, load_tasks
from saas_bench.wrapper.native_reporting import generate_outputs
from saas_bench.wrapper.outcomes import gradeable_actor


async def run_task(*args, **kwargs):
    """Import Browser-Use only when the native actor is actually selected."""
    from saas_bench.wrapper.native_agent import run_task as native_run_task

    return await native_run_task(*args, **kwargs)


_SLOT_PREFIX = os.environ.get("SAAS_SLOT_PREFIX", "rollout")
_TMP_BASE = os.environ.get(
    "SAAS_BENCH_TMP",
    os.path.join(tempfile.gettempdir(), f"saas_bench_{_SLOT_PREFIX}"),
)


def _load_apps_config(apps_yaml: str) -> dict:
    with open(apps_yaml) as f:
        return yaml.safe_load(f)["apps"]


def _global_cleanup() -> None:
    """Kill stale chrome processes belonging to this instance and purge tmp dirs.

    Uses --user-data-dir path to identify only our own Chrome processes,
    so parallel run.py instances with different SAAS_SLOT_PREFIX don't
    kill each other's Chrome processes.
    """
    # 1. Kill only chrome processes whose --user-data-dir is under our _TMP_BASE
    r = subprocess.run(
        f"pkill -9 -f 'remote-debugging-port.*--user-data-dir={_TMP_BASE}'",
        shell=True,
        capture_output=True,
        text=True,
    )
    # Also kill by user-data-dir alone (order of flags may differ)
    subprocess.run(
        f"pkill -9 -f -- '--user-data-dir={_TMP_BASE}'",
        shell=True,
        capture_output=True,
        text=True,
    )
    killed = "ok" if r.returncode in (0, 1) else f"rc={r.returncode}"

    # 2. Remove leftover user-data dirs
    pattern = f"{_TMP_BASE}/chrome_*"
    leftovers = glob.glob(pattern)
    for d in leftovers:
        shutil.rmtree(d, ignore_errors=True)

    # 3. Remove any orphaned per-task file-system workdirs
    for d in glob.glob(f"{_TMP_BASE}/fs_*"):
        shutil.rmtree(d, ignore_errors=True)

    print(
        f"[startup-cleanup] killed stale chrome ({killed}) | "
        f"removed {len(leftovers)} chrome dirs (prefix={_SLOT_PREFIX}, tmp={_TMP_BASE})",
        flush=True,
    )


def _log_error(result_dir: str, slot_id: int, task_id: str, phase: str, exc: Exception) -> None:
    """Append an error entry to {result_dir}/errors.log."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    entry = (
        f"[{ts}] [slot {slot_id}] [{task_id}] [{phase}]\n"
        f"  {type(exc).__name__}: {exc}\n"
        f"  {''.join(tb[-3:]).rstrip()}\n\n"
    )
    log_path = Path(result_dir) / "errors.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(entry)


def _run_one(
    task: dict,
    slot_id: int,
    apps_config: dict,
    model: str,
    result_dir: str,
    max_steps: int,
    hostname: str,
    use_isolation: bool,
    run_idx: int = 0,
    tasks_dir: str = "",
    inconclusive_verification_retries: int = 1,
) -> dict:
    """Full execution of a single task (runs in a thread pool, owns its own asyncio event loop)."""
    import asyncio

    run_suffix = f"_r{run_idx}"
    if os.environ.get("SAAS_BENCH_HARNESS") == "wrapper":
        # Claim before app startup or verifier writes. An accidental duplicate
        # launch must never overwrite a previously recorded score with null.
        import re

        if not re.fullmatch(r"[A-Za-z0-9_-]+", task["task_id"]):
            raise ValueError("Unsafe task ID")
        output = Path(result_dir)
        output.mkdir(parents=True, exist_ok=True)
        if (output / "wrapper" / (task["task_id"] + run_suffix)).exists():
            raise FileExistsError("Wrapper episode already exists; use a new result root")
        with (output / f"wrapper_admission_{task['task_id']}{run_suffix}.json").open("x") as stream:
            json.dump({"task_id": task["task_id"], "run_idx": run_idx, "model": model, "max_steps": max_steps}, stream)
    sites: list[str] = task.get("meta", {}).get("meta_data", {}).get("sites", [])
    slot = SlotManager(apps_config, slot_id) if use_isolation else None
    port_map: dict[str, int] = {}
    known: list[str] = []

    agent_result: dict = {"task_id": task["task_id"], "status": "error", "trajectory": []}
    verify_result: dict = {
        "task_id": task["task_id"],
        "status": "SKIP",
        "score": 0.0,
        "checks": [],
        "error": "not executed",
    }

    try:
        if use_isolation and slot and sites:
            known = [a for a in sites if a in apps_config]
            unknown = [a for a in sites if a not in apps_config]
            if unknown:
                print(f"  [slot {slot_id}][{task['task_id']}] unknown apps {unknown}, skipping isolation", flush=True)
            if known:
                startup_attempts = 1
                if os.environ.get("SAAS_BENCH_HARNESS") == "wrapper":
                    startup_attempts = int(os.environ.get("SAAS_WRAPPER_STARTUP_ATTEMPTS", "1"))
                    if not 1 <= startup_attempts <= 3:
                        raise ValueError("SAAS_WRAPPER_STARTUP_ATTEMPTS must be between1 and3")
                for startup_attempt in range(startup_attempts):
                    try:
                        slot.start_apps(known, hostname=hostname)
                        break
                    except RuntimeError as exc:
                        # A known pre-inference startup fault: discard the whole
                        # failed stack, never retry an actor's task mutations.
                        recoverable = "pg_ctl: could not start server" in str(exc)
                        if not recoverable or startup_attempt + 1 == startup_attempts:
                            raise
                        from saas_bench.wrapper.core import write_json

                        write_json(
                            Path(result_dir) / f"startup_{task['task_id']}{run_suffix}_{startup_attempt}.json",
                            {
                                "error": str(exc),
                                "model_inference_started": False,
                                "action": "tear down failed stack and start fresh",
                            },
                        )
                        slot.stop_apps(known)
                port_map = slot.get_port_map(known)
        elif not use_isolation and apps_config:
            port_map = {
                app: apps_config[app]["fixed_port"]
                for app in sites
                if app in apps_config and "fixed_port" in apps_config[app]
            }

        prompt, todo_md, input_files = build_prompt(task, port_map, hostname, tasks_root=tasks_dir)
        # The browser guard enforces these exact local app origins.  This
        # prevents an agent from replacing a slot-assigned port with a
        # product's conventional port and then spending many steps on a
        # connection-refused page.
        allowed_local_origins = [f"http://{hostname}:{port}" for port in port_map.values()]

        actor = run_task
        wrapper = os.environ.get("SAAS_BENCH_HARNESS", "browser-use") == "wrapper"
        if wrapper:
            from saas_bench.wrapper.actor import run_task as actor
        agent_result = asyncio.run(
            actor(
                task,
                model,
                prompt,
                result_dir,
                max_steps=max_steps,
                slot_id=slot_id,
                todo_md=todo_md,
                run_idx=run_idx,
                input_files=input_files,
                allowed_local_origins=allowed_local_origins,
            )
        )

        if wrapper and not gradeable_actor(agent_result):
            verify_result = {
                "task_id": task["task_id"],
                "status": "ERROR",
                "score": None,
                "checks": [],
                "error": "Wrapper actor did not complete",
                "mask_sample": True,
            }
        elif use_isolation and task.get("verify_py_path"):
            verify_result = run_verify(
                task,
                slot_id,
                port_map,
                hostname,
                result_dir,
                run_suffix=run_suffix,
                inconclusive_verification_retries=inconclusive_verification_retries,
            )
        else:
            verify_result = {
                "task_id": task["task_id"],
                "status": "SKIP",
                "score": 0.0,
                "checks": [],
                "error": "verification skipped in no-isolation mode",
            }

    except Exception as exc:
        _log_error(result_dir, slot_id, task["task_id"], "agent", exc)
        agent_result["status"] = "error"
        agent_result["error"] = f"{type(exc).__name__}: {exc}"
        print(
            f"  [slot {slot_id}][{task['task_id']}] ERROR in agent: {type(exc).__name__}: {str(exc)[:200]}",
            flush=True,
        )
    finally:
        try:
            if os.environ.get("SAAS_BENCH_HARNESS") == "wrapper":
                from saas_bench.wrapper.core import scoreable, write_json

                if not scoreable(agent_result, verify_result):
                    verify_result.update(score=None, mask_sample=True)
                write_json(Path(result_dir) / f"{task['task_id']}{run_suffix}_verify.json", verify_result)
        finally:
            if use_isolation and slot and known:
                slot.stop_apps(known)

    return {
        **agent_result,
        "run_idx": run_idx,
        "verify_score": verify_result.get("score", 0.0),
        "verify_status": verify_result.get("status", "SKIP"),
    }


def _run_task_all_runs(
    task: dict,
    slot_id: int,
    apps_config: dict,
    model: str,
    result_dir: str,
    max_steps: int,
    hostname: str,
    use_isolation: bool,
    run_start: int = 0,
    runs: int = 1,
    tasks_dir: str = "",
) -> list[dict]:
    """All runs of a single task execute serially on the same slot, avoiding slot contention between runs."""
    results = []
    for run_idx in range(run_start, run_start + runs):
        result = _run_one(
            task,
            slot_id,
            apps_config,
            model,
            result_dir,
            max_steps,
            hostname,
            use_isolation,
            run_idx,
            tasks_dir,
        )
        results.append(result)
    return results


def _run_slot_queue(
    tasks: list[dict],
    slot_id: int,
    apps_config: dict,
    model: str,
    result_dir: str,
    max_steps: int,
    hostname: str,
    use_isolation: bool,
    run_start: int = 0,
    runs: int = 1,
    tasks_dir: str = "",
) -> list[tuple[dict, list[dict] | Exception]]:
    """Run one slot's tasks serially.

    Only one future is submitted for each ``slot_id``.  This ownership rule is
    essential: assigning ``i % workers`` to independently submitted futures is
    unsafe because ProcessPoolExecutor may run a later future while an earlier
    task with the same logical slot is still active in another process.
    """
    task_results: list[tuple[dict, list[dict] | Exception]] = []
    for task in tasks:
        try:
            results = _run_task_all_runs(
                task,
                slot_id,
                apps_config,
                model,
                result_dir,
                max_steps,
                hostname,
                use_isolation,
                run_start,
                runs,
                tasks_dir,
            )
            task_results.append((task, results))
        except Exception as exc:
            _log_error(result_dir, slot_id, task.get("task_id", "?"), "worker", exc)
            print(
                f"  [slot {slot_id}][{task.get('task_id', '?')}] WORKER EXCEPTION: "
                f"{type(exc).__name__}: {str(exc)[:200]}",
                flush=True,
            )
            task_results.append((task, exc))
    return task_results


def main(
    tasks_dir: str,
    model: str,
    workers: int,
    result_dir: str,
    max_steps: int,
    hostname: str,
    task_ids: list[str] | None,
    apps_yaml: str,
    use_isolation: bool,
    runs: int = 1,
    run_start: int = 0,
    write_report: bool = True,
    harness: str = "browser-use",
) -> None:
    if harness not in {"browser-use", "wrapper"}:
        raise ValueError(f"Unknown harness: {harness}")
    os.environ["SAAS_BENCH_HARNESS"] = harness
    if runs < 1:
        raise ValueError("runs must be a positive integer")
    if run_start < 0:
        raise ValueError("run_start must be non-negative")
    # Wrapper owns its subprocess group and must not sweep Chrome belonging
    # to another native evaluation that happens to share the default prefix.
    if harness != "wrapper":
        _global_cleanup()
    started_at = datetime.now()
    t0 = time.perf_counter()

    # Nest results under a model-named subdirectory so different model runs
    # never clobber each other: results/<model_name>/...
    model_slug = model.replace("/", "_").replace(":", "_")
    result_dir = str(Path(result_dir) / model_slug)

    if harness == "wrapper":
        from saas_bench.wrapper import HARNESS_VERSION

        marker = Path(result_dir) / "harness.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        # Separate output roots prevent accidental mixing with native/mixed runs.
        if any(marker.parent.glob("*_r*.json")) and not marker.exists():
            raise ValueError("OpenCode + browser-use MCP agent requires a fresh or wrapper-bound result directory")
        binding = {"harness": "wrapper", "version": HARNESS_VERSION}
        if marker.exists() and json.loads(marker.read_text()) != binding:
            raise ValueError("Result directory belongs to another harness version")
        marker.write_text(json.dumps(binding, indent=2) + "\n")
    tasks = load_tasks(tasks_dir)
    if task_ids:
        tasks = [t for t in tasks if str(t.get("task_id")) in task_ids]

    apps_config = _load_apps_config(apps_yaml)

    total_jobs = len(tasks) * runs
    print(
        f"Loaded {len(tasks)} tasks × runs={runs} (r{run_start}..r{run_start + runs - 1}) = {total_jobs} jobs | "
        f"workers={workers} | model={model} | isolation={use_isolation}",
        flush=True,
    )

    # Partition tasks into one serialized queue per slot.  Submitting every
    # task as an independent future with ``i % workers`` is not sufficient:
    # ProcessPoolExecutor does not bind futures to processes, so two active
    # futures can otherwise receive the same logical slot id.
    task_results: list[tuple[dict, int, dict | Exception]] = []

    slot_queues = [tasks[slot_id::workers] for slot_id in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _run_slot_queue,
                slot_tasks,
                slot_id,
                apps_config,
                model,
                result_dir,
                max_steps,
                hostname,
                use_isolation,
                run_start,
                runs,
                tasks_dir,
            ): (slot_id, slot_tasks)
            for slot_id, slot_tasks in enumerate(slot_queues)
            if slot_tasks
        }
        for fut in as_completed(futures):
            slot_id, slot_tasks = futures[fut]
            try:
                slot_results = fut.result()
            except Exception as e:
                _log_error(result_dir, slot_id, "<slot queue>", "worker", e)
                print(
                    f"  [slot {slot_id}] QUEUE EXCEPTION: {type(e).__name__}: {str(e)[:200]}",
                    flush=True,
                )
                for task in slot_tasks:
                    for run_idx in range(run_start, run_start + runs):
                        task_results.append((task, run_idx, e))
                continue

            for task, results in slot_results:
                if isinstance(results, Exception):
                    for run_idx in range(run_start, run_start + runs):
                        task_results.append((task, run_idx, results))
                else:
                    for run_idx, result in enumerate(results, start=run_start):
                        task_results.append((task, run_idx, result))

    ended_at = datetime.now()
    duration_s = round(time.perf_counter() - t0, 1)

    # Group statistics by domain (per task×run)
    domain_stats: dict[str, dict] = defaultdict(
        lambda: {"total": 0, "completed": 0, "error": 0, "exception": 0, "verify_pass": 0, "verify_scores": []}
    )
    for task, run_idx, result in task_results:
        cat = task.get("category_id", "UNKNOWN")
        ds = domain_stats[cat]
        ds["total"] += 1
        if isinstance(result, Exception):
            ds["exception"] += 1
        elif isinstance(result, dict):
            if result.get("status") == "completed":
                ds["completed"] += 1
            else:
                ds["error"] += 1
            vs = result.get("verify_status", "SKIP")
            if vs == "PASS":
                ds["verify_pass"] += 1
            if result.get("verify_score") is not None:
                ds["verify_scores"].append(result.get("verify_score", 0.0))

    print("\n=== Eval done ===", flush=True)
    total_completed = sum(v["completed"] for v in domain_stats.values())
    total_jobs_done = sum(v["total"] for v in domain_stats.values())
    for cat, ds in sorted(domain_stats.items()):
        avg_score = sum(ds["verify_scores"]) / len(ds["verify_scores"]) if ds["verify_scores"] else 0.0
        print(
            f"  {cat:6s}: {ds['completed']}/{ds['total']} completed | "
            f"verify_pass={ds['verify_pass']} avg_score={avg_score:.3f} | "
            f"error={ds['error']} exception={ds['exception']}",
            flush=True,
        )
    print(f"  Total : {total_completed}/{total_jobs_done} (tasks={len(tasks)}, runs={runs})", flush=True)

    Path(result_dir).mkdir(parents=True, exist_ok=True)
    run_meta = {
        "harness": harness,
        "run_start": run_start,
        "tasks_dir": tasks_dir,
        "model": model,
        "workers": workers,
        "hostname": hostname,
        "isolation": use_isolation,
        "runs": runs,
        "started_at": started_at.isoformat(timespec="seconds"),
        "ended_at": ended_at.isoformat(timespec="seconds"),
        "duration_s": duration_s,
    }
    reporter = generate_outputs
    if harness == "wrapper":
        from saas_bench.wrapper.reporting import generate_outputs as reporter
    summary_path, report_path = (
        reporter(
            Path(result_dir),
            tasks,
            run_meta,
            max_steps,
        )
        if write_report
        else (None, None)
    )
    if write_report:
        print(f"summary → {summary_path}", flush=True)
        print(f"report → {report_path}", flush=True)
    else:
        print("[--no-report] skipping summary.json/report.md generation", flush=True)

    # Print error log summary if any errors occurred
    error_log = Path(result_dir) / "errors.log"
    if error_log.exists():
        error_count = sum(1 for line in open(error_log) if line.startswith("["))
        print(f"\n⚠️  {error_count} errors recorded → {error_log}", flush=True)

    if harness == "wrapper" and any(
        isinstance(result, Exception) or result.get("verify_score") is None for _, _, result in task_results
    ):
        raise RuntimeError("Wrapper evaluation has unscored samples; inspect masked receipts before retrying")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SaaS-Bench eval harness")
    p.add_argument(
        "--tasks-dir",
        required=True,
        help="Task directory root (containing Software/ Business/ Healthcare/ Teamwork/ subdirectories)",
    )
    p.add_argument(
        "--harness", choices=["browser-use", "wrapper"], default=os.environ.get("SAAS_BENCH_HARNESS", "browser-use")
    )
    p.add_argument("--model", default="qwen/qwen3.6-plus")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--result-dir", default="results")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--hostname", default="localhost", help="Hostname the agent uses to access apps")
    p.add_argument("--task-ids", nargs="*", help="Run only the specified subset of task ids")
    p.add_argument("--apps-yaml", default="saas_bench/apps.yaml")
    p.add_argument(
        "--no-isolation",
        action="store_true",
        help="Do not start Docker container isolation (share already-running apps)",
    )
    p.add_argument(
        "--runs", type=int, default=1, help="Number of independent repetitions per task (used for pass@k, k=runs)"
    )
    p.add_argument(
        "--run-start",
        type=int,
        default=0,
        help="Starting run_idx; output file suffix is _r{run_start}.._r{run_start+runs-1} (used when re-running specific runs)",
    )
    p.add_argument(
        "--no-report",
        action="store_true",
        help="Skip re-generating summary.json/report.md (avoids overwriting existing aggregates when re-running partial runs)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        tasks_dir=args.tasks_dir,
        model=args.model,
        workers=args.workers,
        result_dir=args.result_dir,
        max_steps=args.max_steps,
        hostname=args.hostname,
        task_ids=args.task_ids,
        apps_yaml=args.apps_yaml,
        use_isolation=not args.no_isolation,
        runs=args.runs,
        run_start=args.run_start,
        write_report=not args.no_report,
        harness=args.harness,
    )
