# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/queue.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/queue.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Frozen campaigns, stage gates and lazy exhaustive cross-app pair indexing."""

import copy
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .common import diagnostic, digest, read, require, write
from .harness_policy import DEFAULT_ORCHESTRATOR, gym_runtime_config, require_direct_orchestration, runtime_fingerprint
from .metadata import compile_packets
from .models import ModelClient, configuration
from .object_journal import LOGGING_VERSION
from .prompts import ACTION_TYPES, PROMPT_VERSION, build_assignment, objects_for_theme


STAGES = {
    "verifier-design": "verifier_design_jobs.json",
    "goal-review": "goal_review_jobs.json",
    "workflow-review": "workflow_review_jobs.json",
    "explore": "exploration_jobs.json",
    "review": "exploration_jobs.json",
    "dedup": "theme_jobs.json",
    "goals": "goal_jobs.json",
    "execute": "execution_jobs.json",
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture_hash(root):
    root = Path(root)
    return digest([(str(p.relative_to(root)), file_hash(p)) for p in sorted(root.rglob("*")) if p.is_file()])


def verify(root):
    root = Path(root)
    m = read(root / "manifest.json")
    for name, sha in m["sha256"].items():
        require(file_hash(root / name) == sha, "campaign checksum mismatch: " + name)
    return m


def validate_runtime_imports(root):
    """Exercise session dependencies with the source checkout excluded from imports."""
    root = Path(root).resolve()
    manifest = verify(root)
    fingerprint = digest({p: s for p, s in manifest["sha256"].items() if p.startswith("runtime_snapshot/")})
    script = """import importlib,json,sys
from pathlib import Path
snapshot=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(snapshot))
names=['saas_bench.v5_exploration_guided.session','saas_bench.v5_exploration_guided.native_browser','saas_bench.opencode.worker','saas_bench.sdg.benchmark_login_smoke','saas_bench.sdg.agent_exploration','saas_bench.slot','saas_bench.enroot_slot']
for name in names: importlib.import_module(name)
from saas_bench.runtime_assets import validate_runtime_assets
validate_runtime_assets(snapshot)
from saas_bench.opencode.core import HARNESS_VERSION
assert HARNESS_VERSION == '2.1.1'
import pymupdf, PIL, mcp, playwright, jsonschema
assert not any(n == 'browser_use' or n.startswith('browser_use.') for n in sys.modules), 'browser-use imported by OpenCode runtime'
modules={name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items() if (name=='saas_bench' or name.startswith('saas_bench.')) and getattr(module,'__file__',None)}
assert all(Path(p).is_relative_to(snapshot) for p in modules.values()),'source checkout leaked into frozen imports'
print('RUNTIME_IMPORT_CHECK='+json.dumps({'passed':True,'modules':modules}))
"""
    with tempfile.TemporaryDirectory(prefix="v5-frozen-import-") as cwd:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", script, str(root / "runtime_snapshot")],
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=90,
            env={
                **os.environ,
                "LLM_BASE_URL": "http://127.0.0.1:9/v1",
                "LLM_API_KEY": "frozen-import-check-placeholder",
                "SAAS_SKIP_ENV_FILE": "1",
                "ANONYMIZED_TELEMETRY": "false",
            },
        )
    report = {
        "passed": False,
        "runtime_sha256": fingerprint,
        "isolated_python": True,
        "returncode": completed.returncode,
    }
    if completed.returncode == 0:
        lines = [line for line in completed.stdout.splitlines() if line.startswith("RUNTIME_IMPORT_CHECK=")]
        if lines:
            report.update(json.loads(lines[-1].split("=", 1)[1]))
    else:
        report["error"] = "Frozen session imports failed: " + (
            completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "no diagnostic"
        )
    write(root / "runtime_import_check.json", report)
    require(report["passed"], report.get("error", "frozen runtime import validation failed"))
    return report


def freeze(root, name, value):
    root = Path(root)
    m = verify(root)
    path = root / name
    require(not path.exists(), "inventory already frozen: " + name)
    write(path, value)
    m["sha256"][name] = file_hash(path)
    write(root / "manifest.json", m)


def prepare(
    repo,
    root,
    assessments,
    spec,
    apps=None,
    samples_per_model=5,
    max_exploration_steps=50,
    max_execution_steps=150,
    temperature=0.9,
    backend="enroot",
    partition="cpu_short",
    max_concurrent=4,
    cpus=16,
    model_config=None,
    opencode_command=None,
    context_tokens=65536,
    mcp_timeout_ms=180000,
    assets_dir=None,
    env_file=None,
    exclusive=True,
    compaction_auto=True,
    compaction_prune=True,
    enable_dedup=False,
):
    repo, root = Path(repo).resolve(), Path(root).resolve()
    require(not root.is_relative_to(repo / "saas_bench"), "outputs must be outside source packages")
    require(
        backend in ["podman", "enroot"] and type(max_concurrent) is int and 1 <= max_concurrent <= 9 and cpus > 0,
        "invalid resources",
    )
    require(
        type(samples_per_model) is int
        and 1 <= samples_per_model <= 5
        and max_exploration_steps > 0
        and max_execution_steps > 0,
        "positive exploration/execution bounds required",
    )
    require(0 <= temperature <= 1, "temperature must be in [0,1] for both frontiers")
    require(Path(spec).is_file(), "approach spec missing")
    metadata = compile_packets(repo, Path(assessments))
    selected = sorted(apps if apps is not None else metadata["apps"])
    require(
        selected and len(set(selected)) == len(selected) and set(selected) <= set(metadata["apps"]),
        "invalid selected apps",
    )
    config = copy.deepcopy(model_config or configuration())
    require(not ({"api_key", "password", "token"} & set(config)), "persist only API key environment name")
    require(
        set(config["models"]) == {"gpt", "astra", "goal_writer", "executor", "judge"}, "all five model roles required"
    )
    require(
        config["models"]["goal_writer"]["model"] == config["models"]["astra"]["model"],
        "Configured designer must write goals",
    )
    require(bool(config["models"]["executor"]["model"]), "Configured executor required")
    require(
        bool(config["models"]["judge"]["model"]) and config["models"]["judge"]["style"] == "chat/completions",
        "Configured vision judge chat endpoint required",
    )
    require(
        config["models"]["gpt"]["model"] != config["models"]["astra"]["model"],
        "two distinct exploration/workflow models required",
    )
    require(
        all(
            set(p) <= {"model", "style", "temperature", "reasoning_effort"}
            and p.get("style") in ["responses", "messages", "chat/completions"]
            and p.get("model")
            for p in config["models"].values()
        ),
        "invalid model profile or embedded credential key",
    )
    require(
        all(
            type(config.get(k)) is int and config[k] > 0
            for k in ["timeout_seconds", "max_tokens", "judge_max_chars", "judge_max_images"]
        ),
        "positive provider/evidence budgets required",
    )
    for role in ["gpt", "astra"]:
        if "temperature" in config["models"][role]:
            config["models"][role]["temperature"] = temperature
    require(
        type(context_tokens) is int and context_tokens > config["max_tokens"],
        "context must exceed output token budget",
    )
    require(type(mcp_timeout_ms) is int and mcp_timeout_ms >= 1000, "invalid MCP timeout")
    require(type(compaction_auto) is bool and type(compaction_prune) is bool, "compaction settings must be boolean")
    config.update(
        orchestrator=DEFAULT_ORCHESTRATOR,
        harness="opencode",
        harness_version="2.1.1",
        opencode_version="1.17.11",
        opencode_command=str(Path(opencode_command).resolve())
        if opencode_command
        else os.environ.get("SAAS_BENCH_OPENCODE") or shutil.which("opencode") or "opencode",
        python_executable=sys.executable,
        context_tokens=context_tokens,
        mcp_timeout_ms=mcp_timeout_ms,
        compaction_auto=compaction_auto,
        compaction_prune=compaction_prune,
        assets_dir=str(Path(assets_dir).resolve()) if assets_dir else None,
        access_env_file=str(Path(env_file).resolve()) if env_file else str(repo / ".env"),
        access_repo=str(repo),
        backend=backend,
        samples_per_model=samples_per_model,
        max_exploration_steps=max_exploration_steps,
        max_execution_steps=max_execution_steps,
        rollout_timeout_seconds=5400,
        request_limit_directory=str(root / "request_limits"),
        max_provider_concurrent=4,
        request_min_interval_seconds=0.5,
        action_types=list(ACTION_TYPES),
        prompt_version=PROMPT_VERSION,
        logging_contract_version=LOGGING_VERSION,
    )
    require(type(enable_dedup) is bool, "enable_dedup must be boolean")
    config.update(gym_runtime_config(config, required=False))
    config.update(
        goal_review_required=True,
        workflow_review_required=True,
        exploration_review_required=True,
        exploration_dedup_enabled=enable_dedup,
    )
    config.setdefault("workflow_types", ["single_app", "two_app_independent", "two_app_serial"])
    config.setdefault("workflow_generator_roles", ["astra"])
    config.setdefault("exploration_judge_input_mode", "text_only")
    config.setdefault(
        "app_backends", {"roundcubemail": "podman"} if backend == "enroot" and "roundcubemail" in selected else {}
    )
    require(
        isinstance(config["app_backends"], dict) and set(config["app_backends"]) <= set(selected),
        "app_backends must map selected apps",
    )
    from .backends import selected_backend

    selected_backend(config, selected)
    jobs = []
    themes = []
    for app in selected:
        for theme in metadata["apps"][app]["themes"]:
            objects = objects_for_theme(metadata["apps"][app], theme["theme_id"])
            require(objects, "theme lacks source-backed objects of interest: " + theme["theme_id"])
            for action_type in ACTION_TYPES:
                gid = "theme-" + digest([app, theme["theme_id"], action_type])[:20]
                ids = []
                for role in ["gpt", "astra"]:
                    for sample in range(samples_per_model):
                        eid = "ex-" + digest([app, theme["theme_id"], role, sample, action_type])[:20]
                        ids.append(eid)
                        jobs.append(
                            {
                                "id": eid,
                                "group_id": gid,
                                "app": app,
                                "theme_id": theme["theme_id"],
                                "objects_of_interest": objects,
                                "action_type": action_type,
                                "role": role,
                                "sample_index": sample,
                                "variation": digest([root.name, eid])[:20],
                            }
                        )
                themes.append(
                    {
                        "id": gid,
                        "app": app,
                        "theme_id": theme["theme_id"],
                        "action_type": action_type,
                        "objects_of_interest": objects,
                        "exploration_ids": ids,
                    }
                )
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    from .input_fixtures import freeze_inputs

    freeze_inputs(config, root, selected)
    for name, value in [
        ("metadata.json", metadata),
        ("config.json", config),
        ("exploration_jobs.json", jobs),
        ("theme_jobs.json", themes),
    ]:
        write(root / name, value)
    with (root / "exploration_prompts.jsonl").open("w") as f:
        for job in jobs:
            assignment = build_assignment(job, metadata["apps"][job["app"]], max_exploration_steps)
            f.write(json.dumps({"job": job, "assignment": assignment}) + "\n")
    with (root / "exploration_combinations.csv").open("w", newline="") as f:
        columns = [
            "app",
            "theme_id",
            "theme",
            "description",
            "objects_of_interest",
            "objects_of_interest_basis",
            "action_type",
            "explorations",
            "group_id",
        ]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for group in themes:
            theme = next(t for t in metadata["apps"][group["app"]]["themes"] if t["theme_id"] == group["theme_id"])
            writer.writerow(
                {
                    "app": group["app"],
                    "theme_id": group["theme_id"],
                    "theme": theme["name"],
                    "description": theme["description"],
                    "objects_of_interest": json.dumps(group["objects_of_interest"]),
                    "objects_of_interest_basis": theme["objects_of_interest_basis"],
                    "action_type": group["action_type"],
                    "explorations": len(group["exploration_ids"]),
                    "group_id": group["id"],
                }
            )
    shutil.copy2(spec, root / "approach_spec.md")
    sources = [
        repo / p
        for p in [
            "saas_bench/__init__.py",
            "saas_bench/slot.py",
            "saas_bench/enroot_slot.py",
            "saas_bench/apps.yaml",
            "saas_bench/loader.py",
            "saas_bench/verify_runner.py",
            "saas_bench/scoring.py",
            "saas_bench/uid_shim.c",
            "saas_bench/oo_community_init.sh",
            "saas_bench/oo_documentserver_init.sh",
            "saas_bench/sdg/__init__.py",
            "saas_bench/sdg/verifiers.py",
            "saas_bench/sdg/seeds.py",
            "saas_bench/sdg/agent_exploration.py",
            "saas_bench/sdg/app_metadata.py",
            "saas_bench/sdg/benchmark_login_smoke.py",
        ]
    ]
    for pattern in [
        "saas_bench/uid_wrappers/*",
        "saas_bench/runtime_assets.py",
        "saas_bench/opencode/*.py",
        "saas_bench/opencode/*.mjs",
        "saas_bench/v5_exploration_guided/*.py",
        "scripts/v5_exploration_guided/*",
        "scripts/nrt/*.sh",
        "scripts/nrt/*.py",
        "scripts/nrt/*.c",
        "docker/*.yml.tpl",
        "docker/seeds/**/*",
    ]:
        sources.extend(p for p in repo.glob(pattern) if p.is_file())
    for p in sorted(set(sources)):
        dest = root / "runtime_snapshot" / p.relative_to(repo)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    hashes = {str(p.relative_to(root)): file_hash(p) for p in (root / "runtime_snapshot").rglob("*") if p.is_file()}
    hashes.update(
        {str(p.relative_to(root)): file_hash(p) for p in (root / "input_fixtures").rglob("*") if p.is_file()}
    )
    for n in [
        "metadata.json",
        "config.json",
        "exploration_jobs.json",
        "theme_jobs.json",
        "exploration_prompts.jsonl",
        "exploration_combinations.csv",
        "approach_spec.md",
    ]:
        hashes[n] = file_hash(root / n)
    m = {
        "repair_revision": "v5_failure_repairs_20261027",
        "pipeline": "v5_exploration_guided",
        "schema_version": 2,
        "harness": "opencode",
        "harness_version": "2.1.1",
        "opencode_version": "1.17.11",
        "evidence_extension": "v5_opencode_evidence_v2",
        "sha256": hashes,
        "selected_apps": selected,
        "theme_count": len({(g["app"], g["theme_id"]) for g in themes}),
        "theme_action_group_count": len(themes),
        "action_types": list(ACTION_TYPES),
        "prompt_version": PROMPT_VERSION,
        "exploration_job_count": len(jobs),
        "partition": partition,
        "max_concurrent": max_concurrent,
        "exclusive": exclusive,
        "cpus": cpus,
        "account": os.environ.get("SLURM_ACCOUNT", ""),
        "time_limit": "04:00:00",
        "submissions": [],
        "logging_contract_version": LOGGING_VERSION,
        "spec_interpretation": "Numbered exploration stages take precedence over appended legacy goal-guided outline; observed existing values allowed with explicit prerequisite evidence.",
        "benchmark_requirements_used": False,
        "live_validated": False,
    }
    write(root / "manifest.json", m)
    validate_runtime_imports(root)
    return m


def prepare_workflows(root, workflow_types=None, generator_roles=None):
    root = Path(root)
    verify(root)
    retained = []
    config = read(root / "config.json")
    review_required = config.get("exploration_review_required", False)
    dedup_enabled = config.get("exploration_dedup_enabled", True)  # Frozen legacy campaigns keep their gate.
    accepted = {}
    review_hashes = {}
    if review_required or not dedup_enabled:
        require(review_required, "dedup bypass requires individual alignment reviews")
        for job in read(root / "exploration_jobs.json"):
            capture = read(root / "explorations" / job["id"] / "result.json")
            path = root / "reviews" / job["id"] / "result.json"
            require(path.is_file(), "individual review incomplete: " + job["id"])
            result = read(path)
            require(
                result.get("id") == job["id"] and result.get("status") in ["reviewed", "skipped"],
                "individual review blocked: " + job["id"],
            )
            if result["status"] == "skipped":
                require(capture["status"] != "captured", "captured trajectory cannot skip review")
                continue
            require(capture["status"] == "captured", "reviewed source must be captured")
            from .evidence import collect
            from .review import alignment_context, validate_review

            require(
                Path(capture["rollout_path"]).resolve().is_relative_to(root.resolve()),
                "review capture path escapes campaign",
            )
            bundle, _ = collect({job["id"]: Path(capture["rollout_path"])})
            context = alignment_context(
                job, read(root / "metadata.json")["apps"][job["app"]], config["max_exploration_steps"]
            )
            require(
                result.get("input_sha256") == digest({"assignment": context, "evidence": bundle}),
                "review evidence changed: " + job["id"],
            )
            judgment = validate_review(result.get("review"), job["id"], bundle)
            require(result.get("accepted") is (judgment["decision"] == "aligned"), "review admission inconsistent")
            if result["accepted"]:
                accepted[job["id"]] = capture
                review_hashes[job["id"]] = file_hash(path)
    if dedup_enabled:
        for group in read(root / "theme_jobs.json"):
            path = root / "dedup" / group["id"] / "result.json"
            require(path.is_file(), "dedup incomplete: " + group["id"])
            result = read(path)
            require(result["status"] == "deduplicated", "dedup blocked: " + group["id"])
            for row in result["retained"]:
                if review_required:
                    require(row["id"] in accepted, "dedup cannot admit a rejected/unreviewed trajectory")
                    row = accepted[row["id"]]
                retained.append({**row, "dedup_result_sha256": file_hash(path), "dedup_group_id": group["id"]})
    else:
        retained = list(accepted.values())
    for row in retained:
        require(
            Path(row["rollout_path"]).resolve().is_relative_to(root.resolve()),
            "retained capture path escapes campaign",
        )
        row["capture_sha256"] = capture_hash(row["rollout_path"])
        if review_required:
            row["alignment_review_sha256"] = review_hashes[row["id"]]
    require(len({r["id"] for r in retained}) == len(retained), "duplicate retained trajectory IDs")
    types = workflow_types if workflow_types is not None else config.get("workflow_types")
    roles = generator_roles if generator_roles is not None else config.get("workflow_generator_roles")
    if types is not None or roles is not None:
        from .workflows import build_inventory

        inventory = build_inventory(
            retained,
            types if types is not None else ("two_app_serial",),
            roles if roles is not None else ("gpt", "astra"),
        )
        freeze(root, "workflow_inventory.json", inventory)
        return inventory
    # Old frozen campaigns retain their original serial-only inventory contract.
    counts = Counter(r["app"] for r in retained)
    prefix = [0]
    for row in retained:
        prefix.append(prefix[-1] + 2 * (len(retained) - counts[row["app"]]))
    inventory = {
        "trajectories": retained,
        "prefix_jobs": prefix,
        "job_count": prefix[-1],
        "ordered_cross_app_pairs": prefix[-1] // 2,
        "generator_roles": ["gpt", "astra"],
        "all_ordered_distinct_app_triplets_included": True,
        "same_app_pairs_included": False,
    }
    freeze(root, "workflow_inventory.json", inventory)
    return inventory


def prepare_workflow_reviews(root, allow_partial=False):
    """Freeze ready workflow assignments; existing campaigns explicitly opt in here."""
    from .workflow_review import context
    from .workflows import pair_job

    root = Path(root)
    verify(root)
    inventory = read(root / "workflow_inventory.json")
    rows = []
    completed = set()
    for path in (root / "workflow_planning").glob("*/result.json"):
        result = read(path)
        index = result["index"]
        job = pair_job(root, index)
        require(result["id"] == job["id"], "workflow result assignment mismatch")
        if result["status"] in ["workflow_ready", "no_workflow"]:
            completed.add(index)
        if result["status"] == "workflow_ready":
            doc = read(root / "workflows" / (job["id"] + ".json"))
            row = {"workflow_id": job["id"], "workflow_index": index, "workflow_sha256": doc["sha256"]}
            context(root, row)
            rows.append(row)
    require(
        allow_partial or len(completed) == inventory["job_count"],
        "workflow generation incomplete/blocked; explicit --allow-partial required",
    )
    freeze(root, "workflow_review_jobs.json", sorted(rows, key=lambda r: r["workflow_id"]))
    return {
        "jobs": len(rows),
        "allow_partial": allow_partial,
        "unfinished_or_blocked": inventory["job_count"] - len(completed),
    }


def prepare_goals(root, allow_partial=False):
    root = Path(root)
    verify(root)
    inventory = read(root / "workflow_inventory.json")
    from .workflow_review import admission, required

    judge_required = required(root)
    excluded = 0
    pending = 0
    if judge_required:
        require((root / "workflow_review_jobs.json").is_file(), "prepare workflow reviews before goals")
    results = [read(p) for p in (root / "workflow_planning").glob("*/result.json")]
    completed = {r["index"] for r in results if r["status"] in ["workflow_ready", "no_workflow"]}
    require(
        allow_partial or len(completed) == inventory["job_count"],
        "workflow generation incomplete/blocked; explicit --allow-partial required",
    )
    rows = []
    for r in results:
        if r["status"] == "workflow_ready":
            doc = read(root / "workflows" / (r["id"] + ".json"))
            require(
                doc["sha256"] == digest({k: v for k, v in doc.items() if k != "sha256"}),
                "workflow document checksum mismatch",
            )
            row = {"workflow_id": r["id"], "workflow_sha256": doc["sha256"]}
            if judge_required:
                review_path = root / "workflow_reviews" / r["id"] / "result.json"
                if not review_path.is_file() or read(review_path).get("status") != "reviewed":
                    pending += 1
                    require(allow_partial, "workflow review incomplete/blocked; explicit --allow-partial required")
                    continue
                if not admission(root, r["id"]):
                    excluded += 1
                    continue
                row["workflow_review_sha256"] = file_hash(review_path)
            rows.append(row)
    freeze(root, "goal_jobs.json", sorted(rows, key=lambda x: x["workflow_id"]))
    return {
        "jobs": len(rows),
        "allow_partial": allow_partial,
        "unfinished_or_blocked": inventory["job_count"] - len(completed),
        "review_excluded": excluded,
        "review_pending": pending,
    }


def prepare_goal_reviews(root, allow_partial=False):
    root = Path(root)
    verify(root)
    jobs = read(root / "goal_jobs.json")
    rows = []
    pending = 0
    from .workflow_review import admission

    for row in jobs:
        path = root / "goals" / row["workflow_id"] / "result.json"
        if not path.is_file() or read(path).get("status") != "goal_ready":
            pending += 1
            require(allow_partial, "goal generation incomplete/blocked; explicit --allow-partial required")
            continue
        require(row.get("workflow_review_sha256"), "goal inventory needs accepted workflow reviews")
        require(admission(root, row["workflow_id"], row["workflow_review_sha256"]), "source workflow rejected")
        goal = read(path)
        require(
            goal["workflow_id"] == row["workflow_id"] and goal["workflow_sha256"] == row["workflow_sha256"],
            "goal source identity mismatch",
        )
        require(
            goal["sha256"] == digest({k: v for k, v in goal.items() if k != "sha256"}),
            "goal document checksum mismatch",
        )
        rows.append({**row, "goal_sha256": goal["sha256"]})
    freeze(root, "goal_review_jobs.json", rows)
    return {"jobs": len(rows), "allow_partial": allow_partial, "unfinished_or_blocked": pending}


def prepare_verifier_designs(root, allow_partial=False):
    """Only accepted, hash-bound goals can enter private verifier planning."""
    root = Path(root)
    verify(root)
    jobs = read(root / "goal_review_jobs.json")
    rows = []
    pending = 0
    excluded = 0
    from .goal_review import admission

    for row in jobs:
        path = root / "goal_reviews" / row["workflow_id"] / "result.json"
        if not path.is_file() or read(path).get("status") != "reviewed":
            pending += 1
            require(allow_partial, "goal reviews incomplete/blocked; explicit --allow-partial required")
            continue
        if not admission(root, row["workflow_id"]):
            excluded += 1
            continue
        rows.append({**row, "goal_review_sha256": file_hash(path)})
    freeze(root, "verifier_design_jobs.json", rows)
    return {"jobs": len(rows), "excluded": excluded, "unfinished_or_blocked": pending, "allow_partial": allow_partial}


def prepare_executions(root, allow_partial=False):
    root = Path(root)
    verify(root)
    jobs = []
    from .goal_review import admission, required

    judge_required = required(root)
    if judge_required:
        require((root / "goal_review_jobs.json").is_file(), "prepare goal reviews before executions")
    for row in read(root / "goal_jobs.json"):
        p = root / "goals" / row["workflow_id"] / "result.json"
        require(p.is_file(), "goal generation incomplete")
        g = read(p)
        require(
            g["status"] == "goal_ready" and g["workflow_sha256"] == row["workflow_sha256"],
            "goal blocked or source workflow mismatch",
        )
        require(
            g["sha256"] == digest({k: v for k, v in g.items() if k != "sha256"}), "goal document checksum mismatch"
        )
        job = {**row, "goal_sha256": g["sha256"]}
        if judge_required:
            review_path = root / "goal_reviews" / row["workflow_id"] / "result.json"
            if not review_path.is_file() or read(review_path).get("status") != "reviewed":
                require(allow_partial, "goal review incomplete/blocked; explicit --allow-partial required")
                continue
            if not admission(root, row["workflow_id"]):
                continue
            job["goal_review_sha256"] = file_hash(review_path)
        jobs.append(job)
    freeze(root, "execution_jobs.json", jobs)
    return jobs


def validate_actor_runtime(config):
    if config.get("orchestrator") == "nemo_gym":
        runtime = gym_runtime_config(config)
        runtime_fingerprint(runtime)
        completed = subprocess.run(
            [
                runtime["gym_python"],
                "-c",
                'from nemo_gym.base_responses_api_agent import SimpleResponsesAPIAgent; from nemo_gym.base_responses_api_model import SimpleResponsesAPIModel; print("GYM_IMPORTS_OK")',
            ],
            env={**os.environ, "PYTHONPATH": runtime["gym_source"]},
            text=True,
            capture_output=True,
            timeout=180,
        )
        require(completed.returncode == 0, "NeMo Gym runtime imports failed: " + completed.stderr[-1000:])
    else:
        require_direct_orchestration(config)
    require(
        config.get("harness") == "opencode" and config.get("harness_version") == "2.1.1",
        "Future v5 browser runs require a newly prepared OpenCode campaign",
    )
    version = subprocess.check_output([config["opencode_command"], "--version"], text=True, timeout=30).strip()
    require(version == config["opencode_version"] == "1.17.11", "OpenCode CLI version mismatch")
    return {"harness_version": config["harness_version"], "opencode_version": version}


def preflight(root, stage):
    root = Path(root)
    verify(root)
    config = read(root / "config.json")
    if stage in ["explore", "execute"]:
        validate_runtime_imports(root)
        validate_actor_runtime(config)
    roles = {
        "verifier-design": ["astra"],
        "goal-review": ["judge"],
        "workflow-review": ["judge"],
        "explore": ["gpt", "astra"],
        "review": ["judge"],
        "dedup": ["judge"],
        "workflows": ["gpt", "astra"],
        "goals": ["goal_writer"],
        "execute": ["executor", "judge"],
    }[stage]
    if stage == "workflows" and (root / "workflow_inventory.json").is_file():
        roles = read(root / "workflow_inventory.json")["generator_roles"]
    result = {}
    for role in roles:
        try:
            if stage == "explore" or stage == "execute" and role == "executor":
                from .native_transport import actor_preflight

                result[role] = actor_preflight(config, role, root / "actor_preflight" / role)
            else:
                result[role] = {
                    "passed": ModelClient(dict(config, max_tokens=1024))(
                        role=role, prompt='Return exactly {"ok":true}', images=[]
                    )
                    == {"ok": True}
                }
        except Exception as exc:
            result[role] = {"passed": False, "error": diagnostic(exc)}
    report = {
        "passed": all(x["passed"] for x in result.values()),
        "stage": stage,
        "models": result,
        "config_sha256": file_hash(root / "config.json"),
    }
    write(root / ("preflight_" + stage + ".json"), report)
    return report


def submit(root, stage, start=0, count=None, dependency=None):
    root = Path(root).resolve()
    m = verify(root)
    config = read(root / "config.json")
    require(stage in [*STAGES, "workflows"], "unknown stage")
    if stage in ["explore", "execute"]:
        validate_runtime_imports(root)
        validate_actor_runtime(config)
    if stage == "dedup":
        require(config.get("exploration_dedup_enabled", True), "group dedup is disabled")
    gate = read(root / ("preflight_" + stage + ".json"))
    require(
        gate["passed"] and gate["config_sha256"] == file_hash(root / "config.json"),
        "successful frozen-config stage preflight required",
    )
    total = (
        read(root / "workflow_inventory.json")["job_count"]
        if stage == "workflows"
        else len(read(root / STAGES[stage]))
    )
    count = min(1000, total - start) if count is None else count
    if dependency is not None:
        require(
            isinstance(dependency, str) and __import__("re").fullmatch(r"afterany:[0-9]+(?::[0-9]+)*", dependency),
            "dependency must be afterany followed by Slurm job IDs",
        )
    require(
        type(start) is int
        and type(count) is int
        and 0 <= start < total
        and 1 <= count <= 1000
        and start + count <= total,
        "submit an explicit valid range of at most 1000 tasks",
    )
    if stage in ["explore", "execute"] and count > 8:
        from saas_bench.runtime_assets import require_app_canaries

        apps = (
            [j["app"] for j in read(root / "exploration_jobs.json")[start : start + count]]
            if stage == "explore"
            else [app for i in range(start, start + count) for app in job_apps(root, stage, i)]
        )
        require_app_canaries(root, apps)
    for previous in m["submissions"]:
        if previous["stage"] == stage:
            require(
                start + count <= previous["start"] or start >= previous["start"] + previous["count"],
                "overlapping already submitted stage range",
            )
    if stage in ["review", "dedup"]:
        require(
            all(
                (root / "explorations" / j["id"] / "result.json").exists()
                for j in read(root / "exploration_jobs.json")
            ),
            "exploration stage incomplete; failed records allowed, missing records are not",
        )
    (root / "submissions").mkdir(exist_ok=True)
    cmd = [
        "sbatch",
        "--parsable",
        "--nodes=1",
        "--ntasks=1",
        *(["--exclusive"] if m.get("exclusive", True) else []),
        "--cpus-per-task=" + str(m["cpus"]),
        "--mem=48G",
        "--account=" + m["account"],
        "--partition=" + m["partition"],
        "--time=" + m["time_limit"],
        "--job-name=v5-exploration-" + stage,
        "--array=0-%d%%%d" % (count - 1, m["max_concurrent"]),
        "--output=" + str(root / ("submissions/" + stage + "-%A_%a.out")),
        "--error=" + str(root / ("submissions/" + stage + "-%A_%a.err")),
        str(root / "runtime_snapshot/scripts/v5_exploration_guided/run_worker.sh"),
        str(root),
        stage,
        str(start),
    ]
    if dependency is not None:
        cmd.insert(1, "--dependency=" + dependency)
    jid = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    m["submissions"].append({"stage": stage, "start": start, "count": count, "array_job_id": jid, "command": cmd})
    write(root / "manifest.json", m)
    return {
        "array_job_id": jid,
        "stage": stage,
        "start": start,
        "submitted": count,
        "total": total,
        "not_in_this_submission": total - count,
    }


def job_apps(root, stage, index):
    root = Path(root)
    if stage == "explore":
        return [read(root / "exploration_jobs.json")[index]["app"]]
    if stage in ["execute", "trajectory"]:
        wid = read(root / "execution_jobs.json")[index]["workflow_id"]
        return read(root / "workflows" / (wid + ".json"))["workflow"]["apps"]
    return []


def status(root):
    root = Path(root)
    m = verify(root)
    return {
        "pipeline": m["pipeline"],
        "app_count": len(m["selected_apps"]),
        "theme_count": m["theme_count"],
        "exploration_jobs": m["exploration_job_count"],
        "action_types": m.get("action_types", []),
        "theme_action_group_count": m.get("theme_action_group_count"),
        "stages": {
            name: dict(Counter(read(p)["status"] for p in root.glob(glob)))
            for name, glob in {
                "explore": "explorations/*/result.json",
                "review": "reviews/*/result.json",
                "dedup": "dedup/*/result.json",
                "verifier-design": "verifier_designs/*/result.json",
                "goal-review": "goal_reviews/*/result.json",
                "workflow-review": "workflow_reviews/*/result.json",
                "workflows": "workflow_planning/*/result.json",
                "goals": "goals/*/result.json",
                "execute": "executions/*/*/result.json",
            }.items()
        },
        "workflow_jobs": read(root / "workflow_inventory.json")["job_count"]
        if (root / "workflow_inventory.json").exists()
        else None,
        "submissions": m["submissions"],
    }
