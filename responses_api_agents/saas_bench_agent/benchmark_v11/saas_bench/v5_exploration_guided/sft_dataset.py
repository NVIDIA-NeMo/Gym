# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/sft_dataset.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/sft_dataset.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Audit/export Gemini-accepted native trajectories without rewriting actor inputs."""

import asyncio
import copy
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from .common import diagnostic, digest, read, require, write
from .evidence import collect
from .execution import validate_judgment
from .native_capture import MARKER
from .queue import file_hash, verify


async def benchmark_tools(browser_config=None):
    from saas_bench.opencode.browser import create_server

    with tempfile.TemporaryDirectory(prefix="saas-sft-schema-") as tmp:
        config = (
            copy.deepcopy(browser_config)
            if browser_config is not None
            else {"allowed_origins": ["http://127.0.0.1:30001"]}
        )
        # Schema construction needs the episode origins, not live browser files.
        config.update(input_files=[], artifacts=tmp + "/artifacts", files_dir=tmp + "/files")
        server = create_server(config)
        result = {}
        for tool in await server.list_tools():
            schema = copy.deepcopy(tool.inputSchema)
            schema["additionalProperties"] = False  # Native OpenCode MCP-to-function conversion.
            result["saas_browser_" + tool.name] = {
                "type": "function",
                "function": {
                    "name": "saas_browser_" + tool.name,
                    "description": tool.description,
                    "parameters": schema,
                },
            }
        return result


def walk(value):
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def audit_row(row, expected):
    from jsonschema import Draft202012Validator

    reasons = []
    differences = []
    inp = row["model_input"]
    choices = row["model_output"].get("choices", [])
    require(isinstance(inp.get("messages"), list) and inp["messages"], "missing native messages")
    require(
        all(m.get("role") in ["system", "user", "assistant", "tool"] for m in inp["messages"]),
        "unsupported message role",
    )
    tools = {t["function"]["name"]: t for t in inp["tools"]}
    for name, tool in tools.items():
        if name.startswith("saas_browser_") and tool != expected.get(name):
            differences.append(name)
    if set(expected) - set(tools):
        differences += sorted(set(expected) - set(tools))
    if len(choices) != 1:
        reasons.append("requires exactly one captured target choice")
    elif choices[0]["message"].get("role") != "assistant":
        reasons.append("target role is not assistant")
    else:
        choice = choices[0]
        target = choice["message"]
        if not target.get("tool_calls") and not (isinstance(target.get("content"), str) and target["content"].strip()):
            reasons.append("empty or reasoning-only target")
        ids = [c.get("id") for c in target.get("tool_calls") or []]
        if len(ids) != len(set(ids)) or any(not isinstance(x, str) or not x for x in ids):
            reasons.append("invalid or duplicate target tool-call ID")
        if choice.get("finish_reason") not in ["stop", "tool_calls"]:
            reasons.append("nonterminal or truncated target: " + str(choice.get("finish_reason")))
        for call in target.get("tool_calls") or []:
            if call.get("type") != "function":
                reasons.append("unsupported target tool-call type")
            name = call.get("function", {}).get("name")
            tool = tools.get(name)
            if not tool:
                reasons.append("unadvertised target tool: " + str(name))
                continue
            try:
                args = json.loads(call["function"]["arguments"])
                errors = list(Draft202012Validator(tool["function"]["parameters"]).iter_errors(args))
                if errors:
                    reasons.append("target arguments fail advertised schema: " + str(name))
            except (ValueError, TypeError, KeyError):
                reasons.append("malformed target arguments: " + str(name))
    evidence_marker = any(isinstance(x, str) and MARKER in x for x in walk(inp["messages"]))
    return {
        "native_target_valid": not reasons,
        "target_issues": reasons,
        "benchmark_browser_tools_match": not differences,
        "tool_schema_differences": sorted(set(differences)),
        "v5_evidence_in_model_input": evidence_marker,
        "strict_current_benchmark_context_match": not differences and not evidence_marker,
    }


class Assets:
    def __init__(self, out):
        self.out = Path(out)
        (self.out / "images").mkdir()
        self.unique = {}

    def copy(self, path, sha):
        path = Path(path)
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == sha, "image checksum mismatch")
        if sha not in self.unique:
            dest = self.out / "images" / (sha + path.suffix)
            shutil.copy2(path, dest)
            self.unique[sha] = str(dest.relative_to(self.out))
        return self.unique[sha]

    def relocate(self, value, capture):
        if isinstance(value, dict) and value.get("type") == "image_reference":
            p = Path(value["path"]).resolve()
            sha = value["sha256"]
            if not p.is_relative_to(capture.resolve()):
                aliases = read(capture / "evidence_image_aliases.json")
                a = aliases.get(value["path"], {})
                require(a.get("sha256") == sha, "missing bound image alias")
                p = (capture / a["relative_path"]).resolve()
            require(p.is_relative_to(capture.resolve()), "escaping SFT image")
            return {**value, "path": self.copy(p, sha)}
        if isinstance(value, dict):
            return {k: self.relocate(v, capture) for k, v in value.items()}
        if isinstance(value, list):
            return [self.relocate(v, capture) for v in value]
        return value

    def ledger(self, ledger, capture):
        result = copy.deepcopy(ledger)
        if ledger.get("schema_version") == "v5_benchmark_observations_v1":
            for obs in result["observations"]:
                image = obs.get("screenshot", {})
                if image.get("exists"):
                    path = (capture / image["relative_path"]).resolve()
                    require(path.is_relative_to(capture.resolve()), "escaping passive observation image")
                    image["path"] = self.copy(path, image["sha256"])
            return result
        for step in result["steps"]:
            for side in ["before", "after"]:
                image = step[side].get("screenshot", {})
                if image.get("exists"):
                    p = (capture / image["relative_path"]).resolve()
                    require(p.is_relative_to(capture.resolve()), "escaping UI image")
                    image["path"] = self.copy(p, image["sha256"])
        return result


def export_accepted(review_root, out):
    os.umask(0o077)
    review_root = Path(review_root).resolve()
    out = Path(out).resolve()
    verify(review_root)
    lineage = read(review_root / "lineage.json")
    source = Path(lineage["source_campaign"])
    verify(source)
    require(
        file_hash(source / "manifest.json") == lineage["source_manifest_sha256"],
        "source campaign changed since judging",
    )
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    assets = Assets(out)
    expected = asyncio.run(benchmark_tools())
    write(out / "benchmark_browser_tools.json", expected)
    summary = {
        "review_campaign": str(review_root),
        "source_campaign": str(source),
        "accepted_tasks": 0,
        "exported_tasks": 0,
        "blocked_tasks": 0,
        "native_sft_rows": 0,
        "candidate_sft_rows": 0,
        "native_actions": 0,
        "rows_with_images": 0,
        "rows_with_v5_evidence": 0,
        "rows_with_tool_schema_differences": 0,
        "invalid_target_rows": 0,
        "historical_orchestrators": {},
        "task_reports": [],
        "errors": [],
        "current_benchmark_observation_parity": False,
        "release_status": "candidate_only_pending_observation_contract_alignment",
        "new_actor_runs": 0,
        "new_judge_calls": 0,
        "observations_rewritten": False,
    }
    orchestrators = Counter()
    with (
        (out / "tasks.jsonl").open("w") as taskfile,
        (out / "steps.native_sft.jsonl").open("w") as allfile,
        (out / "sft_candidates.native_sft.jsonl").open("w") as candidates,
    ):
        for job in read(review_root / "trajectory_review_jobs.json"):
            wid = job["workflow_id"]
            receipt_path = review_root / "trajectory_reviews" / wid / "result.json"
            receipt = read(receipt_path)
            if (
                receipt.get("status") != "reviewed"
                or receipt.get("accepted") is not True
                or receipt.get("review", {}).get("verdict") != "accepted"
            ):
                continue
            summary["accepted_tasks"] += 1
            try:
                goal = read(source / "goals" / wid / "result.json")
                workflow = read(source / "workflows" / (wid + ".json"))
                for value, key in [(goal, "goal_sha256"), (workflow, "workflow_sha256")]:
                    require(
                        value["sha256"] == digest({k: v for k, v in value.items() if k != "sha256"}) == job[key],
                        "task/workflow binding changed",
                    )
                require(goal["workflow_sha256"] == workflow["sha256"], "goal/workflow mismatch")
                goal_receipt = source / "goal_reviews" / wid / "result.json"
                require(
                    file_hash(goal_receipt) == job["goal_review_sha256"] and read(goal_receipt)["accepted"] is True,
                    "goal acceptance changed",
                )
                result = source / "trajectories" / wid / "result.json"
                require(
                    file_hash(result) == job["trajectory_result_sha256"] and read(result)["status"] == "completed",
                    "source trajectory changed",
                )
                capture = source / "trajectories" / wid / "natural_language"
                require(file_hash(capture / "rollout.json") == job["rollout_sha256"], "source rollout changed")
                bundle, images = collect({"natural_language": capture})
                validate_judgment(receipt["review"], workflow["workflow"], bundle, variants=("natural_language",))
                record = bundle["trajectories"]["natural_language"]
                manifest = record["manifest"]
                rows = [json.loads(x) for x in (capture / manifest["sft_path"]).read_text().splitlines() if x.strip()]
                expected = asyncio.run(benchmark_tools(read(capture / "browser.json")))
                audits = [audit_row(row, expected) for row in rows]
                # Stage all validation first; integrity failures publish no partial task rows.
                dest = out / "trajectories" / wid
                dest.mkdir(parents=True)
                write(dest / "benchmark_browser_tools.json", expected)
                ui = assets.ledger(read(capture / manifest["exploration_capture_path"]), capture)
                write(dest / "ui_observations.json", ui)
                write(dest / "native_actions.json", read(capture / manifest["native_actions_path"]))
                write(dest / "gemini_review.json", receipt)
                count = 0
                with (dest / "steps.native_sft.jsonl").open("w") as stream:
                    for i, (row, audit) in enumerate(zip(rows, audits)):
                        has_images = any(
                            isinstance(v, dict) and v.get("type") == "image_reference"
                            for v in walk(row["model_input"])
                        )
                        value = assets.relocate(row, capture)
                        value["dataset_metadata"] = {
                            "task_id": wid,
                            "decision_index": i,
                            "source_native_row_sha256": digest(row),
                            "goal_sha256": job["goal_sha256"],
                            "gemini_review_sha256": file_hash(receipt_path),
                            "observation_contract": manifest.get("observation_contract", "v5_actor_visible_evidence"),
                            "orchestrator": manifest.get("orchestrator", "direct"),
                            "harness_version": manifest["harness_version"],
                            "benchmark_browser_tools_path": str(
                                (dest / "benchmark_browser_tools.json").relative_to(out)
                            ),
                            "opencode_cli": manifest["opencode_version"],
                            "supervision": "target assistant message only; prompt history and tool results are context",
                            "validation": audit,
                        }
                        line = json.dumps(value, ensure_ascii=False) + "\n"
                        stream.write(line)
                        allfile.write(line)
                        if audit["native_target_valid"] and audit["benchmark_browser_tools_match"]:
                            candidates.write(line)
                            count += 1
                        summary["rows_with_images"] += int(has_images)
                        summary["rows_with_v5_evidence"] += int(audit["v5_evidence_in_model_input"])
                        summary["rows_with_tool_schema_differences"] += int(not audit["benchmark_browser_tools_match"])
                        summary["invalid_target_rows"] += int(not audit["native_target_valid"])
                task = {
                    "task_id": wid,
                    "apps": workflow["workflow"]["apps"],
                    "goal": goal["goal"],
                    "goal_sha256": job["goal_sha256"],
                    "task_text": goal["goal"]["task_requirements"],
                    "steps": goal["goal"]["steps"],
                    "gemini_verdict": "accepted",
                    "gemini_review_sha256": file_hash(receipt_path),
                    "source_capture": str(capture),
                    "original_max_steps": read(source / "config.json")["max_execution_steps"],
                    "observation_contract": manifest.get("observation_contract", "v5_actor_visible_evidence"),
                    "benchmark_compatible": manifest.get("observation_contract") == "benchmark_opencode_2_1_1"
                    and all(a["strict_current_benchmark_context_match"] and a["native_target_valid"] for a in audits),
                    "orchestrator": manifest.get("orchestrator", "direct"),
                    "native_sft_rows": len(rows),
                    "candidate_sft_rows": count,
                    "native_actions": len(record["native_actions"]),
                    "evidence_images": len(images),
                    "trajectory_path": str(dest.relative_to(out)),
                }
                taskfile.write(json.dumps(task, ensure_ascii=False) + "\n")
                summary["task_reports"].append(task)
                summary["exported_tasks"] += 1
                summary["native_sft_rows"] += len(rows)
                summary["candidate_sft_rows"] += count
                summary["native_actions"] += len(record["native_actions"])
                orchestrators[task["orchestrator"]] += 1
                print("EXPORTED", summary["exported_tasks"], wid, "rows", len(rows), "candidates", count, flush=True)
            except Exception as exc:
                summary["blocked_tasks"] += 1
                summary["errors"].append({"task_id": wid, "error": diagnostic(exc)})
                print("BLOCKED", wid, diagnostic(exc), flush=True)
    summary["historical_orchestrators"] = dict(orchestrators)
    summary["unique_images"] = len(assets.unique)
    summary["current_benchmark_observation_parity"] = (
        bool(summary["exported_tasks"])
        and summary["blocked_tasks"] == 0
        and all(t.get("benchmark_compatible") for t in summary["task_reports"])
    )
    if summary["current_benchmark_observation_parity"]:
        summary["release_status"] = "native_candidates_validated_benchmark_observations"
    summary["image_bytes"] = sum(p.stat().st_size for p in (out / "images").iterdir())
    summary["integrity_passed"] = (
        summary["blocked_tasks"] == 0 and summary["exported_tasks"] == summary["accepted_tasks"]
    )
    write(out / "validation.json", summary)
    write(
        out / "integrity_manifest.json",
        {"files": {str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()}},
    )
    return summary
