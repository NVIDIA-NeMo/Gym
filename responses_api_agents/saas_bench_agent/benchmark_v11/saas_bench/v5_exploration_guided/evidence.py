# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/evidence.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/evidence.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Complete benchmark evidence, hash-checked images, no sampling or truncation."""

import hashlib
import json
from pathlib import Path

from .common import read, require, write


def collect(roots):
    """roots maps stable trajectory labels to private rollout directories."""
    images, ids, bundles, alias_cache = [], {}, {}, {}

    def image(path, boundary, expected=None):
        original = str(path)
        path = Path(path).resolve()
        if not path.is_relative_to(boundary.resolve()):
            # A migrated capture can retain its original JSON/model-call bytes.
            # Only explicitly mapped, hash-bound image reads are relocated; the
            # evidence packet keeps its original paths and review input digest.
            aliases = boundary / "evidence_image_aliases.json"
            if boundary not in alias_cache:
                alias_cache[boundary] = read(aliases) if aliases.is_file() else {}
            mapping = alias_cache[boundary].get(original)
            require(
                isinstance(mapping, dict) and expected is not None and mapping.get("sha256") == expected,
                "missing/escaping evidence image",
            )
            path = (boundary / mapping["relative_path"]).resolve()
        require(path.is_relative_to(boundary.resolve()) and path.is_file(), "missing/escaping evidence image")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        require(expected in [None, sha], "evidence image checksum mismatch")
        if sha not in ids:
            ids[sha] = len(images)
            images.append(path)
        return {"image_index": ids[sha], "sha256": sha}

    for label, root in roots.items():
        root = Path(root).resolve()
        manifest = read(root / "rollout.json")
        require(
            manifest.get("backend") in ["benchmark_browser_use", "opencode"] and manifest.get("fresh_stack") is True,
            "fresh isolated browser evidence required",
        )

        def local(name):
            require(isinstance(name, str), "missing evidence path")
            p = (root / name).resolve()
            require(p.is_relative_to(root), "evidence path escape")
            return p

        def replace(value):
            if isinstance(value, dict) and value.get("type") == "image_reference":
                return {**value, **image(value["path"], root, value["sha256"])}
            if isinstance(value, dict):
                return {k: replace(v) for k, v in value.items()}
            if isinstance(value, list):
                return [replace(v) for v in value]
            return value

        if manifest["backend"] == "opencode":
            from .native_evidence import collect_native

            bundles[label] = collect_native(root, manifest, local, replace, image)
            continue
        result = read(local(manifest["result_path"]))
        calls = read(local(manifest["model_calls_path"]))
        require(calls and result.get("trajectory"), "empty trajectory/model-call evidence")
        require(
            manifest.get("sft_path") and not manifest.get("sft_capture", {}).get("capture_error"),
            "missing SFT capture",
        )
        sft = [json.loads(s) for s in local(manifest["sft_path"]).read_text().splitlines() if s.strip()]
        require(sft, "empty SFT action records")
        expected_count = manifest.get("sft_capture", {}).get("record_count")
        require(expected_count is None or len(sft) == expected_count, "SFT row count differs from captured manifest")
        calls = replace(calls)
        frames = []
        for step in result["trajectory"]:
            if step.get("actions"):
                # browser-use records automatic initial navigation before its first
                # model decision. Keep that raw event without inventing an image.
                if step.get("action_origin") == "harness_initial_action" and not step.get("screenshot"):
                    continue
                require(step.get("screenshot"), "missing pre-action screenshot")
                frames.append({"step": step["step"], **image(local(step["screenshot"]), root)})
        require(frames, "no action evidence")
        for row in sft:
            shot = row.get("browser_observation", {}).get("screenshot") or {}
            if shot.get("relative_path"):
                shot.update(image(local(shot["relative_path"]), root, shot.get("sha256")))
        bundle = {
            "manifest": manifest,
            "result": result,
            "model_calls": calls,
            "sft_steps": sft,
            "pre_action_screenshots": frames,
        }
        if manifest.get("logging_contract_version"):
            model_steps = {
                s["step"]
                for s in result["trajectory"]
                if s.get("actions") and s.get("action_origin") != "harness_initial_action"
            }
            sft_steps = [row.get("step") for row in sft]
            require(
                len(sft_steps) == len(set(sft_steps)) and set(sft_steps) == model_steps,
                "incomplete SFT coverage for model action steps; retain raw evidence but block admission",
            )
            ledger = read(local(manifest.get("exploration_capture_path")))
            journal = read(local(manifest.get("object_journal_path")))
            require(
                journal.get("status") == "recorded",
                "object journal incomplete; retain raw evidence but block admission",
            )
            captured = {s["step"]: s for s in ledger.get("steps", [])}
            required = {s["step"] for s in result["trajectory"] if s.get("actions")}
            require(required <= set(captured), "missing exploration object/UI observation steps")
            post_frames = []
            for step in sorted(required):
                for side in ["before", "after"]:
                    observation = captured[step][side]
                    shot = observation.get("screenshot", {})
                    require(
                        isinstance(observation.get("dom_action_surface"), str), "missing exploration DOM observation"
                    )
                    require(
                        not observation.get("capture_error"),
                        "exploration UI capture failed: " + str(observation.get("capture_error")),
                    )
                    require(shot.get("exists") and shot.get("sha256"), "missing exploration before/after screenshot")
                    ref = image(local(shot.get("relative_path")), root, shot["sha256"])
                    shot.update(ref)
                    if side == "after":
                        post_frames.append({"step": step, **ref})
            bundle.update(object_journal=journal, ui_observations=ledger, post_action_screenshots=post_frames)
        bundles[label] = bundle
    return {
        "trajectories": bundles,
        "image_index": [
            {"image_index": i, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for i, p in enumerate(images)
        ],
        "full_evidence": True,
    }, images


def budget(config, folder, prompt, images):
    write(
        Path(folder) / "judge_input.json",
        {"prompt": prompt, "images": [str(p) for p in images], "full_evidence": True},
    )
    if len(prompt) > config["judge_max_chars"] or len(images) > config["judge_max_images"]:
        write(
            Path(folder) / "judge_blocked.json",
            {
                "reason": "full_evidence_budget_exceeded",
                "characters": len(prompt),
                "images": len(images),
                "evidence_truncated": False,
            },
        )
        raise ValueError("full evidence exceeds judge budget; no sampling permitted")


def action_keys(record):
    """Exact action citation keys; native IDs never become browser-use step envelopes."""
    if record["manifest"].get("backend") == "opencode":
        return {a["tool_call_id"] for a in record["native_actions"]}
    return {(s["step"], i) for s in record["result"]["trajectory"] for i, _ in enumerate(s.get("actions", []))}


def action_key(citation, record):
    if record["manifest"].get("backend") == "opencode":
        return citation.get("tool_call_id")
    return (citation.get("step"), citation.get("action_index"))


CITATION_GUIDE = (
    "For OpenCode evidence, cite exact tool_call_id strings from native_actions. "
    "These IDs cover all native browser/file/todo tools, including failures. Do not invent step/action_index projections. "
    "Object-journal step fields separately identify native MCP evidence ordinals. "
    "Only historical browser-use evidence uses numeric step and action_index citations. "
)


def app_action_keys(record):
    """Working-file/todo tools are evidence, but cannot stand in for app UI operations."""
    if record["manifest"].get("backend") == "opencode":
        from .native_reporting import is_browser_tool

        return {a["tool_call_id"] for a in record["native_actions"] if is_browser_tool(a["tool_name"])}
    return {
        (s["step"], i)
        for s in record["result"]["trajectory"]
        if s.get("action_origin") != "harness_initial_action"
        for i, _ in enumerate(s.get("actions", []))
    }
