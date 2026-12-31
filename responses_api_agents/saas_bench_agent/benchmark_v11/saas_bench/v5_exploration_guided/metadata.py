# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/metadata.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/metadata.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Compile source-backed packets; no benchmark task descriptions/verifiers are read."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path

from .common import digest, read, require
from .prompts import ACTION_DEFINITIONS, ACTION_TYPES, objects_for_theme
from .theme_descriptions import DESCRIPTION_VERSION, THEME_DESCRIPTIONS


def compile_packets(repo: Path, assessments: Path):
    config = repo / "saas_bench/sdg_v5/config"
    public = read(config / "public_app_capabilities.json")
    theme_ids = {t["theme_id"] for a in public["apps"] for t in a["themes"]}
    require(set(THEME_DESCRIPTIONS) == theme_ids, "editorial theme description coverage differs from public catalog")
    inventory = read(config / "native_capability_inventory.json")
    seed_rows = [__import__("json").loads(s) for s in assessments.read_text().splitlines() if s.strip()]
    seed = {r["capability_id"]: r for r in seed_rows}
    caps = inventory["capabilities"]
    require(
        len(seed) == len(seed_rows) and set(seed) == {c["capability_id"] for c in caps}, "assessment coverage mismatch"
    )
    import hashlib

    inventory_hash = hashlib.sha256((config / "native_capability_inventory.json").read_bytes()).hexdigest()
    require(
        all(r["evidence"]["inventory_sha256"] == inventory_hash for r in seed_rows), "stale assessment inventory hash"
    )
    packets = {}
    for app in public["apps"]:
        capabilities = []
        for cap in caps:
            if cap["app"] != app["app"]:
                continue
            assessment = seed[cap["capability_id"]]
            sources = cap.get("source_operation_metadata", [])
            capabilities.append(
                {
                    "capability_id": cap["capability_id"],
                    "resource": cap["resource"],
                    "action": cap["action"],
                    "description": cap["description"],
                    "theme_ids": cap["theme_ids"],
                    "inputs": [
                        {"name": value, "datatype": "unknown", "basis": "conceptual_inventory"}
                        for value in cap["inputs"]
                    ],
                    "outputs": [
                        {"name": value, "datatype": "unknown", "basis": "conceptual_inventory"}
                        for value in cap["outputs"]
                    ],
                    "typed_source_operations": [
                        {k: op.get(k) for k in ("operation_id", "inputs", "outputs", "prerequisites", "interfaces")}
                        for op in sources
                    ],
                    "seed": {
                        k: assessment[k]
                        for k in (
                            "domain_seed_requirement",
                            "prerequisite_objects",
                            "required_states",
                            "input_artifacts",
                            "environment_requirements",
                            "rationale",
                            "condition",
                        )
                    },
                    "interfaces": cap.get("interfaces", []),
                    "evidence_urls": cap["evidence_urls"],
                    "version_constraints": cap.get("version_constraints", []),
                    "live_validated": False,
                }
            )
        themes = [{k: t.get(k) for k in ("theme_id", "name", "description", "evidence_urls")} for t in app["themes"]]
        for theme in themes:
            theme["description"] = THEME_DESCRIPTIONS[theme["theme_id"]]
            theme["description_version"] = DESCRIPTION_VERSION
            theme["description_basis"] = (
                "Editorial scope clarification from existing catalog; not new feature evidence or installed-UI verification."
            )
            theme["objects_of_interest"] = objects_for_theme({"capabilities": capabilities}, theme["theme_id"])
            theme["objects_of_interest_basis"] = (
                "mapped_capability_resources"
                if any(theme["theme_id"] in c["theme_ids"] for c in capabilities)
                else "public_theme_discovery_hypotheses_no_mapped_operations_not_live_verified"
            )
        packet = {
            "app": app["app"],
            "display_name": app["display_name"],
            "themes": themes,
            "possible_tasks": [
                {
                    "theme_id": t["theme_id"],
                    "action_type": action,
                    "objects_of_interest": objects_for_theme({"capabilities": capabilities}, t["theme_id"]),
                    "high_level_task": ACTION_DEFINITIONS[action],
                }
                for t in themes
                for action in ACTION_TYPES
            ],
            "capabilities": capabilities,
            "official_links": app["links"],
            "version_metadata": app["version_metadata"],
            "policy": "Documentation-backed hypotheses. Unknown datatypes remain unknown; inspect installed UI. Explore installed UI and record prerequisites and actual object/value evidence. Existing domain objects may be read or modified but must be explicitly bound to recorded evidence; otherwise create/recreate them.",
        }
        packets[app["app"]] = packet
    result = {
        "schema_version": "v5_exploration_guided_metadata_v2",
        "apps": packets,
        "sources": {
            "inventory_sha256": inventory_hash,
            "public_catalog_sha256": digest(public),
            "assessments_sha256": digest(seed_rows),
            "theme_description_version": DESCRIPTION_VERSION,
            "theme_descriptions_sha256": digest(THEME_DESCRIPTIONS),
        },
    }
    result["sha256"] = digest(result)
    return result


def enumerate_pairs(packets, apps=None):
    selected = sorted(packets["apps"] if apps is None else apps)
    require(len(selected) >= 2 and len(set(selected)) == len(selected), "select at least two unique apps")
    require(set(selected) <= set(packets["apps"]), "unknown app")
    return [
        {"pair_id": a + "__" + b, "apps": [a, b], "directions": [[a, b], [b, a]]}
        for a, b in itertools.combinations(selected, 2)
    ]


def theme_combinations(packets, source, destination):
    return [
        (a["theme_id"], b["theme_id"])
        for a in packets["apps"][source]["themes"]
        for b in packets["apps"][destination]["themes"]
    ]


def theme_packet(packets, app, theme):
    packet = copy.deepcopy(packets["apps"][app])
    packet["themes"] = [t for t in packet["themes"] if t["theme_id"] == theme]
    packet["possible_tasks"] = [t for t in packet["possible_tasks"] if t["theme_id"] == theme]
    packet["capabilities"] = [c for c in packet["capabilities"] if theme in c["theme_ids"]]
    return packet
