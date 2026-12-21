# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/serial_pairing.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/serial_pairing.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Evidence-based serial pairing and property-to-write workflow validation.

Similarity ranks compatible object properties; application business domains never
exclude pairs. Profiles are planning hints, not proof of a complete workflow.
"""

import re
from pathlib import Path

from .common import read, require
from .workflow_prompts import SERIAL_CONTRACT


def validate_property_handoff(w, apps):
    require(w.get("serial_handoff_contract") == SERIAL_CONTRACT, "unsupported serial handoff contract")
    steps = w["steps"]
    by_id = {s["id"]: s for s in steps}
    seen = set()
    prerequisites = {p["id"]: p for p in w["prerequisites"]}
    for s in steps:
        require(s.get("action_type") in ["create", "read", "update", "derive"], "serial step action type required")
        require(s.get("purpose") in ["task_action", "setup", "verification", "derive"], "serial step purpose required")
        deps = s.get("depends_on")
        require(
            isinstance(deps, list) and len(deps) == len(set(deps)) and set(deps) <= seen,
            "dependencies must name included earlier steps",
        )
        required = {i["step_id"] for i in s["inputs"] if i["source"] == "step_output"}
        for i in s["inputs"]:
            if i["source"] == "prerequisite":
                required.update(prerequisites[i["prerequisite_id"]]["setup_steps"])
        require(required <= set(deps), "selected sub-part omits a declared data/setup dependency")
        if s["app"] == apps[1] and s["purpose"] == "task_action":
            require(s["action_type"] in ["create", "update"], "App2 primary task must create or update, never read")
        if s["action_type"] == "derive":
            require(s["purpose"] == "derive", "derivation must be labelled as such")
        seen.add(s["id"])
    h = w["handoff"]
    consumer = by_id[h["consumer_step"]]
    producer = by_id[h["producer_step"]]
    require(
        consumer["action_type"] in ["create", "update"] and consumer["purpose"] == "task_action",
        "handoff must directly feed App2 create/update",
    )

    def object_ancestor(sid):
        s = by_id[sid]
        if s["app"] != apps[0]:
            return False
        if s["action_type"] in ["create", "read", "update"] and s["purpose"] != "verification":
            return True
        return any(object_ancestor(i["step_id"]) for i in s["inputs"] if i["source"] == "step_output")

    require(object_ancestor(producer["id"]), "handoff must originate in an App1 object operation")
    require(
        any(
            s["app"] == apps[1]
            and s["purpose"] == "verification"
            and s["action_type"] == "read"
            and h["consumer_step"] in ancestors(s["id"], by_id)
            for s in steps
        ),
        "App2 created/updated result requires dependent persisted readback",
    )


def ancestors(sid, steps):
    found = set()
    pending = list(steps[sid].get("depends_on", []))
    while pending:
        item = pending.pop()
        if item not in found:
            found.add(item)
            pending.extend(steps[item].get("depends_on", []))
    return found


def scalar_type(v):
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (float, int)):
        return "number"
    if isinstance(v, str):
        return "string"
    return None


def exploration_profile(record):
    """Read all successful reported sub-operations, including setup of read runs.

    Report fields and filled controls are candidates only. Generation/review still
    checks native citations, successful save, dependencies and persisted readback.
    """
    from .queue import capture_hash

    capture = Path(record["rollout_path"])
    require(capture_hash(capture) == record["capture_sha256"], "serial source capture changed")
    journal = read(capture / "object_journal.json")
    outputs = []
    writes = []
    operations = set()
    actions = read(capture / "native_actions.json")
    surfaces = []
    for a in actions:
        i = a.get("input", {})
        name = i.get("name") or i.get("selector", "")
        if i.get("action") not in ["fill", "type", "select", "select_option"] or not name:
            continue
        if re.search(r"password|username|login", name, re.I):
            continue
        if "credential-redacted" in str(i.get("value", "")):
            continue
        surfaces.append(
            {
                "name": name,
                "datatype": scalar_type(i.get("value")) or "string",
                "tool_call_id": a.get("tool_call_id", a.get("call_id", a.get("callID"))),
                "evidence_kind": "observed_input_surface_requires_save_validation",
            }
        )
    for obj in journal.get("objects", []):
        report = obj.get("normalized_report", obj.get("actor_report", {}))
        op = report.get("operation")
        if op not in ["create", "read", "update"] or report.get("operation_status") != "succeeded":
            continue
        operations.add(op)
        objtype = report.get("focus_object") or report.get("object", {}).get("type", "")
        fields = {**report.get("before", {}).get("fields", {}), **report.get("after", {}).get("fields", {})}
        for name, value in fields.items():
            typ = scalar_type(value)
            if typ and value is not None and value != "":
                outputs.append({"name": name, "datatype": typ, "object_type": objtype, "operation": op})
        if op in ["create", "update"]:
            writes.extend({**surface, "operation": op, "object_type": objtype} for surface in surfaces)
    # Deduplicate planning signatures only; full captures remain untouched.
    signature = lambda p: (p["name"], p["datatype"], p.get("object_type"), p.get("operation"))
    outputs = list({signature(p): p for p in outputs}.values())
    writes = list({signature(p): p for p in writes}.values())
    return {
        "id": record["id"],
        "app": record["app"],
        "capture_sha256": record["capture_sha256"],
        "observed_operations": sorted(operations),
        "output_properties": outputs,
        "writable_properties": writes,
        "scope": "candidate compatibility only; full source evidence must validate actual operations and dependency closure",
    }


def compatibility(a, b):
    """Rank field/object similarity softly; compatible text copies may cross domains."""
    if a["app"] == b["app"]:
        return None
    best = None
    for out in a["output_properties"]:
        for dest in b["writable_properties"]:
            if dest.get("operation") not in ["create", "update"]:
                continue
            if dest["datatype"] != out["datatype"] and dest["datatype"] != "string":
                continue
            words = lambda p: set(re.findall(r"[a-z]+", (p.get("object_type", "") + " " + p["name"]).lower()))
            x, y = words(out), words(dest)
            similarity = len(x & y) / max(1, len(x | y))
            score = similarity + (1 if dest["datatype"] == out["datatype"] else 0)
            candidate = {"score": score, "producer_property": out, "consumer_property": dest}
            if best is None or score > best["score"]:
                best = candidate
    return best


def pair_profiles(profiles, pair_count=None):
    require(len({p["id"] for p in profiles}) == len(profiles), "duplicate exploration profiles")
    remaining = {p["id"]: p for p in profiles}
    pairs = []
    matches = {}
    while len(remaining) > 1 and (pair_count is None or len(pairs) < pair_count):
        candidates = []
        for b in remaining.values():
            if not b["writable_properties"]:
                continue
            choices = []
            for a in remaining.values():
                if a["id"] == b["id"]:
                    continue
                key = (a["id"], b["id"])
                if key not in matches:
                    matches[key] = compatibility(a, b)
                match = matches[key]
                if match is not None:
                    # Prefer source-only captures for A, preserving scarce write
                    # captures for B; similarity is a preference, never a ban.
                    choices.append((not bool(a["writable_properties"]), match["score"], a["id"], match))
            if choices:
                choice = max(choices, key=lambda c: c[:3])
                candidates.append((len(choices), b["id"], choice))
        if not candidates:
            break
        _, bid, (_, _, aid, match) = min(candidates, key=lambda c: (c[0], -c[2][1], c[1]))
        pairs.append(
            {
                "source_ids": [aid, bid],
                "apps": [remaining[aid]["app"], remaining[bid]["app"]],
                "handoff_candidate": match,
                "business_domain_rejection": False,
            }
        )
        del remaining[aid]
        del remaining[bid]
    return {
        "pairs": pairs,
        "unpaired_ids": sorted(remaining),
        "requested_pairs": pair_count,
        "complete": pair_count is None or len(pairs) == pair_count,
        "unpaired_reasons": {
            tid: (
                "no observed scalar output or compatible remaining destination"
                if p["output_properties"]
                else "no observed scalar output"
            )
            for tid, p in remaining.items()
        },
        "policy": "observed scalar property -> observed App2 create/update input; soft field/object similarity; no business-domain exclusions",
    }


def build_serial_inventory(records, pair_count=None):
    from .workflows import build_selected_inventory

    report = pair_profiles([exploration_profile(r) for r in records], pair_count)
    require(report["pairs"], "no evidenced property-to-write candidate pairs")
    used = {tid for p in report["pairs"] for tid in p["source_ids"]}
    inventory = build_selected_inventory(
        [r for r in records if r["id"] in used], [p["source_ids"] for p in report["pairs"]], "two_app_serial"
    )
    for job, pair in zip(inventory["jobs"], report["pairs"]):
        job["handoff_candidate"] = pair["handoff_candidate"]
    inventory["serial_pairing_policy"] = report["policy"]
    return inventory, report
