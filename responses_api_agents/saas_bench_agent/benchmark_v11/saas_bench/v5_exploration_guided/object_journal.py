# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/object_journal.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/object_journal.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Object reports linked to captured UI evidence, without inventing hidden state."""

import copy
import hashlib
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator

from .common import read, require, write


LOGGING_VERSION = "object_evidence_v2"

# A real schema, rather than string-valued pseudo-types that invite quoted IDs.
REPORT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["schema_version", "summary", "objects"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": LOGGING_VERSION},
        "summary": {"type": "string"},
        "objects": {"type": "array", "items": {"$ref": "#/$defs/operation"}},
    },
    "$defs": {
        "snapshot": {
            "type": "object",
            "additionalProperties": False,
            "required": ["status", "step", "timing", "fields"],
            "properties": {
                "status": {"enum": ["observed", "not_observed"]},
                "step": {"type": ["integer", "null"], "minimum": 1},
                "timing": {"enum": ["pre_action", "post_action", None]},
                "fields": {"type": "object"},
            },
        },
        "operation": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "operation",
                "phase",
                "operation_status",
                "focus_object",
                "object",
                "before",
                "after",
                "unobserved_fields",
                "outcome",
            ],
            "properties": {
                "operation": {"enum": ["create", "read", "update"]},
                "phase": {"enum": ["setup", "primary"]},
                "operation_status": {"enum": ["succeeded", "failed", "canceled", "unavailable", "attempted"]},
                "focus_object": {"type": ["string", "null"]},
                "object": {
                    "type": "object",
                    "required": ["type", "id", "name", "url"],
                    "additionalProperties": False,
                    "properties": {
                        "type": {"type": "string", "minLength": 1},
                        **{k: {"type": ["string", "null"], "minLength": 1} for k in ["id", "name", "url"]},
                        "context": {"type": "object", "minProperties": 2},
                    },
                },
                "before": {"$ref": "#/$defs/snapshot"},
                "after": {"$ref": "#/$defs/snapshot"},
                "evidence_kind": {"enum": ["direct_observation", "audit_history"]},
                "audit_events": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["field", "before", "after", "quote", "step", "timing"],
                        "additionalProperties": False,
                        "properties": {
                            "field": {"type": "string", "minLength": 1},
                            "before": {},
                            "after": {},
                            "quote": {"type": "string", "minLength": 1},
                            "step": {"type": "integer", "minimum": 1},
                            "timing": {"enum": ["pre_action", "post_action"]},
                            "event_time": {"type": ["string", "null"]},
                        },
                    },
                },
                "unobserved_fields": {"type": "array", "items": {"type": "string"}},
                "outcome": {"type": "string"},
            },
        },
    },
}


def _text(value):
    return " ".join(str(value).split())


def _normalize_reference(snapshot, by_step, root, corrections, location):
    value = snapshot.get("step")
    match = re.fullmatch(r"(?:trajectory_step=)?([0-9]+)", value) if isinstance(value, str) else None
    if not match:
        return
    step = int(match[1])
    timing = snapshot.get("timing")
    require(
        step in by_step and timing in ["pre_action", "post_action"],
        "reference cannot be normalized: capture unavailable",
    )
    observation = by_step[step]["before" if timing == "pre_action" else "after"]
    shot = observation.get("screenshot", {})
    path = (root / shot.get("relative_path", "")).resolve()
    require(
        path.is_relative_to(root.resolve()) and path.is_file() and not observation.get("capture_error"),
        "reference cannot be normalized: image unavailable",
    )
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == shot.get("sha256"),
        "reference cannot be normalized: image checksum mismatch",
    )
    snapshot["step"] = step
    corrections.append(
        {
            "path": location + ".step",
            "original": value,
            "normalized": step,
            "reason": "unambiguous reference with hash-verified existing capture",
        }
    )


def _identity(obj, snapshots, observations):
    require(
        all(k in obj for k in ["id", "name", "url"]), "object identity fields must explicitly record unknowns as null"
    )
    require(
        all(obj[k] is None or isinstance(obj[k], str) and obj[k].strip() for k in ["id", "name", "url"]),
        "invalid object identity type",
    )
    if any(obj[k] is not None for k in ["id", "name", "url"]):
        return {"status": "direct_actor_claim", "requires_independent_review": True}
    context = obj.get("context")
    if context:
        require(
            isinstance(context, dict) and len(context) >= 2,
            "contextual identity needs parent/scope and object discriminators",
        )
        require(
            any(
                any(
                    term in k.lower()
                    for term in [
                        "parent",
                        "repository",
                        "project",
                        "form",
                        "channel",
                        "scope",
                        "document",
                        "container",
                    ]
                )
                for k in context
            ),
            "contextual identity lacks parent/scope",
        )
        text = _text(
            " ".join(
                str(o.get("url", ""))
                + " "
                + str(o.get("dom_action_surface", ""))
                + " "
                + json.dumps(o.get("selector_map", {}), ensure_ascii=False)
                for o in observations
            )
        )
        require(
            all(
                isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip() and _text(v) in text
                for v in context.values()
            ),
            "contextual identity is not supported by cited UI text",
        )
        return {
            "status": "contextual_ui_supported",
            "fields": context,
            "derived_context_sha256": hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest(),
            "is_application_id": False,
            "requires_independent_review": True,
        }
    # Honest unnamed objects and unsuccessful attempts remain in the journal.
    # No invented IDs: reviewers must resolve identity from full observations.
    return {
        "status": "unresolved",
        "requires_independent_review": True,
        "candidate_fields": {side: value["fields"] for side, value in snapshots.items() if value.get("fields")},
    }


def _audit_history(raw, captured, obj):
    require(raw["before"]["status"] == raw["after"]["status"] == "observed", "audit history lacks old/new values")
    events = raw.get("audit_events")
    require(isinstance(events, list) and events, "audit history requires explicit change events")
    for event in events:
        key = (event.get("step"), event.get("timing"))
        require(key in captured, "audit event must cite an object snapshot capture")
        observation = captured[key]
        text = _text(observation.get("dom_action_surface", ""))
        quote = _text(event.get("quote", ""))
        require(quote and quote in text, "audit quote not present in captured DOM")
        require(
            obj.get("url") == observation.get("url")
            or any(obj.get(k) and str(obj[k]) in text for k in ["id", "name"]),
            "audit event lacks object identity anchor",
        )
        field = event.get("field")
        before = raw["before"]["fields"]
        after = raw["after"]["fields"]
        require(
            field in before
            and field in after
            and event.get("before") == before[field]
            and event.get("after") == after[field]
            and before[field] != after[field],
            "audit event must match reported changed field",
        )
        require(
            all(_text(v) and _text(v) in quote for v in [field, before[field], after[field]]),
            "audit quote does not support field and both values",
        )
        require(
            any(t in quote.lower() for t in ["changed", "from", "updated"]), "audit quote does not describe a change"
        )
    changes = {
        k
        for k in raw["before"]["fields"].keys() & raw["after"]["fields"].keys()
        if raw["before"]["fields"][k] != raw["after"]["fields"][k]
    }
    require(changes and changes <= {e["field"] for e in events}, "audit events must cover every reported change")


def build_journal(root, result, context, output_path=None):
    """Preserve actor claims; normalize verified references; separate reporting from admission."""
    root = Path(root)
    destination = Path(output_path) if output_path else root / "object_journal.json"
    ledger_path = root / "exploration_observations.json"
    ledger = read(ledger_path) if ledger_path.is_file() else {"steps": []}
    by_step = {s["step"]: s for s in ledger["steps"]}
    journal = {
        "schema_version": LOGGING_VERSION,
        "exploration_context": context,
        "observations_path": ledger_path.name,
        "objects": [],
        "errors": [],
        "normalizations": [],
        "admission_status": "independent_review_required",
        "verification": "Actor-reported object metadata with checked UI evidence references; not independent semantic or backend verification.",
        "scope": "Fields exposed and inspected in the UI; unobserved or hidden metadata is not inferred.",
    }
    try:
        report = (
            copy.deepcopy(result["object_report"])
            if "object_report" in result
            else json.loads(result.get("agent_output", ""))
        )
        require(
            isinstance(report, dict)
            and isinstance(report.get("summary"), str)
            and isinstance(report.get("objects"), list),
            "final object report missing/invalid",
        )
    except (ValueError, TypeError) as exc:
        journal.update(status="incomplete", report_error=type(exc).__name__)
        write(destination, journal)
        return journal
    journal["report_source"] = "native_submit_object_report" if "object_report" in result else "final_assistant_text"
    journal["summary"] = report["summary"]
    journal["report_schema"] = report.get("schema_version", "legacy_untyped")
    if (
        context.get("logging_contract_version") == LOGGING_VERSION
        and report.get("schema_version") != LOGGING_VERSION
        or report.get("schema_version") not in [None, "object_evidence_v1", LOGGING_VERSION]
    ):
        journal.update(status="incomplete", report_error="report_schema_version_missing_or_unsupported")
        write(destination, journal)
        return journal
    if report.get("schema_version") == LOGGING_VERSION and set(report) != {"schema_version", "summary", "objects"}:
        journal.update(status="incomplete", report_error="typed_report_top_level_fields_invalid")
        write(destination, journal)
        return journal
    for position, original in enumerate(report["objects"]):
        raw = copy.deepcopy(original)
        entry = {
            "report_index": position,
            "actor_report": copy.deepcopy(original),
            "normalized_report": raw,
            "evidence": {},
            "errors": [],
            "review_flags": [],
            "normalizations": [],
        }
        try:
            require(isinstance(raw, dict), "object observation must be an object")
            for side in ["before", "after"]:
                if isinstance(raw.get(side), dict):
                    _normalize_reference(raw[side], by_step, root, entry["normalizations"], side)
            for i, event in enumerate(raw.get("audit_events", [])):
                _normalize_reference(event, by_step, root, entry["normalizations"], "audit_events.%s" % i)
            if report.get("schema_version") == LOGGING_VERSION:
                errors = list(
                    Draft202012Validator(REPORT_SCHEMA).iter_errors(
                        {"schema_version": LOGGING_VERSION, "summary": report["summary"], "objects": [raw]}
                    )
                )
                require(not errors, "typed operation schema invalid: " + (errors[0].message if errors else ""))
            require(
                raw.get("operation") in ["create", "read", "update"] and raw.get("phase") in ["setup", "primary"],
                "invalid operation/phase",
            )
            require(
                raw.get("phase") != "primary" or raw.get("focus_object") in context["objects_of_interest"],
                "primary object does not reference assigned focus",
            )
            obj = raw.get("object")
            require(
                isinstance(obj, dict) and isinstance(obj.get("type"), str) and obj["type"].strip(),
                "object type missing",
            )
            require(
                isinstance(raw.get("unobserved_fields"), list) and isinstance(raw.get("outcome"), str),
                "metadata gaps/outcome missing",
            )
            status = raw.get("operation_status", "unclassified_legacy")
            require(
                status in ["succeeded", "failed", "canceled", "unavailable", "attempted", "unclassified_legacy"],
                "invalid operation_status",
            )
            entry["operation_status"] = status
            captured = {}
            for side in ["before", "after"]:
                snapshot = raw.get(side)
                require(
                    isinstance(snapshot, dict)
                    and snapshot.get("status") in ["observed", "not_observed"]
                    and isinstance(snapshot.get("fields"), dict),
                    "invalid object snapshot",
                )
                if snapshot["status"] == "not_observed":
                    require(
                        not snapshot["fields"] and snapshot.get("step") is None and snapshot.get("timing") is None,
                        "unobserved state must not contain inferred values or citations",
                    )
                    continue
                step, timing = snapshot.get("step"), snapshot.get("timing")
                require(
                    type(step) is int and step in by_step and timing in ["pre_action", "post_action"],
                    "object evidence step/timing unavailable: expected existing integer step and valid timing",
                )
                observation = by_step[step]["before" if timing == "pre_action" else "after"]
                require(
                    not observation.get("capture_error") and observation.get("screenshot", {}).get("exists"),
                    "cited UI capture missing",
                )
                captured[(step, timing)] = observation
                entry["evidence"][side] = {
                    "step": step,
                    "timing": timing,
                    "url": observation.get("url"),
                    "screenshot": observation["screenshot"],
                    "dom_action_surface_sha256": observation.get("dom_action_surface_sha256"),
                }
            entry["identity_resolution"] = _identity(
                obj, {s: raw[s] for s in ["before", "after"]}, list(captured.values())
            )
            if entry["identity_resolution"]["status"] == "unresolved":
                entry["review_flags"].append("object_identity_unresolved")
            if status == "unclassified_legacy":
                entry["review_flags"].append("operation_outcome_unclassified")
            if status in ["failed", "canceled", "unavailable", "attempted"]:
                entry["review_flags"].append("unsuccessful_or_unfinished_attempt")
            if raw["operation"] == "update" and status in ["succeeded", "unclassified_legacy"]:
                require(
                    raw["before"]["status"] == raw["after"]["status"] == "observed",
                    "update lacks observed before/after state",
                )
                if raw.get("evidence_kind", "direct_observation") == "audit_history":
                    _audit_history(raw, captured, obj)
                    entry["review_flags"].append("retrospective_audit_evidence_not_direct_baseline")
                else:
                    before = (raw["before"]["step"], raw["before"]["timing"] == "post_action")
                    after = (raw["after"]["step"], raw["after"]["timing"] == "post_action")
                    require(after > before, "update after-state must follow before-state")
            if status == "succeeded":
                require(
                    any(s["status"] == "observed" and s["fields"] for s in [raw["before"], raw["after"]]),
                    "succeeded operation has no observed field evidence",
                )
                if raw["operation"] in ["create", "update"]:
                    require(
                        raw["after"]["status"] == "observed" and raw["after"]["fields"],
                        "succeeded write lacks saved-after observation",
                    )
            fields_before, fields_after = raw["before"]["fields"], raw["after"]["fields"]
            if status == "succeeded" and raw["operation"] == "update":
                require(
                    any(fields_before[k] != fields_after[k] for k in fields_before.keys() & fields_after.keys()),
                    "succeeded update has no changed observed field",
                )
            entry["reported_changed_fields"] = {
                key: {"before": fields_before[key], "after": fields_after[key]}
                for key in fields_before.keys() & fields_after.keys()
                if fields_before[key] != fields_after[key]
            }
            entry["snapshot_only_fields"] = {
                "before": sorted(fields_before.keys() - fields_after.keys()),
                "after": sorted(fields_after.keys() - fields_before.keys()),
            }
        except (ValueError, KeyError, TypeError) as exc:
            entry["errors"].append(str(exc))
        journal["objects"].append(entry)
        journal["normalizations"].extend({"report_index": position, **x} for x in entry["normalizations"])
    journal["errors"] = [
        {"report_index": x["report_index"], "errors": x["errors"]} for x in journal["objects"] if x["errors"]
    ]
    journal["status"] = "incomplete" if journal["errors"] else "recorded"
    journal["primary_operation_reported"] = any(
        not x["errors"]
        and x["actor_report"]["phase"] == "primary"
        and x["actor_report"]["operation"] == context["action_type"]
        and x.get("operation_status") not in ["failed", "canceled", "unavailable", "attempted"]
        for x in journal["objects"]
    )
    journal["primary_operation_claimed_succeeded"] = any(
        not x["errors"]
        and x["actor_report"]["phase"] == "primary"
        and x["actor_report"]["operation"] == context["action_type"]
        and x.get("operation_status") == "succeeded"
        for x in journal["objects"]
    )
    journal["report_repair_required"] = bool(journal["errors"])
    write(destination, journal)
    return journal
