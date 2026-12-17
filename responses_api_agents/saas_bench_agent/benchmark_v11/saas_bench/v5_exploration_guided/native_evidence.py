# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/native_evidence.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/native_evidence.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Native OpenCode evidence and SFT; no browser-use action projection or positional joins."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import read, require, write
from .native_capture import EVIDENCE_VERSION, MARKER
from .native_reporting import REPORT_TOOL, is_browser_tool


SFT_VERSION = "saas_v5_opencode_sft_v1"


def final_output(events):
    texts = [e for e in events if e.get("type") == "text"]
    if not texts:
        return ""
    last = texts[-1].get("part", {}).get("messageID")
    if not last:
        return texts[-1].get("part", {}).get("text", "")
    return "\n".join(e.get("part", {}).get("text", "") for e in texts if e.get("part", {}).get("messageID") == last)


def reference(output):
    """Only parse the dedicated first MCP text line, never instructions in page text."""
    if not isinstance(output, str):
        return None
    lines = [line[len(MARKER) :] for line in output.splitlines() if line.startswith(MARKER)]
    if len(lines) != 1:
        return None
    try:
        return json.loads(lines[0])
    except (ValueError, IndexError):
        return None


def acknowledged_report(output):
    try:
        result = json.loads(output)
        return isinstance(result, dict) and result.get("recorded") is True
    except (TypeError, ValueError):
        return False


def rejected_arguments(tool, state):
    """Recognize only the CLI's explicit non-executed invalid-JSON outcome."""
    arguments = tool["function"]["arguments"]
    try:
        parsed = json.loads(arguments)
    except ValueError:
        require(
            state.get("status") == "error"
            and str(state.get("error", "")).startswith("Model tried to call unavailable tool 'invalid'.")
            and state.get("input") == {"value": arguments},
            "malformed arguments lack exact non-executed CLI rejection",
        )
        return {"execution": "not_executed_protocol_rejection", "raw_arguments": arguments}
    require(parsed == state.get("input", {}), "native tool arguments differ from model response")
    return {}


def export(root, events, calls, context=None, observation_contract=None):
    root = Path(root)
    from .benchmark_observations import CONTRACT

    require(observation_contract in [None, CONTRACT], "unsupported observation contract")
    benchmark_mode = observation_contract == CONTRACT
    ledger = read(root / "exploration_observations.json")
    by_step = {} if benchmark_mode else {x["step"]: x for x in ledger["steps"]}
    issued = {}
    for call in calls:
        if call.get("status") != "complete":
            continue
        for choice in call["output"]["choices"]:
            for tool in choice["message"].get("tool_calls") or []:
                issued.setdefault(tool["id"], []).append((call, tool))
    actions, seen = [], set()
    for event_index, event in enumerate(events):
        if event.get("type") != "tool_use":
            continue
        part = event["part"]
        state = part.get("state", {})
        call_id = part.get("callID")
        require(isinstance(call_id, str) and call_id not in seen, "duplicate/missing native tool call ID")
        seen.add(call_id)
        matches = issued.get(call_id, [])
        require(len(matches) == 1, "native action has ambiguous/missing exact model-call provenance")
        call, tool = matches[0]
        require(tool["function"]["name"] == part["tool"], "native tool name differs from model response")
        rejection = rejected_arguments(tool, state)
        row = {
            "tool_call_id": call_id,
            "tool_name": part["tool"],
            "input": state.get("input", {}),
            "status": state.get("status"),
            "output": state.get("output"),
            "error": state.get("error"),
            "native_event_index": event_index,
            "source_call_index": call["call_index"],
            "exploration_context": context,
        }
        if rejection:
            row.update(rejection, provider_finish_reasons=[c.get("finish_reason") for c in call["output"]["choices"]])
        if is_browser_tool(part["tool"]) and not rejection and not benchmark_mode:
            ref = reference(state.get("output") if state.get("status") != "error" else state.get("error"))
            require(
                isinstance(ref, dict) and type(ref.get("step")) is int, "browser action lacks native evidence marker"
            )
            capture = by_step.get(ref["step"])
            require(capture and capture["evidence_id"] == ref.get("evidence_id"), "native evidence identity mismatch")
            require("saas_browser_" + capture["tool_name"] == part["tool"], "capture belongs to a different tool")
            require(
                {**capture["parameter_defaults"], **state.get("input", {})} == capture["input"],
                "capture arguments differ from native action",
            )
            require(capture["status"] == state["status"], "capture/native tool status differs")
            row["evidence_step"] = ref["step"]
        actions.append(row)
    require(actions, "no native action evidence")
    browser_ids = [a["evidence_step"] for a in actions if "evidence_step" in a]
    if benchmark_mode:
        from .benchmark_observations import bind_actions

        bind_actions(root, actions)
    else:
        require(
            len(browser_ids) == len(set(browser_ids)) and set(browser_ids) == set(by_step),
            "unmatched or duplicate MCP captures",
        )
    require(set(issued) == seen, "model tool calls have missing native execution outcomes")
    rows = []
    for call in calls:
        if call.get("status") != "complete" or not call["input"].get("tools"):
            continue
        action_ids = [a["tool_call_id"] for a in actions if a["source_call_index"] == call["call_index"]]
        rows.append(
            {
                "schema_version": SFT_VERSION,
                "source_call_index": call["call_index"],
                "model_input": call["input"],
                "model_output": call["output"],
                "tool_call_ids": action_ids,
                "exploration_context": context,
                "alignment": "exact provider tool-call IDs, names and arguments; never positional",
                "supervision_scope": "actual model input/output, not post-action observations relabelled as input",
            }
        )
    require(rows, "no native actor SFT records")
    write(root / "native_actions.json", actions)
    (root / "native_sft.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return {"schema_version": SFT_VERSION, "record_count": len(rows), "tool_call_count": len(actions)}


def collect_native(root, manifest, local, replace, image):
    root = Path(root)
    require(
        manifest.get("harness_version") == "2.1.1" and manifest.get("opencode_version") == "1.17.11",
        "unexpected OpenCode harness/CLI identity",
    )
    result = read(local(manifest["result_path"]))
    require(result.get("harness_version") == manifest["harness_version"], "result/manifest harness mismatch")
    require(result.get("status") in ["completed", "error"], "native session result missing")
    # As with historical explorations, an error/partial actor may still yield
    # complete evidence. Usability and success belong to independent review.
    raw_path = local(manifest["raw_native_events_path"])
    require(
        hashlib.sha256(raw_path.read_bytes()).hexdigest() == manifest["raw_native_events_sha256"],
        "raw native event stream checksum mismatch",
    )
    events = read(local(manifest["native_events_path"]))
    require(events == result.get("trajectory"), "native result events differ from retained event stream")
    calls = read(local(manifest["model_calls_path"]))
    require(calls, "empty native model-call evidence")
    require(
        all(c.get("status") in ["complete", "error"] for c in calls),
        "unfinished provider call evidence; outcome remains unknown",
    )
    # Regenerate alignment in memory only; collecting evidence never overwrites artifacts.
    actions = read(local(manifest["native_actions_path"]))
    require(actions, "empty native tool actions")
    native = [e for e in events if e.get("type") == "tool_use"]
    require(len(native) == len(actions), "missing native action records")
    by_call = {c["call_index"]: c for c in calls}
    require(len(by_call) == len(calls), "duplicate transport call indexes")
    seen = set()
    for action in actions:
        require(action.get("status") in ["completed", "error"], "unfinished native tool outcome")
        call_id = action["tool_call_id"]
        require(call_id not in seen, "duplicate native action ID")
        seen.add(call_id)
        event = events[action["native_event_index"]]
        part = event.get("part", {})
        state = part.get("state", {})
        require(
            event.get("type") == "tool_use"
            and part.get("callID") == call_id
            and part.get("tool") == action["tool_name"],
            "native event/action identity mismatch",
        )
        require(
            state.get("input", {}) == action["input"]
            and state.get("status") == action["status"]
            and state.get("output") == action["output"]
            and state.get("error") == action["error"],
            "native event/action content mismatch",
        )
        source = by_call.get(action["source_call_index"])
        require(source and source.get("status") == "complete", "missing native source call")
        matches = [
            t for c in source["output"]["choices"] for t in c["message"].get("tool_calls") or [] if t["id"] == call_id
        ]
        require(
            len(matches) == 1 and matches[0]["function"]["name"] == action["tool_name"],
            "SFT provenance differs from executed tool",
        )
        rejection = rejected_arguments(matches[0], state)
        require({k: action.get(k) for k in rejection} == rejection, "protocol rejection provenance mismatch")
        require(
            bool(rejection) == (action.get("execution") == "not_executed_protocol_rejection"),
            "incorrect execution classification",
        )
        if rejection:
            require(
                action.get("provider_finish_reasons") == [c.get("finish_reason") for c in source["output"]["choices"]],
                "protocol rejection finish reasons mismatch",
            )
    issued = [
        t["id"]
        for c in calls
        if c.get("status") == "complete"
        for choice in c["output"]["choices"]
        for t in choice["message"].get("tool_calls") or []
    ]
    require(len(issued) == len(set(issued)) and set(issued) == seen, "unexecuted/ambiguous model tool calls")
    sft = [json.loads(line) for line in local(manifest["sft_path"]).read_text().splitlines() if line.strip()]
    expected = [c for c in calls if c.get("status") == "complete" and c["input"].get("tools")]
    require(len(sft) == len(expected) == manifest["sft_capture"]["record_count"], "native SFT coverage incomplete")
    for row, call in zip(sft, expected):
        require(
            row.get("schema_version") == SFT_VERSION
            and row["source_call_index"] == call["call_index"]
            and row["model_input"] == call["input"]
            and row["model_output"] == call["output"],
            "SFT is not the exact captured model interaction",
        )
        require(
            row["tool_call_ids"]
            == [a["tool_call_id"] for a in actions if a["source_call_index"] == call["call_index"]],
            "SFT tool outcome coverage mismatch",
        )
    from .benchmark_observations import CONTRACT
    from .benchmark_observations import validate as validate_benchmark_observations

    if manifest.get("observation_contract") == CONTRACT:
        require(
            manifest.get("stage") in {"trajectory", "verifier_reference"}
            and manifest.get("actor_visible_audit_evidence") is False,
            "invalid trajectory observation provenance",
        )
        require(
            hashlib.sha256(local(manifest["exploration_capture_path"]).read_bytes()).hexdigest()
            == manifest.get("benchmark_observations_sha256"),
            "passive observation ledger changed",
        )
        ledger, frames = validate_benchmark_observations(root, manifest, actions, local, image)
        return {
            "manifest": manifest,
            "result": replace(result),
            "native_actions": actions,
            "citation_unit": "native_tool_call_id",
            "model_calls": replace(calls),
            "sft_steps": replace(sft),
            "observation_contract": CONTRACT,
            "actor_visible_audit_evidence": False,
            "observation_screenshots": frames,
            "pre_action_screenshots": [],
            "post_action_screenshots": frames,
            "ui_observations": ledger,
            "screenshot_timing": "normal benchmark tool-returned/refresh observations, not synthetic pre/post pairs",
        }
    ledger = read(local(manifest["exploration_capture_path"]))
    require(
        ledger.get("schema_version") in ["v5_opencode_evidence_v1", EVIDENCE_VERSION], "wrong native capture schema"
    )
    captures = {s["step"]: s for s in ledger["steps"]}
    used = set()
    frames = []
    post_frames = []
    for action in actions:
        if not is_browser_tool(action["tool_name"]) or action.get("execution") == "not_executed_protocol_rejection":
            continue
        step = action.get("evidence_step")
        require(step in captures and step not in used, "missing/duplicate browser observation")
        used.add(step)
        capture = captures[step]
        marker = reference(action["error"] if action["status"] == "error" else action["output"])
        require(
            marker and marker["step"] == step and marker["evidence_id"] == capture["evidence_id"],
            "native capture marker mismatch",
        )
        require(
            "saas_browser_" + capture["tool_name"] == action["tool_name"] and capture["status"] == action["status"],
            "capture action/status mismatch",
        )
        require(
            {**capture["parameter_defaults"], **action["input"]} == capture["input"],
            "capture/native argument mismatch",
        )
        for side, output in [("before", frames), ("after", post_frames)]:
            obs = capture[side]
            shot = obs.get("screenshot", {})
            require(
                not obs.get("capture_error") and isinstance(obs.get("dom_action_surface"), str),
                "missing native UI/DOM observation",
            )
            require(
                hashlib.sha256(obs["dom_action_surface"].encode()).hexdigest() == obs.get("dom_action_surface_sha256"),
                "native DOM checksum mismatch",
            )
            require(shot.get("exists") and shot.get("sha256"), "missing native before/after screenshot")
            output.append(
                {
                    "tool_call_id": action["tool_call_id"],
                    "evidence_step": step,
                    **image(local(shot["relative_path"]), root, shot["sha256"]),
                }
            )
    require(used == set(captures) and frames, "orphaned/missing native UI captures")
    if manifest.get("logging_contract_version") and ledger["schema_version"] == EVIDENCE_VERSION:
        require(
            manifest.get("object_report_submission_required") is True,
            "native v2 exploration requires typed report submission",
        )
    if manifest.get("object_report_submission_required"):
        private_report = manifest.get("raw_submitted_object_report")
        if private_report:
            require(
                hashlib.sha256(local(private_report["path"]).read_bytes()).hexdigest() == private_report["sha256"],
                "raw submitted report checksum mismatch",
            )
        submitted = read(local(manifest["submitted_object_report_path"]))
        require(submitted == result.get("object_report"), "submitted native object report differs from result")
        reports = [
            a
            for a in actions
            if a["tool_name"] == REPORT_TOOL
            and a["status"] == "completed"
            and a["input"].get("report") == submitted
            and acknowledged_report(a.get("output"))
        ]
        require(reports, "typed native report lacks an acknowledged successful submission")
        require(
            reports[-1]["native_event_index"]
            > max(
                a["native_event_index"]
                for a in actions
                if is_browser_tool(a["tool_name"]) and a.get("execution") != "not_executed_protocol_rejection"
            ),
            "browser actions followed the last recorded report; resubmit report after final readback",
        )
    journal = None
    if manifest.get("logging_contract_version"):
        journal = read(local(manifest["object_journal_path"]))
        require(
            journal.get("status") == "recorded",
            "object journal incomplete; retain raw native evidence but block admission",
        )
    return {
        "manifest": manifest,
        "result": replace(result),
        "native_actions": actions,
        "citation_unit": "native_tool_call_id",
        "model_calls": replace(calls),
        "sft_steps": replace(sft),
        "pre_action_screenshots": frames,
        "post_action_screenshots": post_frames,
        "ui_observations": ledger,
        **({"object_journal": journal} if journal else {}),
    }
