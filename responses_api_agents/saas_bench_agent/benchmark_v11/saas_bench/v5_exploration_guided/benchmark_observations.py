# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/benchmark_observations.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/benchmark_observations.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Passive trajectory evidence from unchanged benchmark browser results."""

import hashlib
import json
import re
from pathlib import Path

from .common import read, require, write


CONTRACT = "benchmark_opencode_2_1_1"
SCHEMA = "v5_benchmark_observations_v1"
REFRESH_PREFIX = "Fresh browser observation after compaction. Use this current state before acting:\n"


def selected(assignment):
    value = assignment.get("observation_contract")
    if value is None:
        return False
    require(
        value == CONTRACT
        and assignment.get("stage") in {"trajectory", "verifier_reference"}
        and assignment.get("role") == "executor"
        and assignment.get("exploration_context") is None,
        "benchmark observations are scoped to trajectory/reference generation",
    )
    return True


def returned_ids(output):
    """Read only trusted tool-result envelopes, never JSON embedded in page text."""

    def decode(value, depth=0):
        if depth > 4:
            return []
        if isinstance(value, str):
            try:
                return decode(json.loads(value), depth + 1)
            except ValueError:
                if value.startswith(("Error executing tool ", "Error: Error executing tool ")):
                    # FastMCP/CLI error prefix. Parse only its top-level JSON payload.
                    start = value.find("{")
                    if start >= 0:
                        try:
                            return decode(json.loads(value[start:]), depth + 1)
                        except ValueError:
                            pass
                return []
        if isinstance(value, dict):
            if isinstance(value.get("observation_id"), str) and re.fullmatch(r"[0-9]{5,}", value["observation_id"]):
                return [value["observation_id"]]
            if isinstance(value.get("observation"), dict):
                return decode(value["observation"], depth + 1)
            if value.get("type") == "text":
                return decode(value.get("text"), depth + 1)
            return []
        if isinstance(value, list):
            return [x for item in value for x in decode(item, depth + 1)]
        return []

    return list(dict.fromkeys(decode(output)))


def capture(root):
    """Read only files already saved by BrowserTools.observe; perform no UI calls."""
    root = Path(root)
    observations = []
    for path in sorted((root / "browser").glob("*.json")):
        if not re.fullmatch(r"[0-9]{5,}", path.stem):
            continue
        state = read(path)
        require(state.get("observation_id") == path.stem, "browser observation identity mismatch")
        shot = root / "browser" / (path.stem + ".png")
        image = {"exists": shot.is_file()}
        if image["exists"]:
            image.update(
                relative_path=str(shot.relative_to(root)), sha256=hashlib.sha256(shot.read_bytes()).hexdigest()
            )
        observations.append(
            {
                "observation_id": path.stem,
                "state": state,
                "screenshot": image,
                "raw_state_path": str(path.relative_to(root)),
                "raw_state_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "timing": "captured by benchmark observe/refresh, not a separately captured before-action frame",
            }
        )
    ledger = {
        "schema_version": SCHEMA,
        "observation_contract": CONTRACT,
        "actor_visible_audit_evidence": False,
        "capture_mode": "passive read of benchmark artifacts",
        "steps": [],
        "observations": observations,
    }
    refresh = root / "browser/refresh_events.jsonl"
    if refresh.exists():
        ledger["compaction_refresh"] = {
            "path": str(refresh.relative_to(root)),
            "sha256": hashlib.sha256(refresh.read_bytes()).hexdigest(),
            "events": [json.loads(line) for line in refresh.read_text().splitlines() if line.strip()],
        }
    write(root / "exploration_observations.json", ledger)
    return ledger


def bind_actions(root, actions):
    root = Path(root)
    ledger = read(root / "exploration_observations.json")
    require(ledger.get("schema_version") == SCHEMA, "wrong passive browser observation schema")
    known = {x["observation_id"] for x in ledger["observations"]}
    steps = []
    for action in actions:
        if (
            not action["tool_name"].startswith("saas_browser_")
            or action.get("execution") == "not_executed_protocol_rejection"
        ):
            continue
        ids = returned_ids(action.get("error") if action["status"] == "error" else action.get("output"))
        require(set(ids) <= known, "tool result refers to a missing saved observation")
        action["observation_ids"] = ids
        steps.append(
            {
                "tool_call_id": action["tool_call_id"],
                "tool_name": action["tool_name"],
                "status": action["status"],
                "returned_observation_ids": ids,
            }
        )
    ledger["steps"] = steps
    write(root / "exploration_observations.json", ledger)
    return ledger


def validate(root, manifest, actions, local, image):
    ledger = read(local(manifest["exploration_capture_path"]))
    require(
        ledger.get("schema_version") == SCHEMA
        and ledger.get("observation_contract") == CONTRACT
        and ledger.get("actor_visible_audit_evidence") is False,
        "invalid benchmark observation contract",
    )
    require(
        not manifest.get("object_report_submission_required") and not manifest.get("logging_contract_version"),
        "trajectory observation contract cannot substitute for exploration logging",
    )
    known = {x["observation_id"]: x for x in ledger["observations"]}
    require(len(known) == len(ledger["observations"]), "duplicate browser observation identity")
    frames = []
    for oid, obs in known.items():
        raw = local(obs["raw_state_path"])
        require(hashlib.sha256(raw.read_bytes()).hexdigest() == obs["raw_state_sha256"], "saved browser state changed")
        require(obs["state"]["observation_id"] == oid, "passive state identity mismatch")
        shot = obs["screenshot"]
        if shot.get("exists"):
            frames.append({"observation_id": oid, **image(local(shot["relative_path"]), root, shot["sha256"])})
    expected = []
    for action in actions:
        if (
            not action["tool_name"].startswith("saas_browser_")
            or action.get("execution") == "not_executed_protocol_rejection"
        ):
            continue
        ids = returned_ids(action.get("error") if action["status"] == "error" else action.get("output"))
        require(
            action.get("observation_ids") == ids and set(ids) <= set(known),
            "native tool/result observation binding changed",
        )
        expected.append(
            {
                "tool_call_id": action["tool_call_id"],
                "tool_name": action["tool_name"],
                "status": action["status"],
                "returned_observation_ids": ids,
            }
        )
    require(ledger["steps"] == expected and frames, "missing/changed passive browser evidence")
    refresh = ledger.get("compaction_refresh")
    if refresh is not None:
        raw = local(refresh["path"])
        require(hashlib.sha256(raw.read_bytes()).hexdigest() == refresh["sha256"], "compaction refresh log changed")
        require(
            [json.loads(line) for line in raw.read_text().splitlines() if line.strip()] == refresh["events"],
            "compaction refresh ledger changed",
        )
    return ledger, frames


def compaction_refresh_images(root, manifest, record):
    """Bind the unchanged benchmark hook's frames to real completed summaries.

    The hook's user-attached image has no browser tool-call ID. Its private
    refresh log, saved observation, native summary event and captured no-tool
    model completion together establish its provenance without actor changes.
    """
    ledger = record["ui_observations"]
    refresh = ledger.get("compaction_refresh")
    if refresh is None:
        return {}
    observations = {o["observation_id"]: o for o in ledger["observations"]}
    raw = Path(root) / manifest["raw_native_events_path"]
    require(
        hashlib.sha256(raw.read_bytes()).hexdigest() == manifest["raw_native_events_sha256"],
        "raw native event checksum changed",
    )
    events = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
    # Transport responses and retained native events use the same credential
    # redaction. Match their text exactly at that layer, rather than comparing
    # a redacted response with private raw stdout. Raw events still establish
    # the summary's identity/completion, and remain checksum-verified above.
    normalized = record["result"]["trajectory"] if "result" in record else None
    if normalized is not None:
        native = (Path(root) / manifest["native_events_path"]).resolve()
        require(native.is_relative_to(Path(root).resolve()), "native summary events escape capture")
    requested = {e["summary_id"] for e in refresh["events"]}
    if normalized is not None:
        selected = lambda stream: [
            e
            for e in stream
            if e.get("part", {}).get("messageID") in requested
            and e.get("type") in {"text", "step_start", "step_finish"}
        ]
        # collect_native materializes image references in other tool events;
        # compare only the summary events, which contain no attachments.
        require(
            selected(json.loads(native.read_text())) == selected(normalized),
            "normalized summary events differ from retained events",
        )
        private, public = selected(events), selected(normalized)
        require(len(private) == len(public), "normalized compaction summary events incomplete")
        for original, retained in zip(private, public):

            def identity(event):
                return {**event, "part": {k: v for k, v in event["part"].items() if k != "text"}}

            require(identity(original) == identity(retained), "normalized compaction summary identity changed")
        events = public
    texts = {}
    finished = []
    for event in events:
        part = event.get("part", {})
        mid = part.get("messageID")
        if mid not in requested:
            continue
        if event.get("type") == "text":
            texts[mid] = texts.get(mid, "") + part["text"]
        if event.get("type") == "step_finish" and part.get("reason") == "stop":
            finished.append(mid)
    calls = [c for c in record["model_calls"] if c.get("status") == "complete" and not c["input"].get("tools")]
    summaries = {}
    previous = -1
    for mid in finished:
        matches = [
            c
            for c in calls
            if c["call_index"] > previous and c["output"]["choices"][0]["message"].get("content") == texts.get(mid)
        ]
        require(matches, "refresh lacks a captured completed compaction summary")
        summaries[mid] = matches[0]["call_index"]
        previous = summaries[mid]
    require(set(summaries) == requested, "refresh refers to an unknown or unfinished native summary")
    result = {}
    for event in refresh["events"]:
        oid = event["observation_id"]
        require(
            event.get("reason") == "post_compaction" and oid in observations, "invalid compaction refresh observation"
        )
        if oid in result:
            require(
                result[oid]["summary_call_index"] == summaries[event["summary_id"]],
                "refresh observation reused across different summaries",
            )
            continue  # The hook can re-emit the same frame after the same summary.
        obs = observations[oid]
        require(obs["screenshot"].get("exists"), "refresh screenshot missing")
        result[oid] = {
            "summary_call_index": summaries[event["summary_id"]],
            "sha256": obs["screenshot"]["sha256"],
            # BrowserTools saves state JSON before adding this returned field.
            "state": {**obs["state"], "screenshot_file": Path(obs["screenshot"]["relative_path"]).name},
        }
    return result


def refresh_images_in_input(row, refreshes):
    allowed = set()
    for message in row["model_input"]["messages"]:
        if message["role"] != "user" or not isinstance(message.get("content"), list):
            continue
        parts = message["content"]
        for part in parts:
            if part.get("type") != "text" or not part.get("text", "").startswith(REFRESH_PREFIX):
                continue
            state = json.loads(part["text"][len(REFRESH_PREFIX) :])
            oid = state.get("observation_id")
            event = refreshes.get(oid)
            require(
                event is not None and event["summary_call_index"] < row["source_call_index"],
                "input refresh is unknown or precedes its summary",
            )
            require(
                all(state.get(k) == event["state"].get(k) for k in ["url", "viewport", "screenshot_file"]),
                "input refresh state differs from its saved observation",
            )
            require(
                any(p.get("type") == "image_reference" and p.get("sha256") == event["sha256"] for p in parts),
                "input refresh lacks its paired native image",
            )
            allowed.add(event["sha256"])
    return allowed


def input_preview_images(root, manifest, actions):
    """Hash native inspect_input attachments from the original tool event stream.

    PDF/page previews are normal benchmark tool output, not browser screenshots.
    Never accept an actor-supplied file or an arbitrary image elsewhere on disk.
    """
    import base64

    raw = Path(root) / manifest["raw_native_events_path"]
    require(
        hashlib.sha256(raw.read_bytes()).hexdigest() == manifest["raw_native_events_sha256"],
        "raw native event stream checksum mismatch",
    )
    found = {}
    for line in raw.open():
        if not line.strip():
            continue
        event = json.loads(line)
        part = event.get("part", {})
        state = part.get("state", {})
        tid = part.get("callID")
        if (
            event.get("type") != "tool_use"
            or part.get("tool") != "saas_browser_inspect_input"
            or state.get("status") != "completed"
        ):
            continue
        action = actions.get(tid)
        require(
            action is not None
            and action["tool_name"] == part["tool"]
            and action["status"] == "completed"
            and action["input"] == state.get("input", {})
            and action["output"] == state.get("output"),
            "input-preview action/event mismatch",
        )
        hashes = set()
        for attachment in state.get("attachments", []):
            url = attachment.get("url")
            if attachment.get("type") != "file" or not attachment.get("mime", "").startswith("image/"):
                continue
            require(
                isinstance(url, str) and url.startswith("data:image/") and ";base64," in url,
                "native input preview lacks original image bytes",
            )
            hashes.add(hashlib.sha256(base64.b64decode(url.split(";base64,", 1)[1], validate=True)).hexdigest())
        found[tid] = hashes
    return found


def validate_sft_alignment(root, report_path=None):
    """Gate completed generation on saved native protocol and benchmark observations."""
    import asyncio

    from .evidence import collect
    from .sft_dataset import audit_row, benchmark_tools, walk
    from .sft_loader import load_native_record

    root = Path(root).resolve()
    manifest = read(root / "rollout.json")
    require(
        manifest.get("observation_contract") == CONTRACT and manifest.get("actor_visible_audit_evidence") is False,
        "trajectory lacks unchanged benchmark observations",
    )
    browser_config = read(root / "browser.json")
    require(
        browser_config["viewport"] == {"width": 1280, "height": 960},
        "trajectory viewport differs from benchmark default",
    )
    require(
        set(browser_config["allowed_origins"]) == set(manifest["app_origins"].values()),
        "browser origins differ from assigned app origins",
    )
    require(not list((root / "native_ui").glob("*.png")), "extra trajectory audit screenshots captured")
    bundle, images = collect({"trajectory": root})
    record = bundle["trajectories"]["trajectory"]
    ledger = record["ui_observations"]
    observations = {o["observation_id"]: o for o in ledger["observations"]}
    actions = {a["tool_call_id"]: a for a in record["native_actions"]}
    previews = input_preview_images(root, manifest, actions)
    refreshes = compaction_refresh_images(root, manifest, record)
    expected = asyncio.run(benchmark_tools(browser_config))
    reports = []
    rows = [json.loads(line) for line in (root / manifest["sft_path"]).read_text().splitlines() if line.strip()]
    require(rows, "empty trajectory SFT")
    for row in rows:
        audit = audit_row(row, expected)
        require(
            audit["native_target_valid"]
            and audit["benchmark_browser_tools_match"]
            and not audit["v5_evidence_in_model_input"],
            "trajectory native target/tools/context mismatch at source_call_index="
            + str(row["source_call_index"])
            + ": "
            + json.dumps(audit, sort_keys=True),
        )
        require(
            not any(isinstance(v, str) and "native_evidence" in v for v in walk(row["model_input"]["messages"])),
            "actor-visible audit payload in trajectory",
        )
        issued = set()
        returned = []
        preview_hashes = set()
        for message in row["model_input"]["messages"]:
            if message["role"] == "assistant":
                issued.update(c["id"] for c in message.get("tool_calls") or [])
            if message["role"] == "tool":
                tid = message["tool_call_id"]
                require(
                    tid in issued and tid in actions and actions[tid]["source_call_index"] < row["source_call_index"],
                    "tool feedback lacks an earlier native action",
                )
                returned.extend(returned_ids(message.get("content")))
                preview_hashes.update(previews.get(tid, set()))
        require(set(returned) <= set(observations), "input references unknown browser observation")
        permitted = (
            {observations[oid]["screenshot"].get("sha256") for oid in returned}
            | preview_hashes
            | refresh_images_in_input(row, refreshes)
        )
        refs = [
            v
            for v in walk(row["model_input"]["messages"])
            if isinstance(v, dict) and v.get("type") == "image_reference"
        ]
        load_native_record(row, root)
        require(
            all(ref["sha256"] in permitted for ref in refs),
            "input image is not a preceding benchmark screenshot, native input-preview attachment or validated compaction refresh",
        )
        for call in row["model_output"]["choices"][0]["message"].get("tool_calls") or []:
            action = actions.get(call["id"])
            require(
                action is not None
                and action["source_call_index"] == row["source_call_index"]
                and action["tool_name"] == call["function"]["name"]
                and action["input"] == json.loads(call["function"]["arguments"]),
                "SFT target/native action mismatch",
            )
        reports.append(
            {
                "source_call_index": row["source_call_index"],
                **audit,
                "input_screenshots": len(refs),
                "image_hashes_and_temporal_binding_valid": True,
            }
        )
    report = {
        "passed": True,
        "scope": "native SFT protocol and unchanged benchmark observation contract; not identical task text or a training-loader certification",
        "observation_contract": CONTRACT,
        "eval_changed": False,
        "native_sft_rows": len(rows),
        "native_actions": len(actions),
        "unique_images": len(images),
        "viewport": {"width": 1280, "height": 960},
        "actor_visible_audit_evidence": False,
        "strict_benchmark_observation_parity": True,
        "schema_context": {
            "app_origins": browser_config["allowed_origins"],
            "app_count": len(browser_config["allowed_origins"]),
        },
        "source_changed": False,
        "new_model_calls": 0,
        "steps": reports,
    }
    write(Path(report_path) if report_path is not None else root / "benchmark_alignment_validation.json", report)
    return report
