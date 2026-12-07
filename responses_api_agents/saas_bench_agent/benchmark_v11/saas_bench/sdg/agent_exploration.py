# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/sdg/agent_exploration.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/sdg/agent_exploration.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Vision-guided, candidate-only SaaS capability discovery for SDG v2.

The explorer runs against one disposable app stack.  Qwen sees a sanitized
interactive-control DOM plus a post-authentication screenshot and chooses
bounded browser actions from a safe allow-list.  It records *candidate*
capabilities, including prerequisites, but cannot promote any operation into a
runnable contract.  Existing fresh-stack canaries remain that promotion gate.

This module deliberately never reads benchmark task requirements, verifier
scripts/reports, evaluator configuration, trajectories, or business databases.
Narrow pre-exploration access bootstraps below may initialize disposable users,
mailboxes and the seeded login on a fresh owned stack; they never create workflow
results or read clinical/business records.  The benchmark's ``Login Credentials`` block
may be read only in memory to authenticate the live browser; values are never
serialized, logged, included in a DOM snapshot, or sent to the model.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from saas_bench.sdg.app_metadata import load_profiles
from saas_bench.sdg.benchmark_login_smoke import (
    Credential,
    _open_login_page,
    _try_login,
    credentials_from_descriptions,
)
from saas_bench.slot import SlotManager


SCHEMA = "saas_sdg_agent_exploration_v2"
PROMPT_SCHEMA = "saas_sdg_agent_exploration_decision_v2"
_DANGEROUS = re.compile(
    r"delete|remove|destroy|archive|send|publish|share|invite|pay|purchase|billing|"
    r"permission|role|admin|logout|sign\s*out|disable|revoke|transfer|export",
    re.I,
)
_CONTROL_SELECTOR = (
    "a,button,input,textarea,select,[role=button],[role=menuitem],"
    "[role=option],[role=tab],[role=checkbox],[role=radio],"
    "[role=combobox],[role=gridcell],[role=columnheader],[contenteditable=true]"
)
_SAFE_KEYS = {"Enter", "Tab", "Escape", "Space"}
_SAFE_FIELD_TYPES = {"", "text", "search", "email", "url", "tel", "number", "date"}
_SAFE_VALUE_EXAMPLES = {
    "title": {"data_type": "string", "value_shape": "short_text", "example_value": "Example item title"},
    "note": {"data_type": "string", "value_shape": "short_multiline_text", "example_value": "Example disposable note"},
    "email": {"data_type": "email", "value_shape": "email_address", "example_value": "example@example.invalid"},
    "date": {"data_type": "date", "value_shape": "iso_date", "example_value": "2030-01-15"},
    "number": {"data_type": "number", "value_shape": "positive_integer", "example_value": "1"},
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _safe_route(url: str) -> str:
    """Keep only an in-app path; query strings can contain session material."""
    parsed = urlsplit(url)
    return parsed.path or "/"


def _visible_controls(page, *, maximum: int = 120) -> list[dict[str, Any]]:
    """Return structural UI metadata only: no HTML, values, or page text."""
    raw = page.locator(_CONTROL_SELECTOR).evaluate_all(
        """(els, maximum) => els.filter(e => !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length))
          .map((e, index) => {
            const label = (e.getAttribute('aria-label') || e.getAttribute('title') ||
              e.getAttribute('placeholder') || e.innerText || '').trim();
            const href = e.tagName === 'A' ? new URL(e.href, location.origin).pathname : null;
            const parent = e.closest('tr,li,[role=row],[role=menu],[role=listbox],[role=dialog]');
            const checkable = e.matches('input[type=checkbox],input[type=radio]') ||
              ['checkbox','radio'].includes(e.getAttribute('role'));
            return {index, tag:e.tagName.toLowerCase(), role:e.getAttribute('role') || null,
              type:e.getAttribute('type') || null, name:e.getAttribute('name') || null,
              required:!!e.required, multiple:!!e.multiple,
              id:e.id || null, label:label.slice(0,120), href_path:href,
              test_id:e.getAttribute('data-testid') || e.getAttribute('data-test') || null,
              aria_controls:e.getAttribute('aria-controls') || null,
              parent_label:parent ? (parent.innerText || '').trim().slice(0,160) : null,
              contenteditable:e.isContentEditable, aria_invalid:e.getAttribute('aria-invalid') || null,
              aria_rowindex:e.getAttribute('aria-rowindex') || null,
              aria_colindex:e.getAttribute('aria-colindex') || null,
              editor_kind:e.closest('.monaco-editor') || e.classList.contains('ime-text-area') ? 'monaco' : null,
              checked:checkable ? (e.checked ?? e.getAttribute('aria-checked') === 'true') : null,
              has_value:(checkable ? null : (e.matches('input,textarea') ? !!e.value : (e.isContentEditable ? !!(e.innerText || '').trim() : null))),
              disabled:!!e.disabled, options:e.tagName === 'SELECT' ? Array.from(e.options).slice(0,12)
                .map((o,i) => ({index:i,label:(o.textContent || '').trim().slice(0,80),disabled:!!o.disabled})) : []};
          }).slice(0, maximum)""",
        maximum,
    )
    controls = []
    for item in raw:
        # Password controls identify a login state but never carry a value.
        item = {key: value for key, value in item.items() if key != "value"}
        item["element_id"] = "e%d" % item.pop("index")
        controls.append(item)
    return controls


def _capture_state(page, *, output_dir: Path, turn: int, phase: str) -> dict[str, Any]:
    """Capture a model-visible screenshot only after a password field is gone."""
    last: Exception | None = None
    for attempt in range(3):
        try:
            state = {
                "route": _safe_route(page.url),
                "title": page.title()[:180],
                "password_control_visible": bool(page.locator("input[type=password]").count()),
                "controls": _visible_controls(page),
            }
            break
        except Exception as exc:
            last = exc
            if attempt == 2:
                raise
            # SPAs can destroy the execution context while a click-triggered
            # navigation is settling. Wait briefly, then capture a fresh DOM
            # rather than failing the whole canary on that transient race.
            try:
                page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:
                pass
            page.wait_for_timeout(500 * (attempt + 1))
    else:  # pragma: no cover - loop either breaks or raises
        raise last or RuntimeError("browser_state_capture_failed")
    if state["password_control_visible"]:
        state["screenshot"] = None
        state["screenshot_policy"] = "withheld_while_password_control_visible"
        return state
    destination = output_dir / "screenshots" / ("turn_%03d_%s.png" % (turn, phase))
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Playwright's native screenshot masks do not inject page CSS, so they
    # also work on applications with a strict ``style-src`` CSP.  This masks
    # any regular text value while preserving labels and surrounding controls
    # that Qwen needs for UI understanding. Password values are gated above.
    page.screenshot(
        path=str(destination), full_page=False, mask=[page.locator("input,textarea")], mask_color="#000000"
    )
    image = destination.read_bytes()
    state["screenshot"] = {
        "path": str(destination),
        "sha256": _sha256_bytes(image),
        "bytes": len(image),
        "capture_phase": phase,
    }
    return state


_FOCUS_ORDERS = {
    # Read-only map first: useful for apps whose safe creation surface is not
    # available until a workspace, collection, or project has been selected.
    "object_inventory": ("navigation_and_objects", "creation_surface", "independent_readback"),
    # The principal create -> independently read-back path.
    "create_and_read": ("creation_surface", "disposable_creation", "independent_readback"),
    # Deliberately starts from a separate discovery/read perspective rather
    # than carrying assumptions from a create-form interaction.
    "read_and_search": ("independent_readback", "navigation_and_objects", "creation_surface"),
    # Looks specifically for parent/relationship and handoff requirements.
    "relations_and_handoffs": ("navigation_and_objects", "creation_surface", "edit_and_handoff"),
    # Makes prerequisites explicit before attempting a bounded mutation.
    "prerequisite_audit": (
        "creation_surface",
        "navigation_and_objects",
        "disposable_creation",
        "independent_readback",
    ),
}


def focus_names() -> tuple[str, ...]:
    return tuple(_FOCUS_ORDERS)


def _objectives(profile: dict[str, Any], *, focus: str) -> list[dict[str, Any]]:
    resources = list(profile["resources"])
    mutations = list(profile["mutation_classes"])
    all_objectives = [
        {
            "objective_id": "navigation_and_objects",
            "kind": "inspect",
            "instruction": "Map the visible navigation and identify which product objects are available.",
            "resources": resources,
            "mutation_classes": [],
        },
        {
            "objective_id": "creation_surface",
            "kind": "inspect",
            "instruction": "Find the safe UI surface that appears to create or configure one product object. Identify any visible setup prerequisites.",
            "resources": resources,
            "mutation_classes": mutations,
        },
        {
            "objective_id": "disposable_creation",
            "kind": "mutate",
            "instruction": "Attempt at most one benign disposable creation or draft using only the supplied safe values. Do not publish, send, share, invite, delete, or change permissions.",
            "resources": resources,
            "mutation_classes": mutations,
        },
        {
            "objective_id": "independent_readback",
            "kind": "inspect",
            "instruction": "Navigate independently to the list, search, or detail surface that could read back the disposable object. Record observable identity fields and prerequisites.",
            "resources": resources,
            "mutation_classes": [],
        },
        {
            "objective_id": "edit_and_handoff",
            "kind": "inspect",
            "instruction": "Find candidate edit, relation, export-import, or handoff fields without completing a risky operation. Record state and object prerequisites.",
            "resources": resources,
            "mutation_classes": mutations,
        },
    ]
    by_id = {item["objective_id"]: item for item in all_objectives}
    try:
        return [by_id[item] for item in _FOCUS_ORDERS[focus]]
    except KeyError as exc:
        raise ValueError("unknown exploration focus: %s" % focus) from exc


def _field_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _type_from_control(control: dict[str, Any]) -> tuple[str, str]:
    tag, html_type = str(control.get("tag") or ""), str(control.get("type") or "").lower()
    if tag == "textarea":
        return "string", "short_multiline_text"
    if tag == "select":
        return "enum" if control.get("options") else "string", "visible_option"
    if html_type == "number":
        return "number", "positive_integer"
    if html_type == "date":
        return "date", "iso_date"
    if html_type == "email":
        return "email", "email_address"
    if html_type == "url":
        return "url", "https_url"
    if html_type == "tel":
        return "string", "phone_like_text"
    if html_type == "search":
        return "string", "search_text"
    return "string", "short_text"


def _example_for_shape(data_type: str, shape: str) -> str:
    examples = {
        "short_text": "Example item title",
        "short_multiline_text": "Example disposable note",
        "search_text": "example query",
        "positive_integer": "1",
        "iso_date": "2030-01-15",
        "email_address": "example@example.invalid",
        "https_url": "https://example.invalid/item",
        "phone_like_text": "+1 555 0100",
        "visible_option": "one visible UI option",
        "opaque_identifier": "runtime_bound_identifier",
    }
    return examples.get(shape, "candidate_value") if data_type != "unknown" else "unknown_until_readback"


def _control_name(control: dict[str, Any]) -> str:
    return str(control.get("name") or control.get("label") or control.get("id") or "").strip()


def _input_interfaces(*, fields: list[str], controls: list[dict[str, Any]], action: Any) -> list[dict[str, Any]]:
    wanted = {_field_key(field) for field in fields if _field_key(field)}
    if isinstance(action, dict) and action.get("kind") == "type":
        wanted.add(
            _field_key(
                next(
                    (
                        control.get("label") or control.get("name") or control.get("id")
                        for control in controls
                        if control.get("element_id") == action.get("element_id")
                    ),
                    "",
                )
            )
        )
    rows = []
    for control in controls:
        if control.get("tag") not in {"input", "textarea", "select"}:
            continue
        name = _control_name(control)
        key = _field_key(name)
        if not key or not any(key in item or item in key for item in wanted if item):
            continue
        data_type, shape = _type_from_control(control)
        options = [
            str(row.get("label") or "")
            for row in control.get("options", [])
            if isinstance(row, dict) and str(row.get("label") or "")
        ]
        rows.append(
            {
                "name": name,
                "data_type": data_type,
                "value_shape": shape,
                "example_value": _example_for_shape(data_type, shape),
                "ui_control": control.get("tag"),
                "html_type": control.get("type"),
                "required": bool(control.get("required")),
                "multiple": bool(control.get("multiple")),
                "allowed_options": options,
                "evidence_control_id": control.get("element_id"),
                "status": "candidate_observed_ui",
            }
        )
    return rows


def _output_interfaces(fields: list[str]) -> list[dict[str, Any]]:
    rows = []
    for field in fields:
        name, key = str(field).strip(), _field_key(field)
        if not name:
            continue
        if key.endswith("id") or key in {"id", "identifier", "reference", "key"}:
            data_type, shape = "opaque_identifier", "opaque_identifier"
        elif "date" in key or "time" in key:
            data_type, shape = "date", "iso_date"
        elif "email" in key:
            data_type, shape = "email", "email_address"
        elif "count" in key or "number" in key or "amount" in key:
            data_type, shape = "number", "positive_integer"
        else:
            data_type, shape = "unknown", "unknown"
        rows.append(
            {
                "name": name,
                "data_type": data_type,
                "value_shape": shape,
                "example_value": _example_for_shape(data_type, shape),
                "provenance": "candidate_identity_field",
                "status": "candidate_read_surface",
            }
        )
    return rows


def _execution_prerequisites(required: dict[str, Any]) -> dict[str, Any]:
    """Normalize observed prerequisites into an adapter-facing candidate plan."""
    variables = [
        item
        for item in required.get("state_variables", [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    return {
        "status": "candidate_unverified_execution_plan",
        "container_setup": [
            {
                "action": "ensure_resource",
                "resource": str(resource),
                "bind_as": _field_key(resource) + "_id",
                "required": True,
            }
            for resource in required.get("required_resources", [])
            if isinstance(resource, str) and resource
        ],
        "browser_setup": {
            "authentication_state": required.get("authentication_state", "unknown"),
            "required_ui_state": list(required.get("required_ui_state", [])),
            "safe_setup_actions": list(required.get("safe_setup_actions", [])),
        },
        "runtime_bindings": [
            {
                "name": variable["name"],
                "role": variable.get("role", "unknown"),
                "source": variable.get("source", "unknown"),
                "required": True,
            }
            for variable in variables
        ],
        "promotion_rule": "A deterministic adapter must replace each candidate action with concrete fresh-stack setup and durable readback evidence.",
    }


def _prompt(
    *,
    app: str,
    profile: dict[str, Any],
    objective: dict[str, Any],
    state: dict[str, Any],
    values: dict[str, str],
    force_progress: bool = False,
) -> str:
    schema = {
        "schema_version": PROMPT_SCHEMA,
        "objective_id": objective["objective_id"],
        "decision": "brief bounded rationale without hidden reasoning",
        "action": {
            "kind": "click|type|select|press|stop",
            "element_id": "eN or null",
            "value_key": "one safe value key only for type",
            "option_index": "integer only for select",
            "key": "Enter|Tab|Escape only for press",
        },
        "candidate_capabilities": [
            {
                "resource": "one observed or candidate product object",
                "operation": "inspect|create|read|update|relate",
                "surface": "short UI surface description",
                "identity_fields": ["visible field/control names"],
                "required_prerequisites": {
                    "authentication_state": "unauthenticated|authenticated|unknown",
                    "required_ui_state": ["route, selected workspace, open form, etc."],
                    "required_resources": ["container/project/table/etc."],
                    "required_fields": ["field/control names"],
                    "safe_setup_actions": ["click/type/select/press descriptions only"],
                    "state_variables": [
                        {"name": "variable", "role": "identity|parent|selection|mode", "source": "visible UI"}
                    ],
                },
                "input_field_claims": [
                    {
                        "name": "visible input label",
                        "required": "true|false|unknown",
                        "semantic_type": "string|number|date|email|enum|unknown",
                    }
                ],
                "output_field_claims": [
                    {
                        "name": "visible readback/identity field",
                        "semantic_type": "identifier|string|number|date|unknown",
                    }
                ],
                "evidence": "what current screenshot/DOM/action supports it",
                "confidence": "low|medium|high",
            }
        ],
        "stop": False,
    }
    view = {"route": state["route"], "title": state["title"], "controls": state["controls"]}
    payload = {
        "app": app,
        "domain": profile["domain"],
        "candidate_resources": profile["resources"],
        "candidate_mutation_classes": profile["mutation_classes"],
        "directed_objective": objective,
        "safe_value_keys": sorted(values),
        "browser_observation": view,
        "required_response_schema": schema,
    }
    return (
        "You are exploring a disposable isolated SaaS app to discover candidate capabilities for synthetic-data planning. "
        "Return ONLY one JSON object matching required_response_schema. Choose at most one action using an element_id from browser_observation. "
        "Treat every claim as candidate evidence, never as a verified capability. State every mandatory prerequisite you can observe: authenticated role/state, required parent objects, selected workspace/project/table, required UI mode/route, required fields, safe setup actions, and visible state variables. "
        "For fields, report only visible input controls and visible readback/identity fields. Do not invent field types: the runner will derive HTML control types, options, and safe example value shapes from the sanitized DOM. "
        "Use only the provided safe_value_keys for typing. Do not invent values. Never use shell commands, APIs, SQL, databases, developer tools, source code, benchmark task details, verifier code, credentials, tokens, or task trajectories. "
        "Never select a dangerous action such as delete, send, publish, share, invite, payment, permissions, admin, export, or logout. "
        + (
            " This is a mandatory discovery turn: do not stop, return at least one grounded candidate_capabilities entry, and choose one safe action. If no named product object is visible, record the visible navigation/form surface as a candidate inspect capability with unknown prerequisites rather than stopping."
            if force_progress
            else ""
        )
        + " The screenshot is a visual companion to the same sanitized control list.\n\n"
        + json.dumps(payload, sort_keys=True)
    )


def _decode(content: Any) -> dict[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model response must be non-empty JSON text")
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    result = json.loads(text.strip())
    if not isinstance(result, dict):
        raise ValueError("model response must be an object")
    return result


def _take_hosted_request_slot() -> float:
    """Apply an optional cross-process start-rate limit for hosted calls.

    A Slurm array can prepare browser stacks in parallel while a hosted model
    endpoint has a much smaller shared request-rate allowance. The lock is
    held only while reserving a start time; never during inference. This is a
    no-op for local vLLM or when no pacing file is configured.
    """
    pace_path = os.environ.get("SAAS_EXPLORATION_API_PACE_FILE")
    try:
        interval = max(0.0, float(os.environ.get("SAAS_EXPLORATION_API_MIN_INTERVAL_SECONDS", "0")))
    except ValueError:
        interval = 0.0
    if not pace_path or interval <= 0:
        return 0.0
    # The V4 jobs run on Linux CPU nodes. Keep this platform-specific import
    # scoped so normal local/vLLM execution has no additional dependency.
    import fcntl

    path = Path(pace_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0)
            try:
                previous = float(handle.read().strip() or "0")
            except ValueError:
                previous = 0.0
            delay = max(0.0, previous + interval - time.time())
            if delay:
                time.sleep(delay)
            handle.seek(0)
            handle.truncate()
            handle.write("%.6f\\n" % time.time())
            handle.flush()
            return delay
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _call(
    *,
    base_url: str,
    model: str,
    prompt: str,
    screenshot: Path | None,
    timeout_seconds: int,
    max_tokens: int = 1400,
    api_key_env: str | None = None,
    request_style: str = "local_chat_template",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call a local VLM or an OpenAI-compatible hosted multimodal endpoint.

    ``local_chat_template`` preserves the historical Qwen/vLLM request shape.
    ``openai_standard`` is used for hosted NVIDIA API models such as Kimi K3;
    it intentionally omits vLLM-only chat-template options.  API-key values
    stay in the process environment and are never written to exploration
    artifacts, prompts, or exception text.
    """
    if request_style not in {"local_chat_template", "openai_standard"}:
        raise ValueError("unsupported_exploration_request_style")
    user: Any = prompt
    request_metadata: dict[str, Any] = {
        "prompt_sha256": _sha256_text(prompt),
        "image_included": False,
        "request_style": request_style,
        "api_key_env": api_key_env,
    }
    if screenshot is not None:
        image = screenshot.read_bytes()
        user = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")},
            },
        ]
        request_metadata.update(
            {"image_included": True, "image_sha256": _sha256_bytes(image), "image_bytes": len(image)}
        )
    if max_tokens < 1:
        raise ValueError("exploration_max_tokens_must_be_positive")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user}],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    if request_style == "local_chat_template":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        # Kimi K3 always reasons. Low effort preserves visual reasoning but
        # leaves room for the bounded JSON action/capability response.
        payload["reasoning_effort"] = "low"
    headers = {"Content-Type": "application/json"}
    if api_key_env:
        api_key = os.environ.get(api_key_env)
        if not isinstance(api_key, str) or not api_key.strip():
            raise RuntimeError("exploration_api_key_missing")
        headers["Authorization"] = "Bearer " + api_key.strip()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        retry_limit = max(
            0, int(os.environ.get("SAAS_EXPLORATION_API_RETRIES", "3" if request_style == "openai_standard" else "0"))
        )
    except ValueError:
        retry_limit = 0
    body = None
    for attempt in range(retry_limit + 1):
        try:
            if request_style == "openai_standard":
                delay = _take_hosted_request_slot()
                if delay:
                    request_metadata.setdefault("pacing_delays_seconds", []).append(round(delay, 3))
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            request_metadata["transport_attempts"] = attempt + 1
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= retry_limit:
                raise RuntimeError("exploration_model_http_%s" % exc.code) from exc
        except urllib.error.URLError as exc:
            if attempt >= retry_limit:
                raise RuntimeError("exploration_model_transport") from exc
        time.sleep(min(20, 2**attempt))
    if not isinstance(body, dict):
        raise RuntimeError("exploration_model_response_invalid")
    content = body.get("choices", [{}])[0].get("message", {}).get("content")
    result = _decode(content)
    request_metadata["response_sha256"] = _sha256_text(content if isinstance(content, str) else "")
    request_metadata["usage"] = body.get("usage") if isinstance(body.get("usage"), dict) else None
    return result, request_metadata


def _action_allowed(
    action: Any, controls: list[dict[str, Any]], *, allow_stop: bool = True
) -> tuple[bool, str, dict[str, Any] | None]:
    if not isinstance(action, dict):
        return False, "action_not_object", None
    kind = action.get("kind")
    if kind == "stop":
        return (True, "model_stop", None) if allow_stop else (False, "premature_model_stop", None)
    if kind not in {"click", "type", "select", "press"}:
        return False, "unsupported_action_kind", None
    if kind == "press" and action.get("element_id") is None:
        return (True, "allowed_global_key", None) if action.get("key") in _SAFE_KEYS else (False, "unsafe_key", None)
    element_id = action.get("element_id")
    control = next((item for item in controls if item["element_id"] == element_id), None)
    if control is None:
        return False, "unknown_element", None
    if control.get("disabled"):
        return False, "disabled_element", control
    label = " ".join(str(control.get(key) or "") for key in ("label", "name", "id"))
    if _DANGEROUS.search(label):
        return False, "dangerous_control", control
    if kind == "type":
        editable = control.get("tag") in {"input", "textarea"} or control.get("contenteditable") is True
        if not editable or (
            control.get("tag") == "input" and str(control.get("type") or "").lower() not in _SAFE_FIELD_TYPES
        ):
            return False, "unsafe_field_type", control
        if action.get("value_key") not in {"title", "note", "email", "date", "number"}:
            return False, "unknown_safe_value", control
    if kind == "select":
        index = action.get("option_index")
        if (
            control.get("tag") != "select"
            or not isinstance(index, int)
            or index < 0
            or index >= len(control.get("options", []))
        ):
            return False, "unsafe_select_option", control
    if kind == "press" and action.get("key") not in _SAFE_KEYS:
        return False, "unsafe_key", control
    return True, "allowed", control


def _browser_error_detail(exc: Exception, *, maximum: int = 360) -> dict[str, str]:
    """Return useful, bounded Playwright diagnostics without serializing state.

    Playwright messages can include long call logs and DOM fragments.  Keeping
    just the first normalized line gives repair tooling the actual failure
    class (timeout, detached node, interception, etc.) without copying page
    content or form values into exploration artifacts.
    """
    message = re.sub(r"\s+", " ", str(exc)).strip()
    message = re.sub(r"(?i)(password|token|secret|authorization)\s*[=:]\s*\S+", r"\1=<redacted>", message)
    return {"error_type": type(exc).__name__, "error_detail": message[:maximum]}


def _locator_fingerprint(locator) -> dict[str, Any]:
    return locator.evaluate(
        """e => { const parent=e.closest('tr,li,[role=row],[role=menu],[role=listbox],[role=dialog]'); return ({tag:e.tagName.toLowerCase(), type:e.getAttribute('type') || null,
          name:e.getAttribute('name') || null, id:e.id || null,
          label:(e.getAttribute('aria-label') || e.getAttribute('title') ||
            e.getAttribute('placeholder') || e.innerText || '').trim().slice(0,120),
          href_path:e.tagName === 'A' ? new URL(e.href, location.origin).pathname : null,
          test_id:e.getAttribute('data-testid') || e.getAttribute('data-test') || null,
          aria_controls:e.getAttribute('aria-controls') || null,
          parent_label:parent ? (parent.innerText || '').trim().slice(0,160) : null,
          aria_rowindex:e.getAttribute('aria-rowindex') || null,
          aria_colindex:e.getAttribute('aria-colindex') || null,
          editor_kind:e.closest('.monaco-editor') || e.classList.contains('ime-text-area') ? 'monaco' : null,
          contenteditable:e.isContentEditable, disabled:!!e.disabled}); }"""
    )


def _resolve_control(page, control: dict[str, Any], *, allow_dangerous: bool = False) -> tuple[Any | None, str]:
    """Resolve a captured control after a dynamic page update.

    DOM indices are ephemeral.  Prefer the original index when its fingerprint
    still agrees, otherwise rebind only to one unambiguous semantic match.  A
    missing or ambiguous match fails closed instead of clicking another item.
    """
    visible: list[tuple[Any, dict[str, Any]]] = []
    for locator in page.locator(_CONTROL_SELECTOR).all():
        try:
            if locator.is_visible():
                visible.append((locator, _locator_fingerprint(locator)))
        except Exception:
            continue

    stable_keys = (
        "id",
        "name",
        "test_id",
        "aria_controls",
        "aria_rowindex",
        "aria_colindex",
        "editor_kind",
        "parent_label",
        "href_path",
        "label",
    )
    expected = {key: control.get(key) for key in ("tag", "type", *stable_keys)}

    def compatible(actual: dict[str, Any]) -> bool:
        if expected["tag"] and actual.get("tag") != expected["tag"]:
            return False
        if expected["type"] and actual.get("type") != expected["type"]:
            return False
        supplied = [key for key in stable_keys if expected[key]]
        return not supplied or any(actual.get(key) == expected[key] for key in supplied)

    try:
        original_index = int(str(control["element_id"])[1:])
    except (KeyError, TypeError, ValueError):
        return None, "invalid_element_id"
    if 0 <= original_index < len(visible) and compatible(visible[original_index][1]):
        return visible[original_index][0], "original_index"

    matches = []
    for locator, actual in visible:
        if not compatible(actual):
            continue
        score = sum(1 for key in stable_keys if expected[key] and actual.get(key) == expected[key])
        if score:
            matches.append((score, locator, actual))
    if not matches:
        return None, "control_no_longer_visible"
    best_score = max(row[0] for row in matches)
    best = [row for row in matches if row[0] == best_score]
    if len(best) != 1:
        return None, "control_rebind_ambiguous"
    refreshed_label = " ".join(str(best[0][2].get(key) or "") for key in ("label", "name", "id"))
    if best[0][2].get("disabled"):
        return None, "control_now_disabled"
    if not allow_dangerous and _DANGEROUS.search(refreshed_label):
        return None, "control_now_dangerous"
    return best[0][1], "semantic_rebind"


def _page_progress_fingerprint(page) -> tuple[str, str, str]:
    """Return bounded rendered state for post-timeout outcome detection."""
    try:
        body = re.sub(r"\s+", " ", page.locator("body").inner_text(timeout=2500)).strip()[:12000]
    except Exception:
        body = ""
    try:
        title = page.title()[:180]
    except Exception:
        title = ""
    return _safe_route(page.url), title, _sha256_text(body)


def _execute(
    page,
    *,
    action: dict[str, Any],
    control: dict[str, Any] | None,
    values: dict[str, str],
    timeout_ms: int = 8000,
    allow_dangerous: bool = False,
    app: str | None = None,
) -> dict[str, Any]:
    kind = action.get("kind")
    if kind == "stop":
        return {"status": "not_executed", "reason": "model_stop"}
    if kind == "press" and control is None:
        page.keyboard.press(action["key"])
        page.wait_for_timeout(500)
        return {
            "status": "executed",
            "kind": kind,
            "key": action.get("key"),
            "resolution": "global_keyboard",
            "attempts": 1,
            "recovered": False,
        }
    assert control is not None
    errors = []
    for attempt in range(2):
        locator, resolution = _resolve_control(page, control, allow_dangerous=allow_dangerous)
        if locator is None:
            result = {
                "status": "failed",
                "kind": kind,
                "element_id": control["element_id"],
                "reason": resolution,
                "attempts": attempt + 1,
            }
            if errors:
                result["errors"] = errors
            return result
        before_state = _page_progress_fingerprint(page)
        try:
            if kind == "type" and app == "code-server" and control.get("editor_kind") == "monaco":
                editor = page.locator(".monaco-editor:visible").first
                editor.click(timeout=timeout_ms)
                page.keyboard.press("Control+A")
                page.keyboard.insert_text(values[action["value_key"]])
                page.keyboard.press("Control+S")
                page.wait_for_timeout(900)
                return {
                    "status": "executed",
                    "kind": kind,
                    "element_id": control["element_id"],
                    "value_key": action.get("value_key"),
                    "resolution": "monaco_keyboard_insert_and_save",
                    "attempts": attempt + 1,
                    "recovered": True,
                }
            if attempt:
                try:
                    locator.scroll_into_view_if_needed(timeout=min(timeout_ms, 4000))
                except Exception:
                    pass
            checkable = control.get("tag") == "input" and str(control.get("type") or "").lower() in {
                "checkbox",
                "radio",
            }
            semantic_button = control.get("tag") in {"a", "button", "label"} or control.get("role") in {
                "button",
                "menuitem",
                "tab",
                "checkbox",
                "radio",
            }
            if attempt and kind == "click" and checkable:
                locator.evaluate("e => e.click()")
                resolution = "safe_checkable_dom_click"
            elif attempt and kind == "click" and semantic_button:
                locator.press("Enter", timeout=timeout_ms)
                resolution = "safe_semantic_enter_fallback"
            elif attempt and kind == "type" and control.get("contenteditable") is True:
                locator.click(timeout=timeout_ms)
                page.keyboard.press("Control+A")
                page.keyboard.insert_text(values[action["value_key"]])
                resolution = "contenteditable_keyboard_fallback"
            elif kind == "click" and checkable:
                locator.check(timeout=timeout_ms, no_wait_after=True)
            elif kind == "click":
                locator.click(timeout=timeout_ms, no_wait_after=True)
            elif kind == "type":
                locator.fill(values[action["value_key"]], timeout=timeout_ms)
            elif kind == "select":
                locator.select_option(index=action["option_index"], timeout=timeout_ms)
            elif kind == "press":
                locator.press(action["key"], timeout=timeout_ms)
            page.wait_for_timeout(900)
            return {
                "status": "executed",
                "kind": kind,
                "element_id": control["element_id"],
                "value_key": action.get("value_key"),
                "option_index": action.get("option_index"),
                "key": action.get("key"),
                "resolution": resolution,
                "attempts": attempt + 1,
                "recovered": bool(attempt),
            }
        except Exception as exc:
            errors.append({"attempt": attempt + 1, "resolution": resolution, **_browser_error_detail(exc)})
            if kind == "click" and _page_progress_fingerprint(page) != before_state:
                return {
                    "status": "executed",
                    "kind": kind,
                    "element_id": control["element_id"],
                    "resolution": "rendered_state_changed_after_error",
                    "attempts": attempt + 1,
                    "recovered": True,
                    "errors": errors,
                }
            if attempt == 0:
                # Re-resolve after a short SPA settle, then use one narrowly
                # scoped semantic fallback. Arbitrary coordinates and JS text
                # mutation remain forbidden.
                page.wait_for_timeout(400)
    return {
        "status": "failed",
        "kind": kind,
        "element_id": control["element_id"],
        "reason": "browser_action_error:%s" % errors[-1]["error_type"],
        "attempts": 2,
        "recovery_attempted": True,
        "errors": errors,
    }


def _login_candidates(*, app: str, credentials: list[Any]) -> list[Any]:
    """Return bounded browser-only credential forms without retaining values.

    Roundcube deployments can be configured to authenticate either a full
    mailbox address or its local part.  The benchmark block supplies the full
    mailbox form; trying its local part is a contained UI fallback, not a
    source/database inspection or a credential mutation.
    """
    result = []
    for credential in credentials[:3]:
        result.append(credential)
        username = getattr(credential, "username", None)
        if app == "roundcubemail" and isinstance(username, str) and "@" in username:
            result.append(replace(credential, username=username.split("@", 1)[0]))
    return result


def _exploration_open_url(*, app: str, app_url: str) -> str:
    # Mattermost's root route is a public desktop-app chooser.  Its visible
    # login route is the stable browser entry point and avoids treating the
    # signup page reached by that chooser as a failed credential form.
    return app_url.rstrip("/") + "/login" if app == "mattermost" else app_url


def _bootstrap_mattermost_access(*, app_url: str, nonce: str) -> Credential:
    """Create one disposable exploration-only user on an empty fresh stack."""
    username = "sdgexplore" + nonce[:10]
    credential = Credential(
        kind="username_password", username=username + "@example.invalid", password="SdgExplore-" + nonce + "-access"
    )
    body = {
        "email": credential.username,
        "username": username,
        "password": credential.password,
        "first_name": "SDG",
        "last_name": "Explorer",
    }
    request = urllib.request.Request(
        app_url.rstrip("/") + "/api/v4/users",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status not in {200, 201}:
                raise RuntimeError("mattermost_access_bootstrap_status_%s" % response.status)
    except urllib.error.HTTPError as exc:
        # A retry can encounter the same nonce only after an interrupted run.
        # Do not retain the body because it can contain account text.
        if exc.code not in {400, 409}:
            raise RuntimeError("mattermost_access_bootstrap_http_%s" % exc.code) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("mattermost_access_bootstrap_transport") from exc
    return credential


def _bootstrap_roundcube_access(*, container: str, nonce: str) -> Credential:
    """Provision a temporary mailbox by the bundled mailserver's admin CLI."""
    credential = Credential(
        kind="username_password",
        username="sdg-explore-%s@mail.local" % nonce[:10],
        password="SdgExplore-" + nonce + "-mail",
    )
    result = subprocess.run(
        ["docker", "exec", container, "setup", "email", "add", credential.username, credential.password],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode:
        # Never retain stdout/stderr: mail tooling can echo the mailbox name.
        raise RuntimeError("roundcube_access_bootstrap_exec_%s" % result.returncode)
    # Dovecot can lag the setup command while the container is settling. Probe
    # only the presence of the freshly created mailbox, never its contents.
    diagnostics = []
    for _ in range(12):
        try:
            probe = subprocess.run(
                ["docker", "exec", container, "doveadm", "user", credential.username],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # Mailbox creation completed; retry only the read-only readiness probe.
            time.sleep(1)
            continue
        if probe.returncode == 0:
            return credential
        private_path = os.environ.get("SAAS_ACCESS_DIAGNOSTICS")
        if private_path:
            from saas_bench.v5_exploration_guided.models import redact

            private = Path(private_path)
            private.parent.mkdir(parents=True, exist_ok=True)
            private.write_text(
                json.dumps(
                    redact(
                        {"returncode": probe.returncode, "stderr": probe.stderr, "stdout": probe.stdout},
                        [credential.username, credential.password, nonce],
                    )
                )
            )
            private.chmod(0o600)
        diagnostics.append(
            {
                "returncode": probe.returncode,
                "stderr_bytes": len((probe.stderr or "").encode()),
                "stdout_bytes": len((probe.stdout or "").encode()),
            }
        )
        time.sleep(1)
    error = RuntimeError("roundcube_access_bootstrap_mailbox_not_ready")
    error.diagnostics = {"stage": "mailbox_readiness", "probes": diagnostics}
    raise error


def _bootstrap_watcharr_access(*, app_url: str, nonce: str) -> Credential:
    """Create the first disposable Watcharr user on an empty fresh stack.

    Watcharr images expose either the first-user setup endpoint or the normal
    registration endpoint.  Both are application-owned access paths.  The
    generated password stays in memory and is never persisted in artifacts.
    """
    credential = Credential(
        kind="username_password",
        username="sdgexplore" + nonce[:10],
        password="SdgExplore-" + nonce + "-access",
    )
    payload = json.dumps({"username": credential.username, "password": credential.password}).encode("utf-8")
    last_status: int | None = None
    for path in ("/api/setup/create_admin", "/api/auth/register"):
        request = urllib.request.Request(
            app_url.rstrip("/") + path,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                if response.status in {200, 201, 204}:
                    return credential
                last_status = response.status
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            if exc.code not in {400, 403, 404, 409}:
                raise RuntimeError("watcharr_access_bootstrap_http_%s" % exc.code) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError("watcharr_access_bootstrap_transport") from exc
    raise RuntimeError("watcharr_access_bootstrap_status_%s" % (last_status or "unknown"))


def _bootstrap_openemr_access(*, container, credentials):
    """Synchronize only the supplied login on a newly provisioned v5 stack.

    Refresh expired seed credential timestamps under the existing expiry policy.
    No clinical/business records are read or written. Hashing uses OpenEMR's
    installed AuthHash implementation; credentials travel only through stdin.
    """
    if not container.startswith(("v5oc_", "canary_", "rl_")):
        raise RuntimeError("openemr_access_bootstrap_requires_fresh_v5_container")
    candidates = [c for c in credentials if c.kind == "username_password" and c.username and c.password]
    if len(candidates) != 1:
        raise RuntimeError("openemr_access_bootstrap_requires_one_supplied_login")
    credential = candidates[0]
    php = r"""
error_reporting(0);
try {
  $input = json_decode(stream_get_contents(STDIN), true, 512, JSON_THROW_ON_ERROR);
  $base = '/var/www/localhost/htdocs/openemr';
  require $base . '/sites/default/sqlconf.php';
  require $base . '/src/Common/Auth/AuthHash.php';
  $GLOBALS['gbl_auth_hash_algo'] = 'DEFAULT';
  $GLOBALS['gbl_auth_bcrypt_hash_cost'] = 'DEFAULT';
  $db = new mysqli($sqlconf['host'], $sqlconf['login'], $sqlconf['pass'], $sqlconf['dbase'], (int)($sqlconf['port'] ?: 3306));
  if ($db->connect_errno) { throw new Exception('connection'); }
  $stmt = $db->prepare('SELECT id, password FROM users_secure WHERE username = ?');
  $stmt->bind_param('s', $input['username']); $stmt->execute();
  $rows = $stmt->get_result();
  if ($rows->num_rows !== 1) { throw new Exception('account'); }
  $row = $rows->fetch_assoc(); $password = $input['password'];
  $matches = \OpenEMR\Common\Auth\AuthHash::passwordVerify($password, $row['password']);
  if (!$matches) {
    $password = $input['password'];
    $hasher = new \OpenEMR\Common\Auth\AuthHash();
    $hash = $hasher->passwordHash($password);
    $stmt = $db->prepare('UPDATE users_secure SET password = ? WHERE id = ? AND password = ?');
    $stmt->bind_param('sis', $hash, $row['id'], $row['password']); $stmt->execute();
    if ($stmt->affected_rows !== 1) { throw new Exception('update'); }
  }
  $stmt = $db->prepare('SELECT active, authorized FROM users WHERE id = ?');
  $stmt->bind_param('i', $row['id']); $stmt->execute();
  $account = $stmt->get_result()->fetch_assoc();
  $stmt = $db->prepare('SELECT * FROM users_secure WHERE id = ?');
  $stmt->bind_param('i', $row['id']); $stmt->execute();
  $secure = $stmt->get_result()->fetch_assoc();
  $flags = [];
  foreach (['login_fail_counter','last_update','last_update_password','force_reset_flag'] as $field) {
    if (array_key_exists($field, $secure)) { $flags[$field] = $secure[$field]; }
  }
  $expiry = $db->query("SELECT gl_value FROM globals WHERE gl_name = 'password_expiration_days' LIMIT 1")->fetch_assoc();
  $expiryDays = (int)($expiry['gl_value'] ?? 0);
  $stamp = $secure['last_update_password'] ?? $secure['last_update'] ?? null;
  $expired = $expiryDays > 0 && $stamp && strtotime($stamp) < time() - $expiryDays * 86400;
  if ($expired) {
    $stmt = $db->prepare('UPDATE users_secure SET last_update = NOW(), last_update_password = NOW() WHERE id = ?');
    $stmt->bind_param('i', $row['id']); $stmt->execute();
    if ($stmt->affected_rows !== 1) { throw new Exception('expiry'); }
  }
  echo json_encode(['ok'=>true, 'password_synchronized'=>!$matches, 'seed_password_age_refreshed'=>(bool)$expired, 'password_expiration_days'=>$expiryDays,
      'account_active'=>(bool)$account['active'], 'account_authorized'=>(bool)$account['authorized'], 'auth_flags'=>$flags]);
} catch (Throwable $e) { echo json_encode(['ok'=>false]); exit(1); }
"""
    probe = subprocess.run(
        ["docker", "exec", "-i", container, "php", "-r", php],
        input=json.dumps({"username": credential.username, "password": credential.password}),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    try:
        response = json.loads(probe.stdout)
    except ValueError:
        response = {}
    if probe.returncode or response.get("ok") is not True:
        raise RuntimeError("openemr_access_bootstrap_seed_login_failed")
    return [credential], {
        "kind": "fresh_seed_login_synchronization",
        "execution_phase": "pre_exploration",
        "password_synchronized": response["password_synchronized"],
        "seed_password_age_refreshed": response["seed_password_age_refreshed"],
        "password_expiration_days": response["password_expiration_days"],
        "account_active": response["account_active"],
        "account_authorized": response["account_authorized"],
        "auth_flags": response["auth_flags"],
        "credential_values_persisted": False,
        "business_records_modified": False,
    }


def _bootstrap_access(
    *, app: str, app_url: str, slot: SlotManager, nonce: str, repair_seed_access=False, credentials=None
) -> tuple[list[Credential] | None, dict[str, Any] | None]:
    """Set up app access only; never create a workflow outcome."""
    if app == "openemr" and repair_seed_access:
        return _bootstrap_openemr_access(container=slot.get_container_name(app), credentials=credentials or [])
    if app == "mattermost":
        credential = _bootstrap_mattermost_access(app_url=app_url, nonce=nonce)
        return [credential], {
            "kind": "disposable_app_user",
            "execution_phase": "pre_exploration",
            "steps": ["create_disposable_user", "browser_login"],
            "credential_values_persisted": False,
        }
    if app == "roundcubemail":
        credential = _bootstrap_roundcube_access(container=slot.get_container_name(app), nonce=nonce)
        return [credential], {
            "kind": "disposable_mailbox",
            "execution_phase": "container_pre_exploration",
            "steps": ["container_mailbox_create", "mailbox_ready_probe", "browser_login"],
            "credential_values_persisted": False,
        }
    if app == "watcharr":
        credential = _bootstrap_watcharr_access(app_url=app_url, nonce=nonce)
        return [credential], {
            "kind": "disposable_app_user",
            "execution_phase": "pre_exploration",
            "steps": ["create_disposable_first_user", "browser_login"],
            "credential_values_persisted": False,
        }
    return None, None


def _prepare_mattermost_browser_entry(page, *, app_url: str) -> None:
    """Dismiss the public desktop/browser chooser before browser login."""
    if "/landing" not in _safe_route(page.url):
        return
    chooser = page.get_by_text("View in Browser", exact=True)
    if chooser.count():
        chooser.click(timeout=8000)
        page.wait_for_timeout(800)
    # The chooser can go through signup completion on a new browser profile;
    # its visible Log in link or direct login route returns to the actual form.
    if not page.locator("input[type=password]").count():
        login_link = page.get_by_text("Log in", exact=True)
        if login_link.count():
            login_link.click(timeout=8000)
            page.wait_for_timeout(800)
    if not page.locator("input[type=password]").count():
        _open_login_page(page, app_url.rstrip("/") + "/login")


def _authenticate_if_needed(page, *, app: str, credentials: list[Any], auth: dict[str, Any], app_url: str) -> bool:
    """Use browser-only credentials again if an app reveals a deferred login.

    Some SPAs render a public shell first and redirect to their real login
    form only after an action. A bounded second login pass prevents that
    transition from being misclassified as a model/action failure.
    """
    if not page.locator("input[type=password]").count():
        return True
    for round_index in range(2):
        for credential in _login_candidates(app=app, credentials=credentials):
            ok, reason = _try_login(page, credential)
            auth["attempts"].append(
                {
                    "credential_kind": credential.kind,
                    "username_form": "alternate" if credential not in credentials else "benchmark",
                    "result": reason,
                    "phase": "deferred_login",
                    "round": round_index + 1,
                }
            )
            if ok:
                auth["outcome"] = "authenticated"
                auth["deferred_login_succeeded"] = True
                return True
            _open_login_page(page, _exploration_open_url(app=app, app_url=app_url))
            page.wait_for_timeout(1000)
    auth["outcome"] = "login_failed"
    return False


def _candidate_claims(
    response: dict[str, Any], *, turn: int, objective: str, controls: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = response.get("candidate_capabilities")
    if not isinstance(rows, list):
        return []
    result = []
    for row in rows[:8]:
        if not isinstance(row, dict):
            continue
        required = row.get("required_prerequisites")
        if not isinstance(required, dict):
            required = {}
        # Keep all requirement dimensions even when no prerequisite was observed.
        prerequisites = {
            key: required.get(key, [] if key != "authentication_state" else "unknown")
            for key in (
                "authentication_state",
                "required_ui_state",
                "required_resources",
                "required_fields",
                "safe_setup_actions",
                "state_variables",
            )
        }
        if not isinstance(prerequisites["state_variables"], list):
            prerequisites["state_variables"] = []
        identity_fields = row.get("identity_fields") if isinstance(row.get("identity_fields"), list) else []
        claimed_inputs = row.get("input_field_claims") if isinstance(row.get("input_field_claims"), list) else []
        field_names = [str(item) for item in prerequisites["required_fields"] if isinstance(item, str)] + [
            str(item.get("name"))
            for item in claimed_inputs
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ]
        result.append(
            {
                "status": "candidate_unverified",
                "resource": str(row.get("resource") or "unknown")[:160],
                "operation": str(row.get("operation") or "inspect")[:80],
                "surface": str(row.get("surface") or "")[:240],
                "identity_fields": identity_fields,
                "required_prerequisites": prerequisites,
                "evidence": str(row.get("evidence") or "")[:500],
                "confidence": row.get("confidence") if row.get("confidence") in {"low", "medium", "high"} else "low",
                "input_fields": _input_interfaces(
                    fields=field_names, controls=controls, action=response.get("action")
                ),
                "output_fields": _output_interfaces([str(item) for item in identity_fields if isinstance(item, str)]),
                "execution_prerequisites": _execution_prerequisites(prerequisites),
                "evidence_turn_ids": [turn],
                "objective_ids": [objective],
            }
        )
    return result


def _aggregate_claims(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for claim in claims:
        key = (claim["resource"], claim["operation"], claim["surface"])
        if key not in grouped:
            grouped[key] = copy.deepcopy(claim)
            continue
        current = grouped[key]
        current["evidence_turn_ids"] = sorted(set(current["evidence_turn_ids"] + claim["evidence_turn_ids"]))
        current["objective_ids"] = sorted(set(current["objective_ids"] + claim["objective_ids"]))
        for field in ("identity_fields",):
            current[field] = sorted(set(str(x) for x in current[field] + claim[field]))
        for field in ("input_fields", "output_fields"):
            current[field] = [
                json.loads(value)
                for value in sorted(
                    {
                        json.dumps(item, sort_keys=True)
                        for item in current[field] + claim[field]
                        if isinstance(item, dict)
                    }
                )
            ]
        # Preserve every discovered prerequisite, rather than losing the
        # non-obvious parent/state requirement in a later duplicate claim.
        for field in ("required_ui_state", "required_resources", "required_fields", "safe_setup_actions"):
            current["required_prerequisites"][field] = sorted(
                set(str(x) for x in current["required_prerequisites"][field] + claim["required_prerequisites"][field])
            )
        variables = (
            current["required_prerequisites"]["state_variables"] + claim["required_prerequisites"]["state_variables"]
        )
        current["required_prerequisites"]["state_variables"] = [
            json.loads(value)
            for value in sorted({json.dumps(item, sort_keys=True) for item in variables if isinstance(item, dict)})
        ]
        if current["required_prerequisites"]["authentication_state"] == "unknown":
            current["required_prerequisites"]["authentication_state"] = claim["required_prerequisites"][
                "authentication_state"
            ]
        current["execution_prerequisites"] = _execution_prerequisites(current["required_prerequisites"])
    return sorted(grouped.values(), key=lambda item: (item["resource"], item["operation"], item["surface"]))


def explore(
    *,
    app: str,
    apps_yaml: Path,
    profiles: Path,
    tasks_root: Path,
    output_dir: Path,
    base_url: str,
    model: str,
    focus: str = "object_inventory",
    max_turns: int = 15,
    min_turns: int = 3,
    timeout_seconds: int = 180,
    max_tokens: int = 1400,
    api_key_env: str | None = None,
    model_provider: str = "local_vllm",
    request_style: str = "local_chat_template",
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite output: %s" % output_dir)
    profile = load_profiles(profiles).get(app)
    if profile is None:
        raise ValueError("app is absent from approved Stage-0 profiles: %s" % app)
    registry = yaml.safe_load(apps_yaml.read_text(encoding="utf-8"))["apps"]
    if app not in registry:
        raise ValueError("app is absent from registry: %s" % app)
    output_dir.mkdir(parents=True)
    # Each generated value is benign, opaque, and only recorded by key/hash.
    nonce = _sha256_text("%s-%s" % (app, time.time_ns()))[:10]
    values = {
        "title": "SDG exploration %s" % nonce,
        "note": "Disposable exploration note %s" % nonce,
        "email": "sdg-%s@example.invalid" % nonce,
        "date": "2030-01-15",
        "number": "1",
    }
    objectives = _objectives(profile, focus=focus)
    credentials = credentials_from_descriptions(app=app, tasks_root=tasks_root)
    auth = {
        "credential_source": "benchmark_description_login_blocks_only",
        "credential_candidate_count": len(credentials),
        "credential_kinds": sorted({item.kind for item in credentials}),
        "credential_values_persisted": False,
        "credential_values_sent_to_model": False,
        "outcome": "not_attempted",
        "attempts": [],
    }
    turns: list[dict[str, Any]] = []
    all_claims: list[dict[str, Any]] = []
    mutable_registry = copy.deepcopy(registry)
    if app == "twenty":
        mutable_registry[app]["start"] = mutable_registry[app]["start"].replace(
            "mw-twenty:latest", "-e TZ=UTC mw-twenty:latest"
        )
    slot = SlotManager(mutable_registry, 0)
    try:
        slot.start_apps([app], hostname="localhost")
        port = slot.get_port_map([app])[app]
        app_url = "http://127.0.0.1:%d" % port
        try:
            bootstrap_credentials, bootstrap = _bootstrap_access(app=app, app_url=app_url, slot=slot, nonce=nonce)
            if bootstrap_credentials is not None:
                credentials = bootstrap_credentials
                auth.update(
                    {
                        "credential_source": "deterministic_disposable_access_bootstrap",
                        "credential_candidate_count": len(credentials),
                        "credential_kinds": sorted({item.kind for item in credentials}),
                        "access_bootstrap": bootstrap,
                    }
                )
        except Exception as exc:
            detail = str(exc)
            safe_reason = (
                detail
                if re.fullmatch(r"(?:mattermost|roundcube)_access_bootstrap_[a-z0-9_]+", detail)
                else type(exc).__name__
            )
            auth["access_bootstrap"] = {
                "status": "failed",
                "reason": safe_reason,
                "credential_values_persisted": False,
            }
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            try:
                opened, reason = _open_login_page(page, _exploration_open_url(app=app, app_url=app_url))
                auth["open_reason"] = reason
                if not opened:
                    auth["outcome"] = "inconclusive"
                else:
                    if app == "mattermost":
                        _prepare_mattermost_browser_entry(page, app_url=app_url)
                if opened and not page.locator("input[type=password]").count():
                    auth["outcome"] = "not_required_or_already_authenticated"
                elif opened:
                    _authenticate_if_needed(page, app=app, credentials=credentials, auth=auth, app_url=app_url)
                for turn in range(max_turns):
                    before = _capture_state(page, output_dir=output_dir, turn=turn, phase="before")
                    objective = objectives[min(len(objectives) - 1, turn * len(objectives) // max(1, max_turns))]
                    if before["password_control_visible"]:
                        if not _authenticate_if_needed(
                            page, app=app, credentials=credentials, auth=auth, app_url=app_url
                        ):
                            turns.append(
                                {
                                    "turn_id": turn,
                                    "objective": objective,
                                    "before": before,
                                    "status": "blocked",
                                    "reason": "authentication_required_or_failed",
                                }
                            )
                            break
                        before = _capture_state(page, output_dir=output_dir, turn=turn, phase="after_deferred_login")
                    force_progress = turn < min(max_turns, max(1, min_turns))
                    prompt = _prompt(
                        app=app,
                        profile=profile,
                        objective=objective,
                        state=before,
                        values=values,
                        force_progress=force_progress,
                    )
                    try:
                        response, request_metadata = _call(
                            base_url=base_url,
                            model=model,
                            prompt=prompt,
                            screenshot=Path(before["screenshot"]["path"]),
                            timeout_seconds=timeout_seconds,
                            max_tokens=max_tokens,
                            api_key_env=api_key_env,
                            request_style=request_style,
                        )
                    except Exception as exc:
                        turns.append(
                            {
                                "turn_id": turn,
                                "objective": objective,
                                "before": before,
                                "status": "model_error",
                                "reason": "%s: %s" % (type(exc).__name__, exc),
                            }
                        )
                        break
                    claims = _candidate_claims(
                        response, turn=turn, objective=objective["objective_id"], controls=before["controls"]
                    )
                    # A first-turn stop/no-observation is not usable evidence.
                    # Give Qwen one bounded, redacted correction chance before
                    # recording it as a rejected attempt.
                    if force_progress and (
                        not claims
                        or (isinstance(response.get("action"), dict) and response["action"].get("kind") == "stop")
                    ):
                        try:
                            corrected, corrected_meta = _call(
                                base_url=base_url,
                                model=model,
                                prompt=prompt
                                + "\nYour last response did not satisfy the mandatory discovery rule. Return a replacement JSON with one grounded observation and a non-stop safe action.",
                                screenshot=Path(before["screenshot"]["path"]),
                                timeout_seconds=timeout_seconds,
                                max_tokens=max_tokens,
                                api_key_env=api_key_env,
                                request_style=request_style,
                            )
                            response, request_metadata = (
                                corrected,
                                {"initial": request_metadata, "correction": corrected_meta},
                            )
                            claims = _candidate_claims(
                                response, turn=turn, objective=objective["objective_id"], controls=before["controls"]
                            )
                        except Exception as exc:
                            request_metadata["progress_correction_error"] = type(exc).__name__
                    action = response.get("action")
                    allowed, action_reason, control = _action_allowed(
                        action, before["controls"], allow_stop=not force_progress
                    )
                    outcome = (
                        _execute(page, action=action, control=control, values=values)
                        if allowed
                        else {"status": "blocked", "reason": action_reason}
                    )
                    all_claims.extend(claims)
                    after = _capture_state(page, output_dir=output_dir, turn=turn, phase="after")
                    turns.append(
                        {
                            "turn_id": turn,
                            "objective": objective,
                            "before": before,
                            "model_request": request_metadata,
                            "model_decision": {
                                "schema_version": response.get("schema_version"),
                                "decision": str(response.get("decision") or "")[:300],
                                "action": action,
                                "stop": bool(response.get("stop")),
                            },
                            "action_outcome": outcome,
                            "candidate_capabilities": claims,
                            "after": after,
                        }
                    )
                    if (turn + 1) >= min(max_turns, max(1, min_turns)) and (
                        bool(response.get("stop")) or (isinstance(action, dict) and action.get("kind") == "stop")
                    ):
                        break
            finally:
                page.close()
                browser.close()
    finally:
        slot.stop_apps([app])
    graph = {
        "status": "candidate_unverified",
        "app": app,
        "domain": profile["domain"],
        "candidate_resources": profile["resources"],
        "candidate_mutation_classes": profile["mutation_classes"],
        "directed_objectives": objectives,
        "capabilities": _aggregate_claims(all_claims),
        "mandatory_prerequisite_schema": [
            "authentication_state",
            "required_ui_state",
            "required_resources",
            "required_fields",
            "safe_setup_actions",
            "state_variables",
            "execution_prerequisites",
        ],
        "capability_interface_schema": {
            "input_fields": [
                "name",
                "data_type",
                "value_shape",
                "example_value",
                "required",
                "allowed_options",
                "evidence_control_id",
            ],
            "output_fields": ["name", "data_type", "value_shape", "example_value", "provenance"],
            "example_policy": "synthetic static examples only; ephemeral runtime values remain hashed and are not persisted",
        },
        "promotion_rule": "Each candidate capability requires an independently implemented fresh-stack canary proving safe create/read or read/update behavior before it may enter a v2 capability packet as verified.",
    }
    result = {
        "schema_version": SCHEMA,
        "app": app,
        "episode_focus": focus,
        "model": {
            "provider": model_provider,
            "model": model,
            "base_url": base_url,
            "vision_input": True,
            "thinking": "disabled_for_strict_JSON_action_control",
            "request_style": request_style,
            "api_key_env": api_key_env,
        },
        "source_policy": {
            "allowed_sources": [
                "reviewed Stage-0 app profile",
                "fresh isolated rendered UI",
                "sanitized interactive-control DOM",
                "post-authentication screenshots",
                "deterministic disposable access bootstrap where an empty clean stack has no benchmark account",
            ],
            "prohibited_sources": [
                "benchmark task requirements/goals",
                "verifier scripts/reports",
                "evaluator configuration",
                "completed trajectories",
                "application data reads",
                "container filesystem inspection",
                "credentials/tokens/cookies in artifacts or model input",
            ],
            "credential_policy": "Benchmark Login Credentials blocks or deterministic disposable access bootstrap are used only in-memory for browser authentication; values are never persisted or sent to the model.",
        },
        "stage0_profile": profile,
        "authentication": auth,
        "safe_value_metadata": {
            key: {"sha256": _sha256_text(value), "persisted_value": False, "example": _SAFE_VALUE_EXAMPLES[key]}
            for key, value in values.items()
        },
        "turn_budget": max_turns,
        "minimum_discovery_turns": min(max_turns, max(1, min_turns)),
        "turns": turns,
        "episode_quality": {
            "accepted": len(turns) >= min(max_turns, max(1, min_turns)) and bool(graph["capabilities"]),
            "turn_count": len(turns),
            "candidate_capability_count": len(graph["capabilities"]),
            "rule": "at least minimum_discovery_turns and one candidate capability",
        },
        "candidate_capability_graph": graph,
        "next_gate": "Implement deterministic app adapters and run clean-stack runtime capability canaries; this exploration output alone cannot authorize workflow compilation.",
    }
    (output_dir / "agent_exploration.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Qwen vision-guided candidate-only SDG app exploration.")
    parser.add_argument("--app", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--apps-yaml", type=Path, default=Path("saas_bench/apps.yaml"))
    parser.add_argument(
        "--profiles", type=Path, default=Path("saas_bench/sdg/catalogs/saas_bench_app_profiles_v1.json")
    )
    parser.add_argument("--tasks-root", type=Path, default=Path("tasks"))
    parser.add_argument("--focus", choices=focus_names(), default="object_inventory")
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--min-turns", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--max-tokens", type=int, default=1400)
    parser.add_argument("--api-key-env")
    parser.add_argument("--model-provider", default="local_vllm")
    parser.add_argument(
        "--request-style", choices=("local_chat_template", "openai_standard"), default="local_chat_template"
    )
    args = parser.parse_args()
    result = explore(**vars(args))
    print(
        json.dumps(
            {
                "app": result["app"],
                "focus": result["episode_focus"],
                "turn_count": len(result["turns"]),
                "candidate_capability_count": len(result["candidate_capability_graph"]["capabilities"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
