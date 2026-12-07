# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/training_capture.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/training_capture.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Bind native Browser-Use HTTP witnesses to Gym's actual served completions."""

import hashlib
import json


def role_reasoning_metadata(metadata, role):
    """Use Gym's documented per-request overrides for bound wrapper roles.

    The launcher is control, not the trained actor. Closing its reasoning
    prefill lets native named-tool parsing expose the actual delegation call.
    Both supported merge paths are set because a global extra_body baseline
    would otherwise override a top-level chat-template setting.
    """
    if role not in {"actor", "launcher"}:
        raise ValueError("Unknown wrapper role")
    result = dict(metadata or {})
    template = {"enable_thinking": role == "actor", "truncate_history_thinking": False}
    direct = json.loads(result.get("chat_template_kwargs") or "{}")
    direct.update(template)
    extra = json.loads(result.get("extra_body") or "{}")
    extra["chat_template_kwargs"] = {**extra.get("chat_template_kwargs", {}), **template}
    result["chat_template_kwargs"] = json.dumps(direct)
    result["extra_body"] = json.dumps(extra)
    return result


def select_inner_calls(calls, witnesses, rollout_id):
    if not witnesses or not calls:
        raise ValueError("Wrapper training lacks inner model witnesses")
    if any(c["rollout_id"] != rollout_id for c in calls):
        raise ValueError("Cross-rollout wrapper capture")
    if any(c.get("wrapper_role") not in {"actor", "launcher"} for c in calls):
        raise ValueError("Unclassified wrapper model call")
    inner = [c for c in calls if c["wrapper_role"] == "actor"]
    if len(inner) != len(witnesses):
        raise ValueError("Inner HTTP witness/capture count mismatch")
    ids = set()
    for call, witness in zip(inner, witnesses, strict=True):
        response = call["response"]
        if response["id"] in ids or response["id"] != witness["response_id"]:
            raise ValueError("Duplicate or mismatched native response identity")
        ids.add(response["id"])
        if len(response["choices"]) != 1:
            raise ValueError("Wrapper actor requires one sampled completion")
        message = response["choices"][0]["message"]
        digest = hashlib.sha256((message.get("content") or "").encode()).hexdigest()
        if digest != witness["content_sha256"]:
            raise ValueError("Native actor content differs from served capture")
        if [t["id"] for t in message.get("tool_calls") or []] != witness["tool_call_ids"]:
            raise ValueError("Native actor actions differ from served capture")
    return inner, inner[-1]["response"]["id"]
