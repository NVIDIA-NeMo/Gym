# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/calls.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/calls.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Immutable stage calls, exact input hashes and bounded JSON/contract repairs."""

import json
from pathlib import Path

from .common import diagnostic, digest, read, require, write
from .models import ModelError


def same_inputs(record, base):
    """Accept relocated image aliases only when their immutable inputs agree."""
    old = record.get("input", {})
    if record.get("input_sha256") != digest(old):
        return False
    if old == base:
        return True
    if {k: v for k, v in old.items() if k != "images"} != {k: v for k, v in base.items() if k != "images"}:
        return False
    previous, current = old.get("images", []), base.get("images", [])
    if len(previous) != len(current):
        return False
    try:
        return all(
            a.keys() == b.keys()
            and a.get("sha256") == b.get("sha256")
            and Path(a["path"]).resolve(strict=True) == Path(b["path"]).resolve(strict=True)
            for a, b in zip(previous, current)
        )
    except (OSError, KeyError):
        return False


def ask(root, stage, model, role, prompt, contract, validate, images=(), attempts=3):
    base = {
        "prompt": prompt,
        "contract": contract,
        "role": role,
        "images": [
            {"path": str(p), "sha256": __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest()} for p in images
        ],
    }
    sha = digest(base)
    feedback = ""
    for attempt in range(attempts):
        path = Path(root) / "calls" / stage / ("attempt_%02d.json" % attempt)
        if path.exists():
            record = read(path)
            require(same_inputs(record, base), "cached stage inputs changed; prepare a new campaign")
            if "response" not in record:
                continue
            response = record["response"]
        else:
            text = prompt + "\nReturn ONLY JSON matching this contract:\n" + json.dumps(contract) + feedback
            record = {"input_sha256": sha, "input": base, "prompt": text, "status": "request_started"}
            write(path, record)
            try:
                response = model(role=role, prompt=text, images=list(images))
                record.update(response=response, status="response_saved")
                write(path, record)
            except Exception as exc:
                record.update(status="provider_failed", error=diagnostic(exc))
                write(path, record)
                if isinstance(exc, ModelError) and exc.code in ["completion_invalid_json", "completion_truncated"]:
                    feedback = "\nPrior output was invalid/truncated. Return concise complete JSON."
                    continue
                raise
        try:
            value = validate(response)
        except (ValueError, KeyError, TypeError) as exc:
            record.update(status="validation_failed", error=diagnostic(exc))
            write(path, record)
            feedback = "\nRepair the prior response without weakening constraints:\n" + json.dumps(
                {"response": response, "error": str(exc)[:1800]}
            )
            continue
        record["status"] = "validated"
        write(path, record)
        return value
    raise ValueError("stage repair budget exhausted: " + stage)
