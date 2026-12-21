# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/native_capture.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/native_capture.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Opt-in MCP evidence: real pre/post UI, atomic tool boundaries and native IDs."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import uuid
from pathlib import Path

from mcp.server.fastmcp.utilities.types import Image

from .common import write


EVIDENCE_VERSION = "v5_opencode_evidence_v2"
MARKER = "V5_NATIVE_EVIDENCE "


class NativeEvidenceCapture:
    """Runs inside the existing browser server's serialization lock.

    Does not advance BrowserTools.sequence: coordinate observation IDs remain valid.
    `step` is a native MCP invocation ordinal, never a browser-use decision turn.
    """

    def __init__(self, tools):
        self.tools = tools
        self.root = Path(tools.config["evidence_root"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.context = tools.config.get("exploration_context")
        self.ledger = {
            "schema_version": EVIDENCE_VERSION,
            "citation_unit": "native_mcp_call",
            "exploration_context": self.context,
            "steps": [],
        }
        self.persist()

    def persist(self):
        write(self.root / "exploration_observations.json", self.ledger)

    async def snapshot(self, step, timing):
        """Retry each observation component; never replay the browser operation."""
        page = self.tools.page
        result = {
            "observation_timing": timing,
            "url": page.url if page else None,
            "dom_action_surface": None,
            "screenshot": {"exists": False},
        }
        if page is None or page.is_closed():
            result["capture_error"] = "No live page at this tool boundary"
            return result

        async def dom():
            text = await page.locator("body").aria_snapshot(timeout=5000)
            for index, frame in enumerate(page.frames):
                if frame == page.main_frame or frame.is_detached():
                    continue
                try:
                    value = await frame.locator("body").aria_snapshot(timeout=2000)
                except Exception:
                    if frame.is_detached():
                        result.setdefault("detached_frames", []).append(frame.url)
                        continue
                    raise
                text += "\nFRAME %s %s\n%s" % (index, frame.url, value)
            result["dom_action_surface"] = text
            result["dom_action_surface_sha256"] = hashlib.sha256(text.encode()).hexdigest()

        async def screenshot():
            try:
                png = await page.screenshot(timeout=5000)
            except Exception:
                session = await self.tools.context.new_cdp_session(page)
                try:
                    reply = await asyncio.wait_for(
                        session.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False}),
                        timeout=5,
                    )
                    png = base64.b64decode(reply["data"], validate=True)
                finally:
                    await session.detach()
            path = self.root / "native_ui" / ("%05d_%s.png" % (step, timing))
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(png)
            result["screenshot"] = {
                "exists": True,
                "relative_path": str(path.relative_to(self.root)),
                "sha256": hashlib.sha256(png).hexdigest(),
            }

        errors = {}
        for name, acquire in [("dom", dom), ("screenshot", screenshot)]:
            for attempt in range(3):
                try:
                    await acquire()
                    errors.pop(name, None)
                    break
                except Exception as exc:
                    detail = type(exc).__name__ + ": " + str(exc)[:300]
                    errors[name] = detail
                    result.setdefault("capture_attempts", []).append(
                        {"component": name, "attempt": attempt + 1, "error": detail}
                    )
                    if attempt < 2:
                        await asyncio.sleep(0.2 * (attempt + 1))
        if errors:
            result["capture_error"] = errors
        return result

    async def begin(self, fn, args, kwargs):
        signature = inspect.signature(fn, eval_str=True)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        defaults = {k: p.default for k, p in signature.parameters.items() if p.default is not inspect.Parameter.empty}
        step = len(self.ledger["steps"]) + 1
        record = {
            "step": step,
            "evidence_id": uuid.uuid4().hex,
            "tool_name": fn.__name__,
            "input": dict(bound.arguments),
            "parameter_defaults": defaults,
            "status": "running",
            "exploration_context": self.context,
        }
        self.ledger["steps"].append(record)
        record["before"] = await self.snapshot(step, "pre_action")
        self.persist()  # durable even if the action/CLI/process is interrupted
        if record["before"].get("capture_error"):
            raise ValueError("Missing pre-action UI evidence; no action executed")
        return record

    def marker(self, record):
        return {
            "step": record["step"],
            "evidence_id": record["evidence_id"],
            "tool_name": record["tool_name"],
            "citation_unit": "native_mcp_call",
        }

    async def finish(self, record, result=None, error=None):
        record["after"] = await self.snapshot(record["step"], "post_action")
        record["status"] = "error" if error is not None else "completed"
        if error is not None:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
        self.persist()
        # Both captured boundaries are visible to the actor after the call. They
        # may be cited retrospectively, but are never labelled earlier model input.
        outputs = [MARKER + json.dumps(self.marker(record))]
        if error is None:
            outputs.extend(result if isinstance(result, list) else [json.dumps(result, ensure_ascii=False)])
        for side in ["before", "after"]:
            observation = record[side]
            outputs.append(
                json.dumps(
                    {"native_evidence": self.marker(record), "side": side, "observation": observation},
                    ensure_ascii=False,
                )
            )
            shot = observation.get("screenshot", {})
            if shot.get("exists"):
                outputs.append(Image(data=(self.root / shot["relative_path"]).read_bytes(), format="png"))
        return outputs

    async def fail(self, record, exc):
        if record is None:
            # A failed precondition must not disappear or acquire a fabricated capture.
            record = (
                self.ledger["steps"][-1]
                if self.ledger["steps"] and self.ledger["steps"][-1]["status"] == "running"
                else None
            )
        if record is None:
            return json.dumps({"error": str(exc), "native_evidence_unavailable": True})
        await self.finish(record, error=exc)
        # Preserve MCP error status. The marker joins the actual error event to
        # its stored before/after evidence; no failed action is relabelled success.
        return MARKER + json.dumps(self.marker(record)) + "\n" + json.dumps({"error": str(exc)})
