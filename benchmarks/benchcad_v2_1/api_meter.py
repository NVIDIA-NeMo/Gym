# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the pinned publisher's API meter outside the agent's workspace, once per trial."""

import asyncio
import json
from dataclasses import replace
from ipaddress import ip_address
from pathlib import Path

from nemo_gym.sandbox import AsyncSandbox, SandboxSpec


def meter_spec(spec: SandboxSpec, *, model_url: str, budget: int) -> SandboxSpec:
    """Send only OpenAI-compatible requests to the Gym model server, retaining the rollout path."""
    return replace(
        spec,
        ports=[8080],
        env={
            "METER_UPSTREAM_OPENAI": model_url.rstrip("/").removesuffix("/v1"),
            "METER_UPSTREAM_ANTHROPIC": "http://127.0.0.1:1",
            "METER_UPSTREAM_GEMINI": "http://127.0.0.1:1",
            "METER_BUDGET": str(budget),
        },
        entrypoint=[
            "sh",
            "-ec",
            "mkdir -p /meter; while [ ! -f /tmp/start-meter ]; do sleep 1; done; exec python -I /tmp/benchcad-meter.py",
        ],
    )


async def start_meter(meter: AsyncSandbox) -> str:
    """Start the service after file delivery, then find its address on the sandbox network."""
    await meter.start()
    result = await meter.exec(["sh", "-ec", "touch /tmp/start-meter; hostname -I"], timeout_s=30)
    if result.error_type or result.return_code != 0 or not (result.stdout or "").strip():
        raise RuntimeError(f"Could not start BenchCAD meter: {result.error_type}, {result.stderr}")
    address = ip_address(result.stdout.split()[0])
    if address.is_loopback or address.is_unspecified or address.is_multicast:
        raise RuntimeError("BenchCAD needs a reachable peer address for the API meter")
    return str(address)


async def connect_meter(agent: AsyncSandbox, address: str) -> None:
    """Use the hostname from the publisher's instruction and check the route before starting OpenCode."""
    result = await agent.exec(
        [
            "sh",
            "-ec",
            'printf "%s meter\\n" "$1" >> /etc/hosts; exec python -Ic "$2"',
            "sh",
            address,
            "import urllib.request; urllib.request.urlopen('http://meter:8080/_meter/status', timeout=15).read()",
        ],
        user=0,
        cwd="/",
        timeout_s=30,
    )
    if result.error_type or result.return_code != 0:
        raise RuntimeError(f"BenchCAD meter unreachable from the agent: {result.error_type}, {result.stderr}")


def validate_usage(output: Path, *, budget: int, agent_ok: bool) -> dict[str, int | bool]:
    """Require measured usage and distinguish a budget refusal from an ungraded provider failure."""
    usage = json.loads((output / "usage.json").read_bytes())
    requests = [json.loads(line) for line in (output / "requests.jsonl").read_bytes().splitlines()]
    if (
        usage["budget"] != budget
        or not usage["generation_requests"]
        or usage["usage_unread"]
        or usage["in_flight"]
        or usage["budget_hit"] != (usage["output_tokens"] >= budget)
        or usage["refused"] != sum(row.get("refused") is True for row in requests)
        or not any(row.get("usage_read") for row in requests)
        or sum(row.get("output_tokens", 0) for row in requests) != usage["output_tokens"]
    ):
        raise RuntimeError(f"Incomplete BenchCAD API meter evidence in {output}")
    exhausted = usage["budget_hit"] and usage["refused"] > 0
    if not exhausted and (not agent_ok or requests[-1]["status"] >= 400):
        raise RuntimeError(f"OpenCode stopped without a confirmed budget refusal. See {output / 'requests.jsonl'}")
    fields = (
        "budget",
        "output_tokens",
        "budget_hit",
        "over_budget",
        "generation_requests",
        "refused",
        "max_in_flight",
    )
    return {key: usage[key] for key in fields}


async def read_meter(meter: AsyncSandbox, output: Path, *, budget: int, agent_ok: bool) -> dict[str, int | bool]:
    """Save the API audit trail, allowing a final streamed reply to finish accounting."""
    async with asyncio.timeout(60):
        while True:
            await meter.download("/meter/usage.json", output / "usage.json")
            if not json.loads((output / "usage.json").read_bytes())["in_flight"]:
                break
            await asyncio.sleep(1)
    await meter.download("/meter/requests.jsonl", output / "requests.jsonl")
    return validate_usage(output, budget=budget, agent_ok=agent_ok)
