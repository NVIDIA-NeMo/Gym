# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reap only one stopped worker's exact run, including partially created stacks."""

import argparse
import asyncio
import json
from pathlib import Path

from aiohttp import ClientTimeout

from nemo_gym.client import get_global_aiohttp_client, request
from responses_api_agents.saas_bench_agent.sandbox_slot import provider_configuration


async def cleanup(settings: dict) -> dict:
    """Never delete from an unfiltered list or cross the episode ownership boundary."""
    connection = provider_configuration(settings)["opensandbox"]["connection"]
    origin = connection["protocol"] + "://" + connection["domain"]
    headers = {"OPEN-SANDBOX-API-KEY": connection["api_key"]}
    scope = {"nemo-gym.nvidia.com/run": settings["episode_id"], "nemo-gym.nvidia.com/workload": "saas-v11-opensandbox"}
    if not settings["episode_id"] or len(settings["episode_id"]) < 16:
        raise ValueError("Cleanup requires the complete episode identity")
    deleted = []

    async def call(method, path, **kwargs):
        response = await request(
            method,
            origin + path,
            headers=headers,
            allow_redirects=False,
            ssl=connection["tls_verify"],
            timeout=ClientTimeout(total=30),
            _max_num_tries=1,
            _max_connection_retries=0,
            **kwargs,
        )
        try:
            if method == "DELETE" and response.status == 404:
                return {}
            if not 200 <= response.status < 300:
                raise RuntimeError("Sandbox cleanup request failed: HTTP " + str(response.status))
            return await response.json() if method == "GET" else {}
        finally:
            response.release()

    async with asyncio.timeout(120):
        for _ in range(3):
            matches = []
            page = 1
            while True:
                value = await call("GET", "/v1/sandboxes", params={"page": page, "pageSize": 100})
                if not isinstance(value.get("items"), list) or not isinstance(
                    value.get("pagination", {}).get("hasNextPage"), bool
                ):
                    raise ValueError("Sandbox inventory response has no validated pagination")
                for item in value["items"]:
                    if all((item.get("metadata") or {}).get(key) == expected for key, expected in scope.items()):
                        identity = item.get("id")
                        if not isinstance(identity, str) or not identity or "/" in identity:
                            raise ValueError("Invalid owned sandbox ID")
                        matches.append(identity)
                if not value["pagination"]["hasNextPage"]:
                    break
                page += 1
            if not matches:
                return {
                    "confirmed": True,
                    "scope": "episode_inventory",
                    "deleted": deleted,
                    "episode_id": settings["episode_id"],
                }
            for identity in matches:
                await call("DELETE", "/v1/sandboxes/" + identity)
                deleted.append(identity)
        raise RuntimeError("Owned sandbox cleanup did not converge; inspect the retained episode state")


async def main(path: Path) -> None:
    try:
        settings = json.loads(path.read_text())
        result = await cleanup(settings)
        (Path(settings["output"]) / "sandbox-cleanup.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        await get_global_aiohttp_client().close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    asyncio.run(main(parser.parse_args().settings))
