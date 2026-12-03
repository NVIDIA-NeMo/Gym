# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check authenticated OpenSandbox access before allocating model GPUs."""

import argparse
import asyncio
import json
import platform
import socket
from pathlib import Path

from aiohttp import ClientConnectorCertificateError, ClientTimeout

from nemo_gym.client import get_global_aiohttp_client, request
from responses_api_agents.saas_bench_agent.sandbox_slot import provider_configuration


async def check(secret_file: Path, *, timeout_s: float = 10) -> dict:
    """Distinguish transport/TLS failures from an observed HTTP authentication rejection."""
    connection = provider_configuration({"secret_file": str(secret_file), "episode_id": "preflight"})["opensandbox"][
        "connection"
    ]
    report = {"node": socket.gethostname(), "client_architecture": platform.machine(), "ready": False}
    try:
        response = await request(
            "GET",
            connection["protocol"] + "://" + connection["domain"] + "/v1/sandboxes",
            headers={"OPEN-SANDBOX-API-KEY": connection["api_key"]},
            params={"page": 1, "pageSize": 1},
            ssl=connection["tls_verify"],
            timeout=ClientTimeout(total=timeout_s, connect=min(5, timeout_s)),
            _max_num_tries=1,
            _max_connection_retries=0,
            allow_redirects=False,
        )
        try:
            report["http_status"] = response.status
            if response.status == 200:
                value = await response.json()
                if not isinstance(value.get("items"), list) or not isinstance(value.get("pagination"), dict):
                    raise ValueError("Unexpected OpenSandbox inventory schema")
                report.update(ready=True, phase="authenticated_api")
            else:
                report["phase"] = "credentials_rejected" if response.status == 401 else "http_rejection"
        finally:
            response.release()
    except Exception as error:
        report.update(
            phase="tls" if isinstance(error, ClientConnectorCertificateError) else "transport_or_protocol",
            error_type=type(error).__name__,
        )
    finally:
        await get_global_aiohttp_client().close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secret-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Keep previous preflight evidence; choose a fresh output file")
    report = asyncio.run(check(args.secret_file))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
