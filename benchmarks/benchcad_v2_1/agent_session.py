# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lend the staged CAD workspace to Gym's OpenCode agent for one activation."""

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from aiohttp import ClientError, ClientTimeout

from nemo_gym.agents import (
    AGENT_ACTIVATION_HEADER,
    AGENT_OUTCOME_METADATA_KEY,
    AGENT_TIMEOUT_METADATA_KEY,
    AgentOutcome,
)
from nemo_gym.client import ServerClient, get_server_url, request, rollout_path_prefix
from nemo_gym.core import AGENT_TIMEOUT, EpisodeId
from nemo_gym.sandbox import AsyncSandbox


LOGGER = logging.getLogger(__name__)


def _agent_timed_out(reply: dict, closed: dict) -> bool:
    """Only the agent server can distinguish its deadline from an HTTP or model timeout."""
    outcome = (reply.get("metadata") or {}).get(AGENT_OUTCOME_METADATA_KEY)
    if outcome:
        return AgentOutcome.model_validate_json(outcome).failure_kind == AGENT_TIMEOUT
    # When the activation response is lost, close still reports the sandbox process outcome.
    records = (closed.get("agent_observations") or {}).get("records") or []
    return any(
        record.get("kind") == "sandbox" and record.get("role") == "agent" and record.get("outcome") == "timeout"
        for record in records
    )


@dataclass(frozen=True, kw_only=True)
class AgentRun:
    """Evidence from the activation and session close, separate from the verifier's grade."""

    ok: bool
    params: dict[str, object]
    response: dict[str, object] | None
    observations: dict[str, object] | None = None
    trajectory: dict[str, object] | None = None


async def run_agent(
    *,
    box: AsyncSandbox,
    provider_name: str,
    case: str,
    rollout_id: str,
    agent_url: str | None,
    server_client: ServerClient | None = None,
    agent_name: str = "opencode_agent",
    timeout_s: int,
    prompt: str,
    effort: str | None,
    output: Path,
    workspace_archive: Path,
    use_api_meter: bool = False,
) -> AgentRun:
    """Preserve the workspace on completion or an agent deadline. A budget refusal needs meter confirmation."""

    async def checked(command: list[str], *, operation: str) -> str:
        result = await box.exec(command, user=0, cwd="/", timeout_s=180)
        if result.error_type or result.return_code != 0:
            cause = result.error_type or f"exit {result.return_code}"
            raise RuntimeError(f"BenchCAD {operation} failed ({cause}): {result.stderr or result.stdout or ''}")
        return result.stdout or ""

    await checked(
        [
            "sh",
            "-ec",
            "mkdir -p /task /work /var/tmp/benchcad-transfer; chmod 700 /var/tmp/benchcad-transfer; "
            "tar xf /tmp/inputs.tar -C /task; cp -a /task/. /work/; chmod -R a-w /task; chown -hR 65534:65534 /work",
        ],
        operation="workspace setup",
    )
    box.set_default_workdir("/work")
    box.set_default_user(65534)
    session = uuid4().hex
    cookies: dict[str, str] = {}

    async def post(path: str, data: dict, *, timeout: int, headers: dict[str, str] | None = None) -> dict:
        # ServerClient attaches Gym's run token to the trusted session routes. The standalone CLI
        # can address a separately hosted agent, which must never receive a local run token.
        options: dict[str, Any] = {
            "json": data,
            "cookies": cookies,
            "headers": headers or {},
            "timeout": ClientTimeout(total=timeout),
            "_max_num_tries": 1,
            "_resend_after_disconnect": False,
        }
        if server_client is not None:
            response = await server_client.post(agent_name, path, **options)
        else:
            url = agent_url or get_server_url(agent_name)
            response = await request("POST", url.rstrip("/") + path, **options)
        async with response:
            if response.status >= 400:
                message = f"Gym OpenCode {path} returned HTTP {response.status}: {(await response.text())[:700]}"
                # A budget refusal can reach the agent server as a provider error. The meter must confirm it.
                if use_api_meter and response.status == 502 and path.endswith("/v1/responses"):
                    return {"status": "failed", "error": message}
                raise RuntimeError(message)
            cookies.update({k: v.value for k, v in response.cookies.items()})
            return await response.json()

    episode = EpisodeId.from_capture_key(rollout_id)
    seed = {
        "agent_session_id": session,
        "episode_id": episode.model_dump(),
        "task_id": {"taskset": "benchcad_v2_1", "task_id": case},
        "agent_timeout_sec": timeout_s,
        "sandbox_access": {
            "connection": {
                "kind": "direct",
                "provider_config_ref": provider_name,
                "descriptor": await box.serialize(),
            },
            "workdir": "/work",
            "user": 65534,
        },
    }
    await post("/v1/agent_sessions", seed, timeout=900)
    metadata = {AGENT_TIMEOUT_METADATA_KEY: str(timeout_s)}
    if effort:
        metadata["chat_template_kwargs"] = json.dumps({"reasoning_effort": effort})
    params: dict[str, object] = {"input": [{"role": "user", "content": prompt}], "metadata": metadata}
    activation_error = None
    try:
        reply = await post(
            rollout_path_prefix(rollout_id) + "/v1/responses",
            params,
            timeout=timeout_s + 420,
            headers={AGENT_ACTIVATION_HEADER: "1"},
        )
    except (TimeoutError, ClientError, RuntimeError) as error:
        activation_error = error
        reply = {"status": "failed", "error": str(error)}
    finally:
        closed = await post(
            "/v1/agent_sessions/close",
            {"agent_session_id": session, "episode_id": episode.model_dump()},
            timeout=300,
        )
    if closed.get("cleanup_confirmed") is False:
        raise RuntimeError("OpenCode did not confirm sandbox cleanup")
    timed_out = _agent_timed_out(reply, closed)
    if activation_error is not None and not timed_out:
        raise activation_error

    # The offline verifier needs the entire workspace even if OpenCode could not finish exporting events.
    await checked(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            "cd /work; ulimit -f 2097152; find . -type f -print0 | "
            "tar --null --no-recursion --hard-dereference -T - -cf /var/tmp/benchcad-transfer/work.tar",
        ],
        operation="workspace archive",
    )
    await box.download("/var/tmp/benchcad-transfer/work.tar", workspace_archive)
    session_record = {
        "session": session,
        "response_status": reply.get("status"),
        "usage": reply.get("usage"),
        "error": reply.get("error"),
        "agent_timed_out": timed_out,
    }
    try:
        async with asyncio.timeout(60):
            exports = "/tmp/benchcad-opencode-exports"
            listing = await checked(
                ["find", exports, "-maxdepth", "1", "-name", "*.events.jsonl", "-type", "f"],
                operation="trace lookup",
            )
            events = [s for s in listing.splitlines() if s.strip()]
            if len(events) != 1:
                raise RuntimeError(f"Expected one exported OpenCode activation, found {len(events)}")
            partial = output / "opencode.jsonl.partial"
            await box.download(events[0], partial)
            partial.replace(output / "opencode.jsonl")
    except Exception as error:
        # Trace retrieval is best effort. Workspace transfer, session close and meter checks remain mandatory.
        session_record["trace_error"] = f"{type(error).__name__}: {error}"
        LOGGER.warning("OpenCode trace unavailable for %s: %s", case, session_record["trace_error"])
    (output / "session.json").write_text(json.dumps(session_record) + "\n")
    ok = timed_out or (not reply.get("error") and reply.get("status") in {"completed", "incomplete"})
    return AgentRun(
        ok=ok,
        params=params,
        response=reply if activation_error is None else None,
        observations=closed.get("agent_observations"),
        trajectory=closed.get("trajectory"),
    )
