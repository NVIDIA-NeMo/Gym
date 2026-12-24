# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the 2.1 customized track with OpenCode, optional API metering and an offline verifier."""

import argparse
import asyncio
import json
import os
import subprocess
import tarfile
import tomllib
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

from benchmarks.benchcad_v2_1.agent_session import run_agent
from benchmarks.benchcad_v2_1.api_meter import connect_meter, meter_spec, read_meter, start_meter
from benchmarks.benchcad_v2_1.prepare import data_root, verify_inputs
from benchmarks.benchcad_v2_1.release import DATA_REVISIONS, REVISION, cases_in, check_checkout, example_pcb_score
from nemo_gym.client import ServerClient
from nemo_gym.sandbox import (
    AsyncSandbox,
    NetworkRule,
    SandboxSpec,
    SupportsSandboxNetworkRules,
    create_provider,
    resolve_provider_config,
    resolve_provider_metadata,
)


def agent_prompt(instruction: str, *, use_api_meter: bool = False) -> str:
    """Use the full publisher prompt only when the agent can query its meter."""
    if use_api_meter:
        return instruction
    opening, body = instruction.split("\n\n", 1)
    workspace, separator, _ = opening.partition(", over at most ")
    task, footer, meter = body.rpartition("\n\nThe budget counts every model call")
    _, cutoff, duration = meter.rpartition("The run also stops after ")
    if not separator or not footer or not cutoff:
        raise ValueError("Unexpected BenchCAD instruction format")
    return f"{workspace}.\n\n{task}\n\nThe run stops after {duration.strip()}\n"


def _archive(directory: Path, path: Path) -> bytes:
    with tarfile.open(path, "w") as stream:
        stream.add(directory, arcname=".")
    return path.read_bytes()


def restore_workspace(archive: Path, destination: Path) -> None:
    """Unpack the agent's workspace into a fresh directory before staging it for verification."""
    with tarfile.open(archive, mode="r:") as stream:
        stream.extractall(destination, filter="data")


def _grade(reward: dict, detail: dict, *, split: str, pins: dict) -> tuple[str, float]:
    """Accept only a consistent decision from the offline verifier for this exact task build."""
    status = detail["status"]
    diagnostic = None
    if reward["error"]:
        diagnostic = example_pcb_score(
            split=split, status=status, reason=detail.get("why", ""), scorer=detail.get("score") or {}
        )
        if diagnostic is None:
            raise RuntimeError(f"BenchCAD verifier could not grade the trial: {detail.get('why', status)}")
    if detail.get("pins") != pins:
        raise ValueError("BenchCAD verifier returned missing or mismatched task pins")
    if diagnostic is not None:
        return "scored_diagnostic", diagnostic
    value = reward["reward"]
    if reward["no_answer"] and status == "no_submission" and value == 0:
        return status, 0.0
    if status != "scored" or reward["no_answer"] or type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Inconsistent BenchCAD verifier status or reward")
    return status, float(value)


async def run(
    *,
    checkout: Path,
    split: str,
    data: Path | None,
    case: str,
    model: str,
    effort: str | None,
    sandbox_config: Path,
    image: str,
    verifier_image: str,
    model_url: str,
    output: Path,
    agent_url: str | None = None,
    server_client: ServerClient | None = None,
    agent_name: str = "opencode_agent",
    rollout_id: str | None = None,
    use_api_meter: bool = False,
    meter_image: str = "python:3.12-slim-trixie",
) -> dict:
    """Run one OpenCode trial. The model URL must be a sandbox-reachable Gym gateway."""
    checkout = await asyncio.to_thread(check_checkout, checkout)
    root = await asyncio.to_thread(data_root, checkout, split=split, data=data)
    if case not in await asyncio.to_thread(cases_in, root, split=split):
        raise ValueError(f"Unknown {split} case: {case}")
    if split != "examples":
        await asyncio.to_thread(verify_inputs, root, [case])
    gateway = urlsplit(model_url.rstrip("/"))
    if (
        gateway.scheme not in {"http", "https"}
        or not gateway.hostname
        or gateway.username
        or gateway.password
        or gateway.query
        or gateway.fragment
    ):
        raise ValueError("Expected a credential-free Gym model gateway URL")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    config = OmegaConf.load(sandbox_config)
    if not isinstance(config, DictConfig):
        raise ValueError("The sandbox configuration must be a mapping")
    name = config.get("sandbox_provider", "sandbox")
    provider_config = resolve_provider_config(name, config)
    metadata = {**resolve_provider_metadata(name, config), "benchmark": "benchcad-2-1"}

    def sandbox(
        role: str, runtime: str, hosts: list[str], *, files: dict[str, bytes], memory: int, ttl: int
    ) -> AsyncSandbox:
        provider = create_provider(provider_config)
        if not isinstance(provider, SupportsSandboxNetworkRules):
            raise ValueError("BenchCAD requires a sandbox provider that supports network rules")
        rule: NetworkRule = "hosts_only" if hosts else "no_network"
        options = {
            **dict(config.get("sandbox_provider_options") or {}),
            **dict((config.get("sandbox_roles") or {}).get(role) or {}),
        }
        spec = SandboxSpec(
            image=None if options.get("snapshot_id") else runtime,
            resources={"cpu": 2, "memory_mib": memory},
            ttl_s=ttl,
            provider_options=provider.network_options(rule, hosts, options),
            metadata={**metadata, "benchcad-role": role},
            files=dict(files),
            entrypoint=["sleep", "infinity"],
        )
        if role == "meter":
            spec = meter_spec(spec, model_url=model_url, budget=budget)
        return AsyncSandbox(provider, spec)

    with TemporaryDirectory() as temp:
        staging = Path(temp)
        await asyncio.to_thread(
            subprocess.run,
            [
                str(checkout / ".venv/bin/python"),
                str(Path(__file__).with_name("build_case.py")),
                str(checkout),
                str(root),
                case,
                split,
                DATA_REVISIONS.get(split, REVISION),
                str(staging),
            ],
            cwd=checkout,
            env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
            check=True,
        )
        task, cid = case.split("/")
        folder = staging / f"t{task[4:]}-{cid}"
        pins = json.loads((folder / "tests/pins.json").read_text())
        timeout_s = int(pins["agent_timeout_s"])
        files = {
            "/tmp/inputs.tar": await asyncio.to_thread(_archive, folder / "environment/task", staging / "inputs.tar")
        }
        if archive := os.environ.get("BENCHCAD_OPENCODE_PLUGIN_ARCHIVE"):
            files["/opt/opencode/opencode-1.17.11-plugin-dependencies.tar.gz"] = await asyncio.to_thread(
                Path(archive).read_bytes
            )
        budget = int(pins["token_budget"])
        usage = None
        async with AsyncExitStack() as stack:
            meter = None
            host = gateway.hostname
            if use_api_meter:
                script = checkout / "own_agent/template/environment/meter/meter.py"
                meter = await stack.enter_async_context(
                    sandbox(
                        "meter",
                        meter_image,
                        [host],
                        files={"/tmp/benchcad-meter.py": script.read_bytes()},
                        memory=512,
                        ttl=timeout_s + 2400,
                    )
                )
                host = await start_meter(meter)
                files["/opt/benchcad/meter.mjs"] = Path(__file__).with_name("meter.mjs").read_bytes()
            async with sandbox("agent", image, [host], files=files, memory=8192, ttl=timeout_s + 1800) as agent:
                await agent.start()
                if meter:
                    await connect_meter(agent, host)
                activation = await run_agent(
                    box=agent,
                    provider_name=name,
                    case=case,
                    rollout_id=rollout_id or uuid4().hex,
                    agent_url=agent_url,
                    server_client=server_client,
                    agent_name=agent_name,
                    timeout_s=timeout_s,
                    prompt=agent_prompt((folder / "instruction.md").read_text(), use_api_meter=use_api_meter),
                    effort=effort,
                    output=output,
                    workspace_archive=staging / "work.tar",
                    use_api_meter=use_api_meter,
                )
            if meter:
                usage = await read_meter(meter, output, budget=budget, agent_ok=activation.ok)
            elif not activation.ok:
                raise RuntimeError(f"Gym OpenCode activation failed. See {output / 'session.json'}")

        work = staging / "submitted"
        work.mkdir()
        await asyncio.to_thread(restore_workspace, staging / "work.tar", work)
        if not (work / "answer.py").is_symlink() and (work / "answer.py").is_file():
            (output / "answer.py").write_bytes((work / "answer.py").read_bytes())
        # Repack locally validated files independently of the agent before restoring them beside private tests.
        files = {
            "/tmp/benchcad-work.tar": await asyncio.to_thread(_archive, work, staging / "checked.tar"),
            "/tmp/benchcad-tests.tar": await asyncio.to_thread(_archive, folder / "tests", staging / "tests.tar"),
        }
        memory = tomllib.loads((folder / "task.toml").read_text())["verifier"]["environment"]["memory_mb"]
        async with sandbox(
            "verifier", verifier_image, [], files=files, memory=memory, ttl=int(pins["score_timeout_s"]) + 1800
        ) as verifier:
            await verifier.start()
            result = await verifier.exec(
                [
                    "sh",
                    "-ec",
                    "mkdir -p /work /tests; tar xf /tmp/benchcad-work.tar -C /work; "
                    "tar xf /tmp/benchcad-tests.tar -C /tests; chmod -R go-rwx /tests; "
                    "rm /tmp/benchcad-tests.tar /tmp/benchcad-work.tar; exec bash /tests/test.sh",
                ],
                timeout_s=int(pins["score_timeout_s"]) + 1200,
            )
            if result.error_type or result.return_code != 0:
                raise RuntimeError(f"BenchCAD verifier failed: {result.error_type}, {result.stderr or result.stdout}")
            await verifier.download("/logs/verifier/reward.json", output / "reward.json")
            await verifier.download("/logs/verifier/detail.json", output / "detail.json")
        reward = json.loads((output / "reward.json").read_text())
        detail = json.loads((output / "detail.json").read_text())
        status, value = _grade(reward, detail, split=split, pins=pins)
        if not use_api_meter:
            pins.pop("token_budget")
        record = {
            "case": case,
            "split": split,
            "track": "customized",
            "agent": "opencode",
            "agent_version": "1.17.11",
            "model": model,
            "effort": effort,
            "status": status,
            "publisher_status": detail.get("status"),
            "verifier_exit_code": result.return_code,
            "score": value,
            "pins": pins,
            "reportable": False,
            **({"meter": usage} if usage is not None else {}),
        }
        (output / "trial.json").write_text(json.dumps(record) + "\n")
        return {
            **record,
            "responses_create_params": activation.params,
            "response": activation.response,
            "agent_observations": activation.observations,
            "trajectory": activation.trajectory,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--split", choices=["examples", "public", "core"], default="core")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--model", required=True, help="Model ID served by the configured Gym OpenCode agent")
    parser.add_argument("--effort")
    parser.add_argument("--model-url", required=True, help="Gym model server URL to allow through sandbox egress")
    parser.add_argument("--agent-url", help="Base URL of the configured Gym OpenCode agent server")
    parser.add_argument("--sandbox-config", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--verifier-image", required=True)
    parser.add_argument("--use-api-meter", action="store_true", help="Use the publisher's per-case output budget")
    parser.add_argument("--meter-image", default=os.environ.get("BENCHCAD_METER_IMAGE", "python:3.12-slim-trixie"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(**vars(args)))
    print((args.output / "trial.json").read_text(), end="")
