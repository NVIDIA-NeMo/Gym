# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ray Serve gateway that launches multiple vLLM instances and routes requests across them.

Selected automatically (see `api.effective_ray_serve`) whenever an instance's TP/PP footprint
would need to span multiple Slurm nodes, or via `use_ray_serve: true`. Joins the Ray cluster
already bootstrapped by the sbatch script and defines one Ray Serve deployment with
`number_of_instances` replicas; each replica launches its own `vllm serve
--distributed-executor-backend ray` subprocess and proxies requests to it. Ray Serve's own
`max_replicas_per_node` and HTTP proxy handle node placement and routing, replacing what used to
be hand-rolled here. Deliberately not using `ray.serve.llm`: it conflicts with vLLM's own
RayDistributedExecutor over nested placement groups (ray-project/ray#59064).
"""

import argparse
import logging
import os
import shlex
import socket
import subprocess
import time
import urllib.error
import urllib.request

import aiohttp
import ray
from fastapi import FastAPI, Request, Response
from ray import serve


logger = logging.getLogger(__name__)

HEALTH_PATH = "/health"
HEALTH_POLL_INTERVAL_S = 5.0
HEALTH_TIMEOUT_S = 1800
# Each replica only proxies to its own vLLM, which batches and queues itself. Ray Serve's
# default of 5 in-flight requests per replica would cap every instance at 5 concurrent requests.
MAX_ONGOING_REQUESTS_PER_INSTANCE = 65536
# aiohttp's default 300 s total timeout would cut off long generations with a 500; vLLM
# bounds each request itself, so the proxy adds no limit of its own.
PROXY_TIMEOUT = aiohttp.ClientTimeout(total=None)
# The job's collector port variable, as executors/otel.py names it: this file runs in the model container, without Gym.
COLLECTOR_HTTP_PORT_ENV = "GYM_OTEL_HTTP_PORT"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True, help="Port the gateway itself listens on.")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--number-of-instances", type=int, default=1)
    parser.add_argument("--health-check-timeout-seconds", type=int, default=HEALTH_TIMEOUT_S)
    parser.add_argument(
        "--gpus-per-node",
        type=int,
        default=None,
        help="Used to compute max_replicas_per_node; without it Serve packs replicas freely.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--extra-args", default="", help="Raw extra flags appended verbatim to `vllm serve`.")
    args = parser.parse_args(argv)
    # The traces flag names the job's collector port as a shell variable, which reaches the gateway unexpanded. Only
    # that variable is replaced, here in the process job.sh started: every other flag reaches `vllm serve` as written.
    port = os.environ.get(COLLECTOR_HTTP_PORT_ENV)
    if port:
        args.extra_args = args.extra_args.replace(f"${{{COLLECTOR_HTTP_PORT_ENV}}}", port)
    return args


def free_local_port() -> int:
    """An OS-assigned free TCP port on this node, since colocated replicas can't share a fixed one."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def max_replicas_per_node(
    tensor_parallel_size: int, pipeline_parallel_size: int, gpus_per_node: int | None
) -> int | None:
    """How many instance drivers may share one physical node's GPU capacity; None if unknown."""
    if not gpus_per_node:
        return None
    tp_pp = tensor_parallel_size * pipeline_parallel_size
    return max(1, gpus_per_node // tp_pp)


def deployment_options(args: argparse.Namespace) -> dict:
    """Ray Serve options for the VLLMInstance deployment."""
    return {
        "num_replicas": args.number_of_instances,
        "max_replicas_per_node": max_replicas_per_node(
            args.tensor_parallel_size, args.pipeline_parallel_size, args.gpus_per_node
        ),
        "max_ongoing_requests": MAX_ONGOING_REQUESTS_PER_INSTANCE,
    }


def build_instance_command(
    model: str,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    trust_remote_code: bool,
    port: int,
    served_model_name: str | None = None,
    extra_args: str = "",
) -> list[str]:
    """The `vllm serve` command each replica runs for its own instance."""
    cmd = [
        "vllm",
        "serve",
        model,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--distributed-executor-backend",
        "ray",
    ]
    if served_model_name:
        cmd += ["--served-model-name", served_model_name]
    if pipeline_parallel_size > 1:
        cmd += ["--pipeline-parallel-size", str(pipeline_parallel_size)]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if extra_args:
        cmd += shlex.split(extra_args)
    return cmd


def _wait_until_healthy(process: subprocess.Popen[bytes], base_url: str, *, timeout_seconds: int) -> None:
    # Blocking is deliberate: Serve won't route traffic to a replica until __init__ returns.
    deadline = time.monotonic() + timeout_seconds
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM instance exited early with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}{HEALTH_PATH}", timeout=5) as resp:
                if resp.status == 200:
                    logger.info("vLLM instance (%s) is healthy.", base_url)
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"vLLM instance ({base_url}) did not become healthy in time")
        time.sleep(HEALTH_POLL_INTERVAL_S)


app = FastAPI()


@serve.deployment
@serve.ingress(app)
class VLLMInstance:
    """One Ray Serve replica = one vLLM instance, proxying every request to its own subprocess."""

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int,
        pipeline_parallel_size: int,
        trust_remote_code: bool,
        served_model_name: str | None = None,
        extra_args: str = "",
        *,
        health_check_timeout_seconds: int = HEALTH_TIMEOUT_S,
    ) -> None:
        port = free_local_port()
        self._base_url = f"http://localhost:{port}"
        cmd = build_instance_command(
            model, tensor_parallel_size, pipeline_parallel_size, trust_remote_code, port, served_model_name, extra_args
        )
        # RAY_ADDRESS makes vLLM's own Ray executor join this cluster instead of starting its own.
        env = {**os.environ, "RAY_ADDRESS": ray.get_runtime_context().gcs_address}
        self._proc = subprocess.Popen(cmd, env=env)
        # limit=0 lifts aiohttp's default 100-connection cap; max_ongoing_requests already bounds in-flight requests.
        self._session = aiohttp.ClientSession(timeout=PROXY_TIMEOUT, connector=aiohttp.TCPConnector(limit=0))
        _wait_until_healthy(self._proc, self._base_url, timeout_seconds=health_check_timeout_seconds)

    def check_health(self) -> None:
        # Raising here marks this replica unhealthy if the vLLM subprocess has died.
        if self._proc.poll() is not None:
            raise RuntimeError(f"vLLM instance ({self._base_url}) exited with code {self._proc.returncode}")

    @app.get(HEALTH_PATH)
    async def health(self) -> Response:
        return Response(status_code=200)

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def proxy(self, request: Request, path: str) -> Response:
        body = await request.body()
        forward_headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        async with self._session.request(
            request.method,
            f"{self._base_url}/{path}",
            params=request.query_params,
            data=body,
            headers=forward_headers,
        ) as resp:
            content = await resp.read()
            response_headers = {k: v for k, v in resp.headers.items() if k.lower() != "content-length"}
            return Response(content=content, status_code=resp.status, headers=response_headers)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # Covers the single-node path; the multi-node path exports this before `ray start` runs.
    os.environ.setdefault("RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S", "1.0")
    os.environ.setdefault("RAY_SERVE_PROXY_PREFER_LOCAL_NODE_ROUTING", "0")
    try:
        ray.init(address="auto")
    except ConnectionError:
        # No existing cluster to join - start a local one.
        ray.init()

    deployment = VLLMInstance.options(**deployment_options(args)).bind(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        trust_remote_code=args.trust_remote_code,
        served_model_name=args.served_model_name,
        extra_args=args.extra_args,
        health_check_timeout_seconds=args.health_check_timeout_seconds,
    )
    serve.start(http_options={"host": "0.0.0.0", "port": args.port})
    serve.run(deployment)

    logger.info(
        "Ray Serve gateway ready on port %d, routing across %d instance(s).", args.port, args.number_of_instances
    )
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
