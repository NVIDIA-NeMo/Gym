# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the session-backed Gym episode through the actual upstream agent process."""

import asyncio
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pyarrow.parquet as pq
import pytest
from aiohttp import ClientSession

from benchmarks.vs_bench.prepare import convert_row, validate_source
from benchmarks.vs_bench.tests.session_http import episode_client, run_row
from nemo_gym.client import ServerClient
from responses_api_agents.vs_bench_reference.app import VSBenchAgentConfig, VSBenchReferenceAgent
from responses_api_agents.vs_bench_reference.tests.fixture_image import build_task_image


AUTHOR = Path(os.environ.get("VS_BENCH_TEST_UPSTREAM", "/nonexistent"))
DATA = Path(os.environ.get("VS_BENCH_TEST_DATASET", "/nonexistent"))
PYTHON = os.environ.get("VS_BENCH_TEST_AUTHOR_PYTHON", "")
requires_perception_assets = pytest.mark.skipif(
    not AUTHOR.is_dir()
    or not DATA.is_dir()
    or not Path(PYTHON).is_file()
    or not os.getenv("VS_BENCH_TEST_TASK_IMAGE"),
    reason="Pinned author checkout, dataset, 3.10 runtime and Docker image required",
)


@pytest.fixture
def unavailable_policy():
    class Unavailable(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Unavailable) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/responses"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture(scope="session")
def retry_task_image(tmp_path_factory):
    if os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("VS_BENCH_BUILD_TEST_IMAGE") == "1":
        return build_task_image(tmp_path_factory.mktemp("vs-bench-task"))
    existing = os.getenv("VS_BENCH_TEST_TASK_IMAGE")
    if existing:
        return existing
    pytest.skip("Set VS_BENCH_BUILD_TEST_IMAGE=1 to provision the Docker test image locally")


@pytest.mark.parametrize("max_errors", [2, 5])
def test_gym_run_routes_author_calls_and_preserves_length_retry(unavailable_policy, retry_task_image, max_errors):
    # One synthetic example keeps the transport test independent of the benchmark parquet release.
    raw = {
        "prompt": {
            "system": "Play Kuhn Poker.",
            "observation": "You hold the jack.",
            "action": "Choose PASS or BET.",
            "image_path": [
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jf9sAAAAASUVORK5CYII="
            ],
        },
        "next_action": [0],
        "next_legal_actions": '{"0":"<PASS>","1":"<BET>"}',
    }
    prepared = convert_row("reasoning", "kuhn_poker", 0, raw)
    prepared["responses_create_params"]["top_p"] = 0.75
    legal = json.loads(raw["next_legal_actions"])
    answer = json.dumps({"action": legal[str(raw["next_action"][0])]})
    model_calls = []

    async def policy_post(**kwargs):
        model_calls.append(kwargs)
        if len(model_calls) == 1:
            async with ClientSession() as session:
                reply = await session.post(unavailable_policy, json=kwargs["json"].model_dump(mode="json"))
                await reply.read()
                return reply
        truncated = len(model_calls) == 2
        result = {
            "id": f"resp-{len(model_calls)}",
            "created_at": 0,
            "model": "test",
            "object": "response",
            "status": "incomplete" if truncated else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if truncated else None,
            "output": [
                {
                    "id": "message",
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                    "content": [{"type": "output_text", "text": "" if truncated else answer, "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        reply = SimpleNamespace(ok=True, cookies={"policy_session": str(len(model_calls))})
        reply.read = AsyncMock(return_value=json.dumps(result).encode())
        return reply

    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    client.post = AsyncMock(side_effect=policy_post)
    config = VSBenchAgentConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="",
        name="vs_bench_reference",
        model_server={"type": "responses_api_models", "name": "policy_model"},
        author_root="/opt/vs-bench/author",
        author_python="python3",
        max_response_tokens=16384,
        max_reasoning_tokens=32000,
        max_errors=max_errors,
    )
    agent = VSBenchReferenceAgent(config=config, server_client=client)
    with episode_client(agent, task_image=retry_task_image) as (http, _):
        response = run_row(http, prepared)
        assert response.status_code == 200, response.text
        if max_errors == 2:
            assert response.json()["_ng_failure_stage"] == "agent"
            assert "reward" not in response.json()
            assert len(model_calls) == 2
            return
        assert "reward" in response.json(), response.text
        aggregate = http.post("/aggregate_metrics", json={"verify_responses": [response.json()]})
        assert aggregate.status_code == 200, aggregate.text
        metrics = aggregate.json()["agent_metrics"]
        assert metrics["vs_bench/reasoning/kuhn_poker/count"] == 1
        assert metrics["vs_bench/reasoning/kuhn_poker/accuracy"] == 1.0
        assert metrics["vs_bench/reasoning/full_coverage"] is False
    result = response.json()
    assert result["reward"] == 1.0
    assert result["author_source_variant"] == agent._author_source_variant
    assert result["action"] in raw["next_action"]
    assert result["author_model_calls"] == 3
    assert result["author_exception_types"][-1] == "MaxTokenLimit"
    requests = [call["json"].model_dump(mode="json", exclude_none=True) for call in model_calls]
    assert [req["max_output_tokens"] for req in requests] == [24192, 24192, 48384]
    assert requests[0]["input"] == requests[1]["input"] == requests[2]["input"]
    assert [req["temperature"] for req in requests] == [1.0, 1.0, 1.0]
    assert [req["top_p"] for req in requests] == [0.75, 0.75, 0.75]
    assert model_calls[2]["cookies"]["policy_session"] == "2"
    assert result["response"]["usage"] is None


@requires_perception_assets
def test_perception_agent_routes_unmodified_author_answer_to_scorer(monkeypatch):
    from resources_servers.vs_bench_reference.app import VSBenchReferenceServer

    validate_source(DATA, ("perception",), ("kuhn_poker",))

    raw = next(pq.ParquetFile(DATA / "perception/kuhn_poker.parquet").iter_batches(batch_size=1)).to_pylist()[0]
    prepared = convert_row("perception", "kuhn_poker", 0, raw)

    async def score_fixture_only(_server, metadata, answer, access):
        # The standalone perception smoke covers the real verifier sandbox.
        assert access is not None
        assert answer == "{}"
        worker = Path(__file__).resolve().parents[3] / "benchmarks/vs_bench/reference_perception_score.py"
        proc = await asyncio.create_subprocess_exec(
            PYTHON,
            str(worker),
            str(AUTHOR),
            str(DATA),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate(
            json.dumps({"game": metadata["game"], "row_index": metadata["row_index"], "answer": answer}).encode()
        )
        assert proc.returncode == 0, err.decode()
        return json.loads(out)

    monkeypatch.setattr(VSBenchReferenceServer, "score_perception", score_fixture_only)
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    agent = VSBenchReferenceAgent(
        config=VSBenchAgentConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="",
            name="vs_bench_reference",
            model_server={"type": "responses_api_models", "name": "policy_model"},
            resources_server={"type": "resources_servers", "name": "resource"},
            author_root=str(AUTHOR),
            author_python=PYTHON,
            max_response_tokens=16384,
            max_reasoning_tokens=32000,
        ),
        server_client=client,
    )

    async def post(**kwargs):
        result = {
            "id": "fixture",
            "created_at": 0,
            "model": "test",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "id": "message",
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                    "content": [{"type": "output_text", "text": "{}", "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        reply = SimpleNamespace(ok=True, cookies={})
        reply.read = AsyncMock(return_value=json.dumps(result).encode())
        return reply

    client.post = AsyncMock(side_effect=post)
    with episode_client(agent) as (http, resource):
        response = run_row(http, prepared)
        resource._author_source_variant = (
            "upstream" if agent._author_source_variant == "kaz_numpy_labels_v1" else "kaz_numpy_labels_v1"
        )
        mismatched = run_row(http, prepared, index=1)
    assert response.status_code == 200, response.text
    assert response.json()["reward"] == 0.0
    assert response.json()["author_model_calls"] == 1
    assert response.json()["author_source_variant"] == agent._author_source_variant
    assert mismatched.json()["_ng_failure_stage"] == "verification"
