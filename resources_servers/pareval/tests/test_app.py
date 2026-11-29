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

"""Tests for the pareval resources server. Grading is faked at run_verification_sandbox: nothing is built or run."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.core import PROVIDER_UNAVAILABLE, VERIFIER_ERROR, NeMoGymResponse
from nemo_gym.sandbox import SandboxCapabilities
from nemo_gym.verification import RUNNER_FILE, SandboxVerificationError
from resources_servers.pareval import app as pareval_app
from resources_servers.pareval.app import (
    PareValConfig,
    PareValResourcesServer,
    PareValRunnerResult,
    PareValVerifyRequest,
    extract_function_body,
    grading_provider_options,
    patch_prompt,
)


EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "example.jsonl"
REPO_ROOT = Path(__file__).resolve().parents[3]
VERIFIED_HTTPS = {"domain": "https://opensandbox.invalid", "tls_verify": True}
ENFORCED = {"enforces_network_policy": True}
OPENSANDBOX = {"opensandbox": {"connection": VERIFIED_HTTPS, "networking": ENFORCED}}
DENY_ALL = {"network_policy": {"defaultAction": "deny", "egress": []}}
PROMPT = "/* Return the sum of x.\n   Use OpenMP to compute in parallel.\n*/\nint sum(std::vector<int> const& x) {"


def make_server(**overrides: object) -> PareValResourcesServer:
    fields = {
        "host": "127.0.0.1",
        "port": 8080,
        "entrypoint": "",
        "name": "pareval",
        "sandbox_provider": OPENSANDBOX,
        "sandbox_config": {"image": "pareval-sandbox:test", "resources": {"cpu": 8}},
        "inconclusive_verification_retries": 1,
        **overrides,
    }
    return PareValResourcesServer(config=PareValConfig(**fields), server_client=MagicMock(spec=ServerClient))


def example_rows() -> list[dict]:
    return [json.loads(line) for line in EXAMPLES.read_text(encoding="utf-8").splitlines()]


def make_request(text: str, model: str = "omp") -> PareValVerifyRequest:
    row = next(row for row in example_rows() if row["verifier_metadata"]["parallelism_model"] == model)
    return PareValVerifyRequest(
        responses_create_params=row["responses_create_params"],
        verifier_metadata=row["verifier_metadata"],
        response=NeMoGymResponse(
            id="resp-1",
            object="response",
            created_at=0.0,
            model="policy",
            output=[
                {
                    "id": "msg-1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "annotations": [], "text": text}],
                }
            ],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=False,
        ),
    )


def runner_result(*, build_returncode: int = 0, runs: list[tuple[str, int, bool | None]]) -> PareValRunnerResult:
    return PareValRunnerResult(
        build_returncode=build_returncode,
        build_log_tail="error: expected ';'" if build_returncode else "",
        runs=[{"config": c, "returncode": rc, "valid": valid, "time_s": 0.1} for c, rc, valid in runs],
        run_log_tail="",
    )


REPLY = "```cpp\nint total = 0;\nfor (int v : x) total += v;\nreturn total;\n}\n```"


def test_patch_prompt_marks_the_signature_no_inline() -> None:
    patched = patch_prompt(PROMPT)
    assert patched.splitlines()[-1] == "int NO_INLINE sum(std::vector<int> const& x) {"
    assert patched.splitlines()[:-1] == PROMPT.splitlines()[:-1]


def test_extract_takes_the_last_fenced_block() -> None:
    reply = "```cpp\nreturn -1;\n}\n```\nBetter:\n```cpp\nreturn 0;\n}\n```"
    assert extract_function_body(PROMPT, reply) == "return 0;\n}"


def test_extract_drops_a_repeated_signature_and_closes_the_function() -> None:
    reply = "```cpp\nint sum(std::vector<int> const& x) {\n    if (x.empty()) { return 0; }\n    return x[0];\n```"
    assert extract_function_body(PROMPT, reply) == "\n    if (x.empty()) { return 0; }\n    return x[0];\n}"


def test_extract_drops_a_repeated_prompt() -> None:
    assert extract_function_body(PROMPT, f"```cpp\n{PROMPT}\nreturn 1;\n}}\n```") == "\nreturn 1;\n}"


def test_extract_uses_the_whole_reply_without_a_fence() -> None:
    assert extract_function_body(PROMPT, "return 2;") == "return 2;\n}"


def test_extract_ignores_reasoning() -> None:
    reply = "<think>```cpp\nreturn 9;\n}\n```</think>\n```cpp\nreturn 3;\n}\n```"
    assert extract_function_body(PROMPT, reply) == "return 3;\n}"
    assert extract_function_body(PROMPT, "reasoning without an opening tag</think>return 4;") == "return 4;\n}"


@pytest.mark.parametrize("reply", ["", "  \n", "<think>only reasoning</think>"])
def test_extract_returns_none_without_text(reply: str) -> None:
    assert extract_function_body(PROMPT, reply) is None


async def test_full_reward_when_every_run_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    grade = AsyncMock(return_value=runner_result(runs=[("1", 0, True), ("4", 0, True), ("8", 0, True)]))
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", grade)
    server = make_server()
    response = await server.verify(make_request(REPLY))

    assert response.reward == 1.0
    assert response.outcome == "passed"
    assert response.mask_sample is False and response.evaluation_completed is True
    kwargs = grade.await_args.kwargs
    request = kwargs["request"]
    task = make_request(REPLY).verifier_metadata
    assert request["source"] == patch_prompt(task.prompt) + "\n" + response.extracted_code
    assert request["configs"] == ["1", "4", "8"]
    assert (request["name"], request["problem_type"], request["problem_size"]) == (
        task.name,
        task.problem_type,
        task.problem_size,
    )
    assert next(iter(kwargs["provider"])) == "opensandbox"
    assert kwargs["config"].image == "pareval-sandbox:test"
    assert kwargs["config"].provider_options == DENY_ALL
    assert kwargs["exec_timeout_s"] == 300 + 300 * 3 + 120
    assert set(kwargs["files"]) == {RUNNER_FILE}
    assert kwargs["metadata"]["nemo_gym_server"] == "pareval"


@pytest.mark.parametrize(
    ("runs", "why"),
    [
        ([("1", 0, True), ("4", 0, False)], "a run printed Validation: FAIL"),
        ([("1", 0, True), ("4", 124, None)], "a run timed out"),
        ([("1", 0, True), ("4", 0, None)], "a run printed no Validation line"),
        ([("1", 0, True), ("4", 0, True)], "the runner stopped before the last configuration"),
        ([("1", 0, True), ("4", 1, True), ("8", 0, True)], "a run exited nonzero"),
    ],
)
async def test_zero_reward_when_a_run_fails(
    monkeypatch: pytest.MonkeyPatch, runs: list[tuple[str, int, bool | None]], why: str
) -> None:
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", AsyncMock(return_value=runner_result(runs=runs)))
    response = await make_server().verify(make_request(REPLY))

    assert response.reward == 0.0, why
    assert response.outcome == "run_failed"
    assert response.mask_sample is False and response.failure_kind is None


async def test_zero_reward_when_the_build_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    result = runner_result(build_returncode=1, runs=[])
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", AsyncMock(return_value=result))
    response = await make_server().verify(make_request(REPLY, model="kokkos"))

    assert response.reward == 0.0
    assert response.outcome == "build_failed"
    assert response.build_log_tail == "error: expected ';'"
    assert response.mask_sample is False


async def test_empty_reply_scores_zero_without_a_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    grade = AsyncMock()
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", grade)
    response = await make_server().verify(make_request(""))

    assert response.reward == 0.0
    assert response.outcome == "no_code"
    assert response.mask_sample is False
    grade.assert_not_awaited()


async def test_sandbox_failure_masks_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    grade = AsyncMock(side_effect=SandboxVerificationError(PROVIDER_UNAVAILABLE, "sandbox start failed"))
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", grade)
    response = await make_server(inconclusive_verification_retries=2).verify(make_request(REPLY))

    assert grade.await_count == 3
    assert response.reward == 0.0
    assert response.mask_sample is True
    assert response.evaluation_completed is False
    assert response.failure_kind == PROVIDER_UNAVAILABLE
    assert response.failure_reason == "sandbox start failed"
    assert response.outcome is None


async def test_sandbox_failure_retries_on_a_fresh_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    grade = AsyncMock(
        side_effect=[
            SandboxVerificationError(VERIFIER_ERROR, "runner failed"),
            runner_result(runs=[("1", 0, True)]),
        ]
    )
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", grade)
    response = await make_server().verify(make_request(REPLY, model="serial"))

    assert grade.await_count == 2
    assert response.reward == 1.0
    assert response.mask_sample is False


@pytest.mark.parametrize(
    ("model", "configs"),
    [
        ("serial", ["1"]),
        ("omp", ["1", "4", "8"]),
        ("mpi", ["1", "2", "4"]),
        ("mpi+omp", ["1x8", "2x4"]),
        ("kokkos", ["1", "8"]),
    ],
)
async def test_every_model_runs_its_configurations(
    monkeypatch: pytest.MonkeyPatch, model: str, configs: list[str]
) -> None:
    grade = AsyncMock(return_value=runner_result(runs=[(c, 0, True) for c in configs]))
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", grade)
    response = await make_server().verify(make_request(REPLY, model=model))

    assert grade.await_args.kwargs["request"]["configs"] == configs
    assert grade.await_args.kwargs["request"]["parallelism_model"] == model
    assert response.reward == 1.0


def test_a_safe_deployment_gets_the_providers_no_network_policy() -> None:
    # The real OpenSandbox provider class writes the policy; nothing connects.
    assert grading_provider_options(OPENSANDBOX, {}) == DENY_ALL
    assert make_server().setup_webserver() is not None


@pytest.mark.parametrize(
    ("provider", "provider_options", "refusal"),
    [
        ({"local": {}}, {}, "only in opensandbox sandboxes"),
        ({"docker": {}}, {}, "only in opensandbox sandboxes"),
        ({"opensandbox": {}, "docker": {}}, {}, "exactly one provider key"),
        ({"opensandbox": None}, {}, "exactly one opensandbox block"),
        ({"opensandbox": {"connection": {"domain": "opensandbox.invalid", "tls_verify": True}}}, {}, "verified HTTPS"),
        (
            {"opensandbox": {"connection": {"domain": "http://opensandbox.invalid", "tls_verify": True}}},
            {},
            "verified HTTPS",
        ),
        (
            {"opensandbox": {"connection": {"domain": "opensandbox.invalid", "protocol": "http", "tls_verify": True}}},
            {},
            "verified HTTPS",
        ),
        (
            {
                "opensandbox": {
                    "connection": {"domain": "http://opensandbox.invalid", "protocol": "https", "tls_verify": True}
                }
            },
            {},
            "verified HTTPS",
        ),
        ({"opensandbox": {"connection": {**VERIFIED_HTTPS, "tls_verify": False}}}, {}, "verified HTTPS"),
        ({"opensandbox": {"connection": {**VERIFIED_HTTPS, "tls_verify": "true"}}}, {}, "verified HTTPS"),
        ({"opensandbox": {"connection": VERIFIED_HTTPS}}, {}, "does not declare"),
        (
            {"opensandbox": {"connection": VERIFIED_HTTPS, "networking": {"enforces_network_policy": False}}},
            {},
            "does not declare",
        ),
        (OPENSANDBOX, DENY_ALL, "remove network_policy"),
        (OPENSANDBOX, {"network_policy": {"defaultAction": "allow"}}, "remove network_policy"),
    ],
)
async def test_unsafe_sandbox_settings_are_refused_before_any_grade(
    monkeypatch: pytest.MonkeyPatch, provider: dict, provider_options: dict, refusal: str
) -> None:
    grade = AsyncMock()
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", grade)
    sandbox_config = {"image": "pareval-sandbox:test", "provider_options": provider_options}
    with pytest.raises(ValueError, match=refusal):
        make_server(sandbox_provider=provider, sandbox_config=sandbox_config).setup_webserver()
    with pytest.raises(ValueError, match=refusal):
        await make_server(sandbox_provider=provider, sandbox_config=sandbox_config).verify(make_request(REPLY))
    grade.assert_not_awaited()


def test_the_shipped_opensandbox_defaults_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused-by-this-test")
    monkeypatch.delenv("OPENSANDBOX_DOMAIN", raising=False)
    shipped = OmegaConf.load(REPO_ROOT / "nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml")
    block = OmegaConf.to_container(shipped.sandbox.opensandbox, resolve=True)
    with pytest.raises(ValueError, match="verified HTTPS"):
        grading_provider_options({"opensandbox": block}, {})
    verified = {**block, "connection": {**block["connection"], **VERIFIED_HTTPS}}
    with pytest.raises(ValueError, match="does not declare"):
        grading_provider_options({"opensandbox": verified}, {})


async def test_grading_runs_with_the_policy_the_provider_wrote(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []

    class RecordingProvider:
        """Stands in for the OpenSandbox provider class and records what the server asks of it."""

        def __init__(self, **config: object) -> None:
            calls.append(("construct", config))
            self.capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "no_network"}))

        def network_options(self, rule: str, hosts: tuple, provider_options: dict) -> dict:
            calls.append(("network_options", rule, tuple(hosts), dict(provider_options)))
            return {**provider_options, "network_policy": {"written": "by the provider"}}

    def provider_class(name: str) -> type:
        calls.append(("provider_class", name))
        return RecordingProvider

    monkeypatch.setattr(pareval_app, "get_provider_class", provider_class)
    grade = AsyncMock(return_value=runner_result(runs=[("1", 0, True)]))
    monkeypatch.setattr(pareval_app, "run_verification_sandbox", grade)
    configured = {"resource_requests": {"cpu": 2}}
    server = make_server(sandbox_config={"image": "pareval-sandbox:test", "provider_options": configured})
    server.setup_webserver()
    for _ in range(2):
        assert (await server.verify(make_request(REPLY, model="serial"))).reward == 1.0

    # Resolved once, at startup, in this order; every grade then uses exactly what the provider returned.
    assert calls == [
        ("provider_class", "opensandbox"),
        ("construct", OPENSANDBOX["opensandbox"]),
        ("network_options", "no_network", (), configured),
    ]
    assert grade.await_count == 2
    for awaited in grade.await_args_list:
        assert awaited.kwargs["provider"] == OPENSANDBOX
        assert awaited.kwargs["config"].provider_options == {
            **configured,
            "network_policy": {"written": "by the provider"},
        }
        assert awaited.kwargs["config"].image == "pareval-sandbox:test"
    assert server.config.sandbox_config.provider_options == configured


def test_an_image_is_required() -> None:
    server = make_server(sandbox_config={"resources": {"cpu": 8}})
    with pytest.raises(ValueError, match="sandbox_config.image"):
        server._sandbox_target()


@pytest.mark.parametrize("field", ["omp_threads", "mpi_ranks", "mpi_omp", "kokkos_threads"])
def test_a_model_needs_at_least_one_run_configuration(field: str) -> None:
    with pytest.raises(ValidationError):
        make_server(**{field: []})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "../models"),
        ("problem_type", "sort/../x"),
        ("problem_size", '1); system("x"'),
        ("parallelism_model", "cuda"),
    ],
)
def test_malformed_task_metadata_is_rejected(field: str, value: str) -> None:
    row = example_rows()[0]
    metadata = {**row["verifier_metadata"], field: value}
    with pytest.raises(ValidationError):
        PareValVerifyRequest.model_validate({**make_request(REPLY).model_dump(), "verifier_metadata": metadata})


def test_metrics_break_down_by_parallelism_model() -> None:
    def rollout(model: str, reward: float) -> dict:
        return {"reward": reward, "verifier_metadata": {"parallelism_model": model}}

    metrics = make_server().compute_metrics([[rollout("omp", 1.0)], [rollout("omp", 0.0)], [rollout("mpi", 1.0)]])

    assert metrics["pass@1[avg-of-1]/accuracy"] == pytest.approx(100 * 2 / 3)
    assert metrics["omp/pass@1[avg-of-1]/accuracy"] == pytest.approx(50.0)
    assert metrics["mpi/pass@1[avg-of-1]/accuracy"] == pytest.approx(100.0)
    assert "omp/per_sample_aggregate" not in metrics


def test_shipped_config_keeps_the_protocol() -> None:
    raw = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs" / "pareval.yaml")
    block = OmegaConf.to_container(raw.pareval.resources_servers.pareval, resolve=True)
    config = PareValConfig(host="127.0.0.1", port=8080, name="pareval", **block)

    assert config.sandbox_provider == "sandbox"
    assert config.sandbox_config.image is None  # set per run with +pareval_sandbox_image
    assert config.sandbox_config.provider_options == {}  # the provider writes the network policy
    assert (config.build_timeout_s, config.run_timeout_s) == (300, 300)
    assert config.mpi_omp == [(1, 8), (2, 4)]
    server = PareValResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    assert [server._run_configs(model) for model in ("serial", "omp", "mpi", "mpi+omp", "kokkos")] == [
        ["1"],
        ["1", "4", "8"],
        ["1", "2", "4"],
        ["1x8", "2x4"],
        ["1", "8"],
    ]


def test_examples_cover_every_cpu_model() -> None:
    rows = example_rows()
    assert sorted(row["verifier_metadata"]["parallelism_model"] for row in rows) == sorted(
        ["serial", "omp", "mpi", "mpi+omp", "kokkos"]
    )
    for row in rows:
        PareValVerifyRequest.model_validate(
            {**make_request(REPLY).model_dump(), "verifier_metadata": row["verifier_metadata"]}
        )
