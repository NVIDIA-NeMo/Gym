# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
import traceback
from asyncio import Semaphore
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal, Optional, cast
from uuid import uuid4

import ray
import yaml
from fastapi import Body, FastAPI
from minisweagent.config import builtin_config_dir, get_config_path
from pydantic import ConfigDict, Field

from nemo_gym.agents import (
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.config import TASK_INDEX_KEY_NAME, ModelServerRef, get_first_server_config_dict
from nemo_gym.core import (
    AGENT_RUN_ERROR,
    FailureBoundary,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    observe_scored_despite_failure,
    restore_saved_failure_report,
    with_saved_failure_report,
)
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
from nemo_gym.sandbox import resolve_provider_config, resolve_provider_metadata
from nemo_gym.server_runtime import (
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


logger = logging.getLogger(__name__)

OPENSANDBOX_PROVIDER_NAME = "opensandbox"
OPENSANDBOX_API_KEY_ENV = "OPENSANDBOX_API_KEY"  # pragma: allowlist secret
E2B_PROVIDER_NAME = "e2b"
E2B_API_KEY_ENV = "E2B_API_KEY"  # pragma: allowlist secret
E2B_HEADERS_ENV = "NEMO_GYM_E2B_HEADERS"
E2B_API_HEADERS_ENV = "NEMO_GYM_E2B_API_HEADERS"

_SANDBOX_API_KEY_ENV_BY_PROVIDER = {
    OPENSANDBOX_PROVIDER_NAME: OPENSANDBOX_API_KEY_ENV,
    E2B_PROVIDER_NAME: E2B_API_KEY_ENV,
}
_E2B_HEADER_ENV_BY_CONNECTION_FIELD = {
    "headers": E2B_HEADERS_ENV,
    "api_headers": E2B_API_HEADERS_ENV,
}


class MiniSWEAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    env: Literal["sandbox"]
    concurrency: int
    ray_task_num_cpus: float = Field(
        default=0.25,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Ray CPUs reserved per rollout task. The default (0.25) caps concurrent rollouts at 4 per "
            "advertised Ray CPU; lower it (e.g. 0) when rollouts wait on remote sandboxes and inference."
        ),
    )
    # A sandbox name resolved from a separate provider config (e.g. "sandbox"),
    # or an inline single-key provider mapping ({provider_name: {...}}).
    sandbox_provider: Optional[str | dict[str, Any]] = None
    sandbox_spec: Optional[dict[str, Any]] = None
    sandbox_environment_kwargs: Optional[dict[str, Any]] = None
    run_golden: bool = False
    step_timeout: int = 600
    eval_timeout: int = 1800
    skip_if_exists: bool = False
    step_limit: int = 250
    tool_choice: Optional[str | dict[str, Any]] = None
    sandbox_resource_profiles: Optional[list[dict[str, str]]] = None


class MiniSWEAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    # Optional per-request policy endpoint override. External trainers that
    # route each episode through its own OpenAI-compatible URL (e.g. RL
    # trainers recording rollouts via a per-episode proxy) set these per /run;
    # when unset, the configured model_server is used, as before.
    policy_base_url: Optional[str] = None
    policy_api_key: Optional[str] = None


class MiniSWEAgentVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class MiniSWEAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


@ray.remote(
    # Rollout tasks spend nearly all their time waiting on LLM calls and
    # sandbox I/O; reserving a full CPU per task caps concurrent rollouts at
    # the Ray cluster's core count long before any real resource limit.
    num_cpus=0.25,
    scheduling_strategy="SPREAD",
    runtime_env={
        "py_executable": sys.executable,
    },
)
def runner_ray_remote(runner: Callable, params: dict[str, Any]) -> Any:
    return runner(**params)


def _json_dict_from_metadata(value: Any, *, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"responses_create_params.metadata.{field_name} must be a JSON object")


def _responses_create_params_to_model_kwargs(
    params: dict[str, Any],
    *,
    default_tool_choice: Any = None,
) -> dict[str, Any]:
    """Convert Gym Responses API rollout params into mini-swe-agent chat-completions kwargs."""
    model_kwargs: dict[str, Any] = {}
    for key in ("temperature", "top_p", "top_logprobs", "parallel_tool_calls"):
        value = params.get(key)
        if value is not None:
            model_kwargs[key] = value

    max_output_tokens = params.get("max_output_tokens")
    if max_output_tokens is not None:
        model_kwargs["max_tokens"] = max_output_tokens

    metadata = params.get("metadata") or {}
    extra_body = _json_dict_from_metadata(metadata.get("extra_body"), field_name="extra_body")
    chat_template_kwargs = _json_dict_from_metadata(
        metadata.get("chat_template_kwargs"),
        field_name="chat_template_kwargs",
    )
    if chat_template_kwargs:
        extra_body["chat_template_kwargs"] = chat_template_kwargs
    if extra_body:
        model_kwargs["extra_body"] = extra_body

    tool_choice = default_tool_choice if default_tool_choice is not None else params.get("tool_choice")
    if tool_choice == "bash":
        model_kwargs["tool_choice"] = _bash_tool_choice()
    elif tool_choice is not None and tool_choice != "auto":
        # Don't propagate "auto" — it would overwrite a more specific default
        # in the mini-swe-agent base config (e.g. swebench.yaml: tool_choice: required).
        model_kwargs["tool_choice"] = tool_choice

    return model_kwargs


def _sandbox_provider_connection(
    provider: dict[str, Any] | None,
    provider_name: str,
) -> dict[str, Any] | None:
    if provider is None:
        return None
    provider_config = provider.get(provider_name)
    if not isinstance(provider_config, dict):
        return None
    connection = provider_config.get("connection")
    if not isinstance(connection, dict):
        return None
    return connection


def _sandbox_provider_for_config_dump(provider: dict[str, Any]) -> dict[str, Any]:
    provider_for_disk = deepcopy(provider)
    for provider_name in _SANDBOX_API_KEY_ENV_BY_PROVIDER:
        connection = _sandbox_provider_connection(provider_for_disk, provider_name)
        if connection is not None:
            connection.pop("api_key", None)
    e2b_connection = _sandbox_provider_connection(provider_for_disk, E2B_PROVIDER_NAME)
    if e2b_connection is not None:
        for field_name in _E2B_HEADER_ENV_BY_CONNECTION_FIELD:
            e2b_connection.pop(field_name, None)
    return provider_for_disk


def _trajectory_without_secrets(data: dict[str, Any]) -> dict[str, Any]:
    """Drop the model API key and the sandbox provider secrets from a serialized trajectory, in place."""
    config = (data.get("info") or {}).get("config") or {}
    model_kwargs = (config.get("model") or {}).get("model_kwargs")
    if isinstance(model_kwargs, dict):
        model_kwargs.pop("api_key", None)
    environment = config.get("environment")
    if isinstance(environment, dict) and isinstance(environment.get("provider"), dict):
        # Readers need the provider identity, not its connection, registry, or runtime configuration.
        # Keep an allowlisted view so additional provider credential fields cannot enter saved trajectories.
        environment["provider"] = {name: {} for name in environment["provider"]}
    return data


def _sandbox_runtime_env(provider: dict[str, Any] | None) -> dict[str, Any]:
    runtime_env: dict[str, Any] = {"py_executable": sys.executable}
    env_vars: dict[str, str] = {}
    for provider_name, env_name in _SANDBOX_API_KEY_ENV_BY_PROVIDER.items():
        connection = _sandbox_provider_connection(provider, provider_name)
        api_key = connection.get("api_key") if connection is not None else None
        if (
            provider_name == E2B_PROVIDER_NAME
            and not api_key
            and provider is not None
            and isinstance(provider.get(provider_name), dict)
        ):
            # E2B's public SDK reads E2B_API_KEY directly. Preserve that
            # fallback when an inline config omits connection.api_key.
            api_key = os.getenv(env_name)
        if api_key:
            env_vars[env_name] = str(api_key)
    e2b_connection = _sandbox_provider_connection(provider, E2B_PROVIDER_NAME)
    if e2b_connection is not None:
        for field_name, env_name in _E2B_HEADER_ENV_BY_CONNECTION_FIELD.items():
            headers = e2b_connection.get(field_name)
            if headers:
                env_vars[env_name] = json.dumps(headers)
    if env_vars:
        runtime_env["env_vars"] = env_vars
    return runtime_env


def _restore_sandbox_provider_secrets(config: dict[str, Any]) -> None:
    provider = config.get("environment", {}).get("provider")
    provider = provider if isinstance(provider, dict) else None
    connection = _sandbox_provider_connection(provider, OPENSANDBOX_PROVIDER_NAME)
    if connection is not None and not connection.get("api_key"):
        api_key = os.getenv(OPENSANDBOX_API_KEY_ENV)
        if api_key:
            connection["api_key"] = api_key

    e2b_connection = _sandbox_provider_connection(provider, E2B_PROVIDER_NAME)
    if e2b_connection is not None:
        for field_name, env_name in _E2B_HEADER_ENV_BY_CONNECTION_FIELD.items():
            value = os.getenv(env_name)
            if value and not e2b_connection.get(field_name):
                headers = json.loads(value)
                if not isinstance(headers, dict):
                    raise ValueError(f"{env_name} must contain a JSON object")
                e2b_connection[field_name] = headers


def _bash_tool_choice() -> dict[str, Any]:
    return {"type": "function", "function": {"name": "bash"}}


def _sandbox_spec_for_instance(
    spec: dict[str, Any] | None,
    *,
    resource_profiles: list[dict[str, Any]] | None,
    instance_id: str,
) -> dict[str, Any]:
    instance_spec = dict(spec or {})
    if not resource_profiles:
        return instance_spec

    resources = dict(instance_spec.get("resources") or {})
    digest = hashlib.sha256(instance_id.encode("utf-8")).digest()
    profile = resource_profiles[int.from_bytes(digest[:4], "big") % len(resource_profiles)]
    resources.update(profile)
    instance_spec["resources"] = resources
    return instance_spec


def _swebench_config_path() -> Path:
    for candidate in (
        builtin_config_dir / "extra" / "swebench.yaml",
        builtin_config_dir / "benchmarks" / "swebench.yaml",
    ):
        if candidate.exists():
            return candidate
    return builtin_config_dir / "extra" / "swebench.yaml"


def _swebench_image_name(instance: dict[str, Any], subset: str) -> str:
    image_name = instance.get("image_name")
    if image_name:
        return str(image_name)

    instance_id = instance["instance_id"]
    if subset == "verified":
        docker_compatible_id = instance_id.replace("__", "_1776_")
        return f"docker.io/swebench/sweb.eval.x86_64.{docker_compatible_id}:latest".lower()

    docker_compatible_id = instance_id.replace("__", "_s_")
    return f"docker.io/xingyaoww/sweb.eval.x86_64.{docker_compatible_id}:latest".lower()


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def _strip_extra(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        item = item.model_dump()
    if not isinstance(item, dict):
        return {"type": "message", "role": "user", "content": str(item)}
    return {key: value for key, value in item.items() if key != "extra"}


def _split_trajectory_for_responses(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    input_messages: list[dict[str, Any]] = []
    output_items: list[dict[str, Any]] = []
    raw_responses: list[dict[str, Any]] = []
    in_initial_prompt = True

    for message in messages:
        role = message.get("role")
        if in_initial_prompt and role in {"system", "user"}:
            input_messages.append(
                {"type": "message", "role": role, "content": _message_content_to_text(message.get("content"))}
            )
            continue

        in_initial_prompt = False
        if message.get("object") == "response":
            response = _strip_extra(message)
            raw_responses.append(response)
            output_items.extend(_strip_extra(item) for item in response.get("output", []))
        elif role == "assistant":
            content = _message_content_to_text(message.get("content"))
            if content:
                output_items.append(
                    {
                        "id": message.get("id") or f"msg_{uuid4()}",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": content, "annotations": []}],
                    }
                )
            for tool_call in message.get("tool_calls") or []:
                function = tool_call.get("function") or {}
                output_items.append(
                    {
                        "id": tool_call.get("id") or f"fc_{uuid4()}",
                        "type": "function_call",
                        "name": function.get("name") or tool_call.get("name") or "",
                        "call_id": tool_call.get("id") or tool_call.get("call_id") or "",
                        "arguments": function.get("arguments") or tool_call.get("arguments") or "{}",
                    }
                )
        elif role == "tool":
            output_items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id") or message.get("call_id") or "",
                    "output": _message_content_to_text(message.get("content")),
                }
            )
        elif message.get("type") == "function_call_output":
            output_items.append(_strip_extra(message))

    return input_messages, output_items, raw_responses


def _default_response_object() -> dict[str, Any]:
    return {
        "id": f"resp_{str(uuid4())}",
        "created_at": int(time.time()),
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "object": "response",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "background": False,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "previous_response_id": None,
        "prompt": None,
        "reasoning": {
            "effort": None,
            "generate_summary": None,
            "summary": None,
        },
        "service_tier": "default",
        "status": "completed",
        "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "top_logprobs": 0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 0,
            # Unknown unless a model response's usage replaces this placeholder.
            "input_tokens_details": {"cached_tokens": None},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0,
        },
        "user": None,
        "prompt_cache_key": None,
        "safety_identifier": None,
        "store": True,
    }


def _is_resolved(instance_id: str, eval_report: dict[str, Any]) -> bool:
    try:
        if not eval_report:
            return False
        report = eval_report["eval_report"][instance_id]
        resolved = bool(report["resolved"])
        if not report.get("tests_status"):
            return False

        tests_status = report["tests_status"]
        f2f = tests_status.get("FAIL_TO_PASS", {})
        p2p = tests_status.get("PASS_TO_PASS", {})
        total_reported = (
            len(f2f.get("success", []))
            + len(f2f.get("failure", []))
            + len(p2p.get("success", []))
            + len(p2p.get("failure", []))
        )
        return resolved and total_reported > 0
    except Exception as exc:
        print(f"Error in _is_resolved: {exc}", flush=True)
        return False


def _metadata_dict(verify_response: dict[str, Any]) -> dict[str, Any]:
    metadata = verify_response.get("metadata") or {}
    return metadata if isinstance(metadata, dict) else {}


def _eval_report_map(verify_response: dict[str, Any]) -> dict[str, Any]:
    report = _metadata_dict(verify_response).get("eval_report") or {}
    return report if isinstance(report, dict) else {}


def _eval_instance_report(verify_response: dict[str, Any]) -> dict[str, Any]:
    report_map = _eval_report_map(verify_response)
    instance_id = verify_response.get("instance_id") or _metadata_dict(verify_response).get("instance_id")
    if instance_id is not None:
        report = report_map.get(str(instance_id))
        if isinstance(report, dict):
            return report

    for report in report_map.values():
        if isinstance(report, dict) and "resolved" in report:
            return report
    return {}


def _test_status_counts(verify_response: dict[str, Any]) -> dict[str, int]:
    report = _eval_instance_report(verify_response)
    tests_status = report.get("tests_status") if isinstance(report, dict) else None
    if not isinstance(tests_status, dict):
        return {}

    counts: dict[str, int] = {}
    for suite_name, suite_report in tests_status.items():
        if not isinstance(suite_report, dict):
            continue
        prefix = str(suite_name).lower()
        counts[f"{prefix}_success"] = len(suite_report.get("success") or [])
        counts[f"{prefix}_failure"] = len(suite_report.get("failure") or [])
    return counts


def _run_eval_v2(
    *,
    instance: dict[str, Any],
    env: Any,
    model_patch: str,
    instance_dir: Path,
    run_id: str,
    is_golden: bool,
) -> dict[str, Any]:
    from swebench.harness.constants import SWEbenchInstance
    from swebench.harness.docker_build import setup_logger
    from swebench.harness.grading import get_eval_report
    from swebench.harness.test_spec.test_spec import make_test_spec

    swebench_instance = cast(SWEbenchInstance, instance)
    test_spec = make_test_spec(swebench_instance)
    pred = {"instance_id": test_spec.instance_id, "model_patch": model_patch}

    instance_dir.mkdir(parents=True, exist_ok=True)
    log_file = instance_dir / f"run_instance_{run_id}.log"
    report_path = instance_dir / f"report_{run_id}.json"
    patch_file = instance_dir / f"patch_{run_id}.diff"
    patch_file.write_text(model_patch)

    logger = setup_logger(test_spec.instance_id, log_file)
    logger.info(f"DEBUG test_spec {test_spec}")
    logger.info(f"DEBUG eval_script {test_spec.eval_script}")

    if is_golden:
        env.execute(f"cat > patch.diff <<'EOF'\n{model_patch}\n\nEOF")
        env.execute("git status --porcelain")
        env.execute("git apply --check patch.diff")
        env.execute("git apply patch.diff")

    eval_script = test_spec.eval_script.replace("#!/bin/bash", "")
    result = env.execute(eval_script, is_eval=True)
    test_output = result["output"]
    returncode = result["returncode"]
    print(f"[EVAL]{test_spec.instance_id} returncode: {returncode}", flush=True)

    test_output_path = instance_dir / f"test_output_{run_id}.txt"
    test_output_path.write_text(test_output)
    print(f"[EVAL]{test_spec.instance_id} Test output written to {test_output_path}", flush=True)

    report = get_eval_report(
        test_spec=test_spec,
        prediction=pred,
        test_log_path=str(test_output_path),
        include_tests_status=True,
    )
    print(f"[EVAL]{test_spec.instance_id} Result: resolved: {report[test_spec.instance_id]['resolved']}", flush=True)

    report_path.write_text(json.dumps(report, indent=4))
    return {
        "instance_id": test_spec.instance_id,
        "model_patch": model_patch,
        "eval_report": report,
    }


def _run_mini_swe_v2(**params: Any) -> dict[str, Any]:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments import get_environment
    from minisweagent.models import get_model

    instance = params.get("instance_dict")
    if isinstance(instance, str):
        instance = json.loads(instance)
    if not isinstance(instance, dict):
        raise ValueError("mini-swe-agent v2 path requires instance_dict")

    instance = dict(instance)
    instance_id = str(params.get("instance_id") or instance["instance_id"]).lower()
    instance["instance_id"] = instance_id

    output_dir = Path(params["output"])
    instance_dir = output_dir / instance_id
    output_dir.mkdir(parents=True, exist_ok=True)
    instance_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(get_config_path(params["config"]).read_text())
    _restore_sandbox_provider_secrets(config)
    model_config = config.setdefault("model", {})
    model_config["model_class"] = "litellm"
    model_config["model_name"] = params["model"]
    model_config.setdefault("cost_tracking", "ignore_errors")
    model_kwargs = model_config.setdefault("model_kwargs", {})
    model_kwargs["base_url"] = params["base_url"]
    # Bounded retries for transient LLM-call failures (disconnects, resets):
    # without any retry a single failed call kills the whole rollout, while a
    # large value makes litellm retry silently for so long that the rollout
    # looks hung. Config-provided model_kwargs take precedence.
    model_kwargs.setdefault("num_retries", 5)
    model_kwargs.pop("api_base", None)
    max_output_tokens = model_kwargs.pop("max_output_tokens", None)
    if max_output_tokens is not None and "max_tokens" not in model_kwargs:
        model_kwargs["max_tokens"] = max_output_tokens

    environment_config = config.setdefault("environment", {})
    environment_config["image"] = _swebench_image_name(instance, params["subset"])
    environment_config["step_timeout"] = params["step_timeout"]
    environment_config["eval_timeout"] = params["eval_timeout"]
    environment_config["instance_id"] = instance_id
    environment_config["environment_class"] = (
        "responses_api_agents.mini_swe_agent_2.sandbox_environment.MiniSWESandboxEnvironment"
    )

    agent_config = config.get("agent", {})
    agent_config["step_limit"] = params["step_limit"]
    agent_config.pop("collapse_limit", None)

    run_id = f"{int(time.time())}_{uuid4()}"
    trajectory_path = instance_dir / f"{instance_id}_{run_id}.traj.json"
    agent_config["output_path"] = trajectory_path
    env = None
    agent = None
    try:
        print(f"[EVAL]{instance_id} Creating environment...", flush=True)
        env = get_environment(environment_config)
        print(f"[EVAL]{instance_id} Environment created", flush=True)

        model = get_model(config=model_config)
        # mini-swe-agent writes model_kwargs into every saved trajectory, so the
        # policy key goes to litellm per call instead of through the model config.
        model.query = partial(model.query, api_key=params["api_key"])

        class TrajectoryAgent(DefaultAgent):
            # The agent saves the trajectory after every step and once more below, all through serialize().
            def serialize(self, *extra_dicts: Any) -> dict[str, Any]:
                return _trajectory_without_secrets(super().serialize(*extra_dicts))

        agent = TrajectoryAgent(model, env, **agent_config)

        if params["run_golden"]:
            exit_status = "Gold Patch Applied"
            model_patch = instance.get("patch", "")
            data = agent.save(None, {"messages": []})
        else:
            print(f"[EVAL]{instance_id} Running mini-swe-agent v2...", flush=True)
            info = agent.run(instance["problem_statement"])
            exit_status = info.get("exit_status", "")
            model_patch = info.get("submission", "")
            data = agent.save(
                trajectory_path,
                {"instance_id": instance_id},
            )

        print(f"[EVAL]{instance_id} Running eval", flush=True)
        eval_report = _run_eval_v2(
            instance=instance,
            env=env,
            model_patch=model_patch,
            instance_dir=instance_dir,
            run_id=run_id,
            is_golden=params["run_golden"],
        )
        print(f"[EVAL]{instance_id} Eval completed", flush=True)

        input_messages, response_output, responses = _split_trajectory_for_responses(data.get("messages", []))

        return {
            instance_id: {
                "input_messages": input_messages,
                "response_output": response_output,
                "responses": responses,
                "eval_report": eval_report,
                "exit_status": exit_status,
            }
        }
    finally:
        if env and hasattr(env, "cleanup"):
            # Off the critical path: this finally block runs before the task's
            # return value becomes fetchable, so an in-band stop() delays every
            # finished result and, on failure, re-raises over it. Orphans are
            # covered by the provider's sandbox TTL.
            threading.Thread(target=_cleanup_env_best_effort, args=(env,), daemon=True).start()


def _cleanup_env_best_effort(env: Any) -> None:
    try:
        env.cleanup()
    except Exception as e:
        print(f"[CLEANUP] best-effort sandbox teardown failed: {e}", flush=True)


def run_mini_swe_with_sandbox(**params: Any) -> Any:
    return _run_mini_swe_v2(**params)


class MiniSWEAgent(SimpleResponsesAPIAgent):
    ray_enabled = True
    config: MiniSWEAgentConfig
    sem: Semaphore = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)
        if self.config.ray_task_num_cpus > 0 and ray.is_initialized():
            cluster_cpus = float(ray.cluster_resources().get("CPU", 0.0))
            if cluster_cpus < self.config.concurrency * self.config.ray_task_num_cpus:
                max_ray_tasks = math.floor(cluster_cpus / self.config.ray_task_num_cpus)
                logger.warning(
                    "Ray cluster advertises %g CPU(s), so ray_task_num_cpus=%g caps concurrent rollouts at %d "
                    "(below concurrency=%d). Lower ray_task_num_cpus (e.g. 0) or increase Ray cluster CPUs.",
                    cluster_cpus,
                    self.config.ray_task_num_cpus,
                    max_ray_tasks,
                    self.config.concurrency,
                )

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        self.setup_session_middleware(app)
        app.post("/v1/responses")(self.responses)
        app.post("/run")(self.run)
        app.post("/aggregate_metrics")(self.aggregate_metrics)
        return app

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        metrics, _, _, max_k = compute_pass_majority_metrics(tasks)
        metrics.pop("per_sample_aggregate", None)

        all_rollouts = [rollout for task in tasks for rollout in task]
        rollout_count = len(all_rollouts)
        resolved_task_count = sum(1 for task in tasks if any(float(r.get("reward", 0.0) or 0.0) >= 1.0 for r in task))
        eval_error_count = sum(1 for rollout in all_rollouts if _metadata_dict(rollout).get("error"))
        eval_report_count = sum(1 for rollout in all_rollouts if _eval_report_map(rollout))
        tests_status_count = sum(1 for rollout in all_rollouts if _eval_instance_report(rollout).get("tests_status"))
        patch_applied_count = sum(
            1 for rollout in all_rollouts if _eval_instance_report(rollout).get("patch_successfully_applied")
        )

        metrics.update(
            {
                "task_count": len(tasks),
                "rollout_count": rollout_count,
                "max_rollouts_per_task": max_k,
                "resolved_task_count": resolved_task_count,
                "resolved_task_rate": 100.0 * resolved_task_count / len(tasks) if tasks else 0.0,
                "eval_error_rollout_count": eval_error_count,
                "eval_error_rate": 100.0 * eval_error_count / rollout_count if rollout_count else 0.0,
                "eval_report_rollout_count": eval_report_count,
                "eval_report_rate": 100.0 * eval_report_count / rollout_count if rollout_count else 0.0,
                "tests_status_rollout_count": tests_status_count,
                "tests_status_rate": 100.0 * tests_status_count / rollout_count if rollout_count else 0.0,
                "patch_applied_rollout_count": patch_applied_count,
                "patch_applied_rate": 100.0 * patch_applied_count / rollout_count if rollout_count else 0.0,
                "per_task_metrics": self._compute_per_task_eval_metrics(tasks),
            }
        )

        test_status_totals: dict[str, int] = {}
        for rollout in all_rollouts:
            for key, value in _test_status_counts(rollout).items():
                test_status_totals[key] = test_status_totals.get(key, 0) + value
        metrics.update({f"tests_status/{key}": value for key, value in sorted(test_status_totals.items())})

        return metrics

    def _compute_per_task_eval_metrics(self, tasks: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        per_task_metrics: list[dict[str, Any]] = []
        for fallback_idx, rollouts in enumerate(tasks):
            if not rollouts:
                continue

            first = rollouts[0]
            task_index = first.get(TASK_INDEX_KEY_NAME, fallback_idx)
            instance_id = first.get("instance_id") or _metadata_dict(first).get("instance_id")
            resolved_count = sum(1 for rollout in rollouts if float(rollout.get("reward", 0.0) or 0.0) >= 1.0)
            error_count = sum(1 for rollout in rollouts if _metadata_dict(rollout).get("error"))
            eval_report_count = sum(1 for rollout in rollouts if _eval_report_map(rollout))
            tests_status_count = sum(1 for rollout in rollouts if _eval_instance_report(rollout).get("tests_status"))
            patch_applied_count = sum(
                1 for rollout in rollouts if _eval_instance_report(rollout).get("patch_successfully_applied")
            )

            task_metrics: dict[str, Any] = {
                TASK_INDEX_KEY_NAME: task_index,
                "instance_id": instance_id,
                "rollout_count": len(rollouts),
                "resolved": resolved_count > 0,
                "resolved_rollout_count": resolved_count,
                "eval_error_rollout_count": error_count,
                "eval_report_rollout_count": eval_report_count,
                "tests_status_rollout_count": tests_status_count,
                "patch_applied_rollout_count": patch_applied_count,
            }

            test_status_totals: dict[str, int] = {}
            for rollout in rollouts:
                for key, value in _test_status_counts(rollout).items():
                    test_status_totals[key] = test_status_totals.get(key, 0) + value
            task_metrics.update({f"tests_status/{key}": value for key, value in sorted(test_status_totals.items())})
            per_task_metrics.append(task_metrics)

        return per_task_metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key_metrics: dict[str, Any] = {}
        key_metrics.update(highest_k_metrics(agent_metrics, "pass@{k}", score_names=["accuracy"]))
        key_metrics.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=["accuracy"]))
        for key in (
            "mean/reward",
            "resolved_task_count",
            "task_count",
            "resolved_task_rate",
            "eval_error_rate",
            "tests_status_rate",
        ):
            if key in agent_metrics:
                key_metrics[key] = agent_metrics[key]
        return key_metrics

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        raise NotImplementedError

    async def run(self, body: MiniSWEAgentRunRequest) -> MiniSWEAgentVerifyResponse:
        # This custom /run route can use a caller's endpoint without going through Gym's URL builder.
        if body.model_sampling is not None:
            self._check_row_reasoning_effort(body.model_sampling.reasoning_effort)
        async with self.sem:
            model_server_name = self.config.model_server.name
            global_config_dict = self.server_client.global_config_dict

            model_server_config = get_first_server_config_dict(
                global_config_dict,
                model_server_name,
            )

            policy_model_name = global_config_dict["policy_model_name"]

            ##### MINI-SWE-AGENT CONFIG #####
            subset = body.subset
            split = body.split
            workers = 1
            run_golden = self.config.run_golden
            if body.policy_base_url:
                # The caller owns routing (and any per-rollout correlation) for
                # its own endpoint; the ng-rollout capture prefix only applies
                # to the built-in model server.
                base_url = body.policy_base_url
            else:
                base_url = f"http://{model_server_config['host']}:{model_server_config['port']}"
                base_url = f"{self.base_url_for_run(base_url, body)}/v1"
            api_key = body.policy_api_key or "dummy_key"
            model_name = f"hosted_vllm/{policy_model_name}"
            step_timeout = self.config.step_timeout
            eval_timeout = self.config.eval_timeout
            step_limit = self.config.step_limit

            instance_id = body.instance_id

            mini_swe_config_path = _swebench_config_path()
            config = yaml.safe_load(get_config_path(mini_swe_config_path).read_text())
            responses_create_params_dict = body.responses_create_params.model_dump(exclude_none=True)

            default_model_kwargs = config["model"]["model_kwargs"]
            temperature = (
                body.responses_create_params.temperature
                if body.responses_create_params.temperature is not None
                else default_model_kwargs["temperature"]
            )
            top_p = (
                body.responses_create_params.top_p
                if body.responses_create_params.top_p is not None
                else default_model_kwargs.get("top_p", None)
            )
            model_kwargs = _responses_create_params_to_model_kwargs(
                responses_create_params_dict,
                default_tool_choice=self.config.tool_choice,
            )
            if model_kwargs:
                config.setdefault("model", {}).setdefault("model_kwargs", {}).update(model_kwargs)

            output_file_dir = f"{Path.cwd()}/results/{subset}/{policy_model_name}"
            config_path = mini_swe_config_path
            should_write_config = bool(model_kwargs)
            if self.config.sandbox_provider is None:
                raise ValueError("mini_swe_agent_2 requires sandbox_provider")
            resolved_sandbox_provider = resolve_provider_config(self.config.sandbox_provider, global_config_dict)
            provider_default_metadata = resolve_provider_metadata(self.config.sandbox_provider, global_config_dict)
            config.setdefault("environment", {}).update(self.config.sandbox_environment_kwargs or {})
            config["environment"]["provider"] = _sandbox_provider_for_config_dump(resolved_sandbox_provider)
            instance_spec = _sandbox_spec_for_instance(
                self.config.sandbox_spec,
                resource_profiles=self.config.sandbox_resource_profiles,
                instance_id=instance_id,
            )
            if provider_default_metadata:
                # Provider defaults first; the agent's own spec metadata wins on conflict.
                instance_spec["metadata"] = {**provider_default_metadata, **(instance_spec.get("metadata") or {})}
            config["environment"]["spec"] = instance_spec
            should_write_config = True

            if should_write_config:
                config_output_dir = Path(output_file_dir) / "_configs"
                config_output_dir.mkdir(parents=True, exist_ok=True)
                config_path = config_output_dir / f"{instance_id}.sandbox.yaml"
                # Repeats of one instance share this path and rewrite it per
                # rollout; replace atomically so a reader never sees it empty.
                tmp_path = config_path.with_name(f"{config_path.name}.{uuid4().hex}.tmp")
                tmp_path.write_text(yaml.safe_dump(config, sort_keys=False))
                os.replace(tmp_path, config_path)

            if self.config.skip_if_exists:
                if Path(f"{output_file_dir}/{instance_id}/{instance_id}.json").exists():
                    with open(f"{output_file_dir}/{instance_id}/{instance_id}.json", "r") as f:
                        print(f"Skipping {instance_id} because it already exists")
                        # The events observed when it ran are restored, so a cached crash is still recorded.
                        saved = restore_saved_failure_report(json.loads(f.read()))
                        verify_response = MiniSWEAgentVerifyResponse.model_validate(saved)
                    return verify_response

            #### RUN MINI-SWE-AGENT #####
            try:
                params = dict(
                    subset=subset,
                    split=split,
                    workers=workers,
                    output=output_file_dir,
                    model=model_name,
                    api_key=api_key,
                    base_url=base_url,
                    env="sandbox",
                    run_golden=run_golden,
                    instance_id=instance_id,
                    config=config_path,
                    # TODO: add this later
                    instance_dict=body.model_dump(),
                    responses_create_params=json.dumps(responses_create_params_dict),
                    step_timeout=step_timeout,
                    eval_timeout=eval_timeout,
                    step_limit=step_limit,
                )
                ray_options: dict[str, Any] = {"num_cpus": self.config.ray_task_num_cpus}
                runtime_env = _sandbox_runtime_env(resolved_sandbox_provider)
                if runtime_env.get("env_vars"):
                    ray_options["runtime_env"] = runtime_env
                future = runner_ray_remote.options(**ray_options).remote(run_mini_swe_with_sandbox, params)
                # Ray ObjectRefs are awaitable: park on the event loop instead
                # of pinning a thread in asyncio's default executor (capped at
                # min(32, cpu+4) workers). With the thread-blocking ray.get,
                # at most ~32 rollouts can be waiting on results at once and
                # every other finished task queues behind them.
                result = await future
                result = result[instance_id]
                input_messages = result["input_messages"]
                response_output = result["response_output"]
                responses = result["responses"]
                reward = 1.0 if _is_resolved(instance_id, result["eval_report"]) else 0.0

            except Exception as e:
                error_info = {"error": str(e), "traceback": traceback.format_exc()}
                print(f"Error running mini-swe-agent: {e}\n{error_info['traceback']}", flush=True)
                # The reward stays 0; the rollout is recorded as scored despite the failed run.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_RUN_ERROR,
                    failure_reason=f"The mini-swe-agent run failed and the rollout was scored 0: {type(e).__name__}: {e}",
                    stage="agent",
                )
                result = {"eval_report": error_info}
                input_messages = []
                response_output = []
                responses = []
                reward = 0.0

            body.responses_create_params.input = input_messages
            response = _default_response_object()
            if responses:
                response.update(dict(responses[-1]))
            response.pop("extra", None)
            response["model"] = policy_model_name
            response["temperature"] = temperature
            response["top_p"] = top_p
            response["output"] = response_output

            verify_response = MiniSWEAgentVerifyResponse(
                responses_create_params=body.responses_create_params,
                reward=reward,
                response=response,
                instance_id=instance_id,
                metadata=result.get("eval_report", {}) if result else {},
            )

            output_path = Path(f"{output_file_dir}/{instance_id}")
            output_path.mkdir(parents=True, exist_ok=True)

            with open(f"{output_file_dir}/{instance_id}/{instance_id}.json", "w") as f:
                json.dump(with_saved_failure_report(verify_response.model_dump()), f)

            return verify_response


if __name__ == "__main__":
    MiniSWEAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = MiniSWEAgent.run_webserver()  # noqa: F401
