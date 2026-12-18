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

import argparse
import importlib
import json
import os
import shutil
import signal
import subprocess
import traceback
from pathlib import Path
from typing import Any

import ssa
from omegaconf import OmegaConf
from ssa.agent import StrandsResolverAgent
from ssa.callbacks.throttling import ThrottlingCallback
from ssa.conversation_manager.conversation_manager import AdaptiveConversationManager
from ssa.environments import LocalEnvironment, create_environment
from ssa.hooks import initialize_hooks
from ssa.metrics import MetricsCollector
from ssa.models import sr_model
from ssa.prompts.prompt_gen import PromptGenerator
from ssa.tools import load_tools
from strands.handlers.callback_handler import CompositeCallbackHandler


importlib.import_module("ssa.utils.monkey_patch")


class QuietCallback:
    def __call__(self, **kwargs: Any) -> None:
        pass


def _portable_execute_bash(
    environment: LocalEnvironment,
    command: str,
    workdir: str | None = None,
    timeout: float | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    timeout = environment.timeout if timeout is None else timeout
    process = subprocess.Popen(
        ["bash", "-c", command],
        cwd=workdir or environment.workdir,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        return {
            "command": command,
            "status": "error",
            "exit_code": 124,
            "output": output,
            "error": "",
        }
    return {
        "command": command,
        "status": "success" if process.returncode == 0 else "error",
        "exit_code": process.returncode,
        "output": output,
        "error": "" if process.returncode == 0 else output,
    }


def _build_config(payload: dict[str, Any], output_dir: Path):
    cfg = OmegaConf.load(Path(ssa.__file__).parent / "configs" / "default.yaml")
    cfg.max_llm_iterations = payload["max_turns"]
    cfg.env.env_type = "local"
    cfg.env.local.workdir = payload["work_dir"]
    cfg.env.timeout = payload["shell_timeout"]
    cfg.dataset.name = "gym"
    cfg.dataset.identifier = payload["rollout_id"]
    cfg.dataset.issue_description = payload["instruction"]
    cfg.agent.model = payload["model"]
    cfg.agent.prompt_tag = payload["prompt_tag"]
    cfg.agent.invoker = "openai"
    params: dict[str, Any] = {"max_tokens": payload["max_output_tokens"]}
    if payload.get("temperature") is not None:
        params["temperature"] = payload["temperature"]
    if payload.get("reasoning_effort") is not None:
        params["reasoning_effort"] = payload["reasoning_effort"]
    cfg.agent.invoker_params = OmegaConf.create(
        {
            **params,
            "use_responses_api": False,
            "cache_client": False,
            "client_args": {
                "base_url": payload["model_base_url"],
                "api_key": "gym",  # pragma: allowlist secret
                "timeout": payload["model_timeout"],
            },
        }
    )
    cfg.agent.tools = OmegaConf.create({name: None for name in payload["tools"]})
    hydra_dir = output_dir / ".hydra"
    hydra_dir.mkdir(parents=True, exist_ok=True)
    (hydra_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
    return cfg


def _prompts(cfg, payload: dict[str, Any]) -> tuple[str, str]:
    prompt_generator = PromptGenerator(base_dir=str(Path(ssa.__file__).parent / "prompts"))
    native_system = prompt_generator.get_system_prompt(
        cfg.agent.agent_id,
        prompt_tag=cfg.agent.prompt_tag,
        project_path=payload["work_dir"],
    )
    extra_system = payload.get("system_prompt")
    system_prompt = f"{native_system}\n\n{extra_system}" if extra_system else native_system
    if not payload["native_user_prompt"]:
        return system_prompt, payload["instruction"]
    user_prompt = prompt_generator.get_user_prompt(
        cfg.agent.agent_id,
        prompt_tag=cfg.agent.prompt_tag,
        project_path=payload["work_dir"],
        git_issue=payload["instruction"],
    )
    return system_prompt, user_prompt


def _run(payload: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(payload["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = _build_config(payload, output_dir)
    system_prompt, user_prompt = _prompts(cfg, payload)
    conversation_manager = AdaptiveConversationManager(
        window_size=payload["conversation_window"],
        should_truncate_results=True,
        per_turn=True,
    )
    callbacks = CompositeCallbackHandler(ThrottlingCallback(), QuietCallback())
    hooks = initialize_hooks(cfg, str(output_dir))
    model = sr_model(cfg)

    tools, tool_params = load_tools(cfg)
    environment = create_environment(cfg, str(output_dir))
    if isinstance(environment, LocalEnvironment) and shutil.which("timeout") is None:
        environment.execute_bash = _portable_execute_bash.__get__(environment, LocalEnvironment)

    with environment as env, MetricsCollector(str(output_dir)) as metrics_collector:
        agent = StrandsResolverAgent(
            system_prompt=system_prompt,
            model=model,
            tools=tools,
            conversation_manager=conversation_manager,
            hooks=hooks,
            callback_handler=callbacks,
        )
        metrics_collector.bind(agent)
        result = None
        try:
            while True:
                result = agent(user_prompt, environment=env, show_panel=False, tool_params=tool_params)
                retry_feedback = env.retry_feedback(agent, result)
                if not retry_feedback:
                    break
                user_prompt = retry_feedback
        finally:
            env.collect_submission(agent=agent, result=result)
            metrics_collector.dump(agent)

    usage = dict(agent.event_loop_metrics.accumulated_usage or {})
    return {
        "messages": agent.messages,
        "usage": usage,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.request.read_text())
    try:
        result = _run(payload)
    except BaseException as error:
        args.result.write_text(json.dumps({"error": str(error), "traceback": traceback.format_exc()}, default=str))
        raise
    args.result.write_text(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
