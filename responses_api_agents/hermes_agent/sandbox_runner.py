# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one Hermes conversation inside a Gym sandbox."""

from __future__ import annotations

import json
import os
import signal
import sys
import traceback
from pathlib import Path
from typing import Any
from uuid import uuid4


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)


_MODEL_API_KEY = "gym"
_COMPRESSION_CONFIG_KEY = "compression"
_OBSERVER_PLUGIN = "gym-observer"


def _use_model_server(base_url: str, api_key: str = _MODEL_API_KEY) -> None:
    """Point every model client Hermes builds in this process at the Gym Model Server.

    The root agent and its iteration-limit summary share one client, delegated children inherit the
    parent's base URL. Compression's auxiliary client is configured in the episode's config.yaml.
    """
    os.environ["OPENAI_BASE_URL"] = base_url
    os.environ["OPENAI_API_KEY"] = api_key


def _install_observer_plugin(hermes_home: Path, config: dict[str, Any]) -> None:
    """Register the observer for Hermes' documented `post_api_request` hook, as a plugin of this session's home."""
    module = f"{__package__}.sandbox_observer" if __package__ else "sandbox_observer"
    plugin = hermes_home / "plugins" / _OBSERVER_PLUGIN
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(
        f"name: {_OBSERVER_PLUGIN}\nversion: 1.0.0\ndescription: Records which response requested each tool call\n"
        "provides_hooks: [post_api_request]\n"
    )
    (plugin / "__init__.py").write_text(
        "def register(ctx):\n"
        f"    from {module} import on_model_response\n\n"
        '    ctx.register_hook("post_api_request", on_model_response)\n'
    )
    config["plugins"] = {"enabled": [_OBSERVER_PLUGIN]}


def _add_packed_programs_to_path() -> list[str]:
    """Put the programs packed with this interpreter last on PATH, and return each one's name, version and platform.

    The model's terminal commands inherit this PATH. Hermes also puts the user's tools first there, but its own file
    search always runs its pinned ripgrep. Here that search runs the task image's ripgrep if it has one.
    """
    programs = Path(sys.prefix) / "hermes-programs"
    # Only a runtime that Gym packed has them, not Hermes installed on the agent server's host.
    if not programs.is_dir():
        return []
    packed = json.loads((programs / "programs.json").read_text())
    directories = [str(programs / directory) for program in packed.values() for directory in program["path"]]
    os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", os.defpath), *directories])
    return [program["entry"] for program in packed.values()]


def _install_request_gzip(model_base_url: str, context_compression_base_url: str) -> None:
    if __package__:
        from .request_gzip import install_request_gzip
    else:
        from request_gzip import install_request_gzip

    install_request_gzip(model_base_url)
    if context_compression_base_url != model_base_url:
        install_request_gzip(context_compression_base_url)


def _connect_mcp_servers(required: list[str]) -> None:
    """Refresh this episode's MCP tools and verify that every required server connected."""
    from tools.mcp_tool_discovery import discover_mcp_tools, get_mcp_status

    discover_mcp_tools()
    connected = {server["name"] for server in get_mcp_status() if server["connected"]}
    missing = sorted(set(required) - connected)
    if missing:
        raise RuntimeError("Required MCP servers did not connect: " + ", ".join(missing))


def _run(payload: dict[str, Any], session_dir: Path, *, output_path: Path | None = None) -> dict[str, Any]:
    # Hermes reads .env/config and caches state paths at import time. Configure its session home before any
    # harness imports, including sibling modules that may import Hermes transitively; preserve the task's HOME.
    hermes_home = session_dir / "hermes-home"
    hermes_home.mkdir(parents=True, exist_ok=True)
    import hermes_yaml as yaml

    api_key = payload.get("api_key", _MODEL_API_KEY)
    config = yaml.safe_load(payload["config_yaml"]) or {}
    config.setdefault("tools", {}).setdefault("tool_search", {})["enabled"] = "off"
    if any(
        isinstance(content, list)
        for content in [payload["user_message"], *(m.get("content") for m in payload["history"])]
    ):
        # Gym validated these input parts and the model route owns the capability decision.
        model_config = config.get("model")
        if not isinstance(model_config, dict):
            model_config = {"default": payload["model"]}
            config["model"] = model_config
        model_config["supports_vision"] = True
    config.setdefault("auxiliary", {})[_COMPRESSION_CONFIG_KEY] = {
        "provider": "custom",
        "base_url": payload.get("compression_model_base_url", payload["model_base_url"]),
        "api_key": api_key,
        "model": payload["model"],
    }
    _install_observer_plugin(hermes_home, config)
    (hermes_home / "config.yaml").write_text(yaml.safe_dump(config))
    os.environ["HERMES_HOME"] = str(hermes_home)
    os.environ["TERMINAL_ENV"] = payload.get("terminal_backend", "local")
    os.environ["TERMINAL_TIMEOUT"] = str(payload["terminal_timeout"])
    packed_programs = _add_packed_programs_to_path()
    if payload.get("gzip_requests_enabled"):
        _install_request_gzip(payload["model_base_url"], config["auxiliary"][_COMPRESSION_CONFIG_KEY]["base_url"])
    _use_model_server(payload["model_base_url"], api_key)

    try:
        from .model_kwargs import configure_model_calls, retained_terminal_response_id
        from .sandbox_observer import SESSION_TOKEN_COUNTERS, SandboxHermesObserver
    except ImportError:
        from model_kwargs import configure_model_calls, retained_terminal_response_id
        from sandbox_observer import SESSION_TOKEN_COUNTERS, SandboxHermesObserver
    from run_agent import AIAgent
    from tools.delegate_tool_config import gateway_delegation_inline_scope

    if payload["mcp_servers"]:
        _connect_mcp_servers(payload["required_mcp_servers"])

    # Hermes runs top-level delegations in the background and delivers their results between turns, which a
    # one-turn run never reaches. The joined delegate_task finishes its children inside the tool call.
    effort = payload.get("reasoning_effort")
    reasoning_config = {"enabled": effort != "none"}
    if effort and effort != "none":
        reasoning_config["effort"] = effort
    with gateway_delegation_inline_scope(True):
        agent = AIAgent(
            base_url=payload["model_base_url"],
            api_key=api_key,
            model=payload["model"],
            provider="custom",
            api_mode="chat_completions",
            request_overrides={"temperature": payload["temperature"]} if payload["temperature"] is not None else {},
            reasoning_config=reasoning_config,
            skip_background_review=True,
            max_iterations=payload["max_turns"],
            max_tokens=payload["max_tokens"],
            enabled_toolsets=payload["enabled_toolsets"],
            disabled_toolsets=payload["disabled_toolsets"],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            save_trajectories=False,
        )
    configure_model_calls(
        agent,
        preserve_reasoning_history=payload["chat_template_kwargs_enabled"],
        model_call_timeout_seconds=payload.get("model_call_timeout_seconds"),
        retain_inline_tokens_on_tool_id_change=payload.get("retain_inline_tokens_on_tool_id_change", False),
    )
    observer = SandboxHermesObserver().instrument(agent, capture_summaries=True)
    result = None
    error = None
    stop_reason = None
    runtime = {
        "hostname": os.uname().nodename,
        "pid": os.getpid(),
        "python": sys.executable,
        "packed_programs": packed_programs,
    }

    def progress() -> dict[str, Any]:
        return {
            "completed": False,
            "interrupted": True,
            "stop_reason": stop_reason,
            "messages": getattr(agent, "_session_messages", [])
            or [*payload["history"], {"role": "user", "content": payload["user_message"]}],
        }

    def interrupt(*_: object) -> None:
        nonlocal stop_reason
        # In the sandbox, close publishes this marker before signalling the supervisor and a deadline does not.
        # The host worker has no deadline of its own, so its SIGTERM is always a cancellation.
        stop_request_path = payload.get("stop_request_path")
        stop_reason = "wall_time" if stop_request_path and not Path(stop_request_path).exists() else "cancelled"
        # Save first: a blocked tool or API call may not unwind before the hard cleanup.
        if output_path is not None:
            partial = progress()
            _write_atomic(
                output_path,
                {"result": partial, "observations": observer.finish(partial, None), "runtime": runtime},
            )
        agent.interrupt("sandbox cancellation" if stop_reason == "cancelled" else "sandbox timeout")

    previous_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        result = agent.run_conversation(
            payload["user_message"],
            payload["system_message"],
            payload["history"],
            task_id=payload["agent_session_id"],
        )
        if getattr(agent, "_gym_iteration_limit_reached", False):
            result.setdefault("stop_reason", "max_iterations")
    except BaseException as exception:
        if stop_reason is not None:
            result = progress()
        else:
            error = exception
            setattr(exception, "_sandbox_observations", observer.finish(result, error))
            raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    if stop_reason is not None and not result.get("failed"):
        result = {**result, "completed": False, "interrupted": True, "stop_reason": stop_reason}
    # Hermes omits aggregates on early returns. Preserve its actual counters, including zero
    # before any completed call, without manufacturing usage absent from the runtime.
    result = dict(result)
    terminal_response_id = retained_terminal_response_id(agent, result)
    if terminal_response_id is not None:
        result["terminal_response_id"] = terminal_response_id
    else:
        result.pop("terminal_response_id", None)
    for field, counter in SESSION_TOKEN_COUNTERS.items():
        count = getattr(agent, counter, None)
        if field not in result and type(count) is int and count >= 0:
            result[field] = count
    return {
        "observations": observer.finish(result, error),
        "result": observer.restore_messages(result),
        "runtime": runtime,
    }


def _run_worker(input_path: Path, output_path: Path) -> int:
    exchange_dir = input_path.parent
    try:
        output = _run(json.loads(input_path.read_text()), exchange_dir, output_path=output_path)
    except BaseException as error:
        output = {
            "error": str(error),
            "error_type": type(error).__name__,
            "observations": getattr(error, "_sandbox_observations", None),
            "traceback": traceback.format_exc(),
            "runtime": {
                "hostname": os.uname().nodename,
                "pid": os.getpid(),
                "python": sys.executable,
            },
        }
        _write_atomic(output_path, output)
        return 1

    _write_atomic(output_path, output)
    return 0


def main() -> int:
    """Run the worker CLI with ``--host DIR`` and pipes on the host, or with input and output paths in the sandbox."""
    if len(sys.argv) != 3:
        print("usage: sandbox_runner.py INPUT_JSON OUTPUT_JSON", file=sys.stderr)
        return 2
    if sys.argv[1] == "--host":
        # Isolate the result channel from third-party stdout and close it on tool exec.
        with os.fdopen(os.dup(sys.stdout.fileno()), "w") as result_pipe:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            try:
                result = _run(json.load(sys.stdin), Path(sys.argv[2]))
            except Exception as error:
                result_pipe.write(
                    json.dumps(
                        {
                            "error": str(error),
                            "error_type": type(error).__name__,
                            "observations": getattr(error, "_sandbox_observations", None),
                        }
                    )
                )
                return 1
            # Serialize before writing so an unserializable value fails here, not as a half-written result.
            result_pipe.write(json.dumps(result))
        return 0
    input_path, output_path = map(Path, sys.argv[-2:])
    return _run_worker(input_path, output_path)


if __name__ == "__main__":
    raise SystemExit(main())
