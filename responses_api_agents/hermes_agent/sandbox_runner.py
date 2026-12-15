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


# Where the worker's waiting parent records how the worker ended, beside the worker's input and output.
WORKER_EXIT_FILE = "worker_exit.json"

_MODEL_API_KEY = "gym"
_COMPRESSION_CONFIG_KEY = "compression"


def _use_model_server(base_url: str, api_key: str = _MODEL_API_KEY) -> None:
    """Point every model client Hermes builds in this process at the Gym Model Server.

    The root agent and its iteration-limit summary share one client, delegated children inherit the
    parent's base URL. Compression's auxiliary client is configured in the episode's config.yaml.
    """
    os.environ["OPENAI_BASE_URL"] = base_url
    os.environ["OPENAI_API_KEY"] = api_key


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
    # A continued session keeps one Hermes home for all its activations: Hermes names it in its system prompt, so
    # a home per activation would change the prompt each activation resumes with.
    hermes_home = Path(payload["hermes_home"]) if payload.get("hermes_home") else session_dir / "hermes-home"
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
    (hermes_home / "config.yaml").write_text(yaml.safe_dump(config))
    os.environ["HERMES_HOME"] = str(hermes_home)
    os.environ["TERMINAL_ENV"] = payload.get("terminal_backend", "local")
    os.environ["TERMINAL_TIMEOUT"] = str(payload["terminal_timeout"])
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
    with gateway_delegation_inline_scope(True):
        agent = AIAgent(
            base_url=payload["model_base_url"],
            api_key=api_key,
            model=payload["model"],
            provider="custom",
            api_mode="chat_completions",
            request_overrides={"temperature": payload["temperature"]} if payload["temperature"] is not None else {},
            reasoning_config={"enabled": True},
            skip_background_review=True,
            max_iterations=payload["max_turns"],
            max_tokens=payload["max_tokens"],
            enabled_toolsets=payload["enabled_toolsets"],
            disabled_toolsets=payload["disabled_toolsets"],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            save_trajectories=False,
            # A continued session runs every activation's process under the session ID fixed at seed.
            **({"session_id": payload["harness_session_id"]} if payload.get("harness_session_id") else {}),
        )
    configure_model_calls(
        agent,
        preserve_reasoning_history=payload["chat_template_kwargs_enabled"],
        retain_inline_tokens_on_tool_id_change=payload.get("retain_inline_tokens_on_tool_id_change", False),
    )
    observer = SandboxHermesObserver(payload.get("invocation_id") or "root").instrument(agent, capture_summaries=True)
    result = None
    error = None
    stop_reason = None
    runtime = {"hostname": os.uname().nodename, "pid": os.getpid(), "python": sys.executable}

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
    result = observer.add_delegated_usage(result)
    return {
        # Hermes' own conversation, compacted as its model context holds it: a continued session resumes from it.
        "conversation": result.get("messages") or [],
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


def _wait_for_forked_worker(record_path: Path) -> int | None:
    """Fork the worker and, in the parent, record how it ended. Returns ``None`` in the child, which is the worker.

    The process that launched this one sees a worker a signal ended and a worker that exited with 128 plus that
    signal's number as the same status. The parent sees the difference and writes it to ``record_path``:
    ``{"signal": N}`` or ``{"exit_code": N}``. It forks before Hermes is loaded, so it stays small and an
    out-of-memory kill takes the worker. It passes TERM, INT and HUP on to the worker and ends with the status a
    shell reports for it. A parent that is killed too leaves no record.
    """
    relayed = {signal.SIGTERM, signal.SIGINT, signal.SIGHUP}
    record_path.unlink(missing_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # A signal that arrives around the fork waits until the parent can pass it on.
    signal.pthread_sigmask(signal.SIG_BLOCK, relayed)
    worker = os.fork()
    if worker == 0:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, relayed)
        return None

    def relay(signum: int, _frame: object) -> None:
        try:
            os.kill(worker, signum)
        except ProcessLookupError:
            pass

    for signum in relayed:
        signal.signal(signum, relay)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, relayed)
    _, status = os.waitpid(worker, 0)
    if os.WIFSIGNALED(status):
        ended, code = {"signal": os.WTERMSIG(status)}, 128 + os.WTERMSIG(status)
    else:
        ended = {"exit_code": os.WEXITSTATUS(status)}
        code = ended["exit_code"]
    try:
        _write_atomic(record_path, ended)
    except OSError as error:
        print(f"Could not record how the Hermes worker ended: {error}", file=sys.stderr)
    return code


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
    status = _wait_for_forked_worker(input_path.with_name(WORKER_EXIT_FILE))
    if status is not None:
        return status
    return _run_worker(input_path, output_path)


if __name__ == "__main__":
    raise SystemExit(main())
