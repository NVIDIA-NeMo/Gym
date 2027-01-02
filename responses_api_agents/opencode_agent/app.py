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

import asyncio
import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import tempfile
from asyncio import Semaphore
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from shlex import quote
from time import monotonic, time
from typing import Any, ClassVar, Literal, Optional, Self
from uuid import uuid4

from fastapi import HTTPException, Request
from openai.types.responses.response import IncompleteDetails
from pydantic import ConfigDict, Field, JsonValue, PrivateAttr, model_validator

from nemo_gym.agents import (
    AGENT_TIMEOUT_METADATA_KEY,
    HARNESS_COMMAND_NOT_STARTED,
    HARNESS_RUNNER_FAILED,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    HARNESS_STEP_LIMIT_METADATA_KEY,
    AgentCloseSessionResponse,
    AgentContinuationCapabilities,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    Body,
    CleanupReceipt,
    LaunchFinished,
    LaunchStopped,
    ModelSidecarConfig,
    NotResumable,
    RestoredLaunch,
    RolloutStopRequest,
    RolloutStopResponse,
    SandboxNetworkAccess,
    SandboxSession,
    SimpleResponsesAPIAgent,
    abandon_launch,
    check_restored,
    check_sandbox_access_env,
    exec_idempotent,
    harness_kill_evidence,
    is_harness_termination_failure,
    observe_sandbox_oom,
    resolve_agent_timeout,
    restrict_sandbox_network,
    run_with_checkpoint_pauses,
    start_model_sidecar,
    stop_and_confirm_cleanup,
    verification_failure_fields,
)
from nemo_gym.config import HarnessBuild, ModelServerRef, ResourcesServerRef, get_global_config_dict
from nemo_gym.core import (
    AGENT_ROUTE_FAILED,
    AGENT_TIMEOUT,
    MODEL_CONTEXT_LIMIT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    MODEL_TRANSPORT_ERROR,
    EpisodeId,
    FailureHeader,
    MediaFile,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputItem,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseUsage,
    NgFailureEvent,
    UnsupportedContentError,
    current_model_call_reasoning_effort,
    failure_report_for,
    split_text_and_media,
)
from nemo_gym.models import chat_stream_error_status
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxExecResult,
    SandboxSpec,
    SandboxStatus,
    create_provider,
    probe_sandbox_platform,
    provider_capabilities,
    resolve_provider_config,
)
from nemo_gym.server_runtime import Activation, BaseRunRequest, BaseVerifyResponse, MCPToolAccess, RestoredAgentSession
from nemo_gym.trajectory import (
    AgentEpisode,
    AgentInvocation,
    AgentObservationBundle,
    ObservationGap,
    SandboxObservation,
    TrajectoryRecord,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint, monotonic_timeout
from nemo_gym.utils.release_metadata import GitHubMetadataUnavailable
from responses_api_agents.opencode_agent.artifacts import (
    _assistant_part_items,
    _empty_answer_part,
    _parse_opencode_session,
    last_assistant_message,
    parse_opencode_session,
)
from responses_api_agents.opencode_agent.continuation import (
    CONTEXT_OVERFLOW_ERROR,
    OpenCodeRunOutcome,
    classify_opencode_run,
    opencode_error_event_error,
)
from responses_api_agents.opencode_agent.observability import split_reply_metadata
from responses_api_agents.opencode_agent.opencode2 import LABEL_FILE as OPENCODE2_LABEL_FILE
from responses_api_agents.opencode_agent.opencode2 import PLUGIN_DIRECTORY as OPENCODE2_PLUGIN_DIRECTORY
from responses_api_agents.opencode_agent.opencode2 import PLUGIN_SOURCE as OPENCODE2_PLUGIN_SOURCE
from responses_api_agents.opencode_agent.opencode2 import config as opencode2_config
from responses_api_agents.opencode_agent.opencode2.store import message_labels, translate_store
from responses_api_agents.opencode_agent.opencode2.store import reached_step_limit as opencode2_reached_step_limit
from responses_api_agents.opencode_agent.pinned import (
    COPY_PINNED,
    REJECTED,
    STAGE_EXECUTABLE,
    UNPACK_ARCHIVE,
    UNPACK_PACKAGE,
    check_archive,
    check_package,
)
from responses_api_agents.opencode_agent.reprompt import RepromptDecision, reprompt_decision
from responses_api_agents.opencode_agent.ripgrep import UnsupportedRipgrepPlatform, host_ripgrep
from responses_api_agents.opencode_agent.runtime import (
    ASSISTANT_MESSAGE_PLUGIN_FILE,
    ASSISTANT_MESSAGE_PLUGIN_SOURCE,
    IMAGE_INPUT_MODEL_OPTIONS,
    OPENCODE_RELEASE_SHA256,
    OPENCODE_VERSION,
    REQUIRED_MCP_PLUGIN_FILE,
    RUNTIME_INSTALLER_FILE,
    RUNTIME_INSTALLER_SOURCE,
    TASK_ENVIRONMENT_PLUGIN_FILE,
    TASK_ENVIRONMENT_PLUGIN_SOURCE,
    UNRESTRICTED_IMAGE_ATTACHMENT,
    OpenCodeReleaseUnavailable,
    apply_observability_patch,
    command_failure_reason,
    opencode_major,
    published_release_digests,
)
from responses_api_agents.opencode_agent.sandbox import (
    EMPTY_EXPORT,
    MODEL_RELAY_SCRIPT,
    RELAY_STATUS_FILE,
    OpenCodeSandboxSession,
    UnparsableConversationError,
    cli_environment,
    format_error_message,
)
from responses_api_agents.opencode_agent.setup_opencode import ensure_opencode, ensure_opencode2
from responses_api_agents.opencode_agent.snapshot import stored_message_ids, stored_sessions


LOG = logging.getLogger(__name__)

# Sessions in one sandbox share a runtime per release or source build.
SANDBOX_RUNTIME_PREFIX = "/tmp/nemo-gym-opencode-runtime-"
REPROMPT_SCRIPT = Path(__file__).with_name("reprompt_opencode.sh")
_INTERNAL_OBSERVATIONS_KEY = "_ng_agent_observations"
_INTERNAL_TRAJECTORY_KEY = "_ng_trajectory"
# Restore outcomes that are expected rather than faults: the checkpoint was taken before the launch's relay started,
# or the launch or its replacement attempt has MCP tools, which only a relaunch renders for that attempt. They are
# logged at INFO; every other reason a launch cannot resume in place, a launch without a relay included, at WARNING:
# the relay runs on OpenCode's own binary, so every image can run it. ``relay_gone`` is also what the check answers
# for a relay that died or was restarting when the snapshot was taken, which it cannot tell apart.
_EXPECTED_RESTORE_FALLBACKS = frozenset({"relay_gone", "mcp_tool_grants"})
_API_ERROR = "APIError"
_UNKNOWN_ERROR = "UnknownError"
# Runs of the read-only check of a restored session's files when the provider could not run it, and the wait
# before the second (doubled for the third).
_RESTORED_CHECK_ATTEMPTS = 3
_RESTORED_CHECK_RETRY_DELAY_S = 2.0
# A relaunch needs at least this much of the activation's budget; with less, the stopped launch is the last.
_MIN_RELAUNCH_BUDGET_S = 1.0
_ABORTED_MESSAGE_ERROR = "MessageAbortedError"
# Sandbox-session plugin that drops max_tokens from the session provider's requests.
_REMAINING_CONTEXT_PLUGIN = "remaining_context.mjs"
# Sandbox-session plugin that keeps the first date OpenCode renders into its system prompt.
_CACHED_DATE_PLUGIN = "cached_date.mjs"
# A lost connection in an error OpenCode could not classify itself.
_CONNECTION_ERROR = re.compile(
    r"ECONNREFUSED|ECONNRESET|ETIMEDOUT|EPIPE|fetch failed|socket hang up|other side closed|"
    r"socket connection was closed|unable to connect|cannot connect to api|network error",
    re.IGNORECASE,
)
_LIVENESS_TIMEOUT_S = 60.0


def _reply_error_message(error: Mapping[str, Any]) -> str | None:
    """The message with which a model server reported a failed model request inside its reply, or None.

    A model server whose model request fails after it began its reply reports the failure as an SSE error whose
    message starts with the HTTP status (``chat_stream_error_status``). OpenCode 1 records that error JSON-encoded in
    an UnknownError: 1.17.11 keeps the message alone, and 1.19.6 keeps the error object that holds the message.
    OpenCode 2.3.2 records the message in a provider error, which ``opencode2.store`` translates to an APIError.
    """
    data = error.get("data")
    message = data.get("message") if isinstance(data, Mapping) else None
    if error.get("name") == _UNKNOWN_ERROR:
        try:
            reported = json.loads(message)
        except (TypeError, ValueError):
            return None
        message = reported.get("message") if isinstance(reported, Mapping) else reported
    elif error.get("name") != _API_ERROR:
        return None
    return message if isinstance(message, str) and chat_stream_error_status(message) is not None else None


def _model_request_status(error: Mapping[str, Any]) -> int | None:
    """The HTTP status of the failed model request that OpenCode's ``error`` states, or None.

    An APIError holds the status of the model server's reply. A reply that began before the failure has the
    status 200, and its message states the status of the failed request (``_reply_error_message``).
    """
    data = error.get("data")
    status = data.get("statusCode") if error.get("name") == _API_ERROR and isinstance(data, Mapping) else None
    if type(status) is int and 400 <= status <= 599:
        return status
    message = _reply_error_message(error)
    return None if message is None else chat_stream_error_status(message)


def _is_model_endpoint_failure(error: object) -> bool:
    """Whether OpenCode's terminal error is a transient model-endpoint failure, after its own retries.

    OpenCode 1.17 records endpoint failures as APIError: retryable ones (429, 5xx, lost or reset
    connections, header and stream timeouts) carry isRetryable. A request the endpoint rejects (4xx)
    would fail the same way again, so it is not transient.
    A failure that the model server reported inside its reply is judged by its status in the same way
    (``_model_request_status``).
    """
    if not isinstance(error, Mapping):
        return False
    data = error.get("data") if isinstance(error.get("data"), Mapping) else {}
    status = _model_request_status(error)
    if (
        (error.get("name") == _API_ERROR and data.get("isRetryable") is True)
        or status == 429
        or (status is not None and status >= 500)
    ):
        return True
    return bool(_CONNECTION_ERROR.search(str(data.get("message") or "")))


def _provider_error_message(error: Mapping[str, Any]) -> str:
    """The response error for a provider failure OpenCode reported: its message and the upstream HTTP status."""
    data = error.get("data") or {}
    message = _reply_error_message(error) or data.get("message")
    if not isinstance(message, str) or not message:
        message = "OpenCode provider request failed"
    status = data.get("statusCode")
    if type(status) is int and 400 <= status <= 599:
        message = f"HTTP {status}: {message}"
    return format_error_message(message)


@dataclass(frozen=True)
class _LocalRunFailure:
    """How a local OpenCode run that ended on its own did not complete.

    ``native_result`` is the last assistant message the outcome is classified from; it is empty when OpenCode
    reported no provider failure.
    """

    status: Literal["failed", "incomplete"]
    error_type: str
    message: Optional[str]
    native_result: Mapping[str, Any]


def _request_digest(body: NeMoGymResponseCreateParamsNonStreaming) -> str:
    """SHA-256 of an activation request, kept with its reply in place of the request, which can carry media."""
    return hashlib.sha256(body.model_dump_json().encode()).hexdigest()


def _restored_trajectory(saved: Mapping[str, Any], rollout_id: str) -> TrajectoryRecord:
    """A checkpointed session's trajectory under its replacement attempt's rollout ID.

    Only the record's and its turns' rollout ID change. Invocation IDs and the turns' source messages and model
    calls stay as the harness reported them, as they do in the observations restored beside it.
    """
    trajectory = TrajectoryRecord.model_validate(saved)
    return trajectory.model_copy(
        update={
            "rollout_id": rollout_id,
            "turns": [turn.model_copy(update={"rollout_id": rollout_id}) for turn in trajectory.turns],
        }
    )


# The failure event's operation when a required MCP server did not connect, or was never confirmed, before the model
# call.
_MCP_CONNECT_OPERATION = "opencode.mcp_connect"

# OpenCode keys each MCP tool `<grant>_<tool>`, with every character outside this class of either part written as `_`
# (McpCatalog.toolName in OpenCode 1.17.11), and a tool under a key already taken replaces the earlier one silently.
_OPENCODE_TOOL_KEY_UNSAFE = re.compile(r"[^a-zA-Z0-9_-]")


def _colliding_mcp_grants(names: Sequence[str]) -> tuple[str, str] | None:
    """Two MCP grants whose tools OpenCode could register under one key, or ``None``.

    Two keys ``<a>_<tool>`` and ``<b>_<tool'>`` of different grants can be equal only when ``a`` and ``b`` are equal
    once written as OpenCode writes them, or one is the other followed by ``_``: ``company`` serving ``files_list``
    and ``company_files`` serving ``list`` both register ``company_files_list``. The grant names decide it, so a seed
    can refuse such grants without listing their tools.
    """
    written = sorted((_OPENCODE_TOOL_KEY_UNSAFE.sub("_", name), name) for name in names)
    for index, (shorter, first) in enumerate(written):
        for longer, second in written[index + 1 :]:
            if longer == shorter or longer.startswith(shorter + "_"):
                return first, second
    return None


def _extract_instruction(body_input) -> tuple[str, Optional[str]]:
    """Return (user_message, system_message) from a responses body input list."""
    items = list(body_input)
    system_message: Optional[str] = None

    if items:
        first = items[0]
        role = getattr(first, "role", None) or (first.get("role") if isinstance(first, dict) else None)
        if role == "system":
            content = getattr(first, "content", None) or (first.get("content") if isinstance(first, dict) else None)
            if isinstance(content, list):
                content = "".join(
                    (p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")) for p in content
                )
            system_message = content or ""
            items = items[1:]

    user_message = ""
    for item in reversed(items):
        role = getattr(item, "role", None) or (item.get("role") if isinstance(item, dict) else None)
        if role == "user":
            content = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else None)
            if isinstance(content, list):
                content = "".join(
                    (p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")) for p in content
                )
            user_message = content or ""
            break

    return user_message, system_message


def argv_prompt(text: str) -> str:
    """The message `opencode run` builds from its message arguments when the text is one argv word.

    OpenCode 1.17 wraps each argument that contains a space in double quotes (escaping inner ones)
    before joining them, so a model whose launcher passes the instruction as an argument sees it quoted.
    """
    return '"' + text.replace('"', '\\"') + '"' if " " in text else text


def _sandbox_prepare_command(
    workdir: str, directory: str, runtime: str, *, allow_root: bool = False, export_dir: str | None = None
) -> str:
    # Bootstrap with POSIX sh; the runtime installer itself requires Bash.
    bootstrap = """set -eu
set --
command -v bash >/dev/null 2>&1 || set -- "$@" bash
if [ "$#" -gt 0 ]; then
    [ "$(id -u)" = 0 ] || { echo "OpenCode sandbox execution requires $*: preinstall these tools or use a root image." >&2; exit 1; }
    # This command is retried when the provider fails to run it, possibly while its first run is still installing.
    # One run installs at a time; the other waits, up to five minutes, and then finds the tools.
    lock=${TMPDIR:-/tmp}/.nemo-gym-opencode-bootstrap.lock tries=0 held=
    until mkdir "$lock" 2>/dev/null && held=1 || [ "$tries" -ge 300 ]; do sleep 1; tries=$((tries + 1)); done
    # A run that gave up waiting, for a lock a killed run left behind, installs without it and leaves it alone.
    [ -z "$held" ] || trap 'rmdir "$lock" 2>/dev/null || :' EXIT
    if ! command -v bash >/dev/null 2>&1; then
        if command -v apk >/dev/null 2>&1; then
            apk add --no-cache "$@"
        elif command -v apt-get >/dev/null 2>&1; then
            apt-get update
            DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
        else
            echo "OpenCode sandbox execution requires $*: preinstall these tools (automatic installation requires apt-get or apk)." >&2
            exit 1
        fi
    fi
    [ -z "$held" ] || rmdir "$lock" 2>/dev/null || :
    trap - EXIT
fi
"""
    # Resolve symlinks like realpath -m: storage roots need not exist yet.
    # With allow_root, a workdir of / may hold the runtime and session storage (images without a WORKDIR).
    validate_paths = """resolve() {
    if [ -e "$1" ]; then (cd -P "$1" && pwd -P); else
        parent=${1%/*}
        parent=$(resolve "${parent:-/}") && printf '%s/%s\\n' "${parent%/}" "${1##*/}"
    fi
}
[ -d "$1" ] || { echo 'OpenCode task workdir is missing' >&2; exit 1; }
workdir=$(resolve "$1")
shift
for root in "$@"; do
    root=$(resolve "$root")
    case "$root/" in "${workdir%/}"/*) [ "$allow_root" = 1 ] && [ "$workdir" = / ] || overlap=1 ;; esac
    case "$workdir/" in "${root%/}"/*) overlap=1 ;; esac
done
[ -z "${overlap-}" ] || { echo 'OpenCode runtime/session storage overlaps the task workdir' >&2; exit 1; }
"""
    command = (
        bootstrap
        + f"set -- {quote(workdir)} {quote(str(PurePosixPath(directory).parent))} {quote(runtime)}\n"
        + f"allow_root={1 if allow_root else 0}\n"
        + validate_paths
    )
    if export_dir is not None:
        # Exports are written after the agent stops; in the workdir they would become part of the task's result.
        command += f"set -- {quote(export_dir)}\n" + _CHECK_EXPORT_DIR
    return command + f"mkdir -p {quote(directory)}"


def _is_sandbox_path(path: object) -> bool:
    """Whether ``path`` is an absolute, normalized POSIX path that a shell can receive."""
    return (
        isinstance(path, str)
        and "\x00" not in path
        and PurePosixPath(path).is_absolute()
        and ".." not in PurePosixPath(path).parts
    )


# Exit status of the plugin check and the pinned-file steps when an owner-supplied input is unusable (a missing plugin
# file, pinned bytes failing their SHA-256 or health check): a retry cannot succeed.
_INPUT_REJECTED = REJECTED
# Exit status of _PROBE_RIPGREP when the task PATH has no rg that answers --version; it then prints `uname -m`.
_RIPGREP_MISSING = 10
_PROBE_RIPGREP = f"""if command -v rg >/dev/null 2>&1 && rg --version >/dev/null 2>&1 </dev/null; then exit 0; fi
uname -m
exit {_RIPGREP_MISSING}
"""
# Prints each owner-staged plugin path ("$@") that is not a regular file and exits _INPUT_REJECTED if any.
_CHECK_PLUGIN_FILES = f"""missing=
for path in "$@"; do
    [ -f "$path" ] || {{ printf '%s\\n' "$path"; missing=1; }}
done
[ -z "$missing" ] || exit {_INPUT_REJECTED}
"""
# The same check for OpenCode 2, which loads a plugin from a directory (its index.js or server.js).
_CHECK_PLUGIN_DIRECTORIES = _CHECK_PLUGIN_FILES.replace('[ -f "$path" ]', '[ -d "$path" ]')
# Runs after the prepare step's path checks, whose resolve() and workdir it uses: exits non-zero when the owner's export
# directory "$1" resolves to the task workdir, a folder inside it, or one above it.
_CHECK_EXPORT_DIR = """export_dir=$(resolve "$1")
case "$export_dir/" in "${workdir%/}"/*) overlap=1 ;; esac
case "$workdir/" in "${export_dir%/}"/*) overlap=1 ;; esac
[ -z "${overlap-}" ] || { echo 'OpenCode export_dir overlaps the task workdir' >&2; exit 1; }
"""


# OpenCode 1's built-in agents. Each sets its own sampling (``title`` fixes temperature 0.5) and none inherits from
# ``build``, so request sampling goes to all of them. A name OpenCode does not define would add an agent, so request
# sampling is applied only on the releases checked to define exactly these (packages/opencode/src/agent/agent.ts).
_OPENCODE_BUILTIN_AGENTS = ("build", "plan", "general", "explore", "compaction", "title", "summary")
_SAMPLING_OPENCODE1_VERSIONS = ("1.17.11", "1.19.6")
# Releases on which the error reports that `classify_outcome` and `_reported_model_error` read (OpenCode 2's after
# opencode2.store translates them) were checked: their error types and fields are those of 1.17.11 (OpenCode 1,
# packages/core/src/v1/session.ts) or 2.2.7 (OpenCode 2, packages/core/src/session/to-session-error.ts). Another
# release logs a warning at seed.
_CLASSIFIED_OPENCODE_VERSIONS = ("1.17.11", "1.19.6", "2.2.7", "2.3.2")
# Isolation shared by every OpenCode process of a session: run, export and import.
_OPENCODE_ISOLATION = {
    "OPENCODE_DISABLE_PROJECT_CONFIG": "true",
    "OPENCODE_DISABLE_AUTOUPDATE": "true",
    "OPENCODE_DISABLE_MODELS_FETCH": "true",
}
# A seed's SandboxAccess.env may hold no name that begins with one of these: such a variable could redirect
# OpenCode's configuration or model calls.
_RESERVED_ENV_PREFIXES = ("OPENCODE_", "OPENAI_")


# Where a Harbor environment server leaves the task's own MCP servers and skills directory in the agent's sandbox.
TASK_CONTEXT_FILE = "/tmp/.nemo-gym/task.json"


def _task_mcp_servers(task_context: Mapping[str, Any], timeout_ms: int | None) -> dict[str, dict[str, Any]]:
    """OpenCode 1 ``mcp`` entries for the MCP servers the task itself declares, by name.

    A server with a URL is a ``remote`` entry, which tries streamable HTTP and then SSE, so it serves both of
    Harbor's URL transports; a ``stdio`` server is a ``local`` entry that OpenCode starts in the sandbox. A
    declaration that is neither is the task's own error, so the seed is refused rather than retried.
    """
    declared = task_context.get("mcp_servers") or []
    if not isinstance(declared, list):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE}: mcp_servers is not a list")
    servers: dict[str, dict[str, Any]] = {}
    for server in declared:
        name = server.get("name") if isinstance(server, Mapping) else None
        if not isinstance(name, str) or not name:
            raise AgentSeedRejectedError("The task declares an MCP server without a name")
        if name in servers:
            raise AgentSeedRejectedError(f"The task declares the MCP server {name!r} more than once")
        url, command, args = server.get("url"), server.get("command"), server.get("args") or []
        if server.get("transport") == "stdio":
            if not isinstance(command, str) or not command or not isinstance(args, list):
                raise AgentSeedRejectedError(
                    f"The task's stdio MCP server {name!r} needs a command and a list of args"
                )
            entry: dict[str, Any] = {"type": "local", "command": [command, *map(str, args)], "enabled": True}
        elif isinstance(url, str) and url:
            # A task's server has no credentials of Gym's; a headless run must not start an OAuth flow.
            entry = {"type": "remote", "url": url, "enabled": True, "oauth": False}
        else:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} needs a url")
        if timeout_ms is not None:
            entry["timeout"] = timeout_ms
        servers[name] = entry
    return servers


def _task_skills_dir(task_context: Mapping[str, Any]) -> str | None:
    """The task's skills directory, an absolute sandbox path, or ``None`` when the task declares none."""
    skills_dir = task_context.get("skills_dir")
    if skills_dir is None or skills_dir == "":
        return None
    if not _is_sandbox_path(skills_dir):
        raise AgentSeedRejectedError(
            f"The task's skills_dir must be an absolute, normalized sandbox path: {skills_dir!r}"
        )
    return skills_dir


def _private_directories(root: str) -> dict[str, str]:
    """OpenCode's private HOME and XDG directories under ``root``; tool shells get the task's back through a hook."""
    return {
        "HOME": f"{root}/home",
        "XDG_DATA_HOME": f"{root}/data",
        "XDG_CONFIG_HOME": f"{root}/config",
        "XDG_CACHE_HOME": f"{root}/cache",
        "XDG_STATE_HOME": f"{root}/state",
    }


def _without_empty_tools(opencode_config: dict[str, Any]) -> dict[str, Any]:
    """Drop a null or empty ``tools`` map so ``permission`` is the only rule source, exactly as given.

    OpenCode 1.17.11 turns ``tools`` into base permission rules and merges ``permission`` on top.
    """
    return {key: value for key, value in opencode_config.items() if key != "tools" or value}


@dataclass(frozen=True, kw_only=True)
class _PinnedFile:
    """A file inside the sandbox that the session must use byte for byte."""

    digest: str
    sandbox_path: str


def _pinned_copy(target: str) -> str:
    """Where a pinned file is copied and checked before it becomes ``target``: a hidden file beside it."""
    path = PurePosixPath(target)
    return str(path.with_name(f".pinned-{path.name}"))


@dataclass(frozen=True, kw_only=True)
class _PluginPackages:
    """npm tarballs inside the sandbox that make up OpenCode's plugin dependencies, each used byte for byte."""

    # (SHA-256, node_modules path) of each tarball, as packages.sha256 lists them.
    packages: tuple[tuple[str, str], ...]
    sandbox_dir: str
    # The release's package.json and package-lock.json, which the tarballs install.
    manifests: Path


# Per OpenCode release, the npm manifests and tarball digests that sandbox_plugin_dependency_packages_dir installs.
PLUGIN_DEPENDENCY_PACKAGES = Path(__file__).with_name("plugin_dependencies")


@dataclass(frozen=True)
class _StoppedLaunch:
    """What a launch a checkpoint stopped left on its session, for the reply when it is not relaunched.

    It is not when a rollout stop arrives, or the budget runs out, before its relaunch has started its harness.
    """

    receipt: CleanupReceipt
    artifacts: str | None
    state: dict[str, Any]

    # What preparing a relaunch, or starting the task afresh, changes on the session state.
    _STATE: ClassVar[tuple[str, ...]] = (
        "reprompted_conversation",
        "harness_session_id",
        "message_ids",
        "observations",
        "trajectory",
        "interrupted_tool_calls",
        "interrupted_tool_call_ids",
    )

    @classmethod
    def of(cls, state: "OpenCodeSandboxSession", receipt: CleanupReceipt) -> "_StoppedLaunch":
        values = {name: getattr(state, name) for name in cls._STATE}
        copies = {name: list(value) if isinstance(value, list) else value for name, value in values.items()}
        return cls(receipt=receipt, artifacts=state.session.artifacts, state=copies)

    def report_timeout(self, state: "OpenCodeSandboxSession", when: str) -> None:
        """Put the stopped launch's output back, under a receipt that says the harness ran out of time."""
        LOG.warning(
            "OpenCode session %s ran out of budget %s, after launch %d was stopped; "
            "reporting a timeout with that launch's output",
            state.request.agent_session_id,
            when,
            state.launch_count,
        )
        self._put_back(state)

    async def report_stop(
        self, state: "OpenCodeSandboxSession", stop: RolloutStopRequest, when: str, *, timeout: float
    ) -> None:
        """Put the stopped launch's output back as the reply to the rollout stop ``stop``, as at its time limit.

        The sandbox session holds the stop for the reply and the close (``OpenCodeSandboxSession.keep_rollout_stop``).
        """
        LOG.warning(
            "OpenCode session %s was stopped (POST /rollouts/{rollout_id}/stop) %s, after launch %d was stopped; "
            "reporting that launch's output as at its time limit",
            state.request.agent_session_id,
            when,
            state.launch_count,
        )
        await state.keep_rollout_stop(stop, timeout=timeout)
        self._put_back(state)

    def _put_back(self, state: "OpenCodeSandboxSession") -> None:
        """Put the stopped launch's output back, under a receipt that says the harness ran out of time."""
        state.session.cleanup = {**self.receipt, "timed_out": True}
        state.session.artifacts = self.artifacts
        for name, value in self.state.items():
            setattr(state, name, value)


def _ended_by_itself(receipt: CleanupReceipt) -> bool:
    """Whether a restored launch's receipt says OpenCode ended on its own.

    Not when a stop or an abandon ended it, or when its held pause expired before the take-over: the supervisor then
    ended OpenCode as at its time limit, and the conversation is not finished.
    """
    return not receipt.get("stopped", False) and not receipt.get("pause_expired", False)


class _PauseClock:
    """An activation's park handle that adds up the time spent parked, so a relaunch keeps the unspent budget."""

    def __init__(self, activation: Activation) -> None:
        self._activation = activation
        self.paused_s = 0.0

    @property
    def park_requested(self) -> bool:
        return self._activation.park_requested

    async def wait_park_requested(self) -> None:
        await self._activation.wait_park_requested()

    async def boundary(self, snapshot: Callable[[], dict[str, JsonValue]]) -> None:
        started = monotonic()
        try:
            await self._activation.boundary(snapshot)
        finally:
            self.paused_s += monotonic() - started

    def queued(self) -> AbstractAsyncContextManager[None]:
        return self._activation.queued()


@asynccontextmanager
async def _slot(semaphore: asyncio.Semaphore, *, deadline: float | None) -> AsyncIterator[None]:
    """Hold one of the agent's concurrency slots for the body when checkpointing is off; wait until ``deadline``."""
    async with monotonic_timeout(deadline):
        await semaphore.acquire()
    try:
        yield
    finally:
        semaphore.release()


class _ActivationDeadlineExpired(Exception):
    """The immutable activation window elapsed before process launch."""


# An event loop with millisecond timers can raise a deadline's timeout about a millisecond before the deadline.
_DEADLINE_SEEN_EARLY_SECONDS = 0.01


def _dump_with_serialized_member(value: dict[str, Any], member: str, serialized: str) -> str:
    return (
        "{"
        + ",".join(
            json.dumps(key) + ":" + (serialized if key == member else json.dumps(item)) for key, item in value.items()
        )
        + "}"
    )


def _serialize_replacement_config(config: dict[str, Any]) -> str:
    """Keep only the replacement prompt literal through OpenCode's pre-JSON substitutions."""
    agent = config["agent"]
    build = agent["build"]
    prompt = json.dumps(build["prompt"]).replace("{", "\\u007b")
    build_json = _dump_with_serialized_member(build, "prompt", prompt)
    agent_json = _dump_with_serialized_member(agent, "build", build_json)
    return _dump_with_serialized_member(config, "agent", agent_json)


_SUBAGENT_NAME = re.compile(r"[a-z][a-z0-9-]*")
# OpenCode's own agents: `build` runs the session, `plan` is its other primary agent, and the rest are the roles
# OpenCode runs itself. A session may limit `build`, hide a built-in subagent, and define its own subagents.
_OPENCODE_OWN_AGENTS = frozenset(_OPENCODE_BUILTIN_AGENTS)
_OPENCODE_BUILTIN_SUBAGENTS = frozenset({"general", "explore"})
_SUBAGENT_KEYS = frozenset({"mode", "description", "prompt", "steps", "permission", "tools"})


def _subagent_definition_error(name: str, definition: object) -> str | None:
    """Return why ``agent.<name>`` is not a subagent a sandbox session can define, or ``None``.

    A subagent runs in its own OpenCode session, started by the primary agent's ``task`` tool, with the session's
    model, provider and sampling: the definition names what the primary agent is told about it (``description``),
    its instructions (``prompt``), its step limit (``steps``) and its tool access (``permission``, ``tools``).
    """
    if not _SUBAGENT_NAME.fullmatch(name) or name in _OPENCODE_OWN_AGENTS:
        return f"agent.{name} is not a subagent name (lowercase letters, digits and dashes, not one of OpenCode's)"
    if not isinstance(definition, Mapping) or definition.get("mode") != "subagent":
        return f"agent.{name} must be a subagent definition (mode: subagent)"
    unsupported = sorted(definition.keys() - _SUBAGENT_KEYS)
    if unsupported:
        return (
            f"agent.{name} supports mode, description, prompt, steps, permission and tools; unsupported: {unsupported}"
        )
    for key in ("description", "prompt"):
        if key in definition and (not isinstance(definition[key], str) or not definition[key].strip()):
            return f"agent.{name}.{key} must be a non-empty string"
    if "steps" in definition and (type(definition["steps"]) is not int or definition["steps"] <= 0):
        return f"agent.{name}.steps must be a positive integer"
    for key in ("permission", "tools"):
        if key in definition and not isinstance(definition[key], Mapping):
            return f"agent.{name}.{key} must be a mapping"
    return None


def _session_opencode_config_error(opencode_config: Mapping[str, Any]) -> str | None:
    """Return why a sandbox session cannot use ``opencode_config``, or ``None``.

    The adapter owns the model, provider, prompt and plugins of a sandbox session, so it accepts only:

    - ``permission`` and ``tools``, OpenCode's tool access.
    - ``snapshot`` (a boolean), OpenCode's file snapshots and undo history.
    - ``attachment``, OpenCode's image limits. A session that declares image input lifts them, and this restores them
      for an endpoint with image limits.
    - ``compaction.auto`` (a boolean). Automatic compaction summarizes the session and continues from the
      summary, in model calls that do not extend the scored call's prefix. With it off, a run that fills the
      context ends with OpenCode's context-overflow error, which the adapter reports as a context limit.
    - ``compaction.reserved`` (OpenCode 1) or ``compaction.buffer`` (OpenCode 2), a positive integer: the token
      buffer OpenCode keeps below ``context_window``. On OpenCode 1, automatic compaction starts after a call whose
      tokens reach ``context_window`` minus this buffer; unset, the buffer is the smaller of 20000 and
      ``max_output_tokens``. It moves only that trigger. The config refuses the other version's name when it loads
      (``_compaction_buffer_name_error``); the seed refuses it again, and a buffer of ``context_window`` or more,
      which would compact after every call. ``compaction.prune`` stays refused: it rewrites earlier tool output, so
      later calls stop extending the earlier calls' prefix.
    - ``agent.build.steps`` (a positive integer): the step limit of OpenCode's ``build`` agent, which the session
      runs, for each prompt. From the call at the limit on, OpenCode adds an assistant message to each request that
      asks for a text answer. It still offers the tools, so a model that keeps calling them runs past the limit.
      Other ``build`` fields would replace the adapter's prompt, model or sampling. Token capture recognizes that
      message (``nemo_gym.models.token_capture.harness_notes``) and keeps the calls after it chained.
    - ``agent.general`` and ``agent.explore`` set to ``{disable: true}``: hides a built-in subagent from the ``task``
      tool, so the tool offers the session's own subagents alone.
    - ``agent.<name>`` with ``mode: subagent``: a subagent of the session's own (``_subagent_definition_error``). It
      runs on the session's model with the session's sampling; its calls are captured with the rollout's and carry
      its own OpenCode session, which the observations report as a child invocation.
    """
    unsupported = sorted(
        opencode_config.keys() - {"permission", "tools", "snapshot", "attachment", "compaction", "agent"}
    )
    if unsupported:
        return (
            "supports permission, tools, snapshot, attachment, compaction.auto, compaction.reserved (OpenCode 1), "
            f"compaction.buffer (OpenCode 2), agent.build.steps and subagents only; unsupported: {unsupported}"
        )
    if "snapshot" in opencode_config and type(opencode_config["snapshot"]) is not bool:
        return "snapshot must be a boolean"
    compaction = opencode_config.get("compaction", {})
    if not isinstance(compaction, Mapping) or compaction.keys() - {"auto", "reserved", "buffer"}:
        return "compaction supports only auto and reserved (OpenCode 1), or auto and buffer (OpenCode 2)"
    if "auto" in compaction and not isinstance(compaction["auto"], bool):
        return "compaction.auto must be true or false"
    for key in ("reserved", "buffer"):
        if key in compaction and (type(compaction[key]) is not int or compaction[key] <= 0):
            return f"compaction.{key} must be a positive integer"
    agent = opencode_config.get("agent", {})
    if not isinstance(agent, Mapping):
        return "agent must be a mapping of agent names to definitions"
    for name, definition in agent.items():
        if name == "build":
            if not isinstance(definition, Mapping) or definition.keys() - {"steps"}:
                return "agent.build supports only steps"
            if "steps" in definition and (type(definition["steps"]) is not int or definition["steps"] <= 0):
                return "agent.build.steps must be a positive integer"
        elif name in _OPENCODE_BUILTIN_SUBAGENTS and definition == {"disable": True}:
            continue
        elif (error := _subagent_definition_error(str(name), definition)) is not None:
            return error
    return None


def _is_opencode2(opencode_version: Any) -> bool:
    """Whether ``opencode_version`` selects OpenCode 2, whose interfaces the ``opencode2`` package covers."""
    try:
        return opencode_major(opencode_version) >= 2
    except (AttributeError, ValueError):
        return False


def _compaction_buffer_name_error(opencode_version: Any, opencode_config: Mapping[str, Any]) -> str | None:
    """Return why ``opencode_config`` names the compaction buffer as the other OpenCode version does, or ``None``.

    OpenCode 1 names the buffer ``compaction.reserved`` and OpenCode 2 ``compaction.buffer``. Each version is given only
    its own name: OpenCode 1.17 drops a compaction key it does not know, so a run given ``buffer`` would compact at the
    default threshold without an error (1.19.6 reads ``buffer`` as ``reserved``).
    """
    compaction = opencode_config.get("compaction")
    if not isinstance(compaction, Mapping):
        return None
    major = 2 if _is_opencode2(opencode_version) else 1
    key, other = ("buffer", "reserved") if major == 2 else ("reserved", "buffer")
    if other not in compaction:
        return None
    return (
        f"opencode_version {opencode_version} is OpenCode {major}: remove compaction.{other} and set "
        f"compaction.{key} (OpenCode {major}'s name for the buffer)"
    )


def _configured_subagents(opencode_config: Mapping[str, Any]) -> list[str]:
    """The names of the subagents ``opencode_config`` defines (``agent.<name>.mode == "subagent"``)."""
    agent = opencode_config.get("agent")
    if not isinstance(agent, Mapping):
        return []
    return [
        str(name)
        for name, definition in agent.items()
        if isinstance(definition, Mapping) and definition.get("mode") == "subagent"
    ]


def _build_step_limit(opencode_config: Mapping[str, Any]) -> int | None:
    """The configured ``agent.build.steps``, or None when OpenCode runs without a step limit."""
    agent = opencode_config.get("agent")
    build = agent.get("build") if isinstance(agent, Mapping) else None
    steps = build.get("steps") if isinstance(build, Mapping) else None
    return steps if type(steps) is int and steps > 0 else None


def _continues_the_prompt(messages: Sequence[Mapping[str, Any]], index: int) -> bool:
    """Whether the user message at ``index`` is one that OpenCode's compaction adds, not a new prompt."""
    if any(part.get("type") == "compaction" for part in messages[index].get("parts") or []):
        return True
    # After an automatic compaction's summary, OpenCode continues the prompt with a user message: a synthetic
    # "Continue if you have next steps" text, or a replay of the prompt when the compaction was for an overflow.
    return index > 0 and messages[index - 1]["info"].get("summary") is True


def _is_compaction_summary(info: Mapping[str, Any]) -> bool:
    """Whether an exported assistant message is a compaction summary.

    OpenCode 1.17 marks a summary ``summary: true`` and names ``compaction`` as its agent; either marker is enough.
    """
    return info.get("summary") is True or info.get("agent") == "compaction"


def reached_step_limit(export: Mapping[str, Any], steps: int | None) -> bool:
    """Whether the last prompt of an OpenCode export reached the step limit that ``steps`` sets.

    OpenCode 1.17.11's ``opencode run`` runs the session loop in packages/opencode/src/session/prompt.ts. Its counter
    ``step`` grows by one on each pass of the loop, and ``isLastStep = step >= maxSteps``: from that pass on, each
    build call appends MAX_STEPS_PROMPT as an assistant message but still offers the tools and leaves toolChoice
    unset. So the note asks for a final answer and does not force one, and the model may keep calling tools.

    Compaction does not reset the counter, and its passes count too (packages/opencode/src/session/compaction.ts).
    A build call and a compaction's summary call each take a pass and save an assistant message. A pass can also
    only start a compaction, when the last finished call overflowed; it saves a user message with a compaction part
    and no ``overflow`` field. A compaction that a build call starts sets ``overflow`` and takes no pass of its own.
    The user messages that compaction adds are not new prompts (``_continues_the_prompt``).
    """
    if steps is None:
        return False
    messages = export.get("messages") or []
    prompt = max(
        (
            index
            for index, message in enumerate(messages)
            if message["info"].get("role") == "user" and not _continues_the_prompt(messages, index)
        ),
        default=-1,
    )
    passes = 0
    for message in messages[prompt + 1 :]:
        parts = message.get("parts") or []
        if message["info"].get("role") == "assistant" or any(
            part.get("type") == "compaction" and "overflow" not in part for part in parts
        ):
            passes += 1
    return passes >= steps


class OpenCodeAgentConfig(BaseResponsesAPIAgentConfig):
    gzip_requests_enabled: bool = False
    resources_server: ResourcesServerRef | None = None
    model_server: Optional[ModelServerRef] = None
    model_sidecar: ModelSidecarConfig | None = None
    concurrency: int = 8
    command: str = "opencode"
    model: str = "openai/gpt-4o-mini"
    openai_api_key: str = ""  # pragma: allowlist secret
    openai_base_url: Optional[str] = None
    # extra env vars for the subprocess e.g. API keys
    env: dict[str, str] = Field(default_factory=dict)
    workspace_root: str = "outputs/opencode_agent/workspaces"
    repo_dir: Optional[str] = None
    thinking: bool = True
    image_input: bool = Field(
        default=False,
        description=(
            "Declare image input on the Gym model in sandbox sessions even when the prompt has no images, so that "
            "OpenCode sends the model images its tools return, such as task files it reads. A prompt with images "
            "always declares it, for that activation and every later one in the session."
        ),
    )
    system_prompt: Optional[str] = None
    system_prompt_mode: Literal["append", "replace"] = "append"
    timeout: int = 900
    extra_args: list[str] = []
    opencode_config: dict[str, Any] = Field(default_factory=dict)
    context_window: int = 262144
    max_output_tokens: int = 131072
    opencode_version: str = OPENCODE_VERSION
    opencode_repo: str | None = None
    harness_build: HarnessBuild | None = None

    # Optional verified, preinstalled runtime for sandboxes without download egress.
    sandbox_path_prefix: list[str] = Field(default_factory=list)
    sandbox_executable_path: str | None = None
    sandbox_executable_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    # The native model ID affects OpenCode's model-family prompts and tools.
    # Preserve the existing alias unless a benchmark explicitly qualifies another ID.
    sandbox_model_id: str = "dummy_model"

    # Used only when Resources does not supply a borrowed sandbox.
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    network_access: SandboxNetworkAccess = Field(
        default="inherit",
        description=(
            "Egress of a sandbox OpenCode creates: `model_only` allows only the model server's host, "
            "`model_and_tools` also each MCP grant's host. A restricted sandbox cannot download OpenCode, so set "
            "`sandbox_executable_path` (or use an image with the runtime already at the cache path). A borrowed task "
            "sandbox keeps its owner's network, so a session that borrows one rejects any other value than `inherit`."
        ),
    )
    sandbox_install_timeout_seconds: float = Field(default=600, gt=0, allow_inf_nan=False)
    # Connection and per-call timeout of a sandbox session's MCP tool grants. Unset, OpenCode connects within 30 s
    # and each call gets the MCP SDK's 60 s.
    mcp_tool_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # Where each session keeps its supervisor files and OpenCode's HOME and data. With checkpointing it must be on
    # the sandbox's snapshotted disk, so a restore finds the saved conversation.
    sandbox_session_root: str = "/tmp/nemo-gym-opencode-sessions"
    # How long a launch may stay paused for checkpoints in all, beyond `timeout`. Paused time does not count against
    # `timeout`; a launch paused for longer fails, so size it to cover the longest checkpoint commit.
    checkpoint_pause_allowance_seconds: float = Field(default=3600, ge=0, allow_inf_nan=False)
    # The sandbox port of the model relay OpenCode calls the model through, on a sandbox whose snapshots keep
    # processes: a restore re-points the relay at the replacement attempt while OpenCode keeps running.
    sandbox_model_relay_port: int = Field(default=18431, gt=0, lt=65536)

    # Sandbox sessions only. Absolute sandbox paths of OpenCode plugin files that the sandbox owner staged,
    # loaded after Gym's own plugins in this order. Seed fails with 422 if one is not a regular file.
    plugins: list[str] = Field(default_factory=list)
    # Sandbox sessions only. Offline runtime bundle beside the binary, each pinned the same way: an rg for OpenCode's
    # grep/glob tools, and a tar archive of the plugin dependencies OpenCode otherwise installs at every start.
    # Either is a file already inside the sandbox and requires its SHA-256, which is checked there.
    sandbox_ripgrep_path: str | None = None
    sandbox_ripgrep_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    # Sandbox sessions only. Without a pinned rg or one on the task PATH, setup fails; true lets OpenCode download
    # ripgrep on demand instead, which works only where the sandbox can reach GitHub.
    sandbox_ripgrep_download: bool = False
    # Sandbox sessions only. Without a pinned rg, setup first runs `rg --version` on the task PATH and keeps a working
    # rg. Otherwise the agent server downloads ripgrep 15.1.0 on its own host, checks it against the release's pinned
    # SHA-256, and uploads it into the session's private cache, so a sandbox without network still gets one. False
    # leaves a missing rg to the installer's package install (or to sandbox_ripgrep_download, which also turns this off).
    sandbox_ripgrep_upload: bool = True
    sandbox_plugin_dependencies_path: str | None = None
    sandbox_plugin_dependencies_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    # Sandbox sessions only. Instead of that archive, an absolute sandbox folder holding the npm tarballs of the
    # plugin dependencies, each named <SHA-256>.tgz, that plugin_dependencies/<opencode_version>/packages.sha256 lists.
    # Each is checked like the archive and unpacked at its node_modules path, beside that release's package.json and
    # package-lock.json, so the folder can come from a store that mirrors npm tarballs.
    sandbox_plugin_dependency_packages_dir: str | None = None
    # Sandbox sessions only. Absolute sandbox directory, outside the task workdir, where each activation's capture
    # also writes `opencode export` of every OpenCode session and the event log, for the sandbox owner to read after
    # agent close. A sandbox the agent owns keeps them only as long as the provider keeps its files after close.
    export_dir: str | None = None
    # Sandbox sessions only. Absolute sandbox path of an OpenCode session export staged by the owner. When the file
    # exists at seed, it is imported and the first activation continues that session; its messages stay history.
    session_import_path: str | None = None
    # Sandbox sessions only. Close also returns an ordinary session's own turns (one per saved assistant reply,
    # compaction summaries left out), as continuation sessions always do, so rollout collection joins each captured
    # call to its step and the harness evidence checks can match them. Without them, collection builds one turn per
    # captured call with no message ID, every call is reported as an unmatched assistant message, and the summary call
    # of a compaction is counted as a step too.
    return_session_trajectory: bool = True
    # Sandbox sessions only. Leave OpenCode's compaction summaries out of the response output. A summary is an
    # assistant message like any other, so a run that ends on a compaction otherwise hands a verifier that grades the
    # last assistant text the summary instead of an answer. Off by default, so the output keeps every assistant
    # message; the compaction record in the observations keeps the summary either way.
    exclude_compaction_summaries: bool = False
    # Sandbox sessions only. Let OpenCode's run load the task repository's project config and instruction files
    # (AGENTS.md or CLAUDE.md, opencode.json, .opencode/), as it does when started in that repository. The configuration
    # Gym passes is merged last and still wins. Off by default, so a repository cannot add instructions, agents, plugins
    # or tools.
    session_project_config: bool = False

    @model_validator(mode="after")
    def _validate_model_sidecar(self) -> Self:
        if self.model_sidecar is not None and (self.model_server is None or self.model_server.name != "policy_model"):
            raise ValueError("model_sidecar requires the policy_model vLLM model server")
        if self.model_sidecar is not None and (
            self.model_sidecar.max_lifetime_s < self.timeout + self.session_close_timeout_seconds
        ):
            raise ValueError("model_sidecar.max_lifetime_s must cover the run and the session close")
        return self

    @model_validator(mode="after")
    def _validate_prompt_agent(self) -> Self:
        if self.system_prompt_mode == "replace" and any(
            arg == "--agent" or arg.startswith("--agent=") for arg in self.extra_args
        ):
            raise ValueError(
                "OpenCode replacement selects the build agent; remove --agent from extra_args "
                "or use system_prompt_mode='append'."
            )
        return self

    # Sandbox sessions: sent as chat `reasoning_effort` on every request (the model's reasoningEffort
    # option), e.g. "max". None sends none.
    reasoning_effort: Optional[str] = None
    # The assistant-message field in which OpenCode replays each turn's reasoning. None sets no field: by default
    # (`separate_reasoning_in_chat_replies: false`), Gym's vllm_model serves reasoning inline in content, so OpenCode
    # would replay that field empty.
    interleaved_reasoning_field: str | None = "reasoning_content"
    # Sandbox sessions: "remaining_context" sends no max_tokens, so the endpoint chooses the output
    # budget from the context left; "fixed" caps every call at max_output_tokens.
    output_token_policy: Literal["fixed", "remaining_context"] = "fixed"
    # Sandbox sessions: keep OpenCode's first rendered environment date for the session, including subagent calls.
    # A date that changes at midnight near the start of the prompt invalidates the endpoint's whole cached prefix.
    cache_prompt_date: bool = False
    # Sandbox sessions: declare context_window and max_output_tokens as the model's limits. False leaves
    # the model's size unknown to OpenCode, which then compacts only when the endpoint reports an overflow.
    declare_model_limits: bool = True
    # Sandbox sessions: accept a task workdir of "/" (images without a WORKDIR). The runtime and session
    # files then sit under /tmp inside it, as a harness's own files do there.
    allow_root_workdir: bool = False
    # Sandbox sessions: send the instruction as `opencode run` builds it from one argv word (see
    # argv_prompt), which is what a model sees when its launcher passes the instruction as an argument.
    argv_prompt_quoting: bool = False
    # Sandbox sessions: raise the oom_score_adj of OpenCode and everything it starts to 1000 (0 when
    # the sandbox starts it below zero), so a memory-cgroup OOM kill picks agent work rather than the
    # sandbox's exec daemon or the supervisor.
    raise_oom_score_adj: bool = False
    # Sandbox sessions: return a failed run (a nonzero exit, an error on the last assistant turn, no
    # terminal assistant result) as a gradable `failed` response, as Harbor grades after any agent exit,
    # when the supervisor confirmed cleanup, the runner started OpenCode, any required Gym MCP tools
    # connected and were confirmed, a model step ran, the run's output was captured, neither the last assistant
    # turn's error nor an error event OpenCode printed is a transient model-endpoint failure, and the sandbox
    # still runs and answers a command. A model error OpenCode reported itself keeps its classified cause for
    # the outcome policy instead. Anything else stays an execution error.
    verify_after_agent_error: bool = False

    @model_validator(mode="after")
    def _validate_source_build(self) -> Self:
        if version := HarnessBuild.runtime_version(
            name="opencode", repo=self.opencode_repo, version=self.opencode_version, build=self.harness_build
        ):
            if self.sandbox_executable_path or self.sandbox_executable_sha256:
                raise ValueError("Unset sandbox_executable_path and sandbox_executable_sha256 for an OpenCode commit")
            self.opencode_version = version
        return self

    @model_validator(mode="after")
    def _validate_compaction_buffer_name(self) -> Self:
        # Refused when the config loads: a config that every seed would refuse stops the server at startup, and the
        # local path, which has no seed, does not hand OpenCode the other version's name. The seed checks again, for a
        # config changed after it loaded.
        error = _compaction_buffer_name_error(self.opencode_version, self.opencode_config)
        if error is not None:
            raise ValueError(error)
        return self

    @property
    def command_parts(self) -> list[str]:
        return shlex.split(self.command)

    @model_validator(mode="after")
    def _validate_gzip_version(self) -> Self:
        if self.gzip_requests_enabled and _is_opencode2(self.opencode_version):
            raise ValueError(
                "gzip_requests_enabled works only in OpenCode 1 agent sessions. OpenCode 2 is unsupported."
            )
        return self


class OpenCodeAgentRunRequest(BaseRunRequest):
    """Request for the deprecated local episode entry point in ``legacy_app.py``."""

    model_config = ConfigDict(extra="allow")


class OpenCodeAgentVerifyResponse(BaseVerifyResponse):
    """Result from the deprecated local episode entry point in ``legacy_app.py``."""

    model_config = ConfigDict(extra="allow")
    turns_used: int = 0
    finished_naturally: bool = False
    ng_agent_observations: Optional[AgentObservationBundle] = Field(
        default=None, exclude_if=lambda value: value is None
    )


class OpenCodeAgent(SimpleResponsesAPIAgent):
    """Run OpenCode locally or in a borrowed or agent-owned sandbox session."""

    @staticmethod
    def _reported_model_error(
        native_result: Mapping[str, Any], cleanup: dict | None, *, reprompted: bool = False
    ) -> bool:
        """Recognize a completed API error or context limit; checked on ``_CLASSIFIED_OPENCODE_VERSIONS``.

        Independent worker failures, cleanup errors and timeouts are not provider reports. ``opencode run`` exits 1
        on a reported error, except that OpenCode 1.15.x exits 0 when compaction itself overflows, so a context limit
        accepts exit 0 too. A launch that ``reprompted`` a saved conversation ran ``reprompt_opencode.sh``, which
        exits 0 once the server answered.
        """
        finishes = {_API_ERROR: None, CONTEXT_OVERFLOW_ERROR: "error"}
        error = native_result.get("error") or {}
        name = error.get("name")
        if _model_request_status(error) is not None:
            # A failure that the model server reported inside its reply is an API error under another name.
            finishes[name] = None
        return (
            cleanup is not None
            and (
                cleanup["return_code"] == 0
                if reprompted
                else cleanup["return_code"] == 1 or (cleanup["return_code"] == 0 and name == CONTEXT_OVERFLOW_ERROR)
            )
            and not cleanup["timed_out"]
            and not cleanup["error"]
            and name in finishes
            and native_result.get("finish") == finishes[name]
            and bool(native_result.get("time", {}).get("completed"))
        )

    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Read the status or transport retry marker of OpenCode's error; checked on ``_CLASSIFIED_OPENCODE_VERSIONS``.

        The status is that of an APIError or of a failure that the model server reported inside its reply
        (``_model_request_status``).

        OpenCode marks connection resets, header timeouts, decompression failures and
        interrupted streams retryable without an HTTP status. Preserve that evidence;
        the Environment Server still decides whether to retry the episode.
        """
        if native_result.get("timed_out"):
            return AgentOutcome(failure_kind=AGENT_TIMEOUT)
        if native_result.get("incomplete_reason") == "max_output_tokens":
            return AgentOutcome(failure_kind=MODEL_OUTPUT_LIMIT)
        error = native_result.get("error") or {}
        if error.get("name") == CONTEXT_OVERFLOW_ERROR:
            return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
        status = _model_request_status(error)
        if status is not None:
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)
        data = error.get("data") or {}
        if error.get("name") == _API_ERROR and data.get("statusCode") is None and data.get("isRetryable") is True:
            return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
        return AgentOutcome(failure_kind="unknown")

    config: OpenCodeAgentConfig
    # Sandbox sessions run the CLI inside the task sandbox, which calls the model server from there.
    calls_model_from_sandbox: ClassVar[bool] = True
    supports_row_reasoning_effort: ClassVar[bool] = True
    # A one-activation session in a sandbox the agent borrows pauses OpenCode in place at a checkpoint and resumes
    # its saved conversation after a crash. Sessions the agent cannot capture restart (``_seed_restarts``).
    checkpoint_mode: ClassVar[str] = "exported"
    # A re-bound session renders its configuration again, with the MCP grants of the seed that re-binds it.
    rebinds_tool_accesses: ClassVar[bool] = True
    _local_setup_task: asyncio.Task[str | None] | None = PrivateAttr(default=None)
    sem: Semaphore = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        self.sem = Semaphore(self.config.concurrency)

    @property
    def _opencode2(self) -> bool:
        """Whether ``opencode_version`` selects OpenCode 2, whose interfaces the ``opencode2`` package covers."""
        return _is_opencode2(self.config.opencode_version)

    @property
    def _sandbox_runtime(self) -> str:
        build = self.config.harness_build
        key = f"git-{build.cache_key}" if build else self.config.opencode_version
        return f"{SANDBOX_RUNTIME_PREFIX}{key}"

    def _check_row_reasoning_effort(self, effort: str | None) -> None:
        super()._check_row_reasoning_effort(effort)
        if effort is not None and self.config.model_server is None:
            raise AgentSessionConflictError("OpenCode requires a Gym model_server for per-row reasoning_effort")

    async def _ensure_local_runtime(self) -> str | None:
        """Install the local runtime once; for OpenCode 2, return the pinned release binary to run."""
        if self.config.harness_build or re.fullmatch(r"[0-9a-fA-F]{40}", self.config.opencode_version):
            raise HTTPException(422, "An OpenCode commit requires a sandbox agent session")
        if self._local_setup_task is None:
            if self._opencode2 and self.config.command == "opencode":
                install = asyncio.to_thread(ensure_opencode2, self.config.opencode_version)
            elif self._opencode2:
                # A configured command is the OpenCode 2 binary to run; nothing is installed.
                install = asyncio.sleep(0)
            else:
                install = asyncio.to_thread(ensure_opencode, self.config.opencode_version)
            self._local_setup_task = asyncio.create_task(install)
            self._local_setup_task.add_done_callback(self._clear_failed_local_setup)
        setup = self._local_setup_task
        try:
            return await asyncio.shield(setup)
        except asyncio.CancelledError:
            raise
        except Exception:
            if self._local_setup_task is setup:
                self._local_setup_task = None
            raise

    def _clear_failed_local_setup(self, task: asyncio.Task[None]) -> None:
        # All shielded waiters may have gone away before the installer fails.
        failed = task.cancelled() or task.exception() is not None
        if failed and self._local_setup_task is task:
            self._local_setup_task = None

    @staticmethod
    def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                OpenCodeAgent._deep_merge(base[key], value)
            else:
                base[key] = value
        return base

    def _workspace_root(self) -> Path:
        """Create a fresh per-rollout workspace directory and return it.

        The full uuid plus exist_ok=False: a name collision must fail this
        rollout loudly rather than silently merge two live rollouts' trees.
        """
        root = Path(self.config.workspace_root).expanduser() / f"opencode_{uuid4().hex}"
        if not root.is_absolute():
            root = Path.cwd() / root
        root.mkdir(parents=True, exist_ok=False)
        return root

    def _repo_dir(self, fallback: Path) -> Path:
        """Return the configured persistent repository or the temporary fallback."""
        if not self.config.repo_dir:
            return fallback
        root = Path(self.config.repo_dir).expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _resolve_model_base_url(self, rollout_id: Optional[str] = None) -> str:
        if self.config.model_server is None:
            return ""
        return self.resolve_model_base_url(self.config.model_server.name, rollout_id)

    def _effective_model(self) -> str:
        return f"nemo/{self.config.model}" if self.config.model_server else self.config.model

    def _build_opencode_config(self, rollout_id: Optional[str] = None) -> dict[str, Any]:
        config = self._deep_merge({}, copy.deepcopy(_without_empty_tools(self.config.opencode_config)))
        if self.config.model_server:
            providers = config.setdefault("provider", {})
            nemo = providers.setdefault("nemo", {"npm": "@ai-sdk/openai-compatible"})
            nemo.setdefault("options", {}).update(
                {"baseURL": self._resolve_model_base_url(rollout_id), "apiKey": "EMPTY"}  # pragma: allowlist secret
            )
            model = nemo.setdefault("models", {}).get(self.config.model, {})
            if self.config.interleaved_reasoning_field is not None:
                model.setdefault("interleaved", {"field": self.config.interleaved_reasoning_field})
            self._deep_merge(
                model,
                {
                    "name": self.config.model,
                    "limit": {"context": self.config.context_window, "output": self.config.max_output_tokens},
                },
            )
            effort = current_model_call_reasoning_effort()
            if effort and not self._opencode2:
                model.setdefault("options", {})["reasoningEffort"] = effort
            nemo["models"] = {self.config.model: model}
        if self._model_call_capture_enabled() and not self._opencode2:
            apply_observability_patch(config)
        return config

    def _build_opencode2_local_config(self, rollout_id: Optional[str], label_file: Path) -> dict[str, Any]:
        """A local OpenCode 2 call's configuration: the OpenCode 1 form above, which OpenCode 2 migrates, without Code
        Mode (``opencode2.config.code_mode_off``), and the Gym plugin, which loads from a directory and labels model
        calls when capture is on."""
        config = self._build_opencode_config(rollout_id)
        config["permission"] = opencode2_config.code_mode_off(config.get("permission"))
        opencode2_config.background_compaction_off(config)
        for model in ((config.get("provider") or {}).get("nemo") or {}).get("models", {}).values():
            # OpenCode 2 assumes image input for a model it does not know; OpenCode 1 assumed text only.
            model.setdefault("modalities", {"input": ["text"], "output": ["text"]})
        options = {"labelFile": str(label_file)} if self._model_call_capture_enabled() else {}
        config.setdefault("plugins", []).append(
            {"package": OPENCODE2_PLUGIN_SOURCE.parent.as_uri(), "options": options}
        )
        return config

    def _write_opencode_config(self, work_dir: Path, rollout_id: Optional[str] = None) -> None:
        config = self._build_opencode_config(rollout_id)
        if not config:
            return
        (work_dir / "opencode.json").write_text(json.dumps(config, indent=2))

    def _env(self, data_home: str, rollout_id: Optional[str] = None) -> dict[str, str]:
        env = {**os.environ, "XDG_DATA_HOME": data_home}
        base_url = (
            self._resolve_model_base_url(rollout_id) if self.config.model_server else self.config.openai_base_url
        )
        api_key = "EMPTY" if self.config.model_server else self.config.openai_api_key  # pragma: allowlist secret
        if base_url:
            env["OPENAI_BASE_URL"] = base_url
        if api_key:
            env["OPENAI_API_KEY"] = api_key
        env.update({k: v for k, v in self.config.env.items() if v})
        if self.config.model_server is not None:
            env["OPENAI_BASE_URL"] = base_url
            env["OPENAI_API_KEY"] = "EMPTY"  # pragma: allowlist secret
        return env

    async def _run_opencode(
        self,
        instruction: str,
        system_prompt: Optional[str],
        *,
        rollout_id: Optional[str] = None,
        collect_observations: bool = True,
        trajectory: Optional[TrajectoryRecord] = None,
        timeout: float | None = None,
        terminal_metadata: dict[str, str] | None = None,
    ) -> tuple[list[Any], dict[str, int], str, AgentObservationBundle, Optional[_LocalRunFailure]]:
        """Run one headless OpenCode session and read its persisted artifact.

        The last element says how a run that ended on its own did not complete, and is None for a completed run
        or one that reached ``timeout``.
        """
        try:
            self.config._validate_prompt_agent()
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        timeout = self.config.timeout if timeout is None else timeout
        binary = await self._ensure_local_runtime()
        prompt = instruction if not system_prompt else f"{system_prompt}\n\n{instruction}"
        work_dir = self._workspace_root()
        project_dir = self._repo_dir(work_dir)
        data_home = work_dir / ".opencode-data"
        data_home.mkdir(parents=True, exist_ok=True)
        label_file = work_dir / OPENCODE2_LABEL_FILE
        if not self._opencode2:
            self._write_opencode_config(project_dir, rollout_id)
        env = self._env(str(data_home), rollout_id)
        if self._opencode2:
            # OpenCode 2 takes its configuration from the environment, which keeps it out of a persistent repo, and
            # its directory from PWD. The sandbox sessions' isolation keeps its hosted free models out of the run.
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(self._build_opencode2_local_config(rollout_id, label_file))
            env["PWD"] = str(project_dir)
            env.update(opencode2_config.ISOLATION)
        if system_prompt and self.config.system_prompt_mode == "replace":
            # Keep request-specific instructions out of a persistent repo's config file.
            overrides = json.loads(env.get("OPENCODE_CONFIG_CONTENT", "{}"))
            self._deep_merge(overrides, {"agent": {"build": {"prompt": system_prompt}}})
            env["OPENCODE_CONFIG_CONTENT"] = _serialize_replacement_config(overrides)
            prompt = instruction

        if self._opencode2:
            # `--standalone`: never run inside a background OpenCode service started with another configuration.
            command = [binary] if binary is not None else self.config.command_parts
            # A fixed title: OpenCode 2 would otherwise generate one with a model call outside the rollout.
            cmd = [*command, "run", "--standalone", "--title", "NeMo Gym", "-m", self._effective_model()]
        else:
            cmd = [*self.config.command_parts, "run", "-m", self._effective_model(), "--dir", str(project_dir)]
        if self.config.system_prompt_mode == "replace":
            cmd.extend(["--agent", "build"])
        if self.config.thinking:
            cmd.append("--thinking")
        cmd.extend(self.config.extra_args)
        cmd.append(prompt)

        try:
            timed_out = False
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(project_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                _, stderr = await proc.communicate()
                timed_out = True
                LOG.warning("opencode timed out after %ss", timeout)

            if proc.returncode not in (0, None):
                LOG.warning("opencode exited %d: %s", proc.returncode, stderr.decode(errors="replace")[:500])

            db_path = data_home / "opencode" / "opencode.db"
            untranslated: list[str] = []
            if self._opencode2 and db_path.is_file():
                translated = data_home / "opencode" / "sessions.db"
                labels = message_labels(label_file.read_text()) if label_file.is_file() else {}
                untranslated = await asyncio.to_thread(translate_store, db_path, translated, labels=labels)
                db_path = translated
            failure = None if timed_out else self._local_run_failure(db_path, proc.returncode, stderr)
            invocation_id = rollout_id or f"opencode-{uuid4().hex}"
            output_items, usage = (
                ([], {"input_tokens": 0, "output_tokens": 0, "cached_tokens": None})
                if timed_out
                else parse_opencode_session(
                    db_path, gym_reasoning=self.config.model_server is not None, terminal_metadata=terminal_metadata
                )
            )
            observations = AgentObservationBundle(schema_version="2.0", source="opencode")
            if collect_observations:
                try:
                    observations = _parse_opencode_session(
                        db_path,
                        invocation_id,
                        trajectory,
                        model_ref=self.config.model_server,
                        # This fresh local database is written by one OpenCode launch.
                        clock_domain=f"opencode-wall:{uuid4().hex}",
                        agent_instance=f"opencode-agent:{uuid4().hex}",
                        observation_schema_version="2.0",
                        ended_at_time_limit=timed_out,
                    )
                except Exception:
                    LOG.exception("failed to read OpenCode session artifact")
                    if trajectory is not None:
                        trajectory.gaps.append(ObservationGap(code="turns_unavailable"))
                    observations = AgentObservationBundle(
                        schema_version="2.0",
                        source="opencode",
                        records=[AgentInvocation(invocation_id=invocation_id)],
                        gaps=[
                            ObservationGap(code="agent_artifact_unavailable"),
                            ObservationGap(code="agent_transcript_unavailable"),
                            ObservationGap(code="model_call_ownership_unavailable"),
                        ],
                    )
            run_status = "incomplete" if timed_out else "completed" if failure is None else failure.status
            for invocation in observations.records:
                if not isinstance(invocation, AgentInvocation):
                    continue
                if invocation.parent_invocation_id is None:
                    invocation.status = run_status
                    if failure is not None:
                        invocation.error_type = failure.error_type
            if timed_out:
                observations.gaps.append(ObservationGap(code="agent_run_timeout"))
            if untranslated:
                LOG.warning("OpenCode 2 store records were not translated: %s", untranslated)
                observations.gaps.append(
                    ObservationGap(code="harness_records_untranslated", detail="; ".join(untranslated)[:2500])
                )
            return output_items, usage, self.config.model, observations, failure
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _local_run_failure(
        self, db_path: Path, return_code: Optional[int], stderr: bytes
    ) -> Optional[_LocalRunFailure]:
        """Classify a local run that ended on its own the way a sandbox session classifies its run.

        A provider failure OpenCode reported after its own retries (an endpoint outage, a rejected request) fails
        the run with that failure's status. Any other nonzero exit fails it without a known cause. A context
        overflow leaves the response incomplete and gradable. Each failed response then carries its cause, so the
        caller's outcome policy decides whether it is graded.
        """
        native_result = last_assistant_message(db_path)
        cleanup = {"return_code": return_code, "timed_out": False, "error": None}
        if self._reported_model_error(native_result, cleanup):
            if native_result["error"]["name"] == CONTEXT_OVERFLOW_ERROR:
                return _LocalRunFailure("incomplete", "context_limit", None, native_result)
            return _LocalRunFailure(
                "failed", "provider_error", _provider_error_message(native_result["error"]), native_result
            )
        if return_code in (0, None):
            return None
        message = format_error_message(
            f"OpenCode exited with code {return_code}", stderr=stderr.decode(errors="replace")
        )
        return _LocalRunFailure("failed", "server_error", message, {})

    async def _create_episode(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        rollout_id: Optional[str] = None,
        collect_observations: bool = True,
    ) -> AgentEpisode:
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "OpenCode requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
        body = body.model_copy(deep=True)
        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        user_message, input_system = _extract_instruction(body.input)
        system_parts = [
            p
            for p in (
                self.config.system_prompt,
                body.instructions if self.config.system_prompt_mode == "replace" else None,
                input_system,
            )
            if p
        ]
        system_prompt = "\n\n".join(system_parts) if system_parts else None
        prompt = user_message if system_prompt is None else f"{system_prompt}\n\n{user_message}"
        trajectory = (
            TrajectoryRecord(task_id="unscoped", rollout_id=rollout_id or "unscoped") if collect_observations else None
        )
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)

        terminal_metadata = {}
        output_items, usage, model_name, observations, failure = await self._run_opencode(
            user_message,
            system_prompt,
            rollout_id=rollout_id,
            collect_observations=collect_observations,
            trajectory=trajectory,
            timeout=timeout,
            terminal_metadata=terminal_metadata if self._token_id_capture_enabled() else None,
        )
        if collect_observations:
            observations.gaps.append(ObservationGap(code="no_sandbox_runtime"))

        if collect_observations:
            root = next(
                (
                    record
                    for record in observations.records
                    if isinstance(record, AgentInvocation) and record.parent_invocation_id is None
                ),
                None,
            )
            if root is not None and not any(
                getattr(item, "role", None) in {"user", "system", "developer"} for item in root.conversation
            ):
                conversation = [NeMoGymEasyInputMessage(role="user", content=prompt)]
                if system_prompt and self.config.system_prompt_mode == "replace":
                    conversation = [
                        NeMoGymEasyInputMessage(role="system", content=system_prompt),
                        NeMoGymEasyInputMessage(role="user", content=user_message),
                    ]
                root.conversation = [*conversation, *root.conversation]

        if not any(
            getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            for item in output_items
        ):
            LOG.warning("OpenCode produced no assistant message. Padding empty output")
            output_items.append(
                NeMoGymResponseOutputMessage(
                    id=f"msg_{uuid4().hex}",
                    content=[NeMoGymResponseOutputText(text="", annotations=[])],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            )

        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)

        run_outcome: dict[str, Any] = {}
        if failure is not None:
            run_outcome["status"] = failure.status
            if failure.message is not None:
                run_outcome["error"] = {"code": "server_error", "message": failure.message}
        response = NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=model_name,
            object="response",
            output=output_items,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=NeMoGymResponseUsage(
                input_tokens=input_tokens,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=usage.get("cached_tokens")),
                output_tokens=output_tokens,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(
                    reasoning_tokens=usage.get("reasoning_tokens", 0)
                ),
                total_tokens=input_tokens + output_tokens,
            ),
            metadata={AGENT_TIMEOUT_METADATA_KEY: str(timeout)},
            **terminal_metadata,
            **run_outcome,
        )
        if failure is not None and failure.status == "failed":
            fields = verification_failure_fields()
            if fields["failure_report"] is not None:
                response = response.model_copy(update=fields)
            response = self.report_outcome(response, failure.native_result)
        elif failure is not None and failure.error_type == "context_limit":
            response = self.report_context_limit(response)
        if trajectory is not None:
            response = response.model_copy(update={_INTERNAL_TRAJECTORY_KEY: trajectory.model_dump(mode="json")})
        return AgentEpisode(response=response, observations=observations)

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is not None:
            state = self._require_agent_session(session_id)
            assert isinstance(state, OpenCodeSandboxSession)
            if state.is_continuation:
                response = await self.activate_agent_session(request, body)
                verification_failure_fields(response)
                return response
            if request.path_params.get("rollout_id") != state.request.episode_id.capture_key:
                raise AgentSessionConflictError("OpenCode activation does not match the seeded session and rollout")
            participant = self.checkpoint_participant
            index = self._activation_index(request)
            if participant is not None:
                episode_id = EpisodeId.from_capture_key(request.path_params["rollout_id"])
                participant.check_session(session_id, episode_id)
                if index is not None and index == state.completed_activation and state.completed_reply is not None:
                    # The caller's checkpoint precedes the reply this activation already gave: give it again, to
                    # the request that produced it. An activation index names one request.
                    if state.completed_request_digest != _request_digest(body):
                        raise AgentSessionConflictError(
                            "OpenCode sandbox sessions support one activation; retry the same request"
                        )
                    participant.answered_from_saved_reply(session_id, episode_id)
                    response = NeMoGymResponse.model_validate(state.completed_reply)
                    verification_failure_fields(response)
                    return response
                if index is not None and index != state.completed_activation + 1:
                    raise AgentSessionConflictError(f"OpenCode activation {index} is out of order")
            if state.task is None:
                if state.session is None:
                    raise AgentSessionConflictError(
                        "OpenCode session was restored and not re-bound: seed it again first"
                    )
                # Parse only for a new activation: a retry is compared with the stored request instead,
                # so its media are never decoded again.
                prompt, system, media = self._session_input(body)
                state.activation_request = body.model_copy(deep=True)
                state.task = asyncio.create_task(
                    self._activation_task(
                        state, state.activation_request, prompt=prompt, system=system, media=media, index=index
                    )
                )
            elif body != state.activation_request:
                raise AgentSessionConflictError(
                    "OpenCode sandbox sessions support one activation; retry the same request"
                )
            response = (await asyncio.shield(state.task)).model_copy(deep=True)
            verification_failure_fields(response)
            return response
        # Only genuinely unseeded calls reach local execution; invalid or closed
        # session markers are rejected above, never retried on the host.
        if self.config.model_sidecar is not None:
            raise AgentSeedRejectedError("OpenCode model_sidecar requires a borrowed task sandbox session")
        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        participant = self.checkpoint_participant
        # Nothing of a local run is in a checkpoint: with checkpointing on it is a restart.
        async with participant.restart_call(rollout_id) if participant is not None else nullcontext():
            episode = await self._create_episode(
                body,
                rollout_id=rollout_id,
                collect_observations=isinstance(rollout_id, str),
            )
        if not isinstance(rollout_id, str):
            return episode.response
        return episode.response.model_copy(
            update={_INTERNAL_OBSERVATIONS_KEY: episode.observations.model_dump(mode="json")}
        )

    # -- partial-rollout checkpoints ----------------------------------------------------------------------------

    def _seed_restarts(self, body: AgentSeedSessionRequest) -> bool:
        # A sandbox the agent owns is in no checkpoint, and a multi-turn continuation session keeps its turns'
        # evidence outside one: their episodes start over after a crash. So does a session that continues an
        # imported conversation: a relaunch could not tell it from one that is not this task's. And so do OpenCode 2
        # sessions: the relaunch that resumes a saved conversation speaks OpenCode 1's server API and reads its store.
        # A model sidecar's supervisor belongs to this attempt and is not exported with the harness state.
        return (
            body.sandbox_access is None
            or body.continuation is not None
            or self.config.session_import_path is not None
            or self._opencode2
            or self.config.model_sidecar is not None
        )

    async def export_agent_sessions(
        self, session_keys: list[str], *, checkpoint_id: str
    ) -> dict[str, dict[str, JsonValue]]:
        """Each session's bookmark: its seed, where its files are, and what its launches so far produced.

        Every session is parked, its harness paused or not started, so nothing here changes while it is read.
        The sandbox itself is the resources server's to snapshot.
        """
        exported: dict[str, dict[str, JsonValue]] = {}
        for key in session_keys:
            state = self._session_state(key)
            if not isinstance(state, OpenCodeSandboxSession):
                raise TypeError(f"no open OpenCode session {key!r}")
            if state.session is None:
                # Restored and not re-bound yet: what the checkpoint it came from kept is still its state.
                exported[key] = dict(state.restored or {})
                continue
            session_state = dict(state.session.checkpoint_state())
            if state.adoption is not None:
                # Re-bound, the restored launch not taken over yet: it still holds this pause in the sandbox, and
                # the next restore must check it again instead of relaunching beside it.
                session_state |= {
                    "launch_started": True,
                    "pause_seq": state.adoption.pause_seq,
                    "supervisor_identity": state.adoption.identity,
                }
            exported[key] = {
                "request": state.request.model_dump(mode="json"),
                "session": session_state,
                "runtime": state.runtime,
                "sandbox_id": state.sandbox_id,
                "harness_session_id": state.harness_session_id,
                "task_context": dict(state.task_context),
                "launch_count": state.launch_count,
                "reprompted_conversation": state.reprompted_conversation,
                "launch_records": list(state.launch_records),
                "interrupted_tool_calls": state.interrupted_tool_calls,
                "interrupted_tool_call_ids": list(state.interrupted_tool_call_ids),
                "observations": state.observations.model_dump(mode="json") if state.observations else None,
                # A session that finished before the checkpoint launches nothing after a restore, so its
                # trajectory is kept here for the close.
                "trajectory": state.trajectory.model_dump(mode="json") if state.trajectory else None,
                "completed_activation": state.completed_activation,
                "completed_reply": state.completed_reply,
                "completed_request_digest": state.completed_request_digest,
            }
            if state.keeps_processes:
                exported[key] |= {
                    "keeps_processes": True,
                    "relay_gen": state.relay_gen,
                }
        return exported

    async def restore_agent_sessions(self, sessions: list[RestoredAgentSession]) -> None:
        """Install every session without a sandbox connection; the replacement attempt's seed re-binds it."""
        restored: dict[str, OpenCodeSandboxSession] = {}
        for session in sessions:
            saved = session.session
            runtime = str(saved["runtime"])
            if runtime != self._sandbox_runtime and (
                self.config.harness_build or runtime.startswith(f"{SANDBOX_RUNTIME_PREFIX}git-")
            ):
                raise AgentSeedRejectedError("OpenCode checkpoint belongs to a different build")
            request = AgentSeedSessionRequest.model_validate(
                saved["request"] | {"episode_id": session.episode_id.model_dump(mode="json")}
            )
            observations = saved.get("observations")
            trajectory = saved.get("trajectory")
            restored[session.session_key] = OpenCodeSandboxSession(
                request=request,
                session=None,
                runtime=runtime,
                sandbox_id=saved.get("sandbox_id"),
                model_ref=self.config.model_server,
                observations=AgentObservationBundle.model_validate(observations) if observations else None,
                harness_session_id=saved.get("harness_session_id"),
                task_context=dict(saved.get("task_context") or {}),
                checkpointed=True,
                launch_count=int(saved["launch_count"]),
                reprompted_conversation=bool(saved.get("reprompted_conversation", False)),
                launch_records=list(saved.get("launch_records") or []),
                interrupted_tool_calls=int(saved.get("interrupted_tool_calls") or 0),
                interrupted_tool_call_ids=list(saved.get("interrupted_tool_call_ids") or []),
                trajectory=_restored_trajectory(trajectory, request.episode_id.capture_key) if trajectory else None,
                completed_activation=int(saved.get("completed_activation") or 0),
                completed_reply=saved.get("completed_reply"),
                completed_request_digest=saved.get("completed_request_digest"),
                restored=dict(saved),
                keeps_processes=bool(saved.get("keeps_processes", False)),
                relay_gen=int(saved.get("relay_gen") or 0),
            )
        for key, state in restored.items():
            self._install_restored_session(key, state)

    async def _rebind_restored_agent_session_state(
        self, state: AgentSessionState, body: AgentSeedSessionRequest
    ) -> AgentSessionState:
        """Connect a restored session to the sandbox its replacement attempt borrows, a fork of the snapshot.

        The fork holds the session's files as of the checkpoint: the runtime, the supervisor files and the saved
        conversation. Files the snapshot does not hold are put back; a conversation it does not hold makes the next
        launch start the task afresh. A fork that also kept the session's processes may still run the launch the
        checkpoint held: it is taken over in place when it can be, and otherwise ended before a relaunch.
        """
        assert isinstance(state, OpenCodeSandboxSession)
        # The session's request becomes ``body`` after this hook, so the activation forwards the entries of ``body``.
        check_sandbox_access_env(body.sandbox_access, harness="OpenCode", reserved_prefixes=_RESERVED_ENV_PREFIXES)
        if state.task_context:
            self._check_task_mcp_grants(body, state.task_context)
        if state.session is not None:
            return state
        access = body.sandbox_access
        if access is None or not isinstance(access.connection, DirectSandboxConnection):
            raise AgentSeedRejectedError("A restored OpenCode session needs direct SandboxAccess to re-bind")
        provider = create_provider(
            resolve_provider_config(access.connection.provider_config_ref, get_global_config_dict())
        )
        try:
            sandbox = await AsyncSandbox.connect(access.connection.descriptor, provider=provider)
        except BaseException:
            await provider.aclose()
            raise
        saved_session = state.restored["session"]
        try:
            session = SandboxSession.rebind(
                sandbox,
                saved_session,
                workdir=access.workdir,
                harness="OpenCode",
                pausable=True,
                pause_mode="hold" if state.keeps_processes else "stop",
            )
            root = session.root_dir
            files = (f"{state.runtime}/opencode", f"{root}/{HARNESS_RUNNER_FILE}", f"{root}/{REPROMPT_SCRIPT.name}")
            if state.keeps_processes:
                files += (f"{root}/{MODEL_RELAY_SCRIPT.name}",)
            # A sandbox a restore just forked can refuse its first command; this check only reads.
            check = " && ".join(f"[ -e {quote(path)} ]" for path in files)
            for attempt in range(1, _RESTORED_CHECK_ATTEMPTS + 1):
                present = await exec_idempotent(
                    sandbox,
                    check,
                    what="OpenCode restored session check",
                    cwd="/",
                    timeout_s=self.config.session_close_timeout_seconds,
                )
                if present.error_type is None or attempt == _RESTORED_CHECK_ATTEMPTS:
                    break
                LOG.warning(
                    "OpenCode restored session check did not run (attempt %d/%d): %s",
                    attempt,
                    _RESTORED_CHECK_ATTEMPTS,
                    present.error_type,
                )
                await asyncio.sleep(_RESTORED_CHECK_RETRY_DELAY_S * attempt)
            if present.error_type is not None:
                # The check did not run, which says nothing about the files: fail this re-bind, do not install.
                self._check_sandbox_setup(check, present)
            build = self.config.harness_build
            if present.return_code == 0 and build and not await self._cached_build(sandbox, build):
                raise AgentSeedRejectedError("OpenCode checkpoint lost its executable during restore")
            if present.return_code != 0:
                LOG.warning("Restored OpenCode session %s lacks its runtime or files; installing them again", root)
                command = _sandbox_prepare_command(
                    access.workdir,
                    root,
                    state.runtime,
                    allow_root=self.config.allow_root_workdir and PurePosixPath(access.workdir) == PurePosixPath("/"),
                    export_dir=self.config.export_dir,
                )
                result = await exec_idempotent(
                    sandbox,
                    command,
                    what="OpenCode sandbox preparation",
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                self._check_sandbox_setup(command, result)
                # The pins the seed staged, so an image without network or root installs as it did at the seed.
                # ``state.session`` is not set yet: staging uses this connection and the session root.
                await self._install_session_files(
                    sandbox,
                    state,
                    root,
                    access.workdir,
                    state.runtime,
                    release_digests=await self._release_digests(),
                    checkpointed=True,
                    ripgrep=self._pinned_file("ripgrep"),
                    plugin_dependencies=self._plugin_dependencies(),
                    model_relay=state.keeps_processes,
                )
        except BaseException:
            # The seed that re-binds is retried: do not leave one connection behind per attempt.
            try:
                await sandbox.disconnect()
            except Exception:
                LOG.exception("Could not release the sandbox connection of a restored OpenCode session")
            raise
        state.session = session
        state.sandbox_id = sandbox.sandbox_id
        # What the seed set and a checkpoint does not carry.
        state.export_dir = self.config.export_dir
        state.opencode_environment = cli_environment(
            workdir=access.workdir,
            env={**_private_directories(root), **_OPENCODE_ISOLATION},
            path_prefix=self.config.sandbox_path_prefix,
        )
        if state.keeps_processes:
            try:
                await self._check_restored_launch(state, saved_session, replacement=body)
            except BaseException:
                # The seed is retried, and the retry must decide again: a session left re-bound would skip the
                # check and relaunch beside the launch the restore brought back.
                state.session = None
                state.adoption, state.adoption_ended = None, False
                try:
                    await sandbox.disconnect()
                except Exception:
                    LOG.exception("Could not release the sandbox connection of a restored OpenCode session")
                raise
        state.restored = None
        return state

    async def _check_restored_launch(
        self, state: OpenCodeSandboxSession, saved: Mapping[str, Any], *, replacement: AgentSeedSessionRequest
    ) -> None:
        """Decide what becomes of the launch a process-keeping restore brought back: take it over, or end it.

        Only a launch whose supervisor held a confirmed pause at the checkpoint can still run. It is taken over
        when its supervisor, its pause and its model relay all survived the restore, and also when it had already
        ended (its cleanup receipt is there): the take-over then just collects what it left, without the relay.
        Otherwise it is ended, without letting it run again, and the next launch reprompts the saved conversation as
        after a files-only restore. A check that cannot run twice fails the re-bind, so the retried seed checks again.
        So does a stop or an abandon that cannot be confirmed, so nothing is relaunched beside the launch.
        ``replacement`` is the seed of the attempt that continues the session.
        """
        pause_seq, identity = saved.get("pause_seq"), saved.get("supervisor_identity")
        if pause_seq is None or identity is None:
            if state.launch_count > 0:
                await self._stop_unheld_launch(state)
            return
        session = state.require_session()

        async def check() -> RestoredLaunch | NotResumable:
            return await check_restored(
                session.sandbox,
                session.session_dir,
                pause_seq=pause_seq,
                identity=identity,
                relay_status_path=f"{session.session_dir}/{RELAY_STATUS_FILE}",
                timeout=self.config.session_close_timeout_seconds,
            )

        verdict = await check()
        if isinstance(verdict, NotResumable) and verdict.reason == "check_failed":
            # The check itself could not run, which says nothing about the launch: it only reads, so ask again
            # before ending a launch that may be resumable.
            LOG.warning(
                "OpenCode restored-launch check failed for session %s (%s); checking once more",
                state.request.agent_session_id,
                verdict.detail,
            )
            verdict = await check()
        if isinstance(verdict, NotResumable) and verdict.reason == "check_failed":
            # Still nothing known about the launch: ending it could end one that is resumable.
            raise NgFailureEvent(
                boundary="harness",
                failure_kind=AGENT_ROUTE_FAILED,
                operation="opencode.setup",
                stage="seed",
                failure_reason=(
                    f"OpenCode could not check the restored launch of session {state.request.agent_session_id}: "
                    f"{verdict.detail}"
                ),
            )
        # A running OpenCode keeps the MCP servers, with their URLs and credentials, it was launched with: the
        # configured ones overlaid by the grants of the attempt that launched it (``state.request`` until the re-bind
        # ends). Only a relaunch renders the replacement attempt's, so a launch with MCP tools on either side, old or
        # replacement, is relaunched rather than taken over.
        reason, detail = (verdict.reason, verdict.detail) if isinstance(verdict, NotResumable) else (None, None)
        if reason is None and any(
            access.kind == "mcp"
            for request in (state.request, replacement)
            for access in self.effective_tool_accesses(request)
        ):
            reason, detail = "mcp_tool_grants", "the launch or its replacement attempt has MCP tools"
        if reason is None or reason == "launch_finished":
            state.adoption = RestoredLaunch(pause_seq=pause_seq, identity=identity)
            state.adoption_ended = reason == "launch_finished"
            return
        LOG.log(
            logging.INFO if reason in _EXPECTED_RESTORE_FALLBACKS else logging.WARNING,
            "OpenCode cannot resume in place: session %s, reason %s, detail %s; relaunching",
            state.request.agent_session_id,
            reason,
            detail,
        )
        await self._abandon_restored_launch(state, identity, reason=reason)

    async def _stop_unheld_launch(self, state: OpenCodeSandboxSession) -> None:
        """Stop what a process-keeping restore may have brought back of a launch that recorded no held pause.

        Such a launch cannot be taken over: no supervisor is named. Its supervisor may still wait in the old launch
        directory, for example holding the launch for a pause it was asked before it started, so it is told to stop
        before the relaunch. A launch that had ended answers from its receipt. A stop that cannot be confirmed is
        logged and raises: the re-bind fails, rather than relaunch beside the launch, and its retry stops it again.
        """
        session = state.require_session()
        timeout = self.config.session_close_timeout_seconds
        try:
            async with asyncio.timeout(timeout + 10):
                await stop_and_confirm_cleanup(
                    session.sandbox,
                    session_dir=session.session_dir,
                    workdir=session.workdir,
                    timeout=timeout,
                    harness="OpenCode",
                )
        except Exception:
            LOG.exception("OpenCode could not stop the restored launch of session %s", state.request.agent_session_id)
            raise

    async def _abandon_restored_launch(self, state: OpenCodeSandboxSession, identity: str, *, reason: str) -> None:
        """End a restored launch that will not be taken over, so nothing of it runs beside its relaunch.

        The abandon kills and is safe to repeat, so a failed one is tried once more. One that still fails is logged
        and raises: whatever of the launch survived could run beside a relaunch, so the re-bind or the activation
        that asked fails instead, and its retry ends the launch again. A close goes on (see its hook).
        """
        session = state.require_session()
        for attempt in (1, 2):
            try:
                receipt = await abandon_launch(
                    session.sandbox,
                    session.session_dir,
                    identity=identity,
                    timeout=self.config.session_close_timeout_seconds,
                    harness="OpenCode",
                )
                break
            except Exception as error:
                if attempt == 2 or is_harness_termination_failure(error):
                    LOG.exception(
                        "OpenCode could not abandon the restored launch of session %s (reason %s)",
                        state.request.agent_session_id,
                        reason,
                    )
                    raise
                LOG.warning(
                    "OpenCode abandon of the restored launch of session %s failed (%r); trying once more",
                    state.request.agent_session_id,
                    error,
                )
        LOG.log(
            logging.INFO if reason in _EXPECTED_RESTORE_FALLBACKS else logging.WARNING,
            "OpenCode abandoned a restored launch: session %s, reason %s, receipt %s",
            state.request.agent_session_id,
            reason,
            json.dumps(dict(receipt), sort_keys=True),
        )

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> OpenCodeSandboxSession:
        """Prepare only the harness runtime; Resources owns borrowed task setup."""
        if self.config.model_server is None:
            raise HTTPException(422, "OpenCode sandbox execution requires model_server")
        owns_sandbox = body.sandbox_access is None
        if self.config.model_sidecar is not None and self._token_id_capture_configured():
            raise AgentSeedRejectedError("OpenCode model_sidecar cannot export training-token capture")
        if self.config.model_sidecar is not None and owns_sandbox:
            raise AgentSeedRejectedError("OpenCode model_sidecar requires a borrowed task sandbox")
        if owns_sandbox:
            if not self.config.sandbox_provider:
                raise HTTPException(422, "OpenCode requires sandbox_access or a configured sandbox_provider")
            spec = SandboxSpec(**{"workdir": "/app", **self.config.sandbox_config})
            workdir = spec.workdir
            provider_ref = self.config.sandbox_provider
        else:
            if not isinstance(body.sandbox_access.connection, DirectSandboxConnection):
                raise HTTPException(422, "OpenCode requires direct SandboxAccess")
            if self.config.network_access != "inherit":
                raise AgentSeedRejectedError(
                    "OpenCode network_access applies only to a sandbox it creates, not a borrowed one"
                )
            check_sandbox_access_env(body.sandbox_access, harness="OpenCode", reserved_prefixes=_RESERVED_ENV_PREFIXES)
            workdir = body.sandbox_access.workdir
            provider_ref = body.sandbox_access.connection.provider_config_ref
        if not isinstance(workdir, str):
            raise HTTPException(422, "OpenCode sandbox workdir must be absolute")
        normalized_workdir = PurePosixPath(workdir)
        root_workdir = self.config.allow_root_workdir and normalized_workdir == PurePosixPath("/")
        if (
            not normalized_workdir.is_absolute()
            or "\x00" in workdir
            or ".." in normalized_workdir.parts
            or (normalized_workdir in (PurePosixPath("/"), PurePosixPath("/tmp")) and not root_workdir)
            or str(normalized_workdir).startswith("/tmp/nemo-gym-opencode")
        ):
            raise HTTPException(
                422, "OpenCode sandbox workdir must be absolute and separate from adapter runtime/session storage"
            )
        unsupported = [
            access.name
            for access in self.effective_tool_accesses(body)
            if access.required and not isinstance(access, MCPToolAccess)
        ]
        if unsupported:
            raise HTTPException(
                422,
                "OpenCode in the task sandbox supports only MCP tool grants; required grants it cannot use: "
                + ", ".join(sorted(unsupported)),
            )
        colliding = _colliding_mcp_grants(
            [access.name for access in self.effective_tool_accesses(body) if isinstance(access, MCPToolAccess)]
        )
        if colliding:
            raise HTTPException(
                422,
                "OpenCode names each MCP tool <grant>_<tool>, writing characters other than letters, digits, '_' and "
                f"'-' as '_', so the grants {colliding[0]!r} and {colliding[1]!r} can give two tools one name, and the "
                "later would replace the earlier: rename one of them",
            )
        if not isinstance(self.config.opencode_version, str) or not re.fullmatch(
            r"\d+\.\d+\.\d+", self.config.opencode_version
        ):
            raise HTTPException(422, "OpenCode sandbox execution requires an exact opencode_version")
        tested = [version for version in _CLASSIFIED_OPENCODE_VERSIONS if _is_opencode2(version) == self._opencode2]
        if self.config.opencode_version not in tested:
            LOG.warning(
                "OpenCode %s is untested: error classification is validated on %s",
                self.config.opencode_version,
                ", ".join(tested),
            )
        if self._opencode2:
            if (
                self.config.sandbox_plugin_dependencies_path
                or self.config.sandbox_plugin_dependencies_sha256
                or self.config.sandbox_plugin_dependency_packages_dir
            ):
                raise AgentSeedRejectedError(
                    "OpenCode 2 installs no plugin dependencies; unset sandbox_plugin_dependencies_path, _sha256 "
                    "and sandbox_plugin_dependency_packages_dir"
                )
            # These shape OpenCode 1's provider configuration and launch; the OpenCode 2 session has no equivalent.
            opencode1_only = [
                name
                for name, value in (
                    ("reasoning_effort", self.config.reasoning_effort is not None),
                    ("interleaved_reasoning_field", self.config.interleaved_reasoning_field != "reasoning_content"),
                    ("output_token_policy", self.config.output_token_policy != "fixed"),
                    ("cache_prompt_date", self.config.cache_prompt_date),
                    ("declare_model_limits", not self.config.declare_model_limits),
                    ("argv_prompt_quoting", self.config.argv_prompt_quoting),
                )
                if value
            ]
            if opencode1_only:
                raise AgentSeedRejectedError(
                    f"{', '.join(opencode1_only)} apply only to OpenCode 1; unset them for OpenCode 2"
                )
        release_digests = await self._release_digests()
        if self.config.context_window <= 0 or self.config.timeout <= 0:
            raise HTTPException(422, "OpenCode context window and execution timeout must be positive")
        if not 0 < self.config.max_output_tokens <= self.config.context_window:
            raise HTTPException(
                422, "OpenCode sandbox max_output_tokens must be positive and not exceed context_window"
            )
        config_error = _session_opencode_config_error(self.config.opencode_config)
        if config_error is not None:
            raise HTTPException(422, f"OpenCode sandbox config: {config_error}")
        # The config refused the other version's name for the compaction buffer when it loaded; this refuses it in a
        # config changed after that.
        buffer_name_error = _compaction_buffer_name_error(self.config.opencode_version, self.config.opencode_config)
        if buffer_name_error is not None:
            raise AgentSeedRejectedError(f"OpenCode sandbox config: {buffer_name_error}")
        compaction = self.config.opencode_config.get("compaction", {})
        key = "buffer" if self._opencode2 else "reserved"
        # The allowlist made a set buffer a positive integer. OpenCode compacts once a call comes within the buffer of
        # context_window, so a buffer of the whole window compacts after every call until the budget ends.
        if compaction.get(key, 0) >= self.config.context_window:
            raise HTTPException(422, f"OpenCode sandbox config: compaction.{key} must be below context_window")
        if self.config.env or self.config.extra_args or self.config.command != "opencode":
            raise HTTPException(422, "env, extra_args and command overrides are supported only by local OpenCode")
        if not all(_is_sandbox_path(path) for path in self.config.plugins):
            raise AgentSeedRejectedError("OpenCode plugins must be absolute, normalized paths inside the sandbox")
        if self.config.export_dir is not None and (
            not _is_sandbox_path(self.config.export_dir)
            or PurePosixPath(self.config.export_dir) == PurePosixPath("/")
            or str(PurePosixPath(self.config.export_dir)).startswith("/tmp/nemo-gym-opencode")
        ):
            raise AgentSeedRejectedError(
                "OpenCode export_dir must be an absolute sandbox path outside adapter runtime/session storage"
            )
        # The prepare step repeats this check on resolved paths, for links inside the sandbox.
        if self.config.export_dir is not None and (
            normalized_workdir == PurePosixPath(self.config.export_dir)
            or normalized_workdir in PurePosixPath(self.config.export_dir).parents
            or PurePosixPath(self.config.export_dir) in normalized_workdir.parents
        ):
            raise AgentSeedRejectedError(
                "OpenCode export_dir must be neither the task workdir, inside it nor above it"
            )
        if self.config.session_import_path is not None and not _is_sandbox_path(self.config.session_import_path):
            raise AgentSeedRejectedError("OpenCode session_import_path must be an absolute, normalized sandbox path")
        ripgrep = self._pinned_file("ripgrep")
        plugin_dependencies = self._plugin_dependencies()
        global_config = get_global_config_dict()
        provider = create_provider(resolve_provider_config(provider_ref, global_config))
        if owns_sandbox:
            try:
                spec = restrict_sandbox_network(
                    spec,
                    network_access=self.config.network_access,
                    provider=provider,
                    model_base_url=self.resolve_model_base_url(self.config.model_server.name, trace_context=False),
                    tool_urls=[
                        str(access.connection.url)
                        for access in self.effective_tool_accesses(body)
                        if isinstance(access, MCPToolAccess)
                    ],
                    # model_only blocks these hosts, so a required grant is refused before the sandbox exists.
                    required_tool_urls=[
                        str(access.connection.url)
                        for access in self.effective_tool_accesses(body)
                        if isinstance(access, MCPToolAccess) and access.required
                    ],
                )
            except BaseException:
                await provider.aclose()
                raise
            sandbox = AsyncSandbox(provider)
        else:
            try:
                sandbox = await AsyncSandbox.connect(body.sandbox_access.connection.descriptor, provider=provider)
            except BaseException:
                await provider.aclose()
                raise
        # Caller-assigned IDs are wire identifiers, never filesystem paths.
        directory = f"{self.config.sandbox_session_root.rstrip('/')}/{uuid4().hex}"
        runtime = self._sandbox_runtime
        checkpointed = self.checkpoint_participant is not None and not self._seed_restarts(body)
        # A restore of this sandbox brings its processes back: the harness keeps running through checkpoints and
        # calls the model through a relay a restore can re-point.
        keeps_processes = checkpointed and "processes" in provider_capabilities(provider).snapshot_keeps
        state = OpenCodeSandboxSession(
            request=body,
            session=SandboxSession(
                sandbox=sandbox,
                session_dir=directory,
                workdir=workdir,
                harness="OpenCode",
                owns_sandbox=owns_sandbox,
                pausable=checkpointed,
                pause_mode="hold" if keeps_processes else "stop",
            ),
            runtime=runtime,
            model_ref=self.config.model_server,
            export_dir=self.config.export_dir,
            opencode_environment=cli_environment(
                workdir=workdir,
                env={
                    **_private_directories(directory),
                    **(opencode2_config.ISOLATION if self._opencode2 else _OPENCODE_ISOLATION),
                },
                path_prefix=self.config.sandbox_path_prefix,
            ),
            opencode2=self._opencode2,
            model_call_labels=self._opencode2 and self._model_call_capture_enabled(),
            checkpointed=checkpointed,
            keeps_processes=keeps_processes,
            relay_gen=1 if keeps_processes else 0,
        )
        prepared_directory = False
        try:
            if owns_sandbox:
                await sandbox.start(spec)
                # Providers need not create SandboxSpec.workdir. Never prepare a borrowed task here.
                workspace = await exec_idempotent(
                    sandbox,
                    f"mkdir -p -- {shlex.quote(workdir)}",
                    what="OpenCode workdir creation",
                    cwd="/",
                    timeout_s=30,
                )
                if workspace.return_code != 0 or workspace.error_type:
                    raise NgFailureEvent(
                        boundary="harness",
                        failure_kind=AGENT_ROUTE_FAILED,
                        operation="opencode.setup",
                        stage="seed",
                        failure_reason=f"Cannot create OpenCode sandbox workdir {workdir}: {workspace.stderr or workspace.stdout}",
                    )
            state.sandbox_id = sandbox.sandbox_id
            if state.sandbox_id is None:
                raise NgFailureEvent(
                    boundary="harness",
                    failure_kind=AGENT_ROUTE_FAILED,
                    operation="opencode.setup",
                    stage="seed",
                    failure_reason="OpenCode sandbox provider did not return a sandbox_id",
                )
            command = _sandbox_prepare_command(
                workdir, directory, runtime, allow_root=root_workdir, export_dir=self.config.export_dir
            )
            # Checks before it installs, so running it again is safe.
            result = await exec_idempotent(
                sandbox,
                command,
                what="OpenCode sandbox preparation",
                timeout_s=self.config.sandbox_install_timeout_seconds,
            )
            self._check_sandbox_setup(command, result)
            prepared_directory = True
            await self._install_session_files(
                sandbox,
                state,
                directory,
                workdir,
                runtime,
                release_digests=release_digests,
                checkpointed=checkpointed,
                ripgrep=ripgrep,
                plugin_dependencies=plugin_dependencies,
                model_relay=keeps_processes,
            )
            if self.config.session_import_path is not None:
                await self._import_session(state)
            if not owns_sandbox and self.supports_task_tool_context():
                state.task_context = await self._read_task_context(sandbox)
                self._check_task_mcp_grants(body, state.task_context)
                _task_skills_dir(state.task_context)
            if self.config.model_sidecar is not None:
                state.session.model_sidecar = await start_model_sidecar(
                    sandbox,
                    global_config,
                    self.config.model_sidecar,
                    rollout_id=body.episode_id.capture_key,
                    on_launch=state.session.hold_model_sidecar,
                )
        except BaseException as error:
            try:
                if prepared_directory or owns_sandbox:
                    await state.close(self.config.session_close_timeout_seconds)
                else:
                    await sandbox.disconnect()
            except BaseException:
                LOG.exception("OpenCode seed cleanup failed; retaining session %s", body.agent_session_id)
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return state

    def _pinned_file(self, kind: str) -> _PinnedFile | None:
        """Validate ``sandbox_<kind>_path`` and ``sandbox_<kind>_sha256`` before any sandbox is touched."""
        path_field, digest_field = f"sandbox_{kind}_path", f"sandbox_{kind}_sha256"
        path, digest = getattr(self.config, path_field), getattr(self.config, digest_field)
        if not path:
            if digest:
                raise AgentSeedRejectedError(f"{digest_field} pins a supplied file; set {path_field}")
            return None
        if not digest:
            raise AgentSeedRejectedError(f"A supplied file requires {digest_field}")
        if not _is_sandbox_path(path):
            raise AgentSeedRejectedError(f"{path_field} must be an absolute, normalized sandbox path")
        return _PinnedFile(digest=digest.lower(), sandbox_path=path)

    def _plugin_dependencies(self) -> "_PinnedFile | _PluginPackages | None":
        """Validate the plugin dependency settings before any sandbox is touched: one archive, or npm tarballs."""
        folder = self.config.sandbox_plugin_dependency_packages_dir
        if folder is None:
            return self._pinned_file("plugin_dependencies")
        if self.config.sandbox_plugin_dependencies_path or self.config.sandbox_plugin_dependencies_sha256:
            raise AgentSeedRejectedError(
                "Set either sandbox_plugin_dependency_packages_dir or sandbox_plugin_dependencies_path, not both"
            )
        if not _is_sandbox_path(folder):
            raise AgentSeedRejectedError(
                "sandbox_plugin_dependency_packages_dir must be an absolute, normalized sandbox path"
            )
        manifests = PLUGIN_DEPENDENCY_PACKAGES / self.config.opencode_version
        listing = manifests / "packages.sha256"
        if not listing.is_file():
            raise AgentSeedRejectedError(
                f"No plugin dependency packages are listed for OpenCode {self.config.opencode_version}"
            )
        packages = tuple(
            (digest, path) for digest, path in (line.split(maxsplit=1) for line in listing.read_text().splitlines())
        )
        return _PluginPackages(packages=packages, sandbox_dir=folder, manifests=manifests)

    async def _upload_host_ripgrep(self, sandbox: AsyncSandbox, directory: str) -> _PinnedFile | None:
        """Keep a working ``rg`` on the task PATH (None); otherwise upload the agent server's pinned ripgrep.

        The upload lands in the session directory and is staged like a pinned rg, so the sandbox checks its SHA-256
        and ``--version`` before OpenCode uses it.
        """
        prefix = ":".join(self.config.sandbox_path_prefix)
        command = (f'PATH={quote(prefix)}:"$PATH"\n' if prefix else "") + _PROBE_RIPGREP
        result = await sandbox.exec(command, cwd="/", timeout_s=60)
        if result.return_code != _RIPGREP_MISSING or result.error_type is not None:
            self._check_sandbox_setup(command, result)
            return None
        machine = (result.stdout or "").strip()
        try:
            local, digest = await host_ripgrep(machine)
        except UnsupportedRipgrepPlatform as error:
            raise AgentSeedRejectedError(
                f"{error}; preinstall rg in the task image or pin one with sandbox_ripgrep_path and "
                "sandbox_ripgrep_sha256"
            ) from error
        upload = f"{directory}/ripgrep-upload/rg"
        await sandbox.upload(local, upload)
        return _PinnedFile(digest=digest, sandbox_path=upload)

    async def _stage_executable(self, sandbox: AsyncSandbox, pin: _PinnedFile, *, target: str, what: str) -> None:
        """Install a pinned executable at ``target`` once a private copy matches its SHA-256 and answers ``--version``."""
        command = (
            f"set -- {quote(pin.sandbox_path)} {pin.digest} {quote(_pinned_copy(target))} {quote(target)}\n"
            + STAGE_EXECUTABLE
        )
        result = await sandbox.exec(command, cwd="/", timeout_s=self.config.sandbox_install_timeout_seconds)
        self._check_sandbox_setup(command, result, pinned=what)

    async def _stage_archive(
        self, sandbox: AsyncSandbox, pin: _PinnedFile, *, target: str, what: str, package: bool = False
    ) -> None:
        """Unpack a pinned tar archive into ``target`` once a private copy matches its SHA-256 and its members pass
        ``check_archive``, which runs here on a download of that copy. A ``package`` is an npm tarball, whose top
        folder becomes ``target`` (``check_package``)."""
        timeout = self.config.sandbox_install_timeout_seconds
        copy = _pinned_copy(target)
        command = f"set -- {quote(pin.sandbox_path)} {pin.digest} {quote(copy)}\n" + COPY_PINNED
        self._check_sandbox_setup(command, await sandbox.exec(command, cwd="/", timeout_s=timeout), pinned=what)
        with tempfile.TemporaryDirectory(prefix="opencode-pinned-") as directory:
            archive = Path(directory) / "archive"
            async with asyncio.timeout(timeout):
                await sandbox.download(copy, archive)
            try:
                await asyncio.to_thread(check_package if package else check_archive, archive, pin.digest)
            except ValueError as error:
                raise AgentSeedRejectedError(f"Pinned {what} rejected: {error}") from error
        command = f"set -- {quote(copy)} {quote(target)}\n" + (UNPACK_PACKAGE if package else UNPACK_ARCHIVE)
        self._check_sandbox_setup(command, await sandbox.exec(command, cwd="/", timeout_s=timeout))

    async def _import_session(self, state: OpenCodeSandboxSession) -> None:
        """Import the owner's staged export, if present, so the first activation continues that session.

        ``opencode import`` runs with the session's private directories and without plugins, from the task workdir:
        OpenCode binds an imported session to the importing process's directory. The prefix then stays out of
        output, usage and trajectory through ``previous_message_ids``, as for continuations. Only an export that
        OpenCode refuses, or one that leaves other than one root session, refuses the seed; a signal, a timeout or a
        command that never started stays retryable.
        """
        sandbox, path = state.session.sandbox, self.config.session_import_path
        assert path is not None
        timeout = self.config.sandbox_install_timeout_seconds
        command = f"test -f {quote(path)}"
        staged = await sandbox.exec(command, cwd="/", timeout_s=30)
        if staged.return_code == 1 and staged.error_type is None:
            return
        self._check_sandbox_setup(command, staged)
        private = _private_directories(state.persistent_directory).values()
        # OpenCode 2 imports with `session import`, into the directory it is given.
        subcommand = (
            f"session import --standalone --directory {quote(state.session.workdir)}" if self._opencode2 else "import"
        )
        command = (
            f"mkdir -p -- {' '.join(map(quote, private))} || exit {HARNESS_RUNNER_FAILED}\n"
            + state.opencode_environment
            + f"exec {quote(f'{state.runtime}/opencode')} {subcommand} {quote(path)} </dev/null"
        )
        result = await sandbox.exec(command, cwd="/", timeout_s=timeout)
        code = result.return_code
        if (
            result.error_type is None
            and 0 < code < 128
            and code not in (HARNESS_RUNNER_FAILED, *HARNESS_COMMAND_NOT_STARTED)
        ):
            raise AgentSeedRejectedError(
                format_error_message(
                    f"OpenCode could not import session_import_path (exit {code})",
                    stderr=result.stderr or result.stdout or "",
                )
            )
        self._check_sandbox_setup(command, result)
        with tempfile.TemporaryDirectory(prefix="opencode-import-") as directory:
            async with asyncio.timeout(timeout):
                names = await state.list_store(timeout=timeout)
                if "opencode.db" not in names:
                    raise RuntimeError("OpenCode import left no session store")
                await state.download_store(names, Path(directory))
                database = await state.readable_store(Path(directory))
            sessions = await asyncio.to_thread(stored_sessions, database)
            roots = [session["id"] for session in sessions if session["parent_id"] is None]
            if len(roots) != 1:
                raise AgentSeedRejectedError(f"Expected one imported root session, found {len(roots)}")
            state.harness_session_id = roots[0]
            state.message_ids = await asyncio.to_thread(stored_message_ids, database)

    def supports_task_tool_context(self) -> bool:
        """OpenCode 1 gets the task's own MCP servers and skills directory through its configuration.

        OpenCode 2 sessions do not read them yet, so an environment server keeps refusing such a task there.
        """
        return not self._opencode2

    @staticmethod
    async def _read_task_context(sandbox: AsyncSandbox) -> dict[str, JsonValue]:
        """The task's own MCP servers and skills directory, from the file a Harbor environment server writes.

        A read that ran and found nothing returns ``{}``. A provider failure raises, because running the task without
        the tools it declares would score a silent zero. A file that is not a JSON object is the task's own error, so
        the seed is refused rather than retried.
        """
        path = quote(TASK_CONTEXT_FILE)
        # A file that exists but cannot be read fails the read instead of passing for an absent one.
        result = await exec_idempotent(
            sandbox,
            f"if [ -e {path} ]; then cat {path}; fi",
            what="OpenCode task context read",
            cwd="/",
            timeout_s=30,
        )
        if result.error_type is not None or result.return_code != 0:
            raise NgFailureEvent(
                boundary="harness",
                failure_kind=AGENT_ROUTE_FAILED,
                operation="opencode.setup",
                stage="seed",
                failure_reason=f"The sandbox could not read {TASK_CONTEXT_FILE}: "
                f"{result.error_type or result.return_code}",
            )
        text = (result.stdout or "").strip()
        if not text:
            return {}
        try:
            context = json.loads(text)
        except json.JSONDecodeError as error:
            raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE} is not JSON") from error
        if not isinstance(context, dict):
            raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE} is not a JSON object")
        return context

    def _check_task_mcp_grants(self, request: AgentSeedSessionRequest, task_context: Mapping[str, Any]) -> None:
        """Check the task's servers against the grants of this attempt, which may change after a restore."""
        servers, _ = self._granted_mcp_servers(request, task_context)
        colliding = _colliding_mcp_grants(list(servers))
        if colliding:
            raise AgentSeedRejectedError(
                "OpenCode names each MCP tool <server>_<tool>, writing characters other than letters, "
                f"digits, '_' and '-' as '_', so the MCP servers {colliding[0]!r} and {colliding[1]!r} of "
                "the grants and the task can give two tools one name, and the later would replace the "
                "earlier: rename one of them"
            )

    def _granted_mcp_servers(
        self, request: AgentSeedSessionRequest, task_context: Mapping[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, list[str]]]:
        """OpenCode ``mcp`` entries for a session's MCP tool grants and the task's own servers, and their names by
        requirement.

        The model sees each server's tools as ``<server>_<tool>``. OpenCode connects when the run starts and leaves a
        server that fails to connect out of the tool list, so ``required_mcp.mjs`` checks them before the first
        model call and ``_check_mcp_grants`` reads the result. The task's own servers (``task_context``) are required,
        as the task declares them for its tools; one that a grant already names keeps the grant's connection.
        """
        servers = {}
        grants: dict[str, list[str]] = {"required": [], "optional": []}
        for access in self.effective_tool_accesses(request):
            if not isinstance(access, MCPToolAccess):
                continue
            entry: dict[str, Any] = {
                "type": "remote",
                "url": str(access.connection.url),
                "enabled": True,
                # The grant's headers authenticate the session; a headless run must not start an OAuth flow.
                "oauth": False,
            }
            if access.connection.headers:
                entry["headers"] = dict(access.connection.headers)
            if self.config.mcp_tool_timeout_seconds is not None:
                entry["timeout"] = round(self.config.mcp_tool_timeout_seconds * 1000)
            servers[access.name] = entry
            grants["required" if access.required else "optional"].append(access.name)
        timeout_ms = (
            round(self.config.mcp_tool_timeout_seconds * 1000)
            if self.config.mcp_tool_timeout_seconds is not None
            else None
        )
        for name, entry in _task_mcp_servers(task_context or {}, timeout_ms).items():
            if name in servers:
                # A Harbor environment server can also grant the task's own server, under its own name.
                if name in grants["optional"]:
                    grants["optional"].remove(name)
                    grants["required"].append(name)
                continue
            servers[name] = entry
            grants["required"].append(name)
        return servers, grants

    @staticmethod
    async def _check_mcp_grants(
        state: OpenCodeSandboxSession, grants: dict[str, list[str]], observations: AgentObservationBundle
    ) -> tuple[str | None, str | None]:
        """Read the status ``required_mcp.mjs`` recorded, and add a gap for each optional grant that did not connect.

        Returns the error for required grants it recorded as not connected, and the error to use when no status
        confirms the required grants: the plugin writes it before the first model call, so a missing, null or
        malformed status means the required tools were never confirmed.
        """
        unconfirmed = (
            "Required Gym MCP tools were not confirmed before the model call: " + ", ".join(grants["required"])
            if grants["required"]
            else None
        )
        try:
            statuses = json.loads(await state.read_text("mcp-status.json"))
        except Exception:
            LOG.warning("OpenCode MCP grant status unavailable", exc_info=True)
            statuses = None
        if not isinstance(statuses, dict):
            observations.gaps.append(ObservationGap(code="mcp_status_unavailable"))
            return None, unconfirmed
        missing = []
        for name in [*grants["required"], *grants["optional"]]:
            entry = statuses.get(name) if isinstance(statuses.get(name), dict) else {}
            if entry.get("status") == "connected":
                continue
            detail = f"{name}: {entry.get('status', 'unavailable')}" + (
                f" ({entry['error']})" if entry.get("error") else ""
            )
            if name in grants["required"]:
                missing.append(detail)
            else:
                observations.gaps.append(ObservationGap(code="mcp_server_skipped", detail=detail))
        if missing:
            return "Required Gym MCP tools could not be initialized: " + "; ".join(missing), None
        return None, None

    async def _release_digests(self) -> dict[str, str]:
        if self.config.harness_build:
            return {}
        version = self.config.opencode_version
        digests = OPENCODE_RELEASE_SHA256.get(version, {})
        if digests or not self._opencode2 or self.config.sandbox_executable_path:
            return digests
        try:
            return await asyncio.to_thread(published_release_digests, version)
        except GitHubMetadataUnavailable as error:
            raise HTTPException(
                503,
                f"{error}; pin a binary with sandbox_executable_path and sandbox_executable_sha256",
                headers={"Retry-After": str(error.retry_after)} if error.retry_after is not None else None,
            ) from error
        except OpenCodeReleaseUnavailable as error:
            raise AgentSeedRejectedError(
                f"{error}; pin a binary with sandbox_executable_path and sandbox_executable_sha256"
            ) from error

    async def _cached_build(self, sandbox: AsyncSandbox, build: HarnessBuild) -> bool:
        """Check the executable itself before reusing a source build, including after checkpoint restore."""
        binary = quote(f"{self._sandbox_runtime}/opencode")
        prefix = ":".join(self.config.sandbox_path_prefix)
        command = (f'PATH={quote(prefix)}:"$PATH"\n' if prefix else "") + (
            f"if [ -e {binary} ]; then test -x {binary} && sha256sum < {binary}; fi"
        )
        result = await sandbox.exec(command, cwd="/", timeout_s=self.config.sandbox_install_timeout_seconds)
        self._check_sandbox_setup(command, result)
        if result.stdout and result.stdout.partition(" ")[0] != build.sha256:
            raise AgentSeedRejectedError(f"Cached OpenCode executable digest mismatch for {build.commit}")
        return bool(result.stdout)

    async def _install_session_files(
        self,
        sandbox: AsyncSandbox,
        state: OpenCodeSandboxSession,
        directory: str,
        workdir: str,
        runtime: str,
        *,
        checkpointed: bool,
        release_digests: dict[str, str],
        ripgrep: "_PinnedFile | None" = None,
        plugin_dependencies: "_PinnedFile | _PluginPackages | None" = None,
        model_relay: bool = False,
    ) -> None:
        """Install the OpenCode runtime if the sandbox lacks it, and upload the session's helper files.

        ``ripgrep`` and ``plugin_dependencies`` are the pinned files a seed resolved, staged under ``directory``, the
        session's persistent directory. Everything goes through ``sandbox``: a restored session that is being
        re-bound has no ``state.session`` yet. A checkpointed session also gets the script that reprompts its saved
        conversation.
        """
        if self.config.plugins:
            # Owner-staged plugins are checked before installation. OpenCode 2 loads a plugin from a directory.
            check = _CHECK_PLUGIN_DIRECTORIES if self._opencode2 else _CHECK_PLUGIN_FILES
            command = f"set -- {' '.join(map(quote, self.config.plugins))}\n{check}"
            result = await sandbox.exec(command, cwd="/", timeout_s=30)
            if result.return_code == _INPUT_REJECTED and result.error_type is None:
                raise AgentSeedRejectedError(
                    f"OpenCode plugin {'directories' if self._opencode2 else 'files'} are missing from the "
                    f"sandbox: {(result.stdout or '').strip()}"
                )
            self._check_sandbox_setup(command, result)
        installer = f"{directory}/{RUNTIME_INSTALLER_FILE}"
        await sandbox.upload(RUNTIME_INSTALLER_SOURCE, installer)
        executable = self.config.sandbox_executable_path
        if build := self.config.harness_build:
            platform = await probe_sandbox_platform(sandbox)
            if platform.arch != "x86_64" or platform.libc != "gnu":
                raise AgentSeedRejectedError("OpenCode source builds require a Linux x86_64 sandbox with glibc")
            if await self._cached_build(sandbox, build):
                executable = f"{runtime}/opencode"
            else:
                executable = f"{directory}/opencode-build"
                await sandbox.upload(build.path, executable)
        if ripgrep is None and self.config.sandbox_ripgrep_upload and not self.config.sandbox_ripgrep_download:
            ripgrep = await self._upload_host_ripgrep(sandbox, directory)
        # A pinned rg (below) replaces the installer's package install of ripgrep.
        if ripgrep is not None:
            command = "NG_OPENCODE_SKIP_RIPGREP=1 "
        elif self.config.sandbox_ripgrep_download:
            command = "NG_OPENCODE_ALLOW_RIPGREP_DOWNLOAD=1 "
        else:
            command = ""
        command += "bash " + " ".join(
            quote(arg)
            for arg in (
                installer,
                runtime,
                self.config.opencode_version,
                executable or "",
                build.sha256 if build else self.config.sandbox_executable_sha256 or "",
                ":".join(self.config.sandbox_path_prefix),
                " ".join(f"{arch}={digest}" for arch, digest in release_digests.items()),
            )
        )
        # The installer serializes concurrent runs and skips a runtime already in place, so running it again is safe.
        result = await exec_idempotent(
            sandbox,
            command,
            what="OpenCode runtime installation",
            cwd=workdir,
            timeout_s=self.config.sandbox_install_timeout_seconds,
        )
        if result.return_code == 78 and result.error_type is None:  # EX_CONFIG from the runtime installer.
            reason = (result.stderr or "").rstrip().rpartition("\n")[2]
            if reason.startswith("No pinned SHA-256 for opencode-linux-"):
                raise AgentSeedRejectedError(
                    f"{reason}; pin a binary with sandbox_executable_path and sandbox_executable_sha256"
                )
        self._check_sandbox_setup(command, result, pinned="OpenCode executable" if build else None)
        await sandbox.upload(HARNESS_RUNNER_SCRIPT, f"{directory}/{HARNESS_RUNNER_FILE}")
        if ripgrep is not None:
            # OpenCode 1.17.11 runs the rg on PATH, else <XDG_CACHE_HOME>/opencode/bin/rg, else downloads one.
            # The private cache keeps the pin off task shells' PATH; an rg on the task PATH still takes precedence.
            await self._stage_executable(
                sandbox,
                ripgrep,
                target=f"{directory}/cache/opencode/bin/rg",
                what="ripgrep executable",
            )
        # With any plugin configured, OpenCode installs @opencode-ai/plugin into XDG_CONFIG_HOME/opencode
        # unless node_modules exists and package-lock.json covers package.json.
        if isinstance(plugin_dependencies, _PluginPackages):
            config_dir = f"{directory}/config/opencode"
            for digest, path in plugin_dependencies.packages:
                await self._stage_archive(
                    sandbox,
                    _PinnedFile(digest=digest, sandbox_path=f"{plugin_dependencies.sandbox_dir}/{digest}.tgz"),
                    target=f"{config_dir}/{path}",
                    what=f"plugin dependency package {path}",
                    package=True,
                )
            for name in ("package.json", "package-lock.json"):
                await sandbox.upload(plugin_dependencies.manifests / name, f"{config_dir}/{name}")
        elif plugin_dependencies is not None:
            await self._stage_archive(
                sandbox,
                plugin_dependencies,
                target=f"{directory}/config/opencode",
                what="plugin dependency archive",
            )
        if self._opencode2:
            plugin = f"{directory}/{OPENCODE2_PLUGIN_DIRECTORY}"
            command = f"mkdir -p -- {quote(plugin)}"
            self._check_sandbox_setup(command, await sandbox.exec(command, cwd="/", timeout_s=30))
            await sandbox.upload(OPENCODE2_PLUGIN_SOURCE, f"{plugin}/{OPENCODE2_PLUGIN_SOURCE.name}")
        else:
            await sandbox.upload(TASK_ENVIRONMENT_PLUGIN_SOURCE, f"{directory}/{TASK_ENVIRONMENT_PLUGIN_FILE}")
            if self.config.cache_prompt_date:
                await sandbox.upload(
                    Path(__file__).with_name(_CACHED_DATE_PLUGIN), f"{directory}/{_CACHED_DATE_PLUGIN}"
                )
            if self.config.output_token_policy == "remaining_context":
                await sandbox.upload(
                    Path(__file__).with_name(_REMAINING_CONTEXT_PLUGIN), f"{directory}/{_REMAINING_CONTEXT_PLUGIN}"
                )
            if self._model_call_capture_enabled():
                await sandbox.upload(ASSISTANT_MESSAGE_PLUGIN_SOURCE, f"{directory}/{ASSISTANT_MESSAGE_PLUGIN_FILE}")
        if checkpointed:
            await sandbox.upload(REPROMPT_SCRIPT, f"{directory}/{REPROMPT_SCRIPT.name}")
        if model_relay:
            await sandbox.upload(MODEL_RELAY_SCRIPT, f"{directory}/{MODEL_RELAY_SCRIPT.name}")

    @staticmethod
    def _check_sandbox_setup(command: str, result: SandboxExecResult, *, pinned: str | None = None) -> None:
        """Raise on a failed setup step; a ``pinned`` file that fails its checks refuses the seed (a terminal 422)."""
        if pinned is not None and result.return_code == _INPUT_REJECTED and result.error_type is None:
            raise AgentSeedRejectedError(format_error_message(f"Pinned {pinned} rejected", stderr=result.stderr or ""))
        if result.return_code != 0 or result.error_type is not None:
            raise NgFailureEvent(
                boundary="harness",
                failure_kind=AGENT_ROUTE_FAILED,
                operation="opencode.setup",
                stage="seed",
                failure_reason=command_failure_reason(f"OpenCode setup failed: command={command!r}", result),
            )

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        """Finalize and release the connection; retain release failures for retry."""
        assert isinstance(state, OpenCodeSandboxSession)
        if state.session is None:
            # Restored from a checkpoint and closed before its replacement attempt re-bound it to a sandbox:
            # the evidence is what the checkpoint kept, and there is no connection to release.
            LOG.warning(
                "Closing OpenCode session %s, which was restored and never re-bound; returning its saved evidence",
                state.request.agent_session_id,
            )
            return AgentCloseSessionResponse(
                agent_session_id=state.request.agent_session_id,
                agent_observations=state.observations
                or AgentObservationBundle(
                    schema_version="2.0", source="opencode", gaps=[ObservationGap(code="agent_activation_interrupted")]
                ),
                trajectory=state.trajectory
                if state.is_continuation or self.config.return_session_trajectory
                else None,
            )
        if state.adoption is not None:
            # Never taken over: end it, so nothing of it runs on in the sandbox handed back to its owner. A close
            # cancelled here keeps it, and its retry ends it. One that cannot end it goes on, the failure logged:
            # nothing is relaunched beside it, and the sandbox's owner stops the sandbox.
            try:
                await self._abandon_restored_launch(state, state.adoption.identity, reason="closed")
            except Exception:
                pass
        state.adoption, state.adoption_ended = None, False
        await state.close(self.config.session_close_timeout_seconds)
        observations = state.observations or AgentObservationBundle(
            schema_version="2.0", source="opencode", gaps=[ObservationGap(code="agent_activation_interrupted")]
        )
        # A capture that close finished after the activation returned reports its export failure here.
        observations.gaps.extend(state.take_export_gaps())
        if (gap := state.session.model_sidecar_gap()) is not None:
            observations = observations.model_copy(deep=True)
            observations.gaps.append(gap)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=observations,
            trajectory=state.trajectory if state.is_continuation or self.config.return_session_trajectory else None,
            cleanup_confirmed=state.session.cleanup_confirmed
            if state.is_continuation or state.session.model_sidecar is not None
            else None,
        )

    @staticmethod
    def _task_reasoning_effort(body: NeMoGymResponseCreateParamsNonStreaming) -> str | None:
        """The reasoning effort a task sets in ``metadata.chat_template_kwargs``, or None when it sets none.

        Rows of single-turn environments carry a per-task effort there, as a JSON object encoded as a string. Only
        ``reasoning_effort`` is read; any other template argument is refused, as OpenCode would not send it.
        """
        raw = (body.metadata or {}).get("chat_template_kwargs")
        if raw is None:
            return None
        try:
            kwargs = json.loads(raw)
        except (TypeError, ValueError):
            kwargs = None
        if not isinstance(kwargs, dict) or not kwargs.keys() <= {"reasoning_effort"}:
            raise HTTPException(
                422,
                "OpenCode sandbox execution accepts metadata.chat_template_kwargs only as a JSON object string whose "
                "one key is reasoning_effort",
            )
        effort = kwargs.get("reasoning_effort")
        if effort is not None and (not isinstance(effort, str) or not effort):
            raise HTTPException(422, "metadata.chat_template_kwargs reasoning_effort must be a non-empty string")
        return effort

    def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession | None:
        # A session restored from a checkpoint has none until its replacement attempt re-binds it.
        return state.session if isinstance(state, OpenCodeSandboxSession) else None

    async def stop_rollout(self, rollout_id: str, body: RolloutStopRequest | None = None) -> RolloutStopResponse:
        """End the rollout's OpenCode run as at its time limit (``SimpleResponsesAPIAgent.stop_rollout``).

        With partial-rollout checkpoints the activation also keeps the first stop until it ends, so that no launch
        starts after it: the sandbox session refuses a stop once a checkpoint has stopped its launch, and forgets one
        when a relaunch rearms it. A stop that arrives while a launch a checkpoint stopped waits for its relaunch is
        answered as stopped, and the run ends with that launch (``_run_launches``).
        """
        reply = await super().stop_rollout(rollout_id, body)
        record = self._open_rollout_record(rollout_id)
        state = None if record is None else record.state
        if not isinstance(state, OpenCodeSandboxSession) or not state.checkpointed or state.rollout_stop is not None:
            return reply
        if not reply.stopped and not state.holds_stopped_launch:
            return reply
        state.rollout_stop = body or RolloutStopRequest()
        if not reply.stopped:
            LOG.info(
                "Rollout %s stop kept for its activation: a checkpoint stopped launch %d, which is not relaunched",
                rollout_id,
                state.launch_count,
            )
        return RolloutStopResponse(rollout_id=rollout_id, stopped=True)

    def _session_input(self, body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, str, list[MediaFile]]:
        """Return the user prompt, the system instructions and the prompt's media files."""
        # Sampling is applied to every OpenCode agent (see _session_response); other controls are rejected.
        supported = {"input", "instructions", "model", "temperature", "top_p"}
        sampled = [name for name in ("temperature", "top_p") if getattr(body, name) is not None]
        for name in sampled:
            if not math.isfinite(getattr(body, name)):
                raise HTTPException(422, f"OpenCode sandbox execution requires a finite {name}")
        # OpenCode 2 sessions apply request sampling to every model call through the Gym plugin.
        if sampled and not self._opencode2 and self.config.opencode_version not in _SAMPLING_OPENCODE1_VERSIONS:
            raise HTTPException(
                422,
                f"OpenCode sandbox execution applies request {' and '.join(sampled)} only with OpenCode "
                f"{', '.join(_SAMPLING_OPENCODE1_VERSIONS)}, whose built-in agents it knows; configure Gym model "
                "sampling",
            )
        for key, field in type(body).model_fields.items():
            if key in supported:
                continue
            value = getattr(body, key)
            if key in ("stream", "background") and value is False:
                continue
            # A task's reasoning effort (metadata.chat_template_kwargs) is checked below and applied at launch.
            if key == "metadata" and value and set(value) <= {AGENT_TIMEOUT_METADATA_KEY, "chat_template_kwargs"}:
                continue
            # Gym agents read a request's max_output_tokens as the limit for each model call (simple_agent copies it
            # into every call), and NeMo RL sets it on every row as its generation limit. OpenCode's own limit for
            # each call (config.max_output_tokens) already stays within a value at least that large. A tighter one is
            # refused below. Nothing limits the sum over a session's calls, as in simple_agent.
            if key == "max_output_tokens" and value is not None and value >= self.config.max_output_tokens:
                continue
            if value != field.get_default(call_default_factory=True):
                raise HTTPException(
                    422,
                    f"OpenCode sandbox execution does not support request field {key}; configure Gym model limits/sampling",
                )
        if self._task_reasoning_effort(body) is not None and self._opencode2:
            raise HTTPException(
                422, "OpenCode sandbox execution applies a task's reasoning_effort only with OpenCode 1 sessions"
            )
        if body.model not in (None, "", "dummy_model", self.config.model_server.name):
            raise HTTPException(422, "OpenCode sandbox execution uses the configured Gym model_server")
        items = (
            [NeMoGymEasyInputMessage(role="user", content=body.input)] if isinstance(body.input, str) else body.input
        )
        roles = [getattr(item, "role", None) for item in items]
        if roles not in (["user"], ["system", "user"], ["developer", "user"]):
            raise HTTPException(
                422, "OpenCode sandbox execution accepts one user prompt and an optional system or developer message"
            )
        texts = []
        media: list[MediaFile] = []
        for item in items:
            try:
                text, item_media = split_text_and_media(item.content)
            except UnsupportedContentError as error:
                raise HTTPException(422, f"OpenCode sandbox execution: {error}") from error
            if item_media and item is not items[-1]:
                raise HTTPException(422, "OpenCode sandbox execution accepts media only in the user prompt")
            texts.append(text)
            media = item_media
        if not texts[-1].strip():
            raise HTTPException(422, "OpenCode sandbox execution requires a nonempty user prompt")
        system = "\n\n".join(text for text in [self.config.system_prompt, body.instructions, *texts[:-1]] if text)
        return texts[-1], system, media

    def _session_output(
        self,
        export: dict[str, Any],
        observations: AgentObservationBundle,
        *,
        terminal_metadata: dict[str, str] | None = None,
    ) -> list[NeMoGymResponseOutputItem]:
        output = []
        gym_reasoning = self.config.model_server is not None
        answer_source = None
        for message in export.get("messages", []):
            if message.get("info", {}).get("role") != "assistant":
                continue
            if self.config.exclude_compaction_summaries and _is_compaction_summary(message["info"]):
                continue
            parts = message.get("parts", [])
            # The empty-answer decision needs the whole message; each part still converts on its own.
            empty_answer = _empty_answer_part(parts) if gym_reasoning else None
            for index, part in enumerate(parts):
                if part.get("type") in (
                    "step-start",
                    "step-finish",
                    "patch",
                    "snapshot",
                    "compaction",
                    "agent",
                    "retry",
                ):
                    continue
                try:
                    items = _assistant_part_items(
                        part, gym_reasoning=gym_reasoning, keep_empty_answer=index == empty_answer
                    )
                    if part.get("type") == "tool":
                        state = part.get("state") or {}
                        for item in items:
                            item.status = "completed" if state.get("status") == "completed" else "incomplete"
                            if isinstance(item, NeMoGymFunctionCallOutput):
                                item.output = state.get("output") or state.get("error") or ""
                    output.extend(items)
                    if items and isinstance(items[-1], NeMoGymResponseOutputMessage):
                        answer_source = (
                            parts,
                            index,
                            items[-1].content[0].text,
                            message["info"].get("untranslatedContent", False),
                        )
                    elif part.get("type") == "tool":
                        answer_source = None
                except Exception:
                    # A malformed or newer artifact must not discard already captured turns.
                    observations.gaps.append(
                        ObservationGap(code="agent_artifact_record_unparseable", detail=str(part.get("type")))
                    )
        if gym_reasoning and terminal_metadata is not None and answer_source is not None:
            terminal_metadata.update(split_reply_metadata(*answer_source))
        return output

    @staticmethod
    def _usage_infos(export: dict[str, Any]) -> list[tuple[str | None, dict[str, Any]]]:
        """The ID and info for each root or subagent message included in the usage sum.

        The entries in ``usage_messages`` have no IDs, but they correspond to ``activation_message_ids`` in the same
        order."""
        if "usage_messages" not in export:
            return [(message.get("id"), message["info"]) for message in export.get("messages", [])]
        infos = export["usage_messages"]
        ids = export.get("activation_message_ids")
        if not isinstance(ids, list) or len(ids) != len(infos):
            ids = [None] * len(infos)
        return list(zip(ids, infos))

    @staticmethod
    def _stopped_before_usage(info: dict[str, Any]) -> bool:
        """Whether an assistant message's step was stopped before OpenCode stored its usage.

        OpenCode creates each assistant message with zero counters. It writes the step's usage and ``finish`` field at
        the step's ``step-finish`` event, which comes after the step's tools return. When a session is stopped during
        a step (for example, by the agent timeout), the message has no ``finish`` field. If the process was killed,
        the message also lacks ``time.completed``; if OpenCode cleaned up, the message has a ``MessageAbortedError``.
        In either case, its zero counters are placeholders, whether or not its model call returned."""
        if info.get("role") != "assistant" or info.get("finish") is not None:
            return False
        error = info.get("error")
        if isinstance(error, dict):
            return error.get("name") == _ABORTED_MESSAGE_ERROR
        time = info.get("time")
        return isinstance(time, dict) and time.get("completed") is None

    @staticmethod
    def _session_usage(export: dict[str, Any]) -> NeMoGymResponseUsage | None:
        # OpenCode 1.17.11 getUsage subtracts cache from input and reasoning from output.
        # Restore inclusive OpenAI counters across the root and subagent model turns.
        infos = [info for _, info in OpenCodeAgent._usage_infos(export)]
        # A stopped step has no stored usage, so a sum over the other messages could undercount the session.
        if any(OpenCodeAgent._stopped_before_usage(info) for info in infos):
            return None
        usages = []
        missing_usage = False
        for info in infos:
            if info.get("role") != "assistant":
                continue
            tokens = info.get("tokens")
            if not isinstance(tokens, dict) or not tokens:
                missing_usage = True
                continue
            cache = tokens.get("cache")
            cache = cache if isinstance(cache, dict) else {}

            def count(value: object) -> int:
                return value if type(value) is int and value >= 0 else 0

            cache_read = count(cache.get("read"))
            reasoning = count(tokens.get("reasoning"))
            input_tokens = int(tokens.get("input") or 0) + cache_read + count(cache.get("write"))
            output_tokens = int(tokens.get("output") or 0) + reasoning
            # Pinned 1.17.11 Session.getUsage defaults absent/invalid optional counters
            # to zero before persistence. Only positive values establish measured details;
            # a stored zero cannot prove a backend-reported zero.
            usages.append(
                NeMoGymResponseUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                    input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=cache_read or None),
                    output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=reasoning or None),
                )
            )
        total = NeMoGymResponseUsage.sum_from_list(usages) if usages else None
        if total is not None and missing_usage:
            total.input_tokens_details.cached_tokens = None
            total.output_tokens_details.reasoning_tokens = None
        return total

    def _agent_continuation_capabilities(self) -> AgentContinuationCapabilities:
        return AgentContinuationCapabilities(
            observations=["trajectory", "timing", "harness_tool_calls", "reasoning", "compaction"],
        )

    def _continuation_close_timeout(self) -> float:
        return self.config.session_close_timeout_seconds

    def _validate_agent_activation(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> None:
        assert isinstance(state, OpenCodeSandboxSession)
        prompt, system, media = self._session_input(body)
        # The base class passes this same request object to _activate_agent_session_state,
        # which reuses the result so the media are decoded once.
        state.validated_input = (body, prompt, system, media)
        supplied_instructions = body.instructions is not None or (
            not isinstance(body.input, str)
            and any(getattr(item, "role", None) in {"system", "developer"} for item in body.input)
        )
        if state.system_instructions is not None and supplied_instructions and system != state.system_instructions:
            raise HTTPException(422, "OpenCode continuation cannot replace session instructions")

    async def _activate_agent_session_state(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming, *, activation_id: int
    ) -> NeMoGymResponse:
        """Run a delta under one budget, including preparation and the concurrency queue."""
        assert isinstance(state, OpenCodeSandboxSession)
        validated, state.validated_input = state.validated_input, None
        if validated is not None and validated[0] is body:
            _, prompt, system, media = validated
        else:
            # Another request validated after this one, so its result does not apply here.
            prompt, system, media = self._session_input(body)
        if state.system_instructions is None:
            state.system_instructions = system
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        started = monotonic()
        deadline = started + timeout
        failure: BaseException | None = None
        try:
            async with monotonic_timeout(deadline):
                await state.prepare_activation(
                    activation_id, timeout=min(timeout, self.config.session_close_timeout_seconds)
                )
            return await self._session_response(
                state,
                body,
                prompt=prompt,
                system=state.system_instructions,
                media=media,
                timeout=timeout,
                deadline=deadline,
            )
        except (TimeoutError, _ActivationDeadlineExpired) as error:
            if state.session.launch_started:
                failure = error
                raise
            # No OpenCode session is required until a launch persists one. A
            # pre-launch timeout therefore does not prevent the next activation.
            invocation_id = state.invocation_prefix
            if state.harness_session_id is not None:
                invocation_id += f":{state.harness_session_id}"
            invocation = AgentInvocation(
                invocation_id=invocation_id,
                activation_id=activation_id,
                harness_session_id=state.harness_session_id,
                status="incomplete",
                error_type="timeout",
                stop_reason="timeout",
                duration_ms=(monotonic() - started) * 1000,
            )
            state.activation_observations = AgentObservationBundle(
                schema_version="2.0", source="opencode", records=[invocation]
            )
            state.activation_trajectory = TrajectoryRecord(
                task_id=state.request.task_id.task_id,
                rollout_id=state.request.episode_id.capture_key,
            )
            response = self._make_session_response(
                state,
                body,
                timeout=timeout,
                outcome=OpenCodeRunOutcome(status="incomplete", error_type="timeout"),
            )
            # Only the activation's own deadline is the agent's time limit: a step that timed out before it keeps
            # its cause and states no limit.
            if monotonic() >= deadline - _DEADLINE_SEEN_EARLY_SECONDS:
                response = self.report_outcome(response, {"timed_out": True})
            return response
        except BaseException as error:
            failure = error
            raise
        finally:
            # execute() finishes capture before propagating cancellation. Retain
            # once here, including preparation failures and interrupted launches.
            if failure is not None:
                observations = state.activation_observations
                if observations is None:
                    observations = AgentObservationBundle(schema_version="2.0", source="opencode")
                    state.activation_observations = observations
                if not any(
                    isinstance(r, AgentInvocation) and r.parent_invocation_id is None for r in observations.records
                ):
                    invocation_id = state.invocation_prefix
                    if state.harness_session_id is not None:
                        invocation_id += f":{state.harness_session_id}"
                    cancelled = isinstance(failure, asyncio.CancelledError)
                    observations.records.append(
                        AgentInvocation(
                            invocation_id=invocation_id,
                            activation_id=activation_id,
                            harness_session_id=state.harness_session_id,
                            status="incomplete" if cancelled else "failed",
                            error_type="cancelled" if cancelled else "server_error",
                            duration_ms=(monotonic() - started) * 1000,
                        )
                    )
            state.retain_activation()

    def _make_session_response(
        self,
        state: OpenCodeSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        timeout: float,
        outcome: OpenCodeRunOutcome,
        output: list[NeMoGymResponseOutputItem] | None = None,
        usage: NeMoGymResponseUsage | None = None,
        error_message: str | None = None,
        graded_error: str | None = None,
    ) -> NeMoGymResponse:
        runtime = state.runtime_info
        response = NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self.config.model_server.name,
            object="response",
            output=output or [],
            usage=usage,
            status=outcome.status,
            error={"code": "server_error", "message": error_message} if error_message is not None else None,
            incomplete_details=IncompleteDetails(reason=outcome.incomplete_reason)
            if outcome.incomplete_reason
            else None,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            metadata={
                "harness_execution": "sandbox",
                "opencode_version": self.config.opencode_version,
                **(self.config.harness_build.response_metadata if self.config.harness_build else {}),
                **(
                    {
                        "harness_launches": str(state.launch_count),
                        # Time the activation spent parked at checkpoints with its harness paused, in seconds.
                        "harness_paused_seconds": str(
                            state.launch_records[-1]["paused_s"] if state.launch_records else 0.0
                        ),
                    }
                    if state.checkpointed
                    else {}
                ),
                **({"harness_hostname": runtime.hostname, "harness_pid": str(runtime.pid)} if runtime else {}),
                AGENT_TIMEOUT_METADATA_KEY: str(timeout),
                **({"graded_agent_error": graded_error[:500]} if graded_error is not None else {}),
            },
        )
        if state.is_continuation:
            response.metadata.update({"activation_id": str(state.activation_id)})
            if state.harness_session_id is not None:
                response.metadata["harness_session_id"] = state.harness_session_id
            response = response.model_copy(
                update={
                    _INTERNAL_OBSERVATIONS_KEY: state.activation_observations.model_dump(mode="json"),
                    _INTERNAL_TRAJECTORY_KEY: state.activation_trajectory.model_dump(mode="json")
                    if state.activation_trajectory is not None
                    else None,
                }
            )
        fields = verification_failure_fields()
        return response.model_copy(update=fields) if fields["failure_report"] is not None else response

    async def _session_response(
        self,
        state: OpenCodeSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str,
        media: Sequence[MediaFile] = (),
        timeout: float | None = None,
        deadline: float | None = None,
        activation: Activation | None = None,
    ) -> NeMoGymResponse:
        timeout = timeout if timeout is not None else resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        started = monotonic()
        # A text-only deployment rejects a request that carries an image, so image input is declared only for prompt
        # images or when the configuration asks for it. A continued session keeps declaring it, because OpenCode
        # resends earlier images with the history and would otherwise replace them with its error text.
        state.declares_image_input = state.declares_image_input or bool(media) or self.config.image_input
        previous_session_id = state.harness_session_id
        failure = None
        try:
            # The slot goes back on every path, including a retire or close while a checkpoint holds it parked.
            async with (
                activation.slot(self.sem, deadline=deadline)
                if activation is not None
                else _slot(self.sem, deadline=deadline)
            ):
                if deadline is None:
                    # A first activation's budget starts once it holds a slot, as Pi's does: staging spends it,
                    # and OpenCode runs for what remains.
                    deadline = monotonic() + timeout
                if state.checkpointed and activation is not None:
                    state.launching = True
                    try:
                        await self._run_launches(
                            state,
                            activation,
                            lambda: self._launch_payload(state, body, prompt=prompt, system=system),
                            prompt=prompt,
                            media=media,
                            timeout=timeout,
                            deadline=deadline,
                        )
                    finally:
                        state.launching = False
                else:
                    await state.execute(
                        self._launch_payload(state, body, prompt=prompt, system=system),
                        media=media,
                        timeout=timeout,
                        close_timeout=self.config.session_close_timeout_seconds,
                        deadline=deadline,
                    )
        except TimeoutError as exc:
            if state.is_continuation and not state.session.launch_started:
                raise _ActivationDeadlineExpired from None
            failure = exc
        except BaseException as exc:
            failure = exc
        return await self._finish_session_response(
            state, body, timeout=timeout, started=started, previous_session_id=previous_session_id, failure=failure
        )

    async def _activation_task(
        self,
        state: OpenCodeSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str,
        media: Sequence[MediaFile] = (),
        index: int | None,
    ) -> NeMoGymResponse:
        """Run the session's activation; with checkpointing, as the participant's activation of the session.

        Entered inside the task every request of the activation awaits, so a close or a retire that cancels the
        participant's activation stops the launch too.
        """
        participant = self.checkpoint_participant
        if participant is None:
            return await self._session_response(state, body, prompt=prompt, system=system, media=media)
        async with participant.activation(
            state.request.agent_session_id, state.request.episode_id, index=index
        ) as activation:
            response = await self._session_response(
                state, body, prompt=prompt, system=system, media=media, activation=activation
            )
            # Recorded before the activation ends, so a checkpoint exports the session with its reply.
            state.completed_activation = index if index is not None else state.completed_activation + 1
            state.completed_reply = response.model_dump(mode="json")
            state.completed_request_digest = _request_digest(body)
            return response

    async def _run_launches(
        self,
        state: OpenCodeSandboxSession,
        activation: Activation,
        payload: Callable[[], dict[str, JsonValue]],
        *,
        prompt: str,
        media: Sequence[MediaFile] = (),
        timeout: float,
        deadline: float | None,
    ) -> None:
        """Launch OpenCode until a launch finishes, pausing it in place at every checkpoint.

        A launch whose pause or continue failed was stopped; the next launch reprompts the saved conversation, and so
        does the first launch of a restored session that had started one. Each launch has what is left of the
        activation's budget, not counting time paused for checkpoints. A launch that reprompts the conversation
        attaches no media: the saved user message already holds the prompt's files. When a launch was stopped and the
        budget runs out before its relaunch has started its harness (before, while or after the relaunch is
        prepared, or while it stages its files), the reply is built from the stopped launch, as for a harness at its
        deadline. So it is when a rollout stop (``stop_rollout``) reaches the activation then, which a relaunch would
        forget; the reply then carries the stop. A restored session whose launch survived the restore (``adoption``)
        takes that launch over first, and relaunches only if the take-over fails.
        """
        close_timeout = self.config.session_close_timeout_seconds
        clock = _PauseClock(activation)

        def budget_left() -> float:
            return deadline + clock.paused_s - monotonic()

        while True:
            interrupted = 0
            adoption, state.adoption = state.adoption, None
            if adoption is not None:
                launch_had_ended, state.adoption_ended = state.adoption_ended, False
                launch = state.launch_count
                try:
                    outcome = await self._adopt_restored_launch(
                        state,
                        adoption,
                        clock,
                        launch_had_ended=launch_had_ended,
                        timeout=timeout,
                        close_timeout=close_timeout,
                    )
                except asyncio.CancelledError:
                    if not state.require_session().launch_started:
                        # Cancelled before the take-over started the launch (a close or retire while the relay was
                        # re-pointed): it is still the restored launch's to end, so the close finds it pending.
                        state.adoption, state.adoption_ended = adoption, launch_had_ended
                    raise
                except Exception as error:
                    receipt = state.require_session().cleanup
                    ended = receipt is not None and receipt["cleanup_confirmed"]
                    if ended and _ended_by_itself(receipt):
                        # Taken over, and it ended by itself: its failure is the activation's, as after `execute`.
                        raise
                    LOG.warning(
                        "OpenCode cannot resume in place: session %s, reason adopt_failed, detail %r; relaunching",
                        state.request.agent_session_id,
                        error,
                    )
                    if not ended:
                        # No receipt of the restored launch was read. A take-over that failed before the continue
                        # has no launch of its own (`cleanup_confirmed` is then true), yet that launch still runs.
                        await self._abandon_restored_launch(state, adoption.identity, reason="adopt_failed")
                    continue
                # Taken over where it was: it is the launch the checkpoint held, reprompted or not as it was then.
                reprompted = state.reprompted_conversation
                receipt = state.require_session().cleanup
                if isinstance(outcome, LaunchFinished) and receipt is not None and not _ended_by_itself(receipt):
                    # Ended by a stop, an earlier abandon or a held pause that expired before the take-over, not by
                    # itself: relaunch, as after a files-only restore.
                    outcome = LaunchStopped(receipt=receipt)
                elif not launch_had_ended:
                    # The take-over continued the launch: only now has it resumed in place.
                    LOG.warning(
                        "OpenCode resumed in place: session %s, launch %d, pause %d, relay generation %d",
                        state.request.agent_session_id,
                        launch,
                        adoption.pause_seq,
                        state.relay_gen,
                    )
            else:
                # What the stopped launch produced, kept until its relaunch has started its harness: preparing the
                # relaunch clears it, and the reply is built from it if a rollout stop arrives or the budget runs out
                # before then.
                kept: _StoppedLaunch | None = None
                if state.launch_count > 0:
                    stopped = state.session.cleanup
                    if stopped is not None:
                        kept = _StoppedLaunch.of(state, stopped)
                    stop = await self._rollout_stop(state, timeout=close_timeout)
                    if stop is not None:
                        # A relaunch would forget the stop: the run ends with the stopped launch, as at its deadline.
                        if kept is None:
                            raise RuntimeError(
                                "OpenCode was stopped (POST /rollouts/{rollout_id}/stop) while a checkpoint stopped "
                                "its launch before the harness started; it is not relaunched past the stop"
                            )
                        await kept.report_stop(state, stop, "before its relaunch was prepared", timeout=close_timeout)
                        return
                    if kept is not None and deadline is not None and budget_left() < _MIN_RELAUNCH_BUDGET_S:
                        kept.report_timeout(state, "before its relaunch was prepared")
                        return
                    try:
                        # Preparing and reading the saved conversation run commands in the sandbox: they spend the
                        # activation's budget too.
                        async with asyncio.timeout(
                            None if kept is None or deadline is None else max(budget_left(), 0.0)
                        ) as budget:
                            await state.prepare_launch(state.launch_count + 1, timeout=close_timeout)
                            launch_payload, interrupted = await self._relaunch_payload(state, payload, prompt=prompt)
                    except TimeoutError:
                        # Only the budget running out ends the activation as a timeout; a step's own timeout is
                        # a failure.
                        if kept is None or not budget.expired():
                            raise
                        kept.report_timeout(state, "while its relaunch was prepared")
                        return
                    if kept is not None and state.rollout_stop is not None:
                        await kept.report_stop(
                            state, state.rollout_stop, "while its relaunch was prepared", timeout=close_timeout
                        )
                        return
                    if kept is not None and deadline is not None and budget_left() < _MIN_RELAUNCH_BUDGET_S:
                        kept.report_timeout(state, "once its relaunch was prepared")
                        return
                else:
                    launch_payload = payload()
                state.reprompted_conversation = reprompted = launch_payload.get("reprompt") is not None
                state.launch_count += 1
                launch = state.launch_count
                launch_deadline = None if deadline is None else deadline + clock.paused_s
                try:
                    outcome = await run_with_checkpoint_pauses(
                        state.require_session(),
                        clock,
                        launch=lambda: state.execute(
                            launch_payload,
                            media=() if launch_payload.get("reprompt") is not None else media,
                            timeout=timeout,
                            close_timeout=close_timeout,
                            deadline=launch_deadline,
                            pause_allowance_s=self.config.checkpoint_pause_allowance_seconds,
                        ),
                        on_parked=lambda: {"launch": launch, "harness_session_id": state.harness_session_id},
                        stop_timeout=close_timeout,
                    )
                except TimeoutError:
                    if kept is None or state.session.launch_started:
                        raise
                    # The budget ran out while the relaunch staged its files: its harness never started.
                    state.launch_count -= 1
                    kept.report_timeout(state, "before its relaunch started")
                    return
                except Exception:
                    if kept is None or not state.session.expired_before_launch:
                        raise
                    # A rollout stop that arrived while the relaunch staged its files kept its harness from starting,
                    # so the relaunch left nothing to capture.
                    state.launch_count -= 1
                    await kept.report_stop(
                        state,
                        state.rollout_stop or RolloutStopRequest(),
                        "while its relaunch staged its files",
                        timeout=close_timeout,
                    )
                    return
            receipt = state.session.cleanup or {}
            state.launch_records.append(
                {
                    "launch": launch,
                    "reprompted": reprompted,
                    # The launch a restore brought back, taken over where it was; present only when true.
                    **({"resumed_in_place": True} if adoption is not None else {}),
                    # Tool calls the saved conversation held unfinished: OpenCode told the model they were interrupted.
                    "interrupted_tool_calls": interrupted,
                    "outcome": "finished" if isinstance(outcome, LaunchFinished) else "stopped",
                    "return_code": receipt.get("return_code"),
                    "paused_s": round(clock.paused_s, 3),
                }
            )
            if isinstance(outcome, LaunchFinished):
                return
            assert isinstance(outcome, LaunchStopped)
            LOG.warning(
                "OpenCode launch %d of session %s stopped at a checkpoint (%s); relaunching it",
                launch,
                state.request.agent_session_id,
                outcome.error or "pause not confirmed",
            )

    @staticmethod
    async def _rollout_stop(state: OpenCodeSandboxSession, *, timeout: float) -> RolloutStopRequest | None:
        """The rollout stop (POST /rollouts/{rollout_id}/stop) that ends the activation, once a launch was stopped.

        The activation keeps every stop it answered (``stop_rollout``). One that only the sandbox session holds, such
        as a stop that arrived while the session was seeded, is read from it: its reason and ``completed`` until a
        relaunch rearms the session, and a stop without either from its marker in the stopped launch's directory.
        """
        if state.rollout_stop is not None:
            return state.rollout_stop
        session = state.require_session()
        if session.expire_completed or session.expire_reason is not None:
            return RolloutStopRequest(reason=session.expire_reason, completed=session.expire_completed)
        if session.cleanup is not None and await state.rollout_stop_requested(timeout=timeout):
            return state.rollout_stop or RolloutStopRequest()
        # A stop answered while the marker was looked for.
        return state.rollout_stop

    async def _adopt_restored_launch(
        self,
        state: OpenCodeSandboxSession,
        adoption: RestoredLaunch,
        clock: _PauseClock,
        *,
        launch_had_ended: bool,
        timeout: float,
        close_timeout: float,
    ) -> LaunchFinished[str] | LaunchStopped:
        """Point the restored launch's relay at this attempt's model URL, then continue the launch and finish it.

        The relay is re-pointed before the continue: it holds the launch's model calls until then, and re-sends the
        one the checkpoint cut, byte for byte, under the replacement attempt. A launch that had ended calls no
        model, so its relay is left alone, and the take-over only collects its receipt and what it left.
        """
        launch = state.launch_count
        if launch_had_ended:
            LOG.info(
                "OpenCode collecting a restored launch that had ended: session %s, launch %d, pause %d",
                state.request.agent_session_id,
                launch,
                adoption.pause_seq,
            )
        else:
            upstream = self.resolve_model_base_url(self.config.model_server.name, state.request.episode_id.capture_key)
            await state.point_relay(upstream)
            LOG.info(
                "OpenCode taking over a restored launch: session %s, launch %d, pause %d, relay generation %d",
                state.request.agent_session_id,
                launch,
                adoption.pause_seq,
                state.relay_gen,
            )
        return await run_with_checkpoint_pauses(
            state.require_session(),
            clock,
            launch=lambda: state.adopt(
                pause_seq=adoption.pause_seq,
                timeout=timeout,
                close_timeout=close_timeout,
                pause_allowance_s=self.config.checkpoint_pause_allowance_seconds,
            ),
            on_parked=lambda: {"launch": launch, "harness_session_id": state.harness_session_id},
            stop_timeout=close_timeout,
        )

    async def _relaunch_payload(
        self, state: OpenCodeSandboxSession, payload: Callable[[], dict[str, JsonValue]], *, prompt: str
    ) -> tuple[dict[str, JsonValue], int]:
        """Reprompt the saved conversation, without a new user turn, when it is usable; otherwise start afresh.

        Returns the launch payload and how many tool calls the reprompted conversation holds unfinished. A saved
        conversation that cannot be downloaded raises; one that cannot be parsed starts afresh (see ``reprompt``).
        ``payload`` is built after the decision: a fresh start sets aside the conversation the command would name.
        """
        timeout = self.config.session_close_timeout_seconds
        # The saved user turn holds the prompt as the launch sent it.
        sent = argv_prompt(prompt) if self.config.argv_prompt_quoting else prompt
        try:
            decision = reprompt_decision(await state.inspect_conversation(timeout=timeout), sent)
        except UnparsableConversationError as error:
            decision = RepromptDecision(reprompt=False, reason=f"the saved conversation cannot be parsed: {error}")
        if decision.reprompt:
            LOG.info(
                "OpenCode launch %d of session %s reprompts conversation %s (%d unfinished tool call(s))",
                state.launch_count + 1,
                state.request.agent_session_id,
                decision.session_id,
                len(decision.interrupted_tool_calls),
            )
            state.harness_session_id = decision.session_id
            # A call still unfinished in the store at a later relaunch is the one already counted.
            new = [call for call in decision.interrupted_tool_calls if call not in state.interrupted_tool_call_ids]
            state.interrupted_tool_call_ids.extend(new)
            state.interrupted_tool_calls += len(new)
            command = [
                "bash",
                f"{state.persistent_directory}/{REPROMPT_SCRIPT.name}",
                f"{state.runtime}/opencode",
                decision.session_id,
                f"{state.session.session_dir}/reprompt.json",
            ]
            return {**payload(), "command": command, "reprompt": decision.payload}, len(
                decision.interrupted_tool_calls
            )
        LOG.warning(
            "OpenCode launch %d of session %s starts the task afresh: %s",
            state.launch_count + 1,
            state.request.agent_session_id,
            decision.reason,
        )
        await state.set_conversation_aside(timeout=timeout)
        state.harness_session_id = None
        state.message_ids = []
        # Evidence of the conversation that was set aside is not this launch's.
        state.observations = None
        state.trajectory = None
        state.interrupted_tool_calls = 0
        state.interrupted_tool_call_ids = []
        return payload(), 0

    def _session_model_base_url(self, state: OpenCodeSandboxSession) -> str:
        sidecar = state.require_session().model_sidecar
        model_base_url = self.resolve_model_base_url(
            self.config.model_server.name, state.request.episode_id.capture_key
        )
        return sidecar.local_url(model_base_url) if sidecar is not None else model_base_url

    def _launch_payload(
        self,
        state: OpenCodeSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str,
    ) -> dict[str, JsonValue]:
        """The runner's input for the next launch of OpenCode, in the session's current launch directory."""
        launch = self._opencode2_launch if self._opencode2 else self._opencode1_launch
        return launch(state, body, prompt=prompt, system=system)[1]

    def _opencode1_launch(
        self, state: OpenCodeSandboxSession, body: NeMoGymResponseCreateParamsNonStreaming, *, prompt: str, system: str
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, list[str]]]:
        """The OpenCode 1 configuration, the runner payload and the MCP grants of one activation."""
        base_url = self._session_model_base_url(state)
        # The Gym model server substitutes its own model; the ID OpenCode sends selects its model-family prompts.
        model_id = self.config.sandbox_model_id
        model: dict[str, Any] = {}
        if self.config.interleaved_reasoning_field is not None:
            model["interleaved"] = {"field": self.config.interleaved_reasoning_field}
        if model_id != "dummy_model":
            model["reasoning"] = self.config.thinking
        if self.config.declare_model_limits:
            model["limit"] = {
                "context": self.config.context_window,
                "input": self.config.context_window,
                "output": self.config.max_output_tokens,
            }
        # A task's own effort replaces the configured one for this session, as request sampling does.
        reasoning_effort = (
            current_model_call_reasoning_effort() or self._task_reasoning_effort(body) or self.config.reasoning_effort
        )
        if reasoning_effort:
            model["options"] = {"reasoningEffort": reasoning_effort}
        if state.declares_image_input:
            model.update(copy.deepcopy(IMAGE_INPUT_MODEL_OPTIONS))
        config = {
            "model": f"nemo_gym/{model_id}",
            "small_model": f"nemo_gym/{model_id}",
            "enabled_providers": ["nemo_gym"],
            "autoupdate": False,
            "share": "disabled",
            # A session's opencode_config "attachment" replaces this, so a run on an endpoint with image limits can
            # restore one.
            **({"attachment": copy.deepcopy(UNRESTRICTED_IMAGE_ATTACHMENT)} if state.declares_image_input else {}),
            "provider": {
                "nemo_gym": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {
                        "baseURL": base_url,
                        "apiKey": "dummy_key",
                        "timeout": False,
                    },  # pragma: allowlist secret
                    "models": {model_id: model},
                }
            },
            # A copy: the replacement prompt and the request sampling below are per session and must not reach
            # the shared configuration.
            **copy.deepcopy(_without_empty_tools(self.config.opencode_config)),
        }
        sampling = {name: value for name in ("temperature", "top_p") if (value := getattr(body, name)) is not None}
        if sampling:
            # Merged into each agent, the session's own subagents included, so a configured agent.build.steps stays.
            agents = config.setdefault("agent", {})
            for agent in (
                *_OPENCODE_BUILTIN_AGENTS,
                *_configured_subagents(self.config.opencode_config),
            ):
                agents.setdefault(agent, {}).update(sampling)
            if "temperature" in sampling:
                # OpenCode sends temperature only for models that declare the capability.
                config["provider"]["nemo_gym"]["models"][model_id]["temperature"] = True
        mcp_servers, mcp_grants = self._granted_mcp_servers(state.request, state.task_context)
        if mcp_servers:
            config["mcp"] = mcp_servers
        if (skills_dir := _task_skills_dir(state.task_context)) is not None:
            # The task brings these skills, so its session loads them and may call the skill tool, which the default
            # permission profile denies. Set after the profile's own rules: OpenCode applies the last match.
            config["skills"] = {"paths": [skills_dir]}
            permission = config.get("permission") or {}
            if isinstance(permission, str):
                # OpenCode reads a bare action as the rule for every tool.
                permission = {"*": permission}
            if isinstance(permission, dict):
                permission.pop("skill", None)
                permission["skill"] = "allow"
                config["permission"] = permission
        # System instructions are separate from the user's task and applied to every OpenCode model turn.
        if system:
            if self.config.system_prompt_mode == "replace":
                # Added to the build agent, beside the request sampling and a configured agent.build.steps.
                config.setdefault("agent", {}).setdefault("build", {})["prompt"] = system
            else:
                config["instructions"] = [f"{state.session.session_dir}/instructions.md"]
        if self._model_call_capture_enabled():
            apply_observability_patch(
                config, plugin_path=Path(state.persistent_directory) / ASSISTANT_MESSAGE_PLUGIN_FILE
            )
        config.setdefault("plugin", []).append(
            (Path(state.session.session_dir) / TASK_ENVIRONMENT_PLUGIN_FILE).as_uri()
        )
        if self.config.gzip_requests_enabled:
            config["plugin"].append((Path(state.session.session_dir) / "request_gzip_plugin.mjs").as_uri())
        if mcp_servers:
            config["plugin"].append((Path(state.session.session_dir) / REQUIRED_MCP_PLUGIN_FILE).as_uri())
        # These are uploaded once at seed into the session root, which every activation shares.
        if self.config.cache_prompt_date:
            config["plugin"].append((Path(state.persistent_directory) / _CACHED_DATE_PLUGIN).as_uri())
        if self.config.output_token_policy == "remaining_context":
            config["plugin"].append((Path(state.persistent_directory) / _REMAINING_CONTEXT_PLUGIN).as_uri())
        # Owner-staged plugins load after Gym's; a plugin that matters must fail closed through its own receipt.
        config["plugin"].extend(PurePosixPath(path).as_uri() for path in self.config.plugins)
        command = [f"{state.runtime}/opencode", "run", "--format", "json", "--title", "NeMo Gym"]
        if self.config.system_prompt_mode == "replace":
            command.extend(["--agent", "build"])
        if self.config.thinking:
            command.append("--thinking")
        if state.harness_session_id:
            command.extend(["--session", state.harness_session_id])

        def serialize(launch: dict[str, Any]) -> str:
            replace = system and self.config.system_prompt_mode == "replace"
            return _serialize_replacement_config(launch) if replace else json.dumps(launch)

        relay: dict[str, JsonValue] | None = None
        launch_config = config
        if state.keeps_processes:
            # OpenCode calls the model through the relay, which a restore re-points; without a relay in the sandbox,
            # the runner's fallback environment points it at the model server directly.
            relay_url = f"http://127.0.0.1:{self.config.sandbox_model_relay_port}/v1"
            provider = config["provider"]["nemo_gym"]
            launch_config = {
                **config,
                "provider": {"nemo_gym": {**provider, "options": {**provider["options"], "baseURL": relay_url}}},
            }
            relay = {
                "port": self.config.sandbox_model_relay_port,
                "upstream": base_url,
                "fallback_env": [f"OPENCODE_CONFIG_CONTENT={serialize(config)}"],
            }
        payload = {
            "instructions": system if self.config.system_prompt_mode == "append" else "",
            "gzip_requests_enabled": self.config.gzip_requests_enabled,
            "path_prefix": self.config.sandbox_path_prefix,
            "cwd": state.session.workdir,
            "command": command,
            "prompt": argv_prompt(prompt) if self.config.argv_prompt_quoting else prompt,
            "mcp_grants": mcp_grants if mcp_servers else None,
            **({"relay": relay} if relay is not None else {}),
            "env": {
                **_private_directories(state.persistent_directory),
                **({"NEMO_GYM_OPENCODE_ACTIVATION_ID": state.invocation_prefix} if state.is_continuation else {}),
                "OPENCODE_CONFIG_CONTENT": serialize(launch_config),
                **_OPENCODE_ISOLATION,
                "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX": str(self.config.max_output_tokens),
            },
            "raise_oom_score_adj": self.config.raise_oom_score_adj,
        }
        if self.config.session_project_config:
            del payload["env"]["OPENCODE_DISABLE_PROJECT_CONFIG"]
        return config, payload, mcp_servers, mcp_grants

    def _opencode2_launch(
        self, state: OpenCodeSandboxSession, body: NeMoGymResponseCreateParamsNonStreaming, *, prompt: str, system: str
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, list[str]]]:
        """The OpenCode 2 configuration, the runner payload and the MCP grants of one activation.

        The Gym plugin (``opencode2/plugin``) reads its settings from the plugin options: the activation's task
        environment and receipt files, the request sampling, the MCP grants to check, the activation that prefixes
        ``X-Session-Id`` in continuation sessions, and, with model-call capture on, the file for its call labels.
        """
        base_url = self._session_model_base_url(state)
        directory = state.session.session_dir
        mcp_servers: dict[str, Any] = {}
        mcp_grants: dict[str, list[str]] = {"required": [], "optional": []}
        timeout_ms = (
            round(self.config.mcp_tool_timeout_seconds * 1000) if self.config.mcp_tool_timeout_seconds else None
        )
        for access in self.effective_tool_accesses(state.request):
            if not isinstance(access, MCPToolAccess):
                continue
            mcp_servers[access.name] = opencode2_config.mcp_server(
                str(access.connection.url), access.connection.headers, timeout_ms
            )
            mcp_grants["required" if access.required else "optional"].append(access.name)
        sampling = {name: value for name in ("temperature", "top_p") if (value := getattr(body, name)) is not None}
        options: dict[str, Any] = {
            "taskEnvironmentFile": f"{directory}/task-env.json",
            "readyFile": f"{directory}/task-environment.ready",
        }
        if sampling:
            options["sampling"] = sampling
        if mcp_servers:
            options["mcpGrants"] = mcp_grants
            options["mcpStatusFile"] = f"{directory}/mcp-status.json"
            # OpenCode 2 waits this long for an MCP server to connect, 30 s unless configured.
            options["mcpStartupMs"] = timeout_ms or 30000
        if state.is_continuation:
            options["activation"] = state.invocation_prefix
        if self._model_call_capture_enabled():
            options["labelFile"] = f"{state.persistent_directory}/{OPENCODE2_LABEL_FILE}"
        replace = bool(system) and self.config.system_prompt_mode == "replace"
        config = opencode2_config.session_config(
            model_id=self.config.sandbox_model_id,
            base_url=base_url,
            thinking=self.config.thinking,
            context_window=self.config.context_window,
            max_output_tokens=self.config.max_output_tokens,
            image_input=state.declares_image_input,
            temperature="temperature" in sampling,
            opencode_config=_without_empty_tools(self.config.opencode_config),
            mcp_servers=mcp_servers,
            instructions_file=f"{directory}/instructions.md" if system and not replace else None,
            replace_prompt=system if replace else None,
            plugin_directory=f"{state.persistent_directory}/{OPENCODE2_PLUGIN_DIRECTORY}",
            plugin_options=options,
            owner_plugins=self.config.plugins,
        )
        payload = {
            "instructions": system if self.config.system_prompt_mode == "append" else "",
            "path_prefix": self.config.sandbox_path_prefix,
            "cwd": state.session.workdir,
            "command": opencode2_config.run_command(
                f"{state.runtime}/opencode", session_id=state.harness_session_id, thinking=self.config.thinking
            ),
            "prompt": prompt,
            "mcp_grants": mcp_grants if mcp_servers else None,
            "env": {
                **_private_directories(state.persistent_directory),
                "OPENCODE_CONFIG_CONTENT": _serialize_replacement_config(config) if replace else json.dumps(config),
                **opencode2_config.ISOLATION,
            },
            "raise_oom_score_adj": self.config.raise_oom_score_adj,
        }
        if self.config.session_project_config:
            del payload["env"]["OPENCODE_DISABLE_PROJECT_CONFIG"]
        return config, payload, mcp_servers, mcp_grants

    async def _finish_session_response(
        self,
        state: OpenCodeSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        timeout: float,
        started: float,
        previous_session_id: str | None,
        failure: BaseException | None,
    ) -> NeMoGymResponse:
        """Build the reply from the last launch's artifacts, or raise what the activation failed with."""
        error = None
        export = {}
        # A run whose output could not be read is a harness failure, never graded.
        output_captured = True
        # A rollout stop (POST /rollouts/{rollout_id}/stop) ended the run before OpenCode saved a conversation, or
        # before its launch: an empty run, as at its deadline, with nothing else to capture.
        stopped_empty = failure is None and state.session.expired and state.session.artifacts == EMPTY_EXPORT
        observations = state.activation_observations if state.is_continuation else state.observations
        if observations is None:
            confirmed_oom = isinstance(failure, NgFailureEvent) and state.session.execution_oom is failure
            invocation_id = state.invocation_prefix if state.is_continuation else state.request.episode_id.capture_key
            if state.is_continuation and state.harness_session_id is not None:
                invocation_id += f":{state.harness_session_id}"
            observations = AgentObservationBundle(
                schema_version="2.0",
                source="opencode",
                records=(
                    [
                        AgentInvocation(
                            invocation_id=invocation_id,
                            activation_id=state.activation_id if state.is_continuation else None,
                            harness_session_id=state.harness_session_id if state.is_continuation else None,
                        )
                    ]
                    if confirmed_oom or stopped_empty
                    else []
                ),
                gaps=[] if stopped_empty else [ObservationGap(code="observation_capture_failed")],
            )
        if state.is_continuation:
            state.activation_observations = observations
        else:
            state.observations = observations
        observations.gaps.extend(state.take_export_gaps())
        mcp_unconfirmed = None
        mcp_servers, mcp_grants = self._granted_mcp_servers(state.request, state.task_context)
        # A run that never reached OpenCode's MCP connections has none to check.
        if mcp_servers and not isinstance(failure, asyncio.CancelledError) and not stopped_empty:
            error, mcp_unconfirmed = await self._check_mcp_grants(state, mcp_grants, observations)
        # Required Gym MCP tools that did not connect, or (below) were never confirmed: a setup failure.
        mcp_failed = error is not None
        if state.session.artifacts is not None:
            try:
                parsed = json.loads(state.session.artifacts)
                if not isinstance(parsed, dict) or not isinstance(parsed.get("messages", []), list):
                    raise ValueError("expected a session object with a messages list")
                if any(
                    not isinstance(message, dict) or not isinstance(message.get("info"), dict)
                    for message in parsed.get("messages", [])
                ):
                    raise ValueError("expected message info objects")
                export = parsed
            except (ValueError, TypeError) as exc:
                error = error or f"OpenCode output parse failed: {exc}"
                output_captured = False
        output = []
        usage = None
        terminal_metadata = {}
        if export.get("messages"):
            try:
                output = self._session_output(
                    export,
                    observations,
                    terminal_metadata=terminal_metadata if self._token_id_capture_enabled() else None,
                )
                usage = self._session_usage(export)
                # The response usage is unknown because OpenCode never stored the usage of these steps.
                for message_id, info in self._usage_infos(export):
                    if self._stopped_before_usage(info):
                        detail = "step stopped before OpenCode stored its usage"
                        observations.gaps.append(
                            ObservationGap(
                                code="model_call_usage_unavailable",
                                detail=f"{message_id}: {detail}" if message_id else detail,
                            )
                        )
                if (
                    usage is None
                    or usage.input_tokens_details.cached_tokens is None
                    or usage.output_tokens_details.reasoning_tokens is None
                ):
                    observations.gaps.append(
                        ObservationGap(
                            code="token_usage_detail_unavailable",
                            detail="Persisted optional counters are absent, invalid, or runtime-defaulted zeros",
                        )
                    )
            except Exception as exc:
                error = error or f"OpenCode output parse failed: {exc}"
                output_captured = False
        result = state.session.cleanup
        assistants = [m["info"] for m in export.get("messages", []) if m["info"].get("role") == "assistant"]
        native_result = assistants[-1] if assistants else {}
        reported_error = (
            error is None
            and failure is None
            and self._reported_model_error(native_result, result, reprompted=state.reprompted_conversation)
        )
        context_limit = reported_error and (native_result.get("error") or {}).get("name") == CONTEXT_OVERFLOW_ERROR
        runtime = state.runtime_info
        if runtime is None and not stopped_empty:
            observations.gaps.append(ObservationGap(code="runtime_info_unavailable"))
        if result is not None and result["return_code"] is None and not stopped_empty:
            observations.gaps.append(ObservationGap(code="worker_exit_code_unavailable"))
        outcome = classify_opencode_run(
            export,
            cleanup=result,
            previous_session_id=previous_session_id,
            session_id=state.harness_session_id,
            stdout=state.activation_log,
            continuation=state.is_continuation,
            rollout_stopped=state.session.expired,
        )
        error = error or outcome.error
        # Without a recorded status, work the model did cannot count: the required tools were never confirmed.
        # A run that failed for another reason, or made no model call and ended early (timeout), keeps its cause.
        # OpenCode saves the assistant message before it connects MCP; parts or a finish show a model step ran.
        model_called = any(
            message["info"].get("role") == "assistant" and (message.get("parts") or message["info"].get("finish"))
            for message in export.get("messages", [])
        )
        if (
            mcp_unconfirmed
            and not (error or failure or reported_error)
            and (model_called or outcome.status == "completed")
        ):
            error, mcp_failed = mcp_unconfirmed, True
        if context_limit:
            outcome = OpenCodeRunOutcome(status="incomplete")
        # Nobody stopped the harness, yet a harness process died (a tool command's signal, the OOM killer or a crash).
        # Blame the agent only on positive evidence: stop signals that its tools sent the supervisor.
        if failure is None and error:
            harness_kill = harness_kill_evidence(
                harness="OpenCode",
                cleanup=result,
                cleanup_receipt_missing=state.session.cleanup_receipt_missing,
                launch_return_code=state.session.launch_return_code,
            )
            if harness_kill:
                label = "agent_killed_harness" if (result or {}).get("foreign_signals") else "harness_killed"
                error = f"{label}: {harness_kill}; {error}"
                observations.gaps.append(ObservationGap(code=label, detail=harness_kill))
        if foreign_signals := (result or {}).get("foreign_signals"):
            observations.gaps.append(
                ObservationGap(
                    code="harness_signals_ignored",
                    detail=f"stop signals from inside the sandbox, ignored: supervisor {foreign_signals}",
                )
            )
        graded_error = None
        # A failure OpenCode reported from the model endpoint is classified below, not graded here.
        if (
            error
            and failure is None
            and not reported_error
            and output_captured
            and self.config.verify_after_agent_error
        ):
            graded_error = await self._gradable_agent_error(
                state,
                error,
                result=result,
                # A timed-out continuation can carry the endpoint failure only in an error event on stdout, with
                # none on the exported message: the endpoint check reads both.
                model_errors=(native_result.get("error"), opencode_error_event_error(state.activation_log)),
                # Required tools never confirmed are a setup failure whatever else ended the run.
                mcp_failed=mcp_failed or bool(mcp_unconfirmed),
                answered=model_called,
            )
            if graded_error is not None:
                error = None
                # A run that also hit its time limit is graded as a timeout.
                outcome = dataclasses.replace(
                    outcome, status="incomplete" if result["timed_out"] else "failed", error=None
                )
        status = outcome.status
        if (error or failure) and not context_limit:
            status = "failed"
        # Artifact message completion records a model turn, not the entire invocation.
        for record in observations.records:
            if isinstance(record, AgentInvocation) and record.parent_invocation_id is None:
                record.status = "incomplete" if isinstance(failure, asyncio.CancelledError) else status
                if state.is_continuation:
                    record.duration_ms = (monotonic() - started) * 1000
                    record.stop_reason = "context_limit" if context_limit else outcome.error_type
                record.error_type = outcome.error_type
                if isinstance(failure, asyncio.CancelledError):
                    record.error_type = "cancelled"
                elif context_limit:
                    record.error_type = "context_limit"
                elif reported_error:
                    record.error_type = "provider_error"
                elif error or failure:
                    record.error_type = "server_error"
                elif graded_error is not None:
                    record.error_type = "timeout" if result["timed_out"] else "agent_error"
        cancelled = isinstance(failure, asyncio.CancelledError)
        timed_out = result is not None and result["timed_out"]
        # The enclosing process deadline does not establish a tool's own terminal outcome.
        # Persisted starts without native completion remain incomplete through normalization.
        if result is not None:
            sandbox_outcome = (
                "timeout"
                if timed_out
                else "cancelled"
                if cancelled
                else "failed"
                if error or failure or graded_error is not None
                else "completed"
            )
            observations.records.append(
                SandboxObservation(
                    role="agent",
                    stage="agent",
                    provider=(
                        self.config.sandbox_provider
                        if state.session.owns_sandbox
                        else state.request.sandbox_access.connection.provider_config_ref
                    ),
                    sandbox_id=state.sandbox_id,
                    outcome=sandbox_outcome,
                    exit_code=result["return_code"] if not timed_out else None,
                    # The same category the root invocation carries for the stop or failure.
                    error_type="process_exit"
                    if reported_error
                    else "agent_error"
                    if graded_error is not None and sandbox_outcome == "failed"
                    else {"cancelled": "cancelled", "failed": "server_error"}.get(sandbox_outcome),
                )
            )
        execution_oom = (
            failure
            if self.config.report_agent_sandbox_oom
            and isinstance(failure, NgFailureEvent)
            and state.session.execution_oom is failure
            else None
        )
        if execution_oom is not None:
            observation = observe_sandbox_oom(execution_oom)
            observations.records.append(observation)
        observations.gaps.append(
            ObservationGap(
                code="model_usage_reconciliation_unavailable",
                detail="Usage comes from OpenCode persisted assistant messages; compare against captured Gym model calls.",
            )
        )
        if execution_oom is not None:
            response = self._make_session_response(
                state,
                body,
                timeout=timeout,
                outcome=OpenCodeRunOutcome(status="failed", error_type="server_error"),
            )
            return self.report_sandbox_oom(response, observation)
        if failure is not None:
            raise failure
        if error and not reported_error:
            detail = format_error_message(error, stderr=state.stderr)
            if mcp_failed:
                # Required tools that did not connect, or were never confirmed, are the harness's own failure: the
                # reply selects it, so a caller can tell this 502 from another gateway error.
                unavailable = NgFailureEvent(
                    boundary="harness",
                    failure_kind=AGENT_ROUTE_FAILED,
                    operation=_MCP_CONNECT_OPERATION,
                    stage="agent",
                    failure_reason=error[:2000],
                )
                raise HTTPException(502, detail, headers=FailureHeader.encode(failure_report_for(unavailable)))
            raise HTTPException(502, detail)
        # Even with partial work to grade, a rejected model request goes through the outcome policy.
        # Preserve the provider's message for run summaries and configuration refusal checks.
        graded_rejection = (
            graded_error is not None
            and status == "failed"
            and _model_request_status(native_result.get("error") or {}) is not None
        )
        reported_message = None
        if (reported_error and not context_limit) or graded_rejection:
            reported_message = _provider_error_message(native_result["error"])
        response = self._make_session_response(
            state,
            body,
            timeout=timeout,
            outcome=outcome,
            output=output,
            usage=usage,
            error_message=reported_message,
            graded_error=graded_error,
        )
        if terminal_metadata:
            response = response.model_copy(update=terminal_metadata)
        step_limit = opencode2_reached_step_limit if self._opencode2 else reached_step_limit
        if step_limit(export, _build_step_limit(self.config.opencode_config)):
            # The environment decides whether an answer given at or after the step limit is scored.
            response = response.model_copy(
                update={"metadata": {**(response.metadata or {}), HARNESS_STEP_LIMIT_METADATA_KEY: "true"}}
            )
        # A run a rollout stop ended for its task's end answers as completed.
        response = self.report_rollout_stop(response, state.session)
        # A run a rollout stop ended states the stop (above), not a limit or a failure kind.
        if response.status == "incomplete" and not context_limit and not state.session.expired:
            # The limit that ended the run: the whole-run deadline, or a reply that stopped at its output-token limit.
            # A context-limit stop is reported below. A checkpoint pause that expired also ends the run as at its
            # time limit, but the run did not spend its time budget, so it states no time limit.
            deadline = timed_out and not result.get("pause_expired", False)
            return self.report_outcome(
                response, {"timed_out": deadline, "incomplete_reason": outcome.incomplete_reason}
            )
        if graded_error is not None and not graded_rejection:
            return response
        if context_limit:
            return self.report_context_limit(response)
        return self.report_outcome(response, native_result)

    async def _gradable_agent_error(
        self,
        state: OpenCodeSandboxSession,
        error: str,
        *,
        result: Optional[dict[str, Any]],
        model_errors: tuple[object, ...],
        mcp_failed: bool,
        answered: bool,
    ) -> Optional[str]:
        """Describe a failed OpenCode run that Resources can still grade, or return None.

        The supervisor's confirmed cleanup means OpenCode ended. A setup failure (the runner did not start
        OpenCode, required Gym MCP tools did not connect or were never confirmed, or OpenCode ended before
        any model step ran, ``answered``, short of its time limit), a transient model-endpoint failure in any
        of ``model_errors`` (the last assistant message's error and the first error event on stdout), or a
        sandbox that no longer runs or answers keeps the run an execution error, so the episode is retried
        rather than graded.
        """
        if result is None or result["error"]:
            return None
        return_code = result["return_code"]
        detail = f"exit {return_code}: {error}"
        if (
            mcp_failed
            or (not answered and not result["timed_out"])
            or return_code == HARNESS_RUNNER_FAILED
            or return_code in HARNESS_COMMAND_NOT_STARTED
        ):
            LOG.warning("OpenCode failed in setup; not grading it: %s", detail)
            return None
        if any(_is_model_endpoint_failure(model_error) for model_error in model_errors):
            LOG.warning("OpenCode failed on a model endpoint error; not grading it: %s", detail)
            return None
        sandbox = state.session.sandbox
        try:
            async with asyncio.timeout(_LIVENESS_TIMEOUT_S):
                sandbox_status = await sandbox.status()
                if sandbox_status != SandboxStatus.RUNNING:
                    LOG.warning("Sandbox is %s after OpenCode failed; not grading it: %s", sandbox_status, detail)
                    return None
                probe = await sandbox.exec("true", timeout_s=_LIVENESS_TIMEOUT_S)
        except Exception as probe_error:
            LOG.warning("Sandbox did not answer after OpenCode failed (%r); not grading it: %s", probe_error, detail)
            return None
        if probe.return_code or probe.error_type:
            LOG.warning("Sandbox failed a liveness probe after OpenCode failed; not grading it: %s", detail)
            return None
        LOG.warning("OpenCode failed while its sandbox still runs; grading it as a nonzero agent exit: %s", detail)
        return detail


if __name__ == "__main__":
    OpenCodeAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = OpenCodeAgent.run_webserver()  # noqa: F401
