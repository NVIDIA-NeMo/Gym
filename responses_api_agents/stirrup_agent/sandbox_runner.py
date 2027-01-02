# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one Stirrup conversation inside the task sandbox.

The agent server stages this file and the Stirrup modules it imports in the sandbox and launches it with the
sandbox's Stirrup runtime. Shell commands run locally in the working directory. Task tools use the episode's
direct HTTP or streamable HTTP MCP connections. When ``web_tools`` is set, the runner answers web search
and page fetch over an API with Exa's request shapes.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import json
import math
import os
import shlex
import signal
import sys
import tempfile
import time
import traceback
from collections.abc import Awaitable, Callable, Sequence
from enum import StrEnum
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import TYPE_CHECKING, Any


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import filetype  # noqa: E402
import httpx  # noqa: E402
from openai import APIStatusError  # noqa: E402
from openai.types.responses import FunctionToolParam  # noqa: E402
from PIL import Image  # noqa: E402
from pydantic import BaseModel, ValidationError  # noqa: E402
from stirrup.core.exceptions import ContextOverflowError  # noqa: E402
from stirrup.core.models import (  # noqa: E402
    AssistantMessage,
    ImageContentBlock,
    Tool,
    ToolCall,
    ToolMessage,
    ToolProvider,
    ToolResult,
    ToolUseCountMetadata,
)
from stirrup.tools.code_backends.base import CodeExecToolProvider, CommandResult, ViewImageParams  # noqa: E402
from stirrup.utils.logging import AgentLogger  # noqa: E402

from responses_api_agents.stirrup_agent.web_tools import (  # noqa: E402
    FetchArguments,
    SearchArguments,
    WebTools,
    WebToolsSettings,
)


if TYPE_CHECKING:
    from responses_api_agents.stirrup_agent.nemo_agent import NeMoAgent
    from responses_api_agents.stirrup_agent.nemo_client import DynamicMaxTokensChatCompletionsClient
    from responses_api_agents.stirrup_agent.stirrup_utils import RemoteParams


# Web fetches can take minutes; the runner's own deadline still bounds a hung call.
_TOOL_TIMEOUT_S = 900
# Connection attempts before a task tool call fails. httpx retries only before the request is sent, so a call that
# reached the route is never repeated.
_TOOL_CONNECT_RETRIES = 3

# Statuses with which a Model Server says the request itself is invalid. Other errors are infrastructure failures.
_REJECTION_STATUSES = frozenset({400, 413, 422})


class LocalShell(CodeExecToolProvider):
    """Mimic original ``code_exec`` behavior from the Apptainer backend."""

    def __init__(self, workdir: str, scratch: Path, *, image_directories: ImageDirectories | None = None) -> None:
        super().__init__()
        self._workdir = workdir
        self._scratch = scratch
        # Where view_image reads files; None when the run has no view_image tool.
        self.image_directories = image_directories
        # How the last command ended, for its tool-call observation.
        self.last_exit_code: int | None = None
        self.last_timed_out = False

    async def __aenter__(self) -> Tool:
        return self.get_code_exec_tool()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass

    async def run_command(self, cmd: str, *, timeout: int | None = None) -> CommandResult:
        timeout = timeout or self._shell_timeout
        script = f"cd {shlex.quote(self._workdir)} && ( timeout -k 10 {timeout} bash -c {shlex.quote(cmd)} )"
        # Files, not pipes: a background process keeps a pipe open after the command returns.
        with tempfile.TemporaryFile(dir=self._scratch) as out, tempfile.TemporaryFile(dir=self._scratch) as err:
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                script,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            try:
                await asyncio.wait_for(process.wait(), timeout + 30)
            except TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            out.seek(0)
            err.seek(0)
            stdout = out.read().decode("utf-8", errors="replace")
            stderr = err.read().decode("utf-8", errors="replace")
        # The Apptainer backend's end marker left every output ending in a newline.
        if not stdout.endswith("\n"):
            stdout += "\n"
        assert process.returncode is not None  # Both paths awaited the process.
        self.last_exit_code = process.returncode
        self.last_timed_out = process.returncode in (124, 137, -signal.SIGKILL)
        if self.last_timed_out:
            message = f"Command timed out after {timeout} seconds"
            return CommandResult(exit_code=1, stdout=stdout, stderr=f"{stderr}\n{message}" if stderr else message)
        return CommandResult(exit_code=process.returncode, stdout=stdout, stderr=stderr)

    def _path(self, path: str) -> Path:
        return Path(path if path.startswith("/") else f"{self._workdir}/{path}")

    async def read_file_bytes(self, path: str) -> bytes:
        return self._path(path).read_bytes()

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        target = self._path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    async def file_exists(self, path: str) -> bool:
        return self._path(path).is_file()

    async def is_directory(self, path: str) -> bool:
        return self._path(path).is_dir()

    async def list_files(self, path: str) -> list[str]:
        root = self._path(path)
        return [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]

    async def view_image(self, path: str) -> ImageContentBlock:
        # In a worker thread: encoding a large image takes seconds, and the run's event loop goes on meanwhile.
        return await asyncio.to_thread(_load_image, self.image_directories, path)


class InvalidArguments(Exception):
    """The route rejected the arguments; ``detail`` is FastAPI's validation error list."""

    def __init__(self, detail: list[dict[str, Any]]) -> None:
        super().__init__(detail)
        self.detail = detail


def _row_parameters(spec: FunctionToolParam) -> type[RemoteParams]:
    """A parameter model with the schema the row declares, which accepts any JSON object.

    It takes the schema's title, which Pydantic names in the error for a non-object argument.
    """
    from responses_api_agents.stirrup_agent.stirrup_utils import remote_parameters

    schema = spec.get("parameters") or {"type": "object", "properties": {}}
    return remote_parameters(schema)


def remote_tool(spec: FunctionToolParam, client: httpx.AsyncClient) -> Tool:
    """Expose one resources-server route as a Stirrup tool with the schema the row declares.

    Arguments are validated by the route, so any JSON object is accepted here.
    """
    params = _row_parameters(spec)
    name = spec["name"]

    async def executor(arguments: RemoteParams) -> ToolResult:
        response = await client.post(f"/{name}", json=arguments.model_dump())
        # A 422 (FastAPI's validation error) and a 400 (a call the route refused, e.g. finish without the files)
        # are mistakes the model can fix, so it sees them and the episode goes on.
        detail = response.json()["detail"] if response.status_code in (400, 422) else None
        if response.status_code == 422 and isinstance(detail, list):
            # Answered in run_tool, which has the raw arguments the message quotes.
            raise InvalidArguments(detail)
        if response.status_code in (400, 422):
            return ToolResult(
                content=detail if isinstance(detail, str) else json.dumps(detail),
                success=False,
                metadata=ToolUseCountMetadata(),
            )
        # Anything else is an infrastructure failure: the run fails and the environment server retries a 5xx.
        response.raise_for_status()
        body = response.json()
        return ToolResult(content=body if isinstance(body, str) else json.dumps(body), metadata=ToolUseCountMetadata())

    return Tool(name=name, description=spec.get("description") or "", parameters=params, executor=executor)


def local_tool(
    spec: FunctionToolParam, arguments: type[BaseModel], answer: Callable[[Any], Awaitable[ToolResult]]
) -> Tool:
    """Answer one of the row's tools in the sandbox, under the row's definition.

    ``arguments`` checks a call as the resources server's route does, and a call it rejects reaches the model as the
    route's 422 does.
    """

    async def executor(raw: RemoteParams) -> ToolResult:
        try:
            parsed = arguments.model_validate(raw.model_dump())
        except ValidationError as error:
            raise InvalidArguments([{**e, "loc": ("body", *e["loc"])} for e in error.errors()]) from None
        return await answer(parsed)

    return Tool(
        name=spec["name"],
        description=spec.get("description") or "",
        parameters=_row_parameters(spec),
        executor=executor,
    )


def task_tool(
    spec: FunctionToolParam,
    client: httpx.AsyncClient,
    *,
    web: WebTools | None,
    web_settings: WebToolsSettings | None,
) -> Tool:
    """The tool for one of the request's tools: a web tool answered here, or the resources server's route."""
    name = spec["name"]

    async def reply(text: Awaitable[str]) -> ToolResult:
        return ToolResult(content=await text, metadata=ToolUseCountMetadata())

    if web is None:
        return remote_tool(spec, client)
    assert web_settings is not None
    if name == web_settings.search_tool:
        spec = {**spec, "description": web_settings.search_description}
        return local_tool(spec, SearchArguments, lambda call: reply(web.search(call.query)))
    if name == web_settings.fetch_tool:
        spec = {**spec, "description": web_settings.fetch_description}
        return local_tool(spec, FetchArguments, lambda call: reply(web.fetch(call.url)))
    return remote_tool(spec, client)


class TaskTools(ToolProvider):
    """The non-finish task tools, entered after the shell like the Tavily provider was, which fixes their order."""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = tools

    async def __aenter__(self) -> list[Tool]:
        return self._tools

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass


class ImageDirectories:
    """Where ``view_image`` reads files: the working directory, and the directories ``view_image_roots`` adds.

    Each is resolved once, when the run starts. A resolved path is in one when it is inside it, compared component by
    component (``/tmp2`` is not in ``/tmp``), and ``/`` holds every path. The tool's description and its refusals name
    the added directories as the config gives them.
    """

    def __init__(self, workdir: str, roots: list[str]) -> None:
        self.workdir = Path(workdir).resolve()
        self.roots = roots
        self._resolved = (self.workdir, *(Path(root).resolve() for root in roots))

    def __contains__(self, path: Path) -> bool:
        return any(path.is_relative_to(directory) for directory in self._resolved)

    def _names(self, conjunction: str) -> str:
        """``the workspace``, ``the workspace or /tmp``, ``the workspace, /tmp or /srv/pages``."""
        names = ["the workspace", *self.roots]
        return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {conjunction} {names[-1]}"

    def description(self) -> str:
        """The tool's description, which says where its files may be."""
        if Path("/") in self._resolved:
            where = "by its path, relative to the workspace or absolute"
        else:
            where = f"in {self._names('or')}"
        return f"View an image file (PNG, JPEG, GIF, WebP, BMP or TIFF) {where}."

    def outside(self, path: str) -> str:
        """The answer for a path outside every directory, the same whether or not the file exists."""
        return f"Image `{path}` is outside {self._names('and')}."


# The largest file ``view_image`` reads. A larger one is refused before any of it is read.
_MAX_IMAGE_BYTES = 32 * 1024 * 1024


class _Unviewable(Exception):
    """A file ``view_image`` refuses before reading it; the message is the call's answer."""


# What reading a file the model named and decoding it can raise: a refusal before the read, the file system's errors,
# the file's type check (a ValueError), Pillow's errors for data it cannot decode (OSError, SyntaxError for a damaged
# PNG, and DecompressionBombError past its pixel limit), and running out of memory on an image too large to decode.
_UNVIEWABLE = (_Unviewable, OSError, SyntaxError, ValueError, Image.DecompressionBombError, MemoryError)


def _unviewable(path: str, error: BaseException) -> str:
    """The answer to a ``view_image`` call whose file cannot be shown: what went wrong, in a sentence."""
    if isinstance(error, _Unviewable):
        return str(error)
    if isinstance(error, FileNotFoundError):
        return f"Image `{path}` not found."
    if isinstance(error, IsADirectoryError):
        return f"`{path}` is a directory, not an image file."
    if isinstance(error, OSError) and error.strerror:
        # The file system refused the read: permission denied, a file in the path used as a directory, ...
        return f"Image `{path}` cannot be read: {error.strerror}."
    if isinstance(error, (Image.DecompressionBombError, MemoryError)):
        return f"Image `{path}` is too large to view."
    if isinstance(error, ValueError):
        return f"`{path}` is not an image file in a supported format (PNG, JPEG, GIF, WebP, BMP or TIFF)."
    return f"Image `{path}` cannot be decoded: the file is damaged."


def _opened_path(fd: int) -> Path:
    """The path of the file open as ``fd``, as the kernel has it: where the open went, past every symbolic link.

    Linux names it in /proc/self/fd. macOS has no /proc, and answers fcntl's F_GETPATH instead.
    """
    try:
        return Path(os.readlink(f"/proc/self/fd/{fd}"))
    except OSError as error:
        failure = error
    if hasattr(fcntl, "F_GETPATH"):
        try:
            # The path and then NULs, in a buffer of MAXPATHLEN (1024) bytes.
            answer = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
            return Path(os.fsdecode(answer.split(b"\0", 1)[0]))
        except OSError as error:
            failure = error
    # Without either, the opened file cannot be checked, so the run ends rather than read it.
    raise RuntimeError(f"view_image cannot check the file it opened: {failure}") from failure


def _read_image(directories: ImageDirectories, path: str) -> bytes:
    """The bytes of the regular file ``path`` names, at most ``_MAX_IMAGE_BYTES`` of them.

    A relative path is taken from the working directory. The path, with ``..`` and symbolic links followed, must
    resolve inside the working directory or a directory ``view_image_roots`` adds, and so must the file the open
    reaches. A path outside gets the same answer whether or not it exists. A directory, a FIFO or a device is refused
    before it is read, and so is a file over the size limit.
    """
    target = (directories.workdir / path).resolve()
    if target not in directories:
        raise _Unviewable(directories.outside(path))
    # O_NONBLOCK opens a FIFO without waiting for a writer; its type is refused below, before any read. O_NOCTTY keeps
    # a terminal named as an image from becoming the runner's controlling terminal.
    fd = os.open(target, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
    try:
        # The check again, on the file the open reached: a directory of the path can be swapped for a symbolic link
        # between the check above and the open, which then follows it out. A hard link to a file elsewhere is that
        # file, in the directory that holds the link, so no path check can tell it from the other files there.
        if _opened_path(fd) not in directories:
            raise _Unviewable(directories.outside(path))
        info = os.fstat(fd)
        if S_ISDIR(info.st_mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
        if not S_ISREG(info.st_mode):
            raise _Unviewable(f"`{path}` is a special file, not an image file.")
        if info.st_size > _MAX_IMAGE_BYTES:
            raise _Unviewable(f"Image `{path}` is too large to view: the file is over {_MAX_IMAGE_BYTES >> 20} MiB.")
        chunks = []
        left = _MAX_IMAGE_BYTES + 1
        while left > 0 and (chunk := os.read(fd, min(left, 1 << 20))):
            chunks.append(chunk)
            left -= len(chunk)
    finally:
        os.close(fd)
    if left <= 0:
        # The file grew past the limit after the check above.
        raise _Unviewable(f"Image `{path}` is too large to view: the file is over {_MAX_IMAGE_BYTES >> 20} MiB.")
    return b"".join(chunks)


def _load_image(directories: ImageDirectories, path: str) -> ImageContentBlock:
    """Read, check and encode the image file ``path`` names, for ``view_image``. Runs in a worker thread."""
    from responses_api_agents.stirrup_agent.stirrup_utils import EncodedImage

    data = _read_image(directories, path)
    # Checked here rather than by the block, whose own check puts the file's bytes in its error message.
    kind = filetype.guess(data)
    if kind is None or kind.mime not in ImageContentBlock.allowed_mime_types:
        raise ValueError("not an image file in a supported format")
    image = EncodedImage(data=data)
    # Encoded once, here: data that does not decode fails the call and not a later model request, and every later
    # request and the response reuse this encoding.
    image.to_base64_url()
    return image


class WorkspaceImages(ToolProvider):
    """The ``view_image`` tool: the model looks at an image file in the working directory, or in a directory
    ``view_image_roots`` adds (``ImageDirectories``).

    The call answers with the file's pixels as an image block (``LocalShell.view_image``), which Stirrup's agent sends
    to the model in a user message after the tool's text answer (``text_only_tool_responses``), re-encoded as a PNG of
    at most one megapixel (``ImageContentBlock.to_base64_url``), as Stirrup's own ``view_image`` tool does. The file is
    read, checked and encoded in a worker thread, once (``EncodedImage``): every later request and the response reuse
    that encoding. A file that cannot be shown (outside those directories, missing, a directory or another
    non-regular file, over ``_MAX_IMAGE_BYTES``, unreadable, not an image, or an image whose data does not decode or
    does not fit in memory) is a failed call whose message says why in a sentence, and no image reaches the model.
    Other errors, and a cancellation, end the run.
    """

    def __init__(self, shell: LocalShell) -> None:
        self._shell = shell

    async def __aenter__(self) -> Tool:
        shell = self._shell

        async def executor(params: ViewImageParams) -> ToolResult[ToolUseCountMetadata]:
            try:
                image = await shell.view_image(params.path)
            except _UNVIEWABLE as error:
                answer = _unviewable(params.path, error)
                return ToolResult(content=answer, success=False, metadata=ToolUseCountMetadata())
            answer = f"Viewing image at path: {params.path}"
            return ToolResult(content=[answer, image], metadata=ToolUseCountMetadata())

        return Tool(
            name="view_image",
            description=shell.image_directories.description(),
            parameters=ViewImageParams,
            executor=executor,
        )

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass


def _report_invalid_arguments() -> None:
    """Answer a rejected call as Stirrup answers arguments that fail local validation (see ``nemo_client``)."""
    import stirrup.core.agent as stirrup_agent

    run_tool = stirrup_agent.Agent.run_tool

    async def run_tool_reporting_invalid_arguments(self: Any, tool_call: Any, run_metadata: Any) -> ToolMessage:
        started = time.perf_counter()
        try:
            return await run_tool(self, tool_call, run_metadata)
        except InvalidArguments as error:
            errors = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'][1:]) or '<root>'}: {e['msg']} (type={e.get('type', '?')})"
                for e in error.detail
            )
            return ToolMessage(
                content=(
                    f"Tool arguments are not valid: {errors}. "
                    f"Submitted arguments (first 500 chars): {(tool_call.arguments or '')[:500]!r}"
                ),
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                args_was_valid=False,
                success=False,
                tool_start_time=started,
                tool_end_time=time.perf_counter(),
            )

    stirrup_agent.Agent.run_tool = run_tool_reporting_invalid_arguments  # type: ignore[method-assign]


class _ToolCallLogger(AgentLogger):
    """Keep malformed arguments in the transcript and escape them only for console output."""

    @staticmethod
    def _for_display(call: ToolCall) -> ToolCall:
        raw = call.arguments
        if not raw or not raw.strip():
            return call
        try:
            # The parent logger pretty-prints decoded JSON to a UTF-8 console.
            json.dumps(json.loads(raw), ensure_ascii=False).encode("utf-8")
        except (ValueError, RecursionError):
            escaped = raw.encode("utf-8", errors="backslashreplace").decode("utf-8")
            return call.model_copy(update={"arguments": json.dumps(escaped)})
        return call

    def assistant_message(self, turn: int, max_turns: int, assistant_message: AssistantMessage) -> None:
        calls = assistant_message.tool_calls
        if calls:
            assistant_message = assistant_message.model_copy(
                update={"tool_calls": [self._for_display(c) for c in calls]}
            )
        super().assistant_message(turn, max_turns, assistant_message)


# The episode's one agent invocation. Gym's agents name their top-level invocation "root"; the model-call capture
# assigns a call to the invocation whose ID the call sends as x-session-id.
INVOCATION_ID = "root"


# Values of ``AgentInvocation.status`` and ``ToolCallObservation.status`` in ``nemo_gym.trajectory.trajectory_record``,
# which the sandbox cannot import.
class InvocationStatus(StrEnum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


class ToolStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"


class Observer:
    """Record the model responses and tool executions the agent server reports as rollout evidence."""

    def __init__(self) -> None:
        self.compactions: list[dict[str, Any]] = []
        self.skipped_mcp_servers: list[str] = []
        self.response_ids: list[str] = []
        self.usages: list[dict[str, Any]] = []
        self.shell: LocalShell | None = None
        # Keyed by the identity of the message Stirrup puts in the history for the call. ``_observed`` keeps each
        # message alive, so that the identity of one in a turn Stirrup later drops is never given to another.
        self._tools: dict[int, dict[str, Any]] = {}
        self._observed: list[Any] = []
        self._clock_offset = time.time() - time.perf_counter()
        # Set when a finish tool accepted a call. A finish ends the run, so an accepted one is always in the turn that
        # was running: a stop during that turn's other calls reports that turn's reply, but not the finish's answer.
        self.finish_names: set[str] = set()
        self.finish_accepted = False

    def watch_model_calls(self, client: DynamicMaxTokensChatCompletionsClient) -> None:
        # ``_client`` is the ``openai.AsyncOpenAI`` client Stirrup's ChatCompletionsClient sends every call with.
        # A call that fails has no response ID; the header still assigns it to this invocation in the capture.
        client._client = client._client.with_options(default_headers={"x-session-id": INVOCATION_ID})
        completions = client._client.chat.completions
        create = completions.create

        async def observed_create(**kwargs: Any) -> Any:
            response = await create(**kwargs)
            if response.id:
                self.response_ids.append(response.id)
            if response.usage is not None:
                self.usages.append(response.usage.model_dump())
            return response

        completions.create = observed_create  # type: ignore[method-assign]

    def watch_compaction(self, agent: NeMoAgent) -> None:
        summarize = agent.summarize_messages
        report_summary = agent._logger.context_summarization_complete
        summary_text = None

        def completed(summary: str, bridge: str) -> None:
            nonlocal summary_text
            summary_text = summary
            report_summary(summary, bridge)

        async def observed_summarize(*args: Any, **kwargs: Any) -> Any:
            nonlocal summary_text
            summary_text = None
            first = len(self.response_ids)
            outcome = "failed"
            try:
                result = await summarize(*args, **kwargs)
                outcome = "completed"
                return result
            finally:
                self.compactions.append(
                    {
                        "invocation_id": INVOCATION_ID,
                        "trigger": "automatic",
                        "outcome": outcome,
                        "observed_at": time.time(),
                        "summary": summary_text,
                        "model_calls": [{"response_id": value} for value in self.response_ids[first:]],
                    }
                )

        agent._logger.context_summarization_complete = completed  # type: ignore[method-assign]
        agent.summarize_messages = observed_summarize  # type: ignore[method-assign]

    def watch_tool_calls(self, agent_class: type[NeMoAgent]) -> None:
        run_tool = agent_class.run_tool

        async def observed_run_tool(agent: Any, tool_call: Any, run_metadata: Any) -> Any:
            shell = self.shell
            assert shell is not None
            shell.last_exit_code, shell.last_timed_out = None, False
            message = await run_tool(agent, tool_call, run_metadata)
            if message.success and tool_call.name in self.finish_names:
                self.finish_accepted = True
            if shell.last_timed_out:
                status = ToolStatus.TIMEOUT
            elif not message.success or shell.last_exit_code not in (None, 0):
                status = ToolStatus.FAILED
            else:
                status = ToolStatus.COMPLETED
            started, completed = message.tool_start_time, message.tool_end_time
            assert started is not None and completed is not None
            self._tools[id(message)] = {
                "kind": "tool_call",
                "invocation_id": INVOCATION_ID,
                "tool_call_id": tool_call.tool_call_id,
                "tool_name": tool_call.name,
                "started_at": started + self._clock_offset,
                "completed_at": completed + self._clock_offset,
                "duration_ms": (completed - started) * 1000,
                "timing_source": "harness",
                "status": status,
            }
            self._observed.append(message)
            return message

        agent_class.run_tool = observed_run_tool  # type: ignore[method-assign,assignment]

    def tool_calls(self, history: list[list[Any]] | None, output_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The tool observations, under the call IDs the conversation uses for them."""
        if history is not None:
            from stirrup.core.models import ToolMessage

            from responses_api_agents.stirrup_agent.nemo_agent import NeMoUserMessage

            # The same messages, in the same order, that become function_call_output items.
            results = [
                msg
                for turn in history
                for msg in turn
                if (isinstance(msg, NeMoUserMessage) and msg.tool_call_id) or isinstance(msg, ToolMessage)
            ]
            outputs = [item for item in output_items if item["type"] == "function_call_output"]
            for message, item in zip(results, outputs):
                if id(message) in self._tools:
                    self._tools[id(message)]["tool_call_id"] = item["call_id"]
        return list(self._tools.values())

    def report(
        self,
        status: InvocationStatus,
        history: list[list[Any]] | None = None,
        output_items: Sequence[dict[str, Any]] = (),
    ) -> dict:
        return {
            "observations": {
                "invocation_id": INVOCATION_ID,
                "status": status,
                "model_response_ids": self.response_ids,
                "tool_calls": self.tool_calls(history, list(output_items)),
                "compactions": self.compactions,
                **({"skipped_mcp_servers": self.skipped_mcp_servers} if self.skipped_mcp_servers else {}),
            },
            "usages": self.usages,
        }


async def run(
    payload: dict[str, Any],
    scratch: Path,
    observer: Observer,
    *,
    save_report: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    from responses_api_agents.stirrup_agent.nemo_agent import CompactionSummaryError, NeMoAgent
    from responses_api_agents.stirrup_agent.nemo_client import DynamicMaxTokensChatCompletionsClient
    from responses_api_agents.stirrup_agent.stirrup_utils import (
        convert_stirrup_history_to_output_items,
        messages_from_input,
    )

    _report_invalid_arguments()
    system_prompt, messages = messages_from_input(payload["input"], payload["instructions"])
    # Only view_image reads the image directories. A session without a working directory has none for it to start
    # from, so such a run stops here rather than at the first call.
    images = None
    if payload.get("view_image"):
        if not payload["workdir"]:
            raise ValueError("view_image needs the session's working directory")
        images = ImageDirectories(payload["workdir"], payload.get("view_image_roots") or [])
    # Without tool access the request has no tools the resources server answers, so the client is never used.
    access = payload["tool_access"] or {"base_url": "", "cookies": {}, "headers": {}}
    web_settings = WebToolsSettings.model_validate(payload["web_tools"]) if payload.get("web_tools") else None
    # A web API outside the resources server gets its own client, without the tool access's cookies and headers.
    own_web_client = web_settings is not None and not web_settings.base_url.startswith("/")
    async with (
        contextlib.AsyncExitStack() as stack,
        httpx.AsyncClient(
            base_url=access["base_url"].rstrip("/"),
            cookies=access["cookies"],
            headers=access["headers"],
            timeout=_TOOL_TIMEOUT_S,
            transport=httpx.AsyncHTTPTransport(retries=_TOOL_CONNECT_RETRIES),
        ) as http,
        (
            httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=_TOOL_CONNECT_RETRIES))
            if own_web_client
            else contextlib.nullcontext()
        ) as web_http,
    ):
        finish_names = payload["finish_tool_names"]
        observer.finish_names = set(finish_names or [])
        web = WebTools(web_settings, web_http or http, web_settings.base_url) if web_settings is not None else None
        task_tools = [task_tool(spec, http, web=web, web_settings=web_settings) for spec in payload["tools"] or []]
        if grants := payload.get("mcp_accesses"):
            from responses_api_agents.stirrup_agent.mcp_tools import connect_mcp_tools

            reserved = {tool.name for tool in task_tools} | set(finish_names or ["finish"])
            if payload["code_exec"]:
                reserved.add("code_exec")
            if payload.get("view_image"):
                reserved.add("view_image")
            discovered, skipped = await connect_mcp_tools(stack, grants, reserved=reserved, timeout=_TOOL_TIMEOUT_S)
            observer.skipped_mcp_servers = skipped
            task_tools.extend(discovered)
        client = DynamicMaxTokensChatCompletionsClient(api_key="gym", **payload["client"])
        shell = LocalShell(payload["workdir"], scratch, image_directories=images)
        observer.watch_model_calls(client)
        observer.watch_tool_calls(NeMoAgent)
        observer.shell = shell
        agent = NeMoAgent(
            client=client,
            name="stirrup_agent",
            logger=_ToolCallLogger(),
            max_turns=payload["max_turns"],
            tools=[
                *([shell] if payload["code_exec"] else []),
                *([WorkspaceImages(shell)] if images is not None else []),
                TaskTools([tool for tool in task_tools if tool.name not in (finish_names or [])]),
            ],
            finish_tool=[tool for tool in task_tools if tool.name in finish_names] if finish_names else None,
            tool_response_as_user=True,
            skip_input_file_listing=True,
            min_compaction_summary_words=payload["min_compaction_summary_words"],
            # None never summarizes (JSON carries no infinity); a payload without the key keeps Stirrup's default.
            **(
                {"context_summarization_cutoff": payload["context_summarization_cutoff"] or math.inf}
                if "context_summarization_cutoff" in payload
                else {}
            ),
            **({"system_prompt": system_prompt} if system_prompt else {}),
        )
        observer.watch_compaction(agent)
        turn = _RunningTurn.watch(agent)
        started = time.time()
        stop_reason = None
        model_error = None
        model_error_status = None
        invalid_output = None
        async with agent.session(cache_on_interrupt=False) as session:
            try:
                finish_params, history, _ = await session.run(messages)
            except asyncio.CancelledError:
                # SIGTERM from the supervisor, at the deadline, on a rollout stop or on a close: report the live
                # conversation, which holds the turns that answered and, while a turn's tool calls run, that turn's
                # reply, whose calls have no answers. A stop once the task has ended lands so: the call that ended the
                # task waits for its answer until the run is over, and that call is the run's last.
                if task := asyncio.current_task():
                    task.uncancel()
                finish_params = None
                history = turn.history(_completed_turns(session, messages))
                stop_reason = _stop_reason(payload)
            except APIStatusError as error:
                if not _rejected_by_model(error):
                    raise
                # The episode ends here and is graded on the turns completed so far.
                finish_params, history = None, _completed_turns(session, messages)
                stop_reason, model_error = "model_error", str(error)
                model_error_status = error.status_code
            except ContextOverflowError as error:
                # With ``context_overflow_recovery`` on, Stirrup had no further completed turn to drop. The episode
                # ends on the Model Server's own rejection, reported as the clause above reports it. A rejected
                # compaction summary request comes after the snapshot, so the turn before it is not in the history.
                rejection = _provider_rejection(error)
                if rejection is None:
                    raise
                finish_params, history = None, _completed_turns(session, messages)
                stop_reason, model_error = "model_error", str(rejection)
                model_error_status = rejection.status_code
            except CompactionSummaryError as error:
                # The policy model's own summaries were unusable; the episode is graded on the turns so far.
                finish_params, history = None, [*_completed_turns(session, messages)[:-1], error.messages]
                stop_reason, invalid_output = "compaction_failed", str(error)
        if finish_params is None and stop_reason is None:
            # Stirrup returned on its own without a finish call: the turn budget ran out. Graded like a timeout.
            stop_reason = "max_turns"
        if model_error is not None or invalid_output is not None:
            status = InvocationStatus.FAILED
        else:
            status = InvocationStatus.COMPLETED if finish_params is not None else InvocationStatus.INCOMPLETE
        # Some verifiers read only the final assistant text. Keep the accepted tool call and its result too.
        if payload.get("finish_reason_as_answer") and finish_params is not None:
            history = [*history, [AssistantMessage.model_validate({"content": finish_params.reason})]]
        input_items, output_items = convert_stirrup_history_to_output_items(history)
        report = {
            "input_items": input_items,
            "output_items": output_items,
            "elapsed_seconds": time.time() - started,
            "resources_cookies": {cookie.name: cookie.value for cookie in http.cookies.jar},
            "stop_reason": stop_reason,
            "model_error": model_error,
            "model_error_status": model_error_status,
            "invalid_output": invalid_output,
            # A stop after an accepted finish whose answer the history lacks: the answer exists but is not reported.
            "finish_accepted": finish_params is None and observer.finish_accepted,
            **observer.report(status, history, output_items),
        }
        # The supervisor can kill the runner during teardown. Publish the trajectory before the first disconnect.
        if save_report is not None:
            save_report(report)
        try:
            await stack.aclose()
        except asyncio.CancelledError:
            if task := asyncio.current_task():
                task.uncancel()
        return report


def _completed_turns(session: Any, messages: list[Any]) -> list[list[Any]]:
    """The message history as of the start of the turn that was running, from Stirrup's per-turn snapshot."""
    state = session._current_run_state
    return [list(messages)] if state is None else [*state.full_msg_history, state.msgs]


class _RunningTurn:
    """Stirrup's live conversation (``step``): the messages its last policy call was sent, which Stirrup extends with
    the turn once its tool calls have answered, and the turn's reply while those calls run.

    A compaction summary is not a turn: its request is a new message list, so its reply is never kept, although it can
    call tools, since its first attempts offer them.
    """

    def __init__(self) -> None:
        self.messages: list[Any] | None = None
        self.reply: Any = None

    @classmethod
    def watch(cls, agent: Any) -> _RunningTurn:
        turn = cls()
        step, generate = agent.step, agent._client.generate

        async def recorded_step(messages: list[Any], *args: Any, **kwargs: Any) -> Any:
            turn.messages, turn.reply = messages, None
            result = await step(messages, *args, **kwargs)
            turn.reply = None
            return result

        async def recorded_generate(messages: list[Any], *args: Any, **kwargs: Any) -> Any:
            reply = await generate(messages, *args, **kwargs)
            if messages is turn.messages:
                turn.reply = reply
            return reply

        # On the instance, which Stirrup's session agent shares (SessionAgent.from_agent), as watch_compaction does.
        agent.step = recorded_step
        agent._client.generate = recorded_generate
        return turn

    def history(self, completed: list[list[Any]]) -> list[list[Any]]:
        """``completed`` ending with the live conversation and, while its tool calls run, the running turn's reply."""
        if self.messages is None:
            return completed
        return [*completed[:-1], [*self.messages, *([self.reply] if self.reply is not None else [])]]


def _rejected_by_model(error: APIStatusError) -> bool:
    """Whether the Model Server refused the request itself (such as a context overflow), which no retry can fix."""
    return error.status_code in _REJECTION_STATUSES


def _provider_rejection(error: BaseException | None) -> APIStatusError | None:
    """The Model Server rejection a context overflow was raised for, found on its exception chain, or None."""
    while error is not None and not isinstance(error, APIStatusError):
        error = error.__cause__ or error.__context__
    return error


def _stop_reason(payload: dict[str, Any]) -> str:
    """``cancelled`` when the agent server asked to stop (it publishes a marker first), else the deadline."""
    marker = payload.get("stop_request_path")
    return "cancelled" if marker and Path(marker).exists() else "wall_time"


async def _run_until_terminated(
    payload: dict[str, Any], scratch: Path, observer: Observer, save_report: Callable[[dict[str, Any]], None]
) -> None:
    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    await run(payload, scratch, observer, save_report=save_report)


def main(input_path: str, output_path: str) -> None:
    payload = json.loads(Path(input_path).read_text())
    observer = Observer()
    output = Path(output_path)
    saved = False

    def save_report(report: dict[str, Any]) -> None:
        nonlocal saved
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            pending = Path(directory) / "report.json"
            pending.write_text(json.dumps(report))
            pending.replace(output)
            saved = True

    try:
        asyncio.run(_run_until_terminated(payload, Path(input_path).parent, observer, save_report))
    except BaseException as error:
        if not saved:
            save_report(
                {
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                    **observer.report(InvocationStatus.FAILED),
                }
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
