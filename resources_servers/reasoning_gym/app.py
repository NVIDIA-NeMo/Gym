# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import asyncio
import builtins
import gc
import importlib
import io
import keyword
import logging
import math
import mmap
import multiprocessing as mp
import os
import re
import resource
import signal
import stat
import sys
import textwrap
import tokenize
import unicodedata
from fractions import Fraction
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, Optional

import reasoning_gym
import sympy
from fastapi import FastAPI
from pydantic import Field, PositiveInt
from reasoning_gym.utils import extract_answer

from nemo_gym.core import VERIFIER_ERROR
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.telemetry import MeteredSemaphore, resources_operation
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


logger = logging.getLogger(__name__)

# reasoning_gym's scorers run in this process, and in 0.1.25 nine of them run the answer as Python: five pass it to
# sympy's parse_expr, which eval()s it with Python's builtins in scope, and four eval() it to read a Python list.
# The two guards below keep the answer from running here. The arithmetic the second one lets through can still be
# costly (9**9**9), so those five scorers score it in a child process bounded in CPU time and memory, unless it is
# short and cheap to parse (_IN_PROCESS_TASKS).

# Guard 1: the eval() scorers only read Python literals, so their modules get ast.literal_eval as eval. A literal
# reads the same, and anything else raises, which these scorers already score like any answer they cannot read.
_EVAL_SCORER_MODULES = (
    "reasoning_gym.algorithmic.binary_matrix",
    "reasoning_gym.algorithmic.spiral_matrix",
    "reasoning_gym.algorithmic.string_insertion",
    "reasoning_gym.games.n_queens",
)
for _module_name in _EVAL_SCORER_MODULES:
    # A module-level name shadows the builtin for every eval() call in that module.
    importlib.import_module(_module_name).eval = ast.literal_eval

# Guard 2: a parse_expr scorer only sees an answer made of numbers, arithmetic operators, parentheses and names that
# cannot reach code. Every other answer is scored as no answer, which these scorers reward like an answer they cannot
# parse. Each task maps to the names sympy binds that a correct answer to it may use.
_ANTIDERIVATIVE_NAMES = frozenset(
    {"E", "pi", "I", "exp", "log", "ln", "sqrt", "cbrt", "Abs", "abs"}
    | {"sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "acot", "asec", "acsc"}
    | {"sinh", "cosh", "tanh", "coth", "sech", "csch", "asinh", "acosh", "atanh", "acoth", "asech", "acsch"}
)
_PARSE_EXPR_ALLOWED_NAMES = {
    "countdown": frozenset(),
    "puzzle24": frozenset(),
    "polynomial_multiplication": frozenset(),
    "simple_integration": _ANTIDERIVATIVE_NAMES,
    "intermediate_integration": _ANTIDERIVATIVE_NAMES,
}
_ARITHMETIC_OPERATORS = frozenset({"+", "-", "*", "/", "**", "^", "(", ")"})
_LAYOUT_TOKENS = frozenset({tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER})
# parse_expr keeps a name that `from sympy import *` or Python binds and turns any other name into a new Symbol.
_PARSE_EXPR_BOUND_NAMES = frozenset(sympy.__all__) | frozenset(dir(builtins)) | frozenset(keyword.kwlist)


def _is_arithmetic(answer: str, allowed_names: frozenset[str]) -> bool:
    """Whether parse_expr would read ``answer`` as arithmetic on numbers, new symbols and ``allowed_names``.

    The answer is split with the tokenizer parse_expr uses, so both see the same names. Strings, attribute dots,
    brackets, commas and other operators are refused, as is a name that starts with an underscore or that sympy or
    Python binds, unless the task allows it. Names are compared in NFKC form, the form Python resolves them in. An
    answer the tokenizer cannot read is refused too. Reading stops at the first refused token.
    """
    try:
        for token in tokenize.generate_tokens(io.StringIO(answer.strip()).readline):
            if token.type == tokenize.NAME:
                name = unicodedata.normalize("NFKC", token.string)
                if name.startswith("_") or (name in _PARSE_EXPR_BOUND_NAMES and name not in allowed_names):
                    return False
            elif token.type == tokenize.OP:
                if token.string not in _ARITHMETIC_OPERATORS:
                    return False
            elif token.type != tokenize.NUMBER and token.type not in _LAYOUT_TOKENS:
                return False
    except Exception:
        # Not only TokenError and SyntaxError: a lone carriage return before a non-ASCII character raises
        # UnicodeDecodeError, a lone surrogate UnicodeEncodeError, and some malformed f-strings SystemError.
        return False
    return True


# A guarded answer to one of these tasks is scored in this process, without a child, when it is at most 256 characters
# of integers, arithmetic operators and parentheses, plus, for polynomials, one-letter names that sympy and Python do
# not bind, each raised to an integer of at most 64 if at all, and the entry fields the scorer also parses pass the
# same rule. These scorers only parse such strings with sympy's automatic evaluation and convert or compare the
# results, which takes about a millisecond at that length; forking a child costs more. A bound one-letter name is a
# function or constant, not a new symbol: O(...) over ten symbols took 3 s. Float literals are left out: parsing
# 1e99999999 took over a minute. The integration tasks' scorers simplify, which has no such bound, so their answers
# always go to a child. The value says whether the task's answers may use names.
_IN_PROCESS_TASKS = {"countdown": False, "puzzle24": False, "polynomial_multiplication": True}
# Entry fields these scorers parse besides the answer: polynomial_multiplication's parses the reference answer, which
# a harder dataset config can make kilobytes long. countdown's and puzzle24's parse no entry field. The reference is
# dataset data, which the guard does not see, so only one that passes this rule is parsed here; any other goes to a
# child.
_IN_PROCESS_PARSED_FIELDS = {"polynomial_multiplication": ("answer",)}
_IN_PROCESS_MAX_LENGTH = 256
_IN_PROCESS_MAX_EXPONENT = 64


def _is_plain_integer(literal: str) -> bool:
    return literal.isascii() and literal.isdigit()


def _scores_in_process(task_name: str, answer: str, entry: dict[str, Any]) -> bool:
    """Whether ``answer``, which the guard accepted, is cheap enough to score against ``entry`` in this process (see
    above): the answer and each entry field the scorer parses must pass the rule.
    """
    names_allowed = _IN_PROCESS_TASKS.get(task_name)
    if names_allowed is None:
        return False
    texts = [answer, *(entry[field] or "" for field in _IN_PROCESS_PARSED_FIELDS.get(task_name, ()))]
    return all(_is_cheap_to_parse(text, names_allowed) for text in texts)


def _is_cheap_to_parse(text: str, names_allowed: bool) -> bool:
    """Whether ``text`` fits the in-server rule (see above).

    Every token must be listed: a plain integer, a one-letter name where names are allowed and sympy and Python do not
    bind it, an arithmetic operator or a parenthesis. Names are compared in NFKC form, as in the guard. The guard
    refuses the rest of an answer already, but entry fields only meet this check. Text the tokenizer cannot read does
    not fit.
    """
    if len(text) > _IN_PROCESS_MAX_LENGTH:
        return False
    try:
        tokens = [
            token
            for token in tokenize.generate_tokens(io.StringIO(text.strip()).readline)
            if token.type not in _LAYOUT_TOKENS
        ]
    except Exception:  # as in _is_arithmetic: not only TokenError and SyntaxError
        return False
    for index, token in enumerate(tokens):
        if token.type == tokenize.NUMBER:
            if not _is_plain_integer(token.string):
                return False
        elif token.type == tokenize.NAME:
            name = unicodedata.normalize("NFKC", token.string)
            if not (names_allowed and len(name) == 1) or name in _PARSE_EXPR_BOUND_NAMES:
                return False
        elif token.string in ("**", "^"):
            # Only NAME ** INTEGER. That refuses chains too: in x**64**64 the second power's base is a number.
            base = tokens[index - 1] if index > 0 else None
            exponent = tokens[index + 1] if index + 1 < len(tokens) else None
            if not (
                base is not None
                and base.type == tokenize.NAME
                and exponent is not None
                and _is_plain_integer(exponent.string)
                and int(exponent.string) <= _IN_PROCESS_MAX_EXPONENT
            ):
                return False
        elif token.string not in ("+", "-", "*", "/", "(", ")"):
            return False
    return True


def _score(task_name: str, answer: Optional[str], entry: dict[str, Any]) -> float:
    """The task's score for ``answer``; a scorer that raises scores 0."""
    try:
        score_fn = reasoning_gym.get_score_answer_fn(task_name)
        return float(score_fn(answer=answer, entry=entry))
    except Exception as e:
        print(f"Error scoring answer for task {task_name}: {e}")
        return 0.0


def _cap_private_memory(limit_mb: Optional[int]) -> None:
    """Let this process add at most ``limit_mb`` of heap and private writable mappings: past that, allocation raises
    MemoryError.

    ``RLIMIT_DATA`` counts the heap and private writable mappings, but not the stack or shared mappings, so a child
    whose heap is full can still grow its stack; under ``RLIMIT_AS`` it would die with SIGSEGV. Before Linux 4.7 it
    limits only brk memory, so the cap does little there. A forked child starts with its parent's data mapped, so the
    cap is relative to the current ``VmData``. Linux only: elsewhere only the wall-clock backstop bounds the child.
    """
    if limit_mb is None or not sys.platform.startswith("linux"):
        return
    with open("/proc/self/status") as status:
        data_kb = next(int(line.split()[1]) for line in status if line.startswith("VmData:"))
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    soft = data_kb * 1024 + limit_mb * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    resource.setrlimit(resource.RLIMIT_DATA, (soft, hard))


def _limit_cpu_time(seconds: int) -> None:
    """Stop this process with SIGXCPU after ``seconds`` of CPU time (Linux only).

    This limit is what ends a scorer child that computes too long; the server's wall-clock backstop only catches a
    child that gets too little CPU to reach it. It also stops a child whose server died, which nothing else would.
    """
    if not sys.platform.startswith("linux"):
        return
    _, hard = resource.getrlimit(resource.RLIMIT_CPU)
    resource.setrlimit(resource.RLIMIT_CPU, (seconds if hard == resource.RLIM_INFINITY else min(seconds, hard), hard))


def _skip_core_dumps() -> None:
    """Let this process die, by any signal, without a core dump (Linux only).

    A core limit of 1 byte writes no core file, being below a page, and the kernel skips ``core_pattern`` pipe handlers
    such as apport or systemd-coredump for it, logging a warning per crash instead. A limit of 0 does not stop those:
    the kernel streams the whole core to the handler while the server waits to reap the child and free its slot, about
    a second for a 256 MB child. The child stays dumpable, so Gym's memory profiler can read it and py-spy can attach.
    A hard limit of 0 keeps 0, and the handler then still gets the core, as it does from a socket ``core_pattern``
    (Linux 6.16+), which ignores the limit.
    """
    if not sys.platform.startswith("linux"):
        return
    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0 if hard == 0 else 1, hard))


def _close_inherited_sockets() -> None:
    """Close the sockets this forked child inherited from the server: its listening socket and connections (Linux).

    A child that kept them would hold a connection the server closed open until it exits, so the client reuses it and
    gets a reset, and would keep the server's port taken if the server died. Pipes stay open: the result pipe, and the
    sentinel that tells the server when this child has exited.
    """
    if not sys.platform.startswith("linux"):
        return
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        try:
            if fd > 2 and stat.S_ISSOCK(os.fstat(fd).st_mode):
                os.close(fd)
        except OSError:  # the descriptor os.listdir() used, closed by now
            pass


# Memory a scorer child keeps free to send its score with: sympy's caches keep what a scorer built, so one that filled
# the memory cap leaves the heap full, and pickling the score would then fail.
_SEND_HEADROOM_BYTES = 4 * 1024 * 1024


def _score_in_child(
    task_name: str,
    answer: str,
    entry: dict[str, Any],
    memory_limit_mb: Optional[int],
    cpu_limit_seconds: int,
    connection: Connection,
) -> None:
    """A forked child's whole job: detach from the server, cap its memory and CPU time, then score ``answer``."""
    # The child inherits the server's whole heap and its collection counters: without this, a child forked when the
    # server is due a full collection walks that heap itself, which made children of a busy server four times slower.
    gc.freeze()
    # Gym stops a server with SIGINT to its process group, so the child gets it too. The server then gives the
    # requests in flight 0.5 s and cancels the rest, which answer HTTP 500 and kill their children. Ignoring SIGINT, a
    # child that finishes within that time still sends its score; dying of it would look as if the answer had killed
    # the child. multiprocessing stops a child left running at the server's exit with SIGTERM, which ends it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _close_inherited_sockets()
    # An untouched private mapping: it counts as data until it is closed, but uses no memory.
    headroom = mmap.mmap(-1, _SEND_HEADROOM_BYTES, flags=mmap.MAP_PRIVATE)
    _cap_private_memory(memory_limit_mb)
    _limit_cpu_time(cpu_limit_seconds)
    _skip_core_dumps()
    score = _score(task_name, answer, entry)
    headroom.close()
    # The pipe stays open until this process exits, so the server reads its end of file only once the child is gone
    # and its exit code is final.
    connection.send(score)


# Signals that only something outside the answer sends a scorer child, such as a shutdown or a batch scheduler's
# preemption. The child ignores SIGINT. A crash signal, SIGXCPU and SIGKILL (the OOM killer's) can come from the
# answer.
_OUTSIDE_STOPS = frozenset({signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT})


class _NoScore(Exception):
    """A scorer child gave no score: it reached its CPU limit or the wall-clock backstop, or exited or was killed."""

    def __init__(self, exitcode: Optional[int]) -> None:
        # None for a child the server killed at the wall-clock backstop; SIGXCPU for one that used up its CPU time.
        self.timed_out = exitcode is None or exitcode == -signal.SIGXCPU
        self.at_cpu_limit = exitcode == -signal.SIGXCPU
        self.stopped_from_outside = exitcode is not None and -exitcode in _OUTSIDE_STOPS
        if exitcode is None:
            cause = "reached the wall-clock backstop"
        elif exitcode == -signal.SIGXCPU:
            cause = "reached its CPU time limit"
        elif exitcode < 0:
            try:
                name = signal.Signals(-exitcode).name
            except ValueError:  # a real-time signal has no name
                name = f"signal {-exitcode}"
            cause = f"was killed by {name} (exit code {exitcode})"
        else:
            cause = f"exited with code {exitcode}"
        super().__init__(cause)


async def _readable_within(connection: Connection, timeout_seconds: float) -> bool:
    """Whether ``connection`` turns readable, with data or at end of file, within ``timeout_seconds``."""
    loop = asyncio.get_running_loop()
    readable = loop.create_future()
    loop.add_reader(connection.fileno(), lambda: readable.done() or readable.set_result(None))
    try:
        await asyncio.wait_for(readable, timeout_seconds)
        return True
    except TimeoutError:
        return False
    finally:
        loop.remove_reader(connection.fileno())


async def _wait_until_gone(process: BaseProcess) -> int:
    """Wait for ``process`` to exit, reap and close it, and return its exit code, even if the waiting task is
    cancelled.

    The caller holds a scorer slot for the child: a cancellation that ended this wait early would free the slot while
    the child still runs. Such a cancellation is raised again once the child is gone.
    """
    loop = asyncio.get_running_loop()
    exited = loop.create_future()
    # The sentinel turns readable when the child exits.
    loop.add_reader(process.sentinel, lambda: exited.done() or exited.set_result(None))
    cancellation: Optional[asyncio.CancelledError] = None
    try:
        while not exited.done():
            try:
                await asyncio.shield(exited)
            except asyncio.CancelledError as error:
                cancellation = error
    finally:
        loop.remove_reader(process.sentinel)
    process.join()  # the child has exited, so this only collects its exit status
    exitcode = process.exitcode
    process.close()
    if cancellation is not None:
        raise cancellation
    return exitcode


# Every scorer child is judged by its CPU limit, since on a busy host other children can leave it little CPU. Its
# wall-clock backstop is this many times the timeout, for a child that gets too little CPU: stuck, or starved. A
# child that needs its whole CPU limit, ceil(t) + 1 s at a timeout of t, still finishes before the backstop on
# (ceil(t) + 1) / 5t of a core: 0.22 at the default 10 s.
_WALL_BACKSTOP_FACTOR = 5


class ReasoningGymResourcesServerConfig(BaseResourcesServerConfig):
    # Bounds on the child process that scores an answer of the five parse_expr tasks once the guard accepts it, unless
    # the in-server rule takes it (_IN_PROCESS_TASKS). Every child may use this much CPU time, rounded up, plus 1 s
    # (Linux); a wall-clock backstop of five times this timeout stops a child that gets too little CPU to reach it. An
    # answer that needs more memory makes the scorer raise MemoryError, which these scorers score like an answer they
    # cannot parse. When a child gives no score, because it reached a limit or died, a fresh child scores the reference
    # answer: if that scores in full, the answer scores as no answer; otherwise the sample is masked. So masking needs
    # a reference that is missing or does not score in full within these limits (a stuck child, or one starved on an
    # oversubscribed host, reaches the backstop), or a child stopped from outside (SIGTERM, SIGHUP, SIGQUIT), which
    # masks at once. Finite: the children's CPU limit is derived from it.
    scorer_timeout_seconds: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    # Heap and private writable memory each scorer child may add to what it inherits (Linux only); the stack and
    # shared mappings do not count. None leaves it uncapped. Gold answers need under 32 MB, and a low cap ends an
    # answer that fills memory in about two seconds instead of at its CPU limit.
    scorer_memory_limit_mb: PositiveInt | None = 512
    # Scorer children one server process runs at once; further answers wait for a slot. With every slot busy, a
    # child gets about cores / slots of a core, counting every worker's slots. At the default timeout, a stream of
    # slow answers can reach the wall-clock backstop from about 4 slots per core, with a warning each, instead of the
    # CPU limit; about 3 per core or fewer avoids that, though a flood of slow answers then takes longer to clear.
    scorer_max_concurrency: PositiveInt = 32


class ReasoningGymVerifyRequest(BaseVerifyRequest):
    question: str
    answer: Optional[str]
    metadata: dict[str, Any]


class ReasoningGymVerifyResponse(BaseVerifyResponse):
    task_name: str
    score: float
    extracted_answer: Optional[str]


class ReasoningGymResourcesServer(SimpleResourcesServer):
    # Each verification scores the answer with its reasoning_gym task: there is no session state to export,
    # and a checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: ReasoningGymResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._scorer_slots = MeteredSemaphore(
            self.config.scorer_max_concurrency,
            component="resources_server",
            limit_name="scorer",
            server_name=self.config.name,
        )

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        return app

    async def verify(self, body: ReasoningGymVerifyRequest) -> ReasoningGymVerifyResponse:
        """Uses reasoning gym verifier"""
        model_answer = self._extract_answer_from_response(body.response)

        task_name = body.metadata.get("source_dataset")

        if not task_name:
            raise ValueError(f"No task name found in metadata: {body.metadata}")

        model_answer = _normalize_task_answer(task_name, model_answer)

        entry = {
            "question": body.question,
            "answer": body.answer,
            "metadata": body.metadata,
        }
        allowed_names = _PARSE_EXPR_ALLOWED_NAMES.get(task_name)
        if allowed_names is None:
            score = _score(task_name, model_answer, entry)
        elif not _is_arithmetic(model_answer, allowed_names):
            logger.debug("Scoring a %s answer that is not arithmetic as no answer", task_name)
            score = _score(task_name, None, entry)
        elif _scores_in_process(task_name, model_answer, entry):
            score = _score(task_name, model_answer, entry)
        else:
            try:
                score = await self._score_in_capped_child(task_name, model_answer, entry)
            except _NoScore as no_score:
                failure_reason = None
                if no_score.stopped_from_outside:
                    # The answer may well be correct, so there is nothing to check.
                    failure_reason = f"the answer's scorer child {no_score}, which an answer cannot cause"
                else:
                    # Whether the answer caused this: its child is gone and its slot free, so a fresh child with the
                    # same limits scores the reference answer, which is dataset data and skips the guard.
                    reference_failure = await self._reference_failure(task_name, body.answer, entry)
                    if reference_failure is not None:
                        failure_reason = f"the answer's scorer child {no_score}, and {reference_failure}"
                if failure_reason is not None:
                    # The server failed, not the model, so the sample is left out of scores rather than given the
                    # no-answer score.
                    logger.warning("Masking a %s sample: %s", task_name, failure_reason)
                    return ReasoningGymVerifyResponse(
                        **body.model_dump(),
                        reward=0.0,
                        task_name=task_name,
                        score=0.0,
                        extracted_answer=model_answer,
                        mask_sample=True,
                        failure_kind=VERIFIER_ERROR,
                        failure_reason=failure_reason,
                    )
                # The answer used up its child's limits or killed it, so it scores as no answer; the reference
                # answer itself keeps its full score. Only the CPU limit is routine. A child at the wall-clock backstop
                # got too little CPU or was stuck, so a correct answer may lose its score to a busy host; masking it
                # instead would let answers that load the host leave samples out, so it is a warning.
                score = 1.0 if model_answer == body.answer else _score(task_name, None, entry)
                logger.log(
                    logging.DEBUG if no_score.at_cpu_limit else logging.WARNING,
                    "A %s answer's scorer child %s, and the reference answer scores in full: the answer scores %s",
                    task_name,
                    no_score,
                    score,
                )

        return ReasoningGymVerifyResponse(
            **body.model_dump(),
            reward=score,
            task_name=task_name,
            score=score,
            extracted_answer=model_answer,
        )

    async def _reference_failure(
        self, task_name: str, reference: Optional[str], entry: dict[str, Any]
    ) -> Optional[str]:
        """Why ``reference`` does not score in full in a scorer child, or None if it does.

        The reference is not guarded: it is dataset data, like the integrand these scorers parse anyway, and the guard
        refuses reasoning_gym's own unevaluated ``Integral(...)`` references (8% of intermediate_integration rows).
        """
        if reference is None:
            return "there is no reference answer"
        try:
            score = await self._score_in_capped_child(task_name, reference, entry)
        except _NoScore as no_score:
            return f"the reference answer's scorer child {no_score}"
        return None if score == 1.0 else f"the reference answer scores {score}"

    async def _score_in_capped_child(self, task_name: str, answer: str, entry: dict[str, Any]) -> float:
        """The score of ``answer`` from a child process bounded in CPU time and memory.

        A child may use ``scorer_timeout_seconds`` of CPU time, rounded up, plus one second. The server waits for it up
        to ``_WALL_BACKSTOP_FACTOR`` times the timeout on the wall clock, a backstop for a child that gets too little
        CPU to reach that limit.

        At most ``scorer_max_concurrency`` children run at once. Each child is one ``verify`` operation in the
        resources operation metrics, labeled ``timeout`` or ``crashed`` when it gives no score. An answer without a
        score adds one more, for its reference answer, unless the row has none or the child was stopped from outside.

        Raises:
            _NoScore: When the child reached a limit, or exited without a score.
        """
        async with resources_operation(self._scorer_slots, operation="verify", executor="subprocess") as operation:
            # Fork, as math_with_judge does: the child starts with the scorers already imported and can be killed
            # without harming this server. A child forked while another thread of this server held a lock can wait
            # on that lock forever; the backstop bounds that case.
            context = mp.get_context("fork")
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(
                target=_score_in_child,
                args=(
                    task_name,
                    answer,
                    entry,
                    self.config.scorer_memory_limit_mb,
                    math.ceil(self.config.scorer_timeout_seconds) + 1,
                    writer,
                ),
                daemon=True,
            )
            try:
                process.start()
            except OSError:
                # Out of processes or memory: the request fails with HTTP 500 rather than score the answer.
                logger.warning("Could not start a scorer child process for a %s answer", task_name, exc_info=True)
                reader.close()
                writer.close()
                raise
            writer.close()
            try:
                # The pipe turns readable when the child sends its score, or exits without one.
                if not await _readable_within(reader, _WALL_BACKSTOP_FACTOR * self.config.scorer_timeout_seconds):
                    operation.outcome = "timeout"
                    raise _NoScore(None)
                try:
                    return reader.recv()
                except EOFError:
                    pass  # the child has exited without a score; its exit code says why
            finally:
                # Kill before closing the pipe, so that a child that has just finished cannot fail on a closed pipe.
                process.kill()
                reader.close()
                exitcode = await _wait_until_gone(process)
            no_score = _NoScore(exitcode)
            operation.outcome = "timeout" if no_score.timed_out else "crashed"
            raise no_score

    def _extract_answer_from_response(self, response) -> str:
        """The answer the agent ended on: <answer> tags, else the last \\boxed{...}, else the last message.

        Multi-message agents (DeepAgents through nemo_fabric_agent, Hermes tool loops) emit their planning narration
        as earlier assistant messages, so neither the joined trajectory nor the first delimiter found in it is the
        answer. ``extract_answer`` already keeps the last <answer> match; the \\boxed{} fallback keeps the last
        balanced box and strips LaTeX text markup, and the no-delimiter fallback scores the last non-empty message, with
        all of that message's content parts.
        """
        # One entry per assistant message: a message's output_text parts are fragments of one reply, so they are
        # joined as before; separate messages are joined with a newline so the last word of one never fuses with
        # the first word of the next.
        messages: list[str] = []
        for output_item in response.output:
            if output_item.type != "message":
                continue

            if isinstance(output_item.content, str):
                messages.append(output_item.content)
            else:
                messages.append(
                    "".join(
                        content_item.text for content_item in output_item.content if content_item.type == "output_text"
                    )
                )

        full_text = "\n".join(messages)

        # Try <answer> tags first (reasoning gym default); the helper returns the LAST match.
        extracted = extract_answer(full_text, tag_name="answer")
        if extracted is not None:
            return extracted

        # Try \boxed{} if <answer> tags fail: twelve *_reasoning_gym environments tell the model it may answer in
        # \boxed{...}, so this is a documented answer format, not only a fallback for small models that ignore the
        # tags (deepseek-distill-qwen-1.5b did). Last complete box wins, like the <answer> path.
        boxed = _last_boxed_content(full_text)
        if boxed is not None:
            return _normalize_latex_text(boxed)

        # No delimiter: score the last non-empty assistant message (all of its content parts), not the whole trajectory.
        for text in reversed(messages):
            if text.strip():
                return text.strip()
        return ""


def _normalize_task_answer(task_name: str, answer: str) -> str:
    # Keep normalization local to the task's answer grammar: text and symbolic tasks may use these literally.
    match task_name:
        case "prime_factorization":
            candidate = answer.replace(r"\times", "×").replace(r"\cdot", "×")
            return candidate if re.fullmatch(r"\s*\d+(?:\s*×\s*\d+)*\s*", candidate) else answer
        case "coin_flip":
            fraction = re.fullmatch(
                r"\s*\\(?:frac|dfrac|tfrac)\{(-?\d+)\}\{(\d+)\}"
                r"(?:\s*\\approx\s*([+-]?\d+(?:\.\d+)?))?\s*",
                answer,
            )
            if fraction is None or int(fraction[2]) == 0:
                return answer
            value = Fraction(int(fraction[1]), int(fraction[2]))
            # Do not silently discard a contradictory second answer.
            if fraction[3] is not None and abs(value - Fraction(fraction[3])) > Fraction(1, 1_000_000):
                return answer
            return str(value)
        case "pool_matrix":
            matrix = re.fullmatch(
                r"\s*\\begin\{(matrix|pmatrix|bmatrix|array)\}(?:\{[clr]+\})?"
                r"(.*?)\\end\{\1\}\s*",
                answer,
                flags=re.DOTALL,
            )
            if matrix is None:
                return answer
            rows = matrix[2].strip().split(r"\\")
            if rows and not rows[-1].strip():
                rows.pop()
            cells = [[cell.strip() for cell in row.split("&")] for row in rows]
            if not cells or any(
                len(row) != len(cells[0]) or any(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cell) is None for cell in row)
                for row in cells
            ):
                return answer
            return "\n".join(" ".join(row) for row in cells)
        case _:
            return answer


_BOXED_MARKER = "\\boxed{"
# LaTeX text wrappers a model puts around a boxed answer; unwrapped, not scored as part of the answer.
_LATEX_TEXT_WRAPPER = re.compile(r"\\(?:text|textbf|textit|textrm|mathrm|mbox)\s*\{")


def _matching_brace(text: str, start: int) -> Optional[int]:
    """Index of the ``}`` that closes the ``{`` at ``start``, or None when braces are unbalanced."""
    depth = 0
    for index in range(start, len(text)):
        ch = text[index]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _last_boxed_content(text: str) -> Optional[str]:
    """Everything inside the last complete ``\\boxed{...}``, counting braces so ``\\boxed{\\text{x}}`` is whole."""
    start = text.rfind(_BOXED_MARKER)
    while start != -1:
        end = _matching_brace(text, start + len(_BOXED_MARKER) - 1)
        if end is not None:
            return text[start + len(_BOXED_MARKER) : end]
        # An unterminated box: try the previous one.
        start = text.rfind(_BOXED_MARKER, 0, start)
    return None


def _normalize_latex_text(answer: str) -> str:
    """Turn LaTeX text markup inside a box back into plain text: ``\\ `` spaces, ``\\text{...}`` wrappers, ``$``.

    The answer's own whitespace is kept: a common indent is removed (a box written as an indented block, also when
    a ``\\text{}`` or ``$`` wrapper sits around or inside it) and each line is right-stripped, but line breaks and
    runs of spaces within a line stay, because they are part of the oracle in grid tasks (``rotate_matrix``,
    ``futoshiki``), ``emoji_mystery`` sentences and ``codeio`` strings.
    """
    text = re.sub(r"^\s*\$+|\$+\s*$", "", answer)
    # Unwrap \text{...}-style wrappers wherever they appear, innermost last, so nested wrappers all go.
    while True:
        match = _LATEX_TEXT_WRAPPER.search(text)
        if match is None:
            break
        end = _matching_brace(text, match.end() - 1)
        if end is None:
            break
        text = text[: match.start()] + text[match.end() : end] + text[end + 1 :]
    # Dedent only now: a wrapper or $ around an indented block sits at column 0 itself, so a dedent before the
    # unwrapping would see no common indent to remove.
    text = textwrap.dedent(text).strip()
    # A thin space between digits is a thousands separator (1\,000); elsewhere \, is a space, like \  and \;.
    text = re.sub(r"(?<=\d)\\,(?=\d)", "", text)
    text = text.replace("\\ ", " ").replace("\\,", " ").replace("\\;", " ").replace("\\!", "")
    # A tilde between words is LaTeX's non-breaking space; leave other tildes (operators) alone.
    text = re.sub(r"(?<=\w)~(?=\w)", " ", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


if __name__ == "__main__":
    ReasoningGymResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = ReasoningGymResourcesServer.run_webserver()  # noqa: F401
