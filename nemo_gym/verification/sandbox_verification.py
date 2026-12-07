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

"""Run a verifier's grading harness in a sandbox: a fresh, single-use one, or one the caller holds.

A resources server uploads its runner and harness files with a JSON request; inside the
sandbox ``sandbox_runner.py request.json result.json`` grades the submission and writes a
result file, which is downloaded and parsed. :func:`run_verification_sandbox` starts a sandbox for the one grade and
stops it after; :func:`run_verification_in_sandbox` grades in a sandbox the caller already holds, such as one
an Environment Server lends ``/verify``, and leaves it running for its owner to stop. Only the
provider-neutral sandbox API is used, so any provider works.

Submission failures (wrong answer, timeout, crash) are the harness's to report in the
result. A failure of the sandbox or the runner raises ``SandboxVerificationError`` with a
``failure_kind`` so the caller can mask the sample instead of scoring it zero.
"""

import json
import logging
import shlex
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, TypeVar

from pydantic import BaseModel, Field, field_validator

from nemo_gym.core.failure_kinds import PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers import SandboxProvider, SandboxResources, SandboxSpec
from nemo_gym.sandbox.utils import cpu_cap_env, read_text, upload_text


LOG = logging.getLogger(__name__)

RUNNER_FILE = "sandbox_runner.py"
# Server-side backstop for a sandbox whose stop() never reaches the provider.
_TTL_MARGIN_S = 300
_LOG_TAIL_BYTES = 2000

T = TypeVar("T")


class SandboxVerificationConfig(BaseModel):
    """Sandbox settings for grading one submission per sandbox."""

    image: str | None = None
    # Interpreter inside the image that runs the runner.
    python: str = "python3"
    resources: SandboxResources = Field(default_factory=SandboxResources)
    ready_timeout_s: float = 600
    env: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)
    provider_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("resources", mode="before")
    @classmethod
    def _parse_resources(cls, value: object) -> object:
        # from_mapping rejects unknown keys, so a typo fails at startup instead of being ignored.
        return SandboxResources.from_mapping(value) if isinstance(value, Mapping) else value


class SandboxVerificationError(Exception):
    """The sandbox or runner failed, so the sample has no valid reward."""

    def __init__(
        self, failure_kind: str, message: str, *, return_code: int | None = None, error_type: str | None = None
    ) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind
        self.return_code = return_code
        self.error_type = error_type


async def run_verification_sandbox(
    *,
    provider: Mapping[str, Any] | SandboxProvider,
    config: SandboxVerificationConfig,
    files: Mapping[str, str],
    request: Mapping[str, Any],
    exec_timeout_s: float,
    parse_result: Callable[[str], T],
    metadata: Mapping[str, str],
    work_dir: str,
) -> T:
    """Grade one submission in a fresh sandbox and return the parsed result.

    Args:
        provider: Provider instance or provider config mapping.
        config: Image, resources and provider settings.
        files: Text files to upload, keyed by path relative to ``work_dir``. Must include
            ``sandbox_runner.py``, which is run as ``sandbox_runner.py request.json result.json``.
        request: JSON-serializable request written to ``request.json``. It stays in the runner's
            working directory, so anything the runner launches can read it: keep expected outputs
            out of it or delete it before running the submission.
        exec_timeout_s: Deadline for the runner.
        parse_result: Parses and validates the text of ``result.json``. Any exception it raises
            is reported as a ``verifier_error``.
        metadata: Sandbox metadata; ``config.metadata`` entries win on conflicts.
        work_dir: Absolute directory in the sandbox; each call uses its own subdirectory of it for
            the uploaded files and the result.

    Raises:
        SandboxVerificationError: ``provider_unavailable`` if the sandbox could not start,
            ``verifier_error`` if the runner failed or its result is invalid.
    """
    if RUNNER_FILE not in files:
        raise ValueError(f"files must include {RUNNER_FILE}")
    work_dir = _call_dir(work_dir)
    spec = SandboxSpec(
        image=config.image,
        ttl_s=config.ready_timeout_s + exec_timeout_s + _TTL_MARGIN_S,
        ready_timeout_s=config.ready_timeout_s,
        env=cpu_cap_env(config.resources.cpu) | config.env,
        files=_uploads(work_dir, files, request),
        metadata={**metadata, **config.metadata},
        resources=config.resources,
        provider_options=config.provider_options,
    )

    sandbox = AsyncSandbox(provider)
    try:
        try:
            # Covers allocation, readiness and the file upload.
            await sandbox.start(spec)
        except ImportError:
            # A missing provider SDK is a deployment error, not an outage; masking it would drop every sample.
            raise
        except Exception as e:
            raise SandboxVerificationError(PROVIDER_UNAVAILABLE, f"sandbox start failed: {e!r}") from e
        return await _grade(
            sandbox,
            work_dir=work_dir,
            python=config.python,
            env=None,
            exec_timeout_s=exec_timeout_s,
            parse_result=parse_result,
        )
    finally:
        try:
            await sandbox.stop()
        except Exception:
            LOG.warning("Failed to stop verification sandbox", exc_info=True)


async def run_verification_in_sandbox(
    sandbox: AsyncSandbox,
    *,
    files: Mapping[str, str],
    request: Mapping[str, Any],
    exec_timeout_s: float,
    parse_result: Callable[[str], T],
    work_dir: str,
    python: str = "python3",
    env: Mapping[str, str] | None = None,
    isolated_python: bool = False,
    clean_work_dir: bool = False,
    test_sh: str | None = None,
) -> T:
    """Grade one submission in a sandbox the caller already holds, and return the parsed result.

    The same runner contract as :func:`run_verification_sandbox`, for a sandbox someone else started, such as one
    an Environment Server lends ``/verify``. The files are uploaded into a fresh subdirectory of
    ``work_dir`` and the runner runs there; the sandbox is left running, since its owner stops it.

    The grade is only as trustworthy as the sandbox: ``python`` resolves there, and the result file is read back after
    the runner exits. Use it where nothing untrusted ran before the grade, such as an agent that ran no model-written
    code; a sandbox where a tool already ran model code can leave a process behind that forges the result.

    Args:
        sandbox: A started or borrowed sandbox.
        files: As for :func:`run_verification_sandbox`.
        request: As for :func:`run_verification_sandbox`.
        exec_timeout_s: Deadline for the runner.
        parse_result: As for :func:`run_verification_sandbox`.
        work_dir: Absolute directory in the sandbox; each call uses its own subdirectory of it.
        python: Interpreter inside the sandbox that runs the runner.
        env: Environment for the runner, on top of the sandbox's own.
        isolated_python: Start Python with -I to ignore user packages and Python environment overrides.
        clean_work_dir: Remove the per-call files before returning the sandbox to its owner.
        test_sh: Optional trusted shell entrypoint, staged as test.sh and passed the configured Python interpreter.

    Raises:
        SandboxVerificationError: ``provider_unavailable`` if the files could not be uploaded, ``verifier_error`` if
            the runner failed or its result is invalid.
    """
    if RUNNER_FILE not in files:
        raise ValueError(f"files must include {RUNNER_FILE}")
    if test_sh is not None:
        files = {**files, "test.sh": test_sh}
    work_dir = _call_dir(work_dir)
    async with _request_directory(sandbox, work_dir, clean=clean_work_dir):
        try:
            prepared = await sandbox.exec(f"mkdir -p {shlex.quote(work_dir)}", cwd="/", timeout_s=60)
            if prepared.error_type or prepared.return_code != 0:
                raise RuntimeError(
                    f"mkdir failed (exit={prepared.return_code}, error_type={prepared.error_type}): "
                    f"{(prepared.stderr or '')[-_LOG_TAIL_BYTES:]}"
                )
            for path, text in _uploads(work_dir, files, request).items():
                await upload_text(sandbox, path=path, text=text)
        except ImportError:
            # A missing provider SDK is a deployment error, not an outage, as in run_verification_sandbox.
            raise
        except Exception as e:
            raise SandboxVerificationError(PROVIDER_UNAVAILABLE, f"sandbox upload failed: {e!r}") from e
        return await _grade(
            sandbox,
            work_dir=work_dir,
            python=python,
            isolated_python=isolated_python,
            use_test_sh=test_sh is not None,
            env=dict(env) if env else None,
            exec_timeout_s=exec_timeout_s,
            parse_result=parse_result,
        )


@asynccontextmanager
async def _request_directory(sandbox: AsyncSandbox, directory: str, *, clean: bool) -> AsyncIterator[None]:
    completed = False
    try:
        yield
        completed = True
    finally:
        if clean:
            try:
                removed = await sandbox.exec(f"rm -rf -- {shlex.quote(directory)}", cwd="/", timeout_s=30)
                if removed.error_type or removed.return_code != 0:
                    raise RuntimeError(removed.error_type or removed.stderr)
            except Exception as error:
                # An owner must discard a lease whose previous request files might still exist.
                if completed:
                    raise SandboxVerificationError(
                        PROVIDER_UNAVAILABLE, f"verifier cleanup failed: {error}"
                    ) from error
                LOG.warning("Could not clean the verifier directory after a failed grade", exc_info=True)


def _call_dir(work_dir: str) -> str:
    # One directory per call: providers that share /tmp between sandboxes (local, and Apptainer, which binds the
    # host /tmp by default) would otherwise let concurrent verifications overwrite each other's files.
    return f"{work_dir.rstrip('/')}/{uuid.uuid4().hex}"


def _uploads(work_dir: str, files: Mapping[str, str], request: Mapping[str, Any]) -> dict[str, str]:
    uploads = {f"{work_dir}/{name}": content for name, content in files.items()}
    uploads[f"{work_dir}/request.json"] = json.dumps(request)
    return uploads


async def _grade(
    sandbox: AsyncSandbox,
    *,
    work_dir: str,
    python: str,
    env: dict[str, str] | None,
    exec_timeout_s: float,
    parse_result: Callable[[str], T],
    isolated_python: bool = False,
    use_test_sh: bool = False,
) -> T:
    """Run the uploaded runner in ``work_dir`` and parse its result; the caller stops the sandbox, if it owns it."""
    try:
        # A submission may share the runner's stdout, so all output stays in the sandbox.
        if use_test_sh:
            runner = f"bash test.sh {shlex.quote(python)}"
        else:
            interpreter = shlex.quote(python) + (" -I" if isolated_python else "")
            runner = f"{interpreter} {RUNNER_FILE} request.json result.json"
        command = f"cd {shlex.quote(work_dir)} && {runner} > runner.log 2>&1"
        try:
            execution = await sandbox.exec(command, timeout_s=exec_timeout_s, env=env)
        except (ConnectionError, TimeoutError) as error:
            raise SandboxVerificationError(
                VERIFIER_ERROR, f"sandbox connection failed: {error!r}", error_type=type(error).__name__
            ) from error
        # Providers report a timeout either as error_type or as exit code 124; both are nonzero here.
        if execution.error_type or execution.return_code != 0:
            raise SandboxVerificationError(
                VERIFIER_ERROR,
                f"runner failed (exit={execution.return_code}, error_type={execution.error_type}): "
                f"{(execution.stderr or '')[-_LOG_TAIL_BYTES:]}{await _runner_log_tail(sandbox, work_dir)}",
                return_code=execution.return_code,
                error_type=execution.error_type,
            )

        return parse_result(await read_text(sandbox, path=f"{work_dir}/result.json"))
    except (SandboxVerificationError, ImportError):
        raise
    except Exception as e:
        # Request boundary: any other sandbox or result failure invalidates only this sample.
        raise SandboxVerificationError(VERIFIER_ERROR, f"sandbox verification failed: {e!r}") from e


async def _runner_log_tail(sandbox: AsyncSandbox, work_dir: str) -> str:
    try:
        tail = await sandbox.exec(f"tail -c {_LOG_TAIL_BYTES} {shlex.quote(work_dir)}/runner.log", timeout_s=30)
    except Exception:
        return ""
    return f"\nrunner.log tail:\n{tail.stdout}" if tail.stdout else ""
