# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a benchmark's trusted grade(request) in a borrowed or server-owned offline sandbox."""

import asyncio
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar, Literal

from nemo_gym.agents.utils.sandbox_python import (
    SandboxPythonRuntime,
    SandboxRuntimeInstallError,
    probe_sandbox_platform,
)
from nemo_gym.config import ConfigError, get_global_config_dict
from nemo_gym.core.failure_kinds import PROVIDER_REQUEST_FAILED, PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, get_provider_class, resolve_provider_config
from nemo_gym.server_runtime.attempt_sandbox import VerifierSandboxConfig
from nemo_gym.server_runtime.owned_sandboxes import OwnedSandboxes, is_sandbox_config_error
from nemo_gym.server_runtime.sandbox_borrow import borrow
from nemo_gym.verification.sandbox_verification import (
    RUNNER_FILE,
    SandboxVerificationError,
    run_verification_in_sandbox,
)
from nemo_gym.verification.verifier_sandbox_pool import VerifierSandboxPool


LOG = logging.getLogger(__name__)
_PERSISTENT_FAILURE_SECONDS = 300.0
_WORKER = Path(__file__).with_name("_python_verifier_worker.py")


class VerifierSetupError(ValueError):
    """The configured image or provider cannot run this verifier, even on retry."""


class VerifierRuntimeBuildError(RuntimeError):
    """The server could not prepare the pinned runtime for upload."""


class PythonGraderError(Exception):
    """The grader child timed out, crashed, or reported an error while grading a request."""

    def __init__(self, outcome: Literal["timeout", "crashed", "error"], message: str) -> None:
        super().__init__(message)
        self.outcome = outcome


def _grade_value(outcome: object) -> dict[str, Any]:
    if isinstance(outcome, dict):
        match outcome.get("outcome"):
            case "checked" if isinstance(outcome.get("value"), dict):
                return outcome["value"]
            case "timeout":
                raise PythonGraderError("timeout", "the grader exceeded its time limit")
            case "crashed":
                raise PythonGraderError("crashed", "the grader child exited without a result")
            case "error" if isinstance(outcome.get("error"), str):
                raise PythonGraderError("error", outcome["error"])
    raise ValueError("invalid Python verifier outcome")


def _borrow_config_error(reference: str, error: Exception) -> bool:
    if isinstance(error, (ImportError, ConfigError)):
        return True
    if not isinstance(error, (TypeError, ValueError)):
        return False
    try:
        ((name, _),) = resolve_provider_config(reference, get_global_config_dict()).items()
        get_provider_class(name)
    except (ImportError, TypeError, ValueError):
        return True
    return False


async def _disconnect(sandbox: AsyncSandbox) -> None:
    try:
        await sandbox.disconnect()
    except Exception:
        LOG.warning("Could not disconnect from a borrowed verifier sandbox", exc_info=True)


@dataclass
class PythonVerifier:
    """One Resources Server's Python grader and replay pool. The grader file must export grade(request)."""

    DEFAULT_MAX_USES: ClassVar[int] = 16

    grader: Path
    runtime: SandboxPythonRuntime
    preload: tuple[str, ...] = ()
    test_script: Path | None = field(default=None, kw_only=True)
    _failures: int = field(default=0, init=False)
    _first_failure: float = field(default=0, init=False)
    _last_failure: float | None = field(default=None, init=False)
    _pool: VerifierSandboxPool = field(default_factory=VerifierSandboxPool, init=False)

    def close(self) -> None:
        """Prevent new checkouts before the server sweeps its owned sandboxes."""
        self._pool.close()

    @contextmanager
    def _track_outages(self, burst_limit: int) -> Iterator[None]:
        try:
            yield
        except SandboxVerificationError as error:
            now = monotonic()
            if self._last_failure is None or now - self._last_failure > _PERSISTENT_FAILURE_SECONDS:
                self._failures, self._first_failure = 0, now
            self._last_failure = now
            self._failures += 1
            elapsed = now - self._first_failure
            if self._failures > burst_limit and elapsed >= _PERSISTENT_FAILURE_SECONDS:
                raise VerifierSetupError(
                    f"{self._failures} checks in a row over {elapsed:.0f} s could not run; the last: {error}"
                ) from error
            raise
        except PythonGraderError:
            # The sandbox reached the grader, even if the submitted request failed.
            self._last_failure = None
            raise
        else:
            self._last_failure = None

    async def run(
        self,
        request: Mapping[str, object],
        *,
        access: SandboxAccess | None = None,
        validate_result: Callable[[dict[str, Any]], None] | None = None,
        timeout_s: float = 10,
        memory_limit_mb: int | None = None,
        install_timeout_s: float = 900,
        failure_burst_limit: int = 1,
        own_sandbox: VerifierSandboxConfig | None = None,
        owner_for: Callable[[], OwnedSandboxes] | None = None,
        image: str | None = None,
        work_dir: str = "/workspace",
        max_uses: int = DEFAULT_MAX_USES,
    ) -> dict[str, Any]:
        """Grade in a loan, or check out an owned sandbox for a direct/replayed request.

        Returns the JSON object from grade(request). PythonGraderError identifies a timeout, crash, or grader error.
        An optional validate_result may reject malformed benchmark output before an owned sandbox is reused.
        For replay, pass the server's owner enforcing no_network and its verifier config. Compatible owned
        sandboxes are reused up to max_uses times. The lender controls reuse of a borrowed sandbox.
        A persistent outage exceeding failure_burst_limit becomes a VerifierSetupError.
        """
        async with AsyncExitStack() as cleanup:
            cleanup.enter_context(self._track_outages(failure_burst_limit))
            use = None
            if access is not None:
                try:
                    sandbox = await borrow(access)
                except Exception as error:
                    if _borrow_config_error(access.connection.provider_config_ref, error):
                        raise VerifierSetupError(f"Cannot borrow the sandbox lent to /verify: {error}") from error
                    raise SandboxVerificationError(
                        PROVIDER_UNAVAILABLE, f"borrowing the verifier failed: {error}"
                    ) from error
                cleanup.push_async_callback(_disconnect, sandbox)
            else:
                if own_sandbox is None or owner_for is None:
                    raise VerifierSetupError(
                        "Verification requires a borrowed sandbox or an owned verifier configuration"
                    )
                try:
                    owner = owner_for()
                    spec = owner.spec(
                        own_sandbox, image=own_sandbox.image or image, workdir=own_sandbox.workdir or work_dir
                    )
                    use = await cleanup.enter_async_context(self._pool.checkout(owner, spec, max_uses=max_uses))
                except Exception as error:
                    if is_sandbox_config_error(error):
                        raise VerifierSetupError(f"Cannot start a verifier sandbox: {error}") from error
                    raise SandboxVerificationError(
                        PROVIDER_UNAVAILABLE, f"starting the verifier failed: {error}"
                    ) from error
                sandbox = use.sandbox

            await self._prepare_runtime(sandbox, install_timeout_s)
            try:
                outcome = await run_verification_in_sandbox(
                    sandbox,
                    files={RUNNER_FILE: _WORKER.read_text(), "grading.py": self.grader.read_text()},
                    request={
                        "request": dict(request),
                        "timeout_s": timeout_s,
                        "memory_limit_mb": memory_limit_mb,
                        "preload": self.preload,
                    },
                    python=self.runtime.python,
                    isolated_python=True,
                    test_sh=self.test_script.read_text() if self.test_script is not None else None,
                    clean_work_dir=True,
                    work_dir=f"{self.runtime.directory}/checks",
                    exec_timeout_s=timeout_s + 60,
                    parse_result=json.loads,
                )
            except SandboxVerificationError as error:
                if error.error_type or error.failure_kind == PROVIDER_UNAVAILABLE:
                    raise SandboxVerificationError(PROVIDER_REQUEST_FAILED, str(error)) from error
                if error.return_code in (126, 127):
                    raise VerifierSetupError(f"The verifier image cannot run the check's runtime: {error}") from error
                raise
            try:
                result = _grade_value(outcome)
                if validate_result is not None:
                    validate_result(result)
            except (KeyError, TypeError, ValueError) as error:
                raise SandboxVerificationError(VERIFIER_ERROR, f"invalid Python verifier result: {error}") from error
            if use is not None:
                use.reusable = True
            return result

    async def _prepare_runtime(self, sandbox: AsyncSandbox, timeout_s: float) -> None:
        try:
            if await self.runtime.is_installed(sandbox):
                return
            platform = await probe_sandbox_platform(sandbox)
            try:
                async with asyncio.timeout(timeout_s):
                    await self.runtime.archives(platform)
            except SandboxRuntimeInstallError:
                raise
            except (RuntimeError, TimeoutError) as error:
                raise VerifierRuntimeBuildError(
                    f"building the verifier runtime on this host failed: {error}"
                ) from error
            await self.runtime.install(sandbox, timeout_s=timeout_s, platform=platform)
        except VerifierRuntimeBuildError:
            raise
        except SandboxRuntimeInstallError as error:
            if error.error_type is None and (error.return_code is None or 0 <= error.return_code < 128):
                raise VerifierSetupError(f"The verifier image cannot run the check's runtime: {error}") from error
            raise SandboxVerificationError(
                PROVIDER_REQUEST_FAILED, f"installing the runtime failed: {error}"
            ) from error
        except Exception as error:
            raise SandboxVerificationError(
                PROVIDER_REQUEST_FAILED, f"preparing the runtime failed: {error}"
            ) from error
