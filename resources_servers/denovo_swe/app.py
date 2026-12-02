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
"""Resources server for AweAI-Team/DeNovoSWE.

A "document-to-repository" benchmark: each image ships the original package source at
``base_commit`` plus a ``document`` (a written spec/README). The agent must regenerate the
package from scratch given only the document -- so unlike every other SWE resources server here,
``seed_session`` wipes the pre-existing source (``_denovoswe_clean.sh``) and re-injects the
document as ``README.md`` BEFORE the agent starts, and there is no golden ``patch`` to apply for
golden-patch validation: the image's pre-existing source IS the golden answer.

Verification: wipe again (fresh sandbox, non-golden only) + re-inject the document to match the
baseline the agent's patch was diffed against, apply the candidate patch, lay the canonical test
suite from ``test_patch``, reinstall the package, and grade via
``responses_api_agents/swe_agents/_denovoswe_eval.py`` (a verbatim local copy of the
already-validated per-file pytest evaluator -- see ``verification.py``).

Set ``is_verifying_golden_patch: true`` to grade the image's own pre-existing source instead of an
agent's, the dataset-health check: a row whose golden source does not resolve is a broken row.
"""

import shlex
import sys
from pathlib import Path
from time import time
from traceback import format_exc
from typing import Any

from fastapi import Request
from pydantic import BaseModel, ConfigDict

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import get_global_config_dict
from nemo_gym.core import SESSION_LOST, VERIFIER_ERROR, FailureBoundary, observe_scored_despite_failure
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxResources,
    SandboxSpec,
    cpu_cap_env,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.denovo_swe.verification import (
    DOCUMENT_PATH,
    VerificationInputs,
    VerificationResult,
    drop_patch_sections,
    run_verification,
    seed_prep_failures,
    seed_prep_script,
    verification_files,
)
from resources_servers.swebench.anti_cheat import apply_anti_cheat_setup


class DeNovoSWEResourcesServerConfig(BaseResourcesServerConfig):
    is_verifying_golden_patch: bool = False
    evaluation_timeout: int | None = 1800
    # A verdict-less run is retried on a fresh sandbox: an image pull or a flaky provider start
    # is not evidence about the patch.
    inconclusive_verification_retries: int = 1
    apply_anti_cheating: bool = True
    sandbox_provider: str
    sandbox_config: dict[str, Any]


class DeNovoSWEInstanceRequest(BaseModel):
    """One row of AweAI-Team/DeNovoSWE."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    repo: str = ""
    github_url: str = ""
    language: str = "python"
    workdir: str
    image_ref: str
    base_commit: str
    patch: str = ""
    test_patch: str = ""
    document: str = ""
    problem_statement: str = ""
    pypi_name: str = ""
    import_names: list[str] = []
    passed_ptp: list[str] = []
    failed_ptp: list[str] = []
    test_binary_archive_b64: str = ""
    expected_coverage_percent: float = 0.0


class DeNovoSWESeedSessionRequest(DeNovoSWEInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class DeNovoSWESeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str


class DeNovoSWEVerifyRequest(DeNovoSWEInstanceRequest, BaseVerifyRequest):
    pass


class DeNovoSWEVerifyResponse(BaseVerifyResponse):
    evaluation_completed: bool
    resolved: bool
    patch_applied: bool
    instance_id: str
    language: str
    test_results: dict[str, Any] | None
    test_output: str
    error: str | None
    eval_sandbox_start_time_taken: float
    patch_verification_time_taken: float


class AgentRepositoryError(RuntimeError):
    """Git failed in the agent's checkout, which the agent controls: its result, not a sandbox failure."""


class DeNovoSWEResourcesServer(SimpleResourcesServer):
    config: DeNovoSWEResourcesServerConfig

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._session_id_to_sandbox: dict[str, AsyncSandbox] = {}
        self._session_id_to_pristine_untracked: dict[str, frozenset[str]] = {}
        self._session_id_to_base_commit: dict[str, str] = {}

    def _inputs(self, body: DeNovoSWEInstanceRequest, patch: str) -> VerificationInputs:
        return VerificationInputs(
            instance_id=body.instance_id,
            workdir=body.workdir,
            base_commit=body.base_commit,
            patch=patch,
            test_patch=body.test_patch,
            document=body.document or body.problem_statement,
            pypi_name=body.pypi_name,
            passed_ptp=list(body.passed_ptp),
            failed_ptp=list(body.failed_ptp),
            test_binary_archive_b64=body.test_binary_archive_b64,
            expected_coverage_percent=body.expected_coverage_percent,
        )

    async def _create_sandbox(
        self, body: DeNovoSWEInstanceRequest, files: dict[str, str] | None = None
    ) -> AsyncSandbox:
        global_config_dict = get_global_config_dict()
        provider_config = resolve_provider_config(self.config.sandbox_provider, global_config_dict)
        provider_metadata = resolve_provider_metadata(self.config.sandbox_provider, global_config_dict)

        sandbox_resources = SandboxResources.from_mapping(self.config.sandbox_config.get("resources", {}))
        env = dict(self.config.sandbox_config.get("env", {}))
        if self.config.sandbox_config.get("derive_cpu_env", True):
            env = cpu_cap_env(sandbox_resources.cpu) | env

        spec = SandboxSpec(
            # The row names its own image; there is no repository template to apply.
            image=body.image_ref,
            ttl_s=self.config.sandbox_config.get("ttl_s"),
            ready_timeout_s=self.config.sandbox_config.get("ready_timeout_s"),
            workdir=body.workdir,
            env=env,
            files=files or {},
            metadata=provider_metadata
            | self.config.sandbox_config.get("metadata", {})
            | {
                "nemo_gym_agent": self.config.name,
                "instance_id": body.instance_id[:63],
            },
            resources=sandbox_resources,
            provider_options=self.config.sandbox_config.get("provider_options", {}),
        )
        sandbox = AsyncSandbox(provider_config)
        await sandbox.start(spec)
        return sandbox

    async def _stop_sandbox(self, sandbox: AsyncSandbox | None) -> None:
        if sandbox is None:
            return
        try:
            await sandbox.stop()
        except Exception:
            print("Failed to stop DeNovoSWE sandbox", format_exc(), file=sys.stderr)

    async def _ensure_git_repo(self, sandbox: AsyncSandbox, workdir: str) -> None:
        """Some images ship with no git history at all. Init one fresh, but only when missing, so
        ``seed_session`` always has a real base commit to diff the agent's changes against without
        disturbing the git history everywhere else.
        """
        precheck = await sandbox.exec(f"git -C {shlex.quote(workdir)} rev-parse --git-dir")
        if precheck.return_code == 0:
            return
        result = await sandbox.exec(
            f"cd {shlex.quote(workdir)} && git init -q "
            f"&& git config user.email nemo-gym@nvidia.com && git config user.name nemo-gym "
            f"&& git add -A && git commit -q -m 'nemo_gym: initial snapshot' --allow-empty"
        )
        if result.return_code != 0:
            print(f"Failed to init git repo at {workdir}: {result.stdout}\n{result.stderr}", file=sys.stderr)
            # Seeding goes on, as before, without a base commit to diff against; record it.
            observe_scored_despite_failure(
                boundary=FailureBoundary.RESOURCES_SERVER,
                failure_kind=VERIFIER_ERROR,
                failure_reason=f"git init failed at {workdir} while seeding: {result.stderr or result.stdout}",
                stage="seed",
            )

    async def _pristine_untracked_files(self, sandbox: AsyncSandbox, workdir: str) -> frozenset[str]:
        """List of files ``workdir`` holds untracked before the agent touches it."""
        try:
            result = await sandbox.exec(f"git -C {shlex.quote(workdir)} ls-files --others --exclude-standard")
            if result.return_code != 0:
                print(f"Failed to list pristine untracked files: {result.stderr}", file=sys.stderr)
                # Seeding goes on with an empty list, as before, so the patch will not drop files that were already
                # untracked; the failed listing is recorded.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.RESOURCES_SERVER,
                    failure_kind=VERIFIER_ERROR,
                    failure_reason=f"Listing the untracked files failed while seeding: {result.stderr or result.error_type}",
                    stage="seed",
                )
                return frozenset()
            return frozenset(line.strip() for line in (result.stdout or "").splitlines() if line.strip())
        except Exception:
            print("Failed to list pristine untracked files", format_exc(), file=sys.stderr)
            observe_scored_despite_failure(
                boundary=FailureBoundary.RESOURCES_SERVER,
                failure_kind=VERIFIER_ERROR,
                failure_reason="Listing the untracked files raised while seeding; the list is empty",
                stage="seed",
            )
            return frozenset()

    async def _extract_model_patch(self, session_id: str, workdir: str, base_commit: str) -> str:
        """Diff the agent's own sandbox against the post-wipe/README-amend commit, then stop it.

        ``git add -N`` (intent-to-add) is what makes brand-new files show up in ``git diff`` too,
        not just edits to already-tracked files.

        Raises ``AgentRepositoryError`` when git ran in the sandbox and failed: the agent controls that checkout (it
        can move ``.git`` or corrupt the index), so that is the agent's result. Any other exception, or a command
        that reported no exit code, is a sandbox failure and is not the agent's.
        """
        original_sandbox = self._session_id_to_sandbox.pop(session_id)
        pristine_untracked = self._session_id_to_pristine_untracked.pop(session_id, frozenset())
        try:
            result = await original_sandbox.exec(
                f"git -C {shlex.quote(workdir)} add -N . "
                f"&& git -C {shlex.quote(workdir)} --no-pager diff {shlex.quote(base_commit)}"
            )
            if result.error_type is not None or result.return_code is None:
                # Providers put the cause of a failure they report, such as a 503 response, in stderr.
                raise RuntimeError(
                    f"The sandbox did not report the git exit code ({result.error_type}): "
                    f"{result.stderr or result.stdout or 'no output'}"
                )
            if result.return_code != 0:
                raise AgentRepositoryError(result.stderr or "git diff failed")
            return drop_patch_sections(result.stdout or "", pristine_untracked)
        finally:
            await self._stop_sandbox(original_sandbox)

    async def seed_session(self, request: Request, body: DeNovoSWESeedSessionRequest) -> DeNovoSWESeedSessionResponse:
        """Start the instance's image, then wipe the pre-existing source and re-inject the spec
        as README.md -- without this the agent could just read the implementation it is supposed
        to regenerate (see module docstring).
        """
        session_id = request.session[SESSION_ID_KEY]
        await self._stop_sandbox(self._session_id_to_sandbox.pop(session_id, None))
        self._session_id_to_pristine_untracked.pop(session_id, None)
        self._session_id_to_base_commit.pop(session_id, None)

        document = body.document or body.problem_statement
        sandbox = await self._create_sandbox(
            body, files={"/tmp/nemo_gym_seed_prep.sh": seed_prep_script(body.workdir), DOCUMENT_PATH: document}
        )
        prep_result = await sandbox.exec("bash /tmp/nemo_gym_seed_prep.sh")
        # The script exits 0 whatever happens, so its own failures come from its receipt, not its exit code.
        failed_steps = seed_prep_failures(prep_result.stdout)
        if prep_result.return_code != 0 or failed_steps:
            cause = prep_result.stderr or prep_result.error_type or ", ".join(failed_steps)
            print(
                f"[denovo_swe] {body.instance_id}: seed prep (wipe+README) failed during seed_session "
                f"(non-fatal, matching build_eval_script's own tolerance): {cause}",
                file=sys.stderr,
            )
            # The agent may still see the source it is meant to regenerate, so the task is not what it claims to be.
            observe_scored_despite_failure(
                boundary=FailureBoundary.RESOURCES_SERVER,
                failure_kind=VERIFIER_ERROR,
                failure_reason=(
                    f"seed prep (wipe and README) failed for {body.instance_id}"
                    f"{' (' + ', '.join(failed_steps) + ')' if failed_steps else ''}: {cause}"
                ),
                stage="seed",
            )

        await self._ensure_git_repo(sandbox, body.workdir)
        if self.config.apply_anti_cheating:
            await apply_anti_cheat_setup(sandbox, body.workdir, body.instance_id, "denovo_swe")

        head_result = await sandbox.exec(f"git -C {shlex.quote(body.workdir)} rev-parse HEAD")
        base_commit = (head_result.stdout or "").strip()
        if head_result.return_code != 0 or not base_commit:
            # No base commit means the first verify cannot extract the agent's patch. Seeding goes on, as before.
            observe_scored_despite_failure(
                boundary=FailureBoundary.RESOURCES_SERVER,
                failure_kind=VERIFIER_ERROR,
                failure_reason=f"git rev-parse HEAD failed while seeding {body.instance_id}: {head_result.stderr or 'no output'}",
                stage="seed",
            )
        self._session_id_to_base_commit[session_id] = base_commit
        self._session_id_to_pristine_untracked[session_id] = await self._pristine_untracked_files(
            sandbox, body.workdir
        )
        self._session_id_to_sandbox[session_id] = sandbox
        return DeNovoSWESeedSessionResponse(sandbox_handle=str(sandbox._handle.sandbox_id))

    async def verify(self, request: Request, body: DeNovoSWEVerifyRequest) -> DeNovoSWEVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        is_golden = self.config.is_verifying_golden_patch
        extraction_error = None
        if is_golden:
            patch = body.patch
        else:
            base_commit = self._session_id_to_base_commit.pop(session_id, "")
            if not base_commit:
                patch = ""
                extraction_error = "Failed to extract model patch: no base commit recorded (seed_session did not run for this session)"
                # The empty patch is graded as before. The first verify of a session consumes its base commit and
                # agent sandbox, so a retried verify lands here: record it rather than let it pass as a failed task.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.RESOURCES_SERVER,
                    failure_kind=SESSION_LOST,
                    failure_reason=extraction_error,
                    stage="verification",
                )
            else:
                try:
                    patch = await self._extract_model_patch(session_id, body.workdir, base_commit)
                except AgentRepositoryError as exc:
                    # The agent damaged its own checkout: its result, graded on the empty patch.
                    patch = ""
                    extraction_error = f"Failed to extract model patch: {exc}"
                except Exception as exc:
                    # A sandbox failure, not the agent's. The empty patch is graded as before, and recorded.
                    patch = ""
                    extraction_error = f"Failed to extract model patch: {exc}"
                    observe_scored_despite_failure(
                        boundary=FailureBoundary.RESOURCES_SERVER,
                        failure_kind=VERIFIER_ERROR,
                        failure_reason=extraction_error,
                        stage="verification",
                    )

        inputs = self._inputs(body, patch)
        log_dir = Path(__file__).parent / "logs" / body.instance_id

        files = verification_files(inputs, is_golden)
        attempts = 1 + max(self.config.inconclusive_verification_retries, 0)
        start_time_taken = 0.0
        verification_time_taken = 0.0
        result = VerificationResult(
            completed=False,
            resolved=False,
            patch_applied=False,
            test_results=None,
            test_output="",
            error="unattempted",
        )
        for attempt in range(1, attempts + 1):
            sandbox: AsyncSandbox | None = None
            started = time()
            try:
                sandbox = await self._create_sandbox(body, files=files)
                start_time_taken = time() - started
                verification_started = time()
                result = await run_verification(
                    sandbox=sandbox,
                    inputs=inputs,
                    is_golden=is_golden,
                    timeout_s=self.config.evaluation_timeout,
                    log_dir=log_dir,
                )
                verification_time_taken = time() - verification_started
            except Exception as exc:
                start_time_taken = time() - started
                verification_time_taken = 0.0
                result = VerificationResult(
                    completed=False,
                    resolved=False,
                    patch_applied=False,
                    test_results=None,
                    test_output="",
                    error=f"Verification failed: {exc}",
                )
            finally:
                await self._stop_sandbox(sandbox)
            if result.completed:
                break
            if attempt < attempts:
                print(
                    f"[denovo_swe] {body.instance_id}: inconclusive ({result.error}); "
                    f"retrying on a fresh sandbox ({attempt}/{attempts - 1})",
                    flush=True,
                )

        if not result.completed:
            # Scored 0 as before. evaluation_completed=False says so on the row; the record makes it visible to a run
            # check as well.
            observe_scored_despite_failure(
                boundary=FailureBoundary.RESOURCES_SERVER,
                failure_kind=VERIFIER_ERROR,
                failure_reason=f"Verification did not complete after {attempts} attempt(s): {result.error}",
                stage="verification",
            )

        return DeNovoSWEVerifyResponse.model_validate(
            body.model_dump()
            | {
                # An unresolved-but-completed run is a real 0. An incomplete run is also 0, but
                # evaluation_completed distinguishes them so a broken row is not read as a hard task.
                "reward": 1.0 if result.resolved else 0.0,
                "evaluation_completed": result.completed,
                "resolved": result.resolved,
                "patch_applied": result.patch_applied,
                "instance_id": body.instance_id,
                "language": body.language,
                "test_results": result.test_results,
                "test_output": result.test_output[-100_000:],
                "error": extraction_error or result.error,
                "eval_sandbox_start_time_taken": start_time_taken,
                "patch_verification_time_taken": verification_time_taken,
            }
        )


if __name__ == "__main__":
    DeNovoSWEResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # Required whenever num_workers > 1. Multi-worker uvicorn re-imports this entrypoint BY PATH
    # in each forked child and expects a module-level `app`; without it every child exits, and
    # uvicorn responds by stopping the parent. The server then never binds, so the symptom is not
    # an import error but a flood of connection failures from clients talking to a dead port.
    app = DeNovoSWEResourcesServer.run_webserver()  # noqa: F401
