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
"""Resources server for R2E-Gym/R2E-Gym-Subset (4,578 synthetic-issue Python tasks across 10 repos).

Every row names its own prebuilt image (``docker.io/namanjain12/<repo>_final:<commit>``) holding the
repository at ``/testbed`` in its pre-fix state, with the project venv already on PATH, the held-out
tests under ``/r2e_tests`` and their runner at ``/testbed/run_tests.sh``. Verification is R2E-Gym's
own recipe run in a fresh sandbox: apply the patch, stage the runner and the tests, run them, and
require the per-test statuses to equal the row's ``expected_output_json`` exactly.

Two sandboxes per task, on purpose. The agent works in one created by ``seed_session`` that is scrubbed
first: ``/r2e_tests``, the runner and any R2E sidecar JSON are deleted (they describe the hidden tests
and the fix), and the git history is cut down to HEAD (the image's ``origin/master`` reaches the fix
commit). Grading happens in a second sandbox created from the same image, where those files are intact,
seeded with the candidate patch. Nothing an agent can read or run in its sandbox reveals the fix or the
hidden tests.

Set ``is_verifying_golden_patch: true`` to grade the dataset's own patch instead of an agent's. That is
the dataset-health check; ``apply_golden_patch.py`` runs it over the training jsonl.
"""

from pathlib import Path
from shlex import quote
from time import time
from typing import Any, ClassVar

from fastapi import Request
from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.agents import exec_idempotent
from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import get_global_config_dict
from nemo_gym.core import SESSION_LOST, VERIFIER_ERROR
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
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.r2e_gym.verification import (
    REPO_DIRECTORY,
    VerificationInputs,
    VerificationResult,
    drop_hidden_test_sections,
    drop_patch_sections,
    hide_from_agent_command,
    parse_expected,
    run_verification,
    verification_files,
)
from resources_servers.swebench.agent_network import AgentNetworkConfig
from resources_servers.swebench.anti_cheat import apply_anti_cheat_setup
from resources_servers.swebench.patch_capture import (
    CaptureCommandError,
    PatchCapture,
    PatchCaptureMode,
    capture_model_patch,
    prepare_git_for_commits,
)
from resources_servers.swebench.repo_task_sessions import (
    SETUP_COMMAND_TIMEOUT_S,
    RepoTaskSessionFields,
    RepoTaskSessionResourcesServer,
    loaded_capture,
    saved_capture,
)


class R2EGymResourcesServerConfig(RepoTaskSessionFields, BaseResourcesServerConfig, AgentNetworkConfig):
    is_verifying_golden_patch: bool = False
    # "worktree" (diff of the working tree) or "committed" (committed work only); see swebench/patch_capture.py.
    patch_capture_mode: PatchCaptureMode = "worktree"
    include_model_patch_in_response: bool = True
    evaluation_timeout: int | None = 1800
    # A verdict-less run is retried on a fresh sandbox: an image pull or a flaky provider start
    # is not evidence about the patch.
    inconclusive_verification_retries: int = 1
    apply_anti_cheating: bool = True
    sandbox_provider: str
    sandbox_config: dict[str, Any]


class R2EGymInstanceRequest(BaseModel):
    """One row of R2E-Gym-Subset, as written by prepare_r2e_gym.py."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    repo_name: str
    commit_hash: str = ""
    patch: str = ""
    problem_statement: str = ""
    language: str = "python"
    image_name: str
    # The Hub ships this as a JSON string; the prepare script keeps it that way so a row round-trips.
    expected_output_json: str | dict[str, Any] = ""


class R2EGymSeedSessionRequest(R2EGymInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class R2EGymSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    workdir: str


class R2EGymVerifyRequest(R2EGymInstanceRequest, BaseVerifyRequest):
    pass


class R2EGymVerifyResponse(BaseVerifyResponse):
    evaluation_completed: bool
    resolved: bool
    patch_applied: bool
    instance_id: str
    # Echoed so per-row sweep outputs can be grouped without re-reading the training jsonl.
    repo_name: str = ""
    language: str
    test_results: dict[str, Any] | None
    test_output: str
    error: str | None
    eval_sandbox_start_time_taken: float
    patch_verification_time_taken: float
    # Patch-capture provenance; see resources_servers/swebench/patch_capture.py.
    patch_source: str = "none"
    patch_branch: str | None = None
    patch_commits: int = 0
    worktree_dirty: bool = False
    model_patch_bytes: int = 0
    model_patch: str | None = None
    model_patch_sha256: str = ""


class R2EGymResourcesServer(RepoTaskSessionResourcesServer):
    config: R2EGymResourcesServerConfig
    task_model: ClassVar[type[BaseModel]] = R2EGymInstanceRequest

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        if self.config.enforce_agent_no_network:
            self.config.check_agent_network_provider(get_global_config_dict())
        self._session_id_to_sandbox: dict[str, AsyncSandbox] = {}

    def _inputs(self, body: R2EGymInstanceRequest, patch: str) -> VerificationInputs:
        return VerificationInputs(
            instance_id=body.instance_id,
            repo_name=body.repo_name,
            patch=drop_hidden_test_sections(patch),
            expected=parse_expected(body.expected_output_json),
        )

    async def _create_sandbox(
        self,
        body: R2EGymInstanceRequest,
        files: dict[str, str] | None = None,
        *,
        session_id: str | None = None,
        verifier_session_id: str | None = None,
    ) -> AsyncSandbox:
        global_config_dict = get_global_config_dict()
        provider_config = resolve_provider_config(self.config.sandbox_provider, global_config_dict)
        provider_metadata = resolve_provider_metadata(self.config.sandbox_provider, global_config_dict)

        # Cap test parallelism to the CPU limit: a container sees the HOST core count, so numpy/pandas
        # BLAS pools and xdist fan out ~96 workers against a small quota and CFS-throttle.
        sandbox_resources = SandboxResources.from_mapping(self.config.sandbox_config.get("resources", {}))
        env = dict(self.config.sandbox_config.get("env", {}))
        if self.config.sandbox_config.get("derive_cpu_env", True):
            env = cpu_cap_env(sandbox_resources.cpu) | env

        spec = SandboxSpec(
            # The row names its own image; the project venv is already first on its PATH.
            image=body.image_name,
            ttl_s=self.config.sandbox_config.get("ttl_s"),
            ready_timeout_s=self.config.sandbox_config.get("ready_timeout_s"),
            workdir=REPO_DIRECTORY,
            env=env,
            files=files or {},
            metadata=provider_metadata
            | self.config.sandbox_config.get("metadata", {})
            | {
                "nemo_gym_agent": self.config.name,
                "instance_id": body.instance_id[:63],
                "language": body.language[:63],
            },
            resources=sandbox_resources,
            provider_options=self.config.sandbox_provider_options(provider_config, for_agent=session_id is not None),
        )
        if session_id is not None:
            # On the provider every task sandbox shares, and registered for the session and its checkpoints before
            # it starts, so ownership is kept even if start raises after the provider has allocated a sandbox.
            sandbox = self.new_task_sandbox(session_id, spec)
        else:
            sandbox = AsyncSandbox(provider_config)
        if verifier_session_id is not None:
            self._verifier_sandboxes[verifier_session_id] = sandbox
        await sandbox.start(spec)
        return sandbox

    async def _hide_tests_from_agent(self, sandbox: AsyncSandbox, instance_id: str) -> None:
        """Delete the hidden tests, their runner and any R2E sidecar JSON from the agent's sandbox.

        Not best-effort: if this fails the agent could read the held-out tests, so the rollout is
        refused rather than silently graded on a leaked task.
        """
        # The first command in a new sandbox, which can refuse it for a few seconds; removing twice is safe.
        result = await exec_idempotent(
            sandbox, hide_from_agent_command(), what="r2e_gym: hiding the held-out tests", timeout_s=120
        )
        if result.error_type is not None or result.return_code != 0:
            # A command the provider ended without an exit status, such as a timeout, says why in error_type.
            reason = result.error_type or f"rc={result.return_code}"
            raise RuntimeError(
                f"[r2e_gym] {instance_id}: could not remove hidden-test artifacts ({reason}): "
                f"{(result.stderr or '').strip()[-500:]}"
            )

    async def _extract_model_patch(self, session_id: str, workdir: str) -> PatchCapture:
        """Capture the patch while retaining ownership until the shared lifecycle stops the sandbox."""
        return await capture_model_patch(
            self._session_id_to_sandbox[session_id],
            workdir,
            self._session_id_to_base_commit[session_id],
            mode=self.config.patch_capture_mode,
            pristine_untracked=self._session_id_to_pristine_untracked.get(session_id, frozenset()),
            drop_sections=drop_patch_sections,
        )

    async def seed_session(
        self, request: Request, body: R2EGymSeedSessionRequest | ResourcesSeedSessionRequest
    ) -> R2EGymSeedSessionResponse | ResourcesSeedSessionResponse:
        """Start the instance's image so an agent can work in it, minus everything that gives the task away.

        An Environment Server seeds an episode session and gets the sandbox back as ``sandbox_access``; an
        agent's ``/run`` seeds with the row and gets the sandbox handle.
        """
        if isinstance(body, ResourcesSeedSessionRequest):
            return await self.seed_task_sandbox_session(request, body, R2EGymInstanceRequest)
        session_id = request.session[SESSION_ID_KEY]
        async with self._locked_task_session(session_id) as record:
            if record.seed is not None or self._task_session_fences.get(session_id) is not None:
                raise ResourcesSessionConflictError("An agent-run seed cannot replace an episode session")
            await self._stop_task_sandbox(session_id)
            try:
                await self._start_task_sandbox(session_id, body)
            except BaseException:
                # A sandbox that leaked hidden tests must not be handed out or left running.
                await self._stop_failed_seed_sandbox(session_id)
                raise
            return R2EGymSeedSessionResponse(
                sandbox_handle=str(self._session_id_to_sandbox[session_id]._handle.sandbox_id), workdir=REPO_DIRECTORY
            )

    async def _start_task_sandbox(self, session_id: str, body: R2EGymInstanceRequest) -> str:
        """Start the task sandbox for ``session_id`` and return the directory the agent works in."""
        self._forget_task_sandbox_state(session_id)
        sandbox = await self._create_sandbox(body, session_id=session_id)
        # Own the sandbox before preparing it, so a failed seed can still stop it.
        self._session_id_to_sandbox[session_id] = sandbox
        await self._hide_tests_from_agent(sandbox, body.instance_id)
        if self.config.apply_anti_cheating:
            required = self.config.anti_cheat_required
            await apply_anti_cheat_setup(sandbox, REPO_DIRECTORY, body.instance_id, "r2e_gym", required=required)
        # The anti-cheat scrub leaves no committer identity, so the agent's `git commit` would fail.
        await prepare_git_for_commits(sandbox, REPO_DIRECTORY, "r2e_gym")
        # The patch is taken against the commit the agent starts from, not its HEAD at verify: a fix the agent
        # committed moves HEAD. A new sandbox can refuse its first commands for a few seconds; this read is safe to
        # repeat.
        head = await exec_idempotent(
            sandbox,
            f"git -C {quote(REPO_DIRECTORY)} rev-parse HEAD",
            what="r2e_gym: reading HEAD",
            timeout_s=SETUP_COMMAND_TIMEOUT_S,
        )
        if head.error_type is not None or head.return_code != 0 or not (head.stdout or "").strip():
            raise RuntimeError("Task sandbox did not produce a base commit")
        self._session_id_to_base_commit[session_id] = head.stdout.strip()
        self._session_id_to_pristine_untracked[session_id] = await self._pristine_untracked_files(
            sandbox, REPO_DIRECTORY
        )
        return REPO_DIRECTORY

    def _forget_task_sandbox_state(self, session_id: str) -> None:
        self._session_id_to_pristine_untracked.pop(session_id, None)
        self._session_id_to_base_commit.pop(session_id, None)

    def _response(self, body: R2EGymVerifyRequest, **fields: Any) -> R2EGymVerifyResponse:
        # Spread the request: BaseVerifyResponse extends BaseVerifyRequest, so responses_create_params
        # and response are required and must be echoed back.
        return R2EGymVerifyResponse.model_validate(
            body.model_dump()
            | {"instance_id": body.instance_id, "repo_name": body.repo_name, "language": body.language}
            | fields
        )

    async def verify(self, request: Request, body: R2EGymVerifyRequest) -> R2EGymVerifyResponse:
        """Serialize task ownership and replay the verdict for an identical episode session retry."""
        return await self.verify_task_sandbox_session(
            request,
            body,
            verify=lambda: self._verify(request, body),
            lost_response=lambda reason, failure_kind: self._lost_session_response(
                body, reason, failure_kind=failure_kind
            ),
            allow_seedless=self.config.is_verifying_golden_patch,
        )

    def _lost_session_response(
        self, body: R2EGymVerifyRequest, reason: str, *, failure_kind: str = SESSION_LOST
    ) -> R2EGymVerifyResponse:
        return self._response(
            body,
            **lost_session_verification(reason, failure_kind=failure_kind),
            evaluation_completed=False,
            resolved=False,
            patch_applied=False,
            test_results=None,
            test_output="",
            error=reason,
            eval_sandbox_start_time_taken=0.0,
            patch_verification_time_taken=0.0,
        )

    async def _verify(self, request: Request, body: R2EGymVerifyRequest) -> R2EGymVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        extraction_error = None
        mode = self.config.patch_capture_mode
        if self.config.is_verifying_golden_patch:
            capture = PatchCapture.static(body.patch, mode, "golden")
        else:

            async def capture_or_fallback() -> dict[str, JsonValue]:
                try:
                    return saved_capture(await self._extract_model_patch(session_id, REPO_DIRECTORY), None, False)
                except CaptureCommandError as exc:
                    # Git itself exiting non-zero can reflect a repository the agent damaged, so that keeps its
                    # empty-patch grading. Execution the provider could not complete is the infrastructure's.
                    incomplete = exc.error_type is not None or not isinstance(exc.return_code, int)
                    error = f"Failed to extract model patch: {exc}"
                    return saved_capture(PatchCapture.static("", mode, "none"), error, incomplete)
                except Exception as exc:
                    error = f"Failed to extract model patch: {exc}"
                    return saved_capture(PatchCapture.static("", mode, "none"), error, True)

            # The fallback is saved with the session too, so a retry after the task sandbox stopped grades it again.
            # Saved as a JSON value, so a checkpoint can export it.
            capture, extraction_error, capture_incomplete = loaded_capture(
                await self.capture_task_sandbox_patch(session_id, capture_or_fallback)
            )
            await self.stop_task_sandbox_after_capture(session_id)
            if capture_incomplete:
                # An unavailable patch is not evidence that the agent submitted an empty one.
                return self._incomplete_response(body, extraction_error, capture)

        inputs = self._inputs(body, capture.patch)
        if not inputs.expected:
            # Without the expected statuses there is nothing to compare against; the row cannot be graded.
            return self._incomplete_response(body, "row has no expected_output_json", capture)

        log_dir = Path(__file__).parent / "logs" / body.instance_id
        files = verification_files(inputs)
        attempts = 1 + max(self.config.inconclusive_verification_retries, 0)
        start_time_taken = 0.0
        verification_time_taken = 0.0
        result = VerificationResult(False, False, False, None, "", "unattempted")
        for attempt in range(1, attempts + 1):
            sandbox: AsyncSandbox | None = None
            started = time()
            try:
                sandbox = await self._create_sandbox(body, files=files, verifier_session_id=session_id)
                start_time_taken = time() - started
                verification_started = time()
                result = await run_verification(
                    sandbox=sandbox, inputs=inputs, timeout_s=self.config.evaluation_timeout, log_dir=log_dir
                )
                verification_time_taken = time() - verification_started
            except Exception as exc:
                start_time_taken = time() - started
                verification_time_taken = 0.0
                result = VerificationResult(False, False, False, None, "", f"Verification failed: {exc}")
            finally:
                # A retry needs a clean sandbox; final cleanup follows the cached verdict in the shared wrapper.
                if not result.completed and attempt < attempts:
                    await self._stop_verifier_sandbox(session_id)
            if result.completed:
                break
            if attempt < attempts:
                print(
                    f"[r2e_gym] {body.instance_id}: inconclusive ({result.error}); "
                    f"retrying on a fresh sandbox ({attempt}/{attempts - 1})",
                    flush=True,
                )

        error = extraction_error or result.error
        return self._response(
            body,
            # An unresolved-but-completed run is a real 0. An incomplete run (no verdict) is masked, so a broken row
            # or a verifier outage is not trained as a hard task.
            reward=1.0 if result.resolved else 0.0,
            evaluation_completed=result.completed,
            **(
                {"mask_sample": True, "failure_kind": VERIFIER_ERROR, "failure_reason": result.error or "No verdict"}
                if not result.completed
                else {}
            ),
            resolved=result.resolved,
            patch_applied=result.patch_applied,
            test_results=result.test_results,
            test_output=result.test_output[-100_000:],
            error=error,
            eval_sandbox_start_time_taken=start_time_taken,
            patch_verification_time_taken=verification_time_taken,
            **capture.response_fields(self.config.include_model_patch_in_response),
        )

    def _incomplete_response(
        self, body: R2EGymVerifyRequest, reason: str, capture: PatchCapture
    ) -> R2EGymVerifyResponse:
        """A verification that produced no verdict: masked, so it is neither trained nor read as a hard task."""
        return self._response(
            body,
            reward=0.0,
            evaluation_completed=False,
            mask_sample=True,
            failure_kind=VERIFIER_ERROR,
            failure_reason=reason,
            resolved=False,
            patch_applied=False,
            test_results=None,
            test_output="",
            error=reason,
            eval_sandbox_start_time_taken=0.0,
            patch_verification_time_taken=0.0,
            **capture.response_fields(self.config.include_model_patch_in_response),
        )


if __name__ == "__main__":
    R2EGymResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # Required whenever num_workers > 1: multi-worker uvicorn re-imports this entrypoint BY PATH in
    # each forked child and expects a module-level `app`.
    app = R2EGymResourcesServer.run_webserver()  # noqa: F401
