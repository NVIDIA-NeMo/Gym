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
"""Kaggle-style tasks: a lent task sandbox with the public data, and grading of its submission.csv.

The episode seed starts one sandbox per resources session, uploads the task's public files into
``<workdir>/data/`` (plus ``description.md``, and ``sample_submission.csv`` when the sample has another
name) and lends it to the agent. The agent writes ``<workdir>/submission/submission.csv``.

This server is the trusted side. The hidden answers (``<private_root>/<task_id>/``) never enter a
sandbox: grading copies the submission out (at most the task's byte limit) and scores the copy here.
``/verify`` grades the episode's final file; ``/submission_hash`` and ``/grade_submission`` read it
at any time during the episode, for a caller that rewards intermediate submissions.
"""

import asyncio
import hashlib
import json
import shlex
import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import ClassVar, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.config import ModelServerRef, get_global_config_dict
from nemo_gym.core import VERIFIER_ERROR
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxConfig,
    exec_as_root,
    resolve_provider_config,
    upload_dir,
    upload_text,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    LentSandboxes,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.verification import VerifierFixture
from resources_servers.kaggle_nooa_rl.grade import file_value, grade, submission_limit
from resources_servers.kaggle_nooa_rl.task_data import TaskData
from resources_servers.kaggle_nooa_rl.verifier_fixture import (
    FIXTURE_CASES_PATH,
    create_fixture_server,
    fixture_request_model,
    invoke_fixture,
)


SUBMISSION = "submission/submission.csv"
SAMPLE_NAMES = ("sample_submission.csv", "sampleSubmission.csv", "SampleSubmission.csv")
# Providers that run the agent on this host, where it could read private_root.
UNISOLATED_PROVIDERS = frozenset({"local"})


class KaggleNOOARLSandboxConfig(SandboxConfig):
    # The task image: the agent's tools and Python packages for Kaggle work.
    image: str


class KaggleNOOARLConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    # Task bank: <public_root>/<task_id>/, <descriptions_root>/<task_id>.md, <private_root>/<task_id>/.
    public_root: str
    descriptions_root: str
    private_root: str
    # Anchors file in <private_root>/<task_id>/ (e.g. anchors-v2.json for another anchor set).
    anchors_file: str = "anchors.json"
    sandbox_provider: str = "sandbox"
    sandbox_config: KaggleNOOARLSandboxConfig
    # The lent sandbox's working directory; the image must allow creating it.
    sandbox_workdir: str = "/workspace/task"
    # model_only: the sandbox reaches only sandbox_model_server's host. inherit keeps the provider's network.
    sandbox_network_access: Literal["inherit", "model_only"] = "model_only"
    sandbox_model_server: ModelServerRef | None = None
    # Time to upload one task's public data into the sandbox.
    upload_timeout_s: float = Field(default=1800, gt=0)


class KaggleVerifyRequest(BaseVerifyRequest, TaskData):
    model_config = ConfigDict(extra="allow")


class SubmissionHashResponse(BaseModel):
    hash: str | None  # sha256 of submission.csv; None when there is no (regular) file


class GradeSubmissionResponse(SubmissionHashResponse):
    status: str  # "credit", "no_credit" or "infra_error"
    q: float | None = None
    reason: str = ""
    content: str | None = None  # prediction key (grade.Grade.content)


class KaggleVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    grade: GradeSubmissionResponse | None = None


def _oversize_digest(size: int, mtime: str) -> str:
    # Change detection without reading the file: size and mtime identify an oversized file.
    return hashlib.sha256(f"oversized:{size}:{mtime}".encode()).hexdigest()


def _copy_command(workdir: str, limit: int, copy: str) -> str:
    """Shell line run in the sandbox: copy at most ``limit`` + 1 bytes of a regular, unlinked submission.

    It prints ``none`` (no regular file), ``oversized <size> <mtime>`` or ``copied``.
    """
    directory, path = shlex.quote(f"{workdir}/submission"), shlex.quote(f"{workdir}/{SUBMISSION}")
    return (
        f"if [ -L {directory} ] || [ -L {path} ] || [ ! -f {path} ]; then echo none; exit 0; fi; "
        f"size=$(stat -c %s -- {path}) && mtime=$(stat -c %Y -- {path}) || exit 1; "
        f'if [ "$size" -gt {limit} ]; then echo "oversized $size $mtime"; exit 0; fi; '
        f"head -c {limit + 1} -- {path} > {shlex.quote(copy)} && echo copied"
    )


async def fetch_submission(sandbox: AsyncSandbox, workdir: str, limit: int, target: Path) -> tuple[str | None, bool]:
    """Copy the sandbox's submission to ``target``: (sha256 or None without a file, too large).

    Reads at most ``limit`` + 1 bytes, so a file that grows past the limit while copied is too large too.
    A symlink at the file or at ``submission/`` counts as no file.
    """
    copy = f"/tmp/.kaggle-submission-{uuid.uuid4().hex}"
    result = await sandbox.exec(_copy_command(workdir, limit, copy), timeout_s=300)
    if result.error_type or result.return_code:
        raise RuntimeError(f"submission probe failed: {result.error_type or result.return_code}: {result.stderr}")
    words = (result.stdout or "").split()
    if words[:1] == ["none"]:
        return None, False
    if words[:1] == ["oversized"]:
        return _oversize_digest(int(words[1]), words[2]), True
    try:
        await sandbox.download(copy, target)
    finally:
        await sandbox.exec(f"rm -f -- {shlex.quote(copy)}", timeout_s=60)
    size = target.stat().st_size
    if size > limit:
        return _oversize_digest(size, "grew"), True
    with target.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest(), False


class KaggleNOOARLResourcesServer(SimpleResourcesServer):
    config: KaggleNOOARLConfig
    seed_request_model: ClassVar[type[TaskData]] = TaskData
    # The task of each open session, keyed by resources_session_id.
    _tasks: dict[str, str] = PrivateAttr(default_factory=dict)
    # The task's submission byte limit, read once per task from its trusted answers file.
    _limits: dict[str, int] = PrivateAttr(default_factory=dict)
    _lent: LentSandboxes = PrivateAttr()

    def model_post_init(self, context: object, /) -> None:
        super().model_post_init(context)
        model_server = self.config.sandbox_model_server
        self._lent = LentSandboxes(
            self.config.sandbox_provider,
            self.config.sandbox_config,
            image=self.config.sandbox_config.image,
            workdir=self.config.sandbox_workdir,
            network_access=self.config.sandbox_network_access,
            model_server=model_server.name if model_server is not None else None,
        )

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/submission_hash")(self.submission_hash)
        app.post("/grade_submission")(self.grade_submission)
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(inner_app: FastAPI):
            try:
                async with parent_lifespan(inner_app) as state:
                    yield state
            finally:
                await self._lent.release_all()

        app.router.lifespan_context = lifespan
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._tasks

    async def initialize_session_state(self, session_id: str, body: TaskData) -> None:
        identity = self.session_identity(session_id)
        if identity is None or identity[1].task_id != body.task_id:
            raise ResourcesSeedRejectedError("TaskId differs from task_data.task_id")
        provider = resolve_provider_config(self.config.sandbox_provider, get_global_config_dict())
        if UNISOLATED_PROVIDERS & set(provider):
            raise ResourcesSeedRejectedError(
                "The task sandbox needs an isolated provider: the agent must not see private_root"
            )
        public = Path(self.config.public_root) / body.task_id
        if not public.is_dir() or not (Path(self.config.descriptions_root) / f"{body.task_id}.md").is_file():
            raise ResourcesSeedRejectedError(f"The task bank has no public data or description for {body.task_id!r}")
        self._tasks[session_id] = body.task_id  # publish before the first await, so release finds it
        await self._lent.lend(session_id, identity[1], setup=partial(self._stage, body.task_id))

    async def _stage(self, task_id: str, sandbox: AsyncSandbox) -> None:
        """Upload the task's public files to <workdir>/data and make <workdir>/submission writable."""
        workdir = self.config.sandbox_workdir
        public = Path(self.config.public_root) / task_id
        await upload_dir(
            sandbox, public, f"{workdir}/data", timeout_s=self.config.upload_timeout_s, make_readable=True
        )
        description = (Path(self.config.descriptions_root) / f"{task_id}.md").read_text()
        await upload_text(sandbox, path=f"{workdir}/data/description.md", text=description)
        if not any((public / name).is_file() for name in SAMPLE_NAMES):
            # Harnesses and prompts look for a standard sample name.
            sample = json.loads((Path(self.config.private_root) / task_id / "meta.json").read_text())["sample_file"]
            await sandbox.upload(public / sample, f"{workdir}/data/sample_submission.csv")
        submission = shlex.quote(f"{workdir}/submission")
        result = await exec_as_root(sandbox, f"mkdir -p {submission} && chmod a+rwx {submission}", timeout_s=60)
        if result.return_code:
            raise RuntimeError(f"could not create the submission folder: {result.stderr or result.stdout}")

    async def release_session_state(self, session_id: str) -> None:
        await self._lent.release(session_id)
        self._tasks.pop(session_id, None)

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        """Seed through the session hooks, then lend the session's sandbox with the task prompt."""
        reply = await super().seed_session(body, request=request)
        task_id = self._tasks[body.resources_session_id]
        workdir = self.config.sandbox_workdir
        observation = (
            f"Solve the Kaggle task {task_id}. Your working directory is {workdir}. The task description is "
            f"data/description.md and the task files are in data/. Write your predictions to {SUBMISSION}, with "
            "the same columns and ids as data/sample_submission.csv. Only that file is graded, when the episode ends."
        )
        access = await self._lent.lend(body.resources_session_id, body.task_id)  # the sandbox the seed started
        return ResourcesSeedSessionResponse(
            resources_session_id=reply.resources_session_id, sandbox_access=access, observation=observation
        )

    def _limit(self, task_id: str) -> int:
        if task_id not in self._limits:
            self._limits[task_id] = submission_limit(Path(self.config.private_root) / task_id)
        return self._limits[task_id]

    async def _read(self, session_id: str, target: Path) -> tuple[str | None, bool]:
        """Copy the session's submission out of its sandbox: (sha256 or None without a file, too large)."""
        task_id, sandbox = self._tasks.get(session_id), self._lent.get(session_id)
        if task_id is None or sandbox is None:
            raise ResourcesSessionLostError("Kaggle resources session is not open")
        limit = await asyncio.to_thread(self._limit, task_id)
        return await fetch_submission(sandbox, self.config.sandbox_workdir, limit, target)

    async def _grade(self, session_id: str) -> GradeSubmissionResponse:
        """Grade a copy of the session's submission against the hidden answers."""
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "submission.csv"
            try:
                digest, too_large = await self._read(session_id, copy)
            except Exception as error:  # a lost session, a broken task or sandbox: not the agent's fault
                return GradeSubmissionResponse(hash=None, status="infra_error", reason=f"{error}"[:200])
            if too_large:
                return GradeSubmissionResponse(hash=digest, status="no_credit", reason="submission too large")
            private = Path(self.config.private_root) / self._tasks[session_id]
            result = await asyncio.to_thread(grade, copy, private, self.config.anchors_file)
            return GradeSubmissionResponse(hash=digest, **asdict(result))

    async def submission_hash(self, request: Request) -> SubmissionHashResponse:
        """sha256 of the session's current submission.csv, for change detection."""
        session_id = request.session.get(SESSION_ID_KEY, "")
        async with self.session_lock(session_id):
            with tempfile.TemporaryDirectory() as tmp:
                digest, _ = await self._read(session_id, Path(tmp) / "submission.csv")
        return SubmissionHashResponse(hash=digest)

    async def grade_submission(self, request: Request) -> GradeSubmissionResponse:
        """Grade the session's current submission.csv. The caller must never show the grade to the agent."""
        session_id = request.session.get(SESSION_ID_KEY, "")
        async with self.session_lock(session_id):
            return await self._grade(session_id)

    async def verify(self, request: Request, body: KaggleVerifyRequest) -> KaggleVerifyResponse:
        """Whole-episode reward: the value of the final submission.csv. A broken task or sandbox is masked."""
        session_id = request.session.get(SESSION_ID_KEY, "")
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                return KaggleVerifyResponse.model_validate(
                    body.model_dump() | lost_session_verification("Kaggle resources session is not open")
                )
            graded = await self._grade(session_id) if verification.is_live else verification.retained
            verification.retain(graded)
        value = file_value(graded)
        fields: dict[str, object] = {"reward": 0.0 if value is None else value, "grade": graded}
        if value is None:
            fields |= {"mask_sample": True, "failure_kind": VERIFIER_ERROR, "failure_reason": graded.reason}
        return KaggleVerifyResponse.model_validate(body.model_dump() | fields)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=fixture_request_model(),
    cases_path=FIXTURE_CASES_PATH,
    invoke=invoke_fixture,
)


if __name__ == "__main__":
    KaggleNOOARLResourcesServer.run_webserver()
