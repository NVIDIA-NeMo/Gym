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
"""Kaggle task state for window-level NOOA RL: the episode workspace, the submission and its grade.

``/seed_session`` makes the episode workspace ``<workspace_root>/episodes/<session id>/`` (code/,
submission/, logs/, task/tmp/, and ``data`` -> the staged task data) and stages the task once:
``<stage_root>/<task_id>/`` is the public bank dir (hard links, else copies), plus
``description.md`` and ``sample_submission.csv`` when the sample has another name. The agent's
sandbox writes ``submission/submission.csv`` in the workspace.

Grading copies the file out (no symlinks, FIFOs or other file types are followed) and scores the
copy against ``<private_root>/<task_id>/`` (answers.csv, meta.json and ``anchors_file``, default
anchors.json). This server is the trusted side: it is the only one that reads the private bank.
Scores go only to the agent server, which never shows them to the policy.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from resources_servers.kaggle_nooa_rl.grade import file_value, grade, submission_limit
from resources_servers.kaggle_nooa_rl.task_data import TASK_ID_PATTERN


SUBMISSION = Path("submission") / "submission.csv"
SAMPLE_NAMES = ("sample_submission.csv", "sampleSubmission.csv", "SampleSubmission.csv")
TASK_ID = re.compile(TASK_ID_PATTERN)


class KaggleNOOARLConfig(BaseResourcesServerConfig):
    workspace_root: str
    private_root: str
    # Anchors file in <private_root>/<task_id>/ (e.g. anchors-v2.json for a new anchor set).
    anchors_file: str = "anchors.json"
    # Task data staging; without public_root the workspace gets no data (unit tests).
    public_root: str | None = None
    descriptions_root: str | None = None
    stage_root: str | None = None


class KaggleSeedSessionRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")

    task_id: str


class KaggleSeedSessionResponse(BaseSeedSessionResponse):
    workspace: str  # the episode's task root: code/, submission/, logs/, data
    runs_root: str  # the dir holding every episode's workspace (the sandbox hides the others)
    data_dir: str | None = None  # the staged, read-only task data
    stage_root: str | None = None
    hide_paths: list[str] = []  # never visible to agent code: the private bank


class KaggleVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class KaggleVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


class SubmissionHashResponse(BaseModel):
    hash: str | None  # sha256 of submission.csv; None when there is no (regular) file


class GradeSubmissionResponse(SubmissionHashResponse):
    status: str  # "credit", "no_credit" or "infra_error"
    q: float | None = None
    reason: str = ""
    content: str | None = None  # prediction key (grade.Grade.content)


def _open_submission(workspace: Path) -> BinaryIO | None:
    """Open submission/submission.csv without following links (the sandbox owns the workspace).

    Every component is opened with O_NOFOLLOW relative to its parent, so a symlink planted by
    the agent cannot make this trusted process read another file (e.g. the hidden answers).
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    fds: list[int] = []
    try:
        fds.append(os.open(workspace, flags | os.O_DIRECTORY))
        fds.append(os.open(SUBMISSION.parent.name, flags | os.O_DIRECTORY, dir_fd=fds[-1]))
        fd = os.open(SUBMISSION.name, flags | os.O_NONBLOCK, dir_fd=fds[-1])
    except OSError:
        return None
    finally:
        for parent in fds:
            os.close(parent)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None
    return os.fdopen(fd, "rb")


class SubmissionTooLarge(Exception):
    """The submission is (or grew while read to be) larger than the task's byte limit."""

    def __init__(self, digest: str) -> None:
        super().__init__("submission too large")
        self.digest = digest


def _read_chunk(stream: BinaryIO, size: int) -> bytes:
    return stream.read(size)


def _oversize_digest(st: os.stat_result) -> str:
    # Change detection without reading the file: size and mtime identify an oversized file.
    return hashlib.sha256(f"oversized:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()


def _copy_submission(workspace: Path, target: Path | None, limit: int | None = None) -> str | None:
    """sha256 of the submission; with ``target``, also copy it there. None if there is no file.

    With ``limit``, a file larger than ``limit`` bytes (at open, or as it grows while read) raises
    ``SubmissionTooLarge`` after reading at most ``limit`` + one chunk.
    """
    stream = _open_submission(workspace)
    if stream is None:
        return None
    digest = hashlib.sha256()
    read = 0
    with stream, target.open("wb") if target is not None else open(os.devnull, "wb") as out:
        st = os.fstat(stream.fileno())
        if limit is not None and st.st_size > limit:
            raise SubmissionTooLarge(_oversize_digest(st))
        while chunk := _read_chunk(stream, 1 << 20):
            read += len(chunk)
            if limit is not None and read > limit:
                raise SubmissionTooLarge(_oversize_digest(os.fstat(stream.fileno())))
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def _link_or_copy(source: str, target: str) -> None:
    try:
        os.link(source, target)  # no new inode (file-count quotas)
    except OSError:
        shutil.copy2(source, target)


def stage_task(task_id: str, public_root: Path, descriptions_root: Path, private_root: Path, stage_root: Path) -> Path:
    """Build ``<stage_root>/<task_id>/`` once (atomic rename); later calls return it."""
    target = stage_root / task_id
    if target.is_dir():
        return target
    stage_root.mkdir(parents=True, exist_ok=True)
    temporary = stage_root / f".{task_id}.{uuid.uuid4().hex}.tmp"
    try:
        shutil.copytree(public_root / task_id, temporary, symlinks=False, copy_function=_link_or_copy)
        shutil.copyfile(descriptions_root / f"{task_id}.md", temporary / "description.md")
        if not any((temporary / name).is_file() for name in SAMPLE_NAMES):
            # The validator and the fallback submission look for a standard sample name.
            sample = json.loads((private_root / task_id / "meta.json").read_text())["sample_file"]
            shutil.copyfile(temporary / sample, temporary / "sample_submission.csv")
        try:
            os.rename(temporary, target)
        except OSError:
            if not target.is_dir():  # not a concurrent stager that won the rename
                raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return target


class KaggleNOOARLResourcesServer(SimpleResourcesServer):
    ray_enabled = False
    config: KaggleNOOARLConfig
    session_id_to_task: dict[str, str] = Field(default_factory=dict)
    model_config = ConfigDict(arbitrary_types_allowed=True)
    stage_locks: dict[str, asyncio.Lock] = Field(default_factory=dict)
    submission_limits: dict[str, int] = Field(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/submission_hash")(self.submission_hash)
        app.post("/grade_submission")(self.grade_submission)
        return app

    def _workspace(self, request: Request) -> Path:
        return Path(self.config.workspace_root) / "episodes" / request.session[SESSION_ID_KEY]

    async def _stage(self, task_id: str) -> Path:
        config = self.config
        if not (config.descriptions_root and config.stage_root):
            raise HTTPException(status_code=500, detail="public_root needs descriptions_root and stage_root")
        async with self.stage_locks.setdefault(task_id, asyncio.Lock()):
            return await asyncio.to_thread(
                stage_task,
                task_id,
                Path(config.public_root),
                Path(config.descriptions_root),
                Path(config.private_root),
                Path(config.stage_root),
            )

    async def seed_session(self, request: Request, body: KaggleSeedSessionRequest) -> KaggleSeedSessionResponse:
        if not TASK_ID.fullmatch(body.task_id):
            raise HTTPException(status_code=400, detail=f"bad task_id {body.task_id!r}")
        self.session_id_to_task[request.session[SESSION_ID_KEY]] = body.task_id
        workspace = self._workspace(request)
        for name in ("code", "submission", "logs", "task/tmp"):
            (workspace / name).mkdir(parents=True, exist_ok=True)
        data_dir = None
        if self.config.public_root:
            data_dir = await self._stage(body.task_id)
            link = workspace / "data"
            if not link.is_symlink():
                link.symlink_to(data_dir, target_is_directory=True)
        return KaggleSeedSessionResponse(
            workspace=str(workspace),
            runs_root=self.config.workspace_root,
            data_dir=None if data_dir is None else str(data_dir),
            stage_root=self.config.stage_root if data_dir is not None else None,
            hide_paths=[self.config.private_root],
        )

    def _limit(self, task_id: str | None) -> int | None:
        """The task's submission byte limit, read once per task from its trusted answers file."""
        if task_id is None:
            return None
        if task_id not in self.submission_limits:
            self.submission_limits[task_id] = submission_limit(Path(self.config.private_root) / task_id)
        return self.submission_limits[task_id]

    def _bounded_copy(self, request: Request, task_id: str | None, target: Path | None) -> tuple[str | None, bool]:
        """(digest, too large). Reads at most the task's limit; an oversized file is not copied."""
        try:
            limit = self._limit(task_id)
        except Exception:  # a broken task: grading reports it as infra_error
            limit = None
        try:
            return _copy_submission(self._workspace(request), target, limit), False
        except SubmissionTooLarge as error:
            return error.digest, True

    async def submission_hash(self, request: Request) -> SubmissionHashResponse:
        task_id = self.session_id_to_task.get(request.session[SESSION_ID_KEY])
        digest, _ = await asyncio.to_thread(self._bounded_copy, request, task_id, None)
        return SubmissionHashResponse(hash=digest)

    async def grade_submission(self, request: Request) -> GradeSubmissionResponse:
        task_id = self.session_id_to_task.get(request.session[SESSION_ID_KEY])
        if task_id is None:
            return GradeSubmissionResponse(hash=None, status="infra_error", reason="session was not seeded")
        with tempfile.TemporaryDirectory() as tmp:
            # Grade a copy, so later writes by the agent cannot change what was scored.
            copy = Path(tmp) / "submission.csv"
            digest, too_large = await asyncio.to_thread(self._bounded_copy, request, task_id, copy)
            if too_large:
                return GradeSubmissionResponse(hash=digest, status="no_credit", reason="submission too large")
            private = Path(self.config.private_root) / task_id
            result = await asyncio.to_thread(grade, copy, private, self.config.anchors_file)
            return GradeSubmissionResponse(hash=digest, **asdict(result))

    async def verify(self, request: Request, body: KaggleVerifyRequest) -> KaggleVerifyResponse:
        """Whole-episode reward: the value of the final file (0.0 on an infra error)."""
        graded = await self.grade_submission(request)
        value = file_value(graded)
        return KaggleVerifyResponse(
            **body.model_dump(), reward=0.0 if value is None else value, grade=graded.model_dump()
        )


if __name__ == "__main__":
    KaggleNOOARLResourcesServer.run_webserver()
