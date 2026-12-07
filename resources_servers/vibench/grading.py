# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""ViBench grading run by the Environment Server that owns the Compose projects."""

import asyncio
import json
import os
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from traceback import format_exc
from typing import Any, Dict, List, Optional
from uuid import UUID

import anyio
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.client import ServerClient, get_response_json, raise_for_status
from nemo_gym.config import ResourcesServerRef


# ViBench's two-phase grading path. run-seed-then-evaluate.py looks like a convenient
# single call, but its build context omits the `seeding/` directory that
# Dockerfile.completed-app requires, so it always dies at `COPY seeding /seeding` -- every
# sibling script creates that directory (run-seed.py:95 makes an empty one). The two-phase
# path is also what ViBench's own results tree drives, and it is the only one that accepts
# --test-assets, which the evaluation agent needs and the builder must never see.
SEED_SCRIPT = Path("_harness/runner/scripts/run-seed.py")
EVALUATE_SCRIPT = Path("_harness/runner/scripts/run-evaluate-post-seeding.py")

# ViBench scores a test plan by having the evaluation agent fill in <pass>/<comment> tags
# after every <skippable> block. populate_results_folder.py does this when it materializes
# the results tree; we do it here because we feed test plans straight from the PRD tree.
_SKIPPABLE_RE = re.compile(r"(<skippable>[^<]*</skippable>)")


_UNSAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _label(*parts: str) -> str:
    """A temp-dir prefix naming the task; row fields are untrusted and may contain path separators."""
    return "-".join(_UNSAFE_LABEL_RE.sub("_", part) for part in parts)


def add_evaluation_tags(test_plan_text: str) -> str:
    """Insert the ``<pass>``/``<comment>`` scaffolding the evaluation agent fills in.

    Raises when a plan contains ``<skippable>`` blocks but none matched: a silent no-op here
    produces a plan the evaluation agent cannot score, which surfaces much later as an
    unexplained zero rather than as a bad test plan.
    """
    tagged, count = _SKIPPABLE_RE.subn(
        lambda m: m.group(1) + "\n<pass>Y/N</pass>\n<comment></comment>", test_plan_text
    )
    if count == 0 and "<skippable" in test_plan_text:
        raise ValueError("test plan has <skippable> blocks but none matched the tagging pattern")
    return tagged


class GraderConfigError(RuntimeError):
    """The grading environment itself is misconfigured.

    Deliberately distinct: per-plan failures are zeroed and reported, but this one applies to
    every plan in every rollout, so zeroing it would produce a full dataset of silent zeros
    that looks like a very bad model.
    """


class VibenchTaskRequest(BaseModel):
    """One task = one (app, artifact) pair. See prepare.py for how rows are generated."""

    app: str
    artifact: str = "mvp"
    # All paths are relative to vibench_repo_root so datasets stay checkout-independent.
    prd_files: List[str]
    test_plans: List[str]
    asset_dirs: List[str] = []
    # Fixtures the evaluation agent uploads while driving the app. Grader-only: never
    # staged into the build sandbox.
    test_assets_dir: Optional[str] = None


class PlanResult(BaseModel):
    test_plan: str
    score: float
    full_points: float
    normalized_score: float
    steps_total: int
    steps_passed: int
    seeding_failed: bool
    error: Optional[str] = None
    duration_s: float


class GradingResult(BaseModel):
    reward: float
    reward_components: dict[str, float]
    build_failed: bool
    seeding_failure_rate: float
    test_plans_graded: int
    test_plans_total: int
    results: list[PlanResult]
    artifact_extraction_time_s: float
    grading_time_s: float


class GradeTicket(BaseModel):
    """An outstanding verification issued by the configured Resources Server."""

    model_config = ConfigDict(extra="forbid")
    token: UUID


class GradeInput(BaseModel):
    task: VibenchTaskRequest
    archive_present: bool


class VibenchGradingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resources_server: ResourcesServerRef
    vibench_repo_root: str
    evaluation_timeout_s: float = Field(default=5400, gt=0)
    cleanup_grace_s: float = Field(default=120, gt=0)
    max_concurrent_test_plans: int = Field(default=2, gt=0)
    vibench_env_file: str | None = None
    grader_model_name: str = "Sonnet_4.5"
    keep_evaluation_artifacts: bool = False


class VibenchGrader:
    """Run the upstream seed and browser evaluation with the environment's Docker daemon."""

    def __init__(self, config: VibenchGradingConfig, client: ServerClient) -> None:
        self.config = config
        self.client = client
        self._cached_grader_env: dict[str, str] | None = None

    async def evaluate(self, ticket: GradeTicket) -> GradingResult:
        # Neither peer accepts an absolute artifact path, a caller-selected server or a command.
        source = self.config.resources_server.name
        payload = ticket.model_dump(mode="json")
        reply = await self.client.post(
            server_name=source,
            url_path="/vibench_grade_input",
            json=payload,
            _control=True,
            _resend_after_disconnect=False,
        )
        await raise_for_status(reply)
        job = GradeInput.model_validate(await get_response_json(reply))
        started = time.time()
        work_dir = Path(tempfile.mkdtemp(prefix=f"vibench-{_label(job.task.app, job.task.artifact)}-"))
        try:
            archive = None
            if job.archive_present:
                stream = await self.client.post(
                    server_name=source, url_path="/vibench_grade_archive", json=payload, _control=True
                )
                async with stream:
                    await raise_for_status(stream)
                    archive = work_dir / "app.tar"
                    async with await anyio.open_file(archive, "wb") as output:
                        async for chunk in stream.content.iter_chunked(1024 * 1024):
                            await output.write(chunk)
            return await self._grade(job.task, archive, work_dir, started)
        finally:
            if not self.config.keep_evaluation_artifacts:
                with anyio.CancelScope(shield=True):
                    await asyncio.to_thread(shutil.rmtree, work_dir, ignore_errors=True)

    @property
    def _repo_root(self) -> Path:
        return Path(self.config.vibench_repo_root).expanduser().resolve()

    @property
    def _vibench_python(self) -> str:
        """ViBench's own interpreter when the checkout has one, else the Gym component's.

        ViBench 1.0's venv is in v1/ since vibench-public 2.0 and at the root before it;
        prepare.py resolves the same checkout this way.
        """
        for candidate in (
            self._repo_root / "v1" / ".venv" / "bin" / "python",
            self._repo_root / ".venv" / "bin" / "python",
        ):
            if candidate.exists():
                return str(candidate)
        return sys.executable

    def _resolve(self, rel_path: str) -> Path:
        """Resolve a dataset path against the ViBench checkout, refusing escapes."""
        candidate = (self._repo_root / rel_path).resolve()
        if not candidate.is_relative_to(self._repo_root):
            raise ValueError(f"Path {rel_path!r} escapes vibench_repo_root")
        return candidate

    def _unpack_artifact(self, artifact: Path, dest: Path) -> None:
        """Unpack the harvested app tarball, refusing members that escape ``dest``.

        The tarball comes out of a sandbox the model controlled, so its members are
        untrusted: a path like ``../../etc`` would otherwise write outside the
        grading directory.
        """
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(artifact) as tar:
            for member in tar.getmembers():
                target = (dest / member.name).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise ValueError(f"Refusing tar member escaping the app dir: {member.name!r}")
                if member.issym() or member.islnk():
                    link_target = (target.parent / member.linkname).resolve()
                    if not link_target.is_relative_to(dest.resolve()):
                        raise ValueError(f"Refusing link escaping the app dir: {member.name!r}")
            # filter="data" is the stdlib's own guard (and the 3.14 default); the explicit
            # checks above stay because they give a named error instead of a generic one.
            tar.extractall(dest, filter="data")

    async def _grader_env(self) -> Dict[str, str]:
        """Environment for ViBench's grading subprocesses.

        The compose template reads AGENT_SEEDING_LLM_* / AGENT_EVALUATION_LLM_* straight out
        of the environment (``${AGENT_LLM_API_KEY:-}`` and friends), and run-seed.py does not
        populate them. Loading the .env alone is not enough: raw provider keys have to be
        mapped onto those variables by ViBench's own env_creator, which is also what supplies
        each grader agent's tool list. Skip it and the seeding agent starts with no model and
        no tools, exits immediately, and the run reports a fully failed seeding rate.

        env_creator is invoked in a subprocess so ViBench's module never has to import into
        this process. Values are secrets and are never logged.
        """
        if self._cached_grader_env is not None:
            return dict(self._cached_grader_env)

        env = dict(os.environ)
        env_file = self.config.vibench_env_file
        if env_file:
            for line in Path(env_file).expanduser().read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                env[key.strip()] = value.strip().strip('"').strip("'")

        scripts_dir = self._repo_root / "_harness" / "runner" / "scripts"
        probe = (
            "import json, sys; sys.path.insert(0, %r); import env_creator; "
            "print(json.dumps(env_creator.get_env_dict(%r)))" % (str(scripts_dir), self.config.grader_model_name)
        )
        proc = await asyncio.create_subprocess_exec(
            self._vibench_python,
            "-c",
            probe,
            cwd=str(self._repo_root),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
        except asyncio.CancelledError:
            with anyio.CancelScope(shield=True):
                await self._terminate_group(proc)
            raise
        except asyncio.TimeoutError:
            # Without this the process survives and is re-spawned for every later plan.
            await self._terminate_group(proc)
            raise GraderConfigError("env_creator timed out after 120s") from None
        if proc.returncode != 0:
            # Failing loudly matters: degrading to an empty grader env makes every plan die
            # inside the container with "LLM API KEYS is not set", which points debugging at
            # credentials rather than at this call.
            # Redact before the message is built: this text reaches PlanResult.error and
            # therefore the committed rollout JSONL, and env_creator's stderr can echo the
            # very environment it was handed.
            detail = self._redact(stderr.decode(errors="replace")[-500:], env)
            raise GraderConfigError(
                f"env_creator failed (rc={proc.returncode}) for grader_model_name="
                f"{self.config.grader_model_name!r}: {detail}"
            )
        env.update({k: str(v) for k, v in json.loads(stdout).items() if v is not None})

        # ViBench's in-container agent validates AGENT_LLM_*, AGENT_SEEDING_LLM_* and
        # AGENT_EVALUATION_LLM_* together and refuses to start if any is unset
        # (_harness/runner/agent/environment.py: "LLM API KEYS is not set"). AGENT_LLM_* is
        # the *builder's* slot, which here is Gym's policy model rather than anything
        # env_creator knows about, so it comes back empty and seeding dies before it runs --
        # despite the seeding agent never using that key. Fill the unused slot from the
        # seeding values to satisfy the check without inventing credentials.
        for suffix in ("API_KEY", "MODEL", "ENDPOINT"):
            if not env.get(f"AGENT_LLM_{suffix}"):
                seeded = env.get(f"AGENT_SEEDING_LLM_{suffix}")
                if seeded:
                    env[f"AGENT_LLM_{suffix}"] = seeded

        self._cached_grader_env = dict(env)
        return env

    @staticmethod
    def _looks_buildable(app_dir: Path) -> bool:
        """Whether the agent produced something the grading stack could even start.

        ViBench's prompt requires setup-environment.sh and start-server.sh, and the seeding
        script invokes them; without either, grading cannot begin whatever the language.
        """
        if not app_dir.is_dir() or not any(app_dir.iterdir()):
            return False
        return (app_dir / "setup-environment.sh").exists() and (app_dir / "start-server.sh").exists()

    def _redact(self, text: str, env: Dict[str, str]) -> str:
        """Strip grader credentials out of captured output.

        Captured stdout is stored in PlanResult.error and ships in the rollout JSONL, which
        gets committed. The env these scripts run with holds AGENT_*_API_KEY, so one `set -x`
        upstream would otherwise put a live key in a public file. Scrubbing at the capture
        point means that cannot happen regardless of what ViBench prints.
        """
        for key, value in env.items():
            if not value or len(value) < 8:
                continue
            if any(marker in key for marker in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")):
                text = text.replace(value, f"<redacted:{key}>")
        return text

    async def _run_vibench_script(self, cmd: List[str], timeout_s: float) -> tuple[int, str]:
        """Run one ViBench grading script, returning (return_code, merged output).

        A timeout is a failed grade, not an exception: one wedged compose stack should score
        zero rather than take the whole rollout down.

        On timeout the process *group* is interrupted rather than terminated; see
        ``_terminate_group``. The wedged-stack case this timeout exists for is exactly when
        postgres, the app, Playwright, the image tag and a port in the 50000-60000 range
        would otherwise leak.
        """
        env = await self._grader_env()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self._repo_root),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception:
            return 1, format_exc()

        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except (asyncio.TimeoutError, asyncio.CancelledError) as error:
            with anyio.CancelScope(shield=True):
                drain = asyncio.create_task(self._drain(proc))
                try:
                    await self._terminate_group(proc)
                finally:
                    drain.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await drain
            if isinstance(error, asyncio.CancelledError):
                raise
            return 1, f"timed out after {timeout_s:g}s: {' '.join(cmd)}"

        code = proc.returncode if proc.returncode is not None else 1
        return code, self._redact((stdout or b"").decode(errors="replace"), env)

    @staticmethod
    async def _drain(proc: Any) -> None:
        """Keep reading stdout so an interrupted script never blocks on a full pipe."""
        with suppress(Exception):
            while await proc.stdout.read(65536):
                pass

    async def _terminate_group(self, proc: Any) -> None:
        """Escalate SIGINT -> SIGTERM -> SIGKILL across the process group.

        SIGINT first, and this ordering is load-bearing. ViBench's grading scripts tear their
        compose project down in a ``finally`` block, and CPython does not unwind ``finally``
        on default SIGTERM -- it dies immediately, leaving postgres, the app, Playwright and
        the network running. SIGINT raises KeyboardInterrupt, which *does* unwind, so the
        script gets to run ``docker-compose down``. A forced-timeout run leaked two
        containers and a network on SIGTERM and cleaned up fully on SIGINT.

        SIGTERM and SIGKILL remain as escalation for anything that ignores the interrupt.
        """
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(os.getpgid(proc.pid), sig)
            # SIGINT needs a real window: cleanup shells out to docker-compose down.
            grace = self.config.cleanup_grace_s if sig is signal.SIGINT else self.config.cleanup_grace_s / 2
            with suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(proc.wait(), timeout=grace)
                if proc.returncode is not None:
                    return

    async def _grade_one_test_plan(
        self,
        app_dir: Path,
        test_plan_rel: str,
        work_dir: Path,
        test_assets_dir: Optional[str],
    ) -> PlanResult:
        """Seed, then evaluate, a single test plan and parse its score.

        Every failure here becomes a zeroed plan rather than an exception: one unreadable
        plan file or one truncated evaluation-finished.json would otherwise 500 /verify and
        lose the whole rollout, including the plans that graded fine.
        """
        started = time.time()
        name = Path(test_plan_rel).stem
        out_dir = work_dir / name

        def fail(seeding_failed: bool, error: str) -> PlanResult:
            return PlanResult(
                test_plan=name,
                score=0.0,
                full_points=0.0,
                normalized_score=0.0,
                steps_total=0,
                steps_passed=0,
                seeding_failed=seeding_failed,
                error=error,
                duration_s=time.time() - started,
            )

        deadline = started + self.config.evaluation_timeout_s

        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            plan_path = out_dir / "test-plan.txt"
            plan_path.write_text(add_evaluation_tags(self._resolve(test_plan_rel).read_text()))
        except Exception:
            return fail(seeding_failed=False, error=format_exc())

        seed_dir = out_dir / "seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        code, log = await self._run_vibench_script(
            [
                self._vibench_python,
                str(self._repo_root / SEED_SCRIPT),
                "--app-dir",
                str(app_dir),
                "--test-plan",
                str(plan_path),
                "--output-dir",
                str(seed_dir),
            ],
            timeout_s=max(1.0, deadline - time.time()),
        )
        # ViBench refuses to evaluate an app it could not seed; that is a real zero, tracked
        # separately from a bad build so aggregate metrics can tell them apart.
        if code != 0 or not (seed_dir / "seeding").is_dir():
            return fail(seeding_failed=True, error=log[-2000:])

        evaluate_cmd = [
            self._vibench_python,
            str(self._repo_root / EVALUATE_SCRIPT),
            "--app-dir",
            str(app_dir),
            "--seeding",
            str(seed_dir / "seeding"),
            "--test-plan",
            str(plan_path),
            "--output-dir",
            str(out_dir),
        ]
        if test_assets_dir:
            # The evaluation agent uploads these during the run. They are deliberately never
            # staged into the build sandbox.
            evaluate_cmd += ["--test-assets", str(self._resolve(test_assets_dir))]

        code, log = await self._run_vibench_script(evaluate_cmd, timeout_s=max(1.0, deadline - time.time()))

        report_path = out_dir / "evaluation-finished.json"
        if not report_path.exists():
            # Seeding already succeeded to get here, so this is an evaluation failure.
            # Reporting it as a seeding failure would point debugging at the wrong stage --
            # which is exactly what it did the first time this fired.
            return fail(seeding_failed=False, error=log[-4000:])

        try:
            data = json.loads(report_path.read_text())
            score = float(data.get("score", 0) or 0)
            full_points = float(data.get("full_points", 0) or 0)
            steps = data.get("steps", []) or []
        except Exception:
            # A truncated or malformed scorecard is a failed grade, not a crashed rollout.
            return fail(seeding_failed=False, error=format_exc())

        if not self.config.keep_evaluation_artifacts:
            shutil.rmtree(out_dir, ignore_errors=True)

        return PlanResult(
            test_plan=name,
            score=score,
            full_points=full_points,
            normalized_score=(score / full_points) if full_points > 0 else 0.0,
            steps_total=len(steps),
            steps_passed=sum(1 for s in steps if (s.get("points", 0) or 0) > 0),
            seeding_failed=False,
            duration_s=time.time() - started,
        )

    async def _grade(
        self, body: VibenchTaskRequest, archive: Optional[Path], work_dir: Path, started: float
    ) -> GradingResult:
        app_dir = work_dir / "app"
        build_failed = False
        if archive is None:
            # The model left nothing to archive, or the legacy relay sent no usable tarball.
            build_failed = True
        else:
            try:
                await asyncio.to_thread(self._unpack_artifact, archive, app_dir)
            except Exception:
                print(f"Failed to unpack the app of {body.app}/{body.artifact}", format_exc(), file=sys.stderr)
                build_failed = True

        # An agent that produced nothing runnable is a build failure, not a 0-scoring app.
        # The contract is the two scripts ViBench's prompt requires and its grading stack
        # invokes -- not package.json, which would misjudge any app that is not Node.
        if not build_failed and not self._looks_buildable(app_dir):
            build_failed = True
        artifact_extraction_time_s = time.time() - started

        results: List[PlanResult] = []
        grading_started = time.time()
        if not build_failed:
            semaphore = asyncio.Semaphore(self.config.max_concurrent_test_plans)

            async def run(plan: str) -> PlanResult:
                async with semaphore:
                    return await self._grade_one_test_plan(app_dir, plan, work_dir, body.test_assets_dir)

            gathered = await asyncio.gather(*(run(p) for p in body.test_plans), return_exceptions=True)
            # A misconfigured grading environment affects every plan and every rollout;
            # zeroing it would yield a whole dataset of silent zeros.
            for outcome in gathered:
                if isinstance(outcome, GraderConfigError):
                    raise outcome
            results = [
                r
                if isinstance(r, PlanResult)
                else PlanResult(
                    test_plan=Path(plan).stem,
                    score=0.0,
                    full_points=0.0,
                    normalized_score=0.0,
                    steps_total=0,
                    steps_passed=0,
                    seeding_failed=False,
                    error=f"{type(r).__name__}: {r}",
                    duration_s=0.0,
                )
                for plan, r in zip(body.test_plans, gathered)
            ]
        grading_time_s = time.time() - grading_started

        total = len(body.test_plans)
        graded = [r for r in results if not r.seeding_failed and r.error is None]
        # Every test plan counts toward the denominator: a build that cannot be seeded
        # scores zero rather than being silently dropped from the average.
        reward = (sum(r.normalized_score for r in results) / total) if total else 0.0

        return GradingResult(
            reward=reward,
            reward_components={r.test_plan: r.normalized_score for r in results},
            build_failed=build_failed,
            seeding_failure_rate=(sum(1 for r in results if r.seeding_failed) / total) if total else 0.0,
            test_plans_graded=len(graded),
            test_plans_total=total,
            results=results,
            artifact_extraction_time_s=artifact_extraction_time_s,
            grading_time_s=grading_time_s,
        )


def register_vibench_grading(app: FastAPI, config: VibenchGradingConfig, client: ServerClient) -> FastAPI:
    """Install the grading route on the Environment Server alongside its episode route."""
    grader = VibenchGrader(config, client)
    app.post("/vibench_grade")(grader.evaluate)
    return app
