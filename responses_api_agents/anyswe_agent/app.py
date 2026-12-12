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
import asyncio
import base64
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import tarfile
import tempfile
import time
import uuid
from asyncio import Semaphore
from pathlib import Path
from subprocess import Popen
from traceback import format_exc
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field

from nemo_gym import PARENT_DIR
from nemo_gym.agents import BaseResponsesAPIAgentConfig, Body, SimpleResponsesAPIAgent
from nemo_gym.client import apply_rollout_prefix
from nemo_gym.config import ModelServerRef, get_first_server_config_dict
from nemo_gym.config.harness_version import agent_bundle_pin, agent_launch_settings
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    MODEL_CONTEXT_LIMIT,
    PROVIDER_UNAVAILABLE,
    FailureBoundary,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NgFailureEvent,
    observe_failure,
)
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxCreateError,
    SandboxResources,
    SandboxSpec,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


# Grading files live in the sandbox's own /sandbox staging directory, apart from provider-shared paths.
# Apptainer's --no-home preserves the image's home but does not isolate the host-bound /tmp; concurrent graders
# would still overwrite each other's eval scripts there.
_GRADING_DIR = "/sandbox"
_GRADING_PATCH = f"{_GRADING_DIR}/patch.diff"
_GRADING_SCRIPT = f"{_GRADING_DIR}/anyswe_eval.sh"
_GRADING_TMPDIR_SETUP = f"mkdir -p {_GRADING_DIR}/tmp && export TMPDIR={_GRADING_DIR}/tmp\n"


class SWEBenchMetrics(BaseModel):
    resolved: Optional[bool] = None
    patch_exists: Optional[bool] = None
    model_patch: Optional[str] = None

    agent_timed_out: Optional[bool] = None
    agent_error_kind: Optional[str] = None
    eval_timed_out: Optional[bool] = None
    error_kind: Optional[str] = None
    mask_sample: Optional[bool] = None
    failure_kind: Optional[str] = None
    failure_reason: Optional[str] = None

    agent_run_time: Optional[float] = None


class AnySweRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


def update_metrics(metrics_fpath: Path, update_dict: Dict[str, Any]) -> None:
    existing = {k: v for k, v in json.loads(metrics_fpath.read_text()).items() if v is not None}
    update = {k: v for k, v in update_dict.items() if v is not None}
    metrics_fpath.write_text(json.dumps(existing | update))


def _model_url_for_rollout(model_url: str, rollout_id: Optional[str]) -> str:
    return apply_rollout_prefix(model_url, rollout_id) if model_url else model_url


def _model_name(params: "AnySweInstanceConfig") -> str:
    """The model name the harness is given and the response reports.

    ``model`` is optional in a ``/run`` body (rows from ``prepare.py`` omit it), but ``NeMoGymResponse.model`` is a
    required string. Both places use the same fallback so the reported name is the one the harness actually sent.
    """
    return params.body.model or "model"


def _safe_config_json(params: "AnySweInstanceConfig", indent: Optional[int] = None) -> str:
    def redact(value: Any, key: str = "") -> Any:
        normalized = key.lower()
        if (
            any(s in normalized for s in ("api_key", "apikey", "secret", "password"))
            or normalized == "token"
            or normalized.endswith("_token")
        ):
            return "***"
        if isinstance(value, dict):
            return {k: redact(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [redact(v) for v in value]
        return value

    d = json.loads(params.model_dump_json())
    d.pop("agent_runtime_source", None)
    d.pop("agent_deps_url", None)
    return json.dumps(redact(d), indent=indent)


def _resolve_sandbox_provider(sandbox_provider: str | Dict[str, Any], named_configs: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the provider config; Apptainer sandboxes always start with ``--no-home``.

    By default ``apptainer instance start`` bind-mounts the invoking user's home into every instance. When the Gym
    server runs as root, the usual case inside a training container, that home is ``/root``, so the server's ``/root``
    replaces the task image's ``/root`` in every sandbox on the node. Task images keep toolchains there: R2E-Gym
    images symlink ``/testbed/.venv/bin/python`` into ``/root/.local/share/uv/python/...``, which then dangles for
    both the agent and the grader ("No such file or directory"). Files the agent or grader writes under ``/root`` also
    land in the server's home and are visible to every other sandbox on the node. anyswe never needs the host home
    (the agent runs with ``HOME=/sandbox/home``), so ``--no-home`` is added to ``create.extra_start_args``. Other
    providers are returned unchanged.
    """
    provider = resolve_provider_config(sandbox_provider, named_configs)
    if "apptainer" not in provider:
        return provider
    apptainer = dict(provider["apptainer"] or {})
    create = apptainer.get("create") or {}
    if dataclasses.is_dataclass(create):
        create = dataclasses.asdict(create)
    create = dict(create)
    start_args = list(create.get("extra_start_args") or [])
    if "--no-home" not in start_args:
        start_args.append("--no-home")
    create["extra_start_args"] = start_args
    apptainer["create"] = create
    return {"apptainer": apptainer}


def _classify_agent_error(error: str) -> Optional[str]:
    text = error.lower()
    if "maximum iteration" in text or "max iterations" in text or "max_turns" in text:
        return "max_iteration"
    if "contextwindow" in text or "context window" in text:
        return "context_window"
    if "stuck in a loop" in text:
        return "stuck_in_loop"
    return "other" if text.strip() else None


def _should_mask_sample(
    resolved: bool,
    agent_error_kind: Optional[str],
    agent_timed_out: bool,
    error_kind: Optional[str],
) -> bool:
    return bool(
        (resolved and agent_error_kind in ("max_iteration", "context_window"))
        or agent_timed_out
        or error_kind in ("eval_timeout", "sandbox")
    )


RUNTIME_MISSING = "anyswe_agent:runtime_missing"
SETUP_FAILED = "anyswe_agent:setup_failed"


class _RuntimeMissingError(RuntimeError):
    """The task image lacks the agent runtime: a configuration error, not a provider failure."""


class _RuntimeSetupError(RuntimeError):
    """A completed setup command reported that the agent runtime cannot be set up (for example a bad archive)."""


def _setup_command_failed(result: Any) -> bool:
    """Whether a setup ``exec`` completed and reported a failure.

    An ``error_type`` (timeout, sandbox) means the command did not complete, so its exit code says nothing about
    the setup; that is a sandbox failure, raised as a plain error that keeps the ``provider_unavailable`` default.
    """
    if result.error_type is not None:
        raise RuntimeError(f"the sandbox could not run the setup command ({result.error_type})")
    return result.return_code != 0


def _masked_failure_kind(
    resolved: bool,
    agent_error_kind: Optional[str],
    agent_timed_out: bool,
    error_kind: Optional[str],
    sandbox_failure_kind: Optional[str] = None,
) -> Optional[str]:
    """The ``failure_kind`` of a masked sample, or None when ``_should_mask_sample`` does not mask it.

    A sandbox failure keeps the kind its event carried and is a ``provider_unavailable`` otherwise.
    """
    if error_kind == "sandbox":
        return sandbox_failure_kind or PROVIDER_UNAVAILABLE
    if agent_timed_out:
        return AGENT_TIMEOUT
    if error_kind == "eval_timeout":
        return "anyswe_agent:eval_timeout"
    if resolved and agent_error_kind == "max_iteration":
        return AGENT_LIMIT
    if resolved and agent_error_kind == "context_window":
        return MODEL_CONTEXT_LIMIT
    return None


def _dataset_family(dataset_name: str) -> str:
    if "R2E-Gym" in dataset_name:
        return "r2e"
    if "SWE-bench_Multilingual" in dataset_name:
        return "swebench_multilingual"
    return "swebench"


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            return list(json.loads(value))
        except json.JSONDecodeError:
            return [value] if value else []
    return list(value or [])


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TEST_STATUSES = ("PASSED", "FAILED", "ERROR", "XFAIL", "SKIPPED")
_VERBOSE_TEST_LINE = re.compile(r"^(\S+::\S.*?)\s+(PASSED|FAILED|ERROR|XFAIL|SKIPPED)(?:\s+\[\s*\d+%\])?$")


def _r2e_test_aliases(name: str) -> list[str]:
    """Return the spellings under which one test may be listed.

    pytest's ``-rA`` summary prints node ids (``r2e_tests/test_core.py::TestMaskedArray::test_basic``) while R2E's
    expected-output maps (and FAIL_TO_PASS lists derived from them) use unittest-style ``TestMaskedArray.test_basic``.
    Expose the node id, the ``file::Class::method`` form without the directory, the ``Class.method`` form, and the
    bare method name. These are aliases of the recorded test, not permission to discard a required test's class or
    file. Parameter IDs stay intact even when they contain dots, spaces, or ``::``.
    """
    name = _ANSI_ESCAPE.sub("", name).strip()
    aliases = [name]
    test, bracket, parameter = name.partition("[")
    suffix = bracket + parameter
    if "::" in test:
        parts = test.split("::")
        aliases.append("::".join([parts[0].rsplit("/", 1)[-1], *parts[1:]]) + suffix)
        aliases.append(".".join(parts[1:]) + suffix)
        aliases.append(parts[-1] + suffix)
    elif "." in test:
        aliases.append(test.rsplit(".", 1)[-1] + suffix)
    return list(dict.fromkeys(aliases))


def _record_test_status(statuses: Dict[str, Dict[str, str]], test: str, status: str) -> None:
    test = _ANSI_ESCAPE.sub("", test).strip()
    for alias in _r2e_test_aliases(test):
        matches = statuses.setdefault(alias, {})
        # Keep concrete identities separate so a shortened name cannot hide mixed outcomes. A failing result for the
        # same identity takes precedence over PASSED/XFAIL in either verbose output or the later summary.
        # SKIPPED is the weakest record: pytest prints one node id twice when a data-driven case exists in two
        # files (mypy's suites), once SKIPPED and once PASSED in either order, and a SKIPPED that stuck graded
        # such passing patches 0.
        current = matches.get(test)
        if current is None or current == "SKIPPED" or (current in ("PASSED", "XFAIL") and status != "SKIPPED"):
            matches[test] = status


def _r2e_summary_test_name(text: str, known_tests: set[str]) -> str:
    """Remove pytest's failure explanation without truncating a parameter ID containing `` - ``."""
    # PASSED and verbose lines expose the complete identity without a diagnostic suffix.
    # Prefer those identities: arbitrary parameter IDs need not have balanced brackets.
    if text in known_tests:
        return text
    end = len(text)
    while (separator := text.rfind(" - ", 0, end)) >= 0:
        candidate = text[:separator].strip()
        if candidate in known_tests:
            return candidate
        end = separator
    depth = 0
    for i, character in enumerate(text):
        if character == "[":
            depth += 1
        elif character == "]":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(" - ", i):
            return text[:i].strip()
    return text.strip()


def _r2e_resolved(instance: Dict[str, Any], log: str) -> bool:
    statuses: Dict[str, Dict[str, str]] = {}
    lines = [_ANSI_ESCAPE.sub("", line).strip() for line in log.splitlines()]
    known_tests = set()
    for line in lines:
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and fields[0] == "PASSED":
            known_tests.add(fields[1])
        if verbose := _VERBOSE_TEST_LINE.match(line):
            known_tests.add(verbose.group(1))
    for line in lines:
        fields = line.split(maxsplit=1)
        if len(fields) > 1 and fields[0] in _TEST_STATUSES:
            # PASSED lines have no diagnostic suffix. Parameter IDs are arbitrary text, including unmatched
            # brackets and " - ", so parsing them as a failure explanation loses valid identities.
            name = fields[1] if fields[0] == "PASSED" else _r2e_summary_test_name(fields[1], known_tests)
            _record_test_status(statuses, name, fields[0])
            continue
        # pytest's verbose per-test line "<node id> STATUS [ 42%]", for runners that suppress the -rA summary.
        verbose = _VERBOSE_TEST_LINE.match(line)
        if verbose:
            _record_test_status(statuses, verbose.group(1), verbose.group(2))
    required = _as_list(instance.get("FAIL_TO_PASS") or instance.get("fail_to_pass"))
    required += _as_list(instance.get("PASS_TO_PASS") or instance.get("pass_to_pass"))

    def status_of(test: str) -> Optional[str]:
        # Match the requirement as supplied. Falling back from TestA.test_x to test_x could reward a different
        # class's passing test even when the required test never ran.
        matches = statuses.get(_ANSI_ESCAPE.sub("", test).strip(), {})
        outcomes = set(matches.values())
        return next(iter(outcomes)) if len(outcomes) == 1 else None

    # Like swebench's grading, an expected failure (XFAIL) counts as passing.
    return bool(required) and all(status_of(test) in ("PASSED", "XFAIL") for test in required)


def _r2e_parse_log_pytest(log: str) -> Dict[str, str]:
    """Read R2E's short-summary map using its established, lossy key encoding.

    File names are dropped, all ``::`` separators become dots (including inside parameter IDs), and failure
    explanations are truncated at `` - ``. Keep the last reported phase, including a teardown ERROR after PASSED.
    """
    statuses: Dict[str, str] = {}
    if not log or "short test summary info" not in log:
        return statuses
    for line in log.split("short test summary info")[1].splitlines():
        fields = _ANSI_ESCAPE.sub("", line).strip().split(maxsplit=1)
        if len(fields) != 2 or fields[0] not in ("PASSED", "FAILED", "ERROR"):
            continue
        status, text = fields
        name = ".".join(text.split("::")[1:])
        if status != "PASSED":
            name = name.split(" - ")[0]
        statuses[name] = status
    return statuses


def _r2e_expected_resolved(expected_output_json: Any, log: str) -> bool:
    """R2E-Gym's expected-map reward rule, including expected FAILED and ERROR outcomes.

    Preserve the upstream serialized key schema on both sides. Its truncation can alias parameter IDs;
    recovering those identities requires a dataset format change, not a different observed-log normalization.
    """
    if isinstance(expected_output_json, str):
        expected_output_json = json.loads(expected_output_json)
    parsed = {_ANSI_ESCAPE.sub("", k): v for k, v in _r2e_parse_log_pytest(log).items()}
    expected = {_ANSI_ESCAPE.sub("", k): v for k, v in dict(expected_output_json or {}).items()}
    parsed = {k.split(" - ")[0]: parsed[k] for k in sorted(parsed)}
    expected = {k.split(" - ")[0]: expected[k] for k in sorted(expected)}
    return bool(expected) and "" not in expected and parsed == expected


class AnySweAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: Optional[ModelServerRef] = None

    agent_server_module: str = Field(
        description="Import path to the agent module, e.g. responses_api_agents.hermes_agent.app"
    )
    agent_server_class: str = Field(description="Agent class name, e.g. HermesAgent")
    agent_config_class: str = Field(description="Agent config class name, e.g. HermesAgentConfig")
    agent_kwargs: Dict[str, Any] = Field(default_factory=dict)

    container_formatter: str | list[str] = Field(
        description=(
            "Task image template, formatted with the row's instance_id. Either an OCI image "
            "(e.g. swebench/sweb.eval.x86_64.{instance_id}) or one or more local Apptainer .sif path templates "
            "(e.g. /images/r2e_gym/{instance_id}.sif). A .sif template takes precedence over the row's image."
        )
    )
    sandbox_provider: str | Dict[str, Any] = "sandbox"
    sandbox_spec: Dict[str, Any] = Field(default_factory=dict)
    sandbox_model_base_url: Optional[str] = None
    # Applied to the agent box only; grading boxes keep their network to fetch test deps.
    agent_network_policy: Optional[Dict[str, Any]] = None
    agent_runtime_source: str = "baked"
    # Seconds allowed to download agent_deps_url into the box.
    agent_runtime_fetch_timeout_s: int = 600
    swebench_tests_timeout: int = 1800
    swebench_agent_timeout: int = 2700
    save_eval_output: bool = False
    concurrency: int = 256
    # Drop branches, tags and remotes beyond HEAD so the upstream fix is not in `git log --all`.
    sanitize_repo_git: bool = True


class AnySweServerConfig(BaseModel):
    run_session_id: str
    base_results_dir: Path
    model_server_url: str
    agent_deps_archive: Optional[Path] = None
    agent_deps_url: Optional[str] = None
    resolved_sandbox_provider: Dict[str, Any]
    sandbox_default_metadata: Dict[str, Any]


class AnySweInstanceConfig(AnySweAgentConfig, AnySweServerConfig):
    problem_info: Dict[str, Any]
    body: NeMoGymResponseCreateParamsNonStreaming
    persistent_dir: Path
    metrics_fpath: Path
    container: str
    mask_sample: bool = False

    @property
    def instance_id(self) -> str:
        return self.problem_info["instance_id"]


class AnySweVerifyResponse(SWEBenchMetrics, BaseVerifyResponse):
    instance_config: Dict[str, Any]

    # `SWEBenchMetrics` declares `mask_sample` too, to parse the metrics file where the key
    # may be absent, and it wins the MRO. Restate the contract field so a consumer reading
    # this response's schema sees the contract's type, default and description.
    mask_sample: bool = BaseVerifyResponse.model_fields["mask_sample"]
    # The same holds for the failure fields `SWEBenchMetrics` declares to parse the metrics file.
    failure_kind: Optional[str] = BaseVerifyResponse.model_fields["failure_kind"]
    failure_reason: Optional[str] = BaseVerifyResponse.model_fields["failure_reason"]


def _pack_runtime(deps_dir: Path, archive_path: Path) -> None:
    """Atomically (re)write the runtime archive.

    Several servers may rebuild the archive from one checkout at once. Each writes its own temp file, so one
    process's ``replace()`` never finds its file already moved by another; the last writer wins.
    """
    temporary = archive_path.with_name(f"{archive_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
            archive.add(deps_dir, arcname=".")
        temporary.replace(archive_path)
    finally:
        temporary.unlink(missing_ok=True)


class GymAgentHarnessProcessor(BaseModel):
    config: Any

    @property
    def _agent_key(self) -> str:
        return self.config.agent_server_module.split(".")[-2]

    def _recipe(self) -> str:
        """Hash of everything that goes into the runtime bundle; a change triggers a rebuild."""
        scripts = Path(__file__).parent / "setup_scripts"
        sources = (
            scripts / f"{self._agent_key}_deps.sh",
            scripts / "_portable_python.sh",
            PARENT_DIR / "responses_api_agents" / self._agent_key / "pyproject.toml",
            PARENT_DIR / "responses_api_agents" / self._agent_key / "uv.lock",
            *sorted((PARENT_DIR / "responses_api_agents" / self._agent_key).glob("*.py")),
            # The bundle carries its own copy of nemo_gym, so library changes must rebuild it too.
            *sorted((PARENT_DIR / "nemo_gym").rglob("*.py")),
            PARENT_DIR / "pyproject.toml",
            PARENT_DIR / "uv.lock",
            PARENT_DIR / "setup.py",
        )
        return hashlib.sha256(b"".join(path.read_bytes() for path in sources if path.exists())).hexdigest()

    def setup(self) -> Path:
        suffix, install_env = agent_bundle_pin(self._agent_key, self.config.agent_kwargs)
        deps_dir = Path(__file__).parent / f"anyswe_{self._agent_key}{suffix}_deps"
        sentinel = deps_dir / ".installed"
        script = Path(__file__).parent / "setup_scripts" / f"{self._agent_key}_deps.sh"
        recipe = self._recipe()
        if sentinel.exists() and sentinel.read_text().strip() == recipe:
            return deps_dir

        lock = deps_dir.parent / f".{deps_dir.name}.lockdir"
        while True:
            try:
                lock.mkdir(exist_ok=False)
                break
            except FileExistsError:
                if time.time() - lock.stat().st_mtime > 3600:
                    shutil.rmtree(lock, ignore_errors=True)
                else:
                    time.sleep(5)

        try:
            if sentinel.exists() and sentinel.read_text().strip() == recipe:
                return deps_dir
            if not script.exists():
                raise ValueError(f"missing agent runtime setup script: {script}")
            deps_dir.mkdir(parents=True, exist_ok=True)
            proc = Popen(
                ["bash", str(script)],
                env={**os.environ, "DEPS_DIR": str(deps_dir), "NEMO_GYM_ROOT": str(PARENT_DIR), **install_env},
            )
            if proc.wait() != 0:
                raise RuntimeError(f"agent runtime setup failed: {script}")
            sentinel.write_text(recipe)
            return deps_dir
        finally:
            shutil.rmtree(lock, ignore_errors=True)

    def write_runner(self) -> None:
        cfg: AnySweInstanceConfig = self.config

        (cfg.persistent_dir / "instruction.txt").write_text(cfg.problem_info.get("problem_statement", ""))
        runner = Path(__file__).with_name("agent_runner.py").read_text()
        (cfg.persistent_dir / "agent_runner.py").write_text(runner)


class AnySweAgent(SimpleResponsesAPIAgent):
    """Runs a Gym agent in each task container."""

    config: AnySweAgentConfig
    model_config = ConfigDict(arbitrary_types_allowed=True)

    _sem: Optional[Semaphore] = None
    _server: Optional[AnySweServerConfig] = None

    def model_post_init(self, context: Any) -> None:
        self._sem = Semaphore(self.config.concurrency)

        model_url = self.config.sandbox_model_base_url or ""
        if self.config.model_server is not None:
            model_cfg = get_first_server_config_dict(
                self.server_client.global_config_dict, self.config.model_server.name
            )
            if not model_url:
                model_url = self.server_client._build_server_base_url(model_cfg)

        workspace = Path(__file__).parent
        agent_deps_archive = None
        agent_deps_url = None
        if self.config.agent_runtime_source == "auto":
            agent_deps_dir = GymAgentHarnessProcessor(config=self.config).setup()
            agent_deps_archive = workspace / f".{agent_deps_dir.name}.tar.gz"
            sentinel = agent_deps_dir / ".installed"
            if not agent_deps_archive.exists() or agent_deps_archive.stat().st_mtime < sentinel.stat().st_mtime:
                _pack_runtime(agent_deps_dir, agent_deps_archive)
        elif self.config.agent_runtime_source != "baked":
            if "://" in self.config.agent_runtime_source:
                agent_deps_url = self.config.agent_runtime_source
            else:
                agent_deps_archive = Path(self.config.agent_runtime_source).expanduser()
                if not agent_deps_archive.is_file():
                    raise ValueError(f"agent runtime archive not found: {agent_deps_archive}")
        session_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"

        self._server = AnySweServerConfig(
            run_session_id=session_id,
            base_results_dir=workspace / f"anyswe_results_{session_id}",
            model_server_url=model_url,
            agent_deps_archive=agent_deps_archive,
            agent_deps_url=agent_deps_url,
            resolved_sandbox_provider=_resolve_sandbox_provider(
                self.config.sandbox_provider, self.server_client.global_config_dict
            ),
            sandbox_default_metadata=resolve_provider_metadata(
                self.config.sandbox_provider, self.server_client.global_config_dict
            ),
        )
        super().model_post_init(context)

    @staticmethod
    def _sif_candidates(instance_id: str, dataset_name: str) -> list[str]:
        """Image names to try for one instance, following swe_agents' naming conventions.

        The raw id first, then R2E-Gym's ``<repo>_final_<hash>``, then the ``__`` to ``_1776_`` / ``_s_``
        rewrites (original case, then lowercase).
        """
        candidates = [instance_id]
        if "R2E-Gym" in dataset_name:
            candidates.append(re.sub(r"[^_]+__([^-]+)-", lambda m: m.group(1).lower() + "_final_", instance_id))
        for replacement in ("_1776_", "_s_"):
            replaced = instance_id.replace("__", replacement)
            candidates.extend([replaced, replaced.lower()])
        return list(dict.fromkeys(candidates))

    @classmethod
    def _sandbox_sif(cls, problem_info: Dict[str, Any], formatters: list[str]) -> str:
        # Exact names only: a glob such as "{instance_id}*.sif" would resolve psf__requests-1142 to
        # psf__requests-11420.sif. Put any fixed prefix or suffix in the template instead.
        instance_id = problem_info["instance_id"]
        candidates = cls._sif_candidates(instance_id, str(problem_info.get("dataset_name", "")))
        tried = [formatter.format(instance_id=candidate) for formatter in formatters for candidate in candidates]
        for path in tried:
            if Path(path).exists():
                return path
        raise FileNotFoundError(f"no .sif image found for instance {instance_id!r}; tried {tried}")

    @classmethod
    def _sandbox_image(cls, problem_info: Dict[str, Any]) -> str:
        instance = problem_info.get("instance_dict", {})
        instance = json.loads(instance) if isinstance(instance, str) else instance
        formatters = problem_info.get("container_formatter") or []
        formatters = [formatters] if isinstance(formatters, str) else list(formatters)
        explicit_sif = problem_info.get("sif_path") or instance.get("sif_path")
        if explicit_sif:
            if not Path(str(explicit_sif)).exists():
                raise FileNotFoundError(f"sif_path does not exist: {explicit_sif}")
            return str(explicit_sif)
        # Local .sif images win over the row's image, so rollouts never pull it from a registry.
        sif_formatters = [formatter for formatter in formatters if formatter.endswith(".sif")]
        if sif_formatters:
            return cls._sandbox_sif(problem_info, sif_formatters)
        explicit_image = problem_info.get("image") or instance.get("image") or instance.get("docker_image")
        if explicit_image:
            return str(explicit_image).removeprefix("docker://")
        if not formatters:
            raise ValueError("container_formatter is required when the row carries no image")
        formatter = formatters[0].removeprefix("docker://")
        instance_id = problem_info["instance_id"].replace("__", "_1776_").lower()
        image = formatter.format(instance_id=instance_id)
        if ":" not in image.rsplit("/", 1)[-1]:
            image += ":latest"
        return image

    @staticmethod
    def _sandbox_spec(
        params: AnySweInstanceConfig,
        *,
        files: Optional[Dict[str, str]] = None,
        agent: bool = False,
    ) -> SandboxSpec:
        config = dict(params.sandbox_spec)
        provider_options = dict(config.pop("provider_options", {}))
        if agent and params.agent_network_policy:
            if "opensandbox" not in params.resolved_sandbox_provider:
                raise ValueError("agent_network_policy requires the opensandbox sandbox provider")
            provider_options["network_policy"] = dict(params.agent_network_policy)
        metadata = {
            **params.sandbox_default_metadata,
            **config.pop("metadata", {}),
            "nemo_gym_agent": "anyswe_agent",
            "instance_id": params.instance_id[:63],
        }
        return SandboxSpec(
            image=params.container,
            ttl_s=config.pop("ttl_s", params.swebench_agent_timeout + params.swebench_tests_timeout + 600),
            ready_timeout_s=config.pop("ready_timeout_s", 1200),
            workdir=config.pop("workdir", "/testbed"),
            env=config.pop("env", {}),
            files=files or {},
            metadata=metadata,
            resources=SandboxResources.from_mapping(config.pop("resources", {})),
            entrypoint=config.pop("entrypoint", None),
            provider_options=provider_options,
        )

    @staticmethod
    def _sandbox_agent_env(params: AnySweInstanceConfig, *, runtime_dir: str = "/agent_deps_mount") -> Dict[str, str]:
        sampling = {
            key: getattr(params.body, key)
            for key in ("temperature", "top_p", "max_output_tokens")
            if getattr(params.body, key, None) is not None
        }
        model_name = _model_name(params)
        kwargs, launch_env = agent_launch_settings(
            params.agent_server_module,
            params.agent_kwargs,
            runtime_dir=runtime_dir,
            runtime_source=params.agent_runtime_source,
        )
        return {
            **launch_env,
            "NGSWE_AGENT_DEPS_DIR": runtime_dir,
            "NGSWE_MODEL_NAME": model_name,
            "NGSWE_MODEL_URL": params.model_server_url,
            "NGSWE_AGENT_MODULE": params.agent_server_module,
            "NGSWE_AGENT_CLASS": params.agent_server_class,
            "NGSWE_AGENT_CONFIG_CLASS": params.agent_config_class,
            "NGSWE_AGENT_KWARGS_B64": base64.b64encode(json.dumps(kwargs).encode()).decode(),
            "NGSWE_SAMPLING_B64": base64.b64encode(json.dumps(sampling).encode()).decode(),
        }

    @staticmethod
    def _instance_dict(params: AnySweInstanceConfig) -> Dict[str, Any]:
        value = params.problem_info["instance_dict"]
        return json.loads(value) if isinstance(value, str) else dict(value)

    @staticmethod
    def _r2e_test_setup_script(repo_path: str = "/testbed", tests_path: str = "/r2e_tests") -> str:
        """Put R2E-Gym's hidden tests where the image's ``run_tests.sh`` looks for them.

        R2E-Gym images ship the tests at ``/r2e_tests``, while ``/testbed/run_tests.sh`` runs
        ``.venv/bin/python -m pytest -rA r2e_tests`` from the repository. R2E-Gym's own runtime links the
        directory into the repository before it runs the tests (``DockerRuntime.setup_env``); without that
        step pytest stops with "file or directory not found: r2e_tests" and no patch can resolve.
        Images that already have the tests in the repository are left alone.
        """
        repo_tests = shlex.quote(f"{repo_path.rstrip('/')}/r2e_tests")
        tests = shlex.quote(tests_path)
        return (
            f"if [ ! -e {repo_tests} ] && [ -d {tests} ]; then "
            f"ln -s {tests} {repo_tests} && echo '>>>>> Linked {tests_path} into {repo_path}'; fi\n"
        )

    @staticmethod
    def _apply_patch_script() -> str:
        return (
            "cd /testbed && "
            f"if git apply --verbose {_GRADING_PATCH} || "
            f"git apply --verbose --reject {_GRADING_PATCH} || "
            f"patch --batch --fuzz=5 -p1 -i {_GRADING_PATCH}; then "
            "echo '>>>>> Applied Patch'; else "
            "echo '>>>>> Patch Apply Failed'; exit 1; fi\n"
        )

    @staticmethod
    def _stage_patch(params: AnySweInstanceConfig, patch: bytes) -> Path:
        """Write the patch, byte for byte plus the trailing newline ``git apply`` wants, for ``sandbox.upload``.

        ``SandboxSpec.files`` holds text, so a diff of a CRLF or non-UTF-8 file would not survive it unchanged.
        """
        staged = params.persistent_dir / "patch.apply.diff"
        staged.write_bytes(patch if patch.endswith(b"\n") else patch + b"\n")
        return staged

    async def _grade_sandbox_patch(self, params: AnySweInstanceConfig, patch: bytes) -> tuple[bool, Optional[str]]:
        if _dataset_family(params.problem_info.get("dataset_name", "")) == "r2e":
            return await self._grade_r2e_patch(params, patch)

        from swebench.harness.grading import get_eval_report
        from swebench.harness.test_spec.test_spec import make_test_spec

        instance = self._instance_dict(params)
        test_spec = make_test_spec(instance, namespace="swebench")
        eval_script = (
            _GRADING_TMPDIR_SETUP
            + 'export PYTEST_ADDOPTS="-rA ${PYTEST_ADDOPTS:-}"\n'
            + self._apply_patch_script()
            + test_spec.eval_script
        )
        spec = self._sandbox_spec(params, files={_GRADING_SCRIPT: eval_script})
        sandbox = AsyncSandbox(params.resolved_sandbox_provider, spec)
        try:
            await sandbox.start()
            await sandbox.upload(self._stage_patch(params, patch), _GRADING_PATCH)
            result = await sandbox.exec(
                f"bash {_GRADING_SCRIPT}",
                cwd="/testbed",
                timeout_s=params.swebench_tests_timeout,
                user="root",
            )
        finally:
            await sandbox.stop()

        if result.error_type in ("timeout", "sandbox"):
            return False, "eval_timeout" if result.error_type == "timeout" else "sandbox"

        log = "\n".join(part for part in (result.stdout, result.stderr) if part)
        if params.save_eval_output:
            (params.persistent_dir / "eval_output.txt").write_text(log[-200_000:])
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log_file:
            log_file.write(log)
            log_file.flush()
            prediction = {
                "instance_id": params.instance_id,
                "model_name_or_path": params.body.model or "anyswe",
                "model_patch": patch.decode("utf-8", errors="replace"),
            }
            report = get_eval_report(test_spec, prediction, log_file.name, include_tests_status=True)[
                params.instance_id
            ]
        return bool(report["resolved"]), None

    async def _grade_r2e_patch(self, params: AnySweInstanceConfig, patch: bytes) -> tuple[bool, Optional[str]]:
        instance = self._instance_dict(params)
        eval_script = instance.get("eval_script") or params.problem_info.get("eval_script")
        if not eval_script:
            eval_script = (
                "if [ -f /run_tests.sh ]; then bash /run_tests.sh; "
                "elif [ -f /testbed/run_tests.sh ]; then bash /testbed/run_tests.sh; "
                "elif [ -f /root/run_tests.sh ]; then bash /root/run_tests.sh; "
                "else echo 'R2E eval script not found'; exit 127; fi"
            )
        script = (
            _GRADING_TMPDIR_SETUP
            + 'export PYTEST_ADDOPTS="-rA ${PYTEST_ADDOPTS:-}"\n'
            + self._r2e_test_setup_script()
            + self._apply_patch_script()
            + str(eval_script)
        )
        spec = self._sandbox_spec(params, files={_GRADING_SCRIPT: script})
        sandbox = AsyncSandbox(params.resolved_sandbox_provider, spec)
        try:
            await sandbox.start()
            await sandbox.upload(self._stage_patch(params, patch), _GRADING_PATCH)
            result = await sandbox.exec(
                f"bash {_GRADING_SCRIPT}",
                cwd="/testbed",
                timeout_s=params.swebench_tests_timeout,
                user="root",
            )
        finally:
            await sandbox.stop()

        if result.error_type in ("timeout", "sandbox"):
            return False, "eval_timeout" if result.error_type == "timeout" else "sandbox"

        log = "\n".join(part for part in (result.stdout, result.stderr) if part)
        if params.save_eval_output:
            (params.persistent_dir / "eval_output.txt").write_text(log[-200_000:])
        has_lists = any(
            _as_list(instance.get(key) or instance.get(key.lower())) for key in ("FAIL_TO_PASS", "PASS_TO_PASS")
        )
        if not has_lists and instance.get("expected_output_json"):
            # R2E-Gym rows without test lists carry the verdict in expected_output_json; use R2E-Gym's own rule.
            return _r2e_expected_resolved(instance["expected_output_json"], log), None
        return _r2e_resolved(instance, log), None

    async def _run_agent_in_sandbox(self, params: AnySweInstanceConfig) -> NeMoGymResponse:
        files = {
            "/trajectories_mount/instruction.txt": (params.persistent_dir / "instruction.txt").read_text(),
            "/trajectories_mount/agent_runner.py": (params.persistent_dir / "agent_runner.py").read_text(),
        }
        spec = self._sandbox_spec(
            params,
            files=files,
            agent=True,
        )
        result = None
        sandbox_failed = False
        sandbox_failure_kind: Optional[str] = None
        sandbox_failure_reason: Optional[str] = None
        sandbox = AsyncSandbox(params.resolved_sandbox_provider, spec)
        started = time.time()
        try:
            await sandbox.start()
            await sandbox.exec(
                "mkdir -p /agent_deps_mount /sandbox/home /sandbox/tmp /trajectories_mount",
                timeout_s=30,
                user="root",
            )
            external_runtime = params.agent_deps_archive is not None or params.agent_deps_url is not None
            if params.agent_deps_archive is not None:
                await sandbox.upload(params.agent_deps_archive, "/sandbox/anyswe_agent_deps.tar.gz")
            elif params.agent_deps_url is not None:
                runtime_url = shlex.quote(params.agent_deps_url)
                python_fetch = shlex.quote(
                    "import urllib.request; "
                    f"urllib.request.urlretrieve({params.agent_deps_url!r}, '/sandbox/anyswe_agent_deps.tar.gz')"
                )
                fetched = await sandbox.exec(
                    "if command -v curl >/dev/null 2>&1; then "
                    f"curl -fsSL -o /sandbox/anyswe_agent_deps.tar.gz {runtime_url}; "
                    "elif command -v wget >/dev/null 2>&1; then "
                    f"wget -qO /sandbox/anyswe_agent_deps.tar.gz {runtime_url}; "
                    "elif command -v python3 >/dev/null 2>&1; then "
                    f"python3 -c {python_fetch}; "
                    "else echo 'runtime download requires curl, wget, or python3' >&2; exit 127; fi",
                    timeout_s=params.agent_runtime_fetch_timeout_s,
                    user="root",
                )
                if fetched.return_code != 0:
                    raise RuntimeError(f"agent runtime fetch failed: {(fetched.stderr or '')[:300]}")
            else:
                runtime = await sandbox.exec("test -x /agent_deps_mount/bin/python", timeout_s=30, user="root")
                if _setup_command_failed(runtime):
                    raise _RuntimeMissingError("task image does not contain /agent_deps_mount/bin/python")
            if external_runtime:
                unpacked = await sandbox.exec(
                    "mkdir -p /sandbox/agent_deps_runtime && "
                    "tar -xzf /sandbox/anyswe_agent_deps.tar.gz -C /sandbox/agent_deps_runtime && "
                    "rm -f /sandbox/anyswe_agent_deps.tar.gz",
                    timeout_s=600,
                    user="root",
                )
                if _setup_command_failed(unpacked):
                    raise _RuntimeSetupError(f"agent runtime extraction failed: {(unpacked.stderr or '')[:300]}")
            if _dataset_family(params.problem_info.get("dataset_name", "")) == "r2e":
                await sandbox.exec(
                    "rm -rf /r2e_tests /root/r2e_tests /testbed/r2e_tests; "
                    "for f in /run_tests.sh /root/run_tests.sh /testbed/run_tests.sh; do "
                    'if grep -qs r2e_tests "$f"; then rm -f "$f"; fi; done',
                    timeout_s=30,
                    user="root",
                )
            if params.sanitize_repo_git:
                sanitize_script = (Path(__file__).parent / "setup_scripts" / "sanitize_repo_git.sh").read_text()
                sanitized = await sandbox.exec(sanitize_script, timeout_s=900, user="root")
                if sanitized.return_code != 0:
                    raise RuntimeError(f"repo git sanitize failed: {(sanitized.stderr or '')[:300]}")
            runtime_dir = "/sandbox/agent_deps_runtime" if external_runtime else "/agent_deps_mount"
            agent_env = self._sandbox_agent_env(params, runtime_dir=runtime_dir)
            # -I ignores the task image's PYTHONPATH and user site, which can otherwise shadow the runtime's own
            # packages (for example a numpy or pandas checkout on PYTHONPATH breaks the runner's imports).
            command = f"HOME=/sandbox/home TMPDIR=/sandbox/tmp {runtime_dir}/bin/python -I /trajectories_mount/agent_runner.py"
            result = await sandbox.exec(
                command,
                cwd="/testbed",
                env=agent_env,
                timeout_s=params.swebench_agent_timeout,
                user="root",
            )
            for remote, local in (
                ("/trajectories_mount/response.json", params.persistent_dir / "response.json"),
                ("/trajectories_mount/patch.diff", params.persistent_dir / "patch.diff"),
            ):
                exists = await sandbox.exec(f"test -f {shlex.quote(remote)}", timeout_s=30, user="root")
                if exists.return_code == 0:
                    await sandbox.download(remote, local)
        except Exception as exc:
            if isinstance(exc, NgFailureEvent):
                observe_failure(exc)
                sandbox_failure_kind = exc.failure_kind
            elif isinstance(exc, _RuntimeMissingError):
                sandbox_failure_kind = RUNTIME_MISSING
            elif isinstance(exc, _RuntimeSetupError):
                sandbox_failure_kind = SETUP_FAILED
            sandbox_failure_reason = repr(exc)
            sandbox_failed = True
            update_metrics(
                params.metrics_fpath,
                {
                    "resolved": False,
                    "patch_exists": False,
                    "error_kind": "sandbox",
                    "mask_sample": True,
                    "failure_kind": sandbox_failure_kind or PROVIDER_UNAVAILABLE,
                    "failure_reason": sandbox_failure_reason,
                    "agent_run_time": time.time() - started,
                },
            )
            (params.persistent_dir / "sandbox_error.txt").write_text(repr(exc))
        finally:
            await sandbox.stop()

        patch_path = params.persistent_dir / "patch.diff"
        # Grading gets the exact bytes; the decoded text is for metrics only.
        patch_bytes = patch_path.read_bytes() if patch_path.exists() else b""
        patch = patch_bytes.decode("utf-8", errors="replace")
        response_path = params.persistent_dir / "response.json"
        saved = NeMoGymResponse.model_validate_json(response_path.read_text()) if response_path.exists() else None

        agent_error = ""
        agent_timed_out = False
        eval_timeout_reason: Optional[str] = None
        error_kind = "sandbox" if sandbox_failed else None
        if result is not None:
            (params.persistent_dir / "agent_result.json").write_text(
                json.dumps(
                    {
                        "return_code": result.return_code,
                        "error_type": result.error_type,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                    }
                )
            )
            agent_error = "\n".join(part for part in (result.stdout, result.stderr) if part)
            agent_timed_out = result.error_type == "timeout"
            if result.error_type == "sandbox":
                error_kind = "sandbox"
                sandbox_failure_reason = agent_error[-500:] or "the sandbox could not run the agent command"
        if saved is not None:
            agent_error += saved.model_dump_json()
        agent_error_kind = _classify_agent_error(agent_error)

        resolved = False
        if patch.strip() and error_kind is None:
            try:
                resolved, error_kind = await self._grade_sandbox_patch(params, patch_bytes)
            except NgFailureEvent as exc:
                if exc.boundary != FailureBoundary.SANDBOX:
                    raise
                observe_failure(exc)
                error_kind = "sandbox"
                sandbox_failure_kind, sandbox_failure_reason = exc.failure_kind, repr(exc)
                (params.persistent_dir / "eval_error.txt").write_text(repr(exc))
            except SandboxCreateError as exc:
                error_kind = "sandbox"
                sandbox_failure_reason = repr(exc)
                (params.persistent_dir / "eval_error.txt").write_text(repr(exc))
            except (asyncio.TimeoutError, TimeoutError) as exc:
                error_kind = "eval_timeout"
                eval_timeout_reason = repr(exc)
                (params.persistent_dir / "eval_error.txt").write_text(repr(exc))
            except Exception as exc:
                (params.persistent_dir / "eval_error.txt").write_text(repr(exc))

        eval_timed_out = error_kind == "eval_timeout"
        mask_sample = _should_mask_sample(resolved, agent_error_kind, agent_timed_out, error_kind)
        failure_kind = _masked_failure_kind(
            resolved, agent_error_kind, agent_timed_out, error_kind, sandbox_failure_kind
        )
        # The reason names the same failure as the kind, in the precedence _masked_failure_kind uses.
        if error_kind == "sandbox":
            failure_reason = sandbox_failure_reason or "the sandbox failed during the eval command"
        elif agent_timed_out:
            failure_reason = f"the agent run timed out after {params.swebench_agent_timeout}s"
        elif error_kind == "eval_timeout":
            failure_reason = eval_timeout_reason or f"the eval run timed out after {params.swebench_tests_timeout}s"
        elif failure_kind is not None:
            failure_reason = f"the resolved run ended with {agent_error_kind}"
        else:
            failure_reason = None
        update_metrics(
            params.metrics_fpath,
            {
                "resolved": resolved,
                "patch_exists": bool(patch.strip()),
                "model_patch": patch or None,
                "agent_timed_out": agent_timed_out,
                "agent_error_kind": agent_error_kind,
                "eval_timed_out": eval_timed_out,
                "error_kind": error_kind,
                "mask_sample": mask_sample,
                "failure_kind": failure_kind,
                "failure_reason": failure_reason,
                "agent_run_time": time.time() - started,
            },
        )

        return NeMoGymResponse(
            id=f"anyswe-{params.instance_id}",
            created_at=int(time.time()),
            model=_model_name(params),
            object="response",
            output=saved.output if saved is not None else [],
            parallel_tool_calls=params.body.parallel_tool_calls,
            tool_choice=params.body.tool_choice,
            tools=(saved.tools or []) if saved is not None else [],
            usage=saved.usage if saved is not None else None,
            metadata={
                "input": json.dumps([]),
                "metrics": params.metrics_fpath.read_text(),
                "instance_config": _safe_config_json(params),
            },
        )

    def _setup_params(
        self, body: NeMoGymResponseCreateParamsNonStreaming, rollout_id: Optional[str] = None
    ) -> AnySweInstanceConfig:
        problem_info = body.metadata | {"container_formatter": self.config.container_formatter}
        instance_id = problem_info.get("instance_id", "unknown")
        persistent_dir = self._server.base_results_dir / (
            f"{instance_id}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        )
        persistent_dir.mkdir(parents=True, exist_ok=True)
        server_config = self._server.model_dump()
        # A sandbox_model_base_url relays to the same model server, so it keeps the rollout path that attributes calls.
        server_config["model_server_url"] = _model_url_for_rollout(server_config["model_server_url"], rollout_id)
        params = AnySweInstanceConfig(
            **self.config.model_dump(),
            **server_config,
            problem_info=problem_info,
            body=body,
            persistent_dir=persistent_dir,
            metrics_fpath=persistent_dir / "nemo_gym_metrics.json",
            container=self._sandbox_image(problem_info),
        )
        params.metrics_fpath.write_text("{}")
        GymAgentHarnessProcessor(config=params).write_runner()
        return params

    async def _responses(
        self, body: NeMoGymResponseCreateParamsNonStreaming, rollout_id: Optional[str] = None
    ) -> NeMoGymResponse:
        params = self._setup_params(body, rollout_id)
        (params.persistent_dir / "params.json").write_text(_safe_config_json(params, indent=2))
        try:
            return await self._run_agent_in_sandbox(params)
        except Exception:
            traceback_path = params.persistent_dir / "traceback.err"
            traceback_path.write_text(format_exc())
            print(f"[{params.instance_id}] exception: see {traceback_path}", flush=True)
            raise

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        return await self._responses(body)

    async def run(self, body: AnySweRunRequest) -> AnySweVerifyResponse:
        async with self._sem:
            response = await self._responses(body.responses_create_params, self.rollout_id_from_run(body))

            meta, response.metadata = response.metadata, None
            metrics = SWEBenchMetrics.model_validate_json(meta["metrics"])

            instance_config = AnySweInstanceConfig.model_validate_json(meta["instance_config"])

            # `_should_mask_sample` writes the decision to the metrics file, so the metrics
            # are the one source. Mirror it onto the compatibility `instance_config` field,
            # which keeps its default here, and pass it once at the top level.
            mask_sample = bool(metrics.mask_sample)
            instance_config.mask_sample = mask_sample

            return AnySweVerifyResponse(
                responses_create_params=body.responses_create_params.model_dump()
                | {"input": json.loads(meta["input"]), "tools": [t.model_dump() for t in (response.tools or [])]},
                response=response,
                reward=1.0 if metrics.resolved else 0.0,
                mask_sample=mask_sample,
                **metrics.model_dump(exclude={"mask_sample"}),
                instance_config=instance_config.model_dump(),
            )


if __name__ == "__main__":
    AnySweAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = AnySweAgent.run_webserver()  # noqa: F401
