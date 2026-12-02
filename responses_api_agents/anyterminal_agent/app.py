# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
import hashlib
import json
import os
import shlex
import shutil
import sys
import tarfile
import tempfile
import time
import uuid
from asyncio import Semaphore
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen
from traceback import format_exc
from typing import Any, Dict, Optional

import ray
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym import PARENT_DIR
from nemo_gym.agents import BaseResponsesAPIAgentConfig, Body, SimpleResponsesAPIAgent
from nemo_gym.client import apply_rollout_prefix
from nemo_gym.config import ModelServerRef, get_first_server_config_dict
from nemo_gym.config.harness_version import agent_bundle_pin, agent_launch_settings, wrapped_version_field
from nemo_gym.core import (
    AGENT_TIMEOUT,
    PROVIDER_UNAVAILABLE,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NgFailureEvent,
)
from nemo_gym.sandbox import (
    ApptainerProvider,
    AsyncSandbox,
    DockerCreateConfig,
    DockerProvider,
    SandboxSpec,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


def _format_container(container_formatter: str | list[str], task_name: str, docker_image: str) -> str:
    """Resolve the pullable/local image reference for a task from a formatter template."""

    fmt = container_formatter[0] if isinstance(container_formatter, list) else container_formatter
    fmt = fmt or "docker://{docker_image}"
    docker_image = docker_image[len("docker://") :] if docker_image.startswith("docker://") else docker_image
    if fmt.endswith(".sif") or fmt.startswith(("/", ".")):
        return fmt.format(task_name=task_name, docker_image=docker_image)
    if fmt.startswith("docker://"):
        fmt = fmt[len("docker://") :]
    return f"docker://{fmt.format(task_name=task_name, docker_image=docker_image)}"


def _read_task_meta(task_dir: Path) -> dict:
    """Read workdir and timeouts from task.toml + Dockerfile at runtime (fallback when not in JSONL)."""
    result = {}
    toml_path = task_dir / "task.toml"
    if toml_path.exists():
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[no-redef]
        with open(toml_path, "rb") as f:
            cfg = tomllib.load(f)
        result["agent_timeout_sec"] = (cfg.get("agent") or {}).get("timeout_sec")
        result["verifier_timeout_sec"] = (cfg.get("verifier") or {}).get("timeout_sec")
    dockerfile = task_dir / "environment" / "Dockerfile"
    if dockerfile.exists():
        for line in dockerfile.read_text().splitlines():
            if line.strip().upper().startswith("WORKDIR"):
                parts = line.strip().split(None, 1)
                if len(parts) > 1:
                    result["workdir"] = parts[1]
    return result


def _instruction_from_input(body: NeMoGymResponseCreateParamsNonStreaming) -> str:
    """Extract the task prompt from the Responses-API input messages.

    Joins the text of all messages (handling str or content-part list, dict or model form).
    """
    items = body.input
    if isinstance(items, str):
        return items
    parts: list[str] = []
    for item in items or []:
        content = getattr(item, "content", None) if not isinstance(item, dict) else item.get("content")
        if isinstance(content, list):
            content = "".join((p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")) for p in content)
        if content:
            parts.append(content)
    return "\n".join(parts)


### Metrics


class TerminalBenchMetrics(BaseModel):
    resolved: Optional[bool] = None
    agent_timed_out: bool = False
    container_timed_out: bool = False
    sandbox_failed: bool = False
    mask_sample: bool = False
    failure_kind: Optional[str] = None
    failure_reason: Optional[str] = None

    ray_queue_time: Optional[float] = None
    agent_run_time: Optional[float] = None
    eval_run_time: Optional[float] = None
    total_run_time: Optional[float] = None


def update_metrics(metrics_fpath: Path, update_dict: Dict[str, Any]) -> None:
    existing = {k: v for k, v in json.loads(metrics_fpath.read_text()).items() if v is not None}
    update = {k: v for k, v in update_dict.items() if v is not None}
    metrics_fpath.write_text(json.dumps(existing | update))


# A dead process (killed -9, OOM, node loss) can leave a .lockdir behind forever, wedging every
# future waiter. 2h comfortably exceeds any real deps-setup run, so a lock that old is presumed dead.
_AGENT_DEPS_LOCK_STALE_AFTER_SECONDS = 7200  # 2 hours


@contextmanager
def _file_lock(file_path: Path, label: str, max_wait: float = 7200.0, poll_interval: float = 5.0):
    """Cross-node lock using mkdir, which is atomic on Lustre/NFS."""
    lock_dir = file_path.parent
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f".{file_path.name}.lockdir"

    print(f"Acquiring {label} lock at {lock_path}", flush=True)
    waited = 0.0
    while True:
        try:
            lock_path.mkdir(exist_ok=False)
            break
        except FileExistsError:
            try:
                lock_age = time.time() - lock_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if lock_age >= _AGENT_DEPS_LOCK_STALE_AFTER_SECONDS:
                try:
                    if time.time() - lock_path.stat().st_mtime >= _AGENT_DEPS_LOCK_STALE_AFTER_SECONDS:
                        print(f"  Reclaiming stale {label} lock at {lock_path} (age {lock_age:.0f}s)", flush=True)
                        shutil.rmtree(lock_path, ignore_errors=True)
                except FileNotFoundError:
                    pass
                continue
            if waited >= max_wait:
                raise TimeoutError(
                    f"Timed out waiting for {label} lock at {lock_path} after {max_wait}s; lock age is {lock_age:.0f}s"
                )
            if waited % 30 == 0:
                print(f"  Waiting for {label} lock (held by another process, {waited:.0f}s elapsed)...", flush=True)
            time.sleep(poll_interval)
            waited += poll_interval

    try:
        yield
    finally:
        shutil.rmtree(lock_path, ignore_errors=True)


def _safe_config_json(params: "AnyTerminalInstanceConfig", indent: Optional[int] = None) -> str:
    """Serialize config without secrets."""

    def redact(value: Any, key: str = "") -> Any:
        normalized = key.lower()
        if (
            any(secret in normalized for secret in ("api_key", "apikey", "secret", "password"))
            or normalized == "token"
            or normalized.endswith("_token")
        ):
            return "***"
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                normalized_key = key.lower().replace("_", "").replace("-", "")
                is_secret = any(part in normalized_key for part in ("apikey", "password", "secret")) or (
                    normalized_key.endswith("token")
                )
                result[key] = "***" if is_secret else redact(item)
            return result
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value

    d = json.loads(params.model_dump_json())
    for key in ("agent_command_str", "agent_runtime_source", "agent_deps_url"):
        d.pop(key, None)
    return json.dumps(redact(d), indent=indent)


### Agent runner template
# Injected into the task container; imports any agent class and calls responses().

_RUNNER_TEMPLATE = """\
#!/usr/bin/env python3
import asyncio, json, os, sys
from pathlib import Path
from fastapi import Request

sys.path.insert(0, "/nemo_gym_mount")
# Append (not prepend) agent-deps bin so the task's own python/pip win — else the agent's
# builds/installs land in a Python the verifier can't see. Harness CLIs stay findable as a fallback.
os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + "/agent_deps_mount/bin"

MODEL_URL    = os.environ.get("NGTB_MODEL_URL", "")
MODEL_NAME   = os.environ["NGTB_MODEL_NAME"]
INSTRUCTION  = Path("/trajectories_mount/instruction.txt").read_text()
AGENT_KWARGS = json.loads(os.environ.get("NGTB_AGENT_KWARGS", "{{}}"))
SAMPLING     = json.loads(os.environ.get("NGTB_SAMPLING", "{{}}"))

openclaw_defaults = AGENT_KWARGS.get("openclaw_config", {{}}).get("agents", {{}}).get("defaults", {{}})
if openclaw_defaults.get("workspace") == ".":
    openclaw_defaults["workspace"] = str(Path.cwd())

try:
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming, NeMoGymEasyInputMessage
    from nemo_gym.config import ModelServerRef, ResourcesServerRef
    from nemo_gym.client import ServerClient
except ModuleNotFoundError as exc:
    # This runs against the nemo-gym the sandbox image installed, which can predate the package
    # reorganization (#5166). A missing dependency other than nemo_gym still fails here.
    if not (exc.name or "").startswith("nemo_gym."):
        raise
    from nemo_gym.openai_utils import NeMoGymResponseCreateParamsNonStreaming, NeMoGymEasyInputMessage  # path before nemo_gym 0.8.0
    from nemo_gym.config_types import ModelServerRef, ResourcesServerRef  # path before nemo_gym 0.8.0
    from nemo_gym.server_utils import ServerClient  # path before nemo_gym 0.8.0
from {agent_module} import {agent_class}, {agent_cfg_class}
if os.environ.get("NGTB_VERSION_FIELD"):
    from nemo_gym.config.harness_version import activate_wrapped_version

    activate_wrapped_version("{agent_module}", AGENT_KWARGS, {agent_cfg_class}.model_fields, runtime_dir="/agent_deps_mount")
if AGENT_KWARGS.get("hermes_version") is not None and "hermes_version" not in {agent_cfg_class}.model_fields:
    raise ValueError("The Gym adapter installed in this sandbox does not support hermes_version")

_mock_client = ServerClient.model_construct(global_config_dict={{}})
_mock_client._build_server_base_url = lambda cfg: MODEL_URL

_cfg_sampling = {{k: v for k, v in SAMPLING.items() if k in {agent_cfg_class}.model_fields}}

_model_server = ModelServerRef(name="policy_model", type="responses_api_models") if MODEL_URL else None
config = {agent_cfg_class}(
    host="0.0.0.0",
    port=0,
    name="{agent_class_lower}",
    entrypoint="app.py",
    model_server=_model_server,
    resources_server=ResourcesServerRef(name="anyterminal", type="resources_servers"),
    **{{**_cfg_sampling, **AGENT_KWARGS}},
)
agent = {agent_class}(config=config, server_client=_mock_client)

if MODEL_URL:
    _v1 = MODEL_URL if MODEL_URL.endswith("/v1") else MODEL_URL + "/v1"
    if hasattr(agent, "resolve_model_base_url"):
        object.__setattr__(agent, "resolve_model_base_url", lambda *args, **kwargs: _v1)
    if hasattr(agent, "_resolve_model_base_url"):
        agent._resolve_model_base_url = lambda *args, **kwargs: _v1
    if hasattr(agent, "_resolve_base_url"):
        agent._resolve_base_url = lambda *args, **kwargs: MODEL_URL

body = NeMoGymResponseCreateParamsNonStreaming(
    input=[NeMoGymEasyInputMessage(role="user", content=INSTRUCTION)],
    model=MODEL_NAME,
    **SAMPLING,
)
response = asyncio.run(agent.responses(request=Request({{"type": "http", "path_params": {{}}}}), body=body))
Path("/trajectories_mount/response.json").write_text(response.model_dump_json())
print(f"agent finished: {{len(response.output)}} output items", flush=True)
"""


### Agent harness installer
# Mirrors GymAgentHarnessProcessor in anyswe_agent: installs portable python + agent
# deps into a persistent prefix and writes agent_runner.py + instruction.txt.


class GymAgentHarnessProcessor(BaseModel):
    config: Any  # AnyTerminalAgentConfig at setup time; AnyTerminalInstanceConfig at run time

    @property
    def _parent(self) -> Path:
        return Path(__file__).parent

    @property
    def _agent_key(self) -> str:
        # responses_api_agents.hermes_agent.app -> hermes_agent
        return self.config.agent_server_module.split(".")[-2]

    def setup(self) -> Path:
        """Install agent deps into a portable prefix (idempotent, hash-keyed)."""
        agent_dir = PARENT_DIR / "responses_api_agents" / self._agent_key
        suffix, install_env = agent_bundle_pin(self._agent_key, self.config.agent_kwargs)
        deps_dir = self._parent / "deps" / f"anyterminal_{self._agent_key}{suffix}_deps"
        sentinel = deps_dir / ".installed"
        script = agent_dir / "scripts" / f"{self._agent_key}_deps.sh"
        if self._agent_key in {"pi_agent", "opencode_agent"} and not script.exists():
            script = PARENT_DIR / "responses_api_agents" / "anyswe_agent" / "setup_scripts" / script.name
        shared = self._parent / "setup_scripts" / "_portable_python.sh"
        sources = (
            script,
            shared,
            agent_dir / "pyproject.toml",
            agent_dir / "uv.lock",
            # The portable helper installs Gym and its dependencies from this checkout.
            PARENT_DIR / "pyproject.toml",
            PARENT_DIR / "uv.lock",
            PARENT_DIR / "setup.py",
        )
        recipe_src = b"".join(p.read_bytes() for p in sources if p.exists()) or b"no-script"
        recipe = hashlib.sha256(recipe_src).hexdigest()
        if sentinel.exists() and sentinel.read_text().strip() == recipe:
            print(f"Agent deps already at {deps_dir}", flush=True)
            return deps_dir

        with _file_lock(deps_dir, f"{self._agent_key} deps setup"):
            if sentinel.exists() and sentinel.read_text().strip() == recipe:
                print(f"Agent deps already at {deps_dir}", flush=True)
                return deps_dir

            if not script.exists():
                print(f"No setup script for {self._agent_key}, skipping deps install", flush=True)
                deps_dir.mkdir(parents=True, exist_ok=True)
                sentinel.write_text(recipe)
                return deps_dir

            deps_dir.mkdir(parents=True, exist_ok=True)
            proc = Popen(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "PORTABLE_PYTHON_SH": str(shared),
                    "DEPS_DIR": str(deps_dir),
                    "NEMO_GYM_ROOT": str(PARENT_DIR),
                    **install_env,
                },
            )
            assert proc.wait() == 0, f"Agent deps setup failed ({script})"
            sentinel.write_text(recipe)
            return deps_dir

    def get_run_command(self) -> str:
        """Write instruction.txt and agent_runner.py; return the shell command to run the agent."""
        cfg: AnyTerminalInstanceConfig = self.config
        instruction = _instruction_from_input(cfg.body)
        (cfg.persistent_dir / "instruction.txt").write_text(instruction)
        runner = _RUNNER_TEMPLATE.format(
            agent_module=cfg.agent_server_module,
            agent_class=cfg.agent_server_class,
            agent_cfg_class=cfg.agent_config_class,
            agent_class_lower=cfg.agent_server_class.lower(),
        )
        (cfg.persistent_dir / "agent_runner.py").write_text(runner)
        return "/agent_deps_mount/bin/python /trajectories_mount/agent_runner.py"


### Configuration


class AnyTerminalAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: Optional[ModelServerRef] = None

    agent_server_module: str = Field(description="Import path to the agent module")
    agent_server_class: str = Field(description="Agent class name")
    agent_config_class: str = Field(description="Agent config class name")
    agent_kwargs: Dict[str, Any] = Field(default_factory=dict)

    container_formatter: str | list[str] = Field(
        default="docker://{docker_image}",
        description="Template for the task's image reference: use as a path if it ends with .sif or starts with / or ., else as a docker:// URI.",
    )
    sandbox_provider: Dict[str, Any] = Field(default_factory=lambda: {"docker": {}})
    sandbox_default_metadata: Dict[str, Any] = Field(default_factory=dict)
    # Docker network for the agent container. "host" lets the in-container agent reach a
    # model server on host loopback; None uses the docker default (e.g. for a remote server).
    docker_network: Optional[str] = "host"
    sandbox_model_base_url: Optional[str] = None
    agent_runtime_source: str = "auto"
    tb_agent_timeout: int = 1800
    # When set, overrides the per-task agent_timeout_sec from the dataset for every task.
    global_agent_timeout: Optional[int] = Field(default=None, gt=0)
    tb_eval_timeout: int = 300
    tb_sandbox_ttl: int = 7200
    agent_overhead_mb: int = 2048  # extra container memory on top of the task's memory_mb for the
    # in-container agent harness
    concurrency: int = 256
    results_dir: Optional[Path] = None


class AnyTerminalRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class AnyTerminalServerConfig(BaseModel):
    run_session_id: str
    base_results_dir: Path
    model_server_url: str
    model_name: str = ""
    nemo_gym_root: Path
    agent_deps_dir: Path
    agent_deps_archive: Optional[Path] = None
    agent_deps_url: Optional[str] = None


class AnyTerminalInstanceConfig(AnyTerminalAgentConfig, AnyTerminalServerConfig):
    problem_info: Dict[str, Any]
    body: NeMoGymResponseCreateParamsNonStreaming
    persistent_dir: Path
    verifier_dir: Path
    agent_run_id: str
    metrics_fpath: Path
    container: str
    ray_queue_timestamp: float
    agent_command_str: Optional[str] = None

    @property
    def task_name(self) -> str:
        return self.problem_info.get("task_name", self.problem_info.get("instance_id", "unknown"))

    @property
    def instance_id(self) -> str:
        return self.problem_info.get("instance_id", self.task_name)


class AnyTerminalVerifyResponse(TerminalBenchMetrics, BaseVerifyResponse):
    instance_config: Dict[str, Any]


SETUP_FAILED = "anyterminal_agent:setup_failed"


class _SetupError(RuntimeError):
    """A run cannot start because its local inputs are wrong (missing runtime or task tests), not the provider."""


def _setup_command_failed(result: Any) -> bool:
    """Whether a setup ``exec`` completed and reported a failure.

    An ``error_type`` (timeout, sandbox) means the command did not complete, so its exit code says nothing about
    the setup; that is a sandbox failure, raised as a plain error that keeps the ``provider_unavailable`` default.
    """
    if result.error_type is not None:
        raise RuntimeError(f"the sandbox could not run the setup command ({result.error_type})")
    return result.return_code != 0


def _masked_failure(
    agent_error_type: Optional[str],
    eval_error_type: Optional[str],
    sandbox_error: Optional[str],
    sandbox_error_kind: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """The ``failure_kind`` and ``failure_reason`` of a masked run, or ``(None, None)`` when nothing masks it.

    ``*_error_type`` is the ``error_type`` of the agent or eval ``exec`` result (``"timeout"`` or ``"sandbox"``);
    ``sandbox_error`` is the message of an exception raised around the sandbox and ``sandbox_error_kind`` the kind
    that exception carried, if any. The stages run in order, so a recorded ``exec`` error happened before any later
    exception and names the run; an exception names it only when no ``exec`` reported an error.
    """
    for stage, error_type in (("agent", agent_error_type), ("eval", eval_error_type)):
        if error_type == "sandbox":
            return PROVIDER_UNAVAILABLE, f"the sandbox failed during the {stage} command"
        if error_type == "timeout":
            kind = AGENT_TIMEOUT if stage == "agent" else "anyterminal_agent:eval_timeout"
            return kind, f"the {stage} command timed out"
    if sandbox_error is not None:
        return sandbox_error_kind or PROVIDER_UNAVAILABLE, sandbox_error
    return None, None


def _exception_kind(exc: Exception) -> Optional[str]:
    """The kind a sandbox-side exception carries; None means the default ``provider_unavailable``."""
    if isinstance(exc, NgFailureEvent):
        return exc.failure_kind
    if isinstance(exc, _SetupError):
        return SETUP_FAILED
    return None


### Sandbox provider selection


def _apt_root_sandbox(cfg: AnyTerminalInstanceConfig) -> str:
    # apt drops root to _apt before fetching; fakeroot's single-ID userns can't setgid to it.
    if next(iter(cfg.sandbox_provider), "docker") != "apptainer":
        return ""
    return (
        "mkdir -p /etc/apt/apt.conf.d && printf 'APT::Sandbox::User \"root\";\\n' "
        "> /etc/apt/apt.conf.d/99nemo-gym-apt-root; "
    )


def _build_provider(params: AnyTerminalInstanceConfig):
    """Build a sandbox provider with the per-instance mounts the run needs.

    Docker and Apptainer bind the local runtime directories at the paths expected by the
    agent runner. Other providers use the sandbox file API in RunTerminalAgent.
    """
    name = next(iter(params.sandbox_provider), "docker")
    if name == "apptainer":
        appt = {
            k: v
            for k, v in (params.sandbox_provider.get("apptainer") or {}).items()
            if k in ("exec", "create", "probe")
        }
        exec_cfg = dict(appt.get("exec") or {})
        exec_cfg["default_binds"] = list(exec_cfg.get("default_binds") or []) + [
            f"{params.persistent_dir}:/trajectories_mount",
            f"{params.nemo_gym_root}:/nemo_gym_mount:ro",
            f"{params.agent_deps_dir}:/agent_deps_mount:ro",
            f"{params.verifier_dir}:/logs/verifier",
        ]
        exec_cfg["extra_exec_args"] = list(exec_cfg.get("extra_exec_args") or []) + [
            "--cleanenv",
            "--pid",
            "--no-mount",
            "tmp",
        ]
        appt["exec"] = exec_cfg

        create_cfg = dict(appt.get("create") or {})
        start_args = list(create_cfg.get("extra_start_args") or [])
        if "--writable-tmpfs" not in start_args:
            start_args.append("--writable-tmpfs")
        if "--no-mount" not in start_args:
            start_args += ["--no-mount", "home"]
        create_cfg["extra_start_args"] = start_args
        appt["create"] = create_cfg
        return ApptainerProvider(**appt)
    if name != "docker":
        return params.sandbox_provider
    return DockerProvider(
        create=DockerCreateConfig(
            network=params.docker_network,
            extra_run_args=[
                "-v",
                f"{params.persistent_dir}:/trajectories_mount",
                "-v",
                f"{params.nemo_gym_root}:/nemo_gym_mount:ro",
                "-v",
                f"{params.agent_deps_dir}:/agent_deps_mount:ro",
                "-v",
                f"{params.verifier_dir}:/logs/verifier",
            ],
        ),
    )


### Container lifecycle


class RunTerminalAgent(BaseModel):
    """Single sandbox: agent runs, host stages tests, sandbox runs test.sh."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    config: AnyTerminalInstanceConfig

    @staticmethod
    def _uses_bind_mounts(cfg: AnyTerminalInstanceConfig) -> bool:
        return next(iter(cfg.sandbox_provider), "docker") in {"apptainer", "docker"}

    @staticmethod
    def _archive(source: Path) -> Path:
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as temporary:
            archive = Path(temporary.name)
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(source, arcname=".")
        return archive

    async def _stage_remote_runtime(self, sandbox: AsyncSandbox, cfg: AnyTerminalInstanceConfig) -> None:
        result = await sandbox.exec(
            "mkdir -p /agent_deps_mount /trajectories_mount /logs/verifier",
            timeout_s=30,
            user="root",
        )
        if result.return_code != 0:
            raise RuntimeError(result.stderr or "failed to create sandbox runtime directories")
        await sandbox.upload(cfg.persistent_dir / "instruction.txt", "/trajectories_mount/instruction.txt")
        await sandbox.upload(cfg.persistent_dir / "agent_runner.py", "/trajectories_mount/agent_runner.py")
        external_runtime = cfg.agent_deps_archive is not None or cfg.agent_deps_url is not None
        if cfg.agent_deps_archive is not None:
            await sandbox.upload(cfg.agent_deps_archive, "/tmp/anyterminal-agent-deps.tar.gz")
        elif cfg.agent_deps_url is not None:
            runtime_url = shlex.quote(cfg.agent_deps_url)
            python_fetch = shlex.quote(
                "import urllib.request; "
                f"urllib.request.urlretrieve({cfg.agent_deps_url!r}, '/tmp/anyterminal-agent-deps.tar.gz')"
            )
            result = await sandbox.exec(
                "if command -v curl >/dev/null 2>&1; then "
                f"curl -fsSL -o /tmp/anyterminal-agent-deps.tar.gz {runtime_url}; "
                "elif command -v wget >/dev/null 2>&1; then "
                f"wget -qO /tmp/anyterminal-agent-deps.tar.gz {runtime_url}; "
                "elif command -v python3 >/dev/null 2>&1; then "
                f"python3 -c {python_fetch}; "
                "else echo 'runtime download requires curl, wget, or python3' >&2; exit 127; fi",
                timeout_s=1200,
                user="root",
            )
            if result.return_code != 0:
                raise RuntimeError(result.stderr or "failed to fetch agent runtime")
        else:
            result = await sandbox.exec("test -x /agent_deps_mount/bin/python", timeout_s=30, user="root")
            if _setup_command_failed(result):
                raise _SetupError("task image does not contain /agent_deps_mount/bin/python")
        if external_runtime:
            result = await sandbox.exec(
                "tar -xzf /tmp/anyterminal-agent-deps.tar.gz -C /agent_deps_mount && "
                "rm -f /tmp/anyterminal-agent-deps.tar.gz",
                timeout_s=900,
                user="root",
            )
            if _setup_command_failed(result):
                raise _SetupError(result.stderr or "failed to extract agent runtime")

    async def _stage_remote_tests(self, sandbox: AsyncSandbox, cfg: AnyTerminalInstanceConfig) -> None:
        archive = await asyncio.to_thread(self._archive, cfg.persistent_dir / "staging" / "tests")
        try:
            await sandbox.upload(archive, "/tmp/anyterminal-tests.tar.gz")
            result = await sandbox.exec(
                "mkdir -p /trajectories_mount/staging/tests && "
                "tar -xzf /tmp/anyterminal-tests.tar.gz -C /trajectories_mount/staging/tests",
                timeout_s=300,
                user="root",
            )
            if result.return_code != 0:
                raise RuntimeError(result.stderr or "failed to stage verifier tests")
        finally:
            archive.unlink(missing_ok=True)

    async def _collect_remote_outputs(self, sandbox: AsyncSandbox, cfg: AnyTerminalInstanceConfig) -> None:
        for remote, local in (
            ("/trajectories_mount/response.json", cfg.persistent_dir / "response.json"),
            ("/logs/verifier/reward.txt", cfg.verifier_dir / "reward.txt"),
            ("/logs/verifier/test-stdout.txt", cfg.verifier_dir / "test-stdout.txt"),
        ):
            exists = await sandbox.exec(f"test -f {remote}", timeout_s=30, user="root")
            if exists.return_code == 0:
                await sandbox.download(remote, local)

    def _agent_env(self, cfg: AnyTerminalInstanceConfig) -> Dict[str, str]:
        sampling = {
            k: getattr(cfg.body, k)
            for k in ("temperature", "top_p", "max_output_tokens")
            if getattr(cfg.body, k, None) is not None
        }
        model_name = cfg.agent_kwargs.get("model") or cfg.body.model or "model"
        kwargs, launch_env = agent_launch_settings(
            cfg.agent_server_module,
            cfg.agent_kwargs,
            runtime_dir="/agent_deps_mount",
            runtime_source=cfg.agent_runtime_source,
        )
        env = {
            **launch_env,
            "NGTB_MODEL_NAME": model_name,
            "NGTB_AGENT_KWARGS": json.dumps(kwargs),
            "NGTB_SAMPLING": json.dumps(sampling),
        }
        if field := wrapped_version_field(cfg.agent_server_module, kwargs):
            env["NGTB_VERSION_FIELD"] = field
        if cfg.model_server_url:
            env["NGTB_MODEL_URL"] = cfg.model_server_url
        return env

    async def _run_agent(self, sandbox: AsyncSandbox, cfg: AnyTerminalInstanceConfig) -> tuple[float, Optional[str]]:
        t0 = time.time()
        result = await sandbox.exec(
            _apt_root_sandbox(cfg) + (cfg.agent_command_str or ""),
            timeout_s=cfg.tb_agent_timeout,
            user="root",
            env=self._agent_env(cfg),
        )
        (cfg.persistent_dir / "agent_result.json").write_text(
            json.dumps(
                {
                    "return_code": result.return_code,
                    "error_type": result.error_type,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            )
        )
        if result.return_code != 0:
            detail = result.stderr or result.stdout or ""
            print(f"[{cfg.task_name}] agent exit {result.return_code}: {detail[-2000:]}", flush=True)
        return time.time() - t0, result.error_type if result.error_type in ("timeout", "sandbox") else None

    async def _stage_tests(self, cfg: AnyTerminalInstanceConfig) -> None:
        """Copy the task's test files into the staging dir, visible to the sandbox at /tests."""
        src = Path(cfg.problem_info["task_dir"]) / "tests"
        staging_tests = cfg.persistent_dir / "staging" / "tests"
        if staging_tests.exists():
            shutil.rmtree(staging_tests)
        try:
            shutil.copytree(src, staging_tests)
        except FileNotFoundError as e:
            raise _SetupError(f"task tests directory not found: {src}") from e

    async def _run_eval(self, sandbox: AsyncSandbox, cfg: AnyTerminalInstanceConfig) -> tuple[float, Optional[str]]:
        t0 = time.time()
        test_cmd = (
            "rm -rf /tests && ln -s /trajectories_mount/staging/tests /tests && "
            # A minimal pytest.ini at / stops pytest from picking up Gym's pyproject.toml
            # (whose --pyargs breaks paths inside the sandbox).
            "printf '[pytest]\\naddopts =\\n' > /pytest.ini && "
            "mkdir -p /logs/verifier && bash /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1"
        )
        result = await sandbox.exec(_apt_root_sandbox(cfg) + test_cmd, timeout_s=cfg.tb_eval_timeout, user="root")
        if result.return_code != 0:
            print(f"[{cfg.task_name}] eval exit {result.return_code}: {(result.stderr or '')[-2000:]}", flush=True)
        return time.time() - t0, result.error_type if result.error_type in ("timeout", "sandbox") else None

    async def process_single_datapoint(self) -> bool:
        cfg = self.config
        cfg.verifier_dir.mkdir(parents=True, exist_ok=True)
        (cfg.persistent_dir / "staging").mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        sandbox = AsyncSandbox(
            _build_provider(cfg),
            SandboxSpec(
                image=cfg.container.removeprefix("docker://") if not self._uses_bind_mounts(cfg) else cfg.container,
                ttl_s=cfg.tb_sandbox_ttl,
                workdir=cfg.problem_info.get("workdir"),
                metadata=cfg.sandbox_default_metadata,
            ),
        )
        agent_error_type = eval_error_type = sandbox_error = sandbox_error_kind = None
        sandbox_failed = False
        agent_run_time = eval_run_time = None
        try:
            await sandbox.start()
            if not self._uses_bind_mounts(cfg):
                await self._stage_remote_runtime(sandbox, cfg)
            agent_run_time, agent_error_type = await self._run_agent(sandbox, cfg)
            await self._stage_tests(cfg)
            if not self._uses_bind_mounts(cfg):
                await self._stage_remote_tests(sandbox, cfg)
            eval_run_time, eval_error_type = await self._run_eval(sandbox, cfg)
            if not self._uses_bind_mounts(cfg):
                await self._collect_remote_outputs(sandbox, cfg)
        except Exception as e:
            sandbox_failed = True
            sandbox_error = repr(e)
            sandbox_error_kind = _exception_kind(e)
            print(f"[{cfg.task_name}] sandbox run failed: {e}", flush=True)
        finally:
            try:
                await sandbox.stop()
            except Exception as e:
                sandbox_failed = True
                if sandbox_error is None:
                    sandbox_error, sandbox_error_kind = repr(e), _exception_kind(e)
                print(f"[{cfg.task_name}] sandbox cleanup failed: {e}", flush=True)
            shutil.rmtree(cfg.persistent_dir / "staging", ignore_errors=True)

        total_run_time = time.time() - t0

        reward_path = cfg.verifier_dir / "reward.txt"
        resolved = False
        if reward_path.exists():
            try:
                resolved = float(reward_path.read_text().strip()) > 0
            except (ValueError, OSError):
                pass

        agent_timed_out = agent_error_type is not None
        container_timed_out = eval_error_type is not None
        failure_kind, failure_reason = _masked_failure(
            agent_error_type, eval_error_type, sandbox_error, sandbox_error_kind
        )
        metrics = TerminalBenchMetrics(
            ray_queue_time=time.time() - cfg.ray_queue_timestamp,
            resolved=resolved,
            agent_timed_out=agent_timed_out,
            container_timed_out=container_timed_out,
            sandbox_failed=sandbox_failed,
            mask_sample=bool(container_timed_out or agent_timed_out or sandbox_failed),
            failure_kind=failure_kind,
            failure_reason=failure_reason,
            agent_run_time=agent_run_time,
            eval_run_time=eval_run_time,
            total_run_time=total_run_time,
        )
        update_metrics(cfg.metrics_fpath, metrics.model_dump())
        return resolved


@ray.remote(scheduling_strategy="SPREAD", runtime_env={"py_executable": sys.executable}, num_cpus=0.1)
def _run_remote(params_dict: dict) -> bool:
    AnyTerminalInstanceConfig.model_rebuild(force=True)
    RunTerminalAgent.model_rebuild(force=True)
    params = AnyTerminalInstanceConfig.model_validate(params_dict)
    return asyncio.run(RunTerminalAgent(config=params).process_single_datapoint())


### Agent server


class AnyTerminalAgent(SimpleResponsesAPIAgent):
    """Runs any Gym agent harness inside a Terminal Bench task sandbox."""

    ray_enabled = True

    config: AnyTerminalAgentConfig
    model_config = ConfigDict(arbitrary_types_allowed=True)

    _sem: Optional[Semaphore] = None
    _server: Optional[AnyTerminalServerConfig] = None

    def model_post_init(self, context: Any) -> None:
        self._sem = Semaphore(self.config.concurrency)
        self.config.sandbox_default_metadata = resolve_provider_metadata(
            self.config.sandbox_provider, self.server_client.global_config_dict
        )
        self.config.sandbox_provider = resolve_provider_config(
            self.config.sandbox_provider, self.server_client.global_config_dict
        )

        model_url = self.config.sandbox_model_base_url or ""
        if self.config.model_server is not None:
            model_cfg = get_first_server_config_dict(
                self.server_client.global_config_dict, self.config.model_server.name
            )
            if not model_url:
                model_url = self.server_client._build_server_base_url(model_cfg)

        # Real model identifier the policy server serves, set via +policy_model_name=... at run time.
        model_name = str(self.server_client.global_config_dict.get("policy_model_name") or "")

        workspace = Path(__file__).parent
        provider_name = next(iter(self.config.sandbox_provider), "docker")
        remote_provider = provider_name not in {"apptainer", "docker"}
        runtime_source = self.config.agent_runtime_source
        agent_deps_dir = workspace
        agent_deps_archive = None
        agent_deps_url = None
        if runtime_source == "auto":
            agent_deps_dir = GymAgentHarnessProcessor(config=self.config).setup()
        elif runtime_source == "baked":
            if not remote_provider:
                raise ValueError("agent_runtime_source=baked is only valid for remote sandbox providers")
        elif "://" in runtime_source:
            if not remote_provider:
                raise ValueError("URL agent_runtime_source is only valid for remote sandbox providers")
            agent_deps_url = runtime_source
        else:
            if not remote_provider:
                raise ValueError("archive agent_runtime_source is only valid for remote sandbox providers")
            agent_deps_archive = Path(runtime_source).expanduser()
            if not agent_deps_archive.is_file():
                raise ValueError(f"agent runtime archive not found: {agent_deps_archive}")
        if remote_provider and runtime_source == "auto":
            agent_deps_archive = workspace / f".{agent_deps_dir.name}.tar.gz"
            sentinel = agent_deps_dir / ".installed"
            # Packing takes no lock across processes and writes through one fixed temporary file name.
            # With num_workers > 1, the main process builds this server before uvicorn starts the workers,
            # so the archive is already newer than the sentinel when the workers get here, and they skip packing.
            if not agent_deps_archive.exists() or agent_deps_archive.stat().st_mtime < sentinel.stat().st_mtime:
                temporary = agent_deps_archive.with_suffix(".tmp")
                with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
                    archive.add(agent_deps_dir, arcname=".")
                temporary.replace(agent_deps_archive)
        results_dir = workspace / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        base_results_dir = self.config.results_dir
        if base_results_dir is None:
            session_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
            base_results_dir = results_dir / f"anyterminal_results_{session_id}"
        else:
            session_id = base_results_dir.name
        base_results_dir.mkdir(parents=True, exist_ok=True)

        self._server = AnyTerminalServerConfig(
            run_session_id=session_id,
            base_results_dir=base_results_dir,
            model_server_url=model_url,
            model_name=model_name,
            nemo_gym_root=PARENT_DIR,
            agent_deps_dir=agent_deps_dir,
            agent_deps_archive=agent_deps_archive,
            agent_deps_url=agent_deps_url,
        )
        super().model_post_init(context)

    @staticmethod
    def _ray_resource_opts(params: AnyTerminalInstanceConfig) -> dict:
        """Reserve the container's cpu/memory footprint in the Ray scheduler so concurrent containers
        don't oversubscribe the host — the main cause of the compute-starved "productive-but-timed-out"
        runs. The launcher task mostly awaits the sandbox exec calls, so these reservations are a
        proxy for the container's real resource use. Memory reserves the task's memory_mb +
        agent_overhead_mb (the in-container agent harness)."""

        def _f(key):
            v = params.problem_info.get(key)
            try:
                return float(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        cpus = _f("cpus")
        mem_mb = _f("memory_mb")
        opts: dict = {"num_cpus": cpus if (cpus and cpus > 0) else 1}
        if mem_mb and mem_mb > 0:
            opts["memory"] = (int(mem_mb) + params.agent_overhead_mb) * 1024 * 1024
        gpus = _f("gpus") or 0
        if gpus > 0:
            opts["num_gpus"] = gpus
        return opts

    # Per-instance setup

    def _setup_params(
        self, body: NeMoGymResponseCreateParamsNonStreaming, rollout_id: Optional[str] = None
    ) -> AnyTerminalInstanceConfig:
        problem_info = dict(body.metadata or {})
        task_name = problem_info.get("task_name", problem_info.get("instance_id", "unknown"))

        # Fill in workdir and timeouts from task.toml/Dockerfile if not in JSONL metadata.
        task_dir = Path(problem_info["task_dir"])
        if not all(k in problem_info for k in ("workdir", "agent_timeout_sec", "verifier_timeout_sec")):
            problem_info.update({k: v for k, v in _read_task_meta(task_dir).items() if k not in problem_info})

        instance_dir = f"{task_name}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        persistent_dir = self._server.base_results_dir / instance_dir
        persistent_dir.mkdir(parents=True, exist_ok=True)
        verifier_dir = persistent_dir / "verifier"
        verifier_dir.mkdir(parents=True, exist_ok=True)

        agent_run_id = f"{task_name}_{int(time.time())}_{uuid.uuid4().hex[:8]}"

        # Per-task timeouts override config defaults when available, unless global_agent_timeout is set.
        config_overrides = {}
        if self.config.global_agent_timeout is not None:
            config_overrides["tb_agent_timeout"] = self.config.global_agent_timeout
        elif problem_info.get("agent_timeout_sec"):
            config_overrides["tb_agent_timeout"] = int(float(problem_info["agent_timeout_sec"]))
        if problem_info.get("verifier_timeout_sec"):
            config_overrides["tb_eval_timeout"] = int(float(problem_info["verifier_timeout_sec"]))

        # The container must outlive the task, or it gets torn down mid-run and the task scores as
        # a real failure instead of the infra issue it is. Mirrors anyswe_agent's derivation
        # (swebench_agent_timeout + swebench_tests_timeout + 600).
        effective_agent_timeout = config_overrides.get("tb_agent_timeout", self.config.tb_agent_timeout)
        effective_eval_timeout = config_overrides.get("tb_eval_timeout", self.config.tb_eval_timeout)
        required_ttl = effective_agent_timeout + effective_eval_timeout + 600
        if required_ttl > self.config.tb_sandbox_ttl:
            config_overrides["tb_sandbox_ttl"] = required_ttl

        server_config = self._server.model_dump()
        # A sandbox_model_base_url relays to the same model server, so it keeps the rollout path that attributes calls.
        # The rollout path goes before /v1, which the in-box runner adds back, so a relay URL given with /v1 drops it.
        if self.config.model_server is not None and server_config["model_server_url"]:
            server_config["model_server_url"] = apply_rollout_prefix(
                server_config["model_server_url"].rstrip("/").removesuffix("/v1"),
                rollout_id,
                token_capture=self._token_id_capture_enabled(),
            )

        params = AnyTerminalInstanceConfig(
            **{**self.config.model_dump(), **config_overrides},
            **server_config,
            problem_info=problem_info,
            body=body,
            persistent_dir=persistent_dir,
            verifier_dir=verifier_dir,
            agent_run_id=agent_run_id,
            metrics_fpath=persistent_dir / "nemo_gym_metrics.json",
            container=_format_container(
                self.config.container_formatter, task_name, problem_info.get("docker_image", "ubuntu:22.04")
            ),
            ray_queue_timestamp=time.time(),
        )
        params.metrics_fpath.write_text("{}")

        # Write instruction.txt + agent_runner.py, then resolve the in-sandbox run command.
        params.agent_command_str = GymAgentHarnessProcessor(config=params).get_run_command()

        return params

    # Request handlers

    async def _responses(
        self, body: NeMoGymResponseCreateParamsNonStreaming, rollout_id: Optional[str] = None
    ) -> NeMoGymResponse:
        params = self._setup_params(body, rollout_id)
        (params.persistent_dir / "params.json").write_text(_safe_config_json(params, indent=2))
        try:
            return await self._inner_responses(params)
        except Exception:
            tb_path = params.persistent_dir / "traceback.err"
            tb_path.write_text(format_exc())
            print(f"[{params.task_name}] exception: see {tb_path}", file=sys.stderr)
            raise

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        return await self._responses(body)

    async def _inner_responses(self, params: AnyTerminalInstanceConfig) -> NeMoGymResponse:
        await _run_remote.options(**self._ray_resource_opts(params)).remote(params.model_dump())

        persisted = TerminalBenchMetrics.model_validate_json(params.metrics_fpath.read_text())
        mask_sample = bool(
            persisted.mask_sample
            or persisted.container_timed_out
            or persisted.agent_timed_out
            or persisted.sandbox_failed
        )
        update_metrics(params.metrics_fpath, {"mask_sample": mask_sample})

        response_path = params.persistent_dir / "response.json"
        output_items, tools, usage = [], [], None
        if response_path.exists():
            try:
                data = json.loads(response_path.read_text())
                data["model"] = params.model_name
                saved = NeMoGymResponse.model_validate(data)
                output_items = saved.output
                tools = saved.tools or []
                usage = saved.usage
            except (json.JSONDecodeError, ValueError) as e:
                print(f"[{params.task_name}] response.json unreadable ({e}), treating as empty response", flush=True)

        return NeMoGymResponse(
            id=f"anyterminal-{params.instance_id}",
            created_at=int(time.time()),
            model=params.model_name,
            object="response",
            output=output_items,
            parallel_tool_calls=params.body.parallel_tool_calls,
            tool_choice=params.body.tool_choice,
            tools=tools,
            usage=usage,
            metadata={
                "input": json.dumps(params.body.model_dump(mode="json").get("input") or []),
                "metrics": params.metrics_fpath.read_text(),
                "instance_config": _safe_config_json(params),
            },
        )

    async def run(self, body: AnyTerminalRunRequest) -> AnyTerminalVerifyResponse:
        async with self._sem:
            body.responses_create_params.parallel_tool_calls = True
            body.responses_create_params.tool_choice = "auto"
            response = await self._responses(body.responses_create_params, self.rollout_id_from_run(body))

            meta, response.metadata = response.metadata, None
            metrics = TerminalBenchMetrics.model_validate_json(meta["metrics"])

            return AnyTerminalVerifyResponse(
                responses_create_params=body.responses_create_params.model_dump()
                | {
                    "input": json.loads(meta["input"]),
                    "tools": [t.model_dump() for t in (response.tools or [])],
                    "model": response.model,
                },
                response=response,
                reward=1.0 if metrics.resolved else 0.0,
                **metrics.model_dump(),
                instance_config=AnyTerminalInstanceConfig.model_validate_json(meta["instance_config"]).model_dump(),
            )


if __name__ == "__main__":
    AnyTerminalAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = AnyTerminalAgent.run_webserver()  # noqa: F401
