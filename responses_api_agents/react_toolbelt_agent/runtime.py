# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Fetches the upstream runner (Apache-2.0) and Harbor adapter (CC BY 4.0) unchanged at build time.
# https://github.com/Mercor-Intelligence/archipelago/tree/888cfeef61d2b2244e9db2abd33d4241aa155c85/agents
# https://huggingface.co/datasets/mercor/apex-agents-pro/tree/bf0de4575ba21dd0e51eeac45e23d194b9fc9012/agents/react_toolbelt_harbor

"""Build Mercor's pinned ReAct Toolbelt environment on the agent server for offline sandboxes."""

import ast
import asyncio
import hashlib
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from nemo_gym.sandbox import AsyncSandbox, SandboxPlatform, SandboxPythonRuntime, read_text


ARCHIPELAGO_COMMIT = "888cfeef61d2b2244e9db2abd33d4241aa155c85"
_REPOSITORY = "https://github.com/Mercor-Intelligence/archipelago.git"
_LOCK_SHA256 = "a351ace951af24da4e74856ae2425d9df5e86919539c78a1dd9c9012c802f90d"
_DATASET = "mercor/apex-agents-pro"
_DATASET_REVISION = "bf0de4575ba21dd0e51eeac45e23d194b9fc9012"
_LOCAL_SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/apex_agents_pro/data" / _DATASET_REVISION
_ADAPTER_HASHES = {
    "agent.py": "e3b57554e3ce8bae76f15911305dbb00b3b968a200d96231cbd7ea9e24ebe3ef",
    "run_toolbelt.py": "ee23114cc43f6d499dace3f4b3cbd148edfeab688b8f0a18a0cfc6b48809c690",
}
_PROMPT_SHA256 = "33eceee31b883b8ef3c585c90ef4ea89c64ba36391acc8e87368e6647eab3c15"
# The only addition to the exported lock is Gym's aiohttp transport for the pinned HTTPX 0.28.
_TRANSPORT = "httpx-aiohttp==0.2.0"
_TRANSPORT_WHEEL_SHA256 = "ccd6eb19ba18805476096e8ef0b369a6beda3955db145a538979eface2fce7ff"


def _adapter_file(name: str) -> bytes:
    relative = f"agents/react_toolbelt_harbor/{name}"
    path = _LOCAL_SOURCE / relative
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(_DATASET, relative, repo_type="dataset", revision=_DATASET_REVISION))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _ADAPTER_HASHES[name]:
        raise ValueError(f"{path} does not match {_DATASET}@{_DATASET_REVISION}")
    return data


def _prompt() -> str:
    # Reading the literal avoids importing Harbor, or executing the downloaded adapter on the host.
    for node in ast.parse(_adapter_file("agent.py")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "DEFAULT_SYSTEM_PROMPT" for target in node.targets
        ):
            prompt = ast.literal_eval(node.value)
            if isinstance(prompt, str) and hashlib.sha256(prompt.encode()).hexdigest() == _PROMPT_SHA256:
                return prompt
    raise ValueError("Missing or unexpected DEFAULT_SYSTEM_PROMPT in Mercor's Harbor adapter")


def _checkout(directory: Path) -> Path:
    """Check out just the source and lock used by the pinned Harbor adapter."""
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
    subprocess.run(["git", "fetch", "-q", "--depth=1", _REPOSITORY, ARCHIPELAGO_COMMIT], cwd=directory, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "FETCH_HEAD"], cwd=directory, text=True, errors="replace")
    if revision.strip() != ARCHIPELAGO_COMMIT:
        raise ValueError(f"Expected Archipelago {ARCHIPELAGO_COMMIT}, received {revision.strip()}")
    subprocess.run(
        [
            "git",
            "checkout",
            "-q",
            ARCHIPELAGO_COMMIT,
            "--",
            "agents/runner",
            "agents/pyproject.toml",
            "agents/uv.lock",
            "LICENSE",
        ],
        cwd=directory,
        check=True,
    )
    source = directory / "agents"
    if hashlib.sha256((source / "uv.lock").read_bytes()).hexdigest() != _LOCK_SHA256:
        raise ValueError(f"Unexpected agents/uv.lock at Archipelago {ARCHIPELAGO_COMMIT}")
    return source


def _install_wheels(source: Path, site: Path, *, python_version: str, wheel_platform: str) -> None:
    requirements = source / "requirements.txt"
    # Mercor excludes the default dev and Stirrup groups. The frozen export already accounts for
    # upstream overrides, so a second dependency resolution would change the environment.
    with requirements.open("w") as output:
        subprocess.run(
            ["uv", "export", "--frozen", "--no-default-groups", "--no-emit-project"],
            stdout=output,
            cwd=source,
            check=True,
        )
        output.write(f"\n{_TRANSPORT} --hash=sha256:{_TRANSPORT_WHEEL_SHA256}\n")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--no-config",
            "--no-deps",
            "--require-hashes",
            "--only-binary",
            ":all:",
            "--python-platform",
            wheel_platform,
            "--python-version",
            python_version,
            "--target",
            str(site),
            "--link-mode",
            "copy",
            "-r",
            str(requirements),
        ],
        cwd=source,
        check=True,
    )


class _ToolbeltRuntime(SandboxPythonRuntime):
    async def _build_site_packages(self, platform: SandboxPlatform, destination: Path) -> None:
        await asyncio.to_thread(self._build, platform.wheel_platform, destination)

    def _build(self, wheel_platform: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            scratch = Path(temporary).resolve()
            source = _checkout(scratch)
            prompt = _prompt()
            runner = _adapter_file("run_toolbelt.py")
            python = scratch / "python"
            site = python / "lib" / f"python{self.python_version.rsplit('.', 1)[0]}" / "site-packages"
            _install_wheels(source, site, python_version=self.python_version, wheel_platform=wheel_platform)
            # The upstream project wheel omits the runner subpackages. Ship the checkout unchanged.
            shutil.copytree(source / "runner", site / "runner")
            shutil.copyfile(source.parent / "LICENSE", site / "archipelago-LICENSE")
            (site / "run_toolbelt.py").write_bytes(runner)
            (python / "toolbelt-prompt.txt").write_text(prompt)
            archive = scratch / "packages.tar.gz"
            with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
                bundle.add(python, arcname="python")
            os.replace(archive, destination)


RUNTIME = _ToolbeltRuntime(
    harness="react-toolbelt",
    requirements=(f"git+{_REPOSITORY}@{ARCHIPELAGO_COMMIT}", f"{_DATASET}@{_DATASET_REVISION}", _TRANSPORT),
    constraints=(),
    # LiteLLM ships both tokenizer caches and a model cost map. Disable its import-time network lookup.
    import_check=(
        "import os; os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='true'; "
        "os.environ.pop('CUSTOM_TIKTOKEN_CACHE_DIR', None); "
        "from run_toolbelt import ReActAgent; from httpx_aiohttp import HttpxAiohttpClient"
    ),
)


async def prepare_runtime(platform: SandboxPlatform) -> tuple[Path, Path]:
    """Prebuild the interpreter and dependencies in Gym's host cache for one sandbox platform."""
    return await RUNTIME.archives(platform)


async def install_runtime(sandbox: AsyncSandbox, *, session_dir: str, timeout_s: float) -> str:
    """Prepare a session and return its verified leaderboard system prompt."""
    result = await sandbox.exec(f"mkdir -p -m 700 -- {shlex.quote(session_dir)}", cwd="/", timeout_s=30)
    if result.return_code != 0 or result.error_type is not None:
        raise RuntimeError(
            f"Cannot prepare ReAct Toolbelt session: {result.error_type or result.stderr or result.stdout}"
        )
    if not await RUNTIME.is_installed(sandbox):
        await RUNTIME.install(sandbox, timeout_s=timeout_s)
    prompt = await read_text(sandbox, path=f"{RUNTIME.directory}/python/toolbelt-prompt.txt")
    if hashlib.sha256(prompt.encode()).hexdigest() != _PROMPT_SHA256:
        raise ValueError("The ReAct Toolbelt runtime has an unexpected system prompt")
    return prompt
