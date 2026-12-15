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
import importlib.metadata
import json
import os
import re
import shlex
import sys
import tomllib
from os import environ
from pathlib import Path
from subprocess import Popen
from sys import stderr, stdout
from typing import IO, Any, Iterable, Mapping

from omegaconf import DictConfig
from packaging.utils import canonicalize_name

from nemo_gym import PARENT_DIR
from nemo_gym.global_config import (
    HEAD_SERVER_DEPS_KEY_NAME,
    NEMO_GYM_LOG_DIR_KEY_NAME,
    PIP_INSTALL_VERBOSE_KEY_NAME,
    PYTHON_VERSION_KEY_NAME,
    SKIP_VENV_IF_PRESENT_KEY_NAME,
    UV_CACHE_DIR_KEY_NAME,
    UV_LOCK_TIMEOUT_KEY_NAME,
    UV_PIP_SET_PYTHON_KEY_NAME,
    UV_VENV_DIR_KEY_NAME,
    get_global_config_dict,
)


def _get_nemo_gym_install_flags() -> str:
    """
    Build uv pip install flags for nemo-gym in sub-venvs.

    Supports:
    - Pre-release versions via NEMO_GYM_ALLOW_PRERELEASE=true
    - Custom PyPI indexes via UV_INDEX_URL, UV_EXTRA_INDEX_URL, UV_INDEX_STRATEGY
    - Auto-detection of parent venv version for consistency

    Returns:
        String of flags to add to 'uv pip install nemo-gym'
        Example: "--pre --index-url https://test.pypi.org/simple/ ==0.2.1rc0"
    """
    flags = ""

    # 1. Pre-release flag
    allow_prerelease = os.getenv("NEMO_GYM_ALLOW_PRERELEASE", "").lower() == "true"
    if allow_prerelease:
        flags += "--pre "
        # When pre-releases are enabled, also use unsafe-best-match strategy if not already set
        if not os.getenv("UV_INDEX_STRATEGY"):
            flags += "--index-strategy unsafe-best-match "
        # Pin fastapi<1.0 to avoid broken test.pypi package
        flags += "'fastapi<1.0' "

    # 2. Index URLs (respects uv's standard env vars)
    index_url = os.getenv("UV_INDEX_URL")
    if index_url:
        flags += f"--index-url {index_url} "

    extra_index_url = os.getenv("UV_EXTRA_INDEX_URL")
    if extra_index_url:
        flags += f"--extra-index-url {extra_index_url} "

    # Explicit index strategy (overrides auto-set above)
    index_strategy = os.getenv("UV_INDEX_STRATEGY")
    if index_strategy:
        flags += f"--index-strategy {index_strategy} "

    return flags


def _get_nemo_gym_version_spec(is_editable_install: bool) -> str:
    """
    Detect nemo-gym version from parent venv and return version specifier.

    Args:
        is_editable_install: Whether nemo-gym is installed in editable mode in parent venv

    Returns:
        Version specifier string (e.g., "==0.2.1rc0") or empty string
    """
    # Don't pin version for editable installs (development mode)
    if is_editable_install:
        return ""

    try:
        parent_version = importlib.metadata.version("nemo-gym")
        # Pin to exact version for consistency between parent and sub-venvs
        return f"=={parent_version}"
    except importlib.metadata.PackageNotFoundError:
        # nemo-gym not installed in parent venv (shouldn't happen, but be safe)
        return ""


_NEMO_GYM_REQUIREMENT_ERE = r"^[[:space:]]*(-e[[:space:]]+)?nemo[-_.]+gym([^A-Za-z0-9_.-]|$)"
_NEMO_GYM_REQUIREMENT_RE = re.compile(
    r"^\s*(?:-e\s+)?nemo[-_.]+gym(?![A-Za-z0-9_.-])\s*(?:\[(?P<extras>[^\]]*)\])?", re.IGNORECASE
)


def _local_nemo_gym_extras(requirements_fpath: Path) -> str:
    """The extras a server requests on its Gym requirement lines, formatted as `[a,b]`, or "" for none.

    A server outside a Gym checkout gets Gym from its parent installation instead of its own `nemo-gym[...]` line, so
    the line's extras must be carried over or their dependencies are never installed.
    """
    return _nemo_gym_extras(requirements_fpath.read_text().splitlines())


def _nemo_gym_extras(requirements: Iterable[str]) -> str:
    """The extras requested on the Gym requirements among ``requirements``, formatted as `[a,b]`, or "" for none."""
    extras: list[str] = []
    for line in requirements:
        match = _NEMO_GYM_REQUIREMENT_RE.match(line)
        if match is None or not match.group("extras"):
            continue
        for extra in match.group("extras").split(","):
            extra = extra.strip()
            if extra and extra not in extras:
                extras.append(extra)
    return f"[{','.join(extras)}]" if extras else ""


def _is_gym_checkout(root: Path) -> bool:
    """Whether ``root`` is a NeMo Gym source checkout, not just any project with a ``pyproject.toml``.

    A server directory two levels below a Gym checkout installs Gym from that checkout. An external
    repository that keeps its own servers in ``resources_servers/<name>`` has a ``pyproject.toml`` of its
    own and gets Gym from the parent installation instead.
    """
    try:
        with open(root / "pyproject.toml", "rb") as f:
            project = tomllib.load(f).get("project")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False
    name = project.get("name") if isinstance(project, dict) else None
    return isinstance(name, str) and canonicalize_name(name) == "nemo-gym"


def _get_nemo_gym_git_spec() -> str | None:
    """Return a direct reference suffix for the parent's recorded Git commit."""
    try:
        direct_url = importlib.metadata.distribution("nemo-gym").read_text("direct_url.json")
        source = json.loads(direct_url or "{}")
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return None

    vcs = source.get("vcs_info") if isinstance(source, dict) else None
    if isinstance(vcs, dict) and vcs.get("vcs") == "git":
        url = source.get("url")
        commit = vcs.get("commit_id")
        if isinstance(url, str) and url and isinstance(commit, str) and commit:
            subdirectory = source.get("subdirectory")
            fragment = f"#subdirectory={subdirectory}" if isinstance(subdirectory, str) and subdirectory else ""
            return f" @ git+{url}@{commit}{fragment}"
    return None


def get_venv_path(dir_path: Path, global_config_dict: DictConfig) -> Path:
    """Resolve the venv a server runs from: ``uv_venv_dir/<type>/<name>/.venv``, else ``<server dir>/.venv``.

    Callers need this to launch a server with the venv's own interpreter rather than trusting whatever
    ``bin/activate`` puts on PATH. A venv copied or moved after creation keeps the *original* prefix
    hard-coded in ``bin/activate``, so sourcing it silently hands the server a different interpreter than
    the one ``uv_venv_dir`` asked for.
    """
    root_venv_path = Path(global_config_dict[UV_VENV_DIR_KEY_NAME])
    if root_venv_path.resolve() != PARENT_DIR.resolve():
        return Path(root_venv_path, *dir_path.parts[-2:], ".venv").absolute()
    return (dir_path / ".venv").absolute()


def setup_env_command(dir_path: Path, global_config_dict: DictConfig, prefix: str) -> str:
    head_server_deps = global_config_dict[HEAD_SERVER_DEPS_KEY_NAME]

    venv_path = get_venv_path(dir_path, global_config_dict)

    python_version = shlex.quote(global_config_dict[PYTHON_VERSION_KEY_NAME])
    uv_venv_cmd = f"uv venv --seed --allow-existing --python {python_version} {shlex.quote(str(venv_path))}"

    venv_python_fpath = venv_path / "bin/python"
    venv_activate_fpath = venv_path / "bin/activate"
    skip_venv_if_present = global_config_dict[SKIP_VENV_IF_PRESENT_KEY_NAME]
    should_skip_venv_setup = bool(skip_venv_if_present) and venv_python_fpath.exists() and venv_activate_fpath.exists()
    activate_cmd = f"source {shlex.quote(str(venv_activate_fpath))}"
    if should_skip_venv_setup:
        # Reuse existing environments, including prebuilt venvs without Gym's
        # completion marker or writable setup-lock directories.
        return f"cd {shlex.quote(str(dir_path))} && {activate_cmd}"

    # explicitly set python path if specified. In Google colab, gym env start fails due to uv pip install falls back to system python (/usr) without this and errors.
    # not needed for most clusters. should be safe in all scenarios, but only minimally tested outside of colab.
    # see discussion and examples here: https://github.com/NVIDIA-NeMo/Gym/pull/526#issuecomment-3676230383
    uv_pip_set_python = global_config_dict.get(UV_PIP_SET_PYTHON_KEY_NAME, False)
    uv_pip_python_flag = f"--python {shlex.quote(str(venv_python_fpath))} " if uv_pip_set_python else ""

    verbose_flag = "-v " if global_config_dict.get(PIP_INSTALL_VERBOSE_KEY_NAME) else ""

    git_spec = _get_nemo_gym_git_spec()
    server_root = dir_path.resolve().parent.parent
    is_editable_install = (server_root / "pyproject.toml").exists()
    if git_spec:
        # A Git-installed parent must not mistake an external project's manifest for Gym's checkout.
        is_editable_install = _is_gym_checkout(server_root)

    try:
        has_pyproject_toml = (dir_path / "pyproject.toml").exists()
        has_requirements_txt = (dir_path / "requirements.txt").exists()
        if has_pyproject_toml and has_requirements_txt:
            raise RuntimeError(
                f"Found both pyproject.toml and requirements.txt for uv venv setup in server dir: {dir_path}. Please only use one or the other!"
            )
        elif has_pyproject_toml:
            if is_editable_install:
                install_cmd = (
                    f"""uv pip install {verbose_flag}{uv_pip_python_flag}'-e .' {" ".join(head_server_deps)}"""
                )
            else:
                # Use the parent Git commit when recorded, otherwise its version from the package index.
                install_flags = _get_nemo_gym_install_flags()
                version_spec = _get_nemo_gym_version_spec(is_editable_install)
                gym_install = f"nemo-gym{version_spec}"
                no_sources = "--no-sources "
                target = "'-e .'"
                git_options = ""
                if git_spec:
                    metadata = tomllib.loads((dir_path / "pyproject.toml").read_text())
                    extras = _nemo_gym_extras(metadata.get("project", {}).get("dependencies", []))
                    if metadata.get("tool", {}).get("uv", {}).get("package") is False:
                        target = "--requirements pyproject.toml"
                    gym_install = shlex.quote(f"nemo-gym{extras}{git_spec}")
                    # Override the server's version pin, but let an explicit server URL override win.
                    gym_override = shlex.quote(f"nemo-gym{extras}{version_spec}")
                    git_options = f"--overrides <(printf '%s\\n' {gym_override}) "
                    # A CLI constraint replaces UV_CONSTRAINT, so forward its existing files.
                    git_options += "".join(
                        f"--constraint={shlex.quote(path)} " for path in environ.get("UV_CONSTRAINT", "").split()
                    )
                    git_options += f"--constraint <(printf '%s\\n' {shlex.quote(f'nemo-gym{git_spec}')}) "
                    if not dir_path.resolve().is_relative_to(PARENT_DIR.resolve()):
                        no_sources = "--no-sources-package nemo-gym "
                install_cmd = (
                    f"""uv pip install {verbose_flag}{uv_pip_python_flag}{install_flags}{gym_install} && """
                    f"""uv pip install {verbose_flag}{uv_pip_python_flag}{no_sources}{git_options}"""
                    f"""{target} {" ".join(head_server_deps)}"""
                )
        elif has_requirements_txt:
            has_overrides_txt = (dir_path / "overrides.txt").exists()
            override_flag = "--override overrides.txt " if has_overrides_txt else ""
            if is_editable_install:
                install_cmd = f"""uv pip install {verbose_flag}{uv_pip_python_flag}{override_flag}-r requirements.txt {" ".join(head_server_deps)}"""
            else:
                # Use the parent Git commit when recorded, otherwise its version from the package index.
                install_flags = _get_nemo_gym_install_flags()
                version_spec = _get_nemo_gym_version_spec(is_editable_install)
                gym_requirement = f"'nemo-gym{version_spec}'"
                other_requirements = "grep -v -F '../..' requirements.txt"
                if git_spec:
                    extras = _local_nemo_gym_extras(dir_path / "requirements.txt")
                    gym_requirement = shlex.quote(f"nemo-gym{extras}{git_spec}")
                    if not dir_path.resolve().is_relative_to(PARENT_DIR.resolve()):
                        # Replace only Gym in an external repository, keeping unrelated local paths.
                        other_requirements = f"grep -v -i -E {shlex.quote(_NEMO_GYM_REQUIREMENT_ERE)} requirements.txt"
                    other_requirements = f"{{ {other_requirements} || [ $? -eq 1 ]; }}"
                install_cmd = (
                    f"""(echo {gym_requirement} && {other_requirements}) | """
                    f"""uv pip install {verbose_flag}{uv_pip_python_flag}{install_flags}{override_flag}-r /dev/stdin {" ".join(head_server_deps)}"""
                )
        else:
            raise RuntimeError(
                f"Missing pyproject.toml or requirements.txt for uv venv setup in server dir: {dir_path}"
            )

        # Component pyprojects can shadow the checkout policy. Enforce the shim
        # substitution for every installer path, including setup.py dependencies.
        exclusions = "--excludes <(printf '%s\\n' orjson) "
        exclusions += "".join(f"--excludes={shlex.quote(path)} " for path in environ.get("UV_EXCLUDE", "").split())
        install_cmd = install_cmd.replace("uv pip install ", f"uv pip install {exclusions}")
        prefix_cmd = f" > >(sed 's/^/({prefix}) /') 2> >(sed 's/^/({prefix}) /' >&2)"
        install_command = f"{uv_venv_cmd}{prefix_cmd} && {activate_cmd} && {install_cmd}{prefix_cmd}"

    except RuntimeError as error:
        if not skip_venv_if_present:
            raise
        # A ready environment needs no manifest. Fail only if the locked
        # readiness check determines that installation is required.
        install_command = f"printf '%s\\n' {shlex.quote(str(error))} >&2; exit 1"

    # When setup is needed, serialize installers and recheck readiness under
    # the lock in case another server completes installation before this one.
    setup_command = [
        sys.executable,
        str(Path(__file__).with_name("_venv_setup.py")),
        "--venv",
        str(venv_path),
        "--command",
        install_command,
    ]
    if skip_venv_if_present:
        setup_command.append("--skip-if-ready")

    return f"cd {shlex.quote(str(dir_path))} && {shlex.join(setup_command)} && {activate_cmd}"


def run_command(
    command: str,
    working_dir_path: Path,
    server_name: str = "",
    project_root: Path | None = None,
    *,
    global_config_dict: DictConfig | None = None,
    stdout_target: IO[Any] | None = None,
    stderr_target: IO[Any] | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> Popen:
    if global_config_dict is None:
        global_config_dict = get_global_config_dict()

    work_dir = f"{working_dir_path.absolute()}"
    custom_env = environ.copy()
    if extra_env is not None:
        custom_env.update(extra_env)
    # The server dir on PYTHONPATH lets `import app` work. When a caller passes `project_root` (the
    # dir containing resources_servers/, responses_api_agents/, ...), it's added so generated
    # `resources_servers.<name>.app`-style imports resolve from outside a repo checkout — opt-in, so
    # this generic helper doesn't bake a layout assumption in for its other callers.
    py_path_entries = [work_dir]
    if project_root is not None:
        py_path_entries.append(f"{project_root.absolute()}")
    existing_py_path = custom_env.get("PYTHONPATH")
    if existing_py_path:
        py_path_entries.append(existing_py_path)
    custom_env["PYTHONPATH"] = ":".join(py_path_entries)

    custom_env["UV_CACHE_DIR"] = global_config_dict[UV_CACHE_DIR_KEY_NAME]
    # Servers start concurrently and contend for the lock on that shared cache, so the wait has to
    # cover a cold install of the slowest one rather than uv's 300s default.
    uv_lock_timeout = global_config_dict.get(UV_LOCK_TIMEOUT_KEY_NAME)
    if uv_lock_timeout is not None:
        custom_env["UV_LOCK_TIMEOUT"] = str(uv_lock_timeout)

    log_dir = global_config_dict.get(NEMO_GYM_LOG_DIR_KEY_NAME)
    if log_dir:
        safe_name = (server_name or working_dir_path.name).replace("/", "_")
        log_path = Path(log_dir) / f"{safe_name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = f"set -o pipefail; ({command}) 2>&1 | tee -a {log_path}"

    redirect_stdout = stdout if stdout_target is None else stdout_target
    redirect_stderr = stderr if stderr_target is None else stderr_target
    return Popen(
        command,
        executable="/bin/bash",
        shell=True,
        env=custom_env,
        stdout=redirect_stdout,
        stderr=redirect_stderr,
    )
