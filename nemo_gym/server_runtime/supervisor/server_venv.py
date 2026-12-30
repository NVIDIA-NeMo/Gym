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
import importlib.util
import json
import os
import platform
import re
import shlex
import sys
import tomllib
from os import environ
from pathlib import Path
from subprocess import Popen
from sys import stderr, stdout
from typing import IO, Any, Iterable, Mapping

from omegaconf import DictConfig, ListConfig
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

import nemo_gym
from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, PARENT_DIR
from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.config.global_config import (
    COMPONENT_EXTRAS_KEY_NAME,
    HEAD_SERVER_CONSTRAINTS_KEY_NAME,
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
from nemo_gym.utils.venv_setup import SETUP_COMPLETE_MARKER


NEMO_GYM_ALLOWED_COMPONENT_ROOTS_ENV_VAR_NAME = "NEMO_GYM_ALLOWED_COMPONENT_ROOTS"


def _validate_component_working_dir(
    working_dir_path: Path,
    *,
    server_name: str,
    environment: dict[str, str],
) -> None:
    """Reject a server resolved outside scheduler-approved component roots."""

    configured_roots = environment.get(NEMO_GYM_ALLOWED_COMPONENT_ROOTS_ENV_VAR_NAME, "")
    if not configured_roots:
        return

    working_dir = working_dir_path.resolve()
    allowed_roots = [Path(value).resolve() for value in configured_roots.split(os.pathsep) if value]
    if not any(working_dir.is_relative_to(root) for root in allowed_roots):
        raise RuntimeError(
            "Gym component path is outside scheduler-approved roots; refusing "
            "to start a potentially stale server. "
            f"server={server_name or working_dir_path.name}, "
            f"working_dir={working_dir}, allowed_roots={allowed_roots}"
        )
    print(
        "NEMO_GYM_COMPONENT_PATH_GATE|"
        f"server={server_name or working_dir_path.name}|"
        f"working_dir={working_dir}|allowed_roots={configured_roots}",
        flush=True,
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


# A requirements line that installs Gym in any form: `-e nemo-gym[dev,sandbox] @ ../../` in a server of a Gym checkout,
# `-e nemo-gym[dev] @ ../../../Gym` in an external repository developed against one, or a pin such as `nemo-gym==0.7.0`.
# A server outside a Gym checkout gets Gym from its parent installation instead. The ERE is the same pattern for grep.
# Package names compare case-insensitively with runs of `-`, `_` and `.` equal (`NeMo-Gym`, `nemo.gym`), so grep runs
# with `-i`.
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


def _get_nemo_gym_version_spec() -> str:
    """
    Detect nemo-gym version from parent venv and return version specifier.

    Returns:
        Version specifier string (e.g., "==0.2.1rc0") or empty string
    """
    try:
        parent_version = importlib.metadata.version("nemo-gym")
        # Pin to exact version for consistency between parent and sub-venvs
        return f"=={parent_version}"
    except importlib.metadata.PackageNotFoundError:
        # nemo-gym not installed in parent venv (shouldn't happen, but be safe)
        return ""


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


def _is_complete_venv(venv_path: Path) -> bool:
    """Whether skip_venv_if_present may reuse ``venv_path``: it needs the marker written after a successful setup.

    A cancelled install leaves bin/python and bin/activate without its packages, so those alone are not enough.
    """
    if not ((venv_path / "bin/python").exists() and (venv_path / "bin/activate").exists()):
        return False
    if (venv_path / SETUP_COMPLETE_MARKER).is_file():
        return True
    print(
        f"WARNING: {venv_path} has no {SETUP_COMPLETE_MARKER}, so it may be incomplete. Reinstalling. "
        f"To reuse a known-good prebuilt venv, run `touch {venv_path / SETUP_COMPLETE_MARKER}` or rebuild the image.",
        file=sys.stderr,
    )
    return False


def _python_request_admits(request: str, version: str) -> bool:
    """Whether a uv Python request admits ``version``.

    The request is a specifier such as ``>=3.13,<3.14`` or a version such as ``3.13``, optionally prefixed with
    ``cpython@`` or ``cpython``. Requests this cannot interpret, such as ``pypy@3.10`` or the free-threaded
    ``3.13+freethreaded``, admit nothing and are left to uv.
    """
    try:
        candidate = Version(version)
    except InvalidVersion:
        return False
    if platform.python_implementation() == "CPython":
        for prefix in ("cpython@", "cpython"):
            if request.startswith(prefix):
                request = request.removeprefix(prefix)
                break
    try:
        return candidate in SpecifierSet(request)
    except InvalidSpecifier:
        pass
    try:
        requested = Version(request)
    except InvalidVersion:
        return False
    # PEP 440 reads uv's variant suffix (``+freethreaded``, ``+debug``) as a local label; a plain parent build
    # does not satisfy a variant or pre-release request.
    if requested.local is not None or requested.is_prerelease:
        return False
    return candidate.release[: len(requested.release)] == requested.release


def _server_python_request(dir_path: Path, parent_python: str) -> str:
    """The interpreter a server venv is built with: the parent's, unless the server's ``.python-version`` excludes it.

    A range such as ``>=3.13.14,<3.14`` would otherwise let uv pick a different patch release than the parent's,
    and Ray refuses to connect processes whose Python patch versions differ.
    """
    python_version_path = dir_path / ".python-version"
    if not python_version_path.exists():
        return parent_python
    # Like uv, skip blank and comment lines and use the first request.
    lines = python_version_path.read_text(encoding="utf-8").splitlines()
    request = next((line.strip() for line in lines if line.strip() and not line.strip().startswith("#")), "")
    if not request:
        raise RuntimeError(f"Empty Python version in {python_version_path}")
    return parent_python if _python_request_admits(request, parent_python) else request


def _legacy_setup_env_command(dir_path: Path, global_config_dict: DictConfig, prefix: str) -> str:
    head_server_deps = [str(dependency) for dependency in global_config_dict[HEAD_SERVER_DEPS_KEY_NAME]]
    head_server_dep_args = shlex.join(head_server_deps)
    # Pins applied only to packages a server installs anyway, e.g. the parent's exact Ray version.
    head_server_constraints = [
        str(constraint) for constraint in global_config_dict.get(HEAD_SERVER_CONSTRAINTS_KEY_NAME) or []
    ]
    constraint_args = " ".join(shlex.quote(c) for c in head_server_constraints)
    constraint_flag = f"-c <(printf '%s\\n' {constraint_args}) " if head_server_constraints else ""
    # A constraint cannot replace an exact stale pin in a server dependency (for example
    # another Ray version), which makes the solve impossible or splits one Ray cluster across
    # versions. Passing the same pins as overrides replaces such a pin and, like a constraint,
    # never adds a package the server does not require. head_server_deps stay plain
    # requirements, so a server pin that conflicts with them still fails the install loudly.
    parent_override_flag = f"--overrides <(printf '%s\\n' {constraint_args}) " if head_server_constraints else ""

    venv_path = get_venv_path(dir_path, global_config_dict)
    venv_python_fpath = venv_path / "bin/python"
    venv_activate_fpath = venv_path / "bin/activate"
    skip_venv_if_present = global_config_dict[SKIP_VENV_IF_PRESENT_KEY_NAME]
    activate_cmd = f"source {shlex.quote(str(venv_activate_fpath))}"
    if skip_venv_if_present and _is_complete_venv(venv_path):
        # Reuse complete environments without taking the setup lock, so prebuilt read-only venvs work.
        return f"cd {shlex.quote(str(dir_path))} && {activate_cmd}"

    python_request_arg = shlex.quote(
        _server_python_request(dir_path, str(global_config_dict[PYTHON_VERSION_KEY_NAME]))
    )

    # `uv pip --project` has no effect. A server-local uv.toml passed via
    # --config-file is the supported way to keep an enclosing workspace (for
    # example /opt/nemo-rl) from contributing unrelated resolver policy.
    uv_config_path = dir_path / "uv.toml"
    uv_config_flag = f"--config-file {shlex.quote(str(uv_config_path.resolve()))} " if uv_config_path.exists() else ""
    uv_venv_cmd = (
        f"uv venv {uv_config_flag}--seed --allow-existing --python {python_request_arg} {shlex.quote(str(venv_path))}"
    )

    # explicitly set python path if specified. In Google colab, gym env start fails due to uv pip install falls back to system python (/usr) without this and errors.
    # not needed for most clusters. should be safe in all scenarios, but only minimally tested outside of colab.
    # see discussion and examples here: https://github.com/NVIDIA-NeMo/Gym/pull/526#issuecomment-3676230383
    uv_pip_set_python = global_config_dict.get(UV_PIP_SET_PYTHON_KEY_NAME, False)
    uv_pip_python_flag = f"--python {shlex.quote(str(venv_python_fpath))} " if uv_pip_set_python else ""

    verbose_flag = "-v " if global_config_dict.get(PIP_INSTALL_VERBOSE_KEY_NAME) else ""

    # A server is a separate process with its own venv. Allow standard uv
    # configuration in pyproject.toml or uv.toml without leaking those choices
    # into sibling server venvs through process-wide UV_* variables.
    server_uv_flags = f"{uv_config_flag}{parent_override_flag}"

    server_in_gym_checkout = _is_gym_checkout(dir_path.resolve().parent.parent)
    # A server outside a Gym checkout, such as one in an external repository, while Gym itself is an editable
    # checkout: the server venv gets that checkout, so local Gym edits reach it and no unpublished version is pinned.
    parent_gym_checkout = not server_in_gym_checkout and nemo_gym._is_editable_install
    # A built-in server shipped in a wheel install: its `../..` paths point into site-packages, at files a wheel does
    # not ship. Anything else here, including an external repository nested inside an editable Gym checkout, is a
    # repository of its own whose `../..` is itself.
    bundled_in_wheel = not nemo_gym._is_editable_install and dir_path.resolve().is_relative_to(PARENT_DIR.resolve())

    try:
        has_pyproject_toml = (dir_path / "pyproject.toml").exists()
        has_requirements_txt = (dir_path / "requirements.txt").exists()
        if has_pyproject_toml and has_requirements_txt:
            raise RuntimeError(
                f"Found both pyproject.toml and requirements.txt for uv venv setup in server dir: {dir_path}. Please only use one or the other!"
            )
        elif has_pyproject_toml:
            import tomllib

            metadata = tomllib.loads((dir_path / "pyproject.toml").read_text())
            target = (
                "--requirements pyproject.toml"
                if metadata.get("tool", {}).get("uv", {}).get("package") is False
                else "'-e .'"
            )
            if server_in_gym_checkout:
                install_cmd = f"""uv pip install {server_uv_flags}{verbose_flag}{uv_pip_python_flag}{constraint_flag}{target} {head_server_dep_args}"""
            else:
                extras = _nemo_gym_extras(metadata.get("project", {}).get("dependencies", []))
                version_spec = _get_nemo_gym_version_spec()
                git_spec = None if parent_gym_checkout else _get_nemo_gym_git_spec()
                if parent_gym_checkout:
                    gym_install = shlex.quote(f"-e {PARENT_DIR}{extras}")
                else:
                    gym_requirement = f"nemo-gym{extras}{git_spec or version_spec}"
                    gym_install = f"{_get_nemo_gym_install_flags()}{shlex.quote(gym_requirement)}"
                # Only Gym's own source is replaced; the server's other sources, such as a local helper, still apply.
                no_sources = "--no-sources " if bundled_in_wheel else "--no-sources-package nemo-gym "
                # The version override replaces the server's pin and carries its extras. A Git constraint keeps
                # the parent's source while letting uv honor an explicit URL in the server's overrides.
                gym_override = shlex.quote(f"nemo-gym{extras}{version_spec}")
                gym_constraint = ""
                if git_spec:
                    # An explicit --constraint replaces UV_CONSTRAINT. Forward its files when the parent
                    # hasn't already set a CLI constraint.
                    env_constraints = [] if head_server_constraints else environ.get("UV_CONSTRAINT", "").split()
                    gym_constraint = "".join(f"--constraint={shlex.quote(path)} " for path in env_constraints)
                    gym_constraint += f"--constraint <(printf '%s\\n' {shlex.quote(f'nemo-gym{git_spec}')}) "
                install_cmd = (
                    f"""uv pip install {server_uv_flags}{verbose_flag}{uv_pip_python_flag}{constraint_flag}{gym_install} && """
                    f"""uv pip install {server_uv_flags}{verbose_flag}{uv_pip_python_flag}{constraint_flag}{no_sources}"""
                    f"""--overrides <(printf '%s\\n' {gym_override}) {gym_constraint}{target} {head_server_dep_args}"""
                )
        elif has_requirements_txt:
            has_overrides_txt = (dir_path / "overrides.txt").exists()
            override_flag = "--override overrides.txt " if has_overrides_txt else ""
            if server_in_gym_checkout:
                install_cmd = f"""uv pip install {server_uv_flags}{verbose_flag}{uv_pip_python_flag}{constraint_flag}{override_flag}-r requirements.txt {head_server_dep_args}"""
            else:
                extras = _local_nemo_gym_extras(dir_path / "requirements.txt")
                # Only the server's Gym requirements are replaced; other lines, such as `-e ../..` installing the
                # server's own repository, stay. A built-in server in a wheel install drops every `../..` line.
                if bundled_in_wheel:
                    other_requirements = "grep -v -F '../..' requirements.txt"
                else:
                    other_requirements = f"grep -v -i -E {shlex.quote(_NEMO_GYM_REQUIREMENT_ERE)} requirements.txt"
                # grep exits 1 when it selects no line, as for a file of only Gym requirements; with `pipefail` set
                # (a `nemo_gym_log_dir` run) that would fail a correct install. Only 2, a real error, fails it.
                other_requirements = f"{{ {other_requirements} || [ $? -eq 1 ]; }}"
                if parent_gym_checkout:
                    gym_requirement = shlex.quote(f"-e {PARENT_DIR}{extras}")
                    install_flags = ""
                else:
                    install_spec = _get_nemo_gym_git_spec() or _get_nemo_gym_version_spec()
                    gym_requirement = shlex.quote(f"nemo-gym{extras}{install_spec}")
                    install_flags = _get_nemo_gym_install_flags()
                install_cmd = (
                    f"""(echo {gym_requirement} && {other_requirements}) | """
                    f"""uv pip install {server_uv_flags}{verbose_flag}{uv_pip_python_flag}{install_flags}{constraint_flag}{override_flag}-r /dev/stdin {head_server_dep_args}"""
                )
        else:
            raise RuntimeError(
                f"Missing pyproject.toml or requirements.txt for uv venv setup in server dir: {dir_path}"
            )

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
        # Found by module name rather than next to this file, because the script may live in another package.
        # The script itself runs without importing Gym.
        importlib.util.find_spec("nemo_gym.utils.venv_setup").origin,
        "--venv",
        str(venv_path),
        "--command",
        install_command,
    ]
    if skip_venv_if_present:
        setup_command.append("--skip-if-ready")

    return f"cd {shlex.quote(str(dir_path))} && {shlex.join(setup_command)} && {activate_cmd}"


def _is_external_server(dir_path: Path) -> bool:
    """A server outside Gym's own servers: in no Gym checkout, and not shipped inside the installed wheel.

    Its lock pins its own Gym source, so the locked installer would skip the parent's Gym; the legacy installer
    gives it Gym from the parent's installation instead.
    """
    resolved = dir_path.resolve()
    if _is_gym_checkout(resolved.parent.parent):
        return False
    return nemo_gym._is_editable_install or not resolved.is_relative_to(PARENT_DIR.resolve())


def setup_env_command(dir_path: Path, global_config_dict: DictConfig, prefix: str) -> str:
    """Prepare a component from its lock, or retain custom component setup."""
    # External components keep the pre-lock requirements/project contracts.
    # Managed component locks are enforced by repository CI, not user migration.
    if not all((dir_path / name).is_file() for name in ("pyproject.toml", "uv.lock")) or _is_external_server(dir_path):
        return _legacy_setup_env_command(dir_path, global_config_dict, prefix)

    venv_path = get_venv_path(dir_path, global_config_dict)
    venv_activate_fpath = venv_path / "bin/activate"
    skip_venv_if_present = global_config_dict[SKIP_VENV_IF_PRESENT_KEY_NAME]
    activate_cmd = f"source {shlex.quote(str(venv_activate_fpath))}"
    if skip_venv_if_present and _is_complete_venv(venv_path):
        return f"cd {shlex.quote(str(dir_path))} && {activate_cmd}"
    if (dir_path / "requirements.txt").is_file():
        raise RuntimeError(f"Found both pyproject.toml and requirements.txt in {dir_path}; use only one.")

    try:
        sync_command = [
            sys.executable,
            str(Path(__file__).with_name("_locked_env.py")),
            "--project",
            str(dir_path.absolute()),
            "--venv",
            str(venv_path),
            "--python",
            _server_python_request(dir_path, str(global_config_dict[PYTHON_VERSION_KEY_NAME])),
        ]
        extras_by_component = global_config_dict.get(COMPONENT_EXTRAS_KEY_NAME) or {}
        if not isinstance(extras_by_component, Mapping):
            raise RuntimeError("component_extras must map component paths to lists of extra names.")
        component_path = "/".join(dir_path.parts[-2:])
        extras = extras_by_component.get(component_path, [])
        if not isinstance(extras, (list, ListConfig)) or any(
            not isinstance(extra, str) or not extra for extra in extras
        ):
            raise RuntimeError(f"component_extras[{component_path!r}] must be a list of nonempty extra names.")
        for extra in extras:
            sync_command.extend(["--extra", extra])
        for requirement in global_config_dict[HEAD_SERVER_DEPS_KEY_NAME]:
            sync_command.extend(["--requirement", requirement])
        for constraint in global_config_dict.get(HEAD_SERVER_CONSTRAINTS_KEY_NAME) or []:
            sync_command.extend(["--constraint", constraint])
        if global_config_dict.get(PIP_INSTALL_VERBOSE_KEY_NAME):
            sync_command.append("--verbose")
        prefix_cmd = f" > >(sed 's/^/({prefix}) /') 2> >(sed 's/^/({prefix}) /' >&2)"
        install_command = f"{shlex.join(sync_command)}{prefix_cmd}"
    except RuntimeError as error:
        if not skip_venv_if_present:
            raise
        install_command = f"printf '%s\\n' {shlex.quote(str(error))} >&2; exit 1"

    # When setup is needed, serialize installers and recheck readiness under
    # the lock in case another server completes installation before this one.
    setup_command = [
        sys.executable,
        importlib.util.find_spec("nemo_gym.utils.venv_setup").origin,
        "--venv",
        str(venv_path),
        "--command",
        install_command,
    ]
    if skip_venv_if_present:
        setup_command.append("--skip-if-ready")

    return f"cd {shlex.quote(str(dir_path))} && {shlex.join(setup_command)} && {activate_cmd}"


def run_command(
    command: str | list[str],
    working_dir_path: Path,
    server_name: str = "",
    project_root: Path | None = None,
    *,
    global_config_dict: DictConfig | None = None,
    stdout_target: IO[Any] | None = None,
    stderr_target: IO[Any] | None = None,
    extra_env: Mapping[str, str] | None = None,
    start_new_session: bool = False,
    pass_fds: tuple[int, ...] = (),
) -> Popen:
    if global_config_dict is None:
        global_config_dict = get_global_config_dict()

    work_dir = f"{working_dir_path.absolute()}"
    custom_env = environ.copy()
    if extra_env is not None:
        custom_env.update(extra_env)
    _validate_component_working_dir(
        working_dir_path,
        server_name=server_name,
        environment=custom_env,
    )
    # The server dir on PYTHONPATH lets `import app` work. When a caller passes `project_root` (the
    # dir containing resources_servers/, responses_api_agents/, ...), it's added so generated
    # `resources_servers.<name>.app`-style imports resolve from outside a repo checkout — opt-in, so
    # this generic helper doesn't bake a layout assumption in for its other callers.
    py_path_entries = [work_dir]
    if project_root is not None:
        absolute_project_root = f"{project_root.absolute()}"
        py_path_entries.append(absolute_project_root)
        # ``nemo_gym`` normalizes sys.path at import time so component discovery has one
        # precedence contract. Merely prepending PYTHONPATH is therefore insufficient:
        # an older editable Gym install can still win after that normalization. Mark the
        # already-resolved component root as an explicit extra root too; extra roots are
        # intentionally highest priority in both discovery and Python imports.
        existing_extra_roots = custom_env.get(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME)
        extra_roots = [absolute_project_root]
        if existing_extra_roots:
            extra_roots.append(existing_extra_roots)
        custom_env[NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME] = os.pathsep.join(extra_roots)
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
    if log_dir and isinstance(command, str):
        safe_name = (server_name or working_dir_path.name).replace("/", "_")
        log_path = Path(log_dir) / f"{safe_name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = f"set -o pipefail; ({command}) 2>&1 | tee -i -a {log_path}"

    redirect_stdout = stdout if stdout_target is None else stdout_target
    redirect_stderr = stderr if stderr_target is None else stderr_target
    shell = isinstance(command, str)
    return Popen(
        command,
        executable="/bin/bash" if shell else None,
        shell=shell,
        env=custom_env,
        stdout=redirect_stdout,
        stderr=redirect_stderr,
        start_new_session=start_new_session,
        **({"pass_fds": pass_fds} if pass_fds else {}),
        **({} if shell else {"cwd": working_dir_path}),
    )


__getattr__ = moved_names_getattr(__name__)
