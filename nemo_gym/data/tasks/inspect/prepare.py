# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare an ``inspect:`` reference for ``gym eval run``: rows, one per sample, and the run configuration.

Prepare starts an Inspect worker that loads the task, runs the pre-run check and lists the task's samples. Nothing
of the eval's package is imported in the Gym process.
"""

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import yaml

from nemo_gym import PARENT_DIR
from nemo_gym.data.tasks.harbor.build_options import _block_from_overrides
from nemo_gym.data.tasks.harbor.prepare import selection_reason
from nemo_gym.data.tasks.inspect.reference import (
    InspectTargetError,
    InspectTaskRef,
    parse_ref,
    row_taskset,
)
from nemo_gym.data.tasks.inspect.worker_env import (
    WorkerEnvError,
    ensure_worker_python,
    installer_environment,
    redact_credentials,
    run_worker_command,
)


LOGGER = logging.getLogger(__name__)

# The block of run settings on the command line: ``+inspect.<setting>=<value>``.
SETTINGS_KEY = "inspect"
DEFAULT_OUTPUT_ROOT = Path("results/inspect")
ENVIRONMENT_SERVER_INSTANCE = "inspect_environment_server"
ENVIRONMENT_SERVER_IMPL = "inspect"
ENVIRONMENT_SERVER_CONFIG = "environment_servers/inspect/configs/inspect.yaml"
DEFAULT_MODEL_SERVER = "policy_model"
DEFAULT_MODEL_SERVER_CONFIG = "responses_api_models/openai_model/configs/openai_model.yaml"
# Settings that shape the rows or say where output goes. Every other setting is the Environment Server's.
PREPARE_SETTINGS = (
    "task_args",
    "limit",
    "output_root",
    "prepare_timeout_seconds",
    "install_eval_extra",
    "check_isolated_package",
)
# The seed of the random number generators before the task is loaded, in prepare and in every worker, unless the
# run names another (``+inspect.load_seed``).
DEFAULT_LOAD_SEED = 0
# Listing a task's samples downloads its dataset; this bounds that step.
DEFAULT_PREPARE_TIMEOUT_S = 3600.0
# The package whose tasks Gym installs into a worker environment by itself, and its distribution name.
CURATED_DISTRIBUTIONS = {"inspect_evals": "inspect-evals"}


@dataclass
class PreparedInspectTask:
    """An Inspect task ready to run: its rows on disk and what the worker reported about it."""

    ref: InspectTaskRef
    task_args: dict[str, Any]
    taskset: str
    output_dir: Path
    rows_path: Path
    count: int
    worker_python: Path
    facts: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, Any] = field(default_factory=dict)
    notices: list[dict[str, str]] = field(default_factory=list)
    # The Environment Server's settings for this run, from the command line.
    server_settings: dict[str, Any] = field(default_factory=dict)
    # The task file, where it is for this run; empty for a task of a package. Rows name it by its content.
    source_file_path: list[str] = field(default_factory=list)


def settings_from_overrides(overrides: list[str]) -> dict[str, Any]:
    """The ``inspect`` block the command names, for example ``+inspect.worker_location=host``."""
    block = _block_from_overrides(overrides, SETTINGS_KEY)
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise InspectTargetError(f"`{SETTINGS_KEY}` must be a block of settings, for example +inspect.limit=8")
    return block


def without_settings(overrides: list[str]) -> list[str]:
    """The overrides without the ``inspect`` block, which the run configuration carries instead."""
    return [token for token in overrides if token.lstrip("+~").partition("=")[0].partition(".")[0] != SETTINGS_KEY]


def _folder_name(taskset: str) -> str:
    """The folder of a taskset's results under the output root; different tasksets get different folders.

    ``<package>_<task>``, then ``_<hash>`` of the task arguments when any are set, where that name reads back as
    one taskset only: for a task of the curated suite, and for a task of another package whose name has no
    underscore and no upper-case letter. Any other taskset would share such a name with another one (``foo_bar/baz`` and ``foo/bar_baz``),
    so it gets its readable part, a hyphen and a digest of the whole taskset. A name of the first form never ends
    in a hyphen and a digest.
    """
    package, _, rest = taskset.removeprefix("inspect:").partition("/")
    task, _, args_hash = rest.partition("#")
    reads_back_as_one_taskset = (
        # Not a task file, whose name can hold anything. Outside the curated suite the name is lower case: two
        # names that differ only in the case of a letter are one folder on a file system that ignores case.
        re.fullmatch(r"[A-Za-z0-9_.-]+" if package in CURATED_DISTRIBUTIONS else r"[a-z0-9_.-]+", package)
        and re.fullmatch(r"[A-Za-z0-9_]+" if package in CURATED_DISTRIBUTIONS else r"[a-z0-9]+", task)
        # A task name that ends in eight hexadecimal digits would read back as another task and its arguments.
        and not re.search(r"(?:^|_)[0-9a-f]{8}$", task)
        # ``<suite>_agent/os`` would read back as the suite's task ``agent_os``.
        and not any(package.startswith(f"{suite}_") for suite in CURATED_DISTRIBUTIONS)
    )
    if reads_back_as_one_taskset:
        return "_".join(part for part in (package, task, args_hash) if part)
    # The digest covers the file's path and the task arguments, so the readable part leaves their digests out.
    readable = re.sub(r"@[0-9a-f]{8}$", "", package) + "_" + task
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", readable).strip("_.-")
    return f"{readable}-{hashlib.sha256(taskset.encode('utf-8')).hexdigest()[:8]}"


def worker_packages(ref: InspectTaskRef, settings: dict[str, Any]) -> list[str]:
    """What a worker environment built for this task holds: the run's ``worker_packages``, else the curated suite
    when the task is one of its own. Gym installs no other package on its own."""
    named = settings.get("worker_packages")
    if named:
        return [str(package) for package in named]
    distribution = CURATED_DISTRIBUTIONS.get(ref.package or "")
    return [distribution] if distribution else []


def eval_package_facts(python: Path, ref: InspectTaskRef) -> dict[str, Any]:
    """What the worker environment's copy of the task's package says the eval needs beyond the distribution: a
    declared extra, and whether the eval is isolated. The worker reads the installed package's metadata and
    source for it, and imports nothing. Empty for a task defined in a file. When the worker could not read the
    package, the only key is ``error``, with what the worker said."""
    if ref.kind != "package":
        return {}
    with tempfile.TemporaryDirectory(prefix="nemo-gym-inspect-extra-") as home:
        reply = run_worker_command(python, "extra", {"task": ref.spec()}, home=Path(home) / "home", timeout_s=120)[-1]
    if reply.get("type") != "extra":
        return {"error": str(reply.get("message") or reply)}
    return reply


def eval_extra_requirement(facts: dict[str, Any], packages: Sequence[str]) -> str | None:
    """``<distribution>[<extra>]`` when the task's distribution declares an extra named after the task's eval
    folder and ``packages`` does not ask for it yet; ``None`` when there is nothing to add.

    A distribution of many evals often declares one extra per eval with what that eval alone needs.
    """
    distribution, extra = facts.get("distribution"), facts.get("extra")
    if not distribution or not extra:
        return None
    name = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
    if not re.fullmatch(name, str(distribution)) or not re.fullmatch(name, str(extra)):
        # Read from an installed package's metadata and handed to the installer: only a plain name is passed on.
        return None

    def normalized(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    for requirement in packages:
        match = re.match(r"\s*([A-Za-z0-9._-]+)\s*(?:\[([^\]]*)\])?", requirement)
        if match and normalized(match.group(1)) == normalized(distribution):
            asked = {normalized(item.strip()) for item in (match.group(2) or "").split(",") if item.strip()}
            if normalized(extra) in asked:
                return None
    return f"{distribution}[{extra}]"


# A source repository address Gym hands to git: https, a host, a path, and nothing git could read as an option.
SOURCE_URL_PATTERN = r"https://[A-Za-z0-9.-]+/[A-Za-z0-9._/-]+"


def find_release_tag(source_url: str, version: str) -> str | None:
    """The tag of ``version`` in the repository at ``source_url``: ``v<version>`` or ``<version>``, whichever the
    repository has. ``None`` when it has neither, or cannot be asked (no ``git``, no network)."""
    git = shutil.which("git")
    if git is None or not re.fullmatch(SOURCE_URL_PATTERN, source_url):
        return None
    try:
        done = subprocess.run(
            [git, "ls-remote", "--tags", "--", source_url, f"refs/tags/v{version}", f"refs/tags/{version}"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            # As for the installer: git, and any helper it starts, finds no model API key. Git's own settings
            # (a certificate bundle, a configuration file) still apply.
            env={
                # Not uv's own settings: an index address can hold a credential, and git has no use for it.
                **{name: value for name, value in installer_environment().items() if not name.startswith("UV_")},
                **{name: value for name, value in os.environ.items() if name.startswith("GIT_")},
                **({"XDG_CONFIG_HOME": os.environ["XDG_CONFIG_HOME"]} if "XDG_CONFIG_HOME" in os.environ else {}),
                "GIT_TERMINAL_PROMPT": "0",
            },
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    tags = {
        line.rpartition("refs/tags/")[2].strip() for line in (done.stdout or "").splitlines() if "refs/tags/" in line
    }
    return next((tag for tag in (f"v{version}", version) if tag in tags), None)


def isolated_package_requirement(isolated: dict[str, Any]) -> tuple[str | None, str]:
    """The requirement that installs an isolated eval's own package, and why there is none when it is ``None``.

    The package is not on a package index: it is a folder of the distribution's source repository,
    ``packages/<eval folder>``, at the release the installed version came from. The repository is read from the
    installed distribution's metadata and the tag is looked up in that repository; neither is guessed.
    """
    eval_name, version, source_url = isolated.get("eval"), isolated.get("version"), isolated.get("source_url")
    distribution = isolated.get("distribution")
    plain = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
    if not eval_name or not re.fullmatch(plain, str(eval_name)) or not version:
        return None, "the eval's folder name or the installed version could not be read"
    if re.search(r"\+|\.dev\d*", str(version)):
        # A build from a checkout or a fork: no release, so no tag to name.
        return None, (
            f"the installed version of {distribution}, {version}, is a development or local build, which has no "
            f"release tag. Install the eval's package from the same source {distribution} was installed from: the "
            f"packages/{eval_name} folder of that checkout, or of that repository at that commit"
        )
    if not re.fullmatch(plain, str(version)):
        return None, "the installed version could not be read"
    if source_url and not re.fullmatch(SOURCE_URL_PATTERN, str(source_url)):
        # The worker reads the address from the distribution's metadata; it is checked again here because it is
        # handed to git and written into a requirement.
        return None, f"the source repository named for {distribution} is not an https repository address"
    if not source_url:
        return None, (
            f"the metadata of {distribution} names no source repository. Find the repository {distribution} "
            f"{version} was released from and install its packages/{eval_name} folder"
        )
    tag = find_release_tag(str(source_url), str(version))
    if tag is None:
        return None, (
            f"no tag for version {version} was found in {source_url} (it was asked for v{version} and {version}; "
            f"this needs git and network access). Find the tag or commit of that release and use "
            f"git+{source_url}@<tag>#subdirectory=packages/{eval_name}"
        )
    return f"git+{source_url}@{tag}#subdirectory=packages/{eval_name}", ""


def worker_packages_override(packages: Sequence[str]) -> str:
    """The ``worker_packages`` setting for ``packages`` as one shell word, ready to paste after the command.

    Quoted for the shell: unquoted, the brackets are a glob and the shell drops the quotes around each entry, which
    an entry with ``#`` or ``=`` needs.
    """

    def quoted(package: str) -> str:
        # In a quoted Hydra value a backslash stands for itself, except in a run that ends at a quote.
        return "'" + re.sub(r"(\\+)(?='|$)", r"\1\1", package).replace("'", "\\'") + "'"

    entries = ",".join(quoted(package) for package in packages)
    override = f"+{SETTINGS_KEY}.worker_packages=[{entries}]"
    return shlex.quote(override) if re.search(r'["$`\\!]', override) else f'"{override}"'


def isolated_package_stop(
    ref: InspectTaskRef, isolated: dict[str, Any], packages: Sequence[str], *, worker_python: str | None = None
) -> str | None:
    """Why prepare stops for an isolated eval whose own package the worker environment lacks, with what to do.

    ``None`` when the eval is not isolated or its package is installed. ``worker_python`` is the run's own worker
    environment, when it names one: Gym installs nothing into it, so the package is the user's to install there.
    """
    if not isolated or not isolated.get("isolated") or isolated.get("installed"):
        return None
    distribution, version, eval_name = isolated.get("distribution"), isolated.get("version"), isolated.get("eval")
    head = (
        f"{ref.reference} is an isolated eval: {distribution} {version} ships it without its dependencies, which a "
        f"package of its own declares (packages/{eval_name} in the source repository). That package is not in "
        "the worker environment, so the eval would fail after its model calls were made."
    )
    requirement, reason = isolated_package_requirement(isolated)
    skip = "To run without this check, set +inspect.check_isolated_package=false."
    if requirement is None:
        return f"{head}\nGym could not work out the line that installs it: {reason}. {skip}"
    source = f"The address is the source repository that the metadata of {distribution} names."
    large = "The install can be large: some of these packages need torch."
    if worker_python:
        python = shlex.quote(str(worker_python))
        return (
            f"{head}\nThe run uses its own worker environment (worker_python), which Gym does not install into. "
            f"Install the package there, for example:\n  uv pip install --python {python} {shlex.quote(requirement)}\n"
            f"{source} {large} {skip}"
        )
    # A credential in an address the run already names is not repeated on the terminal.
    shown = [redact_credentials(str(package)) for package in packages]
    redacted = (
        " An address shown with *** held a credential: keep your own entry in its place."
        if shown != [str(package) for package in packages]
        else ""
    )
    return (
        f"{head}\nAdd it to worker_packages:\n  {worker_packages_override([*shown, requirement])}\n"
        f"{source}{redacted} It is not a release of the curated suite, so it also needs "
        f"+inspect.trust_unreviewed_packages=true. {large} {skip}"
    )


def row_task_id(sample_id: int | str) -> str:
    """A row's task id for a sample id; different sample ids get different task ids.

    A string is its own task id unless it would read as another sample's. The number ``1`` and the string ``"1"``
    are different samples, so a string that reads as a number is written as JSON, in quotes. So is a string that
    starts with a quote: no string that is its own task id starts with one, so a task id in quotes is always the
    JSON of the sample id. The empty string is written as JSON too, because a task id cannot be empty.
    """
    if (
        isinstance(sample_id, str)
        and sample_id
        and not re.fullmatch(r"-?\d+", sample_id)
        and not sample_id.startswith('"')
    ):
        return sample_id
    return json.dumps(sample_id)


@contextmanager
def _published(path: Path) -> Iterator[TextIO]:
    """Write a file in full under a name of this call's own, then move it to ``path`` in one step.

    A reader of ``path`` sees the whole file of one writer, never a part of it or a mix of two; a writer that
    fails leaves ``path`` as it was.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.partial")
    try:
        with partial.open("x", encoding="utf-8") as stream:
            yield stream
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def results_folder(target: str, settings: dict[str, Any]) -> Path:
    """The folder ``prepare_target`` writes to for ``target``: one per task and task arguments under the
    ``output_root`` setting. Nothing is created; raises ``InspectTargetError`` for a reference that does not parse."""
    taskset = parse_ref(target).taskset(dict(settings.get("task_args") or {}))
    return (Path(settings.get("output_root") or DEFAULT_OUTPUT_ROOT) / _folder_name(taskset)).resolve()


def prepare_target(
    target: str,
    settings: dict[str, Any],
    *,
    only: Sequence[str] = (),
    exclude: Sequence[str] = (),
    output_dir: Path | None = None,
) -> PreparedInspectTask:
    """Run the pre-run check on ``target`` and write its rows; raises ``InspectTargetError`` with the reason.

    A stop of the pre-run check is raised before anything is written, with what was found and how to fix it.
    ``only`` and ``exclude`` are the patterns of ``--only-tasks`` and ``--exclude-tasks``, matched against each
    sample's task id as for any other target; ``limit`` then counts the samples they keep.

    Each call lists the samples in a folder of its own, removed when the call returns, and publishes the rows as
    one whole file. Calls for the same task that overlap never read or remove each other's files; the rows left
    on disk are those of the call that finished last.

    ``output_dir`` is the folder to write to when the caller has already worked it out, for example to lock it
    first; a task file saved in between then does not move the run to another folder.
    """
    ref = parse_ref(target)
    task_args = dict(settings.get("task_args") or {})
    output_dir = output_dir or results_folder(target, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=output_dir) as private:
        return _prepare(
            ref, task_args, settings, output_dir=output_dir, home=Path(private) / "home", only=only, exclude=exclude
        )


def _prepare(
    ref: InspectTaskRef,
    task_args: dict[str, Any],
    settings: dict[str, Any],
    *,
    output_dir: Path,
    home: Path,
    only: Sequence[str],
    exclude: Sequence[str],
) -> PreparedInspectTask:
    """``prepare_target`` with the worker's private folder ``home``, which the caller removes."""
    # Read once: the rows, the taskset and the run config then name the same file content.
    row_reference = ref.row_reference
    taskset = row_taskset(row_reference, task_args)
    if output_dir.name != _folder_name(taskset):
        # The folder was named, and locked, for the file as it was a moment ago.
        raise InspectTargetError(
            f"{ref.file} changed while the run was starting, so its rows would not belong in {output_dir}. "
            "Run the command again."
        )
    server_settings = {key: value for key, value in settings.items() if key not in PREPARE_SETTINGS}
    samples_path = home / "samples.jsonl"
    load_seed = int(settings.get("load_seed", DEFAULT_LOAD_SEED))
    # Recorded in the run config as well as in every row, so the server's default is the seed the rows were made with.
    server_settings["load_seed"] = load_seed
    worker_settings = {
        "task": ref.spec(task_args),
        "load_seed": load_seed,
        "worker_location": settings.get("worker_location", "sandbox"),
        "trusted": bool(settings.get("trust_unreviewed_packages")),
        "mapped_roles": sorted(settings.get("model_roles") or {}),
        "has_judge_model_server": settings.get("judge_model_server") is not None,
        # Only what Gym would install itself; an environment the user built is the user's to vouch for.
        "worker_packages": [] if settings.get("worker_python") else list(settings.get("worker_packages") or []),
        "allow_missing_modules": list(settings.get("allow_missing_modules") or []),
        "rows_path": str(samples_path),
        # With a selection the worker lists every sample, and the limit applies to the ones selected.
        "limit": None if only or exclude else settings.get("limit"),
    }
    timeout_s = float(settings.get("prepare_timeout_seconds") or DEFAULT_PREPARE_TIMEOUT_S)
    installed: list[dict[str, str]] = []
    try:
        # Where the worker may run and whether its packages are trusted is settled first, with Gym's own Python:
        # building a worker environment installs them, which runs their build code. The check runs in a folder
        # of its own, outside the results folder, which may hold anything before trust is settled.
        with tempfile.TemporaryDirectory(prefix="nemo-gym-inspect-check-") as check_home:
            reply = run_worker_command(
                sys.executable, "check", worker_settings, home=Path(check_home) / "home", timeout_s=60
            )[-1]
        if reply.get("type") == "ok":
            packages = worker_packages(ref, settings)
            python = (
                # Absolute: a worker starts in a private folder, and the server runs from its own. Not resolved,
                # because a virtual environment's Python is a link whose location names the environment.
                Path(os.path.abspath(Path(settings["worker_python"]).expanduser()))
                if settings.get("worker_python")
                else ensure_worker_python(packages)
            )
            check_isolated = bool(settings.get("check_isolated_package", True))
            install_extra = bool(settings.get("install_eval_extra", True)) and not settings.get("worker_python")
            # One read-only worker call serves both; neither wanted, no call.
            facts = eval_package_facts(python, ref) if check_isolated or install_extra else {}
            if facts.get("error"):
                skipped = [
                    name
                    for name, wanted in (
                        ("the isolated-eval check", check_isolated),
                        ("the install of the eval's extra", install_extra),
                    )
                    if wanted
                ]
                installed.append(
                    {
                        "code": "eval_package_not_read",
                        "message": f"Could not read the package of {ref.reference} in the worker environment, so "
                        f"{' and '.join(skipped)} did not run. The worker said: {facts['error']}",
                        "fix": "The check of the eval's imports still runs when the task loads. Turn these steps "
                        "off with +inspect.check_isolated_package=false and +inspect.install_eval_extra=false.",
                    }
                )
                LOGGER.warning(installed[-1]["message"])
                facts = {}
            if check_isolated:
                stop = isolated_package_stop(
                    ref, facts.get("isolated") or {}, packages, worker_python=settings.get("worker_python")
                )
                if stop is not None:
                    raise InspectTargetError(stop)
            if install_extra:
                with_extra = eval_extra_requirement(facts, packages)
                if with_extra is not None:
                    try:
                        python = ensure_worker_python([*packages, with_extra])
                    except WorkerEnvError as error:
                        # The environment without the extra is built and may be all this run needs; if not,
                        # the pre-run check names the module that is missing.
                        installed.append(
                            {
                                "code": "eval_extra_not_installed",
                                "message": f"Could not install {with_extra}, which the distribution declares "
                                f"for {ref.reference}; going on without it. {error}",
                                "fix": "Turn the attempt off with +inspect.install_eval_extra=false, or add "
                                "what the eval needs to +inspect.worker_packages.",
                            }
                        )
                        LOGGER.warning(installed[-1]["message"])
                    else:
                        installed.append(
                            {
                                "code": "eval_extra_installed",
                                "message": f"Installed {with_extra} into the worker environment: the "
                                f"distribution declares that extra for {ref.reference}.",
                                "fix": "Turn this off with +inspect.install_eval_extra=false.",
                            }
                        )
                        LOGGER.info(installed[-1]["message"])
            reply = run_worker_command(python, "prepare", worker_settings, home=home, timeout_s=timeout_s)[-1]
    except WorkerEnvError as error:
        raise InspectTargetError(str(error)) from error
    if reply.get("type") == "stopped":
        reasons = "\n".join(
            f"- {finding['message']} {finding.get('fix', '')}".rstrip() for finding in reply.get("findings", [])
        )
        raise InspectTargetError(f"The pre-run check stopped {ref.reference}:\n{reasons}")
    if reply.get("type") != "prepared":
        raise InspectTargetError(
            f"Could not prepare {ref.reference}: {reply.get('message', reply)} {reply.get('fix', '')}".rstrip()
        )
    rows_path = output_dir / "tasks.jsonl"
    limit = int(settings["limit"]) if (only or exclude) and settings.get("limit") else None
    count = 0
    with samples_path.open(encoding="utf-8") as samples, _published(rows_path) as rows:
        for line in samples:
            sample = json.loads(line)
            task_id = row_task_id(sample["sample_id"])
            if selection_reason(task_id, list(exclude), list(only)) is not None:
                continue
            if limit is not None and count >= limit:
                break
            row = {
                "task_id": {"taskset": taskset, "task_id": task_id},
                "task_input": {"task": row_reference, "task_args": task_args, "load_seed": load_seed, **sample},
            }
            rows.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        if not count:
            # Raised before the rows are published: the rows of an earlier preparation stay as they were.
            raise InspectTargetError(
                f"--only-tasks and --exclude-tasks leave none of the {reply['count']} samples of {ref.reference}. "
                "They match sample ids, with shell-style patterns."
            )
    return PreparedInspectTask(
        ref=ref,
        task_args=task_args,
        taskset=taskset,
        output_dir=output_dir,
        rows_path=rows_path,
        count=count,
        worker_python=python,
        facts=reply.get("facts") or {},
        versions=reply.get("versions") or {},
        notices=installed + list(reply.get("notices") or []),
        server_settings=server_settings,
        source_file_path=[str(ref.file)] if ref.kind == "file" else [],
    )


def run_config(prepared: PreparedInspectTask) -> dict[str, Any]:
    """The run-config blocks that bind the prepared rows to the ``inspect`` Environment Server.

    Rows route to the server by taskset. The server block adds this run's settings to the shipped config and
    names the worker environment prepare used, so the run loads the samples with the versions that hashed them.
    """
    server = {
        **prepared.server_settings,
        # The server uses worker_python and installs nothing, so the list is a record: no credential in it.
        **(
            {
                "worker_packages": [
                    redact_credentials(str(entry)) for entry in prepared.server_settings["worker_packages"]
                ]
            }
            if prepared.server_settings.get("worker_packages")
            else {}
        ),
        "worker_python": str(prepared.worker_python),
        # An absolute path: the server process runs from its own folder.
        "artifacts_dir": str(prepared.output_dir / "inspect"),
        # Rows name a task file by its content; this says where the file is for this run. A path, so a run
        # continued from another folder is the same run.
        **({"source_file_path": list(prepared.source_file_path)} if prepared.source_file_path else {}),
    }
    return {
        "environment_routing_mode": "taskset",
        "environment_server_routes": {prepared.taskset: ENVIRONMENT_SERVER_INSTANCE},
        ENVIRONMENT_SERVER_INSTANCE: {"environment_servers": {ENVIRONMENT_SERVER_IMPL: server}},
        "input_jsonl_fpath": str(prepared.rows_path),
        "output_jsonl_fpath": str(prepared.output_dir / "rollouts.jsonl"),
        # No agent harness reports a trajectory on this path: the Model Server's record of each episode's model
        # calls is the trajectory, so capture is on unless the command turns it off.
        "observability_enabled": True,
        "model_call_capture_dir": str(prepared.output_dir / "model_calls"),
    }


def build_run(prepared: PreparedInspectTask, overrides: list[str]) -> tuple[Path, list[str]]:
    """Write ``run_config.yaml`` and return it with the Hydra overrides for collection.

    The run config follows the server's shipped config, so this run's settings win over its defaults, and config
    files the command names follow both. When the command's configuration defines no Model Server under the name
    the run uses (``policy_model`` by default), the OpenAI-compatible one is added: ``policy_base_url``, ``policy_api_key`` and ``policy_model_name`` then select the endpoint.
    """
    config_path = prepared.output_dir / "run_config.yaml"
    with _published(config_path) as stream:
        yaml.safe_dump(run_config(prepared), stream, sort_keys=False)
    paths = [PARENT_DIR / ENVIRONMENT_SERVER_CONFIG]
    # Read from the configuration the command resolves to, not from the spelling of its paths: a config file
    # anywhere may define the Model Server the run names.
    model_server = (prepared.server_settings.get("model_server") or {}).get("name") or DEFAULT_MODEL_SERVER
    if _block_from_overrides(overrides, model_server) is None:
        paths.append(PARENT_DIR / DEFAULT_MODEL_SERVER_CONFIG)
    paths.append(config_path)
    tokens = [f"+config_paths=[{','.join(json.dumps(str(path), ensure_ascii=False) for path in paths)}]"]
    return config_path, tokens + without_settings(overrides)
