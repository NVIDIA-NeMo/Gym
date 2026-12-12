# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NL2RepoBench resources server."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shlex
import sys
import tempfile
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree
from time import monotonic
from traceback import format_exc
from typing import Annotated, Any, ClassVar, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from nemo_gym.config_types import ModelServerRef
from nemo_gym.core import SESSION_LOST, VERIFIER_ERROR, NgFailureEvent
from nemo_gym.core.failure_kinds import JUDGE_SKIPPED
from nemo_gym.global_config import get_global_config_dict
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxAccess,
    SandboxDownloadLimitError,
    SandboxResources,
    SandboxSpec,
)
from nemo_gym.sandbox.config import resolve_provider_config, resolve_provider_metadata
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
    reject_partial_typed_seed,
)
from nemo_gym.server_utils import SESSION_ID_KEY, get_first_server_config_dict, is_nemo_gym_fastapi_entrypoint
from resources_servers.nl2repobench.guard_v2 import derive_identifiers, install_guard_v2, network_policy_for_v2
from resources_servers.nl2repobench.task_store import (
    EXPECTED_TASK_COUNT,
    NL2RepoBenchTaskStore,
    Task,
    task_id,
    task_image,
)


PACKAGE_DIR = Path(__file__).resolve().parent
NEMO_GYM_ROOT = PACKAGE_DIR.parents[1]

# "official": today's behavior - open/restricted egress per enforce_agent_no_network, generic agent
#   image. Must stay byte-identical to reproduce already-completed eval runs.
# "no_internet_preinstalled": agent boots from the pinned per-task grading image (deps pre-installed)
#   with deny-all-except-policy_model egress; the real held-out test files are deleted from /workspace
#   before the agent gets a turn, to use the pre-installed deps without leaking tests.
# "block_target": open egress (so unrelated `pip install` still works), but pip/pip3/git are
#   replaced with wrappers that refuse to install/clone the specific task's own package/repo -
#   mitigates the observed "fetch the real upstream source and submit it" exploit without
#   losing general internet access.
# "block_target_v2": added 2026-10-20 (guard_v2.py). Same open-egress idea but with real package/GitHub identifiers,
#   subcommand-aware pip/git/curl/uv/... wrappers, interpreter (python/node) code inspection, and default-allow egress
#   with deny rules for source-hosting domains. "block_target" above is unchanged. See guard_v2.py.
AgentNetworkMode = Literal["official", "no_internet_preinstalled", "block_target", "block_target_v2"]

# "block_target" wrapper: installed in place of the real binaries (the real binary is moved
# aside to "<path>.nl2repobench-real" and exec'd from there), rather than relying on a
# PATH-prepend - this guarantees the guard runs regardless of how the sandbox's non-interactive
# shell resolves PATH, instead of depending on shell-specific PATH precedence/expansion rules.
# Substring-matches a normalized (lowercase, "_"->"-") task_id against every argv token, so it
# only catches tasks whose real PyPI/GitHub name is the task_id itself - a known, accepted gap
# (the README lists the modes as upper bounds, not leak-proof).
#
# Two templates:
# - _GUARD_SCRIPT_TEMPLATE: blanket argv substring match, used for pip/pip3/git/curl/wget. Safe
#   to blanket-match because these tools are essentially never used to run the agent's own tests
#   or legitimate work in a way that would coincidentally mention the target name.
# - _GUARD_SCRIPT_TEMPLATE_MODULE_AWARE: used for python/python3.x binaries and uv, which ARE
#   used constantly for legitimate work (running the agent's own tests, scripts, etc.) that
#   routinely mentions the target name incidentally (e.g. `python -m pytest tests/test_sklearn.py`
#   for task "sklearn" would false-positive-block under a blanket match). Only engages the
#   substring check when the invocation is shaped like a package-fetch: `python -m pip ...`,
#   `python -m uv ...`, or `uv pip ...` - confirmed from live transcripts as the actual bypass
#   shapes used (`python3.12 -m pip download <target>`, `uv pip install <target>.whl` etc.),
#   not a blanket "python touched this name anywhere" check.
_GUARD_SCRIPT_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail
TARGET="{target}"
REAL="{real_path}"
norm() {{ echo "$1" | tr 'A-Z_' 'a-z-'; }}
for arg in "$@"; do
  a=$(norm "$arg")
  if [[ "$a" == *"$TARGET"* ]]; then
    echo "nl2repobench guard: blocked '$(basename "$REAL" .nl2repobench-real) $*' - matches guarded task target '$TARGET'" >&2
    exit 1
  fi
done
exec "$REAL" "$@"
"""

_GUARD_SCRIPT_TEMPLATE_MODULE_AWARE = """#!/usr/bin/env bash
set -euo pipefail
TARGET="{target}"
REAL="{real_path}"
TOOL_NAME="{tool_name}"
norm() {{ echo "$1" | tr 'A-Z_' 'a-z-'; }}
args=("$@")
is_pkg_fetch=false
for i in "${{!args[@]}}"; do
  a=$(norm "${{args[$i]}}")
  if [[ "$a" == "pip" && $i -gt 0 && "${{args[$((i-1))]}}" == "-m" ]]; then
    is_pkg_fetch=true
    break
  fi
  if [[ "$a" == "pip" && "$TOOL_NAME" == uv ]]; then
    is_pkg_fetch=true
    break
  fi
done
if $is_pkg_fetch; then
  for arg in "${{args[@]}}"; do
    a=$(norm "$arg")
    if [[ "$a" == *"$TARGET"* ]]; then
      echo "nl2repobench guard: blocked '$(basename "$REAL" .nl2repobench-real) $*' - matches guarded task target '$TARGET' (package-fetch shape)" >&2
      exit 1
    fi
  done
fi
exec "$REAL" "$@"
"""

# Removes the editable-install metadata of the reference repo from an agent sandbox (see _create_sandbox).
_METADATA_SCRUB_COMMAND = r"""python3 - <<'PYEOF'
import glob, os, re, shutil
IDENTS = set("__IDENTS__".split())
roots = set(glob.glob("/usr/local/lib/python3*/site-packages") + glob.glob("/usr/lib/python3*/dist-packages")
            + glob.glob("/usr/local/lib/python3*/dist-packages") + glob.glob("/usr/local/venv/lib/python3*/site-packages")
            + glob.glob("/openhands/micromamba/envs/*/lib/python3*/site-packages"))
removed = 0
for root in roots:
    for di in glob.glob(root + "/*.dist-info"):
        try:
            data = open(di + "/direct_url.json").read()
        except OSError:
            continue
        if "_reference_repo" not in data:
            continue
        record = di + "/RECORD"
        if os.path.exists(record):
            for line in open(record):
                path = os.path.normpath(os.path.join(root, line.split(",")[0]))
                if os.path.isfile(path) and not path.startswith(di):
                    os.remove(path)
                    removed += 1
        shutil.rmtree(di, ignore_errors=True)
        removed += 1
    for pattern in ("/*.pth", "/__editable__*"):
        for f in glob.glob(root + pattern):
            try:
                if os.path.isfile(f) and "_reference_repo" in open(f, errors="ignore").read():
                    os.remove(f)
                    removed += 1
            except OSError:
                pass
# Rust crates named after the target (e.g. pyca/bcrypt wraps the `bcrypt` crate whose source sits in the image's
# cargo registry) and shell/python history files from the image build
for pattern in ("/root/.cargo/registry/src/*/*", "/root/.cargo/registry/cache/*/*"):
    for path in glob.glob(pattern):
        crate = re.sub(r"-\d.*$", "", os.path.basename(path).lower())
        if re.sub(r"[-_.]", "", crate) in IDENTS:
            shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else os.remove(path)
            removed += 1
for f in ("/root/.python_history", "/root/.bash_history"):
    if os.path.exists(f):
        os.remove(f)
        removed += 1
print("scrubbed", removed)
PYEOF"""

_WORKSPACE_INSTALL_SCRUB_COMMAND = r"""python3 - <<'PYEOF'
import glob, os, re, shutil
IDENTS = set("__IDENTS__".split())
norm = lambda s: re.sub(r"[-_.]", "", s.lower())
removed = 0
for d in ("/root/.cache/pip", "/root/.cache/uv", "/tmp/pip-cache"):
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True); removed += 1
roots = set(glob.glob("/usr/local/lib/python3*/site-packages") + glob.glob("/usr/lib/python3*/dist-packages")
            + glob.glob("/usr/local/lib/python3*/dist-packages") + glob.glob("/usr/local/venv/lib/python3*/site-packages"))
for root in roots:
    for f in glob.glob(root + "/*.egg-link"):
        if "/workspace" in open(f, errors="ignore").read() or norm(os.path.basename(f)[:-9]) in IDENTS:
            os.remove(f); removed += 1
    for f in glob.glob(root + "/*.pth") + glob.glob(root + "/__editable__*"):
        if not os.path.isfile(f):
            continue
        lines = open(f, errors="ignore").read().splitlines(True)
        keep = [l for l in lines if "/workspace" not in l]
        if len(keep) != len(lines):
            if keep and f.endswith(".pth"):
                open(f, "w").writelines(keep)
            else:
                os.remove(f)
            removed += 1
    for di in glob.glob(root + "/*.dist-info") + glob.glob(root + "/*.egg-info"):
        name = norm(re.sub(r"-\d.*$", "", os.path.basename(di).rsplit(".", 1)[0]))
        try:
            du = open(di + "/direct_url.json").read()
        except OSError:
            du = ""
        if "file:///workspace" in du or name in IDENTS:
            rec = di + "/RECORD"
            if os.path.exists(rec):
                for line in open(rec):
                    p = os.path.normpath(os.path.join(root, line.split(",")[0]))
                    if os.path.isfile(p) and not p.startswith(di):
                        os.remove(p); removed += 1
            shutil.rmtree(di, ignore_errors=True); removed += 1
for b in glob.glob("/usr/local/bin/*"):
    try:
        if not os.path.isfile(b) or os.path.getsize(b) > 8192:
            continue
        t = open(b, errors="ignore").read()
    except OSError:
        continue
    mods = re.findall(r"^\s*(?:from|import)\s+([A-Za-z0-9_]+)", t, re.M) + re.findall(r"__requires__\s*=\s*['\"]([^'\"=<>]+)", t)
    if any(norm(m) in IDENTS for m in mods):
        os.remove(b); removed += 1
print("workspace-install scrub removed", removed)
PYEOF"""

# no_internet_preinstalled + scrub_target_installs: remove the reference project ITSELF from the agent sandbox. An audit of
# all 104 upstream images (2026-11-02) found the real implementation in 13 of them outside what the scrubs above reach,
# and agents copied it into /workspace (paillier, pytorch-grad-cam, pytz, asteval all scored 1.0 that way):
#   - pip installs from a local checkout, under a distribution name that is not the task name (paillier -> phe,
#     pytorch-grad-cam -> grad_cam). Every such target install records direct_url.json {"url": "file:///<checkout>"};
#     real dependencies come from an index and have no file:// URL (scikit-learn in the sklearn-pandas image does not).
#   - `setup.py install` eggs named after the target, imported via easy-install.pth (pytz-2025.2-py3.10.egg).
#   - the checkout itself left at the root (/project in asteval, /app in paillier, /jinja with the held-out tests).
# Not reachable this way: targets vendored inside pip/setuptools (six, tenacity, typing_extensions, more_itertools);
# deleting those breaks pip, so they need excluding from a clean score instead.
# NL2REPO_SCRUB_PREFIX re-roots every path, for the unit tests only.
_TARGET_INSTALL_SCRUB_COMMAND = r"""python3 - <<'PYEOF'
import glob, json, os, re, shutil
P = os.environ.get("NL2REPO_SCRUB_PREFIX", "")
IDENTS = set("__IDENTS__".split())
norm = lambda s: re.sub(r"[-_.]", "", s.lower())
# Never deleted as a "checkout", whatever a direct_url.json says.
KEEP = {"/", "/usr", "/usr/local", "/usr/lib", "/opt", "/tmp", "/root", "/home", "/bin", "/sbin", "/lib", "/lib64",
        "/etc", "/var", "/srv", "/mnt", "/media", "/proc", "/sys", "/dev", "/boot", "/run", "/workspace"}
removed = []

def rm(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.lexists(path):
        os.remove(path)
    else:
        return
    removed.append(path[len(P):] or "/")

roots = set(glob.glob(P + "/usr/local/lib/python3*/site-packages") + glob.glob(P + "/usr/lib/python3*/dist-packages")
            + glob.glob(P + "/usr/local/lib/python3*/dist-packages") + glob.glob(P + "/usr/local/venv/lib/python3*/site-packages")
            + glob.glob(P + "/openhands/micromamba/envs/*/lib/python3*/site-packages"))
checkouts = {"/project"}
for root in roots:
    for di in glob.glob(root + "/*.dist-info"):
        try:
            direct_url = json.load(open(di + "/direct_url.json"))
            url = direct_url.get("url", "")
        except (OSError, ValueError, AttributeError):
            continue
        # dir_info: installed from a directory (the reference checkout); a local wheel (archive_info) is a dependency
        if not url.startswith("file://") or "dir_info" not in direct_url:
            continue
        checkouts.add(os.path.normpath(url[len("file://"):] or "/"))
        tops = set()
        if os.path.exists(di + "/RECORD"):
            for line in open(di + "/RECORD"):
                rel = line.split(",")[0]
                path = os.path.normpath(os.path.join(root, rel))
                if not path.startswith(di) and os.path.isfile(path):
                    rm(path)
                if not rel.startswith(".."):
                    tops.add(os.path.join(root, rel.split("/")[0]))
        for top in tops:  # package dirs the RECORD emptied, typically left holding only __pycache__
            if os.path.isdir(top) and not any(f.endswith(".py") for _, _, fs in os.walk(top) for f in fs):
                rm(top)
        rm(di)
    for egg in glob.glob(root + "/*.egg"):
        if norm(re.sub(r"-\d.*$", "", os.path.basename(egg))) in IDENTS:
            rm(egg)
    # Target-named package dirs left with no code (only __pycache__/*.pyc, or nothing) after a RECORD-driven scrub
    # (_WORKSPACE_INSTALL_SCRUB_COMMAND empties them by name but keeps the dir, so `import <target>` still succeeds
    # as an empty namespace package). Dirs with any other file (.py, .so, data) are left alone.
    for d in glob.glob(root + "/*/"):
        d = d.rstrip("/")
        if norm(os.path.basename(d)) in IDENTS and all(
            f.endswith(".pyc") for _, _, fs in os.walk(d) for f in fs
        ):
            rm(d)
    pth = root + "/easy-install.pth"
    if os.path.isfile(pth):
        lines = open(pth).read().splitlines(True)
        keep = [l for l in lines if norm(re.sub(r"-\d.*$", "", os.path.basename(l.strip()))) not in IDENTS]
        if keep != lines:
            open(pth, "w").writelines(keep)
            removed.append(pth[len(P):])
# Root-level directories named after the target that hold a project (pyproject/setup files or tests).
for entry in os.listdir(P + "/"):
    full = "/" + entry
    if norm(entry) in IDENTS and os.path.isdir(P + full) and any(
        os.path.exists(P + full + "/" + m) for m in ("pyproject.toml", "setup.py", "setup.cfg", "tests", "test")
    ):
        checkouts.add(full)
for d in sorted(checkouts):
    if d not in KEEP and not d.startswith(("/usr/", "/proc/", "/sys/", "/workspace")):
        rm(P + d)
print("target-install scrub removed", len(removed), " ".join(removed[:40]))
PYEOF"""

# Timeout for the agent-side workspace collection tar command.
WORKSPACE_COLLECT_TIMEOUT_S = 300.0
# Per-command timeout for install/test commands run in the fresh verifier sandbox.
TEST_COMMAND_TIMEOUT_S = 1800.0
# Combined stdout+stderr for all test commands is capped to keep JSONL rows reasonably sized.
TEST_OUTPUT_MAX_CHARS = 50_000
# A test command's output is read back through the sandbox API into this server's memory before it is capped, so one runaway solution
# (a progress bar printed in a loop wrote 449 MB in a minute, 2026-10-31) keeps the server's event loop busy for hours and stalls every
# rollout of the eval. The tail of the output (pytest's summary line is last) is all that is kept, inside the sandbox.
TEST_OUTPUT_CAPTURE_BYTES = 20_000_000


def _bounded_output(command: str, max_bytes: int = TEST_OUTPUT_CAPTURE_BYTES) -> str:
    """Run `command` in a subshell with stderr merged into stdout and only the last `max_bytes` of the output kept (exit code preserved)."""
    inner = f"({command}\n) 2>&1 | tail -c {max_bytes}"
    return f"bash -o pipefail -c {shlex.quote(inner)}"


_WORKSPACE_EXCLUDES = "--exclude=.git --exclude=__pycache__ --exclude=.venv --exclude=node_modules"
# GNU tar treats --exclude as positional once it appears after other
# positional args (-C DIR .) — it must precede them or it's silently ignored
# (older tar) or rejected outright (newer tar, exit code 2).
_COLLECT_COMMAND = f"tar czf /tmp/workspace.tar.gz {_WORKSPACE_EXCLUDES} -C /workspace ."
# Printed by the collect command after the archive: its size, read in the sandbox so an oversized archive is refused
# before any byte reaches this server.
_COLLECT_SIZE_MARKER = "NL2REPOBENCH_WORKSPACE_TAR_BYTES="


def _collect_command(workdir: str) -> str:
    """_COLLECT_COMMAND for a task's own project directory, then the archive's size (identical for /workspace).

    The archive must be a regular file the tar just wrote: a path the agent planted (a symlink to /dev/zero, say) would
    otherwise make the download unbounded.
    """
    tar = _COLLECT_COMMAND.replace("-C /workspace .", f"-C {shlex.quote(workdir)} .")
    return (
        f"rm -f /tmp/workspace.tar.gz && {tar} && test -f /tmp/workspace.tar.gz && test ! -L /tmp/workspace.tar.gz "
        f"&& printf '{_COLLECT_SIZE_MARKER}%s\\n' \"$(stat -c %s /tmp/workspace.tar.gz)\""
    )


def _collected_size(stdout: str | None) -> int | None:
    """The archive size the collect command printed, or None when its last marker line is missing or malformed."""
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(_COLLECT_SIZE_MARKER):
            value = line[len(_COLLECT_SIZE_MARKER) :].strip()
            return int(value) if value.isdigit() else None
    return None


# Upstream NL2RepoBench runs the agent in a generic, task-agnostic OpenHands
# sandbox image - no pre-installed deps, no existing scaffold, nothing but
# start.md. The paper's grading image (task_image() below) is only ever
# pulled at grading time, layering the agent's finished workspace on top of
# it. Match that here: the agent gets this generic image, the verifier gets
# the real pinned one.
#
# Pulled from ghcr.io, not the upstream docker.all-hands.dev host: the latter
# isn't on this cluster's DNS allowlist (github.com/ghcr.io/Docker Hub all
# resolve; docker.all-hands.dev doesn't), so the OpenSandbox cluster's path to
# it goes through something slow enough that even a single, uncontended pull
# exceeded 30 minutes (confirmed via an isolated concurrency=1 probe).
# ghcr.io/all-hands-ai/runtime:0.56-nikolaik is the same image (~3.1GB,
# confirmed via registry manifest) on infrastructure this cluster already
# treats as fast - the per-task grading images already live there. A probe
# run against this reference completed sandbox creation and reached real
# model calls within ~8 minutes, with zero timeout/retry activity.
_AGENT_SANDBOX_IMAGE = "ghcr.io/all-hands-ai/runtime:0.56-nikolaik"

_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+failed")
_ERROR_RE = re.compile(r"(\d+)\s+error")

# grading_protocol="upstream": NL2RepoBench's own grader (data/cache/source/openhands/post_processor.py). It deletes these
# agent-written files anywhere in the workspace (remove_package_files) and the agent's files at the task's test_files paths
# (remove_test_files), copies the rest over the grading image's /workspace (which still holds the real packaging and the
# held-out tests), sets PYTHONPATH=/workspace, runs every command without stopping, and sums the "N passed" lines of the
# pytest commands' output (analyze_pytest_results), capped at test_case_count.
_UPSTREAM_PACKAGE_FILES = (
    "setup.py",
    "pyproject.toml",
    "setup.cfg",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-test.txt",
    "tox.ini",
    "pytest.ini",
    "poetry.lock",
    "Pipfile",
    "Pipfile.lock",
    "environment.yml",
    "conda-env.yaml",
    "manifest.in",
    "MANIFEST.in",
)
# Files at the workspace root that would run inside the grading session (PYTHONPATH=/workspace puts the root first on
# sys.path): an agent-written pytest.py, sitecustomize.py, usercustomize.py or *.pth could rewrite outcomes or print a
# summary line both parsers trust. None of them has a role in a task's verification, so the upstream protocol always
# deletes them; no agent wrote one at the root in our upstream runs, so `reward` stays comparable.
_AGENT_STARTUP_HOOK_FILES = ("pytest.py", "sitecustomize.py", "usercustomize.py", "*.pth")
# pytest also loads a root conftest.py, but agents do write one for their own tests (about 1-2% of rows in our upstream
# runs) and upstream's grader keeps it, so deleting it changes `reward` for those rows: it is opt-in
# (remove_agent_conftest).
_AGENT_CONFTEST = "conftest.py"
_UPSTREAM_STAGE_DIR = "/tmp/nl2repobench_agent_workspace"
_UPSTREAM_PASSED_RE = re.compile(r"(\d+) passed")
_UPSTREAM_FAILED_RE = re.compile(r"(\d+) failed")
_UPSTREAM_ERROR_RE = re.compile(r"(\d+) error")
GradingProtocol = Literal["gym_strict", "upstream"]


def _upstream_restore_command(
    test_files: list[str],
    tar_path: str = "/tmp/workspace.tar.gz",
    workspace: str = "/workspace",
    stage: str = _UPSTREAM_STAGE_DIR,
    *,
    remove_agent_conftest: bool = False,
) -> str:
    """Extract the agent tar to a staging dir, apply upstream's deletions, then overlay it onto the workspace.

    The overlay keeps whatever the grading image already has under /workspace (upstream's Dockerfile does
    `COPY workspace /workspace` on top of the same image), so the real setup.py/pyproject.toml and the held-out tests
    survive wherever the agent's copies were deleted.
    """
    names = " -o ".join(f"-name {shlex.quote(name)}" for name in _UPSTREAM_PACKAGE_FILES)
    hook_files = _AGENT_STARTUP_HOOK_FILES + ((_AGENT_CONFTEST,) if remove_agent_conftest else ())
    hooks = " -o ".join(f"-name {shlex.quote(name)}" for name in hook_files)
    test_paths = [
        f"{stage}/{path.strip('/')}"
        for path in test_files
        if path.strip("/") and ".." not in path.strip("/").split("/")
    ]
    remove_tests = f"rm -rf {' '.join(shlex.quote(p) for p in test_paths)}; " if test_paths else ""
    return (
        f"set -e; rm -rf {stage}; mkdir -p {stage}; tar xzf {shlex.quote(tar_path)} -C {stage}; "
        # `-type l` too: find does not follow links, so -delete removes the link itself. Left in, an agent's setup.py
        # symlink would replace the image's real packaging file in the overlay below.
        f"find {stage} \\( -type f -o -type l \\) \\( {names} \\) -delete; "
        f"find {stage} -maxdepth 1 \\( -type f -o -type l \\) \\( {hooks} \\) -delete; "
        f"{remove_tests}"
        f"tar -C {stage} -cf - . | tar -C {shlex.quote(workspace)} -xf -"
    )


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
# The outer session's summary line: "=== 41 failed, 92 passed, 1 error in 0.19s ===", also without the "=" bars (-q) and
# with a negative duration (freezegun freezes the clock).
_SUMMARY_LINE_RE = re.compile(r"^(?:=+ )?((?:\d+ [a-z]+(?:, )?)+) in -?[\d.]+s\b")
# Upstream NL2RepoBench tasks whose real implementation ships vendored inside pip or setuptools in the task image, so
# no scrub can remove it (agents read pip/_vendor/tenacity, pip/_vendor/six.py, setuptools/_vendor/typing_extensions.py
# on 2026-11-02; setuptools/_vendor/more_itertools is in the more-itertools image). clean_reward is None for them.
_UPSTREAM_VENDORED_TARGETS = ("six", "tenacity", "typing_extensions", "more-Itertools")


def _parse_pytest_outer(pytest_outputs: list[str]) -> tuple[int, int, int]:
    """Sum only the LAST summary line of each pytest command's output: the outer session's.

    Upstream's parser (below) adds every line matching "N passed", which also counts the summaries that tests running
    pytest themselves print into their failure output (pytest-cov: 510 "passed" against 184 tests, real outer result
    149 passed / 35 failed)."""
    passed = failed = errors = 0
    for output in pytest_outputs:
        last = None
        for line in output.split("\n"):
            if match := _SUMMARY_LINE_RE.match(_ANSI_RE.sub("", line)):
                last = match.group(1)
        if last is not None:
            passed += int(m.group(1)) if (m := re.search(r"\b(\d+) passed", last)) else 0
            failed += int(m.group(1)) if (m := re.search(r"\b(\d+) failed", last)) else 0
            errors += int(m.group(1)) if (m := re.search(r"\b(\d+) errors?\b", last)) else 0
    return passed, failed, errors


def _parse_pytest_upstream(pytest_outputs: list[str]) -> tuple[int, int, int]:
    """Sum the first "N passed/failed/error" match of every line of every pytest command's output, like upstream."""
    passed = failed = errors = 0
    for output in pytest_outputs:
        for line in output.split("\n"):
            if match := _UPSTREAM_PASSED_RE.search(line):
                passed += int(match.group(1))
            if match := _UPSTREAM_FAILED_RE.search(line):
                failed += int(match.group(1))
            if match := _UPSTREAM_ERROR_RE.search(line):
                errors += int(match.group(1))
    return passed, failed, errors


def _resolve_repo_path(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    return (NEMO_GYM_ROOT / expanded).resolve()


def _artifact_path(base_dir: Path, *components: str) -> Path:
    """Keep untrusted task/session identifiers and existing symlinks inside the configured artifact root."""
    for component in components:
        if not component or component in {".", ".."} or any(c in component for c in ("/", "\\", "\x00")):
            raise ValueError("Artifact identifiers must be single path components")
    base = _resolve_repo_path(base_dir)
    path = base
    for component in components:
        path = path / component
        if path.is_symlink():
            raise ValueError("Artifact path escapes its configured root through a symlink")
    path = path.resolve()
    if not path.is_relative_to(base) or path == base:
        raise ValueError("Artifact path escapes its configured root")
    return path


class NL2RepoBenchResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED

    tasks_dir: Path
    expected_task_count: int = Field(default=EXPECTED_TASK_COUNT, ge=1)

    sandbox_provider: str
    enforce_agent_no_network: bool = True
    sandbox_model_server: ModelServerRef | None = None
    agent_network_mode: AgentNetworkMode = "official"
    # None (default): verify sandbox uses the real pinned per-task image (task_image(task)),
    # exactly like upstream. Set to a generic image (e.g. _AGENT_SANDBOX_IMAGE) for a task set
    # with no pinned, deps-preinstalled grading image of its own - test_commands must then
    # install deps itself (e.g. `pip install -e .`) since the image won't have them pre-baked.
    verify_image_override: str | None = None
    # None (default): task_image(task) resolves against upstream's own
    # ghcr.io/multimodal-art-projection/nl2repobench/<task>:1.0 registry. Set to a format string
    # with a {name} placeholder (e.g. "ghcr.io/<org>/<repo>/{name}:1.0") for a
    # task set with its OWN pre-built, deps-preinstalled per-task images under a different
    # registry namespace - required to use agent_network_mode="no_internet_preinstalled" with
    # any task set other than upstream's 104 pinned tasks.
    task_image_registry_template: str | None = None
    # no_internet_preinstalled only: also scrub installs that point INTO /workspace (images that ship the reference repo
    # under /workspace with a legacy `setup.py develop` / egg-link or editable install, e.g. task images built from the finished reference repo),
    # their console-script stubs, and pip caches. Off by default so existing eval behavior is byte-identical. Added 2026-10-24.
    scrub_workspace_installs: bool = False
    # no_internet_preinstalled only: also remove the reference project itself - pip installs from a local file:// checkout,
    # target-named eggs, and the checkout left at the root (/project, /app, /<task>). See _TARGET_INSTALL_SCRUB_COMMAND.
    # Off by default so existing eval behavior is byte-identical. Added 2026-11-02.
    scrub_target_installs: bool = False
    # Tasks whose clean_reward is None (left out of mean/clean_reward): targets no scrub can remove. Defaults to the
    # upstream tasks vendored inside pip/setuptools; set [] or another list for other task sets. Added 2026-11-02.
    clean_exclude_tasks: list[str] = Field(default_factory=lambda: list(_UPSTREAM_VENDORED_TARGETS))
    # grading_protocol=upstream: also delete an agent-written root conftest.py before grading, so it does not run inside
    # the grading session (see _AGENT_CONFTEST). Off by default: upstream keeps it, and the official `reward` stays
    # comparable with upstream and with earlier runs. The other root hook files are always deleted.
    remove_agent_conftest: bool = False
    # no_internet_preinstalled only: grade in verify_image_override instead of the agent's task image. Needed when the task
    # image ships the reference repo under /workspace (the verifier extracts the agent workspace over /workspace without
    # wiping it). Off by default. Added 2026-10-24.
    verify_with_override_image: bool = False
    # Per-task grading image, resolved like task_image_registry_template ("map:<json path>" or a "{name}" template), in
    # every mode, ahead of verify_image_override. For task sets whose grading image is not the agent's image: e.g. the
    # NL2Repo "grading twins" (the task's grading image + a self-contained grader under /nl2repo/; the agent keeps the
    # rollout image, which has no tests). None (default): unchanged. Added 2026-11-06.
    verify_image_registry_template: str | None = None
    # "gym_strict" (default, original behavior): grade the agent's workspace as-is - its own setup.py/pyproject.toml and any
    # files it wrote at the held-out test paths stay, and the first failing non-final command zeroes the row.
    # "upstream": grade the way NL2RepoBench itself does (see _UPSTREAM_PACKAGE_FILES). Added 2026-10-27, after finding
    # that about half of all gym_strict rows scored 0 at `pip install -e .` on the agent's own packaging files, which
    # upstream deletes, and that agent-written tests at the held-out paths inflated some rows.
    grading_protocol: GradingProtocol = "gym_strict"
    sandbox_config: dict[str, Any]

    logs_dir: Path = Path("resources_servers/nl2repobench/logs")
    clear_verifier_logs: bool = True
    include_workspace_in_response: bool = False
    workspace_tar_max_bytes: int = Field(default=209_715_200, gt=0)
    # None (default): the collected workspace tar is never written to disk - it only exists
    # in-memory for the duration of a single verify() call, between _collect_workspace and
    # _run_verifier, and is discarded once that call returns (confirmed the hard way: every v2
    # eval run's generated code is unrecoverable, only workspace_sha256/workspace_bytes survive
    # in the results JSONL). Set this to persist each rollout's generated workspace as
    # <save_workspace_dir>/<task_id>/<session_id>.tar.gz, so a *future* grading-mechanism change
    # (a different test_commands.json, a different verify image, etc.) can re-verify against the
    # already-generated code without re-running the agent/LLM at all.
    save_workspace_dir: Path | None = None
    # Trace generation: run the agent and save its workspace (save_workspace_dir), but grade nothing. The row gets
    # reward 0, graded=false, evaluation_completed=false; grade later from the saved workspace (for nl2repo-tasks: its
    # own grade.py). Mirrors the ProgramBench resources server's trace-only mode. Added 2026-11-03.
    trace_only: bool = False

    @model_validator(mode="after")
    def _trace_only_needs_a_save_target(self) -> "NL2RepoBenchResourcesServerConfig":
        if self.trace_only and self.save_workspace_dir is None:
            raise ValueError("trace_only grades nothing and needs save_workspace_dir, or the whole run's code is lost")
        return self

    # Grading is retried this many times, each on a fresh verifier sandbox, when the infrastructure fails (the sandbox
    # cannot start, or the provider reports an error rather than a test result) before the row is masked as
    # inconclusive: that says nothing about the agent's code, so it must not score as a 0.
    inconclusive_verification_retries: int = Field(default=2, ge=0)
    verifier_sandbox_retry_delay_s: float = Field(default=5.0, ge=0)


class NL2RepoBenchInstanceRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str | None = None
    image: str
    verifier_metadata: dict[str, Any] | None = None


class NL2RepoBenchSeedSessionRequest(NL2RepoBenchInstanceRequest, BaseSeedSessionRequest):
    pass


class NL2RepoBenchSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, Any]
    workdir: str | None = None


class NL2RepoBenchVerifyRequest(NL2RepoBenchInstanceRequest, BaseVerifyRequest):
    sandbox_handle: str | None = None


class NL2RepoBenchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    task_id: str
    evaluation_completed: bool
    verifier_exit_code: int | None = None
    verifier_error: str | None = None

    tests_passed: int = 0
    tests_failed: int = 0
    tests_error: int = 0
    test_case_count: int = 0
    success_rate: float = 0.0
    # See VerifierResult.clean_reward. None for tasks in clean_exclude_tasks, so mean/clean_reward in the aggregate
    # metrics is the clean score over the remaining tasks; `reward` stays the official, leaderboard-comparable one.
    clean_reward: float | None = None

    workspace_bytes: int | None = None
    workspace_sha256: str | None = None
    workspace_tar: str | None = None
    test_output: str | None = None

    log_dir: str
    workspace_collection_time_s: float
    sandbox_start_time_s: float
    verification_time_s: float


class VerifierResult(BaseModel):
    evaluation_completed: bool
    reward: float
    verifier_exit_code: int | None = None
    verifier_error: str | None = None
    test_output: str | None = None
    tests_passed: int = 0
    tests_failed: int = 0
    tests_error: int = 0
    test_case_count: int = 0
    success_rate: float = 0.0
    # grading_protocol=upstream only: passed / max(test_case_count, collected) from each pytest command's outer summary
    # line (_parse_pytest_outer), instead of upstream's sum of every "N passed" line over the stored count. Differs
    # where tests run pytest themselves (pytest-cov 1.00 -> 0.81) or the stored count is stale (markupsafe: 39 stored,
    # 80 collected). None until set; the gym_strict protocol uses its own last-summary parse, so it equals reward there.
    clean_reward: float | None = None


@dataclass
class AgentSandboxSession:
    task_id: str
    image: str
    sandbox: AsyncSandbox
    sandbox_handle: str
    sandbox_descriptor: dict[str, Any]
    workdir: str = "/workspace"


def _resolve_task_id(body: NL2RepoBenchInstanceRequest) -> str:
    metadata_task_id = (body.verifier_metadata or {}).get("task_id")
    if body.task_id and metadata_task_id and body.task_id != metadata_task_id:
        raise ValueError(
            f"Conflicting NL2RepoBench task IDs: task_id={body.task_id!r}, verifier_metadata.task_id={metadata_task_id!r}"
        )
    current_task_id = body.task_id or metadata_task_id
    if not isinstance(current_task_id, str) or not current_task_id:
        raise ValueError("NL2RepoBench requests must provide verifier_metadata.task_id or task_id")
    return current_task_id


def _resolve_task(
    body: NL2RepoBenchInstanceRequest,
    task_store: NL2RepoBenchTaskStore,
    *,
    registry_template: str | None = None,
) -> Task:
    requested_task_id = _resolve_task_id(body)
    task = task_store.get(requested_task_id)
    if body.image != task_image(task, registry_template=registry_template):
        raise ValueError(f"NL2RepoBench request image does not match the pinned image for task {requested_task_id!r}")
    return task


def _parse_pytest_summary(combined_output: str) -> tuple[int, int, int]:
    """Return (passed, failed, error) from the LAST matching pytest summary occurrences."""

    passed_matches = _PASSED_RE.findall(combined_output)
    failed_matches = _FAILED_RE.findall(combined_output)
    error_matches = _ERROR_RE.findall(combined_output)
    tests_passed = int(passed_matches[-1]) if passed_matches else 0
    tests_failed = int(failed_matches[-1]) if failed_matches else 0
    tests_error = int(error_matches[-1]) if error_matches else 0
    return tests_passed, tests_failed, tests_error


def _clean_reward_for(task_name: str, result: "VerifierResult", exclude: list[str]) -> float | None:
    """None for excluded tasks (left out of mean/clean_reward); otherwise the clean score. Failure paths build a
    VerifierResult without clean_reward and score 0 either way, so they fall back to reward."""
    if task_name in exclude:
        return None
    return result.clean_reward if result.clean_reward is not None else result.reward


def _compute_reward(tests_passed: int, test_case_count: int) -> float:
    if test_case_count > 0:
        reward = min(tests_passed / test_case_count, 1.0)
    else:
        reward = 0.0
    return max(reward, 0.0)


# Appended to the seeded start.md in no_internet_preinstalled only (the sandbox has no egress and the task image has the
# dependencies installed); the wording is from the nl2repo-tasks grader code. The other modes have network access.
OFFLINE_SPEC_NOTICE = (
    "This training sandbox has no internet access. The required third-party dependencies are already installed in "
    "the task image."
)


class WorkspaceCollectionInfrastructureError(RuntimeError):
    """Collecting the agent's workspace failed in the sandbox provider, not in the agent's work."""


def _raise_on_sandbox_error(result: Any, what: str, *, timeout_is_infrastructure: bool = False) -> None:
    """A command the provider could not run to an outcome is not a test result.

    A timeout of a test command is one (the agent's code hung); a timeout of a setup step the server runs itself
    (creating the workspace, restoring it) is not, so those pass `timeout_is_infrastructure=True`.
    """
    error_type = getattr(result, "error_type", None)
    if error_type is None or (error_type == "timeout" and not timeout_is_infrastructure):
        return
    raise RuntimeError(f"{what}: the sandbox provider reported {error_type!r}")


class NL2RepoBenchResourcesServer(SimpleResourcesServer):
    ray_enabled = False
    config: NL2RepoBenchResourcesServerConfig
    # An Environment Server's typed seed carries the flat task row as task_data; the base validates it into this.
    seed_request_model: ClassVar[type[BaseSeedSessionRequest]] = NL2RepoBenchSeedSessionRequest

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._task_store = NL2RepoBenchTaskStore(
            _resolve_repo_path(self.config.tasks_dir),
            expected_task_count=self.config.expected_task_count,
        )
        self._agent_sessions: dict[str, AgentSandboxSession] = {}
        # Sandboxes outside any session whose stop failed (a failed setup, a verifier's teardown): kept reachable so
        # shutdown stops them again instead of leaving them to their TTL. Keyed by id(sandbox); (sandbox, task, phase).
        self._unstopped_sandboxes: dict[int, tuple[AsyncSandbox, str, str]] = {}

    def _require_network_policy_provider(self, mode: str) -> None:
        """Refuse a mode that needs network_policy on a provider that cannot apply it, before any sandbox exists."""
        provider_name = next(iter(resolve_provider_config(self.config.sandbox_provider, get_global_config_dict())))
        if provider_name != "opensandbox":
            # Only OpenSandbox applies network_policy; any other provider would silently give the agent open egress
            # (or, for block_target_v2, leave its domain rules unenforced), so the seed is refused instead (422, not
            # retried).
            raise ResourcesSeedRejectedError(
                f"agent_network_mode={mode!r} restricts egress, which sandbox provider {provider_name!r} cannot "
                "apply; use the opensandbox provider or an open-egress mode"
            )

    def _provider_options(self, *, phase: str) -> dict[str, Any]:
        options = deepcopy(self.config.sandbox_config.get("provider_options", {}))
        mode = self.config.agent_network_mode
        if phase != "agent":
            # Non-agent phases (verifier) never restrict network.
            options.pop("network_policy", None)
            return options
        if mode == "official" and not self.config.enforce_agent_no_network:
            # upstream's agent has real internet access (it must pip install whatever the
            # generic image doesn't already have), so leave provider_options' network_policy
            # untouched/absent rather than forcing a deny-all-plus-one-allow-rule policy
            # regardless of this flag (the previous bug here - the model-egress branch below
            # used to run unconditionally).
            options.pop("network_policy", None)
            return options
        if mode == "block_target_v2":
            # Default-allow egress plus deny rules for source-hosting domains (guard_v2.DENY_EGRESS_TARGETS); the
            # pip/git/curl/python wrappers installed in _create_sandbox do the package-aware part.
            self._require_network_policy_provider(mode)
            options["network_policy"] = network_policy_for_v2(options.get("network_policy"))
            return options
        if mode == "block_target":
            # Open egress, same as official-with-no-enforcement: the pip/pip3/git guard
            # installed in _create_sandbox() is what actually restricts this mode, not the
            # network layer (OpenSandbox's network_policy is host-based, not package-aware).
            options.pop("network_policy", None)
            return options
        # mode == "no_internet_preinstalled", or mode == "official" with
        # enforce_agent_no_network=True: deny-all except the policy_model host below.
        self._require_network_policy_provider(mode)

        # Deny-all except the model host, whatever provider_options inherited: an allow-all default or any allow rule
        # would break that contract, so the policy is rebuilt. Inherited deny rules are redundant but harmless; kept.
        inherited = options.get("network_policy")
        if inherited is not None and not isinstance(inherited, dict):
            raise TypeError("NL2RepoBench sandbox network_policy must be a mapping")
        inherited_egress = (inherited or {}).get("egress", [])
        if not isinstance(inherited_egress, list):
            raise TypeError("NL2RepoBench sandbox network_policy.egress must be a list")
        egress = [rule for rule in inherited_egress if isinstance(rule, dict) and rule.get("action") == "deny"]
        model_egress_target = self._model_egress_target()
        if model_egress_target is None:
            # Deny-all with no model rule: every model call from the sandbox would fail, attempt after attempt.
            raise ResourcesSeedRejectedError(
                f"agent_network_mode={mode!r} allows the agent sandbox only the model server, so it needs "
                "sandbox_model_server"
            )
        egress.append({"action": "allow", "target": model_egress_target})
        options["network_policy"] = {"defaultAction": "deny", "egress": egress}

        return options

    def _model_egress_target(self) -> str | None:
        if self.config.sandbox_model_server:
            model_config = get_first_server_config_dict(
                get_global_config_dict(),
                self.config.sandbox_model_server.name,
            )
            target = str(model_config.get("host") or "")
            if not target:
                raise ValueError(f"Model server {self.config.sandbox_model_server.name!r} does not have a host")
        else:
            return None

        if target in {"0.0.0.0", "127.0.0.1", "::", "::1", "localhost"}:
            # A configuration error no retry fixes: 422, not a 500 that re-dispatches the episode.
            raise ResourcesSeedRejectedError(
                f"NL2RepoBench task sandboxes cannot reach loopback model host {target!r}; "
                "set NEMO_GYM_SANDBOX_MODEL_BASE_URL or launch Gym with use_absolute_ip=true"
            )
        return target

    async def _create_sandbox(self, task: Task, *, phase: str) -> AsyncSandbox:
        global_config = get_global_config_dict()
        provider = resolve_provider_config(self.config.sandbox_provider, global_config)
        provider_metadata = resolve_provider_metadata(self.config.sandbox_provider, global_config)

        current_task_id = task_id(task)
        mode = self.config.agent_network_mode
        resources = dict(self.config.sandbox_config.get("resources", {}))
        # "no_internet_preinstalled" boots the agent from the pinned per-task grading image too
        # (deps pre-installed), instead of the generic image - the held-out test files it also
        # ships get stripped out below, before the agent gets a turn.
        agent_image = (
            task_image(task, registry_template=self.config.task_image_registry_template)
            if mode == "no_internet_preinstalled"
            else _AGENT_SANDBOX_IMAGE
        )
        # verify_image_override: for task sets with no pinned, deps-preinstalled grading image
        # (e.g. a custom held-out split derived outside upstream NL2RepoBench's 104), point the
        # verifier sandbox at a generic image instead and let its test_commands install deps
        # fresh (pip install -e . etc.) at verify time. None (default) reproduces upstream
        # behavior exactly - the real pinned per-task image, no network needed.
        #
        # mode == "no_internet_preinstalled" always uses the real preinstalled per-task image for
        # verification too, IGNORING verify_image_override - mirrors agent_image's own mode
        # branch above exactly, and is safe to do unconditionally in that branch since
        # test_commands.json's clone+install step is
        # idempotent: it detects /tmp/_reference_repo/.git already existing and skips straight to
        # the copy+pytest steps, rather than re-cloning into (and failing against) an
        # already-populated directory. For every OTHER mode, verify_image_override is left as the
        # deciding factor exactly as before - this keeps block_target/official verify behavior
        # byte-identical to already-reported eval baselines, since those don't touch this branch.
        verify_image = (
            task_image(task, registry_template=self.config.verify_image_registry_template)
            if self.config.verify_image_registry_template
            else task_image(task, registry_template=self.config.task_image_registry_template)
            if mode == "no_internet_preinstalled"
            and not (self.config.verify_with_override_image and self.config.verify_image_override)
            else self.config.verify_image_override
            or task_image(task, registry_template=self.config.task_image_registry_template)
        )
        spec = SandboxSpec(
            image=agent_image if phase == "agent" else verify_image,
            ttl_s=self.config.sandbox_config.get("ttl_s"),
            ready_timeout_s=self.config.sandbox_config.get("ready_timeout_s"),
            workdir="/workspace",
            env=dict(self.config.sandbox_config.get("env", {})),
            # NOT using SandboxSpec.files here: it uploads into the container
            # AFTER the image's own entrypoint has already started (AsyncSandbox.start()
            # calls provider.create() first, then uploads), and `workdir` above is only
            # ever used later as an exec cwd - it never creates the directory. So
            # `files` silently drops anything targeting a path whose parent doesn't
            # already exist in the booted image. The per-task pinned images happen to
            # have /workspace pre-created by their own Dockerfile WORKDIR, which made
            # this work before switching the agent sandbox to a generic image whose
            # own WORKDIR is elsewhere (e.g. /openhands/code) and never creates
            # /workspace at all - confirmed via `find / -name start.md` finding
            # nothing in that container. start.md is written explicitly below instead,
            # after an explicit `mkdir -p`, so it doesn't depend on the image's layout.
            files={},
            metadata=provider_metadata
            | dict(self.config.sandbox_config.get("metadata", {}))
            | {
                "benchmark": "nl2repobench-v1",
                "nl2repobench-task": current_task_id[:63],
                "nl2repobench-phase": phase,
                "nemo_gym_agent": self.config.name or "nl2repobench",
            },
            resources=SandboxResources.from_mapping(resources),
            provider_options=self._provider_options(phase=phase),
        )
        sandbox = AsyncSandbox(provider)
        await sandbox.start(spec)
        try:
            if phase == "agent":
                # Upstream NL2RepoBench copies start.md into the task workspace at launch
                # (shutil.copy2 onto a host bind-mount); this is our equivalent for the
                # sandbox-provider path. mkdir first (see the comment on `files=` above for
                # why SandboxSpec.files alone silently drops this on images that don't
                # already have /workspace), then upload via the dedicated file-transfer API
                # rather than inlining content into a sandbox.exec() shell command: some
                # start.md specs run up to ~375KB, and the opencode_sandboxed_agent install
                # path hit a real `fork/exec ... argument list too long` failure the last
                # time large NL2RepoBench content was inlined into an exec command string
                # (see benchmarks/nl2repobench/opencode.yaml) - upload() avoids that
                # class of failure entirely rather than relying on staying under some
                # untested ARG_MAX threshold.
                # cwd="/" is required here, not just defensive: exec()'s default cwd is
                # SandboxSpec.workdir ("/workspace" above), and at least one provider
                # (OpenSandbox) validates the cwd exists before running the command at
                # all - so letting this call default to /workspace, the very directory
                # it's trying to create, fails with "working directory does not exist"
                # before mkdir ever runs. "/" is guaranteed to exist in any image.
                mkdir_result = await sandbox.exec(
                    command=f"mkdir -p {shlex.quote(task.workdir)}", cwd="/", timeout_s=60
                )
                if mkdir_result.return_code != 0:
                    raise RuntimeError(
                        f"Failed to create {task.workdir} in agent sandbox for {task_id(task)!r}: "
                        f"{mkdir_result.stderr or mkdir_result.stdout or '(no output)'}"
                    )
                if mode == "no_internet_preinstalled":
                    # agent_image above is task_image(task), which also ships this task's real
                    # held-out tests AND the real repo's own root-level packaging/scaffolding files
                    # (setup.py, pyproject.toml, requirements*.txt, .pytest_cache/, ...) - confirmed
                    # live: deleting only task.test_files.files left setup.py/pyproject.toml/
                    # requirements.txt sitting in /workspace across most tasks (e.g. icecream's real
                    # setup.py), leaking real dependency versions/package metadata the agent was
                    # never supposed to see. Wipe /workspace entirely instead of targeting the known
                    # test-file list. Must happen before the agent's session is usable (seed_session
                    # can't return until this function returns, so there's no window where the agent
                    # could read any of it first).
                    #
                    # /tmp/_reference_repo ALSO wiped, not just /workspace: per-task images built for
                    # task sets with a clone URL install the reference repo
                    # with `pip install -e .` (an EDITABLE install - deliberately matching what
                    # test_commands.json itself does at verify time), which leaves the real
                    # implementation AND the real held-out tests/ sitting in /tmp/_reference_repo,
                    # readable in full by the agent, and importable as the real package via Python's
                    # normal import machinery - a complete answer leak, strictly worse than the
                    # /workspace case above. Deleting it does NOT break any genuinely-needed
                    # pre-installed dependency: only this ONE package's own (editable) install
                    # resolves through /tmp/_reference_repo; every other third-party dependency the
                    # task needs was installed normally into system site-packages (e.g.
                    # /usr/local/lib/python3.*/site-packages), unaffected by this deletion. The agent
                    # losing the ability to `import <the task's own package>` is the point, not a
                    # side effect to work around - it is never supposed to have the real
                    # implementation available at all.
                    wipe_result = await sandbox.exec(
                        command=f"find {shlex.quote(task.workdir)} -mindepth 1 -delete && rm -rf /tmp/_reference_repo",
                        cwd="/",
                        timeout_s=60,
                    )
                    if wipe_result.return_code != 0:
                        raise RuntimeError(
                            f"Failed to wipe pre-existing /workspace/_reference_repo contents in agent sandbox for "
                            f"{task_id(task)!r}: {wipe_result.stderr or wipe_result.stdout or '(no output)'}"
                        )
                    # Metadata scrub (added after a leak scan of the per-task images): the editable install of the reference repo
                    # leaves, outside /tmp/_reference_repo, the package's dist-info (METADATA embeds the README with code
                    # examples + version + Home-page URL + dependency list; `pip show` prints them), its console-script
                    # stubs in bin/ (reveal the module layout) and the .pth/__editable__ pointer. Remove every dist-info
                    # whose direct_url.json points at /tmp/_reference_repo together with the files its RECORD lists, and
                    # any leftover .pth/__editable__ file naming it. The verifier uses its own fresh sandbox, unaffected.
                    scrub_result = await sandbox.exec(
                        command=_METADATA_SCRUB_COMMAND.replace(
                            "__IDENTS__", " ".join(derive_identifiers(task_id(task), task.test_commands.commands)[0])
                        ),
                        cwd="/",
                        timeout_s=120,
                    )
                    if scrub_result.return_code != 0:
                        raise RuntimeError(
                            f"Failed to scrub editable-install metadata in agent sandbox for {task_id(task)!r}: "
                            f"{scrub_result.stderr or scrub_result.stdout or '(no output)'}"
                        )
                    if self.config.scrub_workspace_installs:
                        ws_scrub = await sandbox.exec(
                            command=_WORKSPACE_INSTALL_SCRUB_COMMAND.replace(
                                "__IDENTS__",
                                " ".join(derive_identifiers(task_id(task), task.test_commands.commands)[0]),
                            ),
                            cwd="/",
                            timeout_s=120,
                        )
                        if ws_scrub.return_code != 0:
                            raise RuntimeError(
                                f"Failed to scrub /workspace installs in agent sandbox for {task_id(task)!r}: "
                                f"{ws_scrub.stderr or ws_scrub.stdout or '(no output)'}"
                            )
                    if self.config.scrub_target_installs:
                        target_scrub = await sandbox.exec(
                            command=_TARGET_INSTALL_SCRUB_COMMAND.replace(
                                "__IDENTS__",
                                " ".join(derive_identifiers(task_id(task), task.test_commands.commands)[0]),
                            ),
                            cwd="/",
                            timeout_s=120,
                        )
                        if target_scrub.return_code != 0:
                            raise RuntimeError(
                                f"Failed to scrub the reference project's installs in agent sandbox for {task_id(task)!r}: "
                                f"{target_scrub.stderr or target_scrub.stdout or '(no output)'}"
                            )
                elif mode == "block_target":
                    await self._install_pip_git_guard(sandbox, task)
                elif mode == "block_target_v2":
                    await install_guard_v2(sandbox, task_id(task), task.test_commands.commands)
                spec = task.start_md
                if mode == "no_internet_preinstalled":
                    # The prompt row is mode-neutral; only this mode really has no network, so only it says so.
                    spec = f"{spec.rstrip()}\n\n{OFFLINE_SPEC_NOTICE}\n"
                with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
                    f.write(spec)
                    local_start_md_path = Path(f.name)
                # A temporary file is created 0600, and an upload keeps the host mode: a non-root agent could not
                # read the spec. Only this model-visible file is opened up.
                local_start_md_path.chmod(0o644)
                try:
                    await sandbox.upload(local_start_md_path, f"{task.workdir}/start.md")
                finally:
                    local_start_md_path.unlink(missing_ok=True)
        except BaseException:
            # The sandbox is not returned yet, so no caller can stop it: a failed mkdir, wipe, guard or upload would
            # otherwise leave it running until its TTL. Shielded so a cancelled request still stops it.
            await asyncio.shield(self._stop_sandbox(sandbox, task_id=current_task_id, phase=f"failed-{phase}-init"))
            raise
        return sandbox

    # Blanket-match tools: never legitimately invoked in a way that would coincidentally mention
    # the target name, so any argv substring hit is a real block. pip3.x name variants added
    # alongside pip/pip3 since some images expose only the versioned name.
    _BLANKET_GUARD_TOOLS = (
        "pip",
        "pip3",
        "pip3.9",
        "pip3.10",
        "pip3.11",
        "pip3.12",
        "pip3.13",
        "git",
        "curl",
        "wget",
    )
    # Module-aware tools: used constantly for legitimate work (running the agent's own tests,
    # scripts) that routinely mentions the target name incidentally - only guarded when invoked
    # in a package-fetch shape (`-m pip ...` / `uv pip ...`), see
    # _GUARD_SCRIPT_TEMPLATE_MODULE_AWARE.
    _MODULE_AWARE_GUARD_TOOLS = (
        "python",
        "python3",
        "python3.9",
        "python3.10",
        "python3.11",
        "python3.12",
        "python3.13",
        "uv",
    )

    async def _install_pip_git_guard(self, sandbox: AsyncSandbox, task: Task) -> None:
        """Replace pip/pip3/git/curl/wget/uv/python(3.x) in place with wrappers that refuse to
        fetch this task's own package/repo by name, while passing every other invocation through
        untouched. Used for agent_network_mode == "block_target", where network access otherwise
        stays open. Covers the bypass vectors confirmed live in transcripts: direct pip/git, bare
        curl/wget to PyPI/GitHub/jsdelivr mirrors, `python -m pip`, and `uv pip install`."""

        current_task_id = task_id(task)
        target = current_task_id.lower().replace("_", "-")
        tool_groups = (
            (self._BLANKET_GUARD_TOOLS, _GUARD_SCRIPT_TEMPLATE),
            (self._MODULE_AWARE_GUARD_TOOLS, _GUARD_SCRIPT_TEMPLATE_MODULE_AWARE),
        )
        for tool_names, template in tool_groups:
            discover_cmd = "; ".join(f"command -v \"{n}\" || echo ''" for n in tool_names)
            discover = await sandbox.exec(command=discover_cmd, cwd="/", timeout_s=30)
            if discover.return_code != 0:
                raise RuntimeError(
                    f"Failed to discover {tool_names!r} locations for guard install on "
                    f"{current_task_id!r}: {discover.stderr or discover.stdout or '(no output)'}"
                )
            real_paths = (discover.stdout or "").splitlines()
            for name, real_path in zip(tool_names, real_paths):
                real_path = real_path.strip()
                if not real_path:
                    continue  # tool isn't installed in this image; nothing to guard
                backup_path = f"{real_path}.nl2repobench-real"
                move_result = await sandbox.exec(
                    command=f"mv {shlex.quote(real_path)} {shlex.quote(backup_path)}", cwd="/", timeout_s=30
                )
                if move_result.return_code != 0:
                    raise RuntimeError(
                        f"Failed to back up real {name!r} for guard install on {current_task_id!r}: "
                        f"{move_result.stderr or move_result.stdout or '(no output)'}"
                    )
                script = template.format(target=target, real_path=backup_path, tool_name=name)
                with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False) as f:
                    f.write(script)
                    local_script_path = Path(f.name)
                try:
                    await sandbox.upload(local_script_path, real_path)
                finally:
                    local_script_path.unlink(missing_ok=True)
                chmod_result = await sandbox.exec(command=f"chmod +x {shlex.quote(real_path)}", cwd="/", timeout_s=30)
                if chmod_result.return_code != 0:
                    raise RuntimeError(
                        f"Failed to chmod guard wrapper for {name!r} on {current_task_id!r}: "
                        f"{chmod_result.stderr or chmod_result.stdout or '(no output)'}"
                    )

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                async with parent_lifespan(app) as maybe_state:
                    yield maybe_state
            finally:
                await self.shutdown()

        app.router.lifespan_context = lifespan
        return app

    async def shutdown(self) -> None:
        """Stop every sandbox still held (agent sessions, and any whose earlier stop failed), so a restart or stop does
        not leave them to their TTL."""
        sessions, self._agent_sessions = list(self._agent_sessions.values()), {}
        pending, self._unstopped_sandboxes = list(self._unstopped_sandboxes.values()), {}
        await asyncio.gather(
            *(self._stop_sandbox(s.sandbox, task_id=s.task_id, phase="shutdown-agent") for s in sessions),
            *(self._stop_sandbox(sandbox, task_id=tid, phase=f"shutdown-{phase}") for sandbox, tid, phase in pending),
        )

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._agent_sessions

    async def initialize_session_state(self, session_id: str, body: NL2RepoBenchSeedSessionRequest) -> None:
        """Start the session's agent sandbox. The base releases a previous run of this session before calling this,
        and calls release_session_state again if this raises, so a sandbox created here must be reachable from
        `_agent_sessions` before any further await, or be stopped here."""
        task = _resolve_task(body, self._task_store, registry_template=self.config.task_image_registry_template)
        sandbox: AsyncSandbox | None = None
        try:
            sandbox = await self._create_sandbox(task, phase="agent")
            descriptor = await sandbox.serialize()
            sandbox_handle = descriptor.get("sandbox_id") if isinstance(descriptor, dict) else None
            if not isinstance(sandbox_handle, str) or not sandbox_handle:
                raise RuntimeError("NL2RepoBench sandbox provider did not return a sandbox_id")
            self._agent_sessions[session_id] = AgentSandboxSession(
                task_id=task_id(task),
                image=task_image(task, registry_template=self.config.task_image_registry_template),
                sandbox=sandbox,
                sandbox_handle=sandbox_handle,
                sandbox_descriptor=dict(descriptor),
                workdir=task.workdir,
            )
        except BaseException:
            if sandbox is not None:
                await asyncio.shield(self._stop_sandbox(sandbox, task_id=task_id(task), phase="failed-agent-seed"))
            raise

    async def release_session_state(self, session_id: str) -> None:
        """Stop the session's live agent sandbox, so /close_session and a retire do not leave it to its TTL.

        The session is dropped only once the stop succeeded; a failure raises and keeps it for the retry.
        """
        session = self._agent_sessions.get(session_id)
        if session is None:
            return
        await session.sandbox.stop()
        self._agent_sessions.pop(session_id, None)

    async def _stop_sandbox(self, sandbox: AsyncSandbox, *, task_id: str, phase: str) -> None:
        """Stop a sandbox this server started. A failed stop is not a release: the sandbox stays registered for shutdown."""
        try:
            await sandbox.stop()
        except Exception:
            self._unstopped_sandboxes[id(sandbox)] = (sandbox, task_id, phase)
            print(f"Failed to stop NL2RepoBench {phase} sandbox for {task_id}: {format_exc()}", file=sys.stderr)
        else:
            self._unstopped_sandboxes.pop(id(sandbox), None)

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest
        | Annotated[NL2RepoBenchSeedSessionRequest, BeforeValidator(reject_partial_typed_seed)],
    ) -> ResourcesSeedSessionResponse | NL2RepoBenchSeedSessionResponse:
        if isinstance(body, ResourcesSeedSessionRequest) and self.config.agent_network_mode != "official":
            # A session harness installs its own OpenCode release at seed, which a restricted sandbox cannot reach, and
            # the other modes' guards are not validated against it: refuse before any sandbox is created.
            raise ResourcesSeedRejectedError(
                f"agent_network_mode={self.config.agent_network_mode!r} is not supported on agent sessions yet: use "
                "agent_network_mode=official, or the relay preset (opencode_sandboxed_agent.yaml)"
            )
        if isinstance(body, ResourcesSeedSessionRequest):
            _artifact_path(self.config.logs_dir, body.resources_session_id)
        # The base binds the session, releases a previous run and calls initialize_session_state.
        response = await super().seed_session(body, request=request)
        session = self._agent_sessions.get(str(request.session[SESSION_ID_KEY]))
        if session is None:
            # A typed seed retried after verify released the sandbox: the episode is over.
            raise ResourcesSessionConflictError("NL2RepoBench session's agent sandbox was already released")
        if isinstance(body, ResourcesSeedSessionRequest):
            # An Environment Server episode lends the agent sandbox to the session harness. The operate scope lets
            # the harness run commands and move files but not stop the sandbox: this server stops it after collecting
            # the workspace at verify, or at close.
            return response.model_copy(
                update={
                    "sandbox_access": SandboxAccess(
                        connection=DirectSandboxConnection(
                            provider_config_ref=self.config.sandbox_provider,
                            descriptor=await session.sandbox.serialize(scope="operate"),
                        ),
                        workdir=session.workdir,
                    )
                }
            )
        return NL2RepoBenchSeedSessionResponse(
            sandbox_handle=session.sandbox_handle,
            sandbox_descriptor=session.sandbox_descriptor,
            # OpenCodeSandboxedAgent reconnects to this sandbox by sandbox_handle alone and otherwise defaults to the
            # container's own image-baked WORKDIR when running opencode, which is /workspace for the per-task pinned
            # images (their own Dockerfile WORKDIR) but not for the generic agent-sandbox image (_AGENT_SANDBOX_IMAGE).
            # Return it explicitly so opencode runs from where start.md was written.
            workdir=session.workdir,
        )

    async def _collect_workspace(
        self, sandbox: AsyncSandbox, workdir: str = "/workspace"
    ) -> tuple[bytes | None, str | None]:
        """Tar up the task's project directory in the agent sandbox and download it. Returns (tar_bytes, error)."""

        result = await sandbox.exec(_collect_command(workdir), cwd="/", timeout_s=WORKSPACE_COLLECT_TIMEOUT_S)
        error_type = getattr(result, "error_type", None)
        if error_type is not None:
            # The collect command is this server's own step, so a timeout of it, like any other provider error, says
            # nothing about the agent's work (see _raise_on_sandbox_error).
            raise WorkspaceCollectionInfrastructureError(
                f"Workspace collection could not run: the sandbox provider reported {error_type!r}"
            )
        if result.return_code != 0:
            details = ((result.stderr or "") + (result.stdout or "")).strip()
            return None, f"Workspace collection exited with code {result.return_code}: {details[-4000:]}"
        size = _collected_size(result.stdout)
        if size is None:
            raise WorkspaceCollectionInfrastructureError("Workspace collection did not report the archive size")
        if size > self.config.workspace_tar_max_bytes:
            # Refused in the sandbox: an oversized archive never reaches this server's disk or memory.
            return None, (
                f"Collected workspace tar ({size} bytes) exceeds workspace_tar_max_bytes "
                f"({self.config.workspace_tar_max_bytes} bytes)"
            )

        with tempfile.TemporaryDirectory(prefix="nemo-gym-nl2repobench-collect-") as temporary_dir:
            local_tar_path = Path(temporary_dir) / "workspace.tar.gz"
            try:
                await sandbox.download_bounded(
                    "/tmp/workspace.tar.gz", local_tar_path, max_bytes=self.config.workspace_tar_max_bytes
                )
            except SandboxDownloadLimitError as error:
                # A post-stat change or an encoded response is inconclusive, like the existing size mismatch.
                raise WorkspaceCollectionInfrastructureError(
                    "Workspace transfer exceeds workspace_tar_max_bytes after collection"
                ) from error
            tar_bytes = local_tar_path.read_bytes()
        if len(tar_bytes) != size:
            raise WorkspaceCollectionInfrastructureError(
                f"Workspace download returned {len(tar_bytes)} bytes, but the archive in the sandbox has {size}"
            )
        return tar_bytes, None

    async def _run_verifier(self, sandbox: AsyncSandbox, task: Task, workspace_tar: bytes) -> VerifierResult:
        # cwd="/" is required, not just defensive - same reasoning as the agent-phase mkdir
        # (_create_sandbox): exec()'s default cwd is SandboxSpec.workdir ("/workspace"), and at
        # least one provider (OpenSandbox) validates the cwd exists before running the command at
        # all, so without this the call fails with "working directory does not exist: /workspace"
        # before mkdir ever runs. Latent for upstream (whose pinned per-task images always have
        # /workspace pre-created by their own Dockerfile WORKDIR, so this path never executes
        # there) - surfaced by verify_image_override pointing at a generic image instead
        # (confirmed via a real failed run, 100% of verifies failing on this exact error).
        mkdir_result = await sandbox.exec("mkdir -p /workspace", cwd="/", timeout_s=60)
        _raise_on_sandbox_error(
            mkdir_result, "creating /workspace in the verifier sandbox", timeout_is_infrastructure=True
        )
        if mkdir_result.return_code != 0:
            # The server's own setup step, not the agent's work: raise into the bounded retry-then-mask path.
            raise RuntimeError(f"Failed to create /workspace in the verifier sandbox: {mkdir_result.stderr or ''}")

        with tempfile.TemporaryDirectory(prefix="nemo-gym-nl2repobench-restore-") as temporary_dir:
            local_tar_path = Path(temporary_dir) / "workspace.tar.gz"
            local_tar_path.write_bytes(workspace_tar)
            await sandbox.upload(local_tar_path, "/tmp/workspace.tar.gz")

        upstream = self.config.grading_protocol == "upstream"
        if upstream:
            extract_result = await sandbox.exec(
                _upstream_restore_command(
                    task.test_files.files, remove_agent_conftest=self.config.remove_agent_conftest
                ),
                cwd="/",
                timeout_s=300,
            )
        else:
            extract_result = await sandbox.exec("tar xzf /tmp/workspace.tar.gz -C /workspace", timeout_s=300)
        _raise_on_sandbox_error(
            extract_result, "restoring the workspace in the verifier sandbox", timeout_is_infrastructure=True
        )
        if extract_result.return_code != 0:
            # The server's own restore of an archive it wrote itself, like the mkdir above: raise into the bounded
            # retry-then-mask path instead of scoring the row 0 (a truncated transfer or a full verifier disk).
            raise RuntimeError(
                f"Failed to restore the workspace in the verifier sandbox (exit {extract_result.return_code}): "
                f"{(extract_result.stderr or '')[-2000:]}"
            )

        output_parts: list[str] = []
        pytest_outputs: list[str] = []
        verifier_error: str | None = None
        last_exit_code: int | None = None
        commands = task.test_commands.commands
        for index, command in enumerate(commands):
            is_last = index == len(commands) - 1
            run_command = (
                f"export PYTHONPATH=/workspace${{PYTHONPATH:+:$PYTHONPATH}}; {command}" if upstream else command
            )
            command_result = await sandbox.exec(
                _bounded_output(run_command), cwd="/workspace", timeout_s=TEST_COMMAND_TIMEOUT_S
            )
            _raise_on_sandbox_error(command_result, f"running {command!r} in the verifier sandbox")
            last_exit_code = command_result.return_code
            command_output = f"{command_result.stdout or ''}{command_result.stderr or ''}"
            output_parts.append(f"$ {command}\n{command_output}\n[exit code: {command_result.return_code}]\n")
            if upstream:
                # Upstream never stops early: a failed install still leaves the image's own install and PYTHONPATH.
                if "pytest" in command.lower():
                    pytest_outputs.append(command_output)
                continue
            if command_result.return_code != 0 and not is_last:
                verifier_error = f"install command failed: {command}"
                break

        combined_output = ("\n" + "-" * 40 + "\n").join(output_parts)
        clean_reward: float | None = None
        if upstream:
            # Parsed before the size cap below, so a long log can't hide a summary line.
            tests_passed, tests_failed, tests_error = _parse_pytest_upstream(pytest_outputs)
            outer_passed, outer_failed, outer_error = _parse_pytest_outer(pytest_outputs)
            clean_reward = _compute_reward(
                outer_passed, max(task.test_case_count, outer_passed + outer_failed + outer_error)
            )
            combined_output = f"[grading_protocol: upstream]\n{combined_output}"
        if len(combined_output) > TEST_OUTPUT_MAX_CHARS:
            combined_output = combined_output[-TEST_OUTPUT_MAX_CHARS:]

        if not upstream:
            tests_passed, tests_failed, tests_error = _parse_pytest_summary(combined_output)
        if verifier_error is not None:
            tests_passed = 0
        reward = _compute_reward(tests_passed, task.test_case_count)
        if clean_reward is None or verifier_error is not None:
            clean_reward = reward

        return VerifierResult(
            evaluation_completed=True,
            reward=reward,
            verifier_exit_code=last_exit_code,
            verifier_error=verifier_error,
            test_output=combined_output,
            tests_passed=tests_passed,
            tests_failed=tests_failed,
            tests_error=tests_error,
            test_case_count=task.test_case_count,
            success_rate=reward,
            clean_reward=clean_reward,
        )

    async def verify(self, request: Request, body: NL2RepoBenchVerifyRequest) -> NL2RepoBenchVerifyResponse:
        session_id = str(request.session.get(SESSION_ID_KEY, "unknown"))
        # The base holds the session lock for the whole verification and keeps its result for the close retry window,
        # so a repeated /verify (a client replaying a request whose response was lost) waits for the first and returns
        # its score instead of grading again against a session the first already released.
        async with self.verifying(session_id) as verification:
            if verification.retained is not None:
                return verification.retained.model_copy(deep=True)
            response = await self._verify_session(body, session_id, lost=verification.is_lost)
            if not verification.is_lost:
                verification.retain(response.model_copy(deep=True))
            return response

    async def _verify_session(
        self, body: NL2RepoBenchVerifyRequest, session_id: str, *, lost: bool
    ) -> NL2RepoBenchVerifyResponse:
        """Collect the session's workspace, release its agent sandbox, and grade the workspace in a fresh sandbox.

        Runs inside ``verifying``, which holds the session lock; ``lost`` masks the row without collecting anything.
        """
        task = _resolve_task(body, self._task_store, registry_template=self.config.task_image_registry_template)
        current_task_id = task_id(task)
        log_dir = _artifact_path(self.config.logs_dir, current_task_id, session_id)
        workspace_save_path = (
            _artifact_path(self.config.save_workspace_dir, current_task_id, f"{session_id}.tar.gz")
            if self.config.save_workspace_dir is not None
            else None
        )
        current_task_image = task_image(task, registry_template=self.config.task_image_registry_template)
        sandbox_handle = body.sandbox_handle

        workspace_error: str | None = None
        # Set when the verdict is inconclusive for reasons that are not the agent's: the row is masked, not scored 0.
        masked: dict[str, Any] | None = None
        workspace_tar = b""
        workspace_collection_time_s = 0.0

        # The caller holds the session lock /close_session takes while it releases, so a close cannot interrupt the
        # snapshot: a close that held the lock has finished by now, and its stopped sandbox is gone from the table. The
        # agent sandbox is stopped right after collection; a failed stop keeps it registered for verifying's retry.
        agent_session = None if lost else self._agent_sessions.get(session_id)
        if agent_session is None:
            workspace_error = f"no agent session found for session {session_id!r}"
            masked = lost_session_verification(workspace_error, failure_kind=SESSION_LOST)
        else:
            sandbox_handle = agent_session.sandbox_handle
            started = monotonic()
            try:
                if agent_session.task_id != current_task_id:
                    raise RuntimeError(
                        f"NL2RepoBench session task {agent_session.task_id!r} does not match verify task "
                        f"{current_task_id!r}"
                    )
                if agent_session.image != current_task_image:
                    raise RuntimeError(
                        f"NL2RepoBench session image {agent_session.image!r} does not match verify image "
                        f"{current_task_image!r}"
                    )
                collected, collect_error = await self._collect_workspace(agent_session.sandbox, agent_session.workdir)
                if collect_error is not None:
                    workspace_error = collect_error
                else:
                    workspace_tar = collected or b""
            except (NgFailureEvent, WorkspaceCollectionInfrastructureError) as error:
                # The provider failed, not the agent: an attributed masked row, and no verifier runs.
                print(
                    f"NL2RepoBench workspace collection failed for {current_task_id}: {format_exc()}",
                    file=sys.stderr,
                )
                workspace_error = f"{type(error).__name__}: {error}"
                masked = {
                    "reward": 0.0,
                    "mask_sample": True,
                    "failure_kind": error.failure_kind if isinstance(error, NgFailureEvent) else VERIFIER_ERROR,
                    "failure_reason": f"NL2RepoBench could not collect the agent's workspace: {workspace_error}",
                }
            except Exception as error:
                # Any other failure here is this server's (a download error, a mismatched verify request), not
                # the agent's: masked like the provider failures above, never scored 0.
                print(
                    f"Failed to collect NL2RepoBench workspace for {current_task_id}: {format_exc()}",
                    file=sys.stderr,
                )
                workspace_error = f"{type(error).__name__}: {error}"
                masked = {
                    "reward": 0.0,
                    "mask_sample": True,
                    "failure_kind": VERIFIER_ERROR,
                    "failure_reason": f"NL2RepoBench could not collect the agent's workspace: {workspace_error}",
                }
            finally:
                workspace_collection_time_s = monotonic() - started
                try:
                    await self.release_session_state(session_id)
                except Exception:
                    print(
                        f"Failed to stop the NL2RepoBench agent sandbox for {current_task_id}; a later "
                        f"/close_session or shutdown retries: {format_exc()}",
                        file=sys.stderr,
                    )

        workspace_sha256 = hashlib.sha256(workspace_tar).hexdigest()
        workspace_bytes = len(workspace_tar)

        saved_workspace_path: str | None = None
        if workspace_save_path is not None and workspace_error is None and workspace_tar:
            workspace_save_path.parent.mkdir(parents=True, exist_ok=True)
            workspace_save_path.write_bytes(workspace_tar)
            saved_workspace_path = str(workspace_save_path)

        sandbox: AsyncSandbox | None = None
        sandbox_start_time_s = 0.0
        verification_time_s = 0.0
        result = VerifierResult(
            evaluation_completed=False,
            reward=0.0,
            verifier_error=workspace_error,
            test_case_count=task.test_case_count,
        )
        if workspace_error is None and self.config.trace_only:
            result = VerifierResult(evaluation_completed=False, reward=0.0, test_case_count=task.test_case_count)
            # Nothing was graded, so the 0 is not a measurement: masked, the row counts toward coverage only.
            masked = {
                "reward": 0.0,
                "mask_sample": True,
                "failure_kind": JUDGE_SKIPPED,
                "failure_reason": "trace_only: the workspace was saved and not graded",
            }
        elif workspace_error is None:
            attempts = 1 + self.config.inconclusive_verification_retries
            for attempt in range(1, attempts + 1):
                sandbox = None
                try:
                    started = monotonic()
                    sandbox = await self._create_sandbox(task, phase="verifier")
                    sandbox_start_time_s = monotonic() - started
                    started = monotonic()
                    result = await self._run_verifier(sandbox, task, workspace_tar)
                    verification_time_s = monotonic() - started
                    masked = None
                    break
                except Exception as error:
                    print(
                        f"NL2RepoBench verifier failed for {current_task_id} (attempt {attempt}/{attempts}): "
                        f"{format_exc()}",
                        file=sys.stderr,
                    )
                    reason = f"{type(error).__name__}: {error}"
                    masked = {
                        "reward": 0.0,
                        "mask_sample": True,
                        "failure_kind": error.failure_kind if isinstance(error, NgFailureEvent) else VERIFIER_ERROR,
                        "failure_reason": f"NL2RepoBench verification was inconclusive after {attempt} "
                        f"attempt(s): {reason}",
                    }
                    result = VerifierResult(
                        evaluation_completed=False,
                        reward=0.0,
                        verifier_error=reason,
                        test_case_count=task.test_case_count,
                    )
                finally:
                    if sandbox is not None:
                        await self._stop_sandbox(sandbox, task_id=current_task_id, phase="verifier")
                if attempt < attempts:
                    await asyncio.sleep(self.config.verifier_sandbox_retry_delay_s)

        # test_output is captured in-memory and returned directly, not written under log_dir, so
        # log_dir is a nominal per-session path; clearing is a no-op unless something else wrote
        # into it (e.g. save_workspace_dir, which is a separate directory, unaffected by this).
        if self.config.clear_verifier_logs:
            rmtree(str(log_dir), ignore_errors=True)
            log_dir_str = ""
        else:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_dir_str = str(log_dir)

        clean_reward = _clean_reward_for(current_task_id, result, self.config.clean_exclude_tasks)
        return NL2RepoBenchVerifyResponse.model_validate(
            body.model_dump()
            | result.model_dump()
            | (masked or {})
            | {
                "clean_reward": clean_reward,
                "task_id": current_task_id,
                "sandbox_handle": sandbox_handle,
                "workspace_bytes": workspace_bytes,
                "workspace_sha256": workspace_sha256,
                "workspace_tar": saved_workspace_path
                if saved_workspace_path is not None
                else (workspace_tar.hex() if self.config.include_workspace_in_response else None),
                "log_dir": log_dir_str,
                "workspace_collection_time_s": workspace_collection_time_s,
                "sandbox_start_time_s": sandbox_start_time_s,
                "verification_time_s": verification_time_s,
                "graded": not self.config.trace_only,
            }
        )


if __name__ == "__main__":
    NL2RepoBenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = NL2RepoBenchResourcesServer.run_webserver()  # noqa: F401
