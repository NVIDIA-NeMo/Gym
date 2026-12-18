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
"""Reject history that carries the ``.lineage`` marker on its way to GitHub.

Some branches carry a ``.lineage`` file at the repository root. No commit whose history contains it may be pushed to
github.com or merged here, even after the file is deleted again. The hook checks the history of:

* the pushed revision, on ``pre-push`` to a github.com remote;
* ``HEAD``, in GitHub Actions.

Anywhere else, such as a local commit or a push to another remote, it passes.
"""

import os
import subprocess
import sys
from collections.abc import Mapping


MARKER = ".lineage"
PUBLIC_HOST = "github.com"


def _git(*args: str) -> str:
    """Stdout of ``git args``, stripped."""
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def revision_to_check(environ: Mapping[str, str]) -> str | None:
    """The revision whose history must be free of the marker, or ``None`` when its destination isn't GitHub."""
    remote_url = environ.get("PRE_COMMIT_REMOTE_URL", "")
    if remote_url:
        return environ.get("PRE_COMMIT_TO_REF") or "HEAD" if PUBLIC_HOST in remote_url else None
    return "HEAD" if environ.get("GITHUB_ACTIONS") == "true" else None


def marker_commits(revision: str) -> list[str]:
    """Every commit in the history of ``revision`` that adds, changes or deletes the marker."""
    return _git("rev-list", "--full-history", revision, "--", MARKER).splitlines()


def main(environ: Mapping[str, str]) -> int:
    """Check the history bound for GitHub; return the process exit code."""
    revision = revision_to_check(environ)
    if revision is None:
        return 0
    if _git("rev-parse", "--is-shallow-repository") == "true":
        print(f"[{MARKER}] ERROR: shallow clone; fetch the full history (git fetch --unshallow).", file=sys.stderr)
        return 1
    commits = marker_commits(revision)
    if not commits:
        return 0
    print(
        f"[{MARKER}] ERROR: the history of {revision} contains {MARKER}; it can't go to {PUBLIC_HOST}.",
        file=sys.stderr,
    )
    for commit in commits:
        print(f"  - {_git('log', '-1', '--format=%h %s', commit)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(os.environ))
