#!/usr/bin/env python3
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
"""List open NVIDIA-NeMo/Gym pull requests whose diff adds a `legacy_agent:` environment server.

Usage: scan_legacy_agent.py [--json out.json]     (read-only; needs an authenticated `gh`)

For each hit it prints the PR number, author, draft state, whether a comment already names
`single_agent_turn_legacy`, the last update, and the files that add the relay. Use the update date to separate
active PRs from stale ones before choosing which to flag.
"""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ADDED = re.compile(r"^\+\s*legacy_agent:\s*$", re.MULTILINE)
CONFIG_DIRS = ("benchmarks/", "resources_servers/", "responses_api_agents/", "environments/", "environment_servers/")
REPO = "NVIDIA-NeMo/Gym"


def run(cmd: list[str]) -> str:
    out = subprocess.run(cmd, capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else ""


def scan(pr: dict) -> dict | None:
    files: list[str] = []
    current = None
    for line in run(["gh", "pr", "diff", str(pr["number"]), "--repo", REPO]).splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
        elif current and ADDED.match(line) and current not in files:
            files.append(current)
    if not files:
        return None
    comments = "".join(
        run(["gh", "api", f"repos/{REPO}/{kind}/{pr['number']}/{sub}?per_page=100", "--jq", ".[].body"])
        for kind, sub in (("issues", "comments"), ("pulls", "comments"), ("pulls", "reviews"))
    )
    return {
        "number": pr["number"],
        "author": pr["author"]["login"],
        "draft": pr["isDraft"],
        "flagged": "single_agent_turn_legacy" in comments,
        "updated": pr["updatedAt"][:10],
        "title": pr["title"][:80],
        "files": files,
    }


def list_open_prs() -> list[dict]:
    """List open PRs with their files. GitHub's GraphQL API can answer 502 for a large page, so step down."""
    fields = "number,title,author,isDraft,files,updatedAt"
    for limit in (1000, 600, 300):
        out = subprocess.run(
            ["gh", "pr", "list", "--repo", REPO, "--state", "open", "--limit", str(limit), "--json", fields],
            capture_output=True,
            text=True,
        )
        if out.returncode == 0:
            prs = json.loads(out.stdout or "[]")
            if len(prs) == limit:
                print(f"warning: listed only the {limit} most recent open PRs; older ones were not scanned")
            return prs
        print(f"gh pr list --limit {limit} failed: {out.stderr.strip()[:200]}", file=sys.stderr)
    raise SystemExit("Could not list open PRs; nothing was scanned.")


def main(json_out: str | None) -> None:
    prs = list_open_prs()
    candidates = [
        p
        for p in prs
        if any(
            f["path"].endswith((".yaml", ".yml")) and f["path"].startswith(CONFIG_DIRS) for f in p.get("files") or []
        )
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        hits = sorted((h for h in pool.map(scan, candidates) if h), key=lambda h: h["number"])
    print(f"scanned {len(prs)} open PRs ({len(candidates)} touch configs); {len(hits)} add legacy_agent")
    for h in hits:
        print(
            f"#{h['number']} {h['author']}{' [draft]' if h['draft'] else ''} flagged={h['flagged']} "
            f"updated={h['updated']} | {h['title']}"
        )
        for f in h["files"]:
            print(f"      {f}")
    if json_out:
        Path(json_out).write_text(json.dumps(hits, indent=1))


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv):
        raise SystemExit(__doc__)
    main(sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None)
