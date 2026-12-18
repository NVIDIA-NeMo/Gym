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
"""A catalog name names what its entry measures, never the harness that runs it.

A config that only changes the harness is a run preset of its catalog entry and has no manifest, so no catalog name
ends in a harness's name.
"""

import subprocess
from pathlib import Path

import pytest

from nemo_gym.environment.registry import discover_environment_catalog


REPO_ROOT = Path(__file__).resolve().parents[2]

HARNESS_PAIRING_RULE = (
    "A harness pairing is a run preset, a config beside the entry's config, with no manifest of its own. Add a "
    "manifest only when the config changes tasks, scoring, tools or limits, and name it after what it measures, not "
    "the harness."
)


def _agent_server_folders() -> set[str]:
    # Tracked files only: a checkout can keep an untracked folder under a name a rename moved away from.
    tracked = subprocess.run(
        ["git", "ls-files", "--", "responses_api_agents/"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return {Path(path).parts[1] for path in tracked if len(Path(path).parts) > 2}


# The name of every harness: each Agent Server folder `<name>_agent` or `<name>_sandboxed_agent` gives one, and the
# set below adds the harnesses that no Agent Server folder spells out that way.
HARNESS_NAMES = frozenset(
    folder.removesuffix("_agent").removesuffix("_sandboxed")
    for folder in _agent_server_folders()
    if folder.endswith("_agent")
) | {
    "deepagents",  # LangChain DeepAgents, in `langchain_deepagents_agent`
}

# Entries whose name ends in a harness name but whose config changes what is measured, and why. This list only
# shrinks: an entry that no longer ends in a harness name fails the check.
NAMED_AFTER_A_HARNESS = {
    "openthoughts_tblite/terminus_2": (
        "Gym's Terminus-2 on the Terminal Bench 2.1 resources server with one 3600 s limit for every task, so its "
        "scores are not comparable with `openthoughts_tblite`, Harbor's Terminus-2 with each task's own limits"
    ),
    "skillsbench/harbor": (
        "OpenHands in a whole Harbor job, which loads skills into its `invoke_skill` tool, so its scores are not "
        "comparable with the SkillsBench entries that the `harbor` environment server runs"
    ),
}


def harness_named(catalog_name: str) -> str | None:
    """The harness whose name ``catalog_name`` ends in, or None when it ends in none.

    Only a segment below the top level counts: a top-level name is the benchmark's own, and several benchmarks name
    their own Agent Server after themselves (`browsecomp_agent`). A legacy relay's ``_legacy_agent`` suffix still
    names its harness.
    """
    parent, _, last = catalog_name.rpartition("/")
    harness = last.removesuffix("_legacy_agent")
    return harness if parent and harness in HARNESS_NAMES else None


@pytest.fixture(scope="module")
def manifests() -> dict[str, Path]:
    """The manifest of every catalog entry, by catalog name."""
    return {
        entry.name: Path(entry.manifest_path)
        for entry in discover_environment_catalog()
        if entry.manifest_path is not None
    }


def test_no_catalog_name_ends_in_a_harness_name(manifests: dict[str, Path]) -> None:
    problems = [
        f"`{name}` ({path.resolve().relative_to(REPO_ROOT)}) ends in the harness name `{harness}`. "
        + HARNESS_PAIRING_RULE
        for name, path in sorted(manifests.items())
        if (harness := harness_named(name)) is not None and name not in NAMED_AFTER_A_HARNESS
    ]
    assert problems == [], "\n".join(problems)


def test_every_entry_named_after_a_harness_is_still_one(manifests: dict[str, Path]) -> None:
    stale = sorted(name for name in NAMED_AFTER_A_HARNESS if name not in manifests or harness_named(name) is None)
    assert stale == [], f"Remove these from NAMED_AFTER_A_HARNESS: {stale}"


def test_harness_names_include_the_harnesses_catalog_names_used() -> None:
    assert {"codex", "miniswe", "openclaw", "opencode", "terminus_2"} <= HARNESS_NAMES


@pytest.mark.parametrize(
    ("catalog_name", "harness"),
    [
        # Entries main added with their harness in the name; each is now a run preset of its taskset's entry.
        ("nl2repobench/opencode", "opencode"),
        ("swebench/multimodal_test/opencode", "opencode"),
        ("terminal_bench_4/openclaw", "openclaw"),
        ("swebench/verified/opencode_legacy_agent", "opencode"),
        # The names that replaced them.
        ("nl2repobench", None),
        ("swebench/multimodal_test", None),
        ("terminal_bench_4", None),
        # A last segment that names what the entry measures.
        ("hle/code_execution", None),
        ("bird_interact/full/a_interact", None),
        # A top-level name is the benchmark's own, even where its Agent Server is named after it.
        ("browsecomp", None),
    ],
)
def test_a_catalog_name_ending_in_a_harness_name_is_found(catalog_name: str, harness: str | None) -> None:
    assert harness_named(catalog_name) == harness
