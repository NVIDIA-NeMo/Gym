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
"""The automation bot is listed on enforced CODEOWNERS lines, but never by name on protected paths."""

from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
BOT = "@svcnvidia-nemo-ci"
PROTECTED_PATTERNS = {".github/", ".gitlab/", "/docker/", "/pyproject.toml", "/uv.lock"}


SUGGESTED_HEADER = "# ── Suggested"
TEAM_PREFIX = "@nvidia-nemo/"


def enforced_rules(text: str) -> dict[str, list[str]]:
    """Map each enforced CODEOWNERS pattern to its owners.

    Parsing stops at the advisory Suggested section and drops inline comments. A repeated pattern
    keeps its last owners, as GitHub applies the last matching line.
    """
    rules: dict[str, list[str]] = {}
    for raw in text.splitlines():
        if raw.startswith(SUGGESTED_HEADER):
            break
        line = raw.split("#", 1)[0].strip()
        if line:
            pattern, *owners = line.split()
            rules[pattern] = owners
    return rules


RULES = enforced_rules((REPO_ROOT / ".github" / "CODEOWNERS").read_text())


def _lower(owners: list[str]) -> set[str]:
    return {owner.lower() for owner in owners}


def test_parser_skips_comments_and_the_suggested_section() -> None:
    text = "# note\n/a/ @org/team @bot # inline\n\n# ── Suggested (advisory)\n/b/ @org/other\n"
    assert enforced_rules(text) == {"/a/": ["@org/team", "@bot"]}


def test_some_enforced_rule_is_not_protected() -> None:
    assert set(RULES) - PROTECTED_PATTERNS, "no non-protected enforced rule: the bot tests below would pass vacuously"


@pytest.mark.parametrize("pattern", sorted(PROTECTED_PATTERNS))
def test_protected_path_is_owned_by_teams_and_not_by_the_bot_by_name(pattern: str) -> None:
    assert pattern in RULES, f"protected pattern {pattern} is no longer an enforced CODEOWNERS rule"
    owners = RULES[pattern]
    assert owners, f"protected pattern {pattern} has no owner"
    assert BOT.lower() not in _lower(owners), f"{BOT} must not be listed on protected pattern {pattern}"
    assert all(owner.startswith(TEAM_PREFIX) for owner in owners), f"{pattern} must be owned by teams only"


@pytest.mark.parametrize("pattern", sorted(set(RULES) - PROTECTED_PATTERNS))
def test_every_other_enforced_rule_includes_the_bot(pattern: str) -> None:
    assert BOT.lower() in _lower(RULES[pattern]), (
        f"{pattern} must list {BOT} so its approval can satisfy the owning teams"
    )
