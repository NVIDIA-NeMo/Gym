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

import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
BOT = "@svcnvidia-nemo-ci"
TEAM_PREFIX = "@nvidia-nemo/"
PROTECTED_PATTERNS = {".github/", ".gitlab/", "/docker/", "/pyproject.toml", "/uv.lock"}
COMMENT_START = re.compile(r"(?:^|\s)#")
CODEOWNERS_TEXT = (REPO_ROOT / ".github" / "CODEOWNERS").read_text()


def active_rules(text: str) -> dict[str, list[str]]:
    """Map each active (uncommented) CODEOWNERS pattern to its owners.

    A comment starts at a ``#`` that opens the line or follows whitespace, so the advisory ``# suggest:``
    entries and inline comments are dropped wherever they sit. A repeated pattern keeps its last owners, as
    GitHub applies the last matching line.
    """
    rules: dict[str, list[str]] = {}
    for raw in text.splitlines():
        line = COMMENT_START.split(raw, maxsplit=1)[0].strip()
        if line:
            pattern, *owners = line.split()
            rules[pattern] = owners
    return rules


RULES = active_rules(CODEOWNERS_TEXT)


def _owners(rules: dict[str, list[str]], pattern: str) -> set[str]:
    return {owner.lower() for owner in rules[pattern]}


def check_protected(rules: dict[str, list[str]], pattern: str) -> None:
    assert pattern in rules, f"protected pattern {pattern} is no longer an active CODEOWNERS rule"
    assert rules[pattern], f"protected pattern {pattern} has no owner"
    assert BOT.lower() not in _owners(rules, pattern), f"{BOT} must not be listed on protected pattern {pattern}"
    assert all(owner.startswith(TEAM_PREFIX) for owner in rules[pattern]), f"{pattern} must be owned by teams only"


def check_bot_listed(rules: dict[str, list[str]], pattern: str) -> None:
    assert BOT.lower() in _owners(rules, pattern), f"{pattern} must list {BOT} so its approval can satisfy the owners"


def check_not_nested_under_protected(rules: dict[str, list[str]]) -> None:
    roots = {protected.strip("/") for protected in PROTECTED_PATTERNS}
    nested = sorted(
        pattern
        for pattern in set(rules) - PROTECTED_PATTERNS
        if any(pattern.strip("/") == root or pattern.strip("/").startswith(f"{root}/") for root in roots)
    )
    assert not nested, f"{nested} nest under a protected path, so the protected rules cannot cover them"


def test_parser_drops_comments_and_keeps_active_rules_below_the_suggested_heading() -> None:
    text = (
        "# note\n/a/ @org/team @bot # inline\n\n# ── Suggested (advisory)\n"
        "# suggest: /s/ @org/advisory\n/b/ @org/other\n/a/ @org/last\n/odd\\#name/ @org/hash\n"
    )
    assert active_rules(text) == {"/a/": ["@org/last"], "/b/": ["@org/other"], "/odd\\#name/": ["@org/hash"]}


def test_some_active_rule_is_not_protected() -> None:
    assert set(RULES) - PROTECTED_PATTERNS, "every active rule is protected, so the bot checks below check nothing"


@pytest.mark.parametrize("pattern", sorted(PROTECTED_PATTERNS))
def test_protected_path_is_owned_by_teams_and_not_by_the_bot_by_name(pattern: str) -> None:
    check_protected(RULES, pattern)


@pytest.mark.parametrize("pattern", sorted(set(RULES) - PROTECTED_PATTERNS))
def test_every_other_active_rule_includes_the_bot(pattern: str) -> None:
    check_bot_listed(RULES, pattern)


def test_no_active_rule_nests_under_a_protected_path() -> None:
    check_not_nested_under_protected(RULES)


@pytest.mark.parametrize(
    ("appended", "pattern", "check"),
    [
        (".github/ @svcnvidia-nemo-ci", ".github/", check_protected),
        (".github/ @someone", ".github/", check_protected),
        ("/new-enforced/ @nvidia-nemo/gym_maintainers", "/new-enforced/", check_bot_listed),
    ],
    ids=["bot-on-protected", "person-on-protected", "enforced-rule-without-bot"],
)
def test_a_rule_appended_below_the_suggested_heading_is_rejected(appended: str, pattern: str, check) -> None:
    rules = active_rules(f"{CODEOWNERS_TEXT}\n{appended}\n")
    with pytest.raises(AssertionError):
        check(rules, pattern)


def test_a_rule_nested_under_a_protected_path_is_rejected() -> None:
    rules = active_rules(f"{CODEOWNERS_TEXT}\n/.github/workflows/ @nvidia-nemo/gym_maintainers {BOT}\n")
    with pytest.raises(AssertionError):
        check_not_nested_under_protected(rules)
