# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cookbook's recipe contract: every recipe sits in a goal's folder and is indexed, its README follows the recipe
outline, its links resolve, it is run by a test, and its tasks load with a solution."""

import re
from pathlib import Path

import pytest

from nemo_gym.data.tasks.harbor.dockerfile import DockerfileNeedsBuild
from nemo_gym.data.tasks.harbor.errors import HarborTaskError
from nemo_gym.data.tasks.harbor.parameterized import is_template_folder, render_template_folder
from nemo_gym.data.tasks.harbor.task import discover_tasks, is_task_folder, iter_task_folders


COOKBOOK = Path(__file__).resolve().parents[2] / "cookbook"
INDEX = COOKBOOK / "README.md"

# One folder per goal in cookbook/README.md that has recipes; a recipe is a directory in one of them
# (cookbook/<group>/<recipe>/). The first recipe for another goal adds that goal's folder here.
GROUPS = ("create-tasks",)
RECIPES = sorted(path for group in GROUPS for path in (COOKBOOK / group).glob("*/") if path.name != "__pycache__")
MARKDOWN = sorted(COOKBOOK.rglob("*.md"))
SOLUTION_FILES = ("solve.sh", "answer.md")

# The recipe README outline, in order. A README has every required section and may add the optional ones, each in
# its place in this order; cookbook/README.md says what each section holds.
OUTLINE = (
    ("## What it shows", True),
    ("## When to use it", True),
    ("## How it works", False),
    ("## Files", False),
    ("## Run", True),
    ("## Cost and budget", False),
    ("## Check the result", True),
    ("## Adapt it", True),
)

# Inline Markdown links, skipping images, external URLs, and pure in-page anchors.
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")


def _relative_links(markdown: Path) -> list[str]:
    targets = LINK.findall(markdown.read_text())
    return [t.split("#", 1)[0] for t in targets if not re.match(r"[a-z]+://|#|mailto:", t)]


def _holds_tasks(recipe: Path) -> bool:
    """Whether the recipe is a task, a parameterized template, or a dataset of task folders."""
    return is_task_folder(recipe) or is_template_folder(recipe) or bool(iter_task_folders(recipe))


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Each level-2 heading line, outside fenced code blocks, with the body up to the next one."""
    sections, fence = [], None
    for line in markdown.splitlines():
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~"):
            fence = None if fence == marker else fence or marker
        elif fence is None and line.startswith("## "):
            sections.append((line, []))
            continue
        if sections:
            sections[-1][1].append(line)
    return [(heading, "\n".join(body)) for heading, body in sections]


def _outline_problems(markdown: str) -> list[str]:
    """What keeps a recipe README from following OUTLINE: unknown, missing, empty, or out-of-order sections."""
    order = [heading for heading, _ in OUTLINE]
    sections = _sections(markdown)
    headings = [heading for heading, _ in sections]
    problems = [f"unknown section '{h}'" for h in headings if h not in order]
    problems += [f"missing section '{h}'" for h, required in OUTLINE if required and h not in headings]
    known = [h for h in headings if h in order]
    if known != sorted(known, key=order.index):
        problems.append(f"sections out of order: {known}; the outline is {order}")
    problems += [f"empty section '{h}'" for h, body in sections if h in order and not body.strip()]
    return problems


def test_cookbook_has_recipes():
    assert RECIPES, f"no recipes found under {COOKBOOK}"


def test_cookbook_holds_only_goal_folders():
    # A recipe outside a goal's folder, such as cookbook/<name>/, would escape every check here.
    stray = sorted(p.name for p in COOKBOOK.iterdir() if p.is_dir() and p.name not in (*GROUPS, "__pycache__"))
    assert not stray, f"cookbook/ folders that are not a goal's folder {GROUPS}: {stray}; move each recipe into one"


@pytest.mark.parametrize("group", GROUPS)
def test_goal_folder_is_named_in_the_index(group: str):
    assert f"`cookbook/{group}/`" in INDEX.read_text(), f"{INDEX.name} does not say which goal cookbook/{group}/ holds"


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: str(p.relative_to(COOKBOOK)))
def test_recipe_has_a_readme(recipe: Path):
    assert (recipe / "README.md").is_file(), f"{recipe.relative_to(COOKBOOK)} has no README.md"


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: str(p.relative_to(COOKBOOK)))
def test_recipe_is_indexed(recipe: Path):
    linked = {(INDEX.parent / target).resolve() for target in _relative_links(INDEX)}
    assert (recipe / "README.md").resolve() in linked, f"{recipe.relative_to(COOKBOOK)} is missing from {INDEX.name}"


@pytest.mark.parametrize("markdown", MARKDOWN, ids=lambda p: str(p.relative_to(COOKBOOK)))
def test_relative_links_resolve(markdown: Path):
    broken = [t for t in _relative_links(markdown) if t and not (markdown.parent / t).exists()]
    assert not broken, f"{markdown.relative_to(COOKBOOK)} links to missing paths: {broken}"


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: str(p.relative_to(COOKBOOK)))
def test_recipe_tasks_load_with_a_solution(recipe: Path, tmp_path: Path):
    if not _holds_tasks(recipe):
        pytest.skip("recipe has no task folders")
    root = render_template_folder(recipe, tmp_path / recipe.name) if is_template_folder(recipe) else recipe
    try:
        tasks = discover_tasks(root)
    except HarborTaskError as error:
        # A Dockerfile that copies files only loads after its image is built, which needs a container runtime.
        # Check the files a solution needs here; the sandboxed smoke run loads and plays these tasks in full.
        if not isinstance(error.__cause__, DockerfileNeedsBuild):
            raise
        folders = [root] if is_task_folder(root) else iter_task_folders(root)
        missing = [f.name for f in folders if not any((f / "solution" / n).is_file() for n in SOLUTION_FILES)]
    else:
        assert tasks, f"{recipe.relative_to(COOKBOOK)} has no tasks"
        missing = [task.task_id for task in tasks if not task.has_solution]
    assert not missing, f"{recipe.relative_to(COOKBOOK)} tasks without a reference solution: {missing}"


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: str(p.relative_to(COOKBOOK)))
def test_recipe_readme_follows_the_outline(recipe: Path):
    if not (recipe / "README.md").is_file():
        pytest.skip("no README.md; test_recipe_has_a_readme fails")
    problems = _outline_problems((recipe / "README.md").read_text())
    assert not problems, f"{recipe.relative_to(COOKBOOK)} README does not follow the recipe outline: {problems}"


def _readme(*headings: str) -> str:
    return "# Recipe\n\n" + "".join(f"{heading}\n\n- A bullet.\n\n" for heading in headings)


REQUIRED = [heading for heading, required in OUTLINE if required]


def test_outline_accepts_required_and_optional_sections():
    assert _outline_problems(_readme(*REQUIRED)) == []
    assert _outline_problems(_readme(*(heading for heading, _ in OUTLINE))) == []


@pytest.mark.parametrize("missing", REQUIRED)
def test_outline_refuses_a_readme_missing_a_section(missing: str):
    problems = _outline_problems(_readme(*(h for h in REQUIRED if h != missing)))
    assert problems == [f"missing section '{missing}'"]


def test_outline_refuses_sections_out_of_order():
    swapped = [REQUIRED[0], REQUIRED[2], REQUIRED[1], *REQUIRED[3:]]
    assert any(p.startswith("sections out of order") for p in _outline_problems(_readme(*swapped)))


def test_outline_refuses_unknown_and_empty_sections():
    markdown = _readme(*REQUIRED[:-1]) + "## Adapt it\n\n## Next steps\n\n- A bullet.\n"
    assert _outline_problems(markdown) == ["unknown section '## Next steps'", "empty section '## Adapt it'"]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_outline_ignores_headings_in_code_blocks(fence: str):
    # A heading inside a fence neither counts as a section nor ends the section the fence sits in.
    markdown = _readme(*REQUIRED[:-1]) + f"## Adapt it\n\n{fence}markdown\n## Not a section\n{fence}\n"
    assert _outline_problems(markdown) == []


def test_outline_names_a_heading_with_trailing_space_as_unknown():
    problems = _outline_problems(_readme(*REQUIRED).replace("## Run\n", "## Run \n"))
    assert problems == ["unknown section '## Run '", "missing section '## Run'"]


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: str(p.relative_to(COOKBOOK)))
def test_recipe_is_run_by_a_test(recipe: Path):
    # The Cookbook recipes workflow (.github/workflows/cookbook.yml) plays task-folder recipes' solutions and runs
    # every other recipe's test_recipe.py.
    runnable = _holds_tasks(recipe) or (recipe / "test_recipe.py").is_file()
    assert runnable, f"{recipe.relative_to(COOKBOOK)} is not run by any test: add a test_recipe.py"
