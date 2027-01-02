# NeMo Gym Cookbook

Small, runnable recipes for common jobs with NeMo Gym. Every recipe here is tested in CI and ships in the `nemo-gym` package.

## Start here

[Hello World](create-tasks/hello_world/README.md): write your first task, run an agent on it, and see its score. It ends with links to the next step for each goal below.

## Recipes by goal

### Create tasks and verifiers

Recipes live in `cookbook/create-tasks/`.

- [Hello World](create-tasks/hello_world/README.md): write your first task, run an agent on it, and see its score.
- [Dataset](create-tasks/dataset/README.md): run several different tasks together.
- [Parameterized Tasks](create-tasks/parameterized_tasks/README.md): make many versions of one task that differ only in their inputs.
- [Python Verifier](create-tasks/python_verifier/README.md): check the agent's work with Python.
- [Shared Verifier](create-tasks/shared_verifier/README.md): use the same checks in many tasks.
- [MCP Tool](create-tasks/mcp_tool/README.md): give the agent a tool it needs for the task.

### Run an evaluation

No recipes yet.

### Analyze failures and compare results

No recipes yet.

### Optimize an agent

No recipes yet.

### Train a model

No recipes yet.

## Add a recipe

- Copy the closest recipe to `cookbook/<group>/<name>/`, where `<group>` is the folder of its goal above, and list it under that goal.
- The first recipe for a goal adds that goal's folder: a verb phrase such as `create-tasks`. Name the folder under the goal above and add it to `GROUPS` in `tests/unit_tests/test_cookbook.py`.
- Write its README as short bullets, with these sections in this order:
  - `## What it shows`: what the recipe does and what it produces.
  - `## When to use it`: the job it fits, and the alternative to use instead when it does not, such as another recipe, an existing benchmark, or training when you can change the model's weights.
  - `## How it works` (optional): the idea behind it, in a few bullets.
  - `## Files` (optional): what each file holds.
  - `## Run`: the exact commands, with every flag spelled out.
  - `## Cost and budget` (optional): model calls, time, and spend for one run.
  - `## Check the result`: the output a successful run prints or writes, and where to find it.
  - `## Adapt it`: what to change to make it yours, and how to check the change.
- A recipe that is not a task folder or dataset needs a `test_recipe.py` beside its README; the Cookbook recipes workflow runs it.
- Run `pytest tests/unit_tests/test_cookbook.py`, which checks what every recipe needs, including this outline and the group folders.
