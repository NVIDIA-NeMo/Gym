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
- A recipe that is not a task folder or dataset needs a `test_recipe.py` beside its README; see [Test a recipe](#test-a-recipe).
- Run `pytest tests/unit_tests/test_cookbook.py`, which checks what every recipe needs, including this outline and the group folders.

## Test a recipe

A recipe needs no CI of its own. The Cookbook recipes workflow (`.github/workflows/cookbook.yml`) finds every recipe and runs it on a pull request that changes the cookbook or the code recipes run on, and once a night on `main`.

- A task folder or dataset needs nothing more: the workflow plays its reference solutions with `gym dataset validate <recipe> --sandbox docker`, and each must score 1.
- Any other recipe is run by its `test_recipe.py`, which the workflow runs with `pytest` from the repository root.
- Write `test_recipe.py` to run the commands in the README's `## Run` section and assert the result `## Check the result` shows: an exit code, a file, or a metric.

  ```python
  import subprocess
  from pathlib import Path

  RECIPE = Path(__file__).parent


  def test_recipe(tmp_path: Path) -> None:
      result = subprocess.run(
          ["bash", str(RECIPE / "run.sh"), str(tmp_path)], capture_output=True, text=True, timeout=120
      )
      assert result.returncode == 0, result.stderr
      assert (tmp_path / "metrics.json").is_file()
  ```

- The workflow runs on a CPU runner with Docker, so the test must pass there.
- A recipe that calls a hosted model reads `NVIDIA_INFERENCE_KEY` and `NVIDIA_INFERENCE_URL`. Only the nightly run sets them; a pull request run has neither, so skip the test when the key is unset. Use `pytestmark`, as below: a file that skips at import time collects no tests, and the workflow counts that as a failure:

  ```python
  import os

  import pytest

  pytestmark = pytest.mark.skipif(not os.environ.get("NVIDIA_INFERENCE_KEY"), reason="needs a hosted-model key")
  ```

- Keep it short: each recipe test has a 5-minute limit, all recipe tests share a 10-minute limit, and all task recipes a 30-minute limit.
- Before you push, run what the workflow runs: `pytest cookbook/<group>/<name>/test_recipe.py`, or `gym dataset validate cookbook/<group>/<name> --sandbox docker` for a task folder.
- The cookbook checks do not block a merge, and their names say so: `Detect cookbook changes (non-blocking)`, `Validate recipe solutions (non-blocking)`, and `Cookbook gate (non-blocking)`, which sums up the other two.
- A failed nightly or manual run on `main` or a release branch notifies the Gym alerts channel; a pull request shows its own failed check.
