# Description

Resources server for window-level NOOA RL on Kaggle-style tasks. It is the trusted side of the
episode: it stages each task's public data, makes the episode workspace, and hashes and grades the
episode's `submission/submission.csv` outside the agent's sandbox. Only this server reads the
hidden answers. Grades go to the agent server (`responses_api_agents/nooa_agent` with
`window_rl: true`), which turns them into window rewards and never shows them to the policy.

Routes:

- `/seed_session` (row field `task_id`): stages the task once and returns the episode workspace
  `<workspace_root>/episodes/<session>/` (`code/`, `submission/`, `logs/`, `data` -> staged data).
- `/submission_hash`: sha256 of the session's `submission.csv`, or `null` without a regular file.
- `/grade_submission`: copies the file out without following links and grades the copy.

# Task bank

Each task id is a directory name (`task_data.py`: letters, digits, `.`, `_`, `-`; no leading dot).

| Config key | Layout | Read by |
| --- | --- | --- |
| `public_root` | `<public_root>/<task_id>/`: the public files and the sample submission | sandbox (staged copy) |
| `descriptions_root` | `<descriptions_root>/<task_id>.md`: the task text | sandbox (staged copy) |
| `private_root` | `<private_root>/<task_id>/answers.csv`, `meta.json`, the anchors file | this server only |
| `stage_root` | staged public data, built once per task (hard links, else copies) | sandbox, read-only |
| `workspace_root` | one workspace per episode | sandbox, its own only |

`meta.json` holds `id_column`, `targets` (list), `metric`, `is_max` and `sample_file`. The anchors
file (`anchors_file`, default `anchors.json`) holds `z_triv` (a trivial submission's signed score)
and `z_ref` (a reference score above it). A file scores `q = (z - z_triv) / (z_ref - z_triv)`,
with `z` the metric signed so that higher is better. A file without credit (unreadable, wrong
columns or ids, constant or non-finite predictions, too large) gets `no_credit`; a broken task
gets `infra_error`. Keep `private_root` out of every path the sandbox can see; the server returns
it in `hide_paths` so the agent masks it.

# Example usage

Build the dataset from a file with one task id per line:

```bash
python resources_servers/kaggle_nooa_rl/make_dataset.py tasks.txt data/kaggle_nooa_rl.jsonl
```

`configs/kaggle_nooa_rl.yaml` holds this server and the window-RL agent. Fill every `???` (the
task-bank roots, `episode_registry_dir` and the NOOA interpreter `nooa.sandbox.python`), then
start the servers with a policy model:

```bash
gym env start --config resources_servers/kaggle_nooa_rl/configs/kaggle_nooa_rl.yaml \
    --config <model_config.yaml>
```

A training framework then polls the agent's `/run` for one window at a time; see the `nooa_agent`
README ("Window-level RL").

# Tests

```bash
cd resources_servers/kaggle_nooa_rl && uv sync --locked && .venv/bin/pytest tests
```

# Licensing information

Code: Apache 2.0. Data: none is included; each task bank keeps its own license.

Dependencies
- nemo_gym: Apache 2.0
- numpy, pandas, scikit-learn: BSD-3-Clause
