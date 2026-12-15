# Kaggle NOOA RL

Kaggle-style machine learning tasks. For each episode the resources server starts a task sandbox, uploads the task's
public data into it and lends it to the agent. The agent trains models and writes `submission/submission.csv`. The
server copies that file out and grades it against the task's hidden answers, which never enter a sandbox.

## Task bank

A dataset row only names a task (`task_id`, see [task_data.py](task_data.py): letters, digits, `.`, `_`, `-`, no
leading dot). The task itself lives in a task bank on the resources server's host:

| Config key | Layout | Read by |
| --- | --- | --- |
| `public_root` | `<public_root>/<task_id>/`: the public files and the sample submission | uploaded to the sandbox |
| `descriptions_root` | `<descriptions_root>/<task_id>.md`: the task text | uploaded to the sandbox |
| `private_root` | `<private_root>/<task_id>/`: `answers.csv`, `meta.json` and the anchors file | this server only |

`meta.json` holds `id_column`, `targets` (a list), `metric`, `is_max` and `sample_file`. The anchors file
(`anchors_file`, default `anchors.json`) holds `z_triv` (the signed score of a trivial submission) and `z_ref` (a
reference score above it). Keep `private_root` out of every public folder.

Build the dataset from a file with one task id per line:

```bash
python resources_servers/kaggle_nooa_rl/make_dataset.py tasks.txt data/kaggle_nooa_rl.jsonl
```

## Episode

The server follows the resources session contract of the `single_agent_turn` Environment Server:

- `/seed_session` checks the task, starts a sandbox from `sandbox_provider` and `sandbox_config`, uploads
  `<workdir>/data/` (the public files, `description.md`, and `sample_submission.csv` when the sample has another
  name), creates the writable `<workdir>/submission/`, and returns the sandbox as `sandbox_access` with an
  `observation` that tells the agent where the files are. A repeated seed returns the same sandbox. The `local`
  provider is refused: it runs the agent on this host, where it could read `private_root`.
- `/verify` grades the episode's final `submission/submission.csv` (one result per episode), then stops the sandbox.
- `/close_session` stops the sandbox if it still runs and fences the session id. It needs no cookie.

Two more routes read the session's current file during the episode, for a caller that rewards intermediate
submissions. They take the session cookie, and their results must never be shown to the agent:

- `/submission_hash`: the sha256 of `submission.csv`, or `null` without a regular file.
- `/grade_submission`: the grade of the current file (`status`, `q`, `reason`, `hash`, `content`).

`sandbox_network_access: model_only` (the default) lets the sandbox reach only `sandbox_model_server`, so the
agent cannot look answers up. With it the NOOA agent needs an offline runtime bundle (`runtime_wheelhouse`).

## Grading

The server copies at most the task's byte limit (4 times `answers.csv` or 32 bytes per answer cell, plus 10 MB) out
of the sandbox, so a huge or growing file is never read whole, and grades the copy. A symlink, FIFO or other
non-regular file counts as no file.

A readable file with the right columns and ids gets `credit` with `q = (z - z_triv) / (z_ref - z_triv)`, where `z`
is the metric signed so that higher is better. A file that is missing, unreadable, too large, constant, or has
wrong columns or ids gets `no_credit`. The reward is `-0.2` without credit and `-0.2 + max(0, min(q, 3) - 0.05)`
with credit, so it lies in `[-0.2, 2.75]`. A broken task or sandbox (`infra_error`) gives a masked sample
(`mask_sample: true`, `failure_kind: verifier_error`); a session the server no longer holds gives a masked
`session_lost` sample. [metrics.py](metrics.py) holds the per-competition metrics. Offline reverification is
unsupported.

## Running

[configs/kaggle_nooa_rl.yaml](configs/kaggle_nooa_rl.yaml) pairs this server with the NOOA agent (sandboxed, in the
lent sandbox) through `single_agent_turn`. [environments/kaggle_nooa_rl/config.yaml](../../environments/kaggle_nooa_rl/config.yaml)
adds a vLLM policy model and the OpenSandbox provider, and reads the deployment values from environment variables:

```bash
export KAGGLE_NOOA_RL_PUBLIC_ROOT=<task_bank_root>/public
export KAGGLE_NOOA_RL_DESCRIPTIONS_ROOT=<task_bank_root>/descriptions
export KAGGLE_NOOA_RL_PRIVATE_ROOT=<task_bank_root>/private
export KAGGLE_NOOA_RL_IMAGE=<task_image>
export KAGGLE_NOOA_RL_RUNTIME_WHEELHOUSE=<nooa_runtime_bundle>
gym env start --environment kaggle_nooa_rl
```

Set the NOOA policy model settings for the model under test (see the
[NOOA agent README](../../responses_api_agents/nooa_agent/README.md#policy-model-settings)).

A trusted grader that runs elsewhere, such as a container that alone mounts `private_root`, needs an `external: true`
server entry; that depends on NVIDIA-NeMo/Gym#7111.

## Tests

```bash
gym env test --resources-server kaggle_nooa_rl
gym env validate kaggle_nooa_rl
```

The tests use small synthetic tasks and a sandbox backed by a host folder. Live model rollouts are not part of them.

## Licensing information

Code: Apache 2.0. Data: none is included; each task bank keeps its own license.

Dependencies
- nemo_gym: Apache 2.0
- numpy, pandas, scikit-learn: BSD-3-Clause
