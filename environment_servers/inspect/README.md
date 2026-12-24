# Inspect Environment Server

The `inspect` Environment Server runs unmodified [Inspect AI](https://inspect.aisi.org.uk/) tasks, one sample per episode. Gym owns the episode, the model calls and the run records; Inspect runs the task's dataset code, solver and scorer for that one sample. There is no per-eval code here. This page maps the code; usage, settings and the supported versions are in [`fern/versions/latest/pages/agent-interactions/inspect.mdx`](../../fern/versions/latest/pages/agent-interactions/inspect.mdx).

## Run it

```bash
gym eval run inspect:inspect_evals/bbq \
    +inspect.worker_location=host \
    +inspect.task_args.subsets=Age \
    +inspect.limit=8 \
    +policy_base_url=<OpenAI-compatible endpoint> +policy_api_key=<key> +policy_model_name=<model>
```

`worker_location=host` runs the eval's code on this machine. It is the only location available.

## What it does

1. `gym eval run` starts an Inspect worker with the `prepare` command. The worker runs the pre-run check, loads the task and lists its samples. Gym writes one row per sample: task reference, task arguments, sample id and sample hash. A row names a task file by its file name and a digest of its content, not by its path; the run config's `source_file_path` says where the file is.
2. For each row, `/run` hands the sample to a worker, which stays up between samples so the task loads once. The worker finds the sample by exact id, stops the run if its hash differs from the row's, and calls Inspect's `eval_async` on it. All epochs of the sample run in that one episode.
3. Every model request of a worker goes to this server's relay (`/model/<worker>/<slot>/v1/...`). An Inspect hook in the worker writes the episode into the request's `x-session-id` header. The relay forwards the request to the configured Model Server under that episode's rollout path, so the call is captured with the episode.
4. The worker reports scores, errors and model calls. The server turns them into a result, a masked result or a failure, and `/aggregate_metrics` has Inspect recompute the task's own metrics from the rows.

## Layout

| Path | Holds |
| --- | --- |
| `app.py` | The server: config, the model relay, the outcome rules, metrics. |
| `workers.py` | `WorkerLauncher` (where a worker runs), `HostWorkerLauncher`, `Worker` and `WorkerPool`. |
| `inspect_worker/` | The worker. It runs in its own Python environment and imports only the standard library, `inspect_ai` and this folder. |
| `inspect_worker/precheck.py` | The pre-run check's stops and notices, and the supported `inspect_ai` range. Standard library only. |
| `inspect_worker/task_loading.py` | Loading a task, listing samples, the sample hash, id escaping. |
| `inspect_worker/hooks.py` | The Inspect hooks: session header, routed-provider check, finished samples. |
| `worker-requirements.txt` | What every worker environment holds: the tested `inspect_ai` and an `openai` release its client accepts. |
| `configs/inspect.yaml` | The shipped config. |
| `tests/` | Tests that run real workers against a stub model endpoint (`tests/stub_model_server.py`). |

`nemo_gym.data.tasks.inspect` holds what `gym eval run` needs without importing Inspect: reference parsing, the worker environment, prepare and the run configuration.

## Scoring

- A sample with a failed model call is masked, even if the eval scored it.
- A context-length overflow is not a failed call. The sample is scored as Inspect scores it.
- A sample whose reward scorer returned no value (Inspect's NaN, as when a judge's reply holds no grade) is masked with `failure_kind: inspect:unscored`, not failed.
- `reward_if_unscored` gives such a sample a reward in place of the mask.
- An unscored row has no `reward` key, so Gym's coverage counts it under `unscored` and not under `masked`.
- JSON has no NaN. The row holds null and lists the place in `inspect_unscored`; the server puts NaN back before Inspect reads the samples.
- A sample whose own code raised, or that has no numeric score, fails the episode terminally.
- The reward is the first scorer's value, turned into a number by Inspect's rule. For a scorer that returns several values it is the first one. A sample the first scorer gave no score fails; its reward is not read from the next scorer.
- `reward_scorer` takes `<scorer>` or `<scorer>/<key>`. A sample with no score for it, or a score that is not a number, fails the episode.

## Rows

- A row in `rollouts.jsonl` holds `reward`, every scorer's value (`inspect_scores`), Inspect's record of the sample (`inspect_samples`), each model call (`inspect_model_calls`) and the captured model calls (`ng_trajectory`).
- `inspect_run` records the `inspect_ai` version, the eval package and its version, the worker's Python version, `samples_per_worker` and `load_seed`. The task arguments and the sample hash are the row's `task_args` and `sample_hash`.
- `--only-tasks` and `--exclude-tasks` take comma-separated shell-style patterns and match sample ids. `limit` then counts the samples they keep.

## Metrics

- Inspect computes the task's metrics in a worker, from the loaded task's own metric objects (`eval_results`, the function an `inspect eval` run calls).
- They are not rebuilt from the metric names in a log header. Inspect's registry holds one metric per name, so two evals that each define `precision` resolve to whichever was registered last.
- Unscored rows are passed to Inspect too. It leaves the value out and counts it: `inspect/<task>/<scorer>/unscored_samples`.
- A metric is named `inspect/<task>/<scorer>/<metric>`. When the rows hold several task definitions, `<task>` is each one's taskset without the `inspect:` prefix (for example `inspect_evals/bbq#1a2b3c4d`), so two sets of task arguments or tasks of two packages keep their own metrics. A task with several epoch reducers has `inspect/<task>/<scorer>/<reducer>/<metric>` for each reducer.
- Samples are handed to Inspect in dataset order (task index, then epoch), not in the order rows were written. A metric such as `stderr` is then the same on every run of the same samples.
- The last digit can differ from an `inspect eval` run when the two orders differ, as for a dataset the eval shuffles. Inspect's `recompute_metrics` sums in the log's stored order, which can differ from both.
- Metrics are computed once per repeat and reported as `mean_across_repeats/...` and `std_across_repeats/...`. Repeats are never pooled; each repeat's values are kept in `repeat_level_metrics`.
- A metric that some repeat has no value for is not reported across repeats, as when every sample of a repeat was masked. `inspect/metrics_incomplete` in the aggregate metrics names the metrics left out and the repeats that lack them.
- A metrics step that fails is reported as `inspect/metrics_error` in the aggregate metrics.

## Comparability label

A result lists why in `not_comparable_reasons` (and `inspect/comparability`) when:

- a model role is served by a Model Server through `model_roles`
- the judge Model Server answers with another model than the one the eval names
- `judge_override: true` is set

## Judges

- A judge call with no Model Server configured stops the run.
- A judge named `openai-api/gymjudge/<model id>` in the eval's judge argument is sent Chat Completions requests through `judge_model_server`.
- A judge named `openai/<name>` uses Inspect's OpenAI provider. It picks the Responses API for a name it does not know as a chat model, and may send a second request under another name when the first is refused.
- Tools sent over Chat Completions are not marked `strict` unless `strict_tools` is set. Inspect's default is on; the worker changes it before the task loads.
- `strict_tools` reaches the model under test, role models and a `gymjudge` judge. It does not reach an `openai/<name>` judge or `model_api: responses`, where Inspect never marks tools strict.

## Pre-run check

- Most reasons for a stop or a notice are in `inspect_worker/precheck.py`. The missing-module stop is built in `inspect_worker/__main__.py` and the dataset stops in `inspect_worker/task_loading.py`.
- Besides the stops the user page lists, it stops when `inspect_ai` is below the supported floor and when `worker_location` is not `host`.
- It gives a notice and goes on when the eval names its own judge model, when `inspect_ai` is above the tested range, and when the task is a Harbor task wrapped for Inspect (`gym eval run harbor:<ref>` runs those directly).
- The import check (`inspect_worker/package_scan.py`) reads the eval's own source files that the loaded task uses, imports inside functions included. It stops if a top-level module cannot be found.
- Nothing is imported to find out, and Gym does not guess a package from a module name.
- Imports in a `try` that catches a failed import, and under `if TYPE_CHECKING`, are left out.
- `allow_missing_modules` names a module the check found that the run does not need, such as one only some task arguments reach.

## Worker start-up check

Each worker checks three things before the task loads, because an eval may build a judge while it loads and a client keeps the defaults it was built with.

| Check | Stop if it fails |
| --- | --- |
| Inspect's private `inspect_ai._eval.task.results.eval_results` is there | `metrics_setup_failed` |
| The OpenAI SDK's retry default is changed | `send_once_check_failed` |
| The OpenAI-compatible provider's `strict_tools` default is changed | `strict_tools_setup_failed` |

## Packages

- At prepare, Gym reads the installed distribution's metadata. If it declares an extra named after the task's eval folder, the worker environment is built with `<distribution>[<extra>]`.
- The command prints the extra it installed (`eval_extra_installed`). If the extra cannot be installed, prepare goes on without it and says so (`eval_extra_not_installed`); the import check then names a module that is missing.
- An eval with an extra gets a second worker environment beside the one without it.
- The run config names the environment's Python, so serving workers use the one prepare used. A server started without prepare installs only `worker_packages`.
- List in `worker_packages` what an eval imports and its package does not declare, for example `['inspect-evals','scikit-learn']`.
- A package other than a release of the curated suite (`inspect_evals`) needs `trust_unreviewed_packages`.
- `worker_packages` entries are written to the run config with any credential in an address left out. Give an index or repository credential to the installer through its own configuration.
- A build error never shows the credential of a package address.

## Isolated evals

An eval package can mark an eval as isolated (`isolated: true` in the eval folder's `eval.yaml`). The distribution then ships the eval without its dependencies, and a package of the eval's own, `packages/<eval folder>` in the source repository, declares them.

- At prepare, the worker's `extra` command reads the marker and whether that package is installed: a distribution installed from that folder, or one named `<distribution>-<eval folder>`.
- If it is missing, prepare stops with the `worker_packages` line to add: `git+<source repository>@<tag>#subdirectory=packages/<eval folder>`.
- The repository comes from the distribution's metadata and the tag from `git ls-remote`, so the lookup needs `git` and network access.
- `isolated_package_requirement` returns that line, or the reason there is none: no source repository in the metadata, no tag for the version, or a development or local build.
- The stop prints the whole setting as one shell word in double quotes (`worker_packages_override`), with any credential in existing entries redacted. Without the quotes the shell reads the brackets as a file pattern.
- With `worker_python` set, it prints an install command for that environment instead.
- Nothing is installed automatically, and the line needs `trust_unreviewed_packages`.
- With the line added, the installer takes the suite itself from the same repository at that tag, as the eval's package asks. The version is the same as the release on the package index.
- A package installed from a fork that keeps the original metadata gets a line for the original repository.
- The install can be large: some of these packages need `torch`.
- A worker that fails to read the package gives the notice `eval_package_not_read` and the run goes on.
- `check_isolated_package=false` skips the check. The import check still names a module that is missing.

## Stops

These stop the run:

- a pre-run check stop
- a task that cannot be found, has two samples with the same id, or fails to load in a way that would repeat
- a load failure that may clear (such as a network error), three times in a row
- a worker environment with no `inspect_ai`
- a sample hash mismatch
- a model call that cannot be routed through a Model Server
- a Model Server reply of 401 or 403
- a worker whose start-up check fails

After a stop:

- The episode that met the stop gets HTTP 503, which ends the collector's run.
- Every later `/run`, every episode still waiting for a worker, and every sample whose next model call comes after the stop is answered with a failure at the admission stage.
- That failure costs the row no attempt, so a rerun with `--resume` after the cause is fixed runs it.
- No model call is made after a stop.

## Workers

- A worker is retired, once idle, after `worker_max_samples` samples and after any sample that ended in an error or had a failed model call.
- Workers of one task load it one at a time, on one machine-wide lock per task. `inspect eval` loads a task once in one process, and an eval's loader may rewrite files in the cache folder the workers share. The eval package itself is imported before the lock is taken. A worker's wait for its turn does not count against `worker_start_timeout_seconds`; the wait itself ends after that limit times `max_workers`.
- When the pool is full, an idle worker of another task is stopped to make room.
- A worker holds about 0.3 to 0.6 GB.
- A worker's first sample pays for loading the task, about 4 seconds for one BBQ subset. Later samples do not.
- `samples_per_worker=32` lets one worker run 32 samples at once in a single Inspect eval call (batched mode). Scores are the same either way.
- In batched mode a repeat of a sample goes to another worker, because Inspect runs a sample id once per eval call. With one sample per call a worker runs the same sample again.

A worker stays up between samples.

| Shared by every sample it runs | Per sample |
| --- | --- |
| The loaded task: dataset, solver and scorer objects | The sample's state and store |
| The model objects Inspect builds and memoizes (`get_model`) | Its messages |
| The eval package's module state | Its response cache |
| Downloaded datasets | Its episode |

An eval that keeps state between samples in module globals sees it carry over, as it would in one `inspect eval` run.

## How a model call is tied to its episode

Gym's Model Server files a call under an episode by the rollout prefix in the request path (`/ng-rollout/<capture key>/v1/...`, `nemo_gym/core/correlation.py`). It records an `x-session-id` header but does not act on it, so the relay decides the episode and forwards under that prefix.

- A worker runs many samples, so its relay address does not name an episode. The relay reads the episode from the `x-session-id` header the worker's hook writes.
- A request that names an episode that already ended is filed under that episode, never under the sample running now.
- Every answered request Inspect records on a sample must also be one the relay filed under that sample's episode. A mismatch masks the sample.
- Two kinds of request pass no hook: one the eval's code makes with the OpenAI SDK itself, and the probe Inspect's OpenAI client sends once to a model name it does not know. The worker sets the SDK up to name the running sample's episode on them.
- The server records each one in `inspect_model_calls` (`source` `direct` or `inspect_probe`). A failed direct call masks the sample. A refused probe does not, because Inspect expects endpoints to refuse it.
- A request with no header at all (another HTTP client) is filed under the worker's one running sample.
- In batched mode Gym cannot tell whose such a request is. It is forwarded under no episode and every sample running in that worker is masked (`inspect:model_call_unattributed`).

## Dataset loading and the response cache

- Before a task loads, in prepare and in every worker, Python's and NumPy's random number generators are seeded with `load_seed` (default 0, recorded in every row and in the run config), and string hashing is fixed (`PYTHONHASHSEED=0`).
- An eval that shuffles without a seed when it loads therefore builds the same samples, prompts and ids on every load. In an `inspect eval` run such an eval reshuffles every time.
- The seed fixes how the dataset is built and nothing else. After the task loads, and before each sample, the generators are reseeded from the operating system, so what a solver or scorer draws is independent between samples, workers and repeats.
- The seed does not reach a generator the eval creates itself (`random.Random()`, `numpy.random.default_rng()`), `uuid4`, or Inspect's `shuffle_choices()` without a seed. If a sample still differs from its row, the run stops and the reason names unseeded sample generation.
- Inspect's response cache is private to each episode, so no model call is answered from another episode or another run. A sample that runs alone in its eval call gets a cache folder of its own, removed with it. In batched mode the episode's header is part of each request's cache key.
- Within one sample, an eval that turns the cache on can still get a repeated call answered from it. Such a call is listed in `inspect_model_calls` with `cached: true` and no request id, and the Model Server has no record of it.

## Limits

- An eval where one sample starts a background task that makes model calls for other samples is not supported. Those calls are filed under the sample that started the task; the cross-check catches only the ones Inspect records on another sample.
- In batched mode one in-flight sample cannot be cancelled without a private Inspect API, which this server does not use. A worker with a timed-out or cancelled episode takes no new samples and is stopped once the samples beside it finish.
- The server runs as one process. `num_workers` above 1 is refused, because the relay's episode table lives in memory.
- Inspect's model client uses httpx, which Gym avoids for its own async HTTP. It is kept so that requests are built exactly as Inspect builds them, and its concurrency is bounded: at most 64 samples per worker. The server's own HTTP goes through Gym's aiohttp client.

## Why the worker has its own environment

- Inspect's OpenAI-compatible client requires `openai` 3.4 or later, and Gym pins an earlier release. The worker therefore never runs in Gym's environment.
- `ensure_worker_python` builds one on first use in the user's cache folder (`~/.cache/nemo-gym/inspect-workers`, or `NEMO_GYM_INSPECT_WORKERS_DIR`), never under the folder `gym` is run from. `worker_python` names one you built instead.
- Workers start with an explicit set of environment variables, so no model API key of the Gym process reaches eval code.
- `HF_TOKEN` is the exception: it is passed so a dataset download can authenticate, which means eval code can read it.
- Each worker has a private home folder that starts empty and is removed with it. It holds an empty `.env`, so a `.env` in a folder above it is not loaded by Inspect.
- The worker's Python ignores the folder it was started from and the user site-packages folder.

## Tests

```bash
gym env test +entrypoint=environment_servers/inspect
```

Tests that run Inspect build a worker environment on first use and are skipped when one cannot be built. Set `NEMO_GYM_INSPECT_WORKER_PYTHON` to reuse an environment that already holds `inspect_ai`.
