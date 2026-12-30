# Inspect Environment Server

The `inspect` Environment Server runs unmodified [Inspect AI](https://inspect.aisi.org.uk/) tasks, one sample per episode. Gym owns the episode, the model calls and the run records; Inspect runs the task's dataset code, solver and scorer for that one sample. There is no per-eval code here. This page maps the code. The `gym eval run inspect:<package>/<task>` command and the usage page are added by the change that adds the CLI entry point.

`worker_location=host` runs the eval's code on this machine. It is the only location available and is a debug setting.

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
| `inspect_worker/precheck.py` | Every reason the pre-run check stops a run or gives a notice, and the supported `inspect_ai` range. Standard library only. |
| `inspect_worker/task_loading.py` | Loading a task, listing samples, the sample hash, id escaping. |
| `inspect_worker/hooks.py` | The Inspect hooks: session header, routed-provider check, finished samples. |
| `worker-requirements.txt` | What every worker environment holds: the tested `inspect_ai` and an `openai` release its client accepts. |
| `configs/inspect.yaml` | The shipped config. |
| `tests/` | Tests that run real workers against a stub model endpoint (`tests/stub_model_server.py`). |

`nemo_gym.data.tasks.inspect` holds what `gym eval run` needs without importing Inspect: reference parsing, the worker environment, prepare and the run configuration.

## Rules the server applies

- A sample with any failed model call is masked, even if the eval scored it. A context-length overflow is not a failed call: it is scored as Inspect scores it.
- A sample its reward scorer returned no value for (Inspect's NaN, as when a judge's reply holds no grade) is masked with `failure_kind: inspect:unscored`, not failed. Its row is still passed to Inspect for the task's metrics: Inspect leaves the value out and counts it, reported as `inspect/<task>/<scorer>/unscored_samples`. JSON has no NaN, so a row holds null there and lists the place in `inspect_unscored`; the server puts NaN back before Inspect reads the samples. `reward_if_unscored` gives such a sample a reward in place of the mask.
- The task's metrics are computed in a worker from the loaded task's own metric objects (`eval_results`, the function a native eval calls), not rebuilt from the names in a log header: Inspect's registry holds one metric per name, so two evals of a package that each define `precision` resolve to whichever was registered last. A metrics step that fails is reported as `inspect/metrics_error` in the aggregate metrics. Before a run, the worker reads the eval's own source files that the loaded task uses (`inspect_worker/package_scan.py`), imports inside functions included, and stops if a top-level module cannot be found. Nothing is imported to find out, and Gym does not guess a package from a module name. Imports in a `try` that catches a failed import, and under `if TYPE_CHECKING`, are left out.
- Samples are handed to Inspect in dataset order (task index, then epoch), not in the order rows were written. A native run computes in dataset order too (`SampleScheduler.run` returns results in plan order). A floating-point sum depends on the order of its terms, so this makes a metric such as `stderr` the same on every run of the same samples; it differs from a native run in the last digit only when the two orders differ, as for a dataset the eval shuffles. Inspect's `recompute_metrics` on a log sums in the log's stored order, which can differ from both.
- The metrics step calls a private Inspect function, `inspect_ai._eval.task.results.eval_results`. Each worker checks at start that it is there, together with the two client defaults Gym changes (the OpenAI SDK's retries and the OpenAI-compatible provider's `strict_tools`), before the task loads: an eval may build a judge while it loads, and a client keeps the defaults it was built with. If any of the three cannot be set up, the run stops with `metrics_setup_failed`, `send_once_check_failed` or `strict_tools_setup_failed`.
- At prepare, Gym reads the installed distribution's metadata; if it declares an extra named after the task's eval folder, the worker environment is built with `<distribution>[<extra>]`. The run config names that environment's Python, so serving workers use the one prepare used. A server started without prepare installs only `worker_packages`. If the extra cannot be installed, prepare goes on with the environment without it and prints why; the import check then names a module that is missing. A build error never shows the credential of a package address.
- Isolated evals. An eval package can mark an eval as isolated (`isolated: true` in the eval folder's `eval.yaml`): the distribution ships the eval without its dependencies, and a package of the eval's own, `packages/<eval folder>` in the source repository, declares them. At prepare the worker's `extra` command reads the marker and whether that package is installed (a distribution installed from that folder, or one named `<distribution>-<eval folder>`). If it is missing, prepare stops with the `worker_packages` line to add: `git+<source repository>@<tag>#subdirectory=packages/<eval folder>`, with the repository from the distribution's metadata and the tag looked up with `git ls-remote`. One function, `isolated_package_requirement`, returns that line, or the reason there is none (no source repository in the metadata, no tag for the version, or a development or local build). The stop prints the whole setting as one shell word in double quotes (`worker_packages_override`), with any credential in the run's existing entries redacted. With `worker_python` set it prints an install command for that environment instead. Nothing is installed automatically, and the line needs `trust_unreviewed_packages`. A worker that fails to read the package gives the notice `eval_package_not_read` and the run goes on; the `extra` call is not made when neither the check nor the extra install is on. `check_isolated_package=false` skips the check.
- Tools sent through Inspect's OpenAI-compatible provider over Chat Completions are not marked `strict` unless `strict_tools` is set. That provider's default is on; the worker changes the default before the task loads, so a judge the eval looks up by name, or builds while loading, is covered too. A judge named `openai/<name>` and `model_api: responses` use paths where Inspect never marks tools strict, so the setting does not reach them.
- An unscored row has no `reward` key, so Gym's coverage counts it under `unscored` and not under `masked`.
- A sample whose own code raised, or that has no numeric score, fails the episode terminally.
- These stop the run: the episode that met the stop gets HTTP 503, which ends the collector's run. Every later `/run`, every episode that was still waiting for a worker, and every sample whose next model call comes after the stop is answered with a failure at the admission stage, which costs the row no attempt, so a rerun after the cause is fixed runs it. No model call is made after a stop. The stops are a pre-run check stop, a task that failed to load three times in a row, a sample hash mismatch, a model call that cannot be routed through a Model Server, a Model Server reply of 401 or 403, and a worker whose start-up check fails.
- In batched mode a repeat of a sample goes to another worker, because Inspect runs a sample id once per eval call. With one sample per call a worker runs the same sample again.
- A worker is retired, once idle, after `worker_max_samples` samples and after any sample that ended in an error or had a failed model call. When the pool is full, an idle worker of another task is stopped to make room.
- Workers of one task load it one at a time, on one machine-wide lock per task. `inspect eval` loads a task once in one process, and an eval's loader may rewrite files in the cache folder the workers share. The eval package itself is imported before the lock is taken. A worker's wait for its turn does not count against `worker_start_timeout_seconds`; the wait itself ends after that limit times `max_workers`.
- Task metrics are computed once per repeat and reported across repeats; repeats are never pooled.
- A result whose judge or model role is not the eval's default lists why in `not_comparable_reasons`.

## How a model call is tied to its episode

Gym's Model Server files a call under an episode by the rollout prefix in the request path (`/ng-rollout/<capture key>/v1/...`, `nemo_gym/core/correlation.py`); it records an `x-session-id` header but does not act on it. The relay therefore decides the episode and forwards under that prefix.

- A worker runs many samples, so its relay address does not name an episode. The relay reads the episode from the `x-session-id` header the worker's hook writes. A request that names an episode that already ended is filed under that episode, never under the sample running now.
- Every answered request Inspect records on a sample must also be one the relay filed under that sample's episode; a mismatch masks the sample.
- A request the eval's code makes with the OpenAI SDK itself, and the probe Inspect's OpenAI client sends once to a model name it does not know, pass no hook. The worker sets the SDK up to name the running sample's episode on them, and the server records each one (`source` `direct` or `inspect_probe` in `inspect_model_calls`). A failed direct call masks the sample; a refused probe does not, because Inspect expects endpoints to refuse it.
- A request with no header at all (another HTTP client) is filed under the worker's one running sample. When several samples share the worker (batched mode) Gym cannot tell whose it is: it is forwarded under no episode and every sample running in that worker is masked (`inspect:model_call_unattributed`).

Limits:

- An eval where one sample starts a background task that makes model calls for other samples is not supported. Those calls are filed under the sample that started the task. The cross-check above catches the ones Inspect records on another sample; the rest are not detected.
- In batched mode one in-flight sample cannot be cancelled without a private Inspect API, which this server does not use. A worker with a timed-out or cancelled episode takes no new samples and is stopped once the samples beside it finish, which ends the abandoned one. With one sample per call the worker is stopped at once.
- The server runs as one process: `num_workers` above 1 is refused, because the relay's episode table lives in memory.
- Inspect's model client uses httpx, which Gym avoids for its own async HTTP because of its connection pooling at high concurrency. The client is kept so that requests are built exactly as native Inspect builds them. Its concurrency is bounded: one sample per process by default, and at most 64 samples per worker in batched mode. All of the server's own HTTP goes through Gym's aiohttp client.
- Before a task is loaded, in prepare and in every worker, Python's and NumPy's random number generators are seeded with `load_seed` (default 0, recorded in every row and in the run config), and string hashing is fixed (`PYTHONHASHSEED=0`). An eval that shuffles without a seed when it loads, or derives sample ids from shuffled text, therefore builds the same samples, prompts and ids on every load. This differs from native Inspect, where such an eval reshuffles on every run. The seed fixes how the dataset is built and nothing else: once the task has loaded, and again before each sample, the generators are reseeded from the operating system, so what a solver or scorer draws at run time is independent between samples, workers and repeats, as in native Inspect. The seed does not reach a generator the eval creates itself (`random.Random()`, `numpy.random.default_rng()`), `uuid4`, or Inspect's `shuffle_choices()` without a seed. If a sample still differs from its row, the run stops and the reason names unseeded sample generation.
- Inspect's response cache is private to each episode: a sample that runs alone in its eval call gets a cache folder of its own, removed with it, and in batched mode the episode's header is part of each request's cache key. So no model call is answered from another episode or another run. Within one sample an eval that turns the cache on can still get a repeated call answered from it, as in native Inspect; such a call is listed in `inspect_model_calls` with `cached: true` and no request id, and the Model Server has no record of it.
- To send a judge Chat Completions requests, name it `openai-api/gymjudge/<model id>` in the eval's judge argument; it goes to `judge_model_server`. A judge the eval names as `openai/<name>` uses Inspect's OpenAI provider, which picks the Responses API for a name it does not know as a chat model and may send a second request under another name when the first is refused.

## What a warm worker shares between samples

On the host a worker stays up, so these are shared by every sample it runs: the loaded task (dataset, solver and scorer objects), the model objects Inspect builds and memoizes (`get_model`), the eval package's module state, and downloaded datasets. These are per sample: the sample's state and store, its messages, its response cache and its episode. An eval that keeps state between samples in module globals would see it carry over, as it would in one native `inspect eval` run. A fresh worker and sandbox per sample is the rule for workers in a sandbox, which this release does not have.

## Why the worker has its own environment

Inspect's OpenAI-compatible client requires `openai` 3.4 or later, and Gym pins an earlier release. The worker therefore never runs in Gym's environment. `ensure_worker_python` builds one on first use in the user's cache folder (`~/.cache/nemo-gym/inspect-workers`, or `NEMO_GYM_INSPECT_WORKERS_DIR`), never under the folder `gym` is run from, or `worker_python` names one you built. Workers start with an explicit set of environment variables, so no model API key of the Gym process reaches eval code. `HF_TOKEN` is the exception: it is passed so a dataset download can authenticate, which means eval code can read it. Each worker has a private home folder that starts empty and is removed with it. The folder holds an empty `.env`, so a `.env` in a folder above it is not loaded by Inspect, and the worker's Python ignores the folder it was started from and the user site-packages folder.

## Tests

```bash
gym env test +entrypoint=environment_servers/inspect
```

Tests that run Inspect build a worker environment on first use and are skipped when one cannot be built. Set `NEMO_GYM_INSPECT_WORKER_PYTHON` to reuse an environment that already holds `inspect_ai`.
