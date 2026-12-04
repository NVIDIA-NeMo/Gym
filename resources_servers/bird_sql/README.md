# BIRD SQL Resource Server

Execution-based text-to-SQL verification on the BIRD dev split.

Binary reward: `1.0` if the predicted SQL produces the same result set as the
ground-truth query on the per-`db_id` SQLite database, `0.0` otherwise. No LLM
judge. Both queries run in a verifier sandbox, never on the resources server (see
[Verifier sandbox](#verifier-sandbox)).

## Dataset

- **1534 tasks** across 11 SQLite databases from the BIRD dev split
- Each task has a `difficulty` label: `simple`, `moderate`, or `challenging`

## Database download

SQLite databases are downloaded automatically on first server startup:

```
https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
```

They are cached at `resources_servers/bird_sql/.bird_sql/dev_20240627/dev_databases/`
and re-used on subsequent runs.

To trigger the download manually:

```python
from resources_servers.bird_sql.setup_bird_sql import ensure_bird_sql
ensure_bird_sql()
```

## Verifier sandbox

With the default SQLite dialect, the gold query and then the model's query run in a verifier sandbox. The sandbox
runs `sandbox_runner.py` with an uploaded copy of `eval_utils.py`, so a query is executed, timed out and compared by
the same code as before; this server only reads the verdict. The database is opened read-only, so a query that writes
(`DROP TABLE`, `DELETE`) fails as the model's error instead of changing the database later grades read; before, such
a query also matched a question whose gold result is empty.

- **Where it runs.** bird_sql declares a separate verifier (`verifier_mode: separate`). In the shipped pairing
  (`bird_sql_environment_server`), Simple Agent only calls the model. Just before grading, the Environment Server
  starts one group with no network from its `verifier_sandbox` block, with the image and working directory bird_sql
  declares (`sandbox_config.image` and `sandbox_config.work_dir`), and lends it to `/verify`, which grades there
  (`run_verification_in_sandbox`). The Environment Server stops the group after grading. A caller that lends no
  group, such as `gym eval reverify` or a direct `/verify`, gets a fresh sandbox per grade from `sandbox_provider`
  (`run_verification_sandbox`), stopped after the grade. An Environment Server with neither `verifier_sandbox` nor
  `sandbox_config` refuses the episode at seed; nothing falls back to running the query on a host.
- **Provider config.** `sandbox_provider` (default `sandbox`) names a top-level block from a provider config, for
  example `nemo_gym/sandbox/providers/docker/configs/docker.yaml`; pass it with `--config`. With the SQLite dialect
  the server refuses to start without it, since it runs the startup probe and every grade that no group is lent for.
  The shipped `verifier_sandbox.provider` names the same block. Spark and PostgreSQL need no provider block. At
  startup the server warns when a paired verifier group has other CPUs than its own sandboxes (a query near its time
  limit can then grade differently in the two) and when the provider is E2B without `databases_dir` (see below).
- **Python and SQLite.** The runner runs on a pinned Python, not the image's: the python-build-standalone CPython
  3.13.14 build (SQLite 3.53.1) that uv installs for this server's environment, so a query gets the functions
  (`IF()`, `median`, two-argument `IIF`) and the query planner the grader had on the server. That holds when uv
  installed its managed Python; a server environment built on a system Python 3.13.14 graded with the system's SQLite,
  so scores from before this change can differ there. The server downloads it once
  (about 35 MB, checked against its pinned SHA-256, cached under Gym's `cache_dir`; `UV_PYTHON_INSTALL_MIRROR` names
  a mirror) and uploads it into each sandbox or lent group, where it unpacks to about 104 MB under `/tmp`; on local
  Docker that adds about 1.4 s per grade. `sandbox_config.image` (default `python:3.13.14-slim-trixie`) then needs
  only the shell its provider runs commands with (bash for E2B and OpenSandbox, so not Alpine), `tar` and `gzip`.
  Setting `sandbox_config.python` to an interpreter in the image skips the upload, and that interpreter's SQLite then
  decides which functions a query can call and how fast it runs.
  - **Download.** The startup probe downloads the build, unless it is already there, into `sandbox_python` under
    Gym's `cache_dir` (by default `cache/` in the checkout) and writes a small package archive beside it, so that
    directory must be writable. On a host without internet access, get
    `cpython-3.13.14+20260805-<arch>-unknown-linux-<libc>-install_only_stripped.tar.gz` (`x86_64` and `gnu` for the
    default image on an x86-64 host) from the python-build-standalone release `20260805` elsewhere and put it there;
    its SHA-256 is still checked. Without it, startup fails and says the download failed, not the sandbox.
  - **In the image.** A grading image that already holds the runtime gets no upload. The runtime's directory depends
    only on the pinned build: print it with `python -c "from resources_servers.bird_sql.verifier_sandbox import
    GRADER_RUNTIME; print(GRADER_RUNTIME.directory)"` and unpack the archive above into it, unless the provider
    mounts over `/tmp`.
- **Database.** The row's database is uploaded into each grade's directory (dev's largest is about 600 MB). To skip
  the upload, set `sandbox_config.databases_dir` to a directory of an image, or of a read-only provider mount, that
  holds `<db_id>/<db_id>.sqlite`; the Environment Server's `verifier_sandbox` needs the same mount. Such a copy is
  opened `immutable`, which a WAL-mode database such as `card_games.sqlite` needs on a read-only mount; a copy with
  changes in a `-wal` file beside it is refused, since an immutable open would not read them. The startup probe opens
  every database this server has, at its path under `databases_dir`, so one that is missing there or does not open
  stops startup instead of masking its rows.
- **Providers.** bird_sql's own sandboxes and the Environment Server's verifier group start with the provider's
  `no_network` rule. As shipped:
  - **Docker** works; it must use its default network configuration or `network: none`.
  - **E2B** works but runs templates, not images. Build a template from `sandbox_config.image` with
    `python -m nemo_gym.sandbox.providers.e2b.build`, and map the image to it in the provider block's
    `create.template_map`. Its upload reads the whole file into memory, so 32 concurrent uploads of the 598 MB
    database take about 18 GB on each bird_sql worker. Use `databases_dir` on E2B. Each grade still uploads the
    35 MB runtime, about 1.1 GB at 32 concurrent grades, unless the image holds it (see "Python and SQLite").
  - **OpenSandbox** needs a router that enforces sandbox egress and
    `++sandbox.opensandbox.networking.enforces_network_policy=true`.
  - **Daytona, ECS Fargate, OpenShell, Enroot, Apptainer, bwrap and local** cannot apply the rule. bird_sql refuses
    them at startup, and the Environment Server refuses the verifier group when the episode starts. BIRD's SQLite
    grading therefore does not run on a Slurm cluster that has only Enroot or Apptainer.
- **Limits.** The runner needs no network, and a query cannot open a connection: Python's `sqlite3` loads no
  extensions and runs one statement per call. Each query keeps `sql_execution_timeout_s`, now on the sandbox's CPU
  (`resources.cpu: 1`), so a gold query near the limit can time out (masked) where a larger host did not.
  `sandbox_config.memory_limit_mib` caps the runner's address space, so a query that needs more memory fails as the
  model's error instead of killing the sandbox. The verifier group gets the Environment Server's
  `verifier_sandbox.resources`, which the shipped pairing aliases to bird_sql's own. A YAML alias is a copy made when
  the file loads, so an override of `sandbox_config.resources` must also set the pairing's
  `verifier_sandbox.resources`; startup refuses a paired group whose memory is not above `memory_limit_mib`.
- **Concurrency.** `max_concurrency` (32) bounds the grades that one bird_sql worker runs at once, in lent groups and
  fresh sandboxes alike. The Environment Server starts a group before `/verify` takes a slot, so the shipped pairing
  admits at most that many episodes (`max_concurrent_episodes: 32`); excess episodes wait at admission. Both limits are
  per worker process: keep Environment Server workers × `max_concurrent_episodes` ≤ bird_sql workers ×
  `max_concurrency`, and raise them together.
- **Upload cost.** Each grade uploads the pinned runtime (35 MB) and the row's database. The database averages
  152 MB over BIRD dev, 233 GB per dev pass. The three largest databases are 33% of the rows and 93% of the bytes.
  On local Docker, varying with the host's load across runs:
  - 32 concurrent grades of european_football_2 (598 MB) took 16–62 s of wall time, against 0.71 s with the host
    grader on main;
  - a 160-row mix at 32 slots took 96–120 s, against 16 s.

  For a remote provider or high concurrency, bake the databases into the grading image and set `databases_dir`.
- **Startup.** The server grades one known answer (`SELECT sqlite_version()`) on its smallest database in a fresh
  sandbox from `sandbox_provider` before it serves, the way it grades a row nothing lends a group for. A provider or
  image that cannot grade stops startup instead of masking every row. An INFO log line, shown with `--verbose`, names
  the SQLite version that grades. It does not check the Environment Server's `verifier_sandbox` provider: a group that
  cannot start fails its episode there, as a retryable infrastructure failure, before `/verify` is called.
- **Failures.** A grade whose sandbox cannot start or be borrowed, take the files, run the runner or report a
  result is retried `inconclusive_verification_retries` times (default 2): in a new directory of the lent group, on
  the database copy an earlier attempt of the same `/verify` uploaded there, or on a fresh sandbox. The lent group
  runs one grade at a time: a runner that an earlier `/verify` left running there (its client went away, or a timed
  out exec stopped only the client) finishes first, and a lent grade's deadline is twice a fresh one's to leave room
  for that wait. If every attempt fails, the row is masked with
  `failure_reason: sandbox_error`, `evaluation_completed: false` and `failure_kind` `provider_unavailable` or
  `verifier_error`. Gym leaves masked rows out of every score, so the aggregate metrics count them apart, by
  `failure_reason`: `masked/sandbox_error_count`, beside `coverage/masked_rollouts`. Nothing falls back to running the
  query on the server.

The Spark and PostgreSQL dialects below are not sandboxed yet: the model's query runs on their engines. They declare
no verifier group, so an Environment Server pairing them must not set `verifier_sandbox` (`eval.sh --dialect` removes
it).

## Spark SQL dialect (experimental)

Set `dialect: spark` for a model that writes Spark SQL. Its query runs on a local PySpark
copy of the databases, while the BIRD gold query still runs, untouched, on the original
SQLite database; only the two result sets are compared (floats rounded, dates as strings).
No gold SQL is transpiled. Only a single `SELECT`/`WITH` model query is executed (anything
else scores as a pred error) so the shared warehouse cannot be modified, and a timed-out
query has its Spark job cancelled.

On first startup each SQLite database is written to Parquet under
`<bird_sql_dir>/spark_warehouse/` and registered as a Spark database named after its
`db_id`. Requires a JDK 17 plus `pyspark`, `sqlglot`, `pandas` and `pyarrow` (see
`benchmarks/birdbench/README.md`); the default SQLite dialect needs none of them.

## PostgreSQL dialect (experimental)

Set `dialect: postgres` for a model that writes PostgreSQL. Its query runs on a PostgreSQL
server that holds one schema per `db_id`, while the BIRD gold query still runs, untouched,
on the original SQLite database; only the two result sets are compared, as for Spark. No
gold SQL is transpiled. The model's query runs as a single prepared statement (so
`COMMIT; ...` cannot leave the transaction) in a read-only transaction as a read-only role,
with a server-side `statement_timeout`. A connection or server failure is masked as a
verifier error (`unknown_error`), not scored as the model's mistake.

Each server process keeps a pool of `max_concurrency` connections (opened on the first
grade), so the PostgreSQL server needs `max_connections` above `max_concurrency` times the
number of server processes. Every transaction rolls back, so nothing a query sets carries
over to the next grade on that connection. Waiting for a connection does not count against
the query's timeout.

The grader connects with `postgres_dsn`, a read-only role. When `postgres_admin_dsn` is set,
startup loads any missing `db_id` from the SQLite files (Spark's column typing; text columns
use the `"C"` collation so ordering matches SQLite) and creates that role from
`postgres_dsn`'s user and password. Without it, startup only checks that the data is
loaded. Tables keep BIRD's names; column names are lower-cased, so an unquoted column
name works as it does in SQLite, while mixed-case table names (17 tables in 4 dev
databases) still need double quotes. Each loaded `db_id` records its layout version, and
startup stops with an error on one loaded with mixed-case column names until it is dropped
and loaded again. `psycopg` and `psycopg_pool` are dependencies of this server (`pyproject.toml`); the default SQLite
dialect never imports them.

## Example usage

### Running servers

```bash
gym env start \
    --model-type vllm_model \
    --resources-server bird_sql \
    --config nemo_gym/sandbox/providers/docker/configs/docker.yaml
```

Requires `policy_base_url` / `policy_api_key` / `policy_model_name` in
`env.yaml` (or passed as CLI overrides).

### Collecting rollouts (5-example smoke test)

```bash
gym eval run --no-serve \
    --agent bird_sql_simple_agent \
    --input resources_servers/bird_sql/data/example.jsonl \
    --output results/bird_sql_rollouts.jsonl \
    --num-repeats 1
```

For a full BIRD dev run, see `benchmarks/birdbench/README.md`.

## Verification flow

1. Extract SQL from the model output (last ` ```sql ... ``` ` code block, with
   comments stripped and whitespace collapsed).
2. Deliver the per-`db_id` SQLite database to the verifier sandbox: the group the Environment Server lent
   `/verify`, or a fresh one.
3. In the sandbox, execute the ground-truth SQL, then the predicted SQL, against that database.
4. Compare result sets via unordered set equality.
5. Return reward `1.0` on match, `0.0` otherwise (no SQL block, a result
   mismatch, or a predicted query that fails or times out).

When the verifier itself cannot measure the answer (the database file is missing
or corrupt, the ground-truth query fails or times out, the executor crashes), the
row keeps the model's answer and is masked instead of scored: `mask_sample=true`,
`failure_kind=verifier_error`, with `failure_reason` naming the cause
(`database_missing`, `gold_execution_error`, `gold_execution_timeout`,
`unknown_error`). A verifier sandbox that fails on every attempt is masked with
`sandbox_error` and `failure_kind` `provider_unavailable` or `verifier_error` (see
[Verifier sandbox](#verifier-sandbox)). These are `failure_reason` values, not
failure kinds in the registry.

## Input JSONL format

Each task must provide:

```json
{
  "responses_create_params": {
    "input": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "<question + schema dump>"}
    ]
  },
  "question": "...",
  "gt_sql": "SELECT ...",
  "sql_context": "CREATE TABLE ...;",
  "db_id": "california_schools",
  "difficulty": "simple",
  "id": 0
}
```

`question` / `gt_sql` / `db_id` are used by the server; `difficulty` / `id`
are passed through to metrics and output.

## Metrics

Overall:

- `pass@k/accuracy` — fraction of tasks with at least one correct rollout in k tries
- `pass@1[avg-of-k]/accuracy` — mean accuracy across k rollouts, averaged over tasks

Per-difficulty subsets (via `compute_subset_metrics(field="difficulty")`):

- `simple/pass@1[avg-of-k]/accuracy`
- `moderate/pass@1[avg-of-k]/accuracy`
- `challenging/pass@1[avg-of-k]/accuracy`
