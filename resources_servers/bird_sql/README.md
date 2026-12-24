# BIRD SQL Resource Server

Execution-based text-to-SQL verification on the BIRD dev split.

Binary reward: `1.0` if the predicted SQL produces the same result set as the
ground-truth query on the per-`db_id` SQLite database, `0.0` otherwise. No LLM
judge.

The databases are read-only in every dialect: a model statement that writes
(`DROP TABLE`, `DELETE`, `INSERT`, ...) fails like any other failing query and scores
`0.0`, and the data stays as it was for the next task. A statement that returns no result
set (`BEGIN`, `SET ...`) fails the same way; it is not a query that returned no rows.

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

## Gold queries written in the target dialect, and MySQL (experimental)

BIRD's gold queries are SQLite, so by default the gold query runs on the SQLite database and only the model's query
runs on the other engine. A dataset can instead ship its gold queries and databases per dialect. For those:

- `dialect: postgres` with `postgres_gold: true` runs the gold query on the PostgreSQL server too, on the same schema
  as the model's query, read-only and with the same timeout. No SQLite file is needed.
- `dialect: mysql` with `mysql_gold: true` does the same on a MySQL server that holds one database per `db_id`. The
  grader connects with `mysql_dsn` (`mysql://user[:password]@host:port`, a SELECT-only user). Each query runs alone
  (the connection does not accept several statements) in a `READ ONLY` transaction with a server-side
  `max_execution_time`. `mysql_gold` is required for now: BIRD itself is not loaded into MySQL.

`setup_bird_postgres.load_pg_dump` and `setup_bird_mysql.load_sql_script` load such a dataset from its own dumps
(a plain-format `pg_dump`, a `mysqldump`, or a plain SQL script), one schema or database per `db_id`. The comparison
is the same as for BIRD: unordered result-set equality, floats rounded, dates as strings.

## Running SQL in a sandbox

By default the gold and the model's SQL run on the server's own host. Set `sandbox_provider` to run them in a fresh
sandbox per verification from any [sandbox provider](https://docs.nvidia.com/nemo/gym/main/infrastructure/sandbox)
instead, so model-written SQL stays off the machine that runs Gym (for RL, the training cluster). It works for every
dialect: the gold query runs on the image's SQLite file, and the model's query on SQLite, on a PostgreSQL server the
runner starts inside the sandbox, or on a local Spark session over the image's Parquet tables. With `postgres_gold`
or `mysql_gold`, both queries run on the PostgreSQL or MySQL server the runner starts inside the sandbox. The server
then needs no databases, JDK, pyspark, PostgreSQL or MySQL server of its own.
For Spark, the sandbox's grader must run as root so it can launch a separate unprivileged prediction worker.
The local provider inherits the host user's identity, so a non-root local Spark configuration is rejected at server
startup. Use a container provider with a root grader for untrusted predictions; the prediction worker stays unprivileged.

Where each part runs:

| Files | Where they run |
|---|---|
| `sandbox/sandbox_runner.py` | Only in the sandbox; uploaded with every verification. |
| `eval_utils.py` | Runs the queries and compares the results: on the host by default, or uploaded next to the runner when `sandbox_provider` is set. |
| `gold_results.py` | Reads and writes gold results stored in the image; uploaded next to the runner. |
| `setup_bird_spark.py` | Opens the Spark session: on the host by default, or uploaded for `dialect: spark` when `sandbox_provider` is set. |
| `sandbox/Dockerfile` | Builds the sandbox image (the engines and the databases); not uploaded. |
| `sandbox/load_database_copies.py` | Runs once inside the image while it builds: writes the Spark and PostgreSQL copies of the databases with the server's own loaders. |
| `sandbox/precompute_gold_results.py` | Runs once inside the image while it builds, with `--gold-queries`: stores each gold query's result. |
| Everything else, including `app.py` (SQL extraction, reward, metrics) and `sandbox_execution.py` (the upload) | Only in the Gym server. |

1. Build and push the image. `build_sandbox_image.py` downloads the BIRD split if it is missing and builds an image
   that holds every database three ways under `/data/bird_sql`: the `.sqlite` files with a manifest (every `db_id`
   with its size and SHA-256) in `databases/`, Parquet tables for Spark in `spark_warehouse/`, and a loaded
   PostgreSQL data directory in `pgdata/`. The Spark and PostgreSQL copies are written while the image builds, by
   the same loaders the host path uses. It prints the image's digest reference after the push. A sandbox therefore
   starts with the databases on its disk and downloads or converts nothing per verification. Prompts and task rows
   are not in the image:

   ```bash
   python -m resources_servers.bird_sql.build_sandbox_image \
       --split dev --image <registry>/bird-sql-verifier:<tag> --push
   ```

   `--split train` adds BIRD train (about 34 GB of SQLite files before the other copies), `--databases-dir` adds any
   folder laid out as `<db_id>/<db_id>.sqlite`, `--sqlite-only` skips the Spark and PostgreSQL copies, and
   `--dry-run` prints the docker commands without running them. The BIRD dev image is about 7 GB.

   The image's Python, pyspark, sqlglot and psycopg are the versions in this server's `uv.lock`, and its PostgreSQL
   is the official 16 image the host path documents, so both paths run the same engines.

   Add `--gold-queries <tasks.jsonl>` (repeatable) to store the gold queries' results in the image as well. Each
   gold query of those rows runs once while the image builds, on the image's own SQLite, and a verification of such
   a row then runs only the model's query. This removes the gold query's time from every verification, and a gold
   query that needs longer than `sql_execution_timeout_s` (up to 600 s at build time) becomes usable where the
   host path masks its rows. Only `db_id` and `gt_sql` are read from the file; a row whose gold query is not in the
   image is graded as before, by running it.

   A dataset with its own databases per dialect goes into the same image: `--sqlite-databases-dir` adds a folder of
   `<db_id>/<db_id>.sqlite` files as they are (no Spark or PostgreSQL copy is made from them),
   `--postgres-dumps-dir` loads a folder of `<db_id>.sql` dumps into the image's PostgreSQL data directory, and
   `--mysql-dumps-dir` loads a folder of `<db_id>.sql` dumps into a MySQL 8.4 data directory at
   `/data/bird_sql/mysql`. Each dump becomes one schema or database named after its `db_id`, and the build fails if
   one does not load. `db_id`s must be unique across everything in the image.

   TODO: publish a prebuilt image for BIRD dev and train to a registry, so a run does not start with a build.

2. Add a provider config and enable the sandbox path:

   ```bash
   export BIRD_SQL_SANDBOX_IMAGE=<registry>/bird-sql-verifier@sha256:<digest>
   gym env start \
       --model-type openai_model \
       --config resources_servers/bird_sql/configs/bird_sql.yaml \
       --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
       ++bird_sql_resources_server.resources_servers.bird_sql.sandbox_provider=sandbox
   ```

With `sandbox_provider` set:

- The server downloads and opens no database. `bird_sql_dir` and `split` are not used; the image decides which
  databases exist, at `sandbox_databases_dir` (default `/data/bird_sql/databases`).
- `max_concurrency` caps the sandboxes running at once, so size it to what the provider can run, not to this host.
- Set `dialect` as before. For `spark`, give the sandbox room for a JVM: `sandbox_config.resources` of about 4 CPUs
  and 6144 MiB. The host settings `spark_warehouse_dir`, `postgres_dsn` and `postgres_admin_dsn` are not used; the
  image's locations are `sandbox_spark_warehouse_dir`, `sandbox_postgres_data_dir` and `sandbox_postgres_dsn`.
- The reward is unchanged: the sandbox runs the same `eval_utils.execute_and_compare` with the same
  `sql_execution_timeout_s`, and a response without a SQL block still scores 0 without starting a sandbox.
  SQLite files are opened read-only here as on the host. That matters more in a sandbox: opened for writing, a
  database file of the image is first copied whole into the sandbox's writable layer (several GB for the largest
  BIRD train databases), and many sandboxes doing that at once time out.
- The `bird_sql_sandbox_*.yaml` configs set `sql_execution_timeout_s` to 120 s, not the server's default of 30 s.
  A sandbox runs on one CPU, and when measured on OpenSandbox a few BIRD train gold queries (on `donor` and
  `bike_share_1`) needed between 30 and 60 s. The limit applies to the gold and to the model's query alike.
- A stored gold result is not used for a gold query that reads the clock or draws random numbers
  (`strftime('%Y', 'now')`, `CURRENT_TIMESTAMP`, `RANDOM()`; BIRD train and dev both have some). Such a query
  runs on every verification, as on the host, because yesterday's result is not today's.
- A failure of the sandbox itself, not of a query, is retried in a new sandbox `sandbox_retries` times (default 2).
  If the last attempt fails too, the row gets `mask_sample: true`, `failure_reason: sandbox_error` and `failure_kind`
  `provider_unavailable` (the sandbox could not start) or `verifier_error` (the runner failed or returned no valid
  result). It is never scored 0. Whether training skips masked rows is up to the trainer.
- Before it times a query, the runner reads the row's database files once (the SQLite file, the PostgreSQL
  relations of the row's schema, or its Parquet tables). Where an image's files are fetched or cached per node, a
  node that has not served a file before reads it at tens of MB a second, and a query on a multi-GB database would
  miss its deadline for that reason alone. The read has its own budget (240 s, part of the runner's deadline); if it
  runs out, the attempt fails and is retried or masked like any other sandbox failure.
- For MySQL, the runner starts the server on a copy of its own files and the row's database, made inside the sandbox
  (`/tmp/bird_sql_mysql_data`), not on the image's data directory. MySQL reads its data files with direct I/O, which
  the image layers of some runtimes reject (the nydus snapshotter, on OpenSandbox). The other databases are not
  copied, so the copy stays small and their tables cannot be read from that sandbox.
- The default `sandbox_config.provider_options.network_policy` is an OpenSandbox option that denies all egress. Other
  providers need their own setting (Docker's `network: none`), and Daytona, E2B and OpenShell reject the key, so
  remove it for them.

### One environment per dialect

The dialect is a server setting, so each dialect is its own environment, with its own agent name for task rows to
reference. `configs/bird_sql_sandbox_<dialect>.yaml` defines them, all with `sandbox_provider` set and the image
taken from `BIRD_SQL_SANDBOX_IMAGE`:

| Config | Agent a task row references | Gold query runs on | Model's query runs on |
|---|---|---|---|
| `bird_sql_sandbox_sqlite.yaml` | `bird_sql_sandbox_sqlite_simple_agent` | SQLite | SQLite |
| `bird_sql_sandbox_postgres.yaml` | `bird_sql_sandbox_postgres_simple_agent` | SQLite | PostgreSQL copy |
| `bird_sql_sandbox_spark.yaml` | `bird_sql_sandbox_spark_simple_agent` | SQLite | Spark copy |
| `bird_sql_sandbox_postgres_gold.yaml` | `bird_sql_sandbox_postgres_gold_simple_agent` | PostgreSQL | PostgreSQL |
| `bird_sql_sandbox_mysql_gold.yaml` | `bird_sql_sandbox_mysql_gold_simple_agent` | MySQL | MySQL |

The first three are for a dataset whose gold queries are SQLite, such as BIRD. The last two are for a dataset
whose gold queries and databases are written per dialect and loaded from its own dumps. To train on several
dialects at once, pass several of these files with one provider config; a row's `agent_ref` picks its environment.

### Checking a sandbox image

`check_sandbox.py` grades rows in sandboxes without a model and compares each outcome with grading on this host, so
an image and a provider can be checked before a run depends on them. It needs the rows (`gt_sql` and `db_id`) and,
for the comparison, a copy of the same databases on this host:

```bash
python -m resources_servers.bird_sql.check_sandbox \
    --rows benchmarks/birdbench/data/birdbench_sqlite_dev.jsonl \
    --provider nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
    --image <registry>/bird-sql-verifier@sha256:<digest> \
    --host-databases-dir resources_servers/bird_sql/.bird_sql/dev_20240627/dev_databases \
    --limit 200 --concurrency 32
```

By default even rows are graded against their own gold query and odd rows against another row's gold query on the
same database, so both outcomes occur. `--predictions gold` requires every row to match, and `--predictions stored`
grades a rollout file's `extracted_sql` and compares with its stored `reward`. The JSON summary counts the outcomes
and the sandbox failures, lists every row whose outcome differs from the host's, and gives the seconds per
verification (sandbox start, upload, both queries, stop). The exit code is nonzero when a sandbox failed or an
outcome differs. `--provider local` runs the same path on this host with no isolation and no image, which checks the
runner and the comparison but not the image. Use it only for trusted inputs. With `--dialect spark`, local execution
requires a root launching user to isolate the prediction worker; the checker rejects a non-root setup before loading
rows. Use a container provider with a root grader for the Spark image check.

`--dialect spark` or `--dialect postgres` runs the prediction on that engine. Use `--predictions stored` with a
rollout file of that dialect, since the other choices would feed SQLite queries to the engine. For PostgreSQL,
`--host-postgres-dsn` adds the comparison with a server loaded as the host path loads it.

`--dialect postgres --gold-on-server` or `--dialect mysql --gold-on-server` checks a dataset whose gold queries are
written in that dialect: both queries run on the engine inside the sandbox, as with `postgres_gold` and `mysql_gold`.
The default and `--predictions gold` work here, since the rows' gold queries are already in the engine's dialect.

## Example usage

### Running servers

```bash
gym env start \
    --model-type vllm_model \
    --resources-server bird_sql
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

1. Require exactly one complete ` ```sql ... ``` ` block in the final answer.
   Agents may try multiple queries in reasoning, commentary and tool calls.
   The first `final_answer` marker excludes any preceding drafts. Without a
   marker, the verifier checks assistant output after the last tool turn.
   For unlabelled responses with no separate reasoning item, a standalone
   `</think>` line can end reasoning started by the chat template.
   A second SQL opener in the final answer, even an unfinished repeat,
   gets an unmasked `0.0` with `multiple_sql_blocks`
   and skips execution. The verifier preserves SQL comments and newlines.
2. Execute the predicted SQL against the per-`db_id` SQLite database.
3. Execute the ground-truth SQL against the same database.
4. Compare result sets via unordered set equality.
5. Return reward `1.0` on match, `0.0` otherwise (missing or repeated SQL blocks, a result
   mismatch, or a predicted query that fails or times out).

When the verifier itself cannot measure the answer (the database file is missing
or corrupt, the ground-truth query fails or times out, the executor crashes), the
row keeps the model's answer and is masked instead of scored: `mask_sample=true`,
`failure_kind=verifier_error`, with `failure_reason` naming the cause
(`database_missing`, `gold_execution_error`, `gold_execution_timeout`,
`unknown_error`). These are `failure_reason` values, not failure kinds in the
registry.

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

### Spark grading boundary

The sandbox's trusted root grader reads or computes the gold rows. It runs the model's Spark SQL in a separate
process as UID 65532 without sending that process the gold SQL or rows. Stored gold results are root-only, and
the worker cannot write the grader's result file. Spark predictions reject JVM reflection and file-backed table
sources; registered database tables remain available. The host Spark path uses the same SQL restrictions.

The verifier image uses a dataset build stage so raw SQL dumps and gold queries are absent from the final image's
layers. MySQL Community binaries in that image have separate GPLv2 redistribution obligations documented in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md#bird-sql-verifier-images).
