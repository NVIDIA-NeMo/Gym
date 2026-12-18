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
"""Check a bird_sql sandbox image against a provider before relying on it: grade rows in sandboxes and report.

    python -m resources_servers.bird_sql.check_sandbox \\
        --rows benchmarks/birdbench/data/birdbench_sqlite_dev.jsonl \\
        --provider nemo_gym/sandbox/providers/docker/configs/docker.yaml \\
        --image <registry>/bird-sql-verifier:<tag> \\
        --host-databases-dir resources_servers/bird_sql/.bird_sql/dev_20240627/dev_databases \\
        --limit 200 --concurrency 16

Every row needs ``gt_sql`` and ``db_id``. The query graded against the gold is chosen by ``--predictions``:

- ``gold``: the row's own gold query, so every row must match.
- ``mixed`` (default): the gold query for even rows, and for odd rows the gold query of another row on the same
  database, which usually does not match. Exercises both outcomes without any model.
- ``stored``: the row's ``extracted_sql`` (a rollout file). Rows without one are skipped.

With ``--host-databases-dir`` each row is also graded on this host with the same code, and any row whose outcome
differs is listed. For ``--dialect postgres`` that also needs ``--host-postgres-dsn``, a server loaded as the host
path loads it (its password, if any, in ``PGPASSWORD``); Spark has no host comparison here. With
``--predictions stored`` the outcome is also compared with the row's stored ``reward``, which checks any dialect
against a rollout file graded on a host.

As the server does, it uses a gold result stored in the image when there is one (``--run-gold`` runs every gold
query instead), so a host comparison then also checks the stored results against gold queries run on this host.
A row whose gold query times out on this host but is graded in the sandbox from a stored result is listed apart
and does not fail the check.

``--dialect spark`` or ``postgres`` runs the prediction on that engine in the sandbox; the gold query is SQLite in
every dialect. ``gold`` and ``mixed`` then feed SQLite queries to the other engine, so use ``stored``.

``--gold-on-server`` is for a dataset whose gold queries are written in the dialect (``--dialect postgres`` or
``mysql``): the gold runs on the same server as the prediction, so ``gold`` and ``mixed`` are meaningful again, and
``gold`` checks that every gold query runs and matches itself on the image's data.

Prints one JSON summary (counts, the sandbox failures, the disagreements, seconds per verification) and exits
nonzero when a sandbox failed, an outcome differs from the host's, or a ``gold`` row does not match. It prints
row ids and database names, never SQL or query results.
"""

import argparse
import asyncio
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from omegaconf import OmegaConf

from nemo_gym.sandbox import resolve_provider_config, resolve_provider_metadata
from nemo_gym.verification import SandboxVerificationConfig, SandboxVerificationError
from resources_servers.bird_sql.eval_utils import PostgresPool, execute_and_compare, execute_and_compare_postgres
from resources_servers.bird_sql.gold_results import gold_result_path
from resources_servers.bird_sql.sandbox_execution import (
    DEFAULT_WORK_DIR,
    execute_and_compare_in_sandbox,
    sandbox_db_path,
)


def _load_rows(path: Path, predictions: str, limit: Optional[int]) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_db: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_db[row["db_id"]].append(row)
    picked = []
    for index, row in enumerate(rows):
        if predictions == "stored":
            if not row.get("extracted_sql"):
                continue
            pred_sql = row["extracted_sql"]
        elif predictions == "gold" or index % 2 == 0:
            pred_sql = row["gt_sql"]
        else:
            same_db = by_db[row["db_id"]]
            pred_sql = same_db[(same_db.index(row) + 1) % len(same_db)]["gt_sql"]
        picked.append(
            {"id": row.get("id", index), "db_id": row["db_id"], "gt_sql": row["gt_sql"], "pred_sql": pred_sql}
        )
        if predictions == "stored":
            picked[-1]["stored_reward"] = row.get("reward")
    if limit is not None:
        # Spread over the file (and so over the databases) rather than taking the first rows.
        step = max(1, len(picked) // limit)
        picked = picked[::step][:limit]
    return picked


def _percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    at = lambda q: round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 2)  # noqa: E731
    return {
        "median": at(0.5),
        "p90": at(0.9),
        "max": round(ordered[-1], 2),
        "mean": round(sum(ordered) / len(ordered), 2),
    }


async def run_check(
    rows: list[dict[str, Any]],
    *,
    provider: dict[str, Any],
    metadata: dict[str, str],
    config: SandboxVerificationConfig,
    sandbox_databases_dir: str,
    host_databases_dir: Optional[Path],
    timeout_s: float,
    concurrency: int,
    work_dir: str = DEFAULT_WORK_DIR,
    expect_all_match: bool = False,
    dialect: str = "sqlite",
    dialect_settings: Optional[dict[str, str]] = None,
    host_postgres_dsn: Optional[str] = None,
    sandbox_gold_results_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Grade ``rows`` in sandboxes (and on the host when ``host_databases_dir`` is given) and summarize."""
    gate = asyncio.Semaphore(concurrency)
    host_gate = asyncio.Semaphore(1)
    host_pool = PostgresPool(host_postgres_dsn, 1) if dialect == "postgres" and host_databases_dir else None

    async def grade(row: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"id": row["id"], "db_id": row["db_id"]}
        async with gate:
            start = time.monotonic()
            try:
                out["sandbox"] = await execute_and_compare_in_sandbox(
                    db_path=sandbox_db_path(sandbox_databases_dir, row["db_id"]),
                    gold_sql=row["gt_sql"],
                    pred_sql=row["pred_sql"],
                    timeout_s=timeout_s,
                    provider=provider,
                    config=config,
                    metadata=metadata,
                    work_dir=work_dir,
                    dialect=dialect,
                    db_id=row["db_id"],
                    gold_result_path=(
                        gold_result_path(sandbox_gold_results_dir, row["db_id"], row["gt_sql"])
                        if sandbox_gold_results_dir
                        else None
                    ),
                    **(dialect_settings or {}),
                )
            except SandboxVerificationError as e:
                # The cause is at the end of a runner's log, so keep the end when the text is long.
                text = str(e)
                text = text if len(text) <= 1500 else f"{text[:200]} ... {text[-1200:]}"
                out["sandbox_failure"] = f"{e.failure_kind}: {text}"
            out["seconds"] = time.monotonic() - start
        if host_databases_dir is not None:
            host_db = host_databases_dir / row["db_id"] / f"{row['db_id']}.sqlite"
            queries = {"gold_sql": row["gt_sql"], "pred_sql": row["pred_sql"], "semaphore": host_gate}
            if host_pool is not None:
                match, _gold, _pred, error = await execute_and_compare_postgres(
                    db_path=host_db, pool=host_pool, db_id=row["db_id"], timeout_s=timeout_s, **queries
                )
            else:
                match, _gold, _pred, error = await execute_and_compare(host_db, timeout_s=timeout_s, **queries)
            out["host"] = (match, error)
        return out

    started = time.monotonic()
    try:
        results = await asyncio.gather(*(grade(row) for row in rows))
    finally:
        if host_pool is not None:
            await host_pool.close()
    wall_s = time.monotonic() - started

    graded = [r for r in results if "sandbox" in r]
    failures = [r for r in results if "sandbox_failure" in r]
    outcomes = collections.Counter("match" if r["sandbox"][0] else (r["sandbox"][1] or "mismatch") for r in graded)
    differs = [
        {"id": r["id"], "db_id": r["db_id"], "sandbox": list(r["sandbox"]), "host": list(r["host"])}
        for r in graded
        if "host" in r and tuple(r["host"]) != tuple(r["sandbox"])
    ]
    # With a gold result stored in the image, the sandbox can grade a row whose gold query timed out on this host.
    # That is the stored result doing its job, not a disagreement about an answer.
    host_gold_timed_out = [d for d in differs if d["host"][1] == "gold_sql_timeout" and sandbox_gold_results_dir]
    differs_from_host = [d for d in differs if d not in host_gold_timed_out]
    stored = {row["id"]: row.get("stored_reward") for row in rows}
    differs_from_stored = [
        {"id": r["id"], "db_id": r["db_id"], "sandbox_match": r["sandbox"][0], "stored_reward": stored[r["id"]]}
        for r in graded
        if stored[r["id"]] is not None and (float(stored[r["id"]]) > 0) != r["sandbox"][0]
    ]
    unmatched_gold = [
        {"id": r["id"], "db_id": r["db_id"], "error": r["sandbox"][1]} for r in graded if not r["sandbox"][0]
    ]
    summary = {
        "dialect": dialect,
        "rows": len(rows),
        "databases": len({row["db_id"] for row in rows}),
        "graded_in_sandbox": len(graded),
        "sandbox_failures": len(failures),
        "outcomes": dict(outcomes),
        "compared_with_host": sum("host" in r for r in graded),
        "differs_from_host": differs_from_host,
        "graded_from_a_stored_gold_result_where_the_host_gold_timed_out": host_gold_timed_out,
        "compared_with_stored_reward": sum(stored[r["id"]] is not None for r in graded),
        "differs_from_stored_reward": differs_from_stored,
        "seconds_per_verification": _percentiles([r["seconds"] for r in results]) if results else {},
        "wall_seconds": round(wall_s, 1),
        "concurrency": concurrency,
        "first_sandbox_failures": [{"id": r["id"], "failure": r["sandbox_failure"]} for r in failures[:5]],
    }
    if expect_all_match:
        summary["gold_rows_that_did_not_match"] = unmatched_gold
    summary["ok"] = not failures and not differs_from_host and not (expect_all_match and unmatched_gold)
    return summary


def _provider_from(path_or_name: str) -> tuple[dict[str, Any], dict[str, str]]:
    """A provider config file's ``sandbox`` block, or the bare name ``local`` for the unisolated host provider."""
    if path_or_name == "local":
        return {"local": {}}, {}
    block = OmegaConf.to_container(OmegaConf.load(path_or_name), resolve=True)["sandbox"]
    return resolve_provider_config(block), {k: str(v) for k, v in resolve_provider_metadata(block).items()}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True, help="JSONL with gt_sql and db_id per row")
    parser.add_argument("--provider", required=True, help="a provider config file with a `sandbox` block, or `local`")
    parser.add_argument("--image", default=None, help="the sandbox image (not used by the local provider)")
    parser.add_argument("--python", default="python3", help="the interpreter inside the sandbox")
    parser.add_argument("--dialect", choices=("sqlite", "spark", "postgres", "mysql"), default="sqlite")
    parser.add_argument(
        "--gold-on-server",
        action="store_true",
        help="the gold queries are written in the dialect and run on the same server (postgres_gold / mysql_gold)",
    )
    parser.add_argument("--sandbox-mysql-data-dir", default="/data/bird_sql/mysql")
    parser.add_argument("--sandbox-mysql-dsn", default="mysql://bird_reader@127.0.0.1:3306")
    parser.add_argument("--sandbox-databases-dir", default="/data/bird_sql/databases")
    parser.add_argument("--sandbox-spark-warehouse-dir", default="/data/bird_sql/spark_warehouse")
    parser.add_argument("--sandbox-gold-results-dir", default="/data/bird_sql/gold_results")
    parser.add_argument("--run-gold", action="store_true", help="run every gold query; ignore results in the image")
    parser.add_argument("--sandbox-postgres-data-dir", default="/data/bird_sql/pgdata")
    parser.add_argument("--sandbox-postgres-dsn", default="postgresql://bird_reader@/bird?host=/var/run/postgresql")
    parser.add_argument("--host-databases-dir", type=Path, default=None, help="also grade on this host and compare")
    parser.add_argument("--host-postgres-dsn", default=None, help="the host path's server, for --dialect postgres")
    parser.add_argument("--predictions", choices=("gold", "mixed", "stored"), default="mixed")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--cpu", type=float, default=1)
    parser.add_argument("--memory-mib", type=int, default=4096)
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--allow-network", action="store_true", help="do not send OpenSandbox's deny-all egress policy"
    )
    args = parser.parse_args(argv)
    if args.host_databases_dir is not None:
        if args.dialect in ("spark", "mysql") or args.gold_on_server:
            parser.error("the host comparison covers SQLite, and PostgreSQL with a SQLite gold; use --predictions")
        if args.dialect == "postgres" and not args.host_postgres_dsn:
            parser.error("--dialect postgres with --host-databases-dir also needs --host-postgres-dsn")

    provider, metadata = _provider_from(args.provider)
    # The local provider runs on this host and has no network policy to set.
    no_policy = args.allow_network or "local" in provider
    provider_options = {} if no_policy else {"network_policy": {"defaultAction": "deny", "egress": []}}
    config = SandboxVerificationConfig(
        image=args.image,
        python=args.python,
        resources={"cpu": args.cpu, "memory_mib": args.memory_mib},
        metadata={"benchmark": "bird-sql", "purpose": "check-sandbox"},
        provider_options=provider_options,
    )
    rows = _load_rows(args.rows, args.predictions, args.limit)
    if not rows:
        print(json.dumps({"ok": False, "error": "no rows to grade"}))
        return 2
    summary = asyncio.run(
        run_check(
            rows,
            provider=provider,
            metadata=metadata,
            config=config,
            sandbox_databases_dir=args.sandbox_databases_dir,
            host_databases_dir=args.host_databases_dir,
            timeout_s=args.timeout_s,
            concurrency=args.concurrency,
            work_dir=args.work_dir,
            expect_all_match=args.predictions == "gold",
            dialect=args.dialect,
            host_postgres_dsn=args.host_postgres_dsn,
            sandbox_gold_results_dir=None if args.run_gold else args.sandbox_gold_results_dir,
            dialect_settings={
                "spark_warehouse_dir": args.sandbox_spark_warehouse_dir,
                "postgres_data_dir": args.sandbox_postgres_data_dir,
                "postgres_dsn": args.sandbox_postgres_dsn,
                "mysql_data_dir": args.sandbox_mysql_data_dir,
                "mysql_dsn": args.sandbox_mysql_dsn,
                "gold_on_server": args.gold_on_server,
            },
        )
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
