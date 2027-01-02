# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BIRD execution-based Text-to-SQL resource server.

Verifies a model-generated SQL query by executing it against the per-``db_id``
SQLite database from the BIRD dev split, then comparing the result set against
the ground-truth query's result set via unordered set equality (the official
BIRD evaluator's rule).

With ``dialect: spark`` the model is expected to write Spark SQL: it is executed on a local PySpark copy of
the databases (see ``setup_bird_spark.py``) and its result set is compared against the original SQLite
gold query's result set. The gold SQL is never transpiled.

``dialect: postgres`` works the same way against a PostgreSQL server holding one schema per ``db_id`` (see
``setup_bird_postgres.py``); the model's query runs in a read-only transaction with a server-side timeout, on one of
``max_concurrency`` pooled connections.

``dialect: mysql`` runs the model's query on a MySQL server holding one database per ``db_id`` (see
``setup_bird_mysql.py``), also read-only with a server-side timeout. For now it needs ``mysql_gold``: the gold is
itself MySQL and the data is loaded beforehand. BIRD itself is not loaded into MySQL at startup.

``dialect: snowflake`` runs the model's Snowflake SQL, by default on a local, read-only stand-in (fakesnow, which runs
Snowflake SQL on DuckDB; see ``setup_bird_snowflake.py``) after a static check for what Snowflake would refuse but
DuckDB accepts, such as identifiers in the wrong case. ``snowflake_engine: snowflake`` points it at a real account.

Only the model's query is scored. When the verifier itself cannot measure it (the
database is missing or corrupt, the gold query cannot run, the executor crashes)
the row keeps the model's answer, is masked and names ``failure_kind``
``verifier_error`` instead of entering the score as a wrong answer.

With ``sandbox_provider`` set, the two queries run in a fresh provider sandbox per verification instead of on this
server's host (``sandbox_execution.py``), in any dialect but ``snowflake``: the server then needs no databases,
Spark or PostgreSQL server of its own, only an image that holds them. A sandbox that cannot start or a runner that
fails masks the row in the same way, after ``sandbox_retries`` further attempts. ``dialect: snowflake`` refuses
``sandbox_provider`` at startup: its queries run on fakesnow on this host or on a Snowflake account.
"""

import asyncio
import logging
import re
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple, Union

from pydantic import ConfigDict, Field

from nemo_gym.config import get_global_config_dict
from nemo_gym.core import (
    VERIFIER_ERROR,
    FailureBoundary,
    NeMoGymResponseOutputMessage,
    NgFailureEvent,
    current_verifier_invocation_id,
    observe_failure,
)
from nemo_gym.metrics import (
    compute_pass_majority_metrics,
    compute_subset_metrics,
    highest_k_metrics,
)
from nemo_gym.sandbox import resolve_provider_config, resolve_provider_metadata
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import SandboxVerificationConfig, SandboxVerificationError
from resources_servers.bird_sql.eval_utils import (
    PostgresPool,
    SparkUnavailableError,
    execute_and_compare,
    execute_and_compare_mysql,
    execute_and_compare_postgres,
    execute_and_compare_snowflake,
    execute_and_compare_spark,
)
from resources_servers.bird_sql.gold_results import gold_result_path
from resources_servers.bird_sql.sandbox_execution import execute_and_compare_in_sandbox, sandbox_db_path
from resources_servers.bird_sql.setup_bird_sql import ensure_bird_sql, ensure_bird_train


logger = logging.getLogger(__name__)


class FailureCode(str, Enum):
    """Why ``reward`` is what it is. Only verifier failures are masked and set ``failure_kind``."""

    NONE = "none"
    NO_SQL_EXTRACTED = "no_sql_extracted"
    MULTIPLE_SQL_BLOCKS = "multiple_sql_blocks"
    RESULT_MISMATCH = "result_mismatch"
    EXECUTION_ERROR = "execution_error"
    EXECUTION_TIMEOUT = "execution_timeout"
    GOLD_EXECUTION_ERROR = "gold_execution_error"
    GOLD_EXECUTION_TIMEOUT = "gold_execution_timeout"
    DATABASE_MISSING = "database_missing"
    SPARK_UNAVAILABLE = "spark_unavailable"
    SANDBOX_ERROR = "sandbox_error"
    UNKNOWN_ERROR = "unknown_error"


def _observe_verifier_failure(
    reason: str, *, cause: Optional[BaseException] = None, failure_kind: str = VERIFIER_ERROR
) -> None:
    """Record a verifier failure for this request's failure report; the reply row names the same kind."""
    operation_id = current_verifier_invocation_id()
    failure = NgFailureEvent(
        boundary=FailureBoundary.RESOURCES_SERVER,
        failure_kind=failure_kind,
        failure_reason=reason,
        operation="verify",
        operation_id=operation_id,
        stage="verification",
        exception_type=type(cause).__name__ if cause is not None else None,
    )
    failure.__cause__ = cause
    observe_failure(failure)


_SQL_OPEN = re.compile(r"```[ \t]*sql\b", re.IGNORECASE)


def _parse_sql_answer(text: str | None) -> tuple[str | None, FailureCode]:
    """Require one complete SQL block. Stop at a second opener, even if generation cut it short."""
    if not text or not (start := _SQL_OPEN.search(text)):
        return None, FailureCode.NO_SQL_EXTRACTED
    if _SQL_OPEN.search(text, start.end()):
        return None, FailureCode.MULTIPLE_SQL_BLOCKS
    end = text.find("```", start.end())
    if end == -1:
        return None, FailureCode.NO_SQL_EXTRACTED

    # Drop a leading bold header, preserving comments and internal newlines for the SQL parser.
    sql = re.sub(r"^\*\*.*\*\*", "", text[start.end() : end].strip()).strip()
    if not re.search(r"[a-z]", sql, re.IGNORECASE):
        return None, FailureCode.NO_SQL_EXTRACTED
    return sql, FailureCode.NONE


def extract_sql_from_response(text: str | None) -> str | None:
    """Extract a single fenced SQL query from final-answer text, or return ``None``."""
    return _parse_sql_answer(text)[0]


class BirdSqlResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    name: str = "bird_sql"
    bird_sql_dir: str = "resources_servers/bird_sql/.bird_sql"
    dialect: Literal["sqlite", "spark", "postgres", "mysql", "snowflake"] = "sqlite"
    # Which BIRD split's databases to verify against. ``train`` uses a different db_id set than dev, so pair it with
    # its own ``spark_warehouse_dir`` when ``dialect`` is ``spark`` (``snowflake_db_dir`` for ``snowflake``).
    split: Literal["dev", "train"] = "dev"
    spark_warehouse_dir: str = "resources_servers/bird_sql/.bird_sql/spark_warehouse"
    # ``dialect: postgres``: the grader connects with ``postgres_dsn`` (a read-only role). With ``postgres_admin_dsn``
    # set, startup loads any missing db_id and creates that role; without it, the data must already be loaded.
    # Dev and train db_ids differ, so both splits can share one database. Each server process keeps a pool of
    # ``max_concurrency`` connections, so the server needs ``max_connections`` above that times the processes.
    postgres_dsn: str = "postgresql://bird_reader@127.0.0.1:5432/bird"  # password via the DSN or PGPASSWORD
    postgres_admin_dsn: Optional[str] = None
    # ``dialect: postgres`` only. True when the gold SQL is itself PostgreSQL (a dataset written per dialect) and
    # runs on the same schema as the model's SQL; the data is loaded beforehand, so startup neither downloads BIRD
    # nor loads SQLite files, it only checks that ``_bird_meta.loaded`` lists some db_ids.
    postgres_gold: bool = False
    # ``dialect: mysql``: the grader connects with ``mysql_dsn`` (``mysql://user[:password]@host:port``, a SELECT-only
    # user). ``mysql_gold``, required for now, means the gold SQL is itself MySQL (a dataset written per dialect)
    # and runs on the same database as the model's SQL; the data is loaded beforehand (``setup_bird_mysql``).
    mysql_dsn: str = "mysql://bird_reader@127.0.0.1:3306"
    mysql_gold: bool = False
    # ``dialect: snowflake``: ``fakesnow`` is a local stand-in, built in ``snowflake_db_dir`` on first start (no
    # account). ``snowflake`` is a real account, already loaded, reached through ``snowflake_connection_name`` in the
    # connector's ``connections.toml`` (``None``: its default connection); see the README for its calibration.
    snowflake_engine: Literal["fakesnow", "snowflake"] = "fakesnow"
    snowflake_db_dir: str = "resources_servers/bird_sql/.bird_sql/snowflake"
    snowflake_connection_name: str | None = None
    max_concurrency: int = 32
    sql_execution_timeout_s: float = 30.0
    # Run the gold and the model's SQL in a fresh provider sandbox per verification instead of on this host. Names a
    # top-level sandbox block, such as `sandbox` from nemo_gym/sandbox/providers/<provider>/configs/<provider>.yaml,
    # or is an inline provider mapping. The server then downloads and opens no database itself and starts no Spark
    # session or PostgreSQL pool: ``bird_sql_dir``, ``split``, ``spark_warehouse_dir`` and the ``postgres_*`` DSNs are
    # not used, and ``max_concurrency`` caps the sandboxes running at once. Not with ``dialect: snowflake`` (refused
    # at startup).
    sandbox_provider: Optional[Union[str, Dict[str, Any]]] = None
    sandbox_config: SandboxVerificationConfig = Field(default_factory=SandboxVerificationConfig)
    # Where the sandbox (its image, or a volume mounted into it) holds the databases:
    # ``<sandbox_databases_dir>/<db_id>/<db_id>.sqlite``, which the gold query runs on in every dialect.
    sandbox_databases_dir: str = "/data/bird_sql/databases"
    # ``dialect: spark``: the image's Parquet copy, ``<sandbox_spark_warehouse_dir>/<db_id>/<table>/data.parquet``.
    sandbox_spark_warehouse_dir: str = "/data/bird_sql/spark_warehouse"
    # ``dialect: postgres``: the image's loaded PostgreSQL data directory, which the runner starts a server on, and
    # the read-only login the model's query runs as (the server listens on its local socket only).
    sandbox_postgres_data_dir: str = "/data/bird_sql/pgdata"
    sandbox_postgres_dsn: str = "postgresql://bird_reader@/bird?host=/var/run/postgresql"
    # ``dialect: mysql``: the image's loaded MySQL data directory, which the runner starts a server on (loopback
    # only), and the SELECT-only login the queries run as.
    sandbox_mysql_data_dir: str = "/data/bird_sql/mysql"
    sandbox_mysql_dsn: str = "mysql://bird_reader@127.0.0.1:3306"
    # Where the image holds gold results stored ahead of time (``build_sandbox_image.py --gold-queries``). A row
    # whose gold query has one runs only the model's query; any other row runs both, as without this setting.
    sandbox_gold_results_dir: str = "/data/bird_sql/gold_results"
    # Further attempts, each in a new sandbox, after a sandbox or its runner fails. The row is masked only when the
    # last attempt fails too. The queries are read from the row again, so a retry cannot change the outcome.
    sandbox_retries: int = Field(default=2, ge=0)


class BirdSqlVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    question: str
    gt_sql: str
    db_id: str
    difficulty: Optional[str] = None
    id: Optional[int] = None


class BirdSqlVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    question: str
    gt_sql: str
    db_id: str
    difficulty: Optional[str] = None
    id: Optional[int] = None
    model_output: str
    extracted_sql: Optional[str] = None
    had_codeblock: bool = False
    execution_match: bool = False
    failure_reason: Optional[FailureCode] = None


_THINK_OPEN = re.compile(r"\s*<think>")


def _strip_leading_reasoning(text: str, *, implicit_open: bool) -> str:
    """Skip consecutive reasoning sections without removing tags inside the visible answer."""
    offset = 0
    # Some chat templates supply the opening tag, as in BIRD's saved example rollouts.
    if implicit_open and not _THINK_OPEN.match(text):
        closing = re.search(r"^[ \t]*</think>[ \t]*\r?$", text, re.MULTILINE)
        if closing and "<think>" not in text[: closing.start()]:
            offset = closing.end()
    while opening := _THINK_OPEN.match(text, offset):
        end = text.find("</think>", opening.end())
        if end == -1:
            return ""
        offset = end + len("</think>")
    return text[offset:]


def _answer_texts(body: BirdSqlVerifyRequest) -> tuple[str, str]:
    """Keep the full model output for diagnostics and only grade the final assistant turn."""
    generated = []
    final = []
    explicit_final = False
    has_reasoning_item = False
    for item in body.response.output:
        if isinstance(item, NeMoGymResponseOutputMessage):
            parts = [part.text for part in item.content if part.type == "output_text"]
            generated.extend(parts)
            # Only the first explicit final marker starts a new answer. Later parts belong to it.
            if item.phase == "final_answer" and not explicit_final:
                final.clear()
                explicit_final = True
            if item.phase != "commentary":
                final.extend(parts)
        elif item.type == "reasoning":
            has_reasoning_item = True
        elif item.type != "compaction":
            # Harnesses may include tool calls, results and input messages in the trajectory.
            final.clear()
            explicit_final = False
            has_reasoning_item = False
    text = "".join(final)
    if not explicit_final:
        text = _strip_leading_reasoning(text, implicit_open=not has_reasoning_item)
    return "".join(generated), text


# Execution failures that are logged as they happen, with running totals, so a bad run can be spotted and stopped.
_EXECUTION_FAILURE_LABELS = {
    FailureCode.GOLD_EXECUTION_ERROR: "gold-sql-error",
    FailureCode.GOLD_EXECUTION_TIMEOUT: "gold-sql-timeout",
    FailureCode.EXECUTION_ERROR: "pred-sql-error",
    FailureCode.EXECUTION_TIMEOUT: "pred-sql-timeout",
    FailureCode.SANDBOX_ERROR: "sandbox-error",
}

# Per-rollout 0/1 scores reported next to accuracy, each over every rollout. Names are the metric names users see.
_FAILURE_SCORE_NAMES = (
    "no_sql",
    "multiple_sql_blocks",
    "gold-sql-timeout",
    "pred-sql-timeout",
    "sql-timeout",
    "gold-sql-error",
    "pred-sql-error",
    "sql_errors",
    "unclean",
)


class BirdSqlResourcesServer(SimpleResourcesServer):
    config: BirdSqlResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.config.dialect == "snowflake" and self.config.sandbox_provider is not None:
            raise ValueError(
                "dialect: snowflake cannot use sandbox_provider (its queries run on fakesnow on this host or on a "
                "Snowflake account, not in a sandbox); unset sandbox_provider"
            )
        if self.config.dialect == "mysql" and not self.config.mysql_gold:
            raise ValueError("dialect: mysql needs mysql_gold: true (BIRD is not loaded into MySQL)")
        if self.config.postgres_gold and self.config.dialect != "postgres":
            raise ValueError("postgres_gold needs dialect: postgres")
        if self.config.mysql_gold and self.config.dialect != "mysql":
            raise ValueError("mysql_gold needs dialect: mysql")
        gold_on_server = self.config.postgres_gold or self.config.mysql_gold
        self._semaphore = asyncio.Semaphore(self.config.max_concurrency)
        self._spark_sessions: Dict[str, Any] = {}
        self._verified_count = 0
        self._failure_counts: Dict[str, int] = {label: 0 for label in _EXECUTION_FAILURE_LABELS.values()}
        self._sandbox_target: Optional[Tuple[Dict[str, Any], Dict[str, str]]] = None
        if self.config.sandbox_provider is not None:
            # The databases live in the sandbox image: nothing to download, load or connect to on this host.
            self._databases_dir: Optional[Path] = None
            return
        base_dir = self._resolve_dir(self.config.bird_sql_dir)
        if gold_on_server:
            # The gold and the model's SQL both run on a server loaded beforehand: BIRD is neither downloaded nor
            # loaded, startup only checks that the server holds some db_ids.
            self._databases_dir = base_dir  # unused
            if self.config.mysql_gold:
                from resources_servers.bird_sql.setup_bird_mysql import check_mysql_loaded

                check_mysql_loaded(self.config.mysql_dsn)
            else:
                from resources_servers.bird_sql.setup_bird_postgres import check_postgres_loaded

                check_postgres_loaded(self.config.postgres_dsn)
                self._postgres = PostgresPool(self.config.postgres_dsn, self.config.max_concurrency)
            return
        if self.config.split == "train":
            self._databases_dir = ensure_bird_train(base_dir) / "train_databases"
        else:
            self._databases_dir = ensure_bird_sql(base_dir)
        if self.config.dialect == "spark":
            # Imported here so the default SQLite path needs neither pandas nor pyspark/JVM.
            from resources_servers.bird_sql.setup_bird_spark import ensure_bird_spark

            self._spark_sessions = ensure_bird_spark(
                self._databases_dir, self._resolve_dir(self.config.spark_warehouse_dir)
            )
        elif self.config.dialect == "postgres":
            # Imported here so the default SQLite path needs neither psycopg nor pandas.
            from resources_servers.bird_sql.setup_bird_postgres import check_bird_postgres, ensure_bird_postgres

            if self.config.postgres_admin_dsn:
                ensure_bird_postgres(self._databases_dir, self.config.postgres_admin_dsn, self.config.postgres_dsn)
            else:
                check_bird_postgres(self._databases_dir, self.config.postgres_dsn)
            self._postgres = PostgresPool(self.config.postgres_dsn, self.config.max_concurrency)
        elif self.config.dialect == "snowflake":
            # Imported here so the default SQLite path needs neither fakesnow nor pandas.
            from resources_servers.bird_sql import setup_bird_snowflake

            if self.config.snowflake_engine == "snowflake":
                self._snowflake = setup_bird_snowflake.check_bird_snowflake_account(
                    self._databases_dir, self.config.snowflake_connection_name, self.config.sql_execution_timeout_s
                )
            else:
                self._snowflake = setup_bird_snowflake.ensure_bird_snowflake(
                    self._databases_dir, self._resolve_dir(self.config.snowflake_db_dir)
                )

    @staticmethod
    def _resolve_dir(path: str) -> Path:
        p = Path(path)
        if not p.is_absolute():
            p = Path(__file__).parent.parent.parent / p
        return p

    def _db_path(self, db_id: str) -> Path:
        return self._databases_dir / db_id / f"{db_id}.sqlite"

    def _resolve_sandbox_target(self) -> Tuple[Dict[str, Any], Dict[str, str]]:
        """Provider config and sandbox metadata, resolved once (from the global config for a named provider)."""
        if self._sandbox_target is None:
            sandbox_provider = self.config.sandbox_provider
            named_configs = get_global_config_dict() if isinstance(sandbox_provider, str) else None
            provider = resolve_provider_config(sandbox_provider, named_configs)
            metadata = {
                **resolve_provider_metadata(sandbox_provider, named_configs),
                "nemo_gym_server": self.config.name,
            }
            self._sandbox_target = (provider, metadata)
        return self._sandbox_target

    async def _execute_and_compare_in_sandbox(
        self, body: "BirdSqlVerifyRequest", pred_sql: str
    ) -> Tuple[bool, Optional[str]]:
        """Grade in a fresh sandbox, trying again in a new one when the sandbox or its runner fails.

        Returns ``(match, error_tag)``. Raises ``SandboxVerificationError`` when the last attempt fails too, and
        ``ValueError`` when ``db_id`` cannot name a database.
        """
        db_path = sandbox_db_path(self.config.sandbox_databases_dir, body.db_id)
        gold_path = gold_result_path(self.config.sandbox_gold_results_dir, body.db_id, body.gt_sql)
        provider, metadata = self._resolve_sandbox_target()
        attempts = self.config.sandbox_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                # Held per attempt, so a retry queues behind other rows instead of adding to the sandboxes running.
                async with self._semaphore:
                    return await execute_and_compare_in_sandbox(
                        db_path=db_path,
                        gold_sql=body.gt_sql,
                        pred_sql=pred_sql,
                        timeout_s=self.config.sql_execution_timeout_s,
                        provider=provider,
                        config=self.config.sandbox_config,
                        metadata=metadata,
                        dialect=self.config.dialect,
                        db_id=body.db_id,
                        spark_warehouse_dir=self.config.sandbox_spark_warehouse_dir,
                        postgres_data_dir=self.config.sandbox_postgres_data_dir,
                        postgres_dsn=self.config.sandbox_postgres_dsn,
                        gold_result_path=gold_path,
                        mysql_data_dir=self.config.sandbox_mysql_data_dir,
                        mysql_dsn=self.config.sandbox_mysql_dsn,
                        gold_on_server=self.config.postgres_gold or self.config.mysql_gold,
                    )
            except SandboxVerificationError as e:
                if attempt == attempts:
                    raise
                logger.warning(
                    "BIRD sandbox verification failed on id=%s db_id=%s (%s), attempt %d of %d: %s",
                    body.id,
                    body.db_id,
                    e.failure_kind,
                    attempt,
                    attempts,
                    e,
                )
        raise AssertionError("unreachable")  # pragma: no cover

    async def verify(self, body: BirdSqlVerifyRequest) -> BirdSqlVerifyResponse:
        generated, final_answer = _answer_texts(body)

        base_payload = body.model_dump()
        for f in ("question", "gt_sql", "db_id", "difficulty", "id"):
            base_payload.pop(f, None)

        def _response(*, reward: float, execution_match: bool = False, **kwargs) -> BirdSqlVerifyResponse:
            return BirdSqlVerifyResponse(
                **base_payload,
                reward=reward,
                question=body.question,
                gt_sql=body.gt_sql,
                db_id=body.db_id,
                difficulty=body.difficulty,
                id=body.id,
                model_output=generated,
                execution_match=execution_match,
                **kwargs,
            )

        extracted_sql, failure_reason = _parse_sql_answer(final_answer)

        if extracted_sql is None:
            # Invalid answer format is a scored model error. Skip execution in every dialect.
            return observe_programmatic_grading(
                lambda: _response(
                    reward=0.0,
                    extracted_sql=None,
                    failure_reason=failure_reason,
                    had_codeblock=failure_reason == FailureCode.MULTIPLE_SQL_BLOCKS,
                )
            )

        def _verifier_failure(
            code: FailureCode,
            reason: str,
            cause: Optional[BaseException] = None,
            failure_kind: str = VERIFIER_ERROR,
        ) -> BirdSqlVerifyResponse:
            # The verifier failed, not the model: its query was never measured against the gold
            # result. The row keeps the answer and is masked under a typed kind rather than scored
            # as a wrong answer; the event joins the request's failure report so the collector can
            # group the outage. A stateless reverify can grade the saved answer once the cause is fixed.
            _observe_verifier_failure(reason, cause=cause, failure_kind=failure_kind)
            self._log_execution_failure(body, code)
            return _response(
                reward=0.0,
                mask_sample=True,
                failure_kind=failure_kind,
                failure_reason=code,
                extracted_sql=extracted_sql,
                had_codeblock=True,
            )

        if self.config.sandbox_provider is not None:
            return await self._verify_in_sandbox(body, extracted_sql, _response, _verifier_failure)

        db_path = self._db_path(body.db_id)
        # BIRD's gold always runs on SQLite; a gold written in PostgreSQL or MySQL runs on that server and needs no
        # file.
        gold_on_sqlite = not (self.config.postgres_gold or self.config.mysql_gold)
        if gold_on_sqlite and not db_path.is_file():
            # Checked before connecting: sqlite3.connect would create an empty database at this
            # path and then report the gold query as broken, hiding the missing data behind a
            # per-row execution error.
            logger.error("BIRD verify on id=%s: database %s is missing", body.id, db_path)
            return _verifier_failure(
                FailureCode.DATABASE_MISSING, f"BIRD database for db_id={body.db_id!r} is missing"
            )

        try:
            if self.config.dialect == "spark":
                match, _gold, _pred, err = await execute_and_compare_spark(
                    db_path=db_path,
                    session=self._spark_sessions[body.db_id],
                    gold_sql=body.gt_sql,
                    pred_sql=extracted_sql,
                    semaphore=self._semaphore,
                    timeout_s=self.config.sql_execution_timeout_s,
                )
            elif self.config.dialect == "postgres":
                match, _gold, _pred, err = await execute_and_compare_postgres(
                    db_path=db_path,
                    pool=self._postgres,
                    db_id=body.db_id,
                    gold_sql=body.gt_sql,
                    pred_sql=extracted_sql,
                    semaphore=self._semaphore,
                    timeout_s=self.config.sql_execution_timeout_s,
                    gold_on_postgres=self.config.postgres_gold,
                )
            elif self.config.dialect == "mysql":
                match, _gold, _pred, err = await execute_and_compare_mysql(
                    db_path=db_path,
                    dsn=self.config.mysql_dsn,
                    db_id=body.db_id,
                    gold_sql=body.gt_sql,
                    pred_sql=extracted_sql,
                    semaphore=self._semaphore,
                    timeout_s=self.config.sql_execution_timeout_s,
                    gold_on_mysql=self.config.mysql_gold,
                )
            elif self.config.dialect == "snowflake":
                match, _gold, _pred, err = await execute_and_compare_snowflake(
                    db_path=db_path,
                    snowflake=self._snowflake,
                    db_id=body.db_id,
                    gold_sql=body.gt_sql,
                    pred_sql=extracted_sql,
                    semaphore=self._semaphore,
                    timeout_s=self.config.sql_execution_timeout_s,
                )
            else:
                match, _gold, _pred, err = await execute_and_compare(
                    db_path=db_path,
                    gold_sql=body.gt_sql,
                    pred_sql=extracted_sql,
                    semaphore=self._semaphore,
                    timeout_s=self.config.sql_execution_timeout_s,
                )
        except SparkUnavailableError as e:
            logger.error("BIRD verify on id=%s db_id=%s: %s", body.id, body.db_id, e)
            return _verifier_failure(FailureCode.SPARK_UNAVAILABLE, "BIRD Spark session is unavailable", cause=e)
        except Exception as e:
            logger.exception("BIRD verify execution error on id=%s db_id=%s: %s", body.id, body.db_id, e)
            return _verifier_failure(FailureCode.UNKNOWN_ERROR, f"BIRD verifier crashed: {type(e).__name__}", cause=e)

        return self._grade_outcome(body, extracted_sql, match, err, _response, _verifier_failure)

    async def _verify_in_sandbox(
        self, body: BirdSqlVerifyRequest, extracted_sql: str, _response: Any, _verifier_failure: Any
    ) -> BirdSqlVerifyResponse:
        """``verify`` with both queries run in a fresh sandbox (``sandbox_provider``)."""
        try:
            match, err = await self._execute_and_compare_in_sandbox(body, extracted_sql)
        except SandboxVerificationError as e:
            # The sandbox or its runner failed on every attempt, not the model: mask the row under the provider's
            # failure kind (``provider_unavailable`` or ``verifier_error``) instead of scoring it.
            logger.error("BIRD sandbox verification failed on id=%s db_id=%s: %s", body.id, body.db_id, e)
            return _verifier_failure(
                FailureCode.SANDBOX_ERROR,
                f"BIRD sandbox verification failed ({e.failure_kind})",
                cause=e,
                failure_kind=e.failure_kind,
            )
        except ValueError as e:
            logger.error("BIRD verify on id=%s: %s", body.id, e)
            return _verifier_failure(FailureCode.DATABASE_MISSING, str(e), cause=e)
        if err == "database_missing":
            logger.error("BIRD verify on id=%s: the sandbox has no database for db_id=%s", body.id, body.db_id)
            return _verifier_failure(
                FailureCode.DATABASE_MISSING, f"BIRD database for db_id={body.db_id!r} is missing in the sandbox"
            )
        return self._grade_outcome(body, extracted_sql, match, err, _response, _verifier_failure)

    def _grade_outcome(
        self,
        body: BirdSqlVerifyRequest,
        extracted_sql: str,
        match: bool,
        err: Optional[str],
        _response: Any,
        _verifier_failure: Any,
    ) -> BirdSqlVerifyResponse:
        """Turn the outcome of running both queries (``match`` and the error tag) into the reply row."""
        if err == "gold_sql_error":
            # The ground-truth query could not run against its database (a corrupt or incomplete
            # database, a broken gold query): no model output can be measured until that is fixed.
            return _verifier_failure(
                FailureCode.GOLD_EXECUTION_ERROR, f"BIRD gold SQL failed to execute on db_id={body.db_id!r}"
            )
        if err == "gold_sql_timeout":
            return _verifier_failure(
                FailureCode.GOLD_EXECUTION_TIMEOUT, f"BIRD gold SQL timed out on db_id={body.db_id!r}"
            )

        def _grade() -> BirdSqlVerifyResponse:
            # The model's own query failing or timing out is its answer being wrong, as in the
            # official BIRD evaluator, so these stay scored zeros.
            if err == "pred_sql_error":
                execution_match, failure_reason = False, FailureCode.EXECUTION_ERROR
            elif err == "pred_sql_timeout":
                execution_match, failure_reason = False, FailureCode.EXECUTION_TIMEOUT
            else:
                execution_match = match
                failure_reason = FailureCode.NONE if match else FailureCode.RESULT_MISMATCH
            self._log_execution_failure(body, failure_reason)
            return _response(
                reward=1.0 if execution_match else 0.0,
                execution_match=execution_match,
                extracted_sql=extracted_sql,
                failure_reason=failure_reason,
                had_codeblock=True,
            )

        return observe_programmatic_grading(_grade)

    def _log_execution_failure(self, body: BirdSqlVerifyRequest, failure_reason: FailureCode) -> None:
        """Log each gold/pred SQL error or timeout as it happens, with running totals."""
        self._verified_count += 1
        label = _EXECUTION_FAILURE_LABELS.get(failure_reason)
        if label is None:
            return
        self._failure_counts[label] += 1
        totals = " ".join(f"{name}={count}" for name, count in self._failure_counts.items())
        logger.warning(
            "BIRD %s on id=%s db_id=%s | running totals over %d verified: %s",
            label,
            body.id,
            body.db_id,
            self._verified_count,
            totals,
        )

    @staticmethod
    def _score_fn(r: dict) -> Dict[str, float]:
        """Accuracy plus the failure-breakdown scores for one rollout; every score is 0/1.

        A failed LLM request is not scored here: it aborts the run (``route_failures_to_sidecar`` stays off), so
        every row seen is a completed rollout. A row without a ``failure_reason`` is counted ``unclean``.
        """
        reason = r.get("failure_reason")
        gold_timeout = reason == FailureCode.GOLD_EXECUTION_TIMEOUT
        pred_timeout = reason == FailureCode.EXECUTION_TIMEOUT
        gold_error = reason == FailureCode.GOLD_EXECUTION_ERROR
        pred_error = reason == FailureCode.EXECUTION_ERROR
        scores = {
            "accuracy": r.get("reward", 0.0) > 0,
            "no_sql": reason == FailureCode.NO_SQL_EXTRACTED,
            "multiple_sql_blocks": reason == FailureCode.MULTIPLE_SQL_BLOCKS,
            "gold-sql-timeout": gold_timeout,
            "pred-sql-timeout": pred_timeout,
            "sql-timeout": gold_timeout or pred_timeout,
            "gold-sql-error": gold_error,
            "pred-sql-error": pred_error,
            "sql_errors": gold_error or pred_error,
            # Clean = ran to a verdict: correct, or a well-formed query with a wrong answer.
            "unclean": reason not in (FailureCode.NONE, FailureCode.RESULT_MISMATCH),
        }
        return {name: float(value) for name, value in scores.items()}

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """BIRD metrics: overall pass@k + per-difficulty (simple/moderate/challenging) pass@k."""
        metrics, *_ = compute_pass_majority_metrics(
            tasks,
            score_fn=self._score_fn,
            answer_key="extracted_sql",
        )
        metrics.update(
            compute_subset_metrics(
                tasks,
                "difficulty",
                self._score_fn,
                "extracted_sql",
            )
        )
        rollouts = [r for task in tasks for r in task]
        scores = [self._score_fn(r) for r in rollouts]
        metrics["rollouts_count"] = len(rollouts)
        for name in _FAILURE_SCORE_NAMES:
            metrics[f"{name}_count"] = int(sum(score[name] for score in scores))
        logger.info(
            "BIRD run breakdown over %d rollouts: %s",
            len(rollouts),
            " ".join(f"{name}={metrics[f'{name}_count']}" for name in _FAILURE_SCORE_NAMES),
        )
        return metrics

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        key: Dict[str, Any] = {}
        for name in ("mean/input_tokens", "mean/output_tokens"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]

        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=["accuracy"]))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", score_names=["accuracy"]))
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=list(_FAILURE_SCORE_NAMES)))
        for name in ("rollouts", *_FAILURE_SCORE_NAMES):
            if f"{name}_count" in agent_metrics:
                key[f"{name}_count"] = agent_metrics[f"{name}_count"]

        for prefix in {k.split("/pass@")[0] for k in agent_metrics if "/pass@" in k and k[0].islower()}:
            key.update(highest_k_metrics(agent_metrics, f"{prefix}/pass@1[avg-of-{{k}}]", score_names=["accuracy"]))

        return key


if __name__ == "__main__":
    BirdSqlResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = BirdSqlResourcesServer.run_webserver()  # noqa: F401
