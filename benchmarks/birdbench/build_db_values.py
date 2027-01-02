# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

### Code provenance: the word n-gram query construction and the BM25 retrieval of column values are adapted from OmniSQL
### (RUCKBReasoning/OmniSQL), train_and_evaluate/process_dataset.py at commit a66d732010c89fac4353488d1c59e0b06f92b742:
### https://github.com/RUCKBReasoning/OmniSQL/blob/a66d732010c89fac4353488d1c59e0b06f92b742/train_and_evaluate/process_dataset.py
### License: Apache-2.0. The OmniSQL repository has no LICENSE file; its maintainers state the code is Apache-2.0 in
### https://github.com/RUCKBReasoning/OmniSQL/issues/25#issuecomment-2820187402

"""Schema introspection, BM25 retrieval, and ``sql_context`` rendering for ``prepare.py``.

BM25 search over each database's distinct column values uses ``bm25s`` (pure-Python,
numpy/scipy-backed, no JVM) -- each database's index is built in-memory and used
immediately, with nothing persisted to disk ahead of time.

Per database, two sources of "interesting" column values feed into the example values shown
per column:
- A baseline sample (``_sample_table_values``): a couple of distinct values per column,
  independent of any question, computed once per database.
- Per-question BM25 hits (``_relevant_hits_for_question``): column values whose text
  substring-matches the question well.

``sql_context`` itself is a per-table, per-column schema (data type, description, example
values) followed by a "#### Foreign key" section -- see ``build_sql_context``.

Requires ``bm25s`` and ``nltk`` (``uv sync --locked --project benchmarks/birdbench``, see benchmarks/birdbench/README.md).
"""

import json
import re
import sqlite3
from pathlib import Path
from sqlite3 import Cursor
from typing import Any, Callable, Dict, List, Optional, Tuple


_VALUE_MAX_LEN = 40
_SAMPLE_VALUES_PER_COLUMN = 2  # baseline sample size per column, independent of any question
_NGRAM_MAX_N = 8
_TOP_K_RETRIEVE = 10
_TOP_K_KEEP = 20
_SCORE_THRESHOLD = 0.85
_MAX_VALUES_PER_COLUMN = 6


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------------------
# Schema introspection
# --------------------------------------------------------------------------------------


def _table_names(cur: Cursor) -> List[str]:
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    return [name for (name,) in cur.fetchall() if name != "sqlite_sequence"]


def _column_types(cur: Cursor, table_name: str) -> Dict[str, str]:
    """{column_name: declared SQLite type}, e.g. "TEXT", "INTEGER", "REAL"."""
    cur.execute(f"PRAGMA table_info('{table_name}')")
    return {row[1]: row[2] for row in cur.fetchall()}


def _primary_key_columns(cur: Cursor, table_name: str) -> set:
    cur.execute(f"PRAGMA table_info('{table_name}')")
    return {row[1] for row in cur.fetchall() if row[5]}  # row[5] = pk (0 if not, else its position in the PK)


def _all_foreign_keys(
    cur: Cursor,
    table_names: List[str],
    column_ref: Callable[[str, str], str] = lambda table, column: f"{table}.{column}",
) -> List[str]:
    """["table.from_col = ref_table.to_col", ...] across every table in this database.

    ``column_ref(table, column)`` renders one side of each pair (plain ``table.column`` by default).

    A key declared without referenced columns (``REFERENCES parent``) refers to the parent's primary key, and
    ``foreign_key_list`` reports its ``to`` column as None; each column of such a key is paired with the parent's
    primary-key column at the same position. A key that can't be resolved that way (a parent without a primary key, or
    one with a different number of columns) is left out rather than shown with a ``None`` column.
    """
    foreign_keys: List[str] = []
    for table_name in table_names:
        cur.execute(f"PRAGMA foreign_key_list('{table_name}')")
        rows = cur.fetchall()
        key_sizes: dict[int, int] = {}
        for row in rows:
            key_sizes[row[0]] = key_sizes.get(row[0], 0) + 1
        for row in rows:
            key_id, seq, ref_table, from_col, to_col = row[0], row[1], row[2], row[3], row[4]
            if to_col is None:
                parent_key = _primary_key_in_order(cur, ref_table)
                if len(parent_key) != key_sizes[key_id]:
                    continue
                to_col = parent_key[seq]
            foreign_keys.append(f"{column_ref(table_name, from_col)} = {column_ref(ref_table, to_col)}")
    return foreign_keys


def _primary_key_in_order(cur: Cursor, table_name: str) -> list[str]:
    """The table's primary-key columns in key order (``table_info``'s ``pk`` field is each column's position)."""
    # A bound parameter: a parent named only in a REFERENCES clause may hold any character, quotes included.
    cur.execute("SELECT name, pk FROM pragma_table_info(?)", (table_name,))
    return [name for name, pk in sorted((row for row in cur.fetchall() if row[1]), key=lambda row: row[1])]


# --------------------------------------------------------------------------------------
# BIRD's column descriptions (database_description/<table>.csv)
# --------------------------------------------------------------------------------------

_CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _clean_text(text: str) -> str:
    """Strip C0/C1 control characters and collapse whitespace/newlines to single spaces.

    BIRD's CSVs occasionally contain mojibake control characters (e.g. U+0095) where a
    bullet-point separator clearly was intended -- pure noise in a model-facing prompt, not
    a case of guessing at data meaning, so safe to clean up rather than pass through verbatim.
    """
    return " ".join(_CONTROL_CHARS_PATTERN.sub(" ", text).split())


def _read_description_rows(description_dir: Path, table_name: str):
    """Yields ``(original_column_name, column_name, column_description, value_description)``
    from BIRD's ``database_description/<table>.csv``, one tuple per row with a non-blank
    ``original_column_name`` (the real, queryable SQLite identifier -- used to align CSV rows
    to actual columns).
    """
    csv_path = description_dir / f"{table_name}.csv"
    if not csv_path.exists():
        return

    import csv as csv_module

    # BIRD's CSVs aren't all clean UTF-8 -- replace undecodable bytes rather than crash.
    with open(csv_path, encoding="utf-8-sig", errors="replace", newline="") as f:
        for row in csv_module.DictReader(f):
            original_column_name = (row.get("original_column_name") or "").strip()
            if not original_column_name:
                continue
            yield (
                original_column_name,
                _clean_text(row.get("column_name") or ""),
                _clean_text(row.get("column_description") or ""),
                _clean_text(row.get("value_description") or ""),
            )


# Aliases accepted by the ``dscp`` field-selection string (e.g. ``"name,col_dscp"``), each mapped
# to a resolver that picks its raw text out of a ``(column_name, column_description,
# value_description)`` tuple. Most aliases are a straight field lookup; ``name_or_col_dscp`` is a
# fallback (name if non-blank, else description) kept only to reproduce the pre-``dscp`` behavior
# (``column_name or column_description``), which always emitted exactly one of the two fields,
# never both -- unlike ``"name,col_dscp"``, which concatenates both when both are non-blank.
_DSCP_FIELD_RESOLVERS = {
    "name": lambda parts: parts[0],
    "col_dscp": lambda parts: parts[1],
    "val_dscp": lambda parts: parts[2],
    "name_or_col_dscp": lambda parts: parts[0] or parts[1],
}


def parse_dscp_fields(dscp: str) -> List[str]:
    """Parses a comma-separated ``dscp`` string (e.g. ``"name,col_dscp"``) into an ordered list
    of field aliases, validating each against ``_DSCP_FIELD_RESOLVERS``.
    """
    fields = [field.strip() for field in dscp.split(",") if field.strip()]
    if not fields:
        raise ValueError(f"dscp must name at least one field from {sorted(_DSCP_FIELD_RESOLVERS)}, got {dscp!r}")
    unknown = [field for field in fields if field not in _DSCP_FIELD_RESOLVERS]
    if unknown:
        raise ValueError(f"Unknown dscp field(s) {unknown} in {dscp!r}; valid fields: {sorted(_DSCP_FIELD_RESOLVERS)}")
    return fields


def _combine_description(fields: List[str], parts: Tuple[str, str, str]) -> str:
    """Concatenates ``parts`` (``(column_name, column_description, value_description)``) in the
    order given by ``fields``, dropping any blank part and appending a period to each kept part
    that doesn't already end with one, so the result reads as prose.
    """
    segments: List[str] = []
    for field in fields:
        value = _DSCP_FIELD_RESOLVERS[field](parts).strip()
        if not value:
            continue
        if not value.endswith("."):
            value += "."
        segments.append(value)
    return " ".join(segments)


def _column_descriptions(description_dir: Path, table_name: str, dscp_fields: List[str]) -> Dict[str, str]:
    """{original_column_name: description}, built by concatenating the CSV's ``column_name``,
    ``column_description``, and/or ``value_description`` fields in ``dscp_fields`` order -- see
    ``_combine_description``.
    """
    return {
        original: _combine_description(dscp_fields, (column_name, column_description, value_description))
        for original, column_name, column_description, value_description in _read_description_rows(
            description_dir, table_name
        )
    }


# --------------------------------------------------------------------------------------
# Value sources: baseline per-column sample + per-question BM25 retrieval
# --------------------------------------------------------------------------------------


def _collect_column_values(
    cur: Cursor, table_names: List[str], limit_per_column: Optional[int] = None
) -> List[Dict[str, str]]:
    """Distinct, non-numeric, short string values from every column -- the BM25 corpus.

    ``limit_per_column`` caps each column's ``SELECT DISTINCT`` scan (default: unbounded). Useful on very large
    databases (e.g. BIRD train, multi-GB), where the full scan dominates runtime.
    """
    limit_clause = f" LIMIT {int(limit_per_column)}" if limit_per_column else ""
    corpus: List[Dict[str, str]] = []
    for table_name in table_names:
        for column_name in _column_types(cur, table_name):
            try:
                cur.execute(
                    f'SELECT DISTINCT "{column_name}" FROM "{table_name}" WHERE "{column_name}" IS NOT NULL{limit_clause};'
                )
            except sqlite3.OperationalError:
                continue
            for (value,) in cur.fetchall():
                if not isinstance(value, str) or _is_number(value):
                    continue
                if 0 < len(value) <= _VALUE_MAX_LEN:
                    corpus.append({"table": table_name, "column": column_name, "contents": value})
    return corpus


def _sample_table_values(cur: Cursor, table_names: List[str]) -> Dict[Tuple[str, str], List[Any]]:
    """A couple of distinct values per column, independent of any question.

    Computed once per database, not re-run per question.
    """
    sampled: Dict[Tuple[str, str], List[Any]] = {}
    for table_name in table_names:
        for column_name in _column_types(cur, table_name):
            cur.execute(
                f"""
                SELECT "{column_name}" FROM (
                    SELECT DISTINCT "{column_name}" FROM "{table_name}"
                    WHERE "{column_name}" IS NOT NULL AND "{column_name}" != ''
                ) LIMIT {_SAMPLE_VALUES_PER_COLUMN};
                """
            )
            values = [row[0] for row in cur.fetchall()]
            # Truncate long strings so an oversized sampled value doesn't itself balloon
            # the shown row/prompt.
            values = [v[:_VALUE_MAX_LEN] if isinstance(v, str) else v for v in values]
            if values:
                sampled[(table_name, column_name)] = values
    return sampled


def _obtain_n_grams(text: str, max_n: int) -> List[str]:
    """Word n-grams via nltk's tokenizer -- unlike a bare word-regex, nltk keeps punctuation
    as its own token, which matters here: BIRD's evidence hints are full of literal
    single-character values ("bond_type = '#'"), and a word-only tokenizer would silently
    drop the very tokens retrieval needs to find them.
    """
    import nltk
    from nltk import ngrams
    from nltk.tokenize import word_tokenize

    # nltk >=3.8.2 needs the newer "punkt_tab" resource; older nltk (e.g. pinned to stay
    # compatible with an older Python) only knows the classic "punkt" resource, and can raise
    # a raw OSError (not the usual LookupError) when asked to look up "punkt_tab" at all.
    # Probe both defensively rather than hard-requiring one -- a failed *check* here shouldn't
    # block tokenization if a compatible resource is already installed.
    for resource in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
            break
        except Exception:
            try:
                nltk.download(resource, quiet=True)
                break
            except Exception:
                continue

    tokens = word_tokenize(text)
    return [" ".join(gram) for n in range(1, max_n + 1) for gram in ngrams(tokens, n)]


def _substring_match_percentage(query: str, target: str) -> float:
    """What fraction of ``query`` is covered by its longest substring found in ``target``."""
    query, target = query.lower(), target.lower()
    best = 0
    for i in range(len(query)):
        for j in range(i + 1, len(query) + 1):
            if query[i:j] in target:
                best = max(best, j - i)
    return best / len(query) if query else 0.0


def _build_retriever(corpus: List[Dict[str, str]]):
    import bm25s

    corpus_tokens = bm25s.tokenize([c["contents"] for c in corpus], stopwords=None, show_progress=False)
    retriever = bm25s.BM25(corpus=corpus)
    retriever.index(corpus_tokens, show_progress=False)
    return retriever


def _retrieve_hits_for_queries(retriever, queries: List[str]) -> Dict[str, List[Dict[str, str]]]:
    import bm25s

    unique_queries = list(dict.fromkeys(queries))
    if not unique_queries:
        return {}

    k = min(_TOP_K_RETRIEVE, len(retriever.corpus))
    query_tokens = bm25s.tokenize(unique_queries, stopwords=None, show_progress=False)
    results, _scores = retriever.retrieve(query_tokens, k=k, show_progress=False)

    query_to_hits: Dict[str, List[Dict[str, str]]] = {}
    for row_idx, query in enumerate(unique_queries):
        hits = [results[row_idx, col] for col in range(results.shape[1])]
        seen = set()
        deduped = []
        for hit in hits:
            key = (hit["table"], hit["column"], hit["contents"])
            if key not in seen:
                seen.add(key)
                deduped.append(hit)
        query_to_hits[query] = deduped
    return query_to_hits


def _relevant_hits_for_question(retriever, question: str) -> List[Dict[str, str]]:
    """BM25 hits whose text substring-matches ``question`` well, deduped and capped."""
    queries = _obtain_n_grams(question, _NGRAM_MAX_N) + [question]
    query_to_hits = _retrieve_hits_for_queries(retriever, queries)

    candidates: List[Dict[str, str]] = []
    seen = set()
    for query in queries:
        for hit in query_to_hits.get(query, []):
            key = (hit["table"], hit["column"], hit["contents"])
            if key not in seen:
                seen.add(key)
                candidates.append(hit)

    scored = []
    for idx, hit in enumerate(candidates):
        score = _substring_match_percentage(hit["contents"], question)
        if score > _SCORE_THRESHOLD:
            scored.append((score, len(hit["contents"]), idx, hit))
    scored.sort(key=lambda s: s[:3], reverse=True)
    return [hit for *_rest, hit in scored[:_TOP_K_KEEP]]


def _select_column_values(
    sampled_values: Dict[Tuple[str, str], List[Any]],
    relevant_hits: List[Dict[str, str]],
) -> Dict[Tuple[str, str], List[Any]]:
    """Per-column example values: relevant hits first (question-specific, so they should
    survive the cap), then baseline samples filling any remaining room, deduped, capped at
    ``_MAX_VALUES_PER_COLUMN``.
    """
    values_by_column: Dict[Tuple[str, str], List[Any]] = {}
    for hit in relevant_hits:
        key = (hit["table"], hit["column"])
        bucket = values_by_column.setdefault(key, [])
        if hit["contents"] not in bucket:
            bucket.append(hit["contents"])
    for key, values in sampled_values.items():
        bucket = values_by_column.setdefault(key, [])
        for value in values:
            if value not in bucket:
                bucket.append(value)
    return {key: values[:_MAX_VALUES_PER_COLUMN] for key, values in values_by_column.items()}


# --------------------------------------------------------------------------------------
# sql_context rendering
# --------------------------------------------------------------------------------------


def _render_scalar(value: Any) -> str:
    """Emit ``value`` unquoted unless quoting is genuinely necessary (embedded newline, empty
    string, or leading/trailing whitespace that plain rendering would silently drop) -- see
    ``build_sql_context``'s docstring for why this doesn't just defer to a YAML dumper.
    """
    if not isinstance(value, str):
        return str(value)
    if value == "" or "\n" in value or value != value.strip():
        return json.dumps(value)
    return value


def build_sql_context(
    table_names: List[str],
    column_types_by_table: Dict[str, Dict[str, str]],
    primary_keys_by_table: Dict[str, set],
    descriptions_by_table: Dict[str, Dict[str, str]],
    values_by_column: Dict[Tuple[str, str], List[Any]],
    foreign_keys: List[str],
    table_label: Callable[[str], str] = lambda table: table,
    column_label: Callable[[str], str] = lambda column: column,
) -> str:
    """Per-table, per-column schema, plus a trailing "#### Foreign key" section:

        #### Tables
        - column_name:
            data_type: TEXT (primary key)
            description: ...
            values:
            - value1
            - value2

        #### Foreign key
        - table1.column1 = table2.column2

    "(primary key)" is appended to ``data_type`` only for actual primary-key columns --
    matches how SQL DDL itself writes it (``TYPE PRIMARY KEY``, right after the type) -- rather
    than a separate ``is primary: true/false`` field that would otherwise say "false" on every
    non-PK column, needlessly inflating every table's token count.

    The "#### Tables"/"#### Foreign key" headers keep the foreign-key list visually and
    structurally separate from the table list, rather than appearing as just another
    same-level list entry that could be mistaken for a table.

    Hand-formatted rather than rendered via ``yaml.safe_dump``: a real YAML dumper would
    quote-and-escape any scalar containing ``": "`` (common in these descriptions, e.g.
    "commonsense evidence: ..."), which is unnecessary since nothing downstream parses this
    text as YAML. Quoting here is minimal -- only when a value would otherwise be ambiguous or
    malformed on the page (an embedded newline, an empty value, or stray leading/trailing
    whitespace).

    ``table_label``/``column_label`` render how each table/column name is displayed (bare by default; the
    Spark dialect shows backtick-quoted, schema-qualified names).
    """
    lines: List[str] = ["#### Tables"]
    for table_name in table_names:
        lines.append(f"- {table_label(table_name)}:")
        pk_columns = primary_keys_by_table.get(table_name, set())
        for column_name, data_type in column_types_by_table[table_name].items():
            description = descriptions_by_table.get(table_name, {}).get(column_name, "")
            values = values_by_column.get((table_name, column_name), [])
            type_display = f"{data_type} (primary key)" if column_name in pk_columns else data_type
            lines.append(f"  - {column_label(column_name)}:")
            lines.append(f"      data_type: {type_display}")
            lines.append(f"      description: {_render_scalar(description)}")
            lines.append("      values:")
            lines.extend(f"      - {_render_scalar(v)}" for v in values)
    if foreign_keys:
        lines.append("")
        lines.append("#### Foreign key")
        lines.extend(f"- {fk}" for fk in foreign_keys)
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------


class DbHandle:
    """Everything needed to answer questions against one database, computed once."""

    def __init__(
        self,
        cur: Cursor,
        description_dir: Path,
        dscp: str = "name_or_col_dscp",
        dialect: str = "sqlite",
        db_id: Optional[str] = None,
        corpus_limit_per_column: Optional[int] = None,
    ):
        """``dialect="spark"`` (needs ``db_id``) renders the schema for Spark SQL: schema-qualified, backtick-quoted
        table headings (named as Spark loads them, see ``setup_bird_spark.spark_table_name``) and column names, and
        the Spark column types the ``bird_sql`` server will actually load. ``dialect="postgres"`` does the same with
        double quotes, the PostgreSQL column types and the column names as loaded (lower case; see
        ``setup_bird_postgres.postgres_column_name``).
        ``corpus_limit_per_column`` bounds the BM25 corpus scan per column (see ``_collect_column_values``).
        """
        if dialect not in ("sqlite", "spark", "postgres"):
            raise ValueError(f"Unsupported dialect {dialect!r}; expected 'sqlite', 'spark' or 'postgres'")
        if dialect != "sqlite" and not db_id:
            raise ValueError(f"dialect={dialect!r} requires db_id (the schema name)")
        self.cur = cur
        self.dialect = dialect
        self._table_name: Callable[[str], str] = lambda table: table
        self.db_id = db_id
        self._column_name: Callable[[str], str] = lambda column: column
        self.table_names = _table_names(cur)
        self.column_types_by_table = {t: _column_types(cur, t) for t in self.table_names}
        if dialect == "spark":
            # Imported here: only the Spark dialect needs pandas/pyarrow.
            from resources_servers.bird_sql.setup_bird_spark import spark_column_types, spark_table_name

            self._table_name = spark_table_name

            sqlite_path = Path(cur.execute("PRAGMA database_list").fetchall()[0][2])
            self.column_types_by_table = spark_column_types(sqlite_path)
        elif dialect == "postgres":
            # Imported here: only the PostgreSQL dialect needs pandas/psycopg.
            from resources_servers.bird_sql.setup_bird_postgres import postgres_column_name, postgres_column_types

            sqlite_path = Path(cur.execute("PRAGMA database_list").fetchall()[0][2])
            self.column_types_by_table = postgres_column_types(sqlite_path)
            # _all_foreign_keys resolves a key on the parent's primary key to its columns, so a None column no longer
            # reaches here; it would pass through unchanged.
            self._column_name = lambda column: column if column is None else postgres_column_name(column)
        dscp_fields = parse_dscp_fields(dscp)
        self.descriptions_by_table = {
            t: _column_descriptions(description_dir, t, dscp_fields) for t in self.table_names
        }
        self.primary_keys_by_table = {t: _primary_key_columns(cur, t) for t in self.table_names}
        self.foreign_keys = _all_foreign_keys(cur, self.table_names, self._column_ref)
        self.sampled_values = _sample_table_values(cur, self.table_names)
        corpus = _collect_column_values(cur, self.table_names, corpus_limit_per_column)
        self.retriever = _build_retriever(corpus) if corpus else None

    def _quote(self, name: str) -> str:
        return f"`{name}`" if self.dialect == "spark" else f'"{name}"'

    def _column_ref(self, table: str, column: str) -> str:
        if self.dialect != "sqlite":
            table_name, column_name = self._table_name(table), self._column_name(column)
            return f"{self._quote(self.db_id)}.{self._quote(table_name)}.{self._quote(column_name)}"
        return f"{table}.{column}"

    def relevant_hits_for_question(self, question: str) -> List[Dict[str, str]]:
        return _relevant_hits_for_question(self.retriever, question) if self.retriever else []

    def sql_context_for_question(self, question: str) -> str:
        relevant_hits = self.relevant_hits_for_question(question)
        values_by_column = _select_column_values(self.sampled_values, relevant_hits)
        return build_sql_context(
            self.table_names,
            self.column_types_by_table,
            self.primary_keys_by_table,
            self.descriptions_by_table,
            values_by_column,
            self.foreign_keys,
            **self._labels(),
        )

    def _labels(self) -> Dict[str, Callable[[str], str]]:
        if self.dialect != "sqlite":
            return {
                "table_label": lambda table: f"{self._quote(self.db_id)}.{self._quote(self._table_name(table))}",
                "column_label": lambda column: self._quote(self._column_name(column)),
            }
        return {}
