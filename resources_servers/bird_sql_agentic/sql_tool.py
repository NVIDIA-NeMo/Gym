# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only SQL execution used by the ``execute_sql`` tool.

Kept free of any server/framework code so it can be tested directly.
"""

import re
import sqlite3
import time
from pathlib import Path
from typing import Any


# Matches SELECT/WITH queries or strictly-formed PRAGMA table_info(<table_name>) calls.
ALLOWED_PREFIX = re.compile(
    r"^\s*(?:(?:select|with)\b|pragma\s+table_info\s*\(\s*"
    r"(?:'(?:''|[^'])+'|\"(?:\"\"|[^\"])+\"|`(?:``|[^`])+`|\[[^\]]+\]|[^\W\d][\w$]*)"
    r"\s*\)\s*$)",
    re.IGNORECASE,
)

_ALLOWED_AUTHORIZER_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
)
_BLOCKED_FUNCTIONS = frozenset(
    {
        "load_extension",
        "fts3_tokenizer",
        "edit",
        "writefile",
        "readfile",
        "zeroblob",
        "randomblob",
    }
)
_MIN_SQLITE_LIMIT_LENGTH = 1_048_576
_MAX_SQLITE_LIMIT_LENGTH = (1 << 31) - 1


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    source: str | None,
) -> int:
    """Allow only read-only query actions and ``PRAGMA table_info`` at the SQLite C layer."""
    if action == sqlite3.SQLITE_PRAGMA:
        return sqlite3.SQLITE_OK if (arg1 or "").lower() == "table_info" else sqlite3.SQLITE_DENY
    if action not in _ALLOWED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ and (arg1 or "").lower() == "dbstat":
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _clip_cell(cell: Any, max_cell_chars: int) -> Any:
    """Bound per-cell memory during streaming fetch while preserving format_rows truncation."""
    cap = max(0, max_cell_chars) + 1
    if isinstance(cell, bytes):
        return cell[: cap * 4].decode(errors="replace")[:cap]
    if isinstance(cell, str) and len(cell) > cap:
        return cell[:cap]
    return cell


def check_sql_allowed(sql: str) -> str | None:
    """Return an error message if ``sql`` is not allowed, else ``None``."""
    try:
        s = _strip_sql_comments(sql).strip()
    except ValueError as e:
        return str(e)
    if s.endswith(";"):
        s = s[:-1].strip()

    if not s:
        return "Empty query."

    if _has_unquoted_semicolon(s):
        return "Only one statement per call is allowed."

    if not ALLOWED_PREFIX.match(s):
        return "Only read-only SELECT, WITH, or PRAGMA table_info(...) queries are allowed."

    return None


def _has_unquoted_semicolon(sql: str) -> bool:
    """True if ``sql`` contains a ';' outside '...', "...", `...`, or [...]."""
    i = 0
    n = len(sql)
    quote: str | None = None
    while i < n:
        ch = sql[i]
        if quote:
            if ch == quote:
                if quote != "]" and i + 1 < n and sql[i + 1] == quote:
                    i += 2
                    continue
                quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == "[":
            quote = "]"
        elif ch == ";":
            return True
        i += 1
    return False


def _strip_sql_comments(sql: str) -> str:
    """Replace ``--`` and ``/* */`` comments with a space, leaving quoted text untouched."""
    out = []
    i = 0
    n = len(sql)
    state = "NORMAL"
    quote: str | None = None
    while i < n:
        ch = sql[i]
        two = sql[i : i + 2]

        if state == "NORMAL":
            if ch in ("'", '"', "`"):
                state = "STRING"
                quote = ch
                out.append(ch)
                i += 1
            elif ch == "[":
                state = "STRING"
                quote = "]"
                out.append(ch)
                i += 1
            elif two == "--":
                state = "LINE_COMMENT"
                out.append(" ")
                i += 2
            elif two == "/*":
                state = "BLOCK_COMMENT"
                out.append(" ")
                i += 2
            else:
                out.append(ch)
                i += 1

        elif state == "STRING":
            if ch == quote:
                if quote != "]" and i + 1 < n and sql[i + 1] == quote:
                    out.append(two)
                    i += 2
                    continue
                state = "NORMAL"
            out.append(ch)
            i += 1

        elif state == "LINE_COMMENT":
            if ch == "\n":
                state = "NORMAL"
                out.append(ch)
            i += 1

        else:  # BLOCK_COMMENT
            if two == "*/":
                state = "NORMAL"
                i += 2
            else:
                i += 1

    if state == "BLOCK_COMMENT":
        raise ValueError("Unclosed block comment.")

    return "".join(out)


def format_rows(
    columns: list[str], rows: list[tuple[Any, ...]], total_rows: int, max_rows: int, max_cell_chars: int
) -> dict[str, Any]:
    """Turn fetched rows into the (truncated) dict returned to the model."""
    result = {"columns": columns}
    rows = rows[: max(0, max_rows)]
    new_rows = []
    for row in rows:
        new_row = []
        for cell in row:
            if isinstance(cell, bytes):
                cell = cell.decode(errors="replace")
            if isinstance(cell, str) and len(cell) > max_cell_chars:
                cell = cell[:max_cell_chars] + "..."
            new_row.append(cell)
        new_rows.append(new_row)
    result["rows"] = new_rows
    result["total_rows"] = total_rows
    result["truncated"] = total_rows > len(new_rows)
    result["error"] = None
    return result


def run_readonly_query(
    db_path: Path,
    sql: str,
    timeout_s: float,
    max_rows: int,
    max_cell_chars: int,
    *,
    max_count_rows: int | None = None,
    max_sqlite_length: int | None = None,
) -> dict[str, Any]:
    """Run one allowed query on a read-only connection. Never raises for SQL problems.

    When ``max_count_rows`` is ``None`` (default), all remaining rows are counted up to ``timeout_s`` so
    ``total_rows`` matches exact result cardinality while fetched memory stays bounded to ``max(0, max_rows)`` rows.
    When an integer is supplied, post-preview counting stops after ``max(1, max_count_rows)`` additional rows
    (bounding ``total_rows`` at ``len(rows) + max(1, max_count_rows)`` when ``truncated`` is True).
    Negative ``max_rows`` values are treated as ``0`` preview rows.
    """
    error = check_sql_allowed(sql)
    if error:
        return {"error": error}

    try:
        uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    except (OSError, ValueError, sqlite3.Error) as e:
        return {"error": f"Could not open database: {e}"}

    try:
        conn.execute("PRAGMA query_only = ON")
        if hasattr(conn, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_LENGTH"):
            limit = (
                max_sqlite_length
                if max_sqlite_length is not None
                else max(max_cell_chars * 32, _MIN_SQLITE_LIMIT_LENGTH)
            )
            clamped_limit = min(max(1, limit), _MAX_SQLITE_LIMIT_LENGTH)
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, clamped_limit)
        conn.set_authorizer(_readonly_authorizer)

        deadline = time.monotonic() + timeout_s
        conn.text_factory = lambda b: b.decode(errors="replace")
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1_000)

        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description or []]
        rows: list[tuple[Any, ...]] = []
        for _ in range(max(0, max_rows)):
            row = cur.fetchone()
            if row is None:
                break
            rows.append(tuple(_clip_cell(cell, max_cell_chars) for cell in row))
        # Count remaining rows (all by default for exact total_rows, or capped via max_count_rows).
        count_cap = None if max_count_rows is None else max(1, max_count_rows)
        count = 0
        for _ in cur:
            count += 1
            if count_cap is not None and count >= count_cap:
                break
        total_rows = len(rows) + count
    except (sqlite3.Error, ValueError) as e:
        if "interrupted" in str(e):
            return {"error": f"Query timed out after {timeout_s:g} seconds."}
        return {"error": f"SQL error: {e}"}
    finally:
        conn.close()

    return format_rows(columns, rows, total_rows, max_rows, max_cell_chars)
