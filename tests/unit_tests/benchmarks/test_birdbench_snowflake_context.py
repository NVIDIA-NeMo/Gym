# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Snowflake dialect's ``sql_context`` (``benchmarks/birdbench/build_db_values.py``).

A copy of ``TestDbHandleSnowflake`` in ``benchmarks/birdbench/tests/test_build_db_values.py``, here because CI runs
only ``tests/``. Keep the two in step. The BM25 value retriever is stubbed out here: it needs ``bm25s`` and ``nltk``,
which the core test environment doesn't have, and the assertions check only the schema rendering (names, quoting,
types and keys). The original runs with the real retriever wherever those are installed.
"""

import sqlite3

from benchmarks.birdbench import build_db_values


def test_snowflake_sql_context_is_qualified_double_quoted_and_uses_bird_names_and_snowflake_types(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(build_db_values, "_build_retriever", lambda corpus: None)
    db_path = tmp_path / "school" / "school.sqlite"
    db_path.parent.mkdir()
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE Students (StudentID INTEGER PRIMARY KEY, Name TEXT, `Free Meal (K-12)` REAL)")
    conn.execute(
        "CREATE TABLE notes (StudentID INTEGER, dirty INTEGER, FOREIGN KEY (StudentID) REFERENCES Students(StudentID))"
    )
    conn.execute("INSERT INTO Students VALUES (1, 'Alice', 1.5)")
    conn.execute("INSERT INTO notes VALUES (1, 'oops')")  # non-numeric data in an INTEGER column
    conn.commit()

    handle = build_db_values.DbHandle(conn.cursor(), tmp_path, dialect="snowflake", db_id="school")
    context = handle.sql_context_for_question("What is Alice's meal count?")
    conn.close()

    # Tables and columns keep BIRD's names, as loaded (quoted, so case-sensitive on Snowflake).
    assert '- "school"."Students":' in context and '- "school"."notes":' in context
    assert '  - "StudentID":\n      data_type: NUMBER(38,0) (primary key)' in context
    assert '  - "Name":\n      data_type: VARCHAR' in context
    assert '  - "Free Meal (K-12)":\n      data_type: FLOAT' in context
    assert '  - "dirty":\n      data_type: VARCHAR' in context  # fell back to string when loaded
    assert '- "school"."notes"."StudentID" = "school"."Students"."StudentID"' in context
