# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The benchmark's preparation (benchmarks/btf3_open/prepare.py), run in this server's venv as `prepare_project` runs
it, against the tiny made-up release."""

import json
from pathlib import Path

import pandas as pd
import pytest
from futuresearch_btf import Release, schemas

from benchmarks.btf3_open import prepare
from nemo_gym import PARENT_DIR

from .made_up_release import MADE_UP_CANARY, QUESTION_ID


@pytest.fixture
def made_up_counts(monkeypatch) -> None:
    # The made-up release has 2 questions, 1 of them YES; BTF-3 open has 216, 67 of them YES.
    monkeypatch.setattr(prepare, "EXPECTED_QUESTIONS", 2)
    monkeypatch.setattr(prepare, "EXPECTED_YES", 1)


@pytest.mark.parametrize("closed_book", [False, True])
def test_rows_carry_upstreams_prompt_and_tools_and_no_answer(release: Path, made_up_counts, closed_book: bool) -> None:
    rows = prepare.rows(release, closed_book=closed_book)
    upstream = Release(release)

    assert [row["verifier_metadata"]["question_id"] for row in rows] == upstream.question_ids()
    row = rows[0]
    assert row["task_id"] == QUESTION_ID
    system, user = upstream.prompt(QUESTION_ID, closed_book=closed_book)
    assert row["responses_create_params"]["input"] == [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    assert row["responses_create_params"]["tools"] == schemas("openai-responses", closed_book=closed_book, toolset=3)
    assert [tool["name"] for tool in row["responses_create_params"]["tools"]] == (
        ["submit_forecast"] if closed_book else ["search", "read_page", "submit_forecast"]
    )
    assert row["verifier_metadata"] == {
        "question_id": QUESTION_ID,
        "resolution": 1.0,
        "present_date": "2030-05-01 00:00:00",
        "closed_book": closed_book,
        "release_index": 0,
        "release_questions": 2,
        "questions_revision": prepare.QUESTIONS_REVISION,
        "corpus_revision": None if closed_book else prepare.CORPUS_REVISION,
        "canary": MADE_UP_CANARY,
    }
    assert [row["verifier_metadata"]["release_index"] for row in rows] == [0, 1]
    # The resolution's explanation never reaches the model.
    assert "Made up." not in json.dumps(row["responses_create_params"])


def test_a_release_that_does_not_match_the_pin_is_refused(release: Path) -> None:
    with pytest.raises(ValueError, match="216 binary questions"):
        prepare.rows(release, closed_book=True)


def test_a_corpus_that_still_holds_a_removed_page_is_refused(release: Path) -> None:
    pages = release / "corpus" / "pages.parquet"
    prepare.check_removals(pages, pd.DataFrame(columns=["doc_id", "revision", "date", "category"]))
    prepare.check_removals(pages, pd.DataFrame({"doc_id": ["99999999-dddd-4ddd-8ddd-999999999999"]}))
    with pytest.raises(ValueError, match="still holds 1 removed page"):
        prepare.check_removals(pages, pd.DataFrame({"doc_id": ["11111111-aaaa-4aaa-8aaa-111111111111"]}))
    with pytest.raises(ValueError, match="no doc_id column"):
        prepare.check_removals(pages, pd.DataFrame({"url": ["https://example.gov/x"]}))


def test_a_release_without_its_canary_is_refused(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# No canary here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no canary line"):
        prepare.canary(tmp_path)


def test_the_release_folder_is_under_the_repository_root_unless_absolute(tmp_path: Path) -> None:
    # The Resources Server resolves release_dir the same way, so one config value moves both.
    assert prepare.resolve_release_dir(prepare.RELEASE_DIR) == PARENT_DIR / "benchmarks/btf3_open/data/release"
    assert prepare.resolve_release_dir(str(tmp_path)) == tmp_path
