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

from .made_up_release import QUESTION_ID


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
        "release_questions": 2,
    }
    # The resolution's explanation never reaches the model.
    assert "Made up." not in json.dumps(row["responses_create_params"])


def test_a_release_that_does_not_match_the_pin_is_refused(release: Path) -> None:
    with pytest.raises(ValueError, match="216 binary questions"):
        prepare.rows(release, closed_book=True)


def test_a_corpus_that_still_holds_a_removed_page_is_refused(release: Path, tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "pages.parquet").write_bytes((release / "corpus" / "pages.parquet").read_bytes())

    pd.DataFrame({"doc_id": ["99999999-dddd-4ddd-8ddd-999999999999"]}).to_csv(corpus / "removals.csv", index=False)
    prepare.check_removals(corpus)

    pd.DataFrame({"doc_id": ["11111111-aaaa-4aaa-8aaa-111111111111"]}).to_csv(corpus / "removals.csv", index=False)
    with pytest.raises(ValueError, match="still holds 1 removed page"):
        prepare.check_removals(corpus)

    pd.DataFrame({"url": ["https://example.gov/x"]}).to_csv(corpus / "removals.csv", index=False)
    with pytest.raises(ValueError, match="no doc_id column"):
        prepare.check_removals(corpus)


def test_the_release_folder_can_be_shared(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv(prepare.RELEASE_DIR_ENV, raising=False)
    assert prepare.release_dir() == prepare.DATA_DIR / "release"
    monkeypatch.setenv(prepare.RELEASE_DIR_ENV, str(tmp_path))
    assert prepare.release_dir() == tmp_path
